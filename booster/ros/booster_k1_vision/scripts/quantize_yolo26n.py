#!/usr/bin/env python3
"""Quantize hsl-yolo26n.onnx reproducibly and benchmark the variants.

The default writes assets/hsl-yolo26n-int8.onnx: static QDQ INT8 (uint8
activations, int8 per-channel weights, MinMax calibration) with the detect head's
output convolutions and the anchor decode after them kept in float32. Quantizing
that tail (mode int8-full) collapses ball AP50 to zero.

Calibration and evaluation use disjoint parts of the HSLVision test split: every
CALIB_STRIDE-th image (sorted by file name) calibrates, the rest are held out.
Preprocessing matches FootballDetector._detect_boxes with sahi_fallback (RGB,
float32 scale, truncated size, 114 padding, x / 255).

    # Recommended model (writes assets/hsl-yolo26n-int8.onnx)
    python scripts/quantize_yolo26n.py quantize
    # Other variants go to /tmp/k1_vision_quant_bench/ by default
    python scripts/quantize_yolo26n.py quantize --mode fp16
    # Build all variants, held-out AP50 + single-thread latency, update the provenance JSON
    python scripts/quantize_yolo26n.py benchmark --write-provenance
    # Rebuild INT8 elsewhere and compare SHA-256 with the asset
    python scripts/quantize_yolo26n.py check-repro

Needs onnx, onnxruntime (with onnxruntime.quantization), opencv and numpy.
"""
import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import statistics
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)

PACKAGE = Path(__file__).resolve().parents[1]
ASSETS = PACKAGE / 'assets'
SOURCE = ASSETS / 'hsl-yolo26n.onnx'
INT8_ASSET = ASSETS / 'hsl-yolo26n-int8.onnx'
PROVENANCE = ASSETS / 'HSL_YOLO26N_INT8_SOURCE.json'
BENCH_DIR = Path('/tmp/k1_vision_quant_bench')
DEFAULT_DATA = Path(os.environ.get(
    'HSLVISION_DIR',
    Path.home() / 'Github/td_perception_camera/humanoid_vision/models/eval_pipeline/data/hslvision'))
MODES = ('int8', 'fp16', 'a16w8', 'int8-full')
CALIB_STRIDE = 8
INPUT = 640
# Output 1x1 convolutions of the detect head; they and everything after them stay float32.
TAIL_SEEDS = re.compile(r'^/model\.23/cv[23]\.\d+/cv[23]\.\d+\.2/Conv$')


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- data

def letterbox(rgb):
    """FootballDetector._detect_boxes (sahi_fallback, full frame) preprocessing."""
    h, w = rgb.shape[:2]
    scale = np.float32(min(INPUT / w, INPUT / h))
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    left, top = (INPUT - nw) // 2, (INPUT - nh) // 2
    image = np.full((INPUT, INPUT, 3), 114, np.uint8)
    image[top:top + nh, left:left + nw] = rgb if (nh, nw) == (h, w) else cv2.resize(rgb, (nw, nh))
    tensor = image.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return tensor, scale, left, top


def load_rgb(path):
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise OSError(f'cannot read {path}')
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def dataset_split(data_dir):
    images = sorted(p for p in (Path(data_dir) / 'images' / 'test').iterdir()
                    if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.bmp'))
    if not images:
        raise FileNotFoundError(f'no images under {data_dir}/images/test')
    calib = images[::CALIB_STRIDE]
    held_out = [p for i, p in enumerate(images) if i % CALIB_STRIDE]
    return images, calib, held_out


def ball_class(data_dir):
    import yaml
    names = yaml.safe_load((Path(data_dir) / 'data.yaml').read_text())['names']
    items = names.items() if isinstance(names, dict) else enumerate(names)
    for idx, name in items:
        if name == 'ball':
            return int(idx)
    raise ValueError('data.yaml has no class named ball')


def names_digest(paths):
    return hashlib.sha256('\n'.join(p.name for p in paths).encode()).hexdigest()


class _Reader(CalibrationDataReader):
    def __init__(self, paths, input_name):
        self._paths = list(paths)
        self._input_name = input_name
        self._i = 0

    def get_next(self):
        if self._i >= len(self._paths):
            return None
        tensor = letterbox(load_rgb(self._paths[self._i]))[0]
        self._i += 1
        return {self._input_name: tensor}

    def rewind(self):
        self._i = 0


# ---------------------------------------------------------------- quantization

def tail_nodes(model):
    """Names of the output convs and every node downstream of them, in graph order."""
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    seeds = [n for n in model.graph.node if TAIL_SEEDS.match(n.name)]
    if len(seeds) != 6:
        raise ValueError(f'expected 6 detect-head output convs, found {[n.name for n in seeds]}')
    tail, stack = set(), list(seeds)
    while stack:
        node = stack.pop()
        if node.name in tail:
            continue
        tail.add(node.name)
        for out in node.output:
            stack.extend(consumers.get(out, ()))
    if '' in tail:
        raise ValueError('unnamed node in the detect-head tail')
    return [n.name for n in model.graph.node if n.name in tail]


def _restore_metadata(path, source_model, note):
    """Keep the source metadata (names, license, ...) so FootballDetector accepts the model."""
    model = onnx.load(str(path))
    del model.metadata_props[:]
    for prop in source_model.metadata_props:
        model.metadata_props.add(key=prop.key, value=prop.value)
    model.metadata_props.add(key='quantization', value=note)
    onnx.save(model, str(path))


def quantization_settings(mode, source_model):
    excluded = tail_nodes(source_model) if mode in ('int8', 'a16w8') else []
    return {
        'int8': dict(activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, extra={}),
        'int8-full': dict(activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8, extra={}),
        'a16w8': dict(activation_type=QuantType.QUInt16, weight_type=QuantType.QInt8,
                      extra={'UseQDQContribOps': True}),
    }.get(mode, {}) | {'excluded': excluded}


def quantize(mode, output, data_dir, source=SOURCE):
    source_model = onnx.load(str(source))
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if mode == 'fp16':
        from onnxruntime.transformers.float16 import convert_float_to_float16
        onnx.save(convert_float_to_float16(source_model, keep_io_types=True), str(output))
        _restore_metadata(output, source_model, 'fp16 weights and activations, float32 I/O')
        return {'mode': mode}
    settings = quantization_settings(mode, source_model)
    _, calib, _ = dataset_split(data_dir)
    input_name = source_model.graph.input[0].name
    # Quantize through a private temp file so a failed run never leaves a partial output.
    with tempfile.TemporaryDirectory(prefix='k1_quant_') as tmp:
        staged = Path(tmp) / output.name
        quantize_static(
            str(source), str(staged), _Reader(calib, input_name),
            quant_format=QuantFormat.QDQ,
            activation_type=settings['activation_type'],
            weight_type=settings['weight_type'],
            per_channel=True,
            reduce_range=False,
            calibrate_method=CalibrationMethod.MinMax,
            nodes_to_exclude=settings['excluded'],
            extra_options={'CalibMaxIntermediateOutputs': 8} | settings['extra'],
        )
        act = 'uint16' if mode == 'a16w8' else 'uint8'
        tail = 'decode tail float32' if settings['excluded'] else 'whole graph'
        _restore_metadata(staged, source_model,
                          f'static QDQ {act} activations, int8 per-channel weights, MinMax over '
                          f'{len(calib)} HSLVision images, {tail}')
        shutil.move(str(staged), str(output))
    return {'mode': mode, 'excluded': settings['excluded'], 'calibration_images': calib}


# ---------------------------------------------------------------- evaluation

def _session(path, threads):
    options = ort.SessionOptions()
    options.intra_op_num_threads = threads
    options.inter_op_num_threads = 1
    options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=options, providers=['CPUExecutionProvider'])


def _iou(box, boxes):
    x0 = np.maximum(box[0], boxes[:, 0])
    y0 = np.maximum(box[1], boxes[:, 1])
    x1 = np.minimum(box[2], boxes[:, 2])
    y1 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / np.maximum(area + areas - inter, 1e-9)


def _ground_truth(image_path, data_dir, cls, w, h):
    label = Path(data_dir) / 'labels' / 'test' / (image_path.stem + '.txt')
    boxes = []
    if label.exists():
        for line in label.read_text().split('\n'):
            parts = line.split()
            if len(parts) >= 5 and int(float(parts[0])) == cls:
                cx, cy, bw, bh = (float(v) for v in parts[1:5])
                boxes.append([(cx - bw / 2) * w, (cy - bh / 2) * h, (cx + bw / 2) * w, (cy + bh / 2) * h])
    return np.asarray(boxes, np.float64).reshape(-1, 4)


def _detections(output, scale, left, top, min_conf=0.001, max_det=300):
    pred = output[0].T
    scores = pred[:, 4:]
    keep = (scores.argmax(axis=1) == 0) & (scores[:, 0] >= min_conf)
    rows, conf = pred[keep, :4].astype(np.float64), scores[keep, 0].astype(np.float64)
    if not len(rows):
        return np.zeros((0, 4)), np.zeros(0)
    xywh = [[(cx - bw / 2 - left) / scale, (cy - bh / 2 - top) / scale, bw / scale, bh / scale]
            for cx, cy, bw, bh in rows]
    idx = np.asarray(cv2.dnn.NMSBoxes(xywh, conf.tolist(), min_conf, 0.45, top_k=max_det)).reshape(-1)
    boxes = np.asarray([xywh[i] for i in idx], np.float64).reshape(-1, 4)
    boxes[:, 2:] += boxes[:, :2]
    return boxes, conf[idx]


def _ap(recall, precision):
    """COCO 101-point interpolated AP (as Ultralytics' compute_ap)."""
    if not len(recall):
        return 0.0
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.flip(np.maximum.accumulate(np.flip(np.concatenate(([0.0], precision, [0.0])))))
    x = np.linspace(0, 1, 101)
    return float(np.trapz(np.interp(x, mrec, mpre), x))


def evaluate(model_path, images, data_dir, threads=0):
    """Ball AP50 plus precision/recall at the detector's confidence 0.25."""
    session = _session(model_path, threads)
    name = session.get_inputs()[0].name
    cls = ball_class(data_dir)
    confs, tps, n_gt = [], [], 0
    for path in images:
        rgb = load_rgb(path)
        tensor, scale, left, top = letterbox(rgb)
        boxes, conf = _detections(session.run(None, {name: tensor})[0], float(scale), left, top)
        gt = _ground_truth(path, data_dir, cls, rgb.shape[1], rgb.shape[0])
        n_gt += len(gt)
        used = np.zeros(len(gt), bool)
        for i in np.argsort(-conf, kind='stable'):
            tp = False
            if len(gt):
                ious = np.where(used, -1.0, _iou(boxes[i], gt))
                j = int(ious.argmax())
                if ious[j] >= 0.5:
                    used[j] = tp = True
            confs.append(conf[i])
            tps.append(tp)
    order = np.argsort(-np.asarray(confs), kind='stable')
    conf_sorted = np.asarray(confs)[order]
    tp = np.cumsum(np.asarray(tps, float)[order])
    fp = np.cumsum(1.0 - np.asarray(tps, float)[order])
    recall = tp / max(n_gt, 1)
    precision = tp / np.maximum(tp + fp, 1e-9)
    at = int(np.searchsorted(-conf_sorted, -0.25, side='right')) - 1
    return {
        'images': len(images),
        'balls': n_gt,
        'ap50': round(_ap(recall, precision), 4),
        'precision_at_0.25': round(float(precision[at]), 4) if at >= 0 else 0.0,
        'recall_at_0.25': round(float(recall[at]), 4) if at >= 0 else 0.0,
    }


def latency_ms(model_path, image_path, warmup=10, runs=100):
    """Single-thread CPU latency (intra_op_num_threads=1) of session.run alone."""
    session = _session(model_path, 1)
    feed = {session.get_inputs()[0].name: letterbox(load_rgb(image_path))[0]}
    for _ in range(warmup):
        session.run(None, feed)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(None, feed)
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return {'median_ms': round(statistics.median(times), 2),
            'p90_ms': round(times[int(0.9 * (len(times) - 1))], 2)}


def _cpu_name():
    try:
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                return line.split(':', 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


# ---------------------------------------------------------------- commands

def _default_output(mode):
    return INT8_ASSET if mode == 'int8' else BENCH_DIR / f'hsl-yolo26n-{mode}.onnx'


def cmd_quantize(args):
    output = Path(args.output) if args.output else _default_output(args.mode)
    if args.mode != 'int8' and output.resolve().parent == ASSETS.resolve():
        sys.exit(f'only the int8 model belongs in {ASSETS}; write {args.mode} elsewhere')
    quantize(args.mode, output, args.data)
    print(f'{output}  sha256 {sha256(output)}  {output.stat().st_size} bytes')


def cmd_check_repro(args):
    output = Path(args.output)
    if output.resolve() == INT8_ASSET.resolve():
        sys.exit('check-repro must write somewhere other than the asset')
    quantize('int8', output, args.data)
    built, asset = sha256(output), sha256(INT8_ASSET)
    recorded = json.loads(PROVENANCE.read_text())['quantized']['sha256'] if PROVENANCE.exists() else None
    print(f'rebuilt  {built}  {output}\nasset    {asset}  {INT8_ASSET}\nrecorded {recorded}')
    if built != asset or (recorded is not None and recorded != asset):
        sys.exit('MISMATCH: the INT8 model is not reproduced byte for byte')
    print('OK: byte-for-byte identical')


def cmd_benchmark(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    images, calib, held_out = dataset_split(args.data)
    built = {}
    for mode in args.modes:
        path = out_dir / f'hsl-yolo26n-{mode}.onnx'
        info = quantize(mode, path, args.data)
        built[mode] = (path, info)
    rows = {}
    for mode, path in [('fp32', SOURCE)] + [(m, built[m][0]) for m in args.modes]:
        print(f'evaluating {mode} ...', flush=True)
        row = {'file_bytes': path.stat().st_size, 'sha256': sha256(path),
               'held_out': evaluate(path, held_out, args.data)}
        if args.full_set:
            row['full_set'] = evaluate(path, images, args.data)
        row['cpu_1thread'] = latency_ms(path, held_out[0], runs=args.runs)
        rows[mode] = row
    fp32_ms = rows['fp32']['cpu_1thread']['median_ms']
    for row in rows.values():
        row['speedup_vs_fp32'] = round(fp32_ms / row['cpu_1thread']['median_ms'], 2)
    result = {
        'cpu': _cpu_name(),
        'onnxruntime': ort.__version__,
        'onnx': onnx.__version__,
        'numpy': np.__version__,
        'opencv': cv2.__version__,
        'held_out_images': len(held_out),
        'calibration_images': len(calib),
        'results': rows,
    }
    (out_dir / 'benchmark.json').write_text(json.dumps(result, indent=2) + '\n')
    print(f'\n{"model":10} {"AP50":>7} {"P@.25":>7} {"R@.25":>7} {"ms (1 thr)":>11} {"x":>5} {"MB":>6}')
    for mode, row in rows.items():
        h = row['held_out']
        print(f'{mode:10} {h["ap50"]:7.4f} {h["precision_at_0.25"]:7.4f} {h["recall_at_0.25"]:7.4f} '
              f'{row["cpu_1thread"]["median_ms"]:11.2f} {row["speedup_vs_fp32"]:5.2f} '
              f'{row["file_bytes"] / 1e6:6.2f}')
    if args.write_provenance:
        if 'int8' not in built or sha256(built['int8'][0]) != sha256(INT8_ASSET):
            sys.exit(f'{INT8_ASSET} differs from the int8 model just built; run quantize first')
        write_provenance(result, built['int8'][1], images, calib, held_out)
        print(f'wrote {PROVENANCE}')


def write_provenance(bench, int8_info, images, calib, held_out):
    source_model = onnx.load(str(SOURCE))
    meta = {p.key: p.value for p in source_model.metadata_props}
    record = {
        'source': {
            'path': 'assets/hsl-yolo26n.onnx',
            'sha256': sha256(SOURCE),
            'record': 'assets/HSL_YOLO26N_SOURCE.json',
        },
        'quantized': {
            'path': 'assets/hsl-yolo26n-int8.onnx',
            'sha256': sha256(INT8_ASSET),
            'bytes': INT8_ASSET.stat().st_size,
            'script': 'scripts/quantize_yolo26n.py quantize',
        },
        'quantization': {
            'tool': f'onnxruntime.quantization.quantize_static (onnxruntime {ort.__version__}, '
                    f'onnx {onnx.__version__})',
            'format': 'QDQ',
            'activations': 'uint8, asymmetric, per tensor',
            'weights': 'int8, symmetric, per channel',
            'calibration_method': 'MinMax',
            'reduce_range': False,
            'float32_tail': 'detect-head output convs cv2.*.2/cv3.*.2 and everything downstream '
                            '(anchor decode, concat, sigmoid); quantizing it collapses ball AP50 to 0',
            'excluded_nodes': int8_info['excluded'],
        },
        'calibration': {
            'dataset': 'HSLVision test split (td_perception_camera/humanoid_vision/models/'
                       'eval_pipeline/data/hslvision/images/test), images not stored in this repository',
            'split': f'sorted by file name; every {CALIB_STRIDE}th image (index % {CALIB_STRIDE} == 0) '
                     'calibrates, all others are held out for evaluation',
            'total_images': len(images),
            'calibration_images': len(calib),
            'calibration_names_sha256': names_digest(calib),
            'held_out_images': len(held_out),
            'held_out_names_sha256': names_digest(held_out),
            'preprocessing': 'RGB uint8, letterbox 640x640 pad 114, float32 scale, int-truncated '
                             'size, NCHW / 255 (FootballDetector._detect_boxes with sahi_fallback)',
        },
        'benchmark': {
            'metric': 'ball AP50 on held-out images (COCO 101-point, IoU 0.5, min conf 0.001, '
                      'NMS 0.45); precision/recall at conf 0.25',
            'latency': 'median session.run on one held-out image, CPUExecutionProvider, '
                       'intra_op_num_threads=1, graph optimizations on',
            'cpu': bench['cpu'],
            'onnxruntime': bench['onnxruntime'],
            'results': {mode: {k: v for k, v in row.items() if k != 'sha256'} | (
                {} if mode in ('fp32', 'int8') else {'sha256': row['sha256']})
                for mode, row in bench['results'].items()},
            'not_in_repository': 'fp16, a16w8 and int8-full are rebuilt on demand with '
                                 '`scripts/quantize_yolo26n.py benchmark`',
        },
        'class_0': 'ball',
        'license_from_model_metadata': meta.get('license', ''),
    }
    PROVENANCE.write_text(json.dumps(record, indent=2) + '\n')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA,
                        help='HSLVision directory with data.yaml, images/test, labels/test '
                             '(env HSLVISION_DIR)')
    sub = parser.add_subparsers(dest='command')
    q = sub.add_parser('quantize', help='build one variant (default: int8 into assets/)')
    q.add_argument('--mode', choices=MODES, default='int8')
    q.add_argument('--output', type=Path)
    r = sub.add_parser('check-repro', help='rebuild int8 and compare SHA-256 with the asset')
    r.add_argument('--output', type=Path, default=BENCH_DIR / 'repro_int8.onnx')
    b = sub.add_parser('benchmark', help='build variants, held-out AP50 and 1-thread latency')
    b.add_argument('--out-dir', type=Path, default=BENCH_DIR)
    b.add_argument('--modes', nargs='+', choices=MODES, default=list(MODES))
    b.add_argument('--runs', type=int, default=100)
    b.add_argument('--full-set', action='store_true', help='also evaluate on all images')
    b.add_argument('--write-provenance', action='store_true',
                   help=f'write {PROVENANCE.name} (int8 must match the asset)')
    args = parser.parse_args(argv)
    if args.command is None:   # bare invocation: the recommended INT8 asset
        args.command, args.mode, args.output = 'quantize', 'int8', None
    {'quantize': cmd_quantize, 'check-repro': cmd_check_repro, 'benchmark': cmd_benchmark}[args.command](args)


if __name__ == '__main__':
    main()
