"""The NPU path of the YOLO26 detector, without an NPU: decoding, and the way back to the CPU."""
import os

import numpy as np
import pytest

from booster_k1_vision import npu
from booster_k1_vision.assets import assets_directory
from booster_k1_vision.football_detector import FootballDetector

MODEL = 'hsl-yolo26n-lab-int8.onnx'


def image():
    return np.random.default_rng(0).integers(0, 255, (448, 544, 3), np.uint8)


class Runner:
    fail = False

    def __init__(self, model):
        self.model = model

    def run_image(self, picture):
        if self.fail:
            raise RuntimeError('NPU: gone')
        out = np.zeros((1, 11, 8400), np.float32)
        out[0, :5, 7] = 320, 320, 40, 40, .9
        return out


def test_decode_is_the_onnx_tail():
    onnx = pytest.importorskip('onnx')
    ort = pytest.importorskip('onnxruntime')
    model = onnx.load(str(assets_directory() / 'hsl-yolo26n.onnx'))
    heads = [f'/model.23/cv{a}.{i}/cv{a}.{i}.2/Conv_output_0' for a in (2, 3) for i in range(3)]
    model.graph.output.extend(onnx.helper.make_empty_tensor_value_info(n) for n in heads)
    session = ort.InferenceSession(model.SerializeToString(), providers=['CPUExecutionProvider'])
    x = np.random.default_rng(1).random((1, 3, 640, 640), np.float32)
    full, *raw = session.run([session.get_outputs()[0].name, *heads], {session.get_inputs()[0].name: x})
    np.testing.assert_allclose(npu.decode([r[0] for r in raw[:3]], [r[0] for r in raw[3:]]), full, rtol=1e-4, atol=1e-3)


def test_missing_npu_leaves_the_cpu():
    d = FootballDetector(MODEL, sahi_fallback=True, npu_model='/nowhere/model.bin')
    assert d.device == 'cpu' and d.fallback_reason
    d._detect_boxes(image())


def test_failure_while_running_leaves_the_cpu(monkeypatch):
    monkeypatch.setattr(npu, 'NpuRunner', Runner)
    d = FootballDetector(MODEL, sahi_fallback=True, npu_model='model.bin')
    assert d.device == 'npu' and d._runner.model == assets_directory() / 'model.bin'
    (score, u, v, w, h), = d._detect_boxes(image())
    assert score == pytest.approx(.9) and abs(u - 272) < 2 and abs(v - 224) < 2 and abs(w - 34) < 2
    d._runner.fail = True
    d._detect_boxes(image())
    assert d.device == 'cpu' and 'gone' in d.fallback_reason


@pytest.mark.skipif(not os.path.exists(npu.SDK), reason='only on the K1')
def test_on_the_robot():
    runner = npu.NpuRunner(assets_directory() / 'hsl-yolo26n-lab-r3-npu-a16.bin')
    assert runner.run_image(np.full((640, 640, 3), 114, np.uint8)).shape == (1, 11, 8400)
    runner.close()
