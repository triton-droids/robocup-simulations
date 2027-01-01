"""YOLO26 on the Booster K1's NPU (Hexagon v73, through QNN).

The context binary holds the network up to the six head convolutions. The box decoding stays here:
quantized together with the scores it ruins the detections.
"""
import ctypes
import os
import re
from pathlib import Path

import numpy as np

SDK = '/opt/qcom/qirp-sdk'
SIZE = 640
STRIDES = (8, 16, 32)


def decode(box, cls):
    """Head outputs, one CHW array per stride, to the ONNX model's output: [1, 4 + classes, 8400]."""
    parts = []
    for stride, b, c in zip(STRIDES, box, cls):
        n = SIZE // stride
        y, x = np.mgrid[0:n, 0:n].astype(np.float32) + 0.5
        left, top, right, bottom = b
        xywh = np.stack((x + (right - left) / 2, y + (bottom - top) / 2, left + right, top + bottom)) * stride
        scores = 1.0 / (1.0 + np.exp(-np.clip(c, -60.0, 60.0)))
        parts.append(np.concatenate((xywh, scores)).reshape(4 + len(c), -1))
    return np.concatenate(parts, axis=1)[None].astype(np.float32)


class NpuRunner:
    """Raises on any failure; the detector then falls back to the CPU."""

    def __init__(self, model, library=None, sdk=SDK):
        model = Path(model)
        # The DSP side of QNN is found through this variable, read when the library loads.
        os.environ['ADSP_LIBRARY_PATH'] = f'{sdk}/lib/hexagon-v73/unsigned'
        lib = self._lib = ctypes.CDLL(str(library or model.parent / 'libk1_npu.so'))
        lib.k1_npu_open.argtypes, lib.k1_npu_open.restype = [ctypes.c_char_p] * 2, ctypes.c_void_p
        lib.k1_npu_error.restype = lib.k1_npu_name.restype = ctypes.c_char_p
        lib.k1_npu_name.argtypes = lib.k1_npu_size.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.k1_npu_outputs.argtypes = lib.k1_npu_close.argtypes = [ctypes.c_void_p]
        lib.k1_npu_run.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
                                   ctypes.POINTER(ctypes.POINTER(ctypes.c_float))]
        self._handle = lib.k1_npu_open(str(model).encode(), f'{sdk}/lib/aarch64-oe-linux-gcc11.2'.encode())
        if not self._handle:
            raise RuntimeError(f'NPU: {lib.k1_npu_error().decode()}')
        count = lib.k1_npu_outputs(self._handle)
        self._out = [np.zeros(lib.k1_npu_size(self._handle, i), np.float32) for i in range(count)]
        self._pointers = (ctypes.POINTER(ctypes.c_float) * count)(
            *(a.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) for a in self._out))
        self._box, self._cls = [None] * 3, [None] * 3
        for i, a in enumerate(self._out):
            head = re.search(r'cv([23])_([012])_', lib.k1_npu_name(self._handle, i).decode())
            if head:
                n = SIZE // STRIDES[int(head[2])]
                (self._box if head[1] == '2' else self._cls)[int(head[2])] = a.reshape(-1, n, n)
        if (lib.k1_npu_size(self._handle, -1) != 3 * SIZE * SIZE or any(a is None for a in self._box + self._cls)
                or any(len(a) != 4 for a in self._box)):
            self.close()
            raise RuntimeError('NPU: not a YOLO26 head at 640x640')

    def run_image(self, image):
        """Inference on the letterboxed RGB uint8 image."""
        if image.shape != (SIZE, SIZE, 3) or image.dtype != np.uint8:
            raise ValueError(f'NPU: expected a {SIZE}x{SIZE} RGB image, got {image.shape} {image.dtype}')
        image = np.ascontiguousarray(image)
        if self._lib.k1_npu_run(self._handle, image.ctypes.data, SIZE * SIZE, self._pointers):
            raise RuntimeError(f'NPU: {self._lib.k1_npu_error().decode()}')
        return decode(self._box, self._cls)

    def close(self):
        if self._handle:
            self._lib.k1_npu_close(self._handle)
            self._handle = None
