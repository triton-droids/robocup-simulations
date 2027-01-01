"""Offline checks for the K1 status payload, including missed detections."""

import json
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from booster_k1_vision.depth_projection import MonocularDepthConfig
from booster_k1_vision.diagnostics import FrameMetrics, VisionDiagnostics
from booster_k1_vision.football_detector import FootballDetector


@pytest.mark.parametrize(
    "delta_ms,frame,aligned,accepted,reason",
    [
        (-50, "rgb", True, True, "pending"),
        (50, "rgb", True, True, "pending"),
        (51, "rgb", True, False, "timestamp_mismatch"),
        (-175, "rgb", True, False, "timestamp_mismatch"),
        (5, "depth", True, False, "frame_mismatch"),
        (5, "depth", False, True, "pending"),
    ],
)
def test_pairing_reports_skew_even_for_dropped_depth(delta_ms, frame, aligned, accepted, reason):
    m = FrameMetrics("rgb")
    assert (
        m.check_pair(1_000_000_000, 1_000_000_000 + delta_ms * 1_000_000, frame, aligned, 0.05)
        is accepted
    )
    assert m.depth_input == reason
    assert m.rgb_depth_skew_ms == delta_ms


def test_invalid_stamp_has_no_invented_skew():
    m = FrameMetrics("rgb")
    assert not m.check_pair(1, None, "rgb", True, 0.05)
    assert m.depth_input == "invalid_stamp"
    assert m.rgb_depth_skew_ms is None


@pytest.mark.parametrize(
    "z,diameter,source", [(2, 20, "stereo"), (4, 10, "fused"), (0, 20, "mono_size")]
)
def test_aligned_depth_image_can_produce_three_different_sources(z, diameter, source):
    detector = FootballDetector(
        "hsl-yolo26n.onnx",
        mono_size_cfg=MonocularDepthConfig(
            enabled=True, ball_diameter_m=0.19, auto_calibrate_scale=False
        ),
    )
    detector._detect_boxes = Mock(return_value=[(0.84, 272, 224, diameter, diameter)])
    k = np.array([[212.0, 0, 272], [0, 212.0, 224], [0, 0, 1]])
    result = detector.detect(
        np.zeros((448, 544, 3), np.uint8), np.full((448, 544), z, np.float32), k
    )
    assert result is not None
    diagnostics = VisionDiagnostics()
    diagnostics.record(FrameMetrics("rgb", -4.5, "aligned", 32.0), 10.0)
    target = SimpleNamespace(optical=(0.3, 0.4, 1.2), depth_source=detector.last_depth_source)
    status = diagnostics.status(target, 10.1)
    assert status["depth_input"] == "aligned"
    assert status["depth_source"] == source
    assert status["ball_distance_m"] == pytest.approx(1.3)
    assert status["camera_frame_id"] == "rgb"
    assert status["rgb_depth_skew_ms"] == -4.5
    assert status["inference_ms"] == 32.0
    json.dumps(status, allow_nan=False)


def test_misses_count_once_per_detector_call_and_fps_expires():
    d = VisionDiagnostics()
    assert d.status(None, 0)["effective_fps"] == 0
    for i in range(10):
        d.record(FrameMetrics("rgb", inference_ms=65), 1.0 + i / 5)
    for _ in range(20):
        status = d.status(None, 2.9)
        assert status["effective_fps"] == 5
        assert status["ball_distance_m"] is status["depth_source"] is None
    d.record(FrameMetrics("rgb"), 2.95)  # Rejected before inference.
    assert d.status(None, 2.95)["inference_ms"] is None
    assert d.status(None, 2.95)["effective_fps"] == 5
    assert d.status(None, 5)["effective_fps"] == 0
    assert d.status(None, 5)["diagnostics_age_s"] == pytest.approx(2.05)
