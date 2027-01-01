"""Regression tests for the shared YOLO, ROI, depth and tracking path."""

from unittest.mock import Mock

import numpy as np
import pytest

from booster_k1_vision import world_model
from booster_k1_vision.depth_projection import DepthColorCalibration, MonocularDepthConfig
from booster_k1_vision.football_detector import FootballDetector
from booster_k1_vision.roi_zoom import sahi_tiles
from booster_k1_vision.tracking.tracker import BallTracker, TRACKING

RGB = np.zeros((448, 544, 3), np.uint8)
K = np.array([[212.0, 0.0, 272.0], [0.0, 212.0, 224.0], [0.0, 0.0, 1.0]])
DEPTH = np.full((448, 544), 2.0, np.float32)


@pytest.fixture
def detector():
    return FootballDetector("hsl-yolo26n.onnx", confidence=0.25, sahi_fallback=True)


def test_tiles_cover_odd_frames_and_overlap():
    w, h = 545, 449
    tiles = list(sahi_tiles(w, h))
    assert len(tiles) == 4
    coverage = np.zeros((h, w), int)
    for tile in tiles:
        coverage[tile.y : tile.y + tile.height, tile.x : tile.x + tile.width] += 1
    assert coverage.min() == 1 and coverage.max() == 4
    assert (tiles[0].width - tiles[1].x) / tiles[0].width == pytest.approx(0.2, abs=0.01)
    assert (tiles[0].height - tiles[2].y) / tiles[0].height == pytest.approx(0.2, abs=0.01)
    assert not list(sahi_tiles(1, 100))


def test_full_hit_avoids_prediction_and_crops(detector):
    detector._detect_boxes = Mock(return_value=[(0.3, 250, 200, 20, 20)])
    hint = Mock(side_effect=AssertionError("unexpected TF lookup"))
    assert detector.detect(RGB, DEPTH, K, roi_hint_uv=hint, roi_zoom_enable=True)[:2] == (250, 200)
    assert detector.last_search == "full"
    detector._detect_boxes.assert_called_once()
    hint.assert_not_called()


def test_roi_reacquires_before_sahi(detector):
    detector._detect_boxes = Mock(side_effect=[[], [(0.81, 136, 112, 20, 20)]])
    hint = Mock(return_value=(320, 290))
    pt = detector.detect(RGB, DEPTH, K, roi_hint_uv=hint, roi_zoom_enable=True)
    assert pt[:2] == (320, 290)
    assert detector.last_search == "roi"
    hint.assert_called_once()
    assert detector._detect_boxes.call_count == 2


def test_roi_miss_then_sahi_maps_depth_and_deduplicates(detector):
    # The same ball is visible in the two lower tiles, at (270, 350).
    detector._detect_boxes = Mock(
        side_effect=[[], [], [], [], [(0.55, 270, 151, 20, 20)], [(0.9, 29, 151, 20, 20)]]
    )
    depth = np.zeros_like(DEPTH)
    depth[344:357, 264:277] = 2.0
    pt = detector.detect(RGB, depth, K, roi_hint_uv=(120, 150), roi_zoom_enable=True)
    assert pt == pytest.approx([270, 350, -4 / 212, 252 / 212, 2])
    assert detector.last_search == "sahi"
    assert detector.last_confidence == 0.9
    assert detector._last_box[1:] == (270, 350, 20, 20)
    assert [c.args[0].shape[:2] for c in detector._detect_boxes.call_args_list] == [
        (448, 544),
        (224, 272),
        *[(249, 303)] * 4,
    ]


def test_duplicate_from_overlapping_tiles_is_only_ranged_once(detector):
    detector._detect_boxes = Mock(
        side_effect=[[], [(0.65, 270, 130, 20, 20)], [(0.82, 29, 130, 20, 20)], [], []]
    )
    boxes = list(detector._search(RGB, None, False, 2.0))
    assert [(b.u, b.v, b.score) for b in boxes] == [(270, 130, 0.82)]


def test_tile_confidence_class_filter_and_padding(detector):
    def prediction(score, y=320.0, other=0.0):
        # One raw seven-class YOLO prediction in network coordinates.
        return np.array([320, y, 40, 40, score, other, 0, 0, 0, 0, 0], np.float32)[None, :, None]

    detector._infer_image = Mock(
        side_effect=[
            prediction(0.1),
            prediction(0.48),
            prediction(0.85, other=0.9),
            prediction(0.98, y=10),
            prediction(0.77),
        ]
    )
    pt = detector.detect(RGB, DEPTH, K)
    assert detector.last_confidence == pytest.approx(0.77)
    assert detector.last_search == "sahi"
    assert pt[:2] == pytest.approx([392, 323.5], abs=1)
    assert detector.confidence == 0.25


def test_depth_rejection_retries_with_native_depth(detector):
    # A false full-frame candidate has no valid depth. Only the bottom-right
    # tile's mapped center has a depth measurement in the other camera.
    detector._detect_boxes = Mock(
        side_effect=[[(0.99, 80, 80, 18, 18)], [], [], [], [(0.82, 159, 101, 24, 24)]]
    )
    native = np.zeros((224, 272), np.float32)
    native[140:161, 190:211] = 2.0
    cal = DepthColorCalibration(
        k_color=K,
        color_width=544,
        color_height=448,
        k_depth=np.diag([0.5, 0.5, 1.0]) @ K,
        depth_width=272,
        depth_height=224,
        r_color_from_depth=np.eye(3),
        t_color_from_depth=np.zeros(3),
    )
    pt = detector.detect(RGB, native, K, depth_cal=cal)
    assert pt[:2] == (400, 300)
    assert pt[4] == pytest.approx(2.0)
    assert detector.last_search == "sahi"


def test_monocular_sahi_can_seed_tracker_and_guide_roi(detector):
    cfg = MonocularDepthConfig(enabled=True, auto_calibrate_scale=False)
    tracker = BallTracker(world_model.tracker_config())
    # First two sightings only occur on the last tile. No depth stream.
    detector._detect_boxes = Mock(side_effect=[[], [], [], [], [(0.84, 31, 25, 20, 20)]] * 2)
    for t in [1.0, 1.2]:
        u, v, x, y, z = detector.detect(RGB, None, K, mono_size_cfg=cfg)
        assert (u, v) == (272, 224)
        assert detector.last_search == "sahi" and detector.last_depth_source == "mono_size"
        assert detector.last_depth_is_center and detector.last_depth_sigma_m > 0
        # Optical z points along odom x, optical x along -odom y.
        meas = world_model.measurement(
            [z, -x, 0.095],
            z,
            detector.last_confidence,
            0.03,
            0.01,
            radial_sigma_override_m=detector.last_depth_sigma_m,
        )
        tracker.step(t, [meas])
    assert tracker.status == TRACKING
    prediction = tracker.peek(1.4)
    hint = world_model.look_pixel([-prediction.x[1], 0, prediction.x[0]], K)
    detector._detect_boxes = Mock(side_effect=[[], [(0.76, 136, 112, 20, 20)]])
    pt = detector.detect(RGB, None, K, mono_size_cfg=cfg, roi_zoom_enable=True, roi_hint_uv=hint)
    assert pt[:2] == (272, 224) and detector.last_search == "roi"


def test_disabled_sahi_keeps_old_roi_merge(detector):
    detector.sahi_fallback = False
    detector._detect_boxes = Mock(
        side_effect=[[(0.50, 272, 224, 20, 20)], [(0.83, 136, 112, 20, 20)]]
    )
    pt = detector.detect(RGB, DEPTH, K, roi_hint_uv=(272, 224), roi_zoom_enable=True)
    assert pt[:2] == (272, 224)
    assert detector.last_confidence == 0.83
    assert detector._detect_boxes.call_count == 2


@pytest.mark.parametrize("threshold", [0.0, 1.01, float("nan")])
def test_bad_crop_confidence_rejected(threshold):
    with pytest.raises(ValueError, match="sahi_crop_confidence"):
        FootballDetector(sahi_crop_confidence=threshold)
