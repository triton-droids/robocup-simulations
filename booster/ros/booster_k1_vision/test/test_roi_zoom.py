"""Unit tests for 3D-prior / horizon ROI zoom, coordinate conversion, and NMS merging."""
from __future__ import annotations

import math

import numpy as np
import pytest

from booster_k1_vision.roi_zoom import (
    DetectionBox,
    RoiWindow,
    compute_roi_window,
    crop_box_to_image,
    horizon_v_from_camera_rotation,
    image_to_network,
    merge_detections_nms,
    network_to_image,
    roi_network_box_to_image,
)


def test_roi_window_priority_prior_then_last_then_horizon():
    w_prior = compute_roi_window(
        1280, 720, prior_uv=(950.0, 240.0), last_uv=(200.0, 500.0),
        crop_width=640, crop_height=360,
    )
    assert w_prior.source == 'prior_3d'
    assert (w_prior.width, w_prior.height) == (640, 360)
    assert w_prior.x == 630 and w_prior.y == 60

    w_last = compute_roi_window(
        1280, 720, prior_uv=None, last_uv=(200.0, 500.0),
        crop_width=640, crop_height=360,
    )
    assert w_last.source == 'last_ball'
    assert w_last.x == 0 and w_last.y == 320

    w_horizon = compute_roi_window(
        1280, 720, prior_uv=None, last_uv=None,
        crop_width=640, crop_height=360, horizon_u_ratio=0.50, horizon_v_ratio=0.42,
    )
    assert w_horizon.source == 'horizon'
    assert w_horizon.x == 320
    assert w_horizon.y == int(round(0.42 * 720 - 180))


def test_horizon_v_from_tilted_camera_rotation():
    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]])
    # Optical frame pitched downward by 10 deg -> horizon appears above image center (v < 360).
    pitch = math.radians(10.0)
    r_base_opt = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    r_pitch = np.array([
        [math.cos(pitch), 0.0, math.sin(pitch)],
        [0.0, 1.0, 0.0],
        [-math.sin(pitch), 0.0, math.cos(pitch)],
    ])
    v_h = horizon_v_from_camera_rotation(k, r_pitch @ r_base_opt, 720)
    expected = 360.0 - 920.0 * math.tan(pitch)
    assert v_h == pytest.approx(expected, abs=1e-4)


def test_roi_and_network_coordinate_conversions_exact_roundtrip():
    img_w, img_h = 1920, 1080
    roi = RoiWindow(x=640, y=274, width=640, height=360, source='horizon')

    # Full-image box at (960, 454), size 24x24 -> centered inside the 640x360 crop at (320, 180).
    cx_net, cy_net, bw_net, bh_net = image_to_network(320.0, 180.0, 24.0, 24.0, roi.width, roi.height)
    u, v, bw, bh = roi_network_box_to_image(cx_net, cy_net, bw_net, bh_net, roi, img_w, img_h)
    assert (u, v, bw, bh) == pytest.approx((960.0, 454.0, 24.0, 24.0), abs=1e-6)

    # Full-image <-> 640x640 network round-trip
    nx, ny, nbw, nbh = image_to_network(u, v, bw, bh, img_w, img_h)
    assert network_to_image(nx, ny, nbw, nbh, img_w, img_h) == pytest.approx((u, v, bw, bh), abs=1e-6)

    # Rotate-180 round-trip
    roi_rot = compute_roi_window(1280, 720, prior_uv=(900.0, 260.0), crop_width=640, crop_height=360, rotate_180=True)
    u_r, v_r, bw_r, bh_r = crop_box_to_image(320.0, 180.0, 20.0, 20.0, roi_rot, 1280, 720, rotate_180=True)
    assert (u_r, v_r, bw_r, bh_r) == pytest.approx((900.0, 260.0, 20.0, 20.0), abs=1e-6)


def test_merge_detections_nms_deduplicates_overlapping_and_keeps_distinct():
    global_dets = [
        DetectionBox(class_id='0', score=0.42, u=960.0, v=454.0, bw=24.0, bh=24.0),
        DetectionBox(class_id='2', score=0.81, u=300.0, v=400.0, bw=120.0, bh=220.0),
    ]
    roi_dets = [
        # Same far ball with much higher confidence in ROI pass -> replaces global box
        DetectionBox(class_id='0', score=0.89, u=961.0, v=453.0, bw=24.0, bh=24.0),
        # Second far ball missed entirely by global pass -> preserved
        DetectionBox(class_id='0', score=0.76, u=710.0, v=390.0, bw=16.0, bh=16.0),
    ]
    merged = merge_detections_nms(global_dets, roi_dets, iou_threshold=0.45)
    assert len(merged) == 3
    scores_by_class = [(d.class_id, round(d.score, 2)) for d in merged]
    assert scores_by_class == [('0', 0.89), ('2', 0.81), ('0', 0.76)]
