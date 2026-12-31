"""Offline camera geometry checks. No ROS, model inference or physical K1 required."""

import numpy as np
import pytest
from booster_k1_vision.depth_projection import (
    DepthColorCalibration,
    MonocularDepthConfig,
    point_from_color_box_fused,
    project_color_pixel_to_depth,
)

W, H = 544, 448
# Recorded rectified projection from platform_caps_k1.yaml. The offset below
# is deliberately synthetic and must never be used as a K1 calibration.
K = np.array([[212.34, 0.0, 246.13], [0.0, 212.34, 222.74], [0.0, 0.0, 1.0]])
CFG = MonocularDepthConfig(ball_diameter_m=0.19, auto_calibrate_scale=False)


def ball_depth(u, v, z, offset):
    """A front-surface depth patch against a farther background."""
    diameter = K[0, 0] * CFG.ball_diameter_m / (z + CFG.ball_diameter_m / 2)
    rows, cols = np.ogrid[:H, :W]
    inside = (cols - u - offset) ** 2 + (rows - v) ** 2 <= (diameter / 2) ** 2
    return np.where(inside, z, 5.0).astype(np.float32), diameter


@pytest.mark.parametrize("u,v", [(60, 70), (246, 223), (480, 370)])
@pytest.mark.parametrize("z", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("offset", [0, 32])
def test_same_resolution_with_or_without_registration(u, v, z, offset):
    depth, size = ball_depth(u, v, z, offset)
    kd = K.copy()
    kd[0, 2] += offset
    cal = DepthColorCalibration(K, W, H, kd, W, H, np.eye(3), np.zeros(3))
    assert cal.is_aligned == (offset == 0)
    assert project_color_pixel_to_depth(u, v, z, cal) == pytest.approx((u + offset, v, z))
    point, fusion = point_from_color_box_fused(
        u, v, size, size, depth, K, W, H, depth_cal=cal, mono_cfg=CFG
    )
    assert fusion.source == "stereo"
    assert fusion.z_stereo_surface_m == pytest.approx(z)
    assert point[:2] == (u, v)
    assert point[2] / point[4] == pytest.approx((u - K[0, 2]) / K[0, 0])
    assert point[3] / point[4] == pytest.approx((v - K[1, 2]) / K[1, 1])


def test_registration_matters_even_when_frame_sizes_match():
    # Pick two plausible depths within the size-consistency gate, so monocular
    # fallback cannot mask the erroneous background sample.
    u, v = 246, 223
    depth, size = ball_depth(u, v, 3.0, 32)
    _, wrong = point_from_color_box_fused(u, v, size, size, depth, K, W, H, mono_cfg=CFG)
    assert wrong.z_stereo_surface_m == pytest.approx(5.0)
    kd = K.copy()
    kd[0, 2] += 32
    cal = DepthColorCalibration(K, W, H, kd, W, H, np.eye(3), np.zeros(3))
    _, correct = point_from_color_box_fused(
        u, v, size, size, depth, K, W, H, depth_cal=cal, mono_cfg=CFG
    )
    assert correct.z_stereo_surface_m == pytest.approx(3.0)


def test_no_valid_stereo_depth_uses_ball_size():
    u, v = 246, 223
    _, size = ball_depth(u, v, 2.0, 0)
    for depth in (None, np.zeros((H, W), np.float32), np.full((H, W), np.nan, np.float32)):
        point, fusion = point_from_color_box_fused(u, v, size, size, depth, K, W, H, mono_cfg=CFG)
        assert fusion.source == "mono_size"
        assert point[4] == pytest.approx(2.095, abs=0.02)


@pytest.mark.parametrize("bw,bh", [(17, 25), (25, 15)])
def test_background_depth_is_rejected_when_the_box_is_too_narrow_to_measure(bw, bh):
    # 2026-12-31: a still ball at about 1.8 m read 3.9 m whenever its box came out this narrow.
    u, v = 363, 263
    background, ball = (np.full((H, W), z, np.float32) for z in (3.8, 1.7))
    assert point_from_color_box_fused(u, v, bw, bh, background, K, W, H, mono_cfg=CFG) is None
    point, fusion = point_from_color_box_fused(u, v, bw, bh, ball, K, W, H, mono_cfg=CFG)
    assert fusion.source == "stereo" and point[4] == pytest.approx(1.7)


def test_near_ball_clipped_at_a_corner_keeps_its_depth():
    # Only part of the ball is in the image, so its box is small for the distance.
    depth = np.full((H, W), 0.4, np.float32)
    point, fusion = point_from_color_box_fused(15, H - 20, 30, 40, depth, K, W, H, mono_cfg=CFG)
    assert fusion.source == "stereo" and point[4] == pytest.approx(0.4)
