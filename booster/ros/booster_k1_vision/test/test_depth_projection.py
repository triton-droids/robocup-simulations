"""Unit tests for native depth-to-color projection and ball ranging."""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest

from booster_k1_vision.depth_projection import (
    DepthColorCalibration,
    map_color_box_to_depth_box,
    parse_extrinsics_msg,
    point_from_color_box_native_depth,
    project_color_pixel_to_depth,
    project_depth_pixel_to_color,
)


def _make_d435_cal(color_w=1280, color_h=720) -> DepthColorCalibration:
    fx_c = 920.0 * (color_w / 1280.0)
    k_color = np.array([[fx_c, 0.0, color_w / 2.0], [0.0, fx_c, color_h / 2.0], [0.0, 0.0, 1.0]])
    k_depth = np.array([[384.0, 0.0, 320.0], [0.0, 384.0, 240.0], [0.0, 0.0, 1.0]])
    yaw = 0.012
    pitch = -0.006
    ry = np.array([[math.cos(yaw), 0.0, math.sin(yaw)], [0.0, 1.0, 0.0], [-math.sin(yaw), 0.0, math.cos(yaw)]])
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(pitch), -math.sin(pitch)], [0.0, math.sin(pitch), math.cos(pitch)]])
    r_cd = ry @ rx
    t_cd = np.array([0.015, 0.002, -0.001], dtype=np.float64)
    return DepthColorCalibration(
        k_color=k_color,
        color_width=color_w,
        color_height=color_h,
        k_depth=k_depth,
        depth_width=640,
        depth_height=480,
        r_color_from_depth=r_cd,
        t_color_from_depth=t_cd,
    )


def _simulate_align_depth(native_depth_m: np.ndarray, cal: DepthColorCalibration) -> np.ndarray:
    """Reference RealSense align_depth: splat every valid native depth pixel onto the color grid."""
    aligned = np.zeros((cal.color_height, cal.color_width), dtype=np.float32)
    rows, cols = np.nonzero(native_depth_m > 0.05)
    z_d = native_depth_m[rows, cols].astype(np.float64)
    fx_d, fy_d, cx_d, cy_d = cal.k_depth[0, 0], cal.k_depth[1, 1], cal.k_depth[0, 2], cal.k_depth[1, 2]
    p_d = np.stack([(cols - cx_d) * z_d / fx_d, (rows - cy_d) * z_d / fy_d, z_d], axis=1)
    p_c = p_d @ cal.r_color_from_depth.T + cal.t_color_from_depth
    valid = p_c[:, 2] > 0.05
    p_c = p_c[valid]
    fx_c, fy_c, cx_c, cy_c = cal.k_color[0, 0], cal.k_color[1, 1], cal.k_color[0, 2], cal.k_color[1, 2]
    uc = np.rint(fx_c * p_c[:, 0] / p_c[:, 2] + cx_c).astype(int)
    vc = np.rint(fy_c * p_c[:, 1] / p_c[:, 2] + cy_c).astype(int)
    in_bounds = (uc >= 0) & (uc < cal.color_width) & (vc >= 0) & (vc < cal.color_height)
    uc, vc, zc = uc[in_bounds], vc[in_bounds], p_c[in_bounds, 2]
    order = np.argsort(-zc)  # nearer depth wins
    aligned[vc[order], uc[order]] = zc[order].astype(np.float32)
    return aligned


@pytest.mark.parametrize('color_res', [(1280, 720), (1920, 1080)])
@pytest.mark.parametrize('ball_c', [(0.25, -0.08, 1.5), (-0.40, 0.12, 3.2), (0.05, 0.02, 0.65)])
def test_native_projection_matches_align_depth_within_one_depth_pixel(color_res, ball_c):
    cal = _make_d435_cal(*color_res)
    p_c = np.array(ball_c, dtype=np.float64)
    p_d = cal.r_color_from_depth.T @ (p_c - cal.t_color_from_depth)

    uc = float(cal.k_color[0, 0] * p_c[0] / p_c[2] + cal.k_color[0, 2])
    vc = float(cal.k_color[1, 1] * p_c[1] / p_c[2] + cal.k_color[1, 2])
    ud = float(cal.k_depth[0, 0] * p_d[0] / p_d[2] + cal.k_depth[0, 2])
    vd = float(cal.k_depth[1, 1] * p_d[1] / p_d[2] + cal.k_depth[1, 2])

    # Round-trip pixel projection exactness
    proj_c = project_depth_pixel_to_color(ud, vd, float(p_d[2]), cal)
    assert proj_c is not None
    assert proj_c[0] == pytest.approx(uc, abs=1e-6)
    assert proj_c[1] == pytest.approx(vc, abs=1e-6)
    assert proj_c[2] == pytest.approx(float(p_c[2]), abs=1e-6)
    proj_d = project_color_pixel_to_depth(uc, vc, float(p_c[2]), cal)
    assert proj_d is not None
    assert proj_d[0] == pytest.approx(ud, abs=1e-6)
    assert proj_d[1] == pytest.approx(vd, abs=1e-6)

    # Synthesize native 640x480 depth image with a ball patch against a 6m background
    native = np.full((480, 640), 6.0, dtype=np.float32)
    r_d = max(8, int(round(cal.k_depth[0, 0] * 0.10 / p_d[2])))
    y0, y1 = max(0, int(round(vd)) - r_d), min(480, int(round(vd)) + r_d + 1)
    x0, x1 = max(0, int(round(ud)) - r_d), min(640, int(round(ud)) + r_d + 1)
    native[y0:y1, x0:x1] = float(p_d[2])

    aligned = _simulate_align_depth(native, cal)
    bw = 2.0 * float(cal.k_color[0, 0] * 0.10 / p_c[2])
    bh = bw

    pt_native = point_from_color_box_native_depth(uc, vc, bw, bh, native, cal)
    assert pt_native is not None

    # Compare against reference align_depth median over the same color ROI
    r_c = max(int(min(bw, bh) * 0.20), 2)
    ax0, ax1 = max(0, int(uc) - r_c), min(cal.color_width, int(uc) + r_c + 1)
    ay0, ay1 = max(0, int(vc) - r_c), min(cal.color_height, int(vc) + r_c + 1)
    a_patch = aligned[ay0:ay1, ax0:ax1]
    a_valid = a_patch[(a_patch > 0.1) & (a_patch < 10.0)]
    assert a_valid.size >= 5
    z_align = float(np.median(a_valid))

    assert pt_native[4] == pytest.approx(z_align, abs=0.003)
    assert pt_native[2] == pytest.approx(float(p_c[0]), abs=0.005)
    assert pt_native[3] == pytest.approx(float(p_c[1]), abs=0.005)

    # Box mapping into depth pixels must be within 1 depth pixel of true projected center
    dbox = map_color_box_to_depth_box(uc, vc, bw, bh, cal, depth_m=native)
    assert dbox is not None
    assert abs(dbox[0] - ud) < 1.0
    assert abs(dbox[1] - vd) < 1.0


def test_parse_extrinsics_msg_column_major_rotation():
    yaw = 0.05
    r_true = np.array([
        [math.cos(yaw), 0.0, math.sin(yaw)],
        [0.0, 1.0, 0.0],
        [-math.sin(yaw), 0.0, math.cos(yaw)],
    ])
    t_true = np.array([0.015, 0.0, 0.0])
    # librealsense stores rotation in column-major order
    msg = SimpleNamespace(rotation=r_true.reshape(9, order='F').tolist(), translation=t_true.tolist())
    parsed = parse_extrinsics_msg(msg)
    assert parsed is not None
    r_out, t_out = parsed
    assert np.allclose(r_out, r_true, atol=1e-9)
    assert np.allclose(t_out, t_true, atol=1e-9)


def test_estimate_depth_from_box_size_on_axis_and_far_range():
    from booster_k1_vision.depth_projection import MonocularDepthConfig, estimate_depth_from_box_size

    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cfg = MonocularDepthConfig(ball_diameter_m=0.19)
    for z_true in (5.0, 8.0, 10.0, 12.0, 14.0):
        d_px = 920.0 * 0.19 / z_true
        est = estimate_depth_from_box_size(640.0, 360.0, d_px, d_px, k, 1280, 720, cfg)
        assert est is not None
        z_est, sigma_m, is_partial = est
        assert not is_partial
        assert z_est == pytest.approx(z_true, rel=1e-3)
        assert 0.2 <= sigma_m <= 3.0


def test_estimate_depth_from_box_size_off_axis_perspective_correction():
    from booster_k1_vision.depth_projection import MonocularDepthConfig, estimate_depth_from_box_size

    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cfg = MonocularDepthConfig(ball_diameter_m=0.19)
    z_true = 10.0
    a = math.tan(math.radians(30.0))
    u = 640.0 + 920.0 * a
    v = 360.0
    # True pinhole sphere projection stretches horizontal span by sqrt(1 + a^2) while keeping vertical span exact.
    bw = (920.0 * 0.19 / z_true) * math.sqrt(1.0 + a * a)
    bh = 920.0 * 0.19 / z_true
    est = estimate_depth_from_box_size(u, v, bw, bh, k, 1280, 720, cfg)
    assert est is not None
    z_est, _, is_partial = est
    assert not is_partial
    assert z_est == pytest.approx(z_true, rel=1e-3)


def test_estimate_depth_from_box_size_partial_and_occlusion_gates():
    from booster_k1_vision.depth_projection import MonocularDepthConfig, estimate_depth_from_box_size

    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    cfg = MonocularDepthConfig(ball_diameter_m=0.19)

    # Interior heavily occluded box (bad aspect ratio) -> rejected.
    assert estimate_depth_from_box_size(640.0, 360.0, 40.0, 18.0, k, 1280, 720, cfg) is None
    # Two-edge corner clip -> rejected.
    assert estimate_depth_from_box_size(12.0, 12.0, 24.0, 24.0, k, 1280, 720, cfg) is None

    # Clean single-edge bottom clip -> recovers Z from unclipped width with inflated sigma.
    z_true = 6.0
    bw = 920.0 * 0.19 / z_true
    bh = bw * 0.65
    est_full = estimate_depth_from_box_size(640.0, 360.0, bw, bw, k, 1280, 720, cfg)
    est_clip = estimate_depth_from_box_size(640.0, 720.0 - 0.5 * bh, bw, bh, k, 1280, 720, cfg)
    assert est_full is not None and est_clip is not None
    assert est_clip[2] is True
    assert est_clip[0] == pytest.approx(z_true, rel=0.02)
    assert est_clip[1] > est_full[1] * 1.3


def test_fuse_stereo_and_size_across_0_to_14m_bands():
    from booster_k1_vision.depth_projection import (
        MonocularDepthConfig,
        OnlineBoxScaleCalibrator,
        point_from_color_box_fused,
    )

    cal = _make_d435_cal(1280, 720)
    k = cal.k_color
    cfg = MonocularDepthConfig(ball_diameter_m=0.19, stereo_fuse_min_m=3.5, stereo_max_m=6.0)
    empty_depth = np.zeros((480, 640), dtype=np.float32)

    # 1. Near field (2.0 m): stereo dominates and stays front-surface (is_center=False).
    depth_near = np.full((720, 1280), 2.0, dtype=np.float32)
    bw_near = float(k[0, 0]) * 0.19 / 2.095
    out_near = point_from_color_box_fused(
        640.0, 360.0, bw_near, bw_near, depth_near, k, 1280, 720, mono_cfg=cfg, ball_radius_m=0.095
    )
    assert out_near is not None
    pt_near, f_near = out_near
    assert f_near.source == 'stereo' and f_near.is_center is False
    assert pt_near[4] == pytest.approx(2.0, abs=1e-3)

    # 2. Background wall spike at near range (stereo=5.5 m, box says 2.0 m) -> rejected to mono_size!
    depth_spike = np.full((720, 1280), 5.5, dtype=np.float32)
    out_spike = point_from_color_box_fused(
        640.0, 360.0, bw_near, bw_near, depth_spike, k, 1280, 720, mono_cfg=cfg, ball_radius_m=0.095
    )
    assert out_spike is not None
    pt_spike, f_spike = out_spike
    assert f_spike.source == 'mono_size' and f_spike.is_center is True
    assert pt_spike[4] == pytest.approx(2.095, rel=0.02)

    # 3. Transition band (4.8 m): inverse-variance fusion ('fused', is_center=True).
    depth_mid = np.full((720, 1280), 4.9, dtype=np.float32)  # center ~4.995 m
    bw_mid = float(k[0, 0]) * 0.19 / 4.7
    out_mid = point_from_color_box_fused(
        640.0, 360.0, bw_mid, bw_mid, depth_mid, k, 1280, 720, mono_cfg=cfg, ball_radius_m=0.095
    )
    assert out_mid is not None
    pt_mid, f_mid = out_mid
    assert f_mid.source == 'fused' and f_mid.is_center is True
    assert 4.7 < pt_mid[4] < 4.995

    # 4. Far field (12 m) with zero native depth -> seamless monocular apparent-size fallback!
    bw_far = float(k[0, 0]) * 0.19 / 12.0
    out_far = point_from_color_box_fused(
        640.0, 360.0, bw_far, bw_far, empty_depth, k, 1280, 720,
        depth_cal=cal, mono_cfg=cfg, ball_radius_m=0.095,
    )
    assert out_far is not None
    pt_far, f_far = out_far
    assert f_far.source == 'mono_size' and f_far.is_center is True
    assert pt_far[4] == pytest.approx(12.0, rel=0.01)

    # 5. Online box scale calibrator absorbs systematic +12 % loose YOLO bbox bias.
    calibrator = OnlineBoxScaleCalibrator(initial_scale=1.0, min_samples=5)
    for _ in range(8):
        bw_loose = (float(k[0, 0]) * 0.19 / 2.095) * 1.12
        point_from_color_box_fused(
            640.0, 360.0, bw_loose, bw_loose, depth_near, k, 1280, 720,
            mono_cfg=cfg, calibrator=calibrator, ball_radius_m=0.095,
        )
    assert calibrator.scale == pytest.approx(1.0 / 1.12, rel=0.02)
    bw_far_loose = (float(k[0, 0]) * 0.19 / 10.0) * 1.12
    out_cal = point_from_color_box_fused(
        640.0, 360.0, bw_far_loose, bw_far_loose, empty_depth, k, 1280, 720,
        depth_cal=cal, mono_cfg=cfg, calibrator=calibrator, ball_radius_m=0.095,
    )
    assert out_cal is not None
    assert out_cal[0][4] == pytest.approx(10.0, rel=0.02)


def test_isaac_detection_source_mono_fallback_only_for_ball_class():
    vision_msgs = pytest.importorskip('vision_msgs.msg')
    from booster_k1_vision.depth_projection import MonocularDepthConfig
    from booster_k1_vision.isaac_detections import IsaacDetectionSource

    w, h = 1280, 720
    k = np.array([[920.0, 0.0, 640.0], [0.0, 920.0, 360.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    zero_depth = np.zeros((h, w), dtype=np.float32)

    class _Stamp:
        sec = 42
        nanosec = 0

    def _det_msg(cls_id: str, u: float, v: float, bw: float, bh: float):
        scale = min(640.0 / w, 640.0 / h)
        pad_x, pad_y = (640.0 - w * scale) / 2.0, (640.0 - h * scale) / 2.0
        msg = vision_msgs.Detection2DArray()
        msg.header.stamp.sec = 42
        det = vision_msgs.Detection2D()
        hyp = vision_msgs.ObjectHypothesisWithPose()
        hyp.hypothesis.class_id = cls_id
        hyp.hypothesis.score = 0.85
        det.results.append(hyp)
        det.bbox.center.position.x = u * scale + pad_x
        det.bbox.center.position.y = v * scale + pad_y
        det.bbox.size_x = bw * scale
        det.bbox.size_y = bh * scale
        msg.detections.append(det)
        return msg

    cfg = MonocularDepthConfig(ball_diameter_m=0.19)
    bw_10m = 920.0 * 0.19 / 10.0

    # Ball (class 0) at 10 m with zero stereo depth -> recovers 10 m via monocular apparent size.
    ball_src = IsaacDetectionSource(class_id=0, wait_s=0.0, mono_size_cfg=cfg, ball_radius_m=0.095)
    ball_src.on_detections(_det_msg('0', 640.0, 360.0, bw_10m, bw_10m))
    pt = ball_src.detect(rgb, zero_depth, k, _Stamp())
    assert pt is not None
    assert pt[4] == pytest.approx(10.0, rel=0.01)
    assert ball_src.last_depth_source == 'mono_size'
    assert ball_src.last_depth_is_center is True

    # Robot (class 2) must NOT use FIFA-3 ball diameter fallback.
    robot_src = IsaacDetectionSource(class_id=2, wait_s=0.0, mono_size_cfg=cfg, ball_radius_m=0.095)
    robot_src.on_detections(_det_msg('2', 640.0, 360.0, 80.0, 140.0))
    assert robot_src.detect(rgb, zero_depth, k, _Stamp()) is None
