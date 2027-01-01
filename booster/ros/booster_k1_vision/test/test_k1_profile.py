"""Exercise the K1 launch settings with both real ONNX networks on CPU."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
import yaml
from booster_k1_vision.football_detector import FootballDetector

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "config" / "k1_vision.yaml"


def test_k1_yolo26_runs_five_letterboxed_views_on_a_miss():
    params = yaml.safe_load(CONFIG.read_text())["ball_chase_vision"]["ros__parameters"]
    detector = FootballDetector(
        model_path=params["model_path"],
        near_model_path=params["near_model_path"],
        confidence=params["confidence"],
        device="cpu",
        sahi_fallback=params["sahi_fallback"],
        sahi_crop_confidence=params["sahi_crop_confidence"],
    )
    assert params["model_path"] == "hsl-yolo26n.onnx"
    assert detector.input_hw == (640, 640)
    assert detector.confidence == 0.25 and detector.sahi_crop_confidence == 0.49
    assert params["roi_zoom_enable"] and detector._near_session is None
    frame = np.zeros((448, 544, 3), dtype=np.uint8)
    k = [212.0, 0.0, 272.0, 0.0, 212.0, 224.0, 0.0, 0.0, 1.0]
    with patch.object(detector, "_infer_image", wraps=detector._infer_image) as infer:
        assert detector.detect(frame, np.ones(frame.shape[:2]), k, roi_zoom_enable=True) is None
        assert infer.call_count == 5
        assert all(call.args[0].shape == (640, 640, 3) for call in infer.call_args_list)
    assert detector.last_search == "sahi"


def test_legacy_vio_models_run_on_camera_input():
    detector = FootballDetector(
        "td-perception-vio-544x640.onnx",
        near_model_path="td-perception-vio-320x320.onnx",
        confidence=0.45,
        device="cpu",
        clock=lambda: 100.0,
    )
    frame = np.zeros((448, 544, 3), dtype=np.uint8)
    intrinsics = [212.0, 0.0, 272.0, 0.0, 212.0, 224.0, 0.0, 0.0, 1.0]
    depth = np.full(frame.shape[:2], 1.5, dtype=np.float32)
    assert detector.detect(frame, depth, intrinsics) is None
    assert detector.last_search == "full"
    # A recent centered detection requests the smaller network. A blank crop
    # must fall back to full-frame search in the same call.
    assert detector._near_session is not None
    detector._last_box = (99.9, 272.0, 224.0, 30.0, 30.0)
    assert detector.detect(frame, depth, intrinsics) is None
    assert detector.last_search == "full"
    assert detector._last_box is None


def test_k1_launch_names_an_existing_gaze_package():
    pytest.importorskip("launch_ros")
    from launch_ros.actions import Node

    path = ROOT / "launch" / "k1_vision.launch.py"
    spec = importlib.util.spec_from_file_location("k1_vision_launch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    gaze = [
        e
        for e in module.generate_launch_description().entities
        if isinstance(e, Node) and e._Node__node_executable == "gaze_tracker_node"
    ]
    assert [e._Node__package for e in gaze] == ["humanoid_vision"]


def test_k1_gaze_uses_rgb_intrinsics_and_head_limits():
    config = yaml.safe_load(CONFIG.read_text())
    vision = config["ball_chase_vision"]["ros__parameters"]
    gaze = config["gaze_tracker_node"]["ros__parameters"]
    assert gaze["camera_info_topic"] == vision["camera_info_topic"]
    assert gaze["target_topic"] == "/ball_chase/head_target"
    assert vision["world_model"] and not vision["kick"] and not vision["shoot"]
    assert vision["ball_diameter_m"] == 2 * vision["ball_radius"]
    caps_path = (
        CONFIG.parents[2] / "booster_sdk_client/booster_sdk_client/caps/platform_caps_k1.yaml"
    )
    head = yaml.safe_load(caps_path.read_text())["head"]
    for key in ("yaw_min_rad", "yaw_max_rad", "pitch_min_rad", "pitch_max_rad"):
        assert gaze[key] == head[key]


def test_rectified_and_legacy_camera_profiles():
    profiles = {}
    for name, rgb in (
        ("k1_vision.yaml", "/boostercamera/head/rgb"),
        ("k1_vision_raw.yaml", "/boostercamera/head/raw/rgb"),
    ):
        config = yaml.safe_load(CONFIG.with_name(name).read_text())
        vision = config["ball_chase_vision"]["ros__parameters"]
        gaze = config["gaze_tracker_node"]["ros__parameters"]
        assert vision.pop("rgb_topic") == rgb
        assert (
            vision.pop("camera_info_topic") == gaze.pop("camera_info_topic") == rgb + "/camera_info"
        )
        assert vision["depth_topic"] == "/boostercamera/head/depth"
        assert vision["depth_camera_info_topic"] == vision["depth_topic"] + "/camera_info"
        assert vision["align_depth"] and not vision["require_depth"]
        ignored = vision.pop("tf_ignored_frames").split(",")
        if name == "k1_vision.yaml":
            assert "head_color_optical_frame" not in ignored
        profiles[name] = config
    # Detector, tracker and gaze settings should stay identical across profiles.
    assert profiles["k1_vision.yaml"] == profiles["k1_vision_raw.yaml"]
