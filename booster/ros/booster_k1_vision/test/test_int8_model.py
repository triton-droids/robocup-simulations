"""The INT8 YOLO26n asset, its provenance record and its launch profile."""

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml
from booster_k1_vision.football_detector import FootballDetector

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "assets"
CONFIG = ROOT / "config"


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_int8_profile_only_changes_the_model():
    for profile_name, model_name in (
        ("k1_vision_int8.yaml", "hsl-yolo26n-int8.onnx"),
        ("k1_vision_lab_int8.yaml", "hsl-yolo26n-lab-int8.onnx"),
    ):
        base = yaml.safe_load((CONFIG / "k1_vision.yaml").read_text())
        profile = yaml.safe_load((CONFIG / profile_name).read_text())
        assert base["ball_chase_vision"]["ros__parameters"]["model_path"] == "hsl-yolo26n.onnx"
        assert profile["ball_chase_vision"]["ros__parameters"].pop("model_path") == model_name
        base["ball_chase_vision"]["ros__parameters"].pop("model_path")
        assert profile == base


def test_int8_detector_runs_on_cpu():
    for model_name in ("hsl-yolo26n-int8.onnx", "hsl-yolo26n-lab-int8.onnx"):
        detector = FootballDetector(
            model_path=model_name, confidence=0.25, device="cpu", sahi_fallback=True
        )
        assert detector.device == "cpu" and detector.input_hw == (640, 640)
        meta = detector.session.get_modelmeta().custom_metadata_map
        assert "AGPL-3.0" in meta["license"] and "quantization" in meta
        assert "/home/" not in meta.get("description", "")
        output = detector.session.run(
            None, {detector.input_name: np.full((1, 3, 640, 640), 0.5, np.float32)}
        )[0]
        assert output.shape == (1, 11, 8400) and output.dtype == np.float32
        assert np.isfinite(output).all()
        frame = np.zeros((448, 544, 3), dtype=np.uint8)
        k = [212.0, 0.0, 272.0, 0.0, 212.0, 224.0, 0.0, 0.0, 1.0]
        assert detector.detect(frame, np.ones(frame.shape[:2]), k) is None
        assert detector.last_search == "sahi"


def test_int8_provenance_matches_the_files():
    record = json.loads((ASSETS / "HSL_YOLO26N_INT8_SOURCE.json").read_text())
    assert record["source"]["sha256"] == _sha256(ASSETS / "hsl-yolo26n.onnx")
    assert record["quantized"]["sha256"] == _sha256(ASSETS / "hsl-yolo26n-int8.onnx")
    assert record["quantized"]["bytes"] == (ASSETS / "hsl-yolo26n-int8.onnx").stat().st_size
    assert record["license_from_model_metadata"].startswith("AGPL-3.0")
    assert record["quantization"]["excluded_nodes"]

    lab_record = json.loads((ASSETS / "HSL_YOLO26N_LAB_INT8_SOURCE.json").read_text())
    assert lab_record["source"]["base_checkpoint_sha256"] == _sha256(ASSETS / "hsl-yolo26n.pt")
    assert lab_record["quantized"]["sha256"] == _sha256(ASSETS / "hsl-yolo26n-lab-int8.onnx")
    assert lab_record["quantized"]["bytes"] == (ASSETS / "hsl-yolo26n-lab-int8.onnx").stat().st_size
    assert lab_record["license_from_model_metadata"].startswith("AGPL-3.0")
    assert lab_record["quantization"]["excluded_nodes"]

    # Only the recommended quantized models ship; benchmark variants are rebuilt on demand.
    assert sorted(p.name for p in ASSETS.glob("hsl-yolo26n*.onnx")) == [
        "hsl-yolo26n-int8.onnx",
        "hsl-yolo26n-lab-int8.onnx",
        "hsl-yolo26n.onnx",
    ]
