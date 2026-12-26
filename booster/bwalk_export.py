"""Export a walk trained in k1_mjlab (bwalk) for the robot.

The trained actor is the network B-Human's walking engine runs: 344 inputs,
13 outputs, Linear-ELU layers, no input normalization. booster_deploy's
tasks/bhuman/bhuman_walk.py feeds it exactly as it feeds their K1_walk.onnx,
so the export is that file with other weights: opset 11, input "input"
(batch, 344), output "output" (batch, 13).

Writes <out>.onnx and <out>.txt (what it was made from). Checked before
writing: the sizes, and ONNX Runtime against the torch actor on random inputs.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/bwalk_export.py <model_*.pt> --out <dir>/<name>
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch

WALK_DIM, ACTIONS = 344, 13  # bhuman_k1.WALK_DIM; 12 leg targets and the step frequency
SIZES = [(256, WALK_DIM), (128, 256), (128, 128), (ACTIONS, 128)]  # K1_walk.onnx's layers


def export(checkpoint: Path, out: Path, note: str = "") -> Path:
    from k1_mjlab.scripts.check_bkick import load_actor

    actor = load_actor(checkpoint).eval()
    sizes = [tuple(m.weight.shape) for m in actor if isinstance(m, torch.nn.Linear)]
    if sizes != SIZES:
        raise ValueError(f"{checkpoint} is not a walk actor: layers {sizes}, expected {SIZES}")
    onnx_path = out.with_suffix(".onnx")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(actor, torch.zeros(1, WALK_DIM), str(onnx_path), opset_version=11, dynamo=False,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}})

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = (0.5 * np.random.default_rng(0).standard_normal((64, WALK_DIM))).astype(np.float32)
    with torch.no_grad():
        want = actor(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(session.run(None, {"input": x})[0], want, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(session.run(None, {"input": x[:1]})[0], want[:1], rtol=1e-5, atol=1e-5)

    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    out.with_suffix(".txt").write_text(
        f"{onnx_path.name}: a K1 walk trained by Triton Droids in k1_mjlab (bwalk), exported by\n"
        f"triton-droids/robocup-simulations booster/bwalk_export.py.\n"
        f"Checkpoint: {Path(checkpoint).name}, sha256 {digest}.\n"
        + (note.strip() + "\n" if note.strip() else "")
        + "The training started from B-Human's K1 walk (K1_walk.pth) and uses a port of their\n"
        "training code (github.com/bhuman/MachineLearning, IsaacGymRL, Apache-2.0): declare it in\n"
        "the Team Description Paper if used to play. Inputs and outputs are those of their\n"
        "K1_walk.onnx (tasks/bhuman/bhuman_walk.py).\n")
    return onnx_path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--out", type=Path, required=True, help="path without suffix")
    p.add_argument("--note", default="", help="a line for the .txt, e.g. the run's name")
    args = p.parse_args()
    print(export(args.checkpoint, args.out, args.note))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
