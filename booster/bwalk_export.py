"""Export a walk (bwalk) or a kick (bkick) trained in k1_mjlab for the robot.

The trained actor is the network B-Human's walking engine runs: 344 inputs
(walk) or 59 (kick), 13 outputs, Linear-ELU layers, no input normalization.
booster_deploy's tasks/bhuman/bhuman_walk.py and bhuman_kick.py feed it
exactly as they feed their K1_walk.onnx and K1_kick_inner.onnx, so the export
is that file with other weights: opset 11, input "input" (batch, 344 or 59),
output "output" (batch, 13). Which of the two a checkpoint is shows in its
first layer.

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

WALK_DIM, KICK_DIM, ACTIONS = 344, 59, 13  # bhuman_k1's; 12 leg targets and the step frequency
# input size: (what it is, the training, B-Human's checkpoint it started from, their file, the deploy policy)
KINDS = {
    WALK_DIM: ("walk", "bwalk", "K1_walk.pth", "K1_walk.onnx", "bhuman_walk.py"),
    KICK_DIM: ("kick", "bkick", "K1_kick_inner.pth", "K1_kick_inner.onnx", "bhuman_kick.py"),
}


def layers(inputs: int) -> list[tuple[int, int]]:
    """K1_walk.onnx's and K1_kick_inner.onnx's layers."""
    return [(256, inputs), (128, 256), (128, 128), (ACTIONS, 128)]


def export(checkpoint: Path, out: Path, note: str = "") -> Path:
    from k1_mjlab.scripts.check_bkick import load_actor

    actor = load_actor(checkpoint).eval()
    sizes = [tuple(m.weight.shape) for m in actor if isinstance(m, torch.nn.Linear)]
    inputs = sizes[0][1]
    if inputs not in KINDS or sizes != layers(inputs):
        raise ValueError(f"{checkpoint} is not a walk or kick actor: layers {sizes}, "
                         f"expected {layers(WALK_DIM)} or {layers(KICK_DIM)}")
    what, training, theirs_pth, theirs_onnx, deploy_policy = KINDS[inputs]
    onnx_path = out.with_suffix(".onnx")
    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(actor, torch.zeros(1, inputs), str(onnx_path), opset_version=11, dynamo=False,
                      input_names=["input"], output_names=["output"],
                      dynamic_axes={"input": {0: "batch_size"}, "output": {0: "batch_size"}})

    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    x = (0.5 * np.random.default_rng(0).standard_normal((64, inputs))).astype(np.float32)
    with torch.no_grad():
        want = actor(torch.from_numpy(x)).numpy()
    np.testing.assert_allclose(session.run(None, {"input": x})[0], want, rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(session.run(None, {"input": x[:1]})[0], want[:1], rtol=1e-5, atol=1e-5)

    digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
    out.with_suffix(".txt").write_text(
        f"{onnx_path.name}: a K1 {what} trained by Triton Droids in k1_mjlab ({training}), exported by\n"
        f"triton-droids/robocup-simulations booster/bwalk_export.py.\n"
        f"Checkpoint: {Path(checkpoint).name}, sha256 {digest}.\n"
        + (note.strip() + "\n" if note.strip() else "")
        + f"The training started from B-Human's K1 {what} ({theirs_pth}) and uses a port of their\n"
        "training code (github.com/bhuman/MachineLearning, IsaacGymRL, Apache-2.0): declare it in\n"
        "the Team Description Paper if used to play. Inputs and outputs are those of their\n"
        f"{theirs_onnx} (tasks/bhuman/{deploy_policy}).\n")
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
