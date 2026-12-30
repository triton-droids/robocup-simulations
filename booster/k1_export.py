"""Export a gated kick policy and its clip for the robot (booster_deploy).

A kick policy (``policies/k1_kick.pt``) is an rsl_rl state dict whose actor is
the gated network of ``k1_mjlab/gated.py``, and whose kick reads a clip from
``motions/``. Neither loads on the robot: booster_deploy runs a TorchScript (or
ONNX) model with one input and one output, has no mjlab, and reads motion clips
as ``.npz``. This writes both, with nothing but torch and numpy needed to use
them:

  <out>/<name>_actor.pt   TorchScript, one input and one output:
                            in   (821,) or (N, 821) = [walk 690 | kick 129 | mode 2]
                                 A policy that sees the ball (Booster-K1-Chase) has 6
                                 more inputs at the end of the walk part: 827.
                            out  (20,)  or (N, 20)  actions, policy joint order
                          The mode is the training one-hot [loco, kick]: [1, 0]
                          is k1_walk.pt exactly (the gate zeroes every kick
                          input), [0, 1] is the kick. A policy whose walk
                          trained on (key "own_walk": the stop into the
                          default stance) has its own walk in [1, 0]: the
                          kick inputs still cannot touch it. Metadata (clip, layout,
                          source) in its extra file "meta.json".
  <out>/<clip>.npz        The clip in booster_deploy's MotionLoader format
                          (joint_pos, joint_vel, body_pos_w, body_quat_w,
                          body_lin_vel_w, body_ang_vel_w, fps, joint_names,
                          body_names) plus what the kick needs on top: the
                          ball where the striking foot meets it, the strike
                          frame, the striking foot, the stance the clip starts
                          from (stance gate) and the future frames the actor
                          reads. A blind policy (key "blind") also gets the
                          ball input it was trained with at every clip frame
                          (blind_ball_pos_b), and every export the legs'
                          kinematic chain (fk_*), so the robot can measure its
                          stance from joint angles alone.

The ball's size comes from the policy (key "ball_size", 1 when absent): it
sets where the clip's ball lies (the toe half a radius into it) and its
height.

``kick_observation`` below computes the 129 kick inputs from the npz alone
(torch only, no mjlab): the reference the robot-side policy is written
against. ``tests/test_k1_export.py`` checks all of it against the code that
runs the kick in simulation (``k1_walk.py``, ``k1_mjlab``).

Usage (from the repository root):

  PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_export.py            # policies/k1_kick.pt
  PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_export.py <kick.pt> --out <dir>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
from k1_contract import (  # booster/, this script's folder, is on sys.path
    CHECKPOINT,
    DEFAULT_POS,
    DOF_VEL_SCALE,
    HERE,
    HISTORY,
    JOINTS,
    KICK_POLICY,
    MJCF,
    POLICY_DT,
    POLICY_JOINTS,
)
from torch import nn

# The layout the gated actor was trained on (k1_mjlab/kick.py, env_cfg.py).
# They are repeated here so this file needs no mjlab; the tests check they
# match k1_mjlab's.
WALK_DIM = HISTORY * 69  # Booster's 10 stacked frames
FUTURE_FRAMES = (0, 5, 10, 15)  # policy steps ahead: 0, 0.1, 0.2, 0.3 s
BALL_DIM = 6  # k1_mjlab/chase.py ball_obs; only a policy that sees the ball has them
KICK_DIM = len(POLICY_JOINTS) * len(FUTURE_FRAMES) + 6 * len(FUTURE_FRAMES) + len(POLICY_JOINTS) + 3 + 2
MODE_DIM = 2
INPUT_DIM = WALK_DIM + KICK_DIM + MODE_DIM
AIM_REF = math.radians(45.0)  # an aim angle of 45 deg reads as 1.0

# Ball and clip geometry (k1_mjlab/ball.py, kick_clip.py, stance_gate.py).
BALL_SIZES = {1: 0.077, 3: 0.095, 4: 0.103}  # FIFA size: radius, m (k1_mjlab/ball.py)
BALL_RADIUS = BALL_SIZES[1]  # a policy without the key "ball_size" trained on size 1
ANKLE_TO_TOE = 0.116  # m, ankle body origin to the toe, along the foot
STRIKE_FOOT_BODY = {"R": "right_ankle_roll_link", "L": "left_ankle_roll_link"}
FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
ROOT_BODY = "trunk"
MOTION_DIR = HERE / "motions"


# --- quaternions (w, x, y, z), torch, last axis -------------------------------


def quat_mul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], dim=-1)


def quat_conj(q: torch.Tensor) -> torch.Tensor:
    """The inverse of a unit quaternion."""
    return torch.cat([q[..., :1], -q[..., 1:]], dim=-1)


def quat_apply(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate v by the unit quaternion q."""
    w, xyz = q[..., :1], q[..., 1:]
    t = 2.0 * torch.linalg.cross(xyz, v, dim=-1)
    return v + w * t + torch.linalg.cross(xyz, t, dim=-1)


def quat_apply_inverse(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return quat_apply(quat_conj(q), v)


def yaw_quat(q: torch.Tensor) -> torch.Tensor:
    """The heading part (rotation about z) of q."""
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], dim=-1)


def matrix_from_quat(q: torch.Tensor) -> torch.Tensor:
    w, x, y, z = q.unbind(-1)
    two_s = 2.0 / (q * q).sum(-1)
    m = torch.stack([
        1 - two_s * (y * y + z * z), two_s * (x * y - z * w), two_s * (x * z + y * w),
        two_s * (x * y + z * w), 1 - two_s * (x * x + z * z), two_s * (y * z - x * w),
        two_s * (x * z - y * w), two_s * (y * z + x * w), 1 - two_s * (x * x + y * y),
    ], dim=-1)
    return m.reshape(q.shape[:-1] + (3, 3))


# --- the network ----------------------------------------------------------------


class GatedKickActor(nn.Module):
    """k1_mjlab/gated.py's actor (GatedMLPModel with GatedFirstLayer), mean
    action only, as one module with one input:

        h1 = W_loco x_walk + b  +  g * (W_kick x_kick + b_kick),  g = x[..., -1]

    then ELU and the shared layers. With g = 0 it is k1_walk.pt's actor.
    x_walk is the walk history, for a policy that sees the ball followed by
    its ball inputs."""

    def __init__(self, state: dict[str, torch.Tensor]):
        super().__init__()
        loco_w, kick_w = state["mlp.0.loco.weight"], state["mlp.0.kick.weight"]
        walk_dim = loco_w.shape[1]
        if walk_dim not in (WALK_DIM, WALK_DIM + BALL_DIM) or kick_w.shape[1] != KICK_DIM:
            raise ValueError(
                f"first layer takes {walk_dim} walk + {kick_w.shape[1]} kick inputs, "
                f"expected {WALK_DIM} (+ {BALL_DIM}) + {KICK_DIM}"
            )
        self.walk_dim, self.kick_end = walk_dim, walk_dim + KICK_DIM  # TorchScript: no globals
        self.loco = nn.Linear(walk_dim, loco_w.shape[0])
        self.kick = nn.Linear(KICK_DIM, kick_w.shape[0], bias=False)
        self.kick_bias = nn.Parameter(torch.zeros(kick_w.shape[0]))
        with torch.no_grad():
            self.loco.weight.copy_(loco_w)
            self.loco.bias.copy_(state["mlp.0.loco.bias"])
            self.kick.weight.copy_(kick_w)
            self.kick_bias.copy_(state["mlp.0.kick_bias"])
        # The shared layers: mlp.2, mlp.4, ... (odd indices are the ELUs).
        ids = sorted(int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith(".weight")
                     and k.split(".")[1] != "0")
        layers: list[nn.Module] = []
        for i in ids:
            w = state[f"mlp.{i}.weight"]
            layer = nn.Linear(w.shape[1], w.shape[0])
            with torch.no_grad():
                layer.weight.copy_(w)
                layer.bias.copy_(state[f"mlp.{i}.bias"])
            layers += [nn.ELU(), layer]
        self.rest = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        walk = x[..., : self.walk_dim]
        kick = x[..., self.walk_dim : self.kick_end]
        gate = x[..., -1:]  # the kick bit of the mode one-hot
        return self.rest(self.loco(walk) + gate * (self.kick(kick) + self.kick_bias))


# --- the clip -------------------------------------------------------------------


def policy_clip(checkpoint: str | Path) -> Path:
    """The clip a kick policy was trained on (its key "clip"), as k1_mjlab's
    kick.policy_clip reads it. A training checkpoint without the key has to
    be given its clip with --clip."""
    clip = torch.load(checkpoint, map_location="cpu", weights_only=False).get("clip")
    if not clip:
        raise ValueError(f"{checkpoint} names no clip (key 'clip'); pass --clip")
    return Path(clip) if clip.endswith(".pt") else MOTION_DIR / f"{clip}.pt"


def ball_radius_of(checkpoint: str | Path) -> float:
    """The radius of the ball a kick policy was trained on (its key "ball_size")."""
    size = torch.load(checkpoint, map_location="cpu", weights_only=False).get("ball_size", 1)
    if size not in BALL_SIZES:
        raise ValueError(f"{checkpoint}: ball_size {size}, expected one of {sorted(BALL_SIZES)}")
    return BALL_SIZES[size]


def blind_ball_table(root_pos: torch.Tensor, root_quat: torch.Tensor, ball: torch.Tensor,
                     radius: float) -> torch.Tensor:
    """What a blind kick's actor is told at every clip frame (T, 3): the
    clip's ball, resting on the floor, in the frame of the clip's root at
    that frame (k1_mjlab/kick.py blind_ball_pos_b). Laying the clip onto the
    robot turns and moves the ball and the reference root together, so the
    result depends on the clip alone."""
    ball = ball.clone()
    ball[2] = radius
    return quat_apply_inverse(root_quat, ball[None] - root_pos)


def leg_chains(mjcf: str | Path = MJCF) -> dict[str, np.ndarray]:
    """The legs' kinematic chains from the trunk to each foot (FEET), for
    forward kinematics without MuJoCo: per foot, each body's offset from
    its parent (fk_<side>_pos, (n, 3), parent frame), its joint's axis
    (fk_<side>_axis, (n, 3)) and the joint's index in JOINTS
    (fk_<side>_joint, (n,)). Every body on the K1's legs has the identity
    orientation in its parent and one hinge at its origin; anything else is
    refused."""
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(mjcf))
    out = {}
    trunk = model.body(ROOT_BODY).id
    for side, foot in zip(("left", "right"), FEET):
        chain, b = [], model.body(foot).id
        while b != trunk:
            chain.append(b)
            b = int(model.body_parentid[b])
        chain.reverse()
        pos, axis, joint = [], [], []
        for b in chain:
            if not np.allclose(model.body_quat[b], [1, 0, 0, 0]):
                raise ValueError(f"{model.body(b).name}: rotated in its parent")
            if model.body_jntnum[b] != 1:
                raise ValueError(f"{model.body(b).name}: {model.body_jntnum[b]} joints")
            j = int(model.body_jntadr[b])
            if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE or not np.allclose(model.jnt_pos[j], 0):
                raise ValueError(f"{model.joint(j).name}: not a hinge at its body's origin")
            pos.append(model.body_pos[b])
            axis.append(model.jnt_axis[j])
            joint.append(JOINTS.index(model.joint(j).name))
        out[f"fk_{side}_pos"] = np.array(pos, dtype=np.float32)
        out[f"fk_{side}_axis"] = np.array(axis, dtype=np.float32)
        out[f"fk_{side}_joint"] = np.array(joint)
    return out


def feet_in_trunk(arrays: dict, joint_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The FEET bodies' origins in the trunk frame (m), from joint angles in
    JOINTS order, with leg_chains' arrays: what the robot computes."""
    out = []
    for side in ("left", "right"):
        pos = torch.as_tensor(np.asarray(arrays[f"fk_{side}_pos"]), dtype=torch.float32)
        axis = torch.as_tensor(np.asarray(arrays[f"fk_{side}_axis"]), dtype=torch.float32)
        rot, p = torch.eye(3), torch.zeros(3)
        for i, j in enumerate(np.asarray(arrays[f"fk_{side}_joint"])):
            p = p + rot @ pos[i]
            rot = rot @ axis_angle_matrix(axis[i], joint_pos[int(j)])
        out.append(p)
    return out[0], out[1]


def axis_angle_matrix(axis: torch.Tensor, angle: torch.Tensor | float) -> torch.Tensor:
    """Rotation matrix about a unit axis (Rodrigues)."""
    angle = torch.as_tensor(angle, dtype=torch.float32)
    x, y, z = axis
    k = torch.stack([torch.stack([0 * x, -z, y]), torch.stack([z, 0 * x, -x]), torch.stack([-y, x, 0 * x])])
    return torch.eye(3) + torch.sin(angle) * k + (1 - torch.cos(angle)) * (k @ k)


def clip_arrays(path: str | Path, ball_radius: float = BALL_RADIUS,
                blind: bool = False) -> dict[str, np.ndarray]:
    """A clip from motions/ as the npz arrays (see the module docstring), for
    a policy trained on a ball of ball_radius; blind adds blind_ball_pos_b."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data["fps"] != round(1 / POLICY_DT):
        raise ValueError(f"{path}: {data['fps']} fps, the policy runs at {round(1 / POLICY_DT)}")
    if list(data["joint_names"]) != JOINTS:
        raise ValueError(f"{path}: joint order is not k1_contract.JOINTS")
    bodies = list(data["body_names"])
    pos, quat, lin_vel = data["body_pos_w"], data["body_quat_w"], data["body_lin_vel_w"]
    root, foot = bodies.index(ROOT_BODY), bodies.index(STRIKE_FOOT_BODY[data["meta"]["foot"]])

    # The ball (kick_clip.KickClip): in front of the striking foot's toe at
    # the frame the foot moves fastest, the toe half a radius into it.
    strike = int(lin_vel[:, foot, :2].norm(dim=-1).argmax())
    toe = pos[strike, foot] + quat_apply(quat[strike, foot], torch.tensor([ANKLE_TO_TOE, 0.0, 0.0]))
    direction = lin_vel[strike, foot].clone()
    direction[2] = 0.0
    direction = direction / direction.norm()
    ball = toe + direction * (0.5 * ball_radius)

    # The stance the clip starts from (stance_gate.clip_stance_dx): left foot
    # minus right foot along the clip's first heading.
    left, right = bodies.index(FEET[0]), bodies.index(FEET[1])
    q0 = quat[0, root]
    yaw0 = torch.atan2(2 * (q0[0] * q0[3] + q0[1] * q0[2]), 1 - 2 * (q0[2] ** 2 + q0[3] ** 2))
    d = pos[0, left, :2] - pos[0, right, :2]
    stance_dx = torch.cos(yaw0) * d[0] + torch.sin(yaw0) * d[1]

    f32 = lambda x: x.numpy().astype(np.float32)  # noqa: E731
    arrays = {
        # booster_deploy's MotionLoader format
        "fps": np.array(data["fps"]),
        "joint_names": np.array(JOINTS),
        "body_names": np.array(bodies),
        "joint_pos": f32(data["joint_pos"]),
        "joint_vel": f32(data["joint_vel"]),
        "body_pos_w": f32(pos),
        "body_quat_w": f32(quat),
        "body_lin_vel_w": f32(lin_vel),
        "body_ang_vel_w": f32(data["body_ang_vel_w"]),
        # the kick
        "ball_pos_w": f32(ball),
        "ball_radius": np.array(ball_radius, dtype=np.float32),
        "strike_frame": np.array(strike),
        "foot": np.array(data["meta"]["foot"]),
        "stance_dx": np.array(float(stance_dx), dtype=np.float32),
        # where the ball goes, relative to the clip's first heading (rad; the aim adds to it)
        "kick_bearing": np.array(float(torch.atan2(
            -torch.sin(yaw0) * direction[0] + torch.cos(yaw0) * direction[1],
            torch.cos(yaw0) * direction[0] + torch.sin(yaw0) * direction[1])), dtype=np.float32),
        "future_frames": np.array(FUTURE_FRAMES),
        "policy_joint_names": np.array(POLICY_JOINTS),
        "default_joint_pos": DEFAULT_POS.astype(np.float32),
        **leg_chains(),
    }
    if blind:
        arrays["blind_ball_pos_b"] = f32(blind_ball_table(pos[:, root], quat[:, root], ball, ball_radius))
    return arrays


# --- the kick observation, from the npz alone -------------------------------------


class KickReference:
    """The clip laid onto the robot where a kick starts, and the 129 kick
    inputs at each step: what k1_walk.py's K1KickPolicy computes with mjlab,
    from the exported npz and torch only. Orientations are the robot's root
    (trunk) quaternion, w x y z, in whatever world frame the robot's IMU
    gives; only its heading at the kick's start and its motion since matter."""

    def __init__(self, npz: str | Path | dict):
        d = np.load(npz) if not isinstance(npz, dict) else npz
        t = lambda k: torch.as_tensor(np.asarray(d[k]), dtype=torch.float32)  # noqa: E731
        bodies = [str(b) for b in d["body_names"]]
        root = bodies.index(ROOT_BODY)
        policy_ids = torch.as_tensor([JOINTS.index(str(n)) for n in d["policy_joint_names"]])
        self.num_frames = int(d["joint_pos"].shape[0])
        self.future = tuple(int(k) for k in d["future_frames"])
        default = t("default_joint_pos")[policy_ids]
        self.ref_joint_pos = t("joint_pos")[:, policy_ids] - default  # (T, 20)
        self.ref_joint_vel = t("joint_vel")[:, policy_ids] * DOF_VEL_SCALE  # (T, 20)
        self.root_pos = t("body_pos_w")[:, root]  # (T, 3), the clip's world
        self.root_quat = t("body_quat_w")[:, root]  # (T, 4)
        self.ball_pos_w = t("ball_pos_w")
        self.ball_radius = float(d["ball_radius"])
        self.blind_ball = t("blind_ball_pos_b") if "blind_ball_pos_b" in d else None  # (T, 3)
        self.align_quat = torch.tensor([1.0, 0.0, 0.0, 0.0])
        self.align_pos = torch.zeros(3)

    def frame(self, t: int) -> int:
        return min(max(t, 0), self.num_frames - 1)  # the last frame repeats

    def start(self, root_quat: torch.Tensor, root_pos: torch.Tensor | None = None) -> torch.Tensor:
        """Lay the clip onto the robot (k1_walk.K1KickPolicy.start_kick): turn
        the clip's first heading onto the robot's and move its first root
        onto the robot's, on the floor. Returns where the ball goes, in the
        robot's world frame (root_pos None: the origin)."""
        root_pos = torch.zeros(3) if root_pos is None else root_pos
        self.align_quat = quat_mul(yaw_quat(root_quat), quat_conj(yaw_quat(self.root_quat[0])))
        self.align_pos = root_pos - quat_apply(self.align_quat, self.root_pos[0])
        self.align_pos[2] = 0.0
        ball = quat_apply(self.align_quat, self.ball_pos_w) + self.align_pos
        ball[2] = self.ball_radius
        return ball

    def ref_root_pos_w(self, t: int) -> torch.Tensor:
        """The reference root at clip frame t, in the robot's world frame."""
        return quat_apply(self.align_quat, self.root_pos[self.frame(t)]) + self.align_pos

    def observation(self, t: int, root_quat: torch.Tensor, ball_pos_b: torch.Tensor | None = None,
                    aim: float = 0.0) -> torch.Tensor:
        """The 129 kick inputs at clip frame t (k1_mjlab/kick.py kick_value):
        reference joints at the future frames, reference root orientation
        seen from the robot's root at the future frames, reference joint
        velocity now, the ball in the robot's root frame, the aim."""
        inv = quat_conj(root_quat)
        ref_pos = [self.ref_joint_pos[self.frame(t + k)] for k in self.future]
        ref_ori = [
            matrix_from_quat(quat_mul(inv, quat_mul(self.align_quat, self.root_quat[self.frame(t + k)])))[:, :2]
            .reshape(6)
            for k in self.future
        ]
        if ball_pos_b is None:  # a blind policy: what it was trained to be told
            if self.blind_ball is None:
                raise ValueError("no ball given, and the clip has no blind_ball_pos_b (not a blind policy)")
            ball_pos_b = self.blind_ball[self.frame(t)]
        aim_obs = torch.tensor([aim / AIM_REF, 0.0])
        return torch.cat([*ref_pos, *ref_ori, self.ref_joint_vel[self.frame(t)], ball_pos_b, aim_obs])


def actor_input(walk_history: torch.Tensor, kick: torch.Tensor | None,
                ball: torch.Tensor | None = None) -> torch.Tensor:
    """The exported actor's input: the walk history (690), the ball inputs (6,
    only for a policy that sees the ball), the kick inputs (129; None in walk
    mode, where they are 0) and the mode one-hot."""
    walk = [walk_history.reshape(-1)] + ([] if ball is None else [ball.reshape(-1)])
    if kick is None:
        return torch.cat([*walk, torch.zeros(KICK_DIM), torch.tensor([1.0, 0.0])])
    return torch.cat([*walk, kick.reshape(-1), torch.tensor([0.0, 1.0])])


# --- export ---------------------------------------------------------------------


def sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def export(checkpoint: str | Path, out: str | Path, clip: str | Path | None = None,
           walk_checkpoint: str | Path = CHECKPOINT) -> tuple[Path, Path]:
    """Write <out>/<name>_actor.pt and <out>/<clip>.npz. Checks that the
    exported actor in walk mode reproduces k1_walk.pt before writing, or, for
    a policy with its own walk ("own_walk"), that the kick inputs do not
    change its walk mode (the error against k1_walk.pt goes in the
    metadata)."""
    checkpoint, out = Path(checkpoint), Path(out)
    clip = Path(clip) if clip is not None else policy_clip(checkpoint)
    full = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = full["actor_state_dict"]
    blind, radius = bool(full.get("blind", False)), ball_radius_of(checkpoint)
    actor = GatedKickActor({k: v.float() for k, v in state.items()}).eval()

    own_walk = bool(full.get("own_walk", False))
    walk = torch.jit.load(str(walk_checkpoint), map_location="cpu").actor.eval()
    x = torch.randn(64, WALK_DIM)
    ball_dim = actor.walk_dim - WALK_DIM
    seen = torch.zeros(64, ball_dim)  # no ball: the walk alone
    loco = torch.tensor([[1.0, 0.0]]).repeat(64, 1)
    with torch.no_grad():
        walk_mode = torch.cat([x, seen, torch.randn(64, KICK_DIM), loco], 1)
        err = (actor(walk_mode) - walk(x)).abs().max().item()
        no_kick = torch.cat([x, seen, torch.zeros(64, KICK_DIM), loco], 1)
        gate_err = (actor(walk_mode) - actor(no_kick)).abs().max().item()
    if gate_err > 1e-6:
        raise RuntimeError(f"kick inputs change walk mode by {gate_err:.2e}: not a gated actor")
    if err > 1e-5 and not own_walk:
        raise RuntimeError(f"walk mode differs from {walk_checkpoint.name} by {err:.2e}: not a gated k1_walk actor")

    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "source": str(checkpoint.name),
        "source_sha256": sha256(checkpoint),
        "walk_policy_sha256": sha256(walk_checkpoint),
        "clip": clip.stem,
        "clip_sha256": sha256(clip),
        "input": {"walk": WALK_DIM, "ball": ball_dim, "kick": KICK_DIM, "mode": MODE_DIM,
                  "total": INPUT_DIM + ball_dim,
                  "mode_walk": [1.0, 0.0], "mode_kick": [0.0, 1.0]},
        "output": len(POLICY_JOINTS),
        "policy_joint_names": POLICY_JOINTS,
        "future_frames": list(FUTURE_FRAMES),
        "trained_ball_radius": radius,
        "ball_size": int(full.get("ball_size", 1)),
        "blind": blind,
        "own_walk": own_walk,
        "walk_mode_max_error": err,
    }
    actor_path = out / f"{checkpoint.stem}_actor.pt"
    scripted = torch.jit.script(actor)
    torch.jit.save(scripted, str(actor_path), _extra_files={"meta.json": json.dumps(meta, indent=2)})
    clip_path = out / f"{clip.stem}.npz"
    np.savez(clip_path, **clip_arrays(clip, radius, blind))
    return actor_path, clip_path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("checkpoint", nargs="?", default=str(KICK_POLICY),
                   help="a gated kick policy (default: policies/k1_kick.pt)")
    p.add_argument("--clip", help="its clip (.pt), if the policy does not name one")
    p.add_argument("--out", default="runs/export", help="output directory")
    args = p.parse_args()
    actor_path, clip_path = export(args.checkpoint, args.out, args.clip)
    print(f"wrote {actor_path}\nwrote {clip_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
