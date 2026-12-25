"""The exported kick (k1_export.py) is the kick that runs in simulation.

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest booster/tests/test_k1_export.py

What must hold, and why:
- k1_export.py repeats some of k1_mjlab's numbers so it needs no mjlab; they
  must stay equal.
- The exported actor in walk mode is k1_walk.pt, whatever the kick inputs
  hold; in kick mode it is k1_walk.py's gated_forward (the network the kick
  was measured with in MuJoCo).
- The npz holds the clip as KickClip reads it, in booster_deploy's
  MotionLoader format, with the same ball, strike frame and stance.
- KickReference (torch only) computes the same 129 kick inputs as
  K1KickPolicy (mjlab), and the same ball placement.
- Closed loop: a kick run with the exported files alone follows the same
  trajectory in MuJoCo as K1KickPolicy.
"""

from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import k1_export as E
import mujoco
import numpy as np
import torch
from k1_contract import CHECKPOINT, KICK_POLICY, POLICY_DT
from k1_walk import NQ, K1KickPolicy, fallen, make_sim, pd_step


def exported():
    """Export policies/k1_kick.pt once into a temporary directory."""
    if not hasattr(exported, "files"):
        exported.tmp = tempfile.TemporaryDirectory()
        exported.files = E.export(KICK_POLICY, exported.tmp.name)
    return exported.files


class ExportedKickPolicy(K1KickPolicy):
    """K1KickPolicy whose network and kick inputs come from the exported
    files only: what the robot-side policy does."""

    def __init__(self, actor_path: Path, clip_path: Path):
        super().__init__(str(KICK_POLICY))
        self.actor_ts = torch.jit.load(str(actor_path), map_location="cpu").eval()
        self.ref = E.KickReference(clip_path)

    def start_kick(self, model, data) -> None:
        super().start_kick(model, data)
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        self.ref.start(f32(data.qpos[3:7]), f32(data.qpos[:3]))

    def infer(self, data, history):
        if not self.kicking:
            return self.actor_ts(E.actor_input(history, None))
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        root_pos, root_quat = f32(data.qpos[:3]), f32(data.qpos[3:7])
        ball_b = E.quat_apply_inverse(root_quat, f32(data.qpos[NQ:NQ + 3]) - root_pos)
        kick = self.ref.observation(self.clip_t, root_quat, ball_b)
        return self.actor_ts(E.actor_input(history, kick))


class ConstantsTest(unittest.TestCase):
    def test_match_k1_mjlab(self):
        from k1_mjlab import ball, kick, kick_clip, stance_gate

        self.assertEqual(E.FUTURE_FRAMES, kick.FUTURE_FRAMES)
        self.assertEqual(E.KICK_DIM, kick.KICK_ACTOR_DIM)
        self.assertEqual(E.MODE_DIM, kick.MODE_DIM)
        self.assertAlmostEqual(E.AIM_REF, kick.AIM_REF)
        self.assertEqual(E.BALL_RADIUS, ball.BALL_RADIUS)
        self.assertEqual(E.ANKLE_TO_TOE, kick_clip.ANKLE_TO_TOE)
        self.assertEqual(E.STRIKE_FOOT_BODY, kick_clip.STRIKE_FOOT_BODY)
        self.assertEqual(E.FEET, stance_gate.FEET)
        self.assertEqual(E.ROOT_BODY, kick_clip.TRACKED_BODIES[0])

    def test_quaternion_math_matches_mjlab(self):
        from mjlab.utils.lab_api import math as M

        g = torch.Generator().manual_seed(0)
        q = torch.randn(32, 4, generator=g)
        q = q / q.norm(dim=-1, keepdim=True)
        r = torch.randn(32, 4, generator=g)
        r = r / r.norm(dim=-1, keepdim=True)
        v = torch.randn(32, 3, generator=g)
        for ours, theirs in [
            (E.quat_mul(q, r), M.quat_mul(q, r)),
            (E.quat_conj(q), M.quat_inv(q)),
            (E.quat_apply(q, v), M.quat_apply(q, v)),
            (E.quat_apply_inverse(q, v), M.quat_apply_inverse(q, v)),
            (E.yaw_quat(q), M.yaw_quat(q)),
            (E.matrix_from_quat(q), M.matrix_from_quat(q)),
        ]:
            torch.testing.assert_close(ours, theirs, atol=1e-6, rtol=1e-5)


class ActorTest(unittest.TestCase):
    def setUp(self):
        actor_path, _ = exported()
        self.actor = torch.jit.load(str(actor_path), map_location="cpu").eval()
        self.walk = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor.eval()
        self.ref = K1KickPolicy(str(KICK_POLICY))
        self.g = torch.Generator().manual_seed(1)

    def test_meta(self):
        actor_path, _ = exported()
        extra = {"meta.json": ""}
        torch.jit.load(str(actor_path), map_location="cpu", _extra_files=extra)
        meta = json.loads(extra["meta.json"])
        self.assertEqual(meta["clip"], "kick_R_p000_t01_swing15")
        self.assertEqual(meta["input"]["total"], E.INPUT_DIM)
        self.assertEqual(E.INPUT_DIM, 821)

    def test_walk_mode_is_k1_walk(self):
        h = torch.randn(16, E.WALK_DIM, generator=self.g)
        kick = 5 * torch.randn(16, E.KICK_DIM, generator=self.g)  # ignored by the gate
        x = torch.cat([h, kick, torch.tensor([[1.0, 0.0]]).repeat(16, 1)], dim=1)
        with torch.no_grad():
            torch.testing.assert_close(self.actor(x), self.walk(h), atol=1e-5, rtol=1e-5)
            one = E.actor_input(h[0], None)
            torch.testing.assert_close(self.actor(one), self.walk(h[0]), atol=1e-5, rtol=1e-5)

    def test_kick_mode_is_gated_forward(self):
        for _ in range(8):
            h = torch.randn(E.WALK_DIM, generator=self.g)
            kick = torch.randn(E.KICK_DIM, generator=self.g)
            with torch.no_grad():
                ours = self.actor(E.actor_input(h, kick))
                theirs = self.ref.gated_forward(h[None], kick[None])[0]
            torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-5)

    def test_kick_inputs_matter_in_kick_mode(self):
        h = torch.randn(E.WALK_DIM, generator=self.g)
        with torch.no_grad():
            a = self.actor(E.actor_input(h, torch.zeros(E.KICK_DIM)))
            b = self.actor(E.actor_input(h, torch.ones(E.KICK_DIM)))
        self.assertGreater((a - b).abs().max().item(), 1e-3)


class ClipTest(unittest.TestCase):
    def setUp(self):
        from k1_mjlab.kick_clip import TRACKED_BODIES, KickClip

        from k1_contract import JOINTS

        _, clip_path = exported()
        self.npz = np.load(clip_path)
        self.clip = KickClip(E.policy_clip(KICK_POLICY), JOINTS, [], TRACKED_BODIES, "cpu")
        self.bodies = [str(b) for b in self.npz["body_names"]]
        self.tracked = [self.bodies.index(b) for b in TRACKED_BODIES]

    def test_motion_loader_format(self):
        for key in ("fps", "joint_names", "body_names", "joint_pos", "joint_vel", "body_pos_w",
                    "body_quat_w", "body_lin_vel_w", "body_ang_vel_w"):
            self.assertIn(key, self.npz.files)
        self.assertEqual(int(self.npz["fps"]), round(1 / POLICY_DT))
        self.assertFalse(any(self.npz[k].dtype == object for k in self.npz.files))  # no pickle

    def test_same_clip_as_kick_clip(self):
        n = self.npz
        torch.testing.assert_close(torch.from_numpy(n["joint_pos"]), self.clip.joint_pos)
        torch.testing.assert_close(torch.from_numpy(n["joint_vel"]), self.clip.joint_vel)
        torch.testing.assert_close(torch.from_numpy(n["body_pos_w"][:, self.tracked]), self.clip.body_pos_w)
        torch.testing.assert_close(torch.from_numpy(n["body_quat_w"][:, self.tracked]), self.clip.body_quat_w)
        torch.testing.assert_close(torch.from_numpy(n["ball_pos_w"]), self.clip.ball_pos_w, atol=1e-6, rtol=0)
        self.assertEqual(int(n["strike_frame"]), self.clip.strike_frame)
        self.assertEqual(str(n["foot"]), self.clip.foot)

    def test_stance(self):
        from k1_mjlab import stance_gate

        self.assertAlmostEqual(float(self.npz["stance_dx"]), stance_gate.clip_stance_dx(self.clip), places=5)


class KickObservationTest(unittest.TestCase):
    def test_same_inputs_and_ball_as_k1_kick_policy(self):
        """Through a whole kick in MuJoCo, from a robot turned away from the
        world axes: KickReference's inputs and ball equal K1KickPolicy's."""
        actor_path, clip_path = exported()
        model, data = make_sim(ball=True)
        yaw = math.radians(70.0)
        data.qpos[3:7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
        data.qpos[:2] = [0.4, -0.3]
        mujoco.mj_forward(model, data)
        policy = K1KickPolicy(str(KICK_POLICY))
        ref = E.KickReference(clip_path)
        f32 = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32)  # noqa: E731
        for _ in range(round(1.0 / POLICY_DT)):
            pd_step(model, data, policy.step(data, (0.0, 0.0, 0.0)))
        policy.start_kick(model, data)
        ball = ref.start(f32(data.qpos[3:7]), f32(data.qpos[:3]))
        torch.testing.assert_close(ball, f32(data.qpos[NQ:NQ + 3]), atol=1e-5, rtol=0)
        while policy.kicking:
            root_pos, root_quat, ball_w = f32(data.qpos[:3]), f32(data.qpos[3:7]), f32(data.qpos[NQ:NQ + 3])
            theirs = policy.kick_observation(root_pos[None], root_quat[None], ball_w[None])[0]
            ours = ref.observation(policy.clip_t, root_quat, E.quat_apply_inverse(root_quat, ball_w - root_pos))
            torch.testing.assert_close(ours, theirs, atol=1e-5, rtol=1e-5)
            pd_step(model, data, policy.step(data, (0.0, 0.0, 0.0)))


class ClosedLoopTest(unittest.TestCase):
    def test_exported_kick_follows_k1_kick_policy(self):
        """Stand 1 s, kick, stand 1 s, both ways from the same state: the
        exported files alone give the same robot motion and ball."""
        actor_path, clip_path = exported()
        runs = []
        for policy in (K1KickPolicy(str(KICK_POLICY)), ExportedKickPolicy(actor_path, clip_path)):
            model, data = make_sim(ball=True)
            for _ in range(round(1.0 / POLICY_DT)):
                pd_step(model, data, policy.step(data, (0.0, 0.0, 0.0)))
            policy.start_kick(model, data)
            qpos = []
            for _ in range(policy.clip.num_frames + round(1.0 / POLICY_DT)):
                pd_step(model, data, policy.step(data, (0.0, 0.0, 0.0)))
                qpos.append(data.qpos.copy())
            self.assertFalse(fallen(data))
            runs.append(np.array(qpos))
        ref, ours = runs
        self.assertLess(np.abs(ours - ref).max(), 1e-3)  # robot and ball, every step


if __name__ == "__main__":
    unittest.main()
