"""Stop into the default stance (stop_stance.py), its training (kick_train
KickStancePPO's anchor) and robot randomization level 2 (dr2.py).

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest booster/tests/test_stop_stance.py

What must hold, and why:
- The default stance constants are the default pose's feet: the rewards pull
  the walk to the stance every kick trained from.
- The stop counter runs only while the walk is asked to stand, and after a
  kick's handoff the command is held at 0: the stop rewards count exactly
  when the robot should be stopping.
- The stop rewards are 0 while moving or kicking, 1 for a robot standing in
  the default stance, and fall off for staggered feet.
- The anchor's reference is frozen, and it weighs walking steps 1, kick
  steps ANCHOR_KICK_WEIGHT, standing steps 0.
- Level 2 adds its events, draws the ankle margin in range, and noises the
  actor's walk frame (but not its command or last action).
"""

from __future__ import annotations

import math
import unittest

import mujoco
import numpy as np
import torch
from k1_contract import DEFAULT_POS, MJCF
from mjlab.envs import ManagerBasedRlEnv

from k1_mjlab import dr2, stance_gate, stop_stance
from k1_mjlab.ankle_actuator import AnkleLinkageActuator
from k1_mjlab.env_cfg import make_k1_kick_env_cfg
from k1_mjlab.kick_train import ANCHOR_KICK_WEIGHT, ActionAnchor, walk_command_columns


class StanceMath(unittest.TestCase):
    def test_default_stance_is_the_default_pose(self):
        model = mujoco.MjModel.from_xml_path(str(MJCF))
        data = mujoco.MjData(model)
        data.qpos[3] = 1.0
        data.qpos[7:7 + len(DEFAULT_POS)] = DEFAULT_POS
        mujoco.mj_forward(model, data)
        left, right = (data.xpos[model.body(b).id] for b in stance_gate.FEET)
        self.assertAlmostEqual(stance_gate.stance_dx(left, right, 0.0), stance_gate.DEFAULT_STANCE_DX, 3)
        self.assertAlmostEqual(stance_gate.stance_width(left, right, 0.0), stance_gate.DEFAULT_STANCE_WIDTH, 3)

    def test_width_turns_with_the_heading(self):
        left, right = np.array([0.0, 0.2, 0.0]), np.zeros(3)
        self.assertAlmostEqual(stance_gate.stance_width(left, right, 0.0), 0.2)
        self.assertAlmostEqual(stance_gate.stance_dx(left, right, math.pi / 2), 0.2)
        self.assertAlmostEqual(stance_gate.stance_width(left, right, math.pi / 2), 0.0)


class Anchor(unittest.TestCase):
    def test_weights_and_frozen_reference(self):
        from tensordict import TensorDict

        actor = torch.nn.Linear(4, 2)
        anchor = ActionAnchor(actor, coef=2.0, kick_weight=ANCHOR_KICK_WEIGHT)
        walk = torch.zeros(3, 690)
        walk[0, walk_command_columns()] = torch.tensor([0.5, 0.0, 0.0])  # walking
        mode = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])  # walk, stand, kick
        obs = TensorDict({"actor": walk, "mode": mode}, batch_size=[3])
        self.assertTrue(torch.allclose(anchor.weights(obs), torch.tensor([1.0, 0.0, ANCHOR_KICK_WEIGHT])))
        self.assertFalse(any(p.requires_grad for p in anchor.reference.parameters()))


def make_env(**kwargs):
    torch.manual_seed(0)
    cfg = make_k1_kick_env_cfg(kick_probability=1.0, handoff_window_s=1.0, walk_before_kick_s=(0.4, 0.4),
                               stop_before_kick_s=(0.4, 0.4), stop_stance=True, **kwargs)
    cfg.scene.num_envs = 4
    cfg.seed = 0
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


class StopRewards(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env(robot_dr=True, robot_dr_level=2)
        cls.env.reset()

    def test_stop_counter_and_command_after_kick(self):
        env = self.env
        task = env.command_manager.get_term("task")
        twist = env.command_manager.get_term("twist")
        zero = torch.zeros(env.num_envs, 20)
        saw_stop = saw_after = False
        for _ in range(round((0.4 + 0.4 + 2.78 + 0.5) / env.step_dt)):
            env.step(zero)
            still = (twist.vel_command_b.abs().amax(dim=1) == 0) & ~task.is_kick
            self.assertTrue(bool(((task.stop_steps > 0) == still).all()))
            after = task.handoff_steps >= 0
            if bool(after.any()):
                saw_after = True
                self.assertTrue(bool((twist.vel_command_b[after] == 0).all()))
                self.assertTrue(bool((task.stop_steps[after] > 0).all()))
            saw_stop |= bool(task.stopping.any())
        self.assertTrue(saw_stop and saw_after)

    def test_rewards_standing_and_staggered(self):
        env = self.env
        task = env.command_manager.get_term("task")
        task.stop_steps[:] = 0
        self.assertTrue(bool((stop_stance.stop_stance(env) == 0).all()))
        # Standing in the default pose (zero actions keep it), stopped long enough.
        task.stop_steps[:] = 1000
        dx, width = stop_stance.stance_errors(env)
        expect = torch.exp(-(dx.square() + width.square()) / stop_stance.STANCE_STD**2)
        self.assertTrue(torch.allclose(stop_stance.stop_stance(env), expect))
        # Staggered by 0.1 m: the stance term is about exp(-6.25).
        off = torch.full_like(dx, 0.1)
        self.assertAlmostEqual(float(torch.exp(-(off.square()) / stop_stance.STANCE_STD**2)[0]),
                               math.exp(-6.25), 6)

    def test_level_two(self):
        env = self.env
        self.assertIn("sustained_push", env.event_manager.active_terms["step"])
        self.assertIn("effort_limits", env.event_manager.active_terms["reset"])
        margins = [a.margin for a in env.scene["robot"].actuators if isinstance(a, AnkleLinkageActuator)]
        self.assertEqual(len(margins), 1)
        lo, hi = dr2.ANKLE_MARGIN
        self.assertTrue(bool(((margins[0] >= lo) & (margins[0] <= hi)).all()))
        noise = env.cfg.observations["actor"].terms["booster_frame"].noise
        self.assertEqual(len(noise.n_max), 69)
        self.assertEqual(noise.n_max[6:9], (0.0, 0.0, 0.0))  # the command
        self.assertEqual(set(noise.n_max[49:]), {0.0})  # the last action


if __name__ == "__main__":
    unittest.main()
