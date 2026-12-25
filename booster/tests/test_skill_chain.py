"""skill_chain.py: the skills get what they were trained on, and the chain switches."""

import sys
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import skill_chain as S
from bhuman_k1 import STAND_POSE
from k1_ankle import limit_torques
from k1_contract import DEFAULT_POS, EFFORT_LIMIT, KD, KP
from k1_walk import NQ, K1WalkPolicy, reset_robot


class SkillChainTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model, cls.data = S.make_sim(ball=True, ball_size=S.BALL_SIZE)

    def test_networks_equal_the_checkpoints(self):
        from k1_mjlab.scripts.check_bkick import load_actor

        x = np.random.default_rng(0).normal(size=59).astype(np.float32)
        for path in (S.DRIBBLE_POLICY, S.KICK_POLICY):
            with torch.no_grad():
                want = load_actor(path)(torch.as_tensor(x)[None])[0].numpy()
            np.testing.assert_allclose(S.Mlp(path)(x), want, atol=1e-4)

    def test_ankle_limits_equal_k1_ankle(self):
        rng, limits = np.random.default_rng(0), S.AnkleLimits()
        for _ in range(300):
            q, tau = rng.uniform(-0.9, 0.9, 22), rng.uniform(-60, 60, 22)
            got = tau.tolist()
            limits(got, q.tolist())
            np.testing.assert_allclose(got, limit_torques(tau, q), atol=1e-6)

    def test_ball_skill_inputs_equal_the_training_env(self):
        """The 59 inputs, in the training environment's own state, against its
        own observation (k1_mjlab/bkick.py), for a dribble and for a kick."""
        from k1_mjlab.bkick_cfg import make_bkick_env_cfg
        from k1_mjlab.scripts.check_bkick import load_actor
        from mjlab.envs import ManagerBasedRlEnv

        for skill, share in ((S.DRIBBLE, 1.0), (S.KICK, 0.0)):
            cfg = make_bkick_env_cfg(final=True, dr=False, noise=False, dribble=share)
            cfg.scene.num_envs, cfg.seed = 1, 0
            env = ManagerBasedRlEnv(cfg, device="cpu")
            actor = load_actor(S.DRIBBLE_POLICY)
            obs, _ = env.reset()
            term = env.command_manager.get_term("kick")
            with torch.inference_mode():
                for _ in range(10):
                    obs, *_ = env.step(actor(obs["actor"]))
            term.strong[:] = skill == S.KICK
            want = obs["actor"][0].numpy().copy()
            robot, ball = (e[0].numpy() for e in (term._free(term.robot)[0], term._free(term.ball)[0]))
            data = mujoco.MjData(self.model)
            entity = term.robot.data
            data.qpos[:7], data.qpos[7:NQ] = robot, entity.joint_pos[0].numpy()
            data.qpos[NQ:NQ + 7] = ball
            data.qvel[:6], data.qvel[6:28] = term._free(term.robot)[1][0].numpy(), entity.joint_vel[0].numpy()
            mujoco.mj_forward(self.model, data)
            skills = S.BallSkills()
            seen: dict = {}
            skills.nets = {skill: lambda x, seen=seen: (seen.update(x=x), np.zeros(13))[1]}
            skills.start(self.model, data)
            skills.phase = float(term.action.phase[0])
            skills.action = term.action.clipped[0].numpy().copy()
            skills.last_ball = want[57:59] * 10
            view = S.BallView(term.ball_rel[0].numpy(), term.ball_vel_rel[0].numpy(), float(term.direction[0]))
            skills.step(skill, self.model, data, view)
            env.close()
            # Not compared: strong, "imprecise allowed" and the target speed, drawn per ball in training.
            same = [i for i in range(59) if i not in (48, 50, 56)]
            np.testing.assert_allclose(seen["x"][same], want[same], atol=2e-3, err_msg=skill)
            self.assertEqual(seen["x"][49], float(skill == S.DRIBBLE))
            self.assertEqual(want[49], float(skill == S.DRIBBLE))

    def test_walk_is_booster_walk(self):
        """Before the first switch the chain is k1_walk.pt with its own gains."""
        reset_robot(self.model, self.data)
        chain, walk = S.Chain(), K1WalkPolicy()
        ball = S.BallView(np.array([3.0, 0.0]), np.zeros(2), 0.0)
        for _ in range(3):
            target, kp, kd, limit = chain.step(self.model, self.data, ball, np.array([3.0, 0.0]), np.array([1.0, 0.0]))
            np.testing.assert_array_equal(target, walk.step(self.data, S.approach_command(ball)))
        for got, want in ((kp, KP), (kd, KD), (limit, EFFORT_LIMIT)):
            np.testing.assert_array_equal(got, want)

    def test_switch_blends(self):
        """No jump in the targets when the ball skills take over."""
        reset_robot(self.model, self.data)
        chain = S.Chain(blend_s=0.2)
        chain.ball_skills.nets = {S.DRIBBLE: lambda x: np.zeros(13)}  # its target is then STAND_POSE
        far, near = (S.BallView(np.array([d, 0.0]), np.zeros(2), 0.0) for d in (3.0, 0.5))
        axis = np.array([1.0, 0.0])
        for _ in range(S.HISTORY):
            before = chain.step(self.model, self.data, far, axis * 3, axis)[0]
        steps = [chain.step(self.model, self.data, near, axis * 0.5, axis)[0] for _ in range(chain.blend_steps + 1)]
        self.assertEqual(chain.skill, S.DRIBBLE)
        whole = np.abs(STAND_POSE - DEFAULT_POS).max()
        self.assertLess(np.abs(steps[0] - before).max(), 0.5 * whole)
        np.testing.assert_allclose(steps[-1], STAND_POSE, atol=1e-6)

    def test_whole_chain(self):
        r = S.run_episode(self.model, self.data, S.Chain(), seed=3)
        self.assertEqual(r["reached"], [S.DRIBBLE, S.KICK, S.STAND])
        self.assertFalse(r["fell"])
        self.assertTrue(r["kicked"])

    def test_same_seed_same_episode(self):
        chain = S.Chain()
        a, b = (S.run_episode(self.model, self.data, chain, seed=5, match=True, max_s=6.0) for _ in range(2))
        self.assertEqual(a, b)


@unittest.skipUnless(S.FEASIBILITY.exists(), "no feasibility functions")
class FeasibilityTest(unittest.TestCase):
    def test_scores_are_probabilities(self):
        f = S.Feasibility()
        for skill in (S.DRIBBLE, S.KICK):
            history = f.params[f"{skill}/mean"].reshape(S.HISTORY, -1)
            self.assertTrue(0.0 < f(skill, history) < 1.0)
            self.assertTrue(0.0 < f.threshold(skill) < 1.0)


if __name__ == "__main__":
    unittest.main()
