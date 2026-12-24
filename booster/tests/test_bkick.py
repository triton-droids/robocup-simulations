"""The B-Human kick environment (k1_mjlab/bkick.py).

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster/tests/test_bkick.py
"""

import math
import unittest

import bhuman_k1 as B
import numpy as np
import torch
from k1_mjlab.bkick import ACTOR_DIM, PRIVILEGED_DIM, uniform_log
from k1_mjlab.bkick_cfg import make_bkick_env_cfg
from k1_mjlab.bkick_train import KICK_CHECKPOINT, WALK_CHECKPOINT
from k1_mjlab.scripts.check_bkick import load_actor


def make_env(num_envs=4, **kwargs):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = make_bkick_env_cfg(**kwargs)
    cfg.scene.num_envs = num_envs
    cfg.seed = 0
    return ManagerBasedRlEnv(cfg, device="cpu")


class BKickTest(unittest.TestCase):
    def test_their_kick_kicks_here(self):
        """B-Human's trained kick, without noise or randomization: no falls,
        kicks with both feet, mostly where asked."""
        env = make_env(16, dr=False, noise=False, record=True)
        actor = load_actor(KICK_CHECKPOINT)
        term = env.command_manager.get_term("kick")
        obs, _ = env.reset()
        self.assertEqual(obs["actor"].shape, (16, ACTOR_DIM))
        self.assertEqual(obs["critic"].shape, (16, ACTOR_DIM + PRIVILEGED_DIM))
        falls = 0
        with torch.inference_mode():
            for _ in range(600):
                obs, rew, terminated, _, _ = env.step(actor(obs["actor"]))
                falls += int(terminated.sum())
                self.assertTrue(torch.isfinite(rew).all())
        env.close()
        kicks = [k for k in term.kicks if k["full_window"]]
        self.assertEqual(falls, 0)
        self.assertGreater(len(kicks), 10)
        self.assertLess(np.median([k["direction_error_deg"] for k in kicks]), 8.0)
        self.assertGreater(np.mean([k["speed"] for k in kicks if k["strong"]]), 3.5)
        self.assertTrue(0.1 < np.mean([k["right_foot"] for k in kicks]) < 0.9)

    def test_inputs_match_their_robot_code(self):
        """The 59 inputs equal bhuman_k1.kick_input (their WalkingEngine's
        layout) for the same simulator state."""
        env = make_env(2, dr=False, noise=False)
        actor = load_actor(KICK_CHECKPOINT)
        term = env.command_manager.get_term("kick")
        act = env.action_manager.get_term("joint_pos")
        model, data = B.make_bhuman_sim()
        bh = B.BHumanK1()
        obs, _ = env.reset()
        with torch.inference_mode():
            for step in range(60):
                previous_ball = term.last_ball_rel.clone()  # what the next observation calls the old ball
                obs, *_ = env.step(actor(obs["actor"]))
                if step % 20 != 19:
                    continue
                for e in range(2):
                    root, root_vel = (x[e].numpy() for x in term._free(term.robot))
                    ball, ball_vel = (x[e].numpy() for x in term._free(term.ball))
                    data.qpos[:] = np.concatenate([root, term.robot.data.joint_pos[e].numpy(), ball])
                    data.qvel[:] = np.concatenate([root_vel, term.robot.data.joint_vel[e].numpy(), ball_vel])
                    B.mujoco.mj_forward(model, data)
                    bh.t_base = float(act.phase[e])
                    bh.last_target[B.LEG] = act.clipped[e, :12].numpy() + B.OFFSET
                    bh.raw_freq = float(act.clipped[e, 12])
                    old = previous_ball[e].numpy().astype(float)
                    bh.old_ball = old * min(1.0, B.BALL_CLIP / max(np.linalg.norm(old), 1e-9))
                    bh.strong = bool(term.strong[e])
                    bh.imprecise = bool(term.allow_deviation[e])
                    bh.target_speed = float(term.target_speed()[e])
                    seen = B.ball_input(model, data, float(term.global_direction[e]))
                    near = seen.pos * min(1.0, B.BALL_CLIP / max(np.linalg.norm(seen.pos), 1e-9))
                    theirs = bh.kick_input(model, data, seen, near)
                    np.testing.assert_allclose(obs["actor"][e].numpy(), theirs, atol=3e-3)
        env.close()

    def test_training_env_runs_randomized(self):
        """The training config (noise, randomization, final stage): finite
        rewards and inputs; balls are replaced inside an episode."""
        env = make_env(8)
        actor = load_actor(KICK_CHECKPOINT)
        term = env.command_manager.get_term("kick")
        obs, _ = env.reset()
        mass = env.sim.model.body_mass[:, term._trunk_id]
        self.assertGreater(float(mass.max() - mass.min()), 0.1)
        with torch.inference_mode():
            for _ in range(300):
                obs, rew, *_ = env.step(actor(obs["actor"]))
                self.assertTrue(torch.isfinite(rew).all() and torch.isfinite(obs["critic"]).all())
        self.assertGreater(int(term.ball_reset_counter.sum()) + int(term.metrics["kicks"].sum()), 0)
        env.close()

    def test_plus_perception_and_friction(self):
        """Plus and rolling: the observed ball is 0-160 ms old (20-30 Hz, 0-100 ms late),
        its age changes within an episode, rolling balls go both ways along
        x, and joint friction is in the measured ranges."""
        env = make_env(64, rolling=True)
        actor = load_actor(KICK_CHECKPOINT)
        term = env.command_manager.get_term("kick")
        obs, _ = env.reset()
        self.assertTrue((term.perception[:, 0] <= 0.1).all() and (term.perception[:, 1] >= 1 / 30 - 1e-6).all())
        vx = term.last_ball_vel[:, 0]
        self.assertTrue((vx > 0.05).any() and (vx < -0.05).any())
        # Rolling balls: 1-2 m away at 0.8-1.8 m/s, coming closer.
        ball, vel = (x[:, :2] for x in term._free(term.ball))
        to_robot = term._free(term.robot)[0][:, :2] - ball
        distance, speed = to_robot.norm(dim=1), vel.norm(dim=1)
        rolling = (speed > 0.79) & (speed < 1.81) & (distance > 0.99) & (distance < 2.01) \
            & ((vel * to_robot).sum(dim=1) > 0.9 * speed * distance)
        self.assertGreater(int(rolling.sum()), 8)
        adr = term.robot.data.indexing.joint_v_adr
        roll = adr[[B.JOINTS.index(f"{s}_ankle_roll_joint") for s in ("left", "right")]]
        self.assertLessEqual(float(env.sim.model.dof_frictionloss[:, roll].max()), 0.5 + 1e-6)
        ages = []
        with torch.inference_mode():
            for _ in range(40):
                obs, rew, *_ = env.step(actor(obs["actor"]))
                ages.append(term.ball_age.clone())
        ages = torch.stack(ages)
        self.assertTrue(0 <= int(ages.min()) and int(ages.max()) <= 8)
        self.assertGreater(int((ages.max(dim=0).values > ages.min(dim=0).values).sum()), 32)
        self.assertTrue(torch.isfinite(rew).all())
        env.close()

    def test_checkpoints_load(self):
        """Both published networks load as 59-256-128-128-13 and give their
        ONNX file's output."""
        import onnxruntime as ort

        x = torch.randn(5, ACTOR_DIM) * 0.3
        for path in (KICK_CHECKPOINT, WALK_CHECKPOINT):
            self.assertEqual(load_actor(path)(x).shape, (5, 13))
        onnx = ort.InferenceSession(str(B.MODELS / "K1_kick_inner.onnx"), providers=["CPUExecutionProvider"])
        ours = load_actor(KICK_CHECKPOINT)(x).detach().numpy()
        np.testing.assert_allclose(ours, onnx.run(None, {"input": x.numpy()})[0], atol=1e-4)

    def test_dribble(self):
        """A dribble request: input 49 is 1 and the target speed input is the
        requested ball speed; the ball stays after a touch and is touched
        again; no kick is counted; the direction changes while the ball is
        dribbled; the velocity reward is 0 for a ball at rest, 1 on the
        request and negative the wrong way."""
        from k1_mjlab.bkick import BALL_FACTOR, DRIBBLE_SPEED, wrap

        # The kicks next to the dribbles follow the Receive rule.
        self.assertTrue(make_bkick_env_cfg(dribble=True).commands["kick"].control_touch)
        self.assertFalse(make_bkick_env_cfg(rolling=True).commands["kick"].control_touch)
        env = make_env(32, dribble=1.0, record=True)
        actor = load_actor(KICK_CHECKPOINT)
        term = env.command_manager.get_term("kick")
        obs, _ = env.reset()
        self.assertTrue(term.dribble.all() and not term.strong.any())
        self.assertTrue((obs["actor"][:, 49] == 1).all())
        speed = obs["actor"][:, 56] / BALL_FACTOR
        self.assertTrue((speed > DRIBBLE_SPEED[0] - 0.2).all() and (speed < DRIBBLE_SPEED[1] + 0.2).all())
        first_direction = term.global_direction.clone()
        ball_ids = term.ball_steps.clone()
        turned = torch.zeros(32, dtype=torch.bool)
        with torch.inference_mode():
            for step in range(450):
                obs, rew, *_ = env.step(actor(obs["actor"]))
                same_ball = term.ball_steps > ball_ids  # the ball was not replaced in this step
                turned |= same_ball & (torch.abs(wrap(term.global_direction - first_direction)) > 0.3) \
                    & (term.ball_steps > 150)
                first_direction = torch.where(same_ball, first_direction, term.global_direction)
                ball_ids = term.ball_steps.clone()
                self.assertTrue(torch.isfinite(rew).all())
        t = term.dribble_totals
        self.assertEqual(len(term.kicks), 0)
        self.assertEqual(float(term.metrics["kicks"].sum()), 0.0)
        self.assertGreater(t["touches"], 32)  # more touches than balls: the ball stays
        self.assertGreater(t["steps"], 2000)
        self.assertGreater(int(turned.sum()), 4)

        with torch.inference_mode():
            k = dict(term.kin)
            n = term.num_envs
            term.dribble[:] = True
            term.global_direction[:] = 0.5
            term.dribble_grace[:] = 0
            term.dribble_speed[:] = 0.6
            unit = torch.tensor([math.cos(0.5), math.sin(0.5), 0.0])
            k["ball_pos"] = torch.cat([k["origin"][:, :2] + 0.4, torch.zeros(n, 1)], dim=1)
            for factor, expected in ((0.0, 0.0), (1.0, 1.0)):
                k["ball_vel"] = (factor * 0.6 * unit).repeat(n, 1)
                term.ball_vel_smooth[:] = k["ball_vel"][:, :2]  # the rewards judge the smoothed velocity
                term._dribble_rewards(k)
                self.assertTrue(torch.allclose(term.rew["dribble_velocity"], torch.full((n,), expected), atol=1e-5))
                self.assertTrue(torch.allclose(term.rew["dribble_progress"], torch.full((n,), expected), atol=1e-5))
            k["ball_vel"] = (0.5 * 0.6 * unit).repeat(n, 1)  # half the speed: half the progress
            term.ball_vel_smooth[:] = k["ball_vel"][:, :2]
            term._dribble_rewards(k)
            self.assertTrue(torch.allclose(term.rew["dribble_progress"], torch.full((n,), 0.5), atol=1e-5))
            k["ball_vel"] = (-0.6 * unit).repeat(n, 1)
            term.ball_vel_smooth[:] = k["ball_vel"][:, :2]
            term._dribble_rewards(k)
            self.assertTrue((term.rew["dribble_velocity"] < -0.05).all())
            # Taps: the ball is at 0.9 and then 0.3 m/s, 0.6 on average: full reward.
            term.ball_vel_smooth[:] = (0.6 * unit[:2]).repeat(n, 1)
            k["ball_vel"] = (0.9 * unit).repeat(n, 1)
            term._dribble_rewards(k)
            self.assertTrue(torch.allclose(term.rew["dribble_velocity"], torch.ones(n), atol=1e-5))
            self.assertTrue(torch.allclose(term.rew["dribble_progress"], torch.ones(n), atol=1e-5))
            k["ball_vel"] = (-0.6 * unit).repeat(n, 1)
            term.ball_vel_smooth[:] = k["ball_vel"][:, :2]
            term._dribble_rewards(k)
            self.assertTrue((term.rew["dribble_velocity"] < -0.05).all())
            self.assertTrue(torch.allclose(term.rew["dribble_progress"], torch.full((n,), -1.0), atol=1e-5))
            term.dribble_grace[:] = 10  # just after a new direction: no penalty
            term._dribble_rewards(k)
            self.assertTrue((term.rew["dribble_velocity"] == 0).all() and (term.rew["dribble_progress"] == 0).all())
            term.dribble_grace[:] = 0
            k["ball_pos"] = torch.cat([k["origin"][:, :2] + 2.0, torch.zeros(n, 1)], dim=1)  # far: no reward
            term._dribble_rewards(k)
            self.assertTrue((term.rew["dribble_velocity"] == 0).all() and (term.rew["dribble_near"] == 0).all())
            # Near a dribbled ball the walk reward pays for the requested ball
            # speed and a margin; near a ball to kick, for 0.5 m/s.
            k = dict(term.kin)
            direction = term.global_direction - k["yaw"]
            term.close[:] = 0.0
            term.ball_rel[:] = torch.tensor([0.3, 0.0])
            term.filtered_ang_vel[:] = 0.0
            term.dribble_speed[:] = 0.8
            target = term._walk_target(k, direction)
            term.filtered_lin_vel[:, :2] = 0.9 * target / target.norm(dim=1, keepdim=True)
            paid = {}
            for dribble in (True, False):
                term.dribble[:] = dribble
                paid[dribble] = term._walk_speed_reward(k, torch.zeros(n), direction)
            self.assertTrue((paid[True] > paid[False] + 0.1).all(), (paid[True], paid[False]))
        env.close()

        # Without dribble requests nothing changes: input 49 stays 0.
        env = make_env(8, rolling=True)
        obs, _ = env.reset()
        self.assertTrue((obs["actor"][:, 49] == 0).all())
        self.assertFalse(env.command_manager.get_term("kick").dribble.any())
        env.close()

    def test_control_touch(self):
        """Receive: a touch that does not make a moving ball faster is a
        control touch and the ball stays, so every counted kick of a moving
        ball made it faster. Without it (Rolling) no touch is a control touch."""
        from k1_mjlab.bkick import CONTROL_MARGIN, ROLLING_KICK_SPEED

        actor = load_actor(KICK_CHECKPOINT)
        for receive in (True, False):
            env = make_env(48, rolling=True, receive=receive, record=True)
            term = env.command_manager.get_term("kick")
            obs, _ = env.reset()
            with torch.inference_mode():
                for _ in range(400):
                    obs, rew, *_ = env.step(actor(obs["actor"]))
                    self.assertTrue(torch.isfinite(rew).all())
            env.close()
            moving = [k for k in term.kicks if k["ball_speed_before"] > ROLLING_KICK_SPEED]
            self.assertGreater(len(moving), 10)
            slower = [k for k in moving if k["speed"] < k["ball_speed_before"] + CONTROL_MARGIN]
            if receive:
                self.assertGreater(term.control_total, 0)
                self.assertEqual(len(slower), 0)
                self.assertGreater(sum(k["control_touches"] > 0 for k in term.kicks), 0)
            else:
                self.assertEqual(term.control_total, 0)
                self.assertGreater(len(slower), 0)

    def test_training_starts_from_a_run_of_ours(self):
        """$K1_BKICK_INIT takes a checkpoint saved by one of our runs: the next
        run's actor, critic and action noise are that checkpoint's, not
        B-Human's."""
        import os
        import tempfile
        from dataclasses import asdict
        from unittest import mock

        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

        task = "Booster-K1-BKick-Rolling"
        env = RslRlVecEnvWrapper(make_env(plus=True, rolling=True), clip_actions=None)
        runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
        agent = asdict(load_rl_cfg(task))
        with tempfile.TemporaryDirectory() as tmp:
            first = runner_cls(env, agent, log_dir=None, device="cpu")
            theirs = {k: v.clone() for k, v in first.alg.actor.state_dict().items()}
            with torch.no_grad():
                for net in (first.alg.actor, first.alg.critic):
                    for param in net.parameters():
                        param.add_(0.01)
            path = os.path.join(tmp, "model_0.pt")
            first.save(path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            with mock.patch.dict(os.environ, {"K1_BKICK_INIT": path}):
                second = runner_cls(env, agent, log_dir=None, device="cpu")
        for part, net in (("actor_state_dict", second.alg.actor), ("critic_state_dict", second.alg.critic)):
            for name, value in net.state_dict().items():
                self.assertTrue(torch.equal(value, saved[part][name]), (part, name))
        self.assertTrue(any(not torch.equal(v, theirs[k]) for k, v in second.alg.actor.state_dict().items()))
        env.close()

    def test_uniform_log(self):
        d = uniform_log(20000, 0.4, 1.5, "cpu")
        self.assertGreaterEqual(float(d.min()), 0.4)
        self.assertLessEqual(float(d.max()), 0.4 + 1.1 / 0.994 + 1e-6)
        self.assertTrue(0.7 < float(d.median()) < 0.95)
        self.assertAlmostEqual(math.sqrt(2 * 0.3 * 20.0), 3.46, places=2)


if __name__ == "__main__":
    unittest.main()
