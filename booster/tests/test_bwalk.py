"""The B-Human walk environment (k1_mjlab/bwalk.py).

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster/tests/test_bwalk.py
"""

import unittest
from collections import deque

import bhuman_k1 as B
import numpy as np
import torch
from k1_mjlab.bwalk import (
    ACTOR_DIM,
    PRIVILEGED_DIM,
    mirror,
    mirror_actions,
    mirror_actor_obs,
    mirror_privileged_obs,
)
from k1_mjlab.bwalk_cfg import make_bwalk_env_cfg
from k1_mjlab.bwalk_train import WALK_CHECKPOINT
from k1_mjlab.scripts.check_bkick import load_actor


def make_env(num_envs=4, **kwargs):
    from mjlab.envs import ManagerBasedRlEnv

    cfg = make_bwalk_env_cfg(**kwargs)
    cfg.scene.num_envs = num_envs
    cfg.seed = 0
    return ManagerBasedRlEnv(cfg, device="cpu")


class BWalkTest(unittest.TestCase):
    def test_their_walk_walks_here(self):
        """B-Human's trained walk, without noise or randomization: no falls,
        follows forward, sideways and turn commands, stands on zero."""
        commands = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 1.0],
                                 [-0.5, 0.0, 0.0], [0.6, -0.2, -0.5]])
        env = make_env(len(commands), dr=False, noise=False)
        actor = load_actor(WALK_CHECKPOINT)
        term = env.command_manager.get_term("walk")
        obs, _ = env.reset()
        self.assertEqual(obs["actor"].shape, (len(commands), ACTOR_DIM))
        self.assertEqual(obs["critic"].shape, (len(commands), ACTOR_DIM + PRIVILEGED_DIM))
        term.set_command(commands)
        falls = 0
        with torch.inference_mode():
            for _ in range(300):
                obs, rew, terminated, _, _ = env.step(actor(obs["actor"]))
                falls += int(terminated.sum())
                self.assertTrue(torch.isfinite(rew).all())
        got = torch.cat([term.filtered_lin_vel[:, :2], term.filtered_ang_vel[:, 2:3]], dim=1)
        env.close()
        self.assertEqual(falls, 0)
        self.assertLess(float(got[0].abs().max()), 0.05)  # stands
        self.assertLess(float((got - commands).abs().max()), 0.2, got)

    def test_inputs_match_their_robot_code(self):
        """The 344 inputs equal bhuman_k1.walk_input (their WalkingEngine's
        layout) for the same simulator states, walking and standing."""
        commands = torch.tensor([[0.5, 0.1, 0.2], [0.0, 0.0, 0.0]])
        env = make_env(2, dr=False, noise=False)
        actor = load_actor(WALK_CHECKPOINT)
        term = env.command_manager.get_term("walk")
        act = env.action_manager.get_term("joint_pos")
        model, data = B.make_bhuman_sim()
        robots = [B.BHumanK1(), B.BHumanK1()]
        for bh in robots:
            bh.history = deque([np.zeros(B.FRAME, np.float32)] * B.HISTORY, maxlen=B.HISTORY)
        obs, _ = env.reset()
        term.set_command(commands)
        with torch.inference_mode():
            for step in range(25):
                obs, *_ = env.step(actor(obs["actor"]))
                for e, bh in enumerate(robots):
                    root, root_vel = (x[e].numpy() for x in term._free())
                    data.qpos[:B.NQ] = np.concatenate([root, term.robot.data.joint_pos[e].numpy()])
                    data.qvel[:B.NV] = np.concatenate([root_vel, term.robot.data.joint_vel[e].numpy()])
                    B.mujoco.mj_forward(model, data)
                    bh.t_base = float(act.phase[e])
                    bh.last_target[B.LEG] = act.clipped[e, :12].numpy() + B.OFFSET
                    bh.raw_freq = float(act.clipped[e, 12])
                    bh._push(model, data, init=False)
                    if step >= B.HISTORY:
                        theirs = bh.walk_input(model, data, commands[e].numpy(), walking=bool(commands[e].any()))
                        np.testing.assert_allclose(obs["actor"][e].numpy(), theirs, atol=3e-3)
        env.close()

    def test_mirror(self):
        """Mirroring twice gives the original; their walk, trained with the
        symmetry loss, answers a mirrored input with the mirrored action."""
        x, p, a = torch.randn(5, ACTOR_DIM), torch.rand(5, PRIVILEGED_DIM), torch.randn(5, 13)
        self.assertTrue(torch.allclose(mirror_actor_obs(mirror_actor_obs(x)), x))
        self.assertTrue(torch.allclose(mirror_privileged_obs(mirror_privileged_obs(p)), p, atol=1e-6))
        self.assertTrue(torch.allclose(mirror_actions(mirror_actions(a)), a))
        commands = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.4, 0.0], [0.0, 0.0, 1.0], [0.6, -0.2, -0.5]])
        env = make_env(len(commands), dr=False, noise=False)
        actor = load_actor(WALK_CHECKPOINT)
        obs, _ = env.reset()
        env.command_manager.get_term("walk").set_command(commands)
        asymmetry, size = [], []
        with torch.inference_mode():
            for step in range(100):
                action = actor(obs["actor"])
                if step >= 50:
                    asymmetry.append((actor(mirror_actor_obs(obs["actor"])) - mirror_actions(action)).abs().mean())
                    size.append(action.abs().mean())
                obs, *_ = env.step(action)
            from tensordict import TensorDict

            both, actions = mirror(env, TensorDict(obs, batch_size=[len(commands)]), action)
        env.close()
        self.assertEqual(both["actor"].shape, (2 * len(commands), ACTOR_DIM))
        self.assertEqual(both["critic"].shape, (2 * len(commands), ACTOR_DIM + PRIVILEGED_DIM))
        self.assertEqual(actions.shape, (2 * len(commands), 13))
        ratio = float(torch.stack(asymmetry).mean()) / float(torch.stack(size).mean())
        self.assertLess(ratio, 0.25, ratio)

    def test_training_env_runs_randomized(self):
        """The training config (noise, randomization, pushes): finite rewards
        and inputs; the trunk mass varies; pushes and stand commands occur."""
        env = make_env(16)
        actor = load_actor(WALK_CHECKPOINT)
        term = env.command_manager.get_term("walk")
        obs, _ = env.reset()
        mass = env.sim.model.body_mass[:, term._trunk_id]
        self.assertGreater(float(mass.max() - mass.min()), 0.1)
        pushed = False
        with torch.inference_mode():
            for _ in range(300):
                obs, rew, *_ = env.step(actor(obs["actor"]))
                self.assertTrue(torch.isfinite(rew).all() and torch.isfinite(obs["critic"]).all())
                pushed |= bool(term.push_force.abs().sum() > 0)
        self.assertTrue(pushed)
        self.assertGreater(term.kick_count, 0)
        self.assertGreater(float(term.commands.abs().sum()), 0.0)
        env.close()

    def test_rough_ground(self):
        """Rough ground: the height map agrees with the simulator's ground
        (rays), heights stay within their +-5 cm, a robot starts on the ground
        under it, their walk walks there, and a robot far in the border is
        moved to the opposite border."""
        import mujoco
        import numpy as np
        from k1_mjlab.rough import BORDER, COLS, PATCH, ROWS

        commands = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        env = make_env(len(commands), dr=False, noise=False, rough=True)
        term = env.command_manager.get_term("walk")
        self.assertFalse(term.ground.flat)
        self.assertLessEqual(float(term.ground.grid.abs().max()), 0.0501)
        model = env.sim.mj_model
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        rng, errors, hit = np.random.default_rng(0), [], np.zeros(1, dtype=np.int32)
        for _ in range(400):  # inside the patches, away from the steps between them
            cell = rng.integers(0, [ROWS, COLS])
            xy = (cell + rng.uniform(0.05, 0.95, 2)) * PATCH - 0.5 * np.array([ROWS, COLS]) * PATCH
            distance = mujoco.mj_ray(model, data, np.array([*xy, 2.0]), np.array([0.0, 0.0, -1.0]), None, 1, -1, hit)
            errors.append(abs(float(term.ground(torch.tensor(xy, dtype=torch.float))) - (2.0 - distance)))
        self.assertLess(float(np.mean(errors)), 0.002)
        self.assertGreater(float(term.ground.grid.std()), 0.005)  # not flat

        actor = load_actor(WALK_CHECKPOINT)
        obs, _ = env.reset()
        self.assertLess(float((term.kin["height"] - term.kin["height"].mean()).abs().max()), 0.03)
        term.set_command(commands)
        falls = 0
        with torch.inference_mode():
            for _ in range(300):
                obs, rew, terminated, _, _ = env.step(actor(obs["actor"]))
                falls += int(terminated.sum())
                self.assertTrue(torch.isfinite(rew).all())
            self.assertLessEqual(falls, 1)
            self.assertGreater(float(term.filtered_lin_vel[2, 0]), 0.7)
            # Far in the border: moved to the other side, and it walks on.
            robot = env.scene["robot"]
            adr = robot.data.indexing.free_joint_q_adr
            edge = 0.5 * ROWS * PATCH[0]
            robot.data.data.qpos[0, adr[0]] = edge + 0.8 * BORDER
            robot.data.data.qpos[0, adr[2]] = 0.55
            obs, *_ = env.step(actor(obs["actor"]))
            x = float(robot.data.data.qpos[0, adr[0]])
            self.assertTrue(-edge - BORDER < x < -edge, x)
            for _ in range(50):
                obs, rew, terminated, _, _ = env.step(actor(obs["actor"]))
                self.assertFalse(bool(terminated[0]))
        env.close()

    def test_training_starts_from_their_walk_and_chains(self):
        """Training starts from K1_walk.pth with the symmetry extension on,
        one iteration runs, and $K1_BWALK_INIT takes a checkpoint of ours."""
        import os
        import tempfile
        from dataclasses import asdict
        from unittest import mock

        from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
        from mjlab.tasks.registry import load_rl_cfg, load_runner_cls

        task = "Booster-K1-BWalk-Plus"
        env = RslRlVecEnvWrapper(make_env(plus=True), clip_actions=None)
        runner_cls = load_runner_cls(task) or MjlabOnPolicyRunner
        agent = asdict(load_rl_cfg(task))
        theirs = torch.load(WALK_CHECKPOINT, map_location="cpu", weights_only=False)["model"]
        with tempfile.TemporaryDirectory() as tmp:
            first = runner_cls(env, agent, log_dir=None, device="cpu")
            self.assertIsNotNone(first.alg.symmetry)
            layers = [m for m in first.alg.actor.modules() if isinstance(m, torch.nn.Linear)]
            self.assertTrue(torch.equal(layers[0].weight, theirs["actor.0.weight"]))
            critic = [m for m in first.alg.critic.modules() if isinstance(m, torch.nn.Linear)]
            self.assertTrue(torch.equal(critic[0].weight, theirs["critic.0.weight"]))
            first.learn(num_learning_iterations=1)
            self.assertFalse(torch.equal(layers[0].weight, theirs["actor.0.weight"]))
            path = os.path.join(tmp, "model_0.pt")
            first.save(path)
            saved = torch.load(path, map_location="cpu", weights_only=False)
            with mock.patch.dict(os.environ, {"K1_BWALK_INIT": path}):
                second = runner_cls(env, agent, log_dir=None, device="cpu")
        for part, net in (("actor_state_dict", second.alg.actor), ("critic_state_dict", second.alg.critic)):
            for name, value in net.state_dict().items():
                self.assertTrue(torch.equal(value, saved[part][name]), (part, name))
        env.close()


if __name__ == "__main__":
    unittest.main()
