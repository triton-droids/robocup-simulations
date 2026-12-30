"""Walking to the ball and kicking it: chase.py, chase_train.py.

    K1_BALL_SIZE=3 PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m pytest booster/tests/test_chase.py

What must hold, and why:
- Time is a small price: a good shot beats a rushed one and a slow one, and
  both beat not kicking, which beats falling.
- Until the ball weights move, the widened network is the blind-stance policy.
- The steering rule brings the robot behind the ball, never through it.
- The belief is exact with perfect vision; with the K1's it is late and off by
  centimetres, and follows a ball that was moved but not a stray detection.
- Play episodes: no velocity command, no pay for standing, the ball inputs on
  until the kick is over; drive episodes: the ball inputs are 0 and every
  shared reward is as before.
"""

from __future__ import annotations

import math
import os
import unittest

os.environ.setdefault("K1_BALL_SIZE", "3")

import torch

import k1_mjlab
from k1_mjlab import chase
from k1_mjlab.chase_train import CHASE_START, ChaseAnchor, widen


def episode_return(seconds: float, error_deg: float | None = None, speed: float = 4.5, fell: bool = False) -> float:
    """The chase terms' undiscounted sum but progress, at the last level."""
    w = {k: weight for k, (_, weight) in chase.CHASE_TERMS.items()}
    total = w["time"] * chase.LEVELS[-1][1] * seconds + w["fell"] * fell
    if error_deg is not None:
        total += w["shot"] * float(chase.shot_value(torch.tensor(math.radians(error_deg)), torch.tensor(speed)))
    return total


class Rewards(unittest.TestCase):
    def test_time_is_a_small_price(self):
        good, slow, rushed = episode_return(8, 3), episode_return(15, 3), episode_return(5, 12)
        never, fall = episode_return(chase.NO_KICK_S), episode_return(5, fell=True)
        self.assertGreater(good, slow)
        self.assertGreater(slow, rushed)
        self.assertGreater(rushed, never)
        self.assertGreater(never, fall)
        self.assertAlmostEqual(good, 14.7, 1)
        self.assertGreater(episode_return(5, 3), good)  # but faster is better when as good

    def test_a_shot_the_wrong_way_or_a_dead_ball_pays_nothing(self):
        value = chase.shot_value(torch.tensor([math.pi, 0.0]), torch.tensor([4.0, 0.3]))
        self.assertTrue(bool((value.abs() < 1e-6).all()))


class Steering(unittest.TestCase):
    def test_a_point_robot_gets_behind_the_ball(self):
        """Integrated as commanded, from everywhere, without touching the ball."""
        torch.manual_seed(0)
        n, dt = 500, 0.02
        nominal = torch.tensor([0.31, -0.01])
        d, a = torch.rand(n) * 1.2 + 0.3, torch.rand(n) * 2 * math.pi
        ball = d[:, None] * torch.stack([torch.cos(a), torch.sin(a)], 1)
        goal = torch.rand(n) * 2 * math.pi - math.pi
        xy, yaw = torch.zeros(n, 2), torch.zeros(n)
        done, closest, least = torch.zeros(n, dtype=torch.bool), torch.full((n,), 9.0), torch.full((n,), 9.0)
        for _ in range(round(15 / dt)):
            rel, g = chase.turn(-yaw, ball - xy), chase.wrap(goal - yaw)
            off = rel - nominal
            w = chase.KICK_WINDOW
            done |= ((off[:, 0] > w["ahead"][0]) & (off[:, 0] < w["ahead"][1]) & (off[:, 1].abs() < w["left"][1])
                     & (chase.wrap(g - chase.KICK_DIR).abs() < w["yaw"]))
            cmd = chase.steer(rel, g, nominal) * ~done[:, None]
            xy, yaw = xy + chase.turn(yaw, cmd[:, :2]) * dt, yaw + cmd[:, 2] * dt
            closest = torch.minimum(closest, (ball - xy).norm(dim=1))
            least = torch.minimum(least, chase.distance_left(rel, g, nominal))
        self.assertGreater(float(done.float().mean()), 0.99)
        self.assertGreater(float(closest.min()), 0.18)
        self.assertLess(float(least[done].max()), 0.35)

    def test_no_way_is_left_at_the_strike_pose(self):
        nominal = torch.tensor([0.31, -0.01])
        at = chase.distance_left(nominal[None], torch.tensor([chase.KICK_DIR]), nominal)
        self.assertAlmostEqual(float(at), 0.0, 4)
        beyond = chase.distance_left(-nominal[None], torch.tensor([chase.KICK_DIR]), nominal)
        side = torch.tensor([[0.0, 0.31], [0.0, 0.51]])  # beside the ball, turned right
        close, clear = chase.distance_left(side, torch.tensor([chase.KICK_DIR] * 2), nominal).tolist()
        self.assertAlmostEqual(close - clear, 0.2, 2)
        self.assertGreater(float(beyond), 1.4)  # the far side of the ball: half way around it


class Belief(unittest.TestCase):
    def run_belief(self, vision: float, seconds: float = 4.0, move: bool = False, n: int = 400):
        torch.manual_seed(1)
        dt = 0.02
        b = chase.BallBelief(n, dt, "cpu")
        ids, on = torch.arange(n), torch.ones(n, dtype=torch.bool)
        xy, yaw, ball = torch.zeros(n, 2), torch.zeros(n), torch.tensor([[1.6, 0.2]]).repeat(n, 1)
        b.reset(ids, xy, ball, vision)
        ages = []
        for i in range(round(seconds / dt)):
            xy = xy + torch.tensor([0.25 * dt, 0.0])
            if move and i == 50:
                ball = ball + torch.tensor([0.0, 0.6])
            b.step(xy, yaw, ball, on)
            ages.append(b.age.clone())
        return (b.relative(yaw) - (ball - xy)).norm(dim=1), torch.stack(ages)

    def test_perfect_vision_is_exact(self):
        error, ages = self.run_belief(0.0)
        self.assertLess(float(error.max()), 1e-5)
        self.assertEqual(float(ages.max()), 0.0)

    def test_k1_vision_is_late_and_off_by_centimetres(self):
        error, ages = self.run_belief(1.0)
        self.assertGreater(float(error.mean()), 0.005)
        self.assertLess(float(error.mean()), 0.06)
        late = ages[50:]
        self.assertGreater(float(late.min()), 0.15)
        self.assertLess(float(late.median()), 0.9)

    def test_a_moved_ball_is_found_again(self):
        error, _ = self.run_belief(1.0, move=True)
        self.assertLess(float(error.median()), 0.1)


class Network(unittest.TestCase):
    def test_widened_inputs_have_no_weight(self):
        state = torch.load(CHASE_START, map_location="cpu", weights_only=False)
        for name, extra in (("actor", chase.BALL_DIM), ("critic", chase.CRITIC_BALL_DIM)):
            old = state[f"{name}_state_dict"]
            new = widen(old, extra)
            width = old["mlp.0.loco.weight"].shape[1]
            self.assertTrue(torch.equal(new["mlp.0.loco.weight"][:, :width], old["mlp.0.loco.weight"]))
            self.assertEqual(float(new["mlp.0.loco.weight"][:, width:].abs().sum()), 0.0)
        mean = new["obs_normalizer._mean"]
        self.assertTrue(torch.equal(mean[:, width + extra:], old["obs_normalizer._mean"][:, width:]))
        self.assertTrue(bool((new["obs_normalizer._std"][:, width:width + extra] == 1).all()))

    def test_anchor_weights(self):
        from tensordict import TensorDict

        n = 5  # walking on a command, standing, kicking blind, approaching, kicking the seen ball
        obs = TensorDict({"actor": torch.zeros(n, 690), "ball": torch.zeros(n, chase.BALL_DIM),
                          "mode": torch.tensor([[1.0, 0], [1, 0], [0, 1], [1, 0], [0, 1]])}, batch_size=[n])
        obs["actor"][0, 9 * 69 + 6] = 0.5
        obs["ball"][3:, -1] = 1.0
        anchor = ChaseAnchor(torch.nn.Linear(2, 2), coef=2.0, kick=0.1, drive=2.0)
        anchor.teacher = 0.6
        self.assertTrue(torch.allclose(anchor.weights(obs), torch.tensor([2.0, 2.0, 2.0, 0.6, 0.1])))


class Environment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mjlab.envs import ManagerBasedRlEnv
        from mjlab.rl import RslRlVecEnvWrapper

        from k1_mjlab.env_cfg import make_k1_chase_env_cfg
        from k1_mjlab.scripts.check_chase import make_actor

        env_args = {**k1_mjlab.CHASE_ENV, "robot_dr": False, "ball_dr": False}
        cfg = make_k1_chase_env_cfg(**env_args, raise_level=False, play_probability=0.7)
        cfg.scene.num_envs = 24
        cfg.seed = 3
        env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device="cpu"))
        cls.base = env.unwrapped
        cls.task = cls.base.command_manager.get_term("task")
        obs = env.get_observations()
        actor = make_actor(obs, "cpu", CHASE_START)
        rm = cls.base.reward_manager
        cls.names = rm.active_terms
        cls.log = []
        for _ in range(450):
            task = cls.task
            state = {"play": task.play, "approach": task.approaching, "kick": task.is_kick, "active": task.active,
                     "after": task.play & (task.handoff_steps >= 0), "ball": obs["ball"],
                     "critic_play": obs["critic_ball"][:, -1],
                     "command": cls.base.command_manager.get_term("twist").vel_command_b,
                     "steer": cls.base.command_manager.get_command("steer"), "stop": task.stop_steps}
            state = {k: v.clone() for k, v in state.items()}
            seen = obs.clone()
            seen["actor"], seen["ball"] = obs["teacher"], torch.zeros_like(obs["ball"])
            with torch.no_grad():
                obs, _, dones, _ = env.step(actor(seen))
            tm = cls.base.termination_manager
            state["timeout"], state["over"] = tm.time_outs.clone(), tm.get_term("chase_done").clone()
            cls.log.append((state, rm._step_reward.clone(), dones.bool().clone()))
        cls.env = env

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def gather(self, key):
        return torch.cat([s[key] for s, _, _ in self.log])

    def rewards(self, name):
        return torch.cat([r[:, self.names.index(name)] for _, r, _ in self.log])

    def test_ball_inputs(self):
        ball, active = self.gather("ball"), self.gather("active")
        self.assertTrue(bool((ball[~active] == 0).all()))
        self.assertTrue(bool((ball[active][:, -1] == 1).all()))
        self.assertTrue(torch.allclose(ball[active][:, 3:5].norm(dim=1), torch.ones(int(active.sum())), atol=1e-5))

    def test_every_phase_happened(self):
        for key in ("approach", "kick", "after"):
            self.assertGreater(int((self.gather(key) & self.gather("play")).sum()), 100, key)
        self.assertGreater(int((~self.gather("play")).sum()), 100)

    def test_commands(self):
        play, approach = self.gather("play"), self.gather("approach")
        self.assertEqual(float(self.gather("command")[play].abs().max()), 0.0)
        steer, command = self.gather("steer"), self.gather("command")
        self.assertTrue(torch.equal(steer[~approach], command[~approach]))
        self.assertGreater(float(steer[approach].abs().amax(dim=1).mean()), 0.2)

    def test_approaching_pays_nothing_for_standing(self):
        approach = self.gather("approach")
        for name in ("track_linear_velocity", "upright", "pose", "survival", "stop_stance", "stop_settled"):
            self.assertEqual(float(self.rewards(name)[approach].abs().max()), 0.0, name)

    def test_drive_episodes_are_unchanged(self):
        drive = ~self.gather("play")
        for name in ("chase_shot", "chase_time", "chase_progress", "chase_fell", "chase_ball_lost", "chase_bump", "chase_tilt"):
            self.assertEqual(float(self.rewards(name)[drive].abs().max()), 0.0, name)
        standing = drive & (self.gather("stop") > 60) & ~self.gather("kick")
        self.assertGreater(float(self.rewards("stop_stance")[standing].mean()), 1.0)
        self.assertGreater(float(self.rewards("survival")[drive & ~self.gather("kick")].mean()), 0.2)

    def test_the_critic_is_told_the_episode_kind(self):
        self.assertTrue(torch.equal(self.gather("critic_play") > 0.5, self.gather("play")))

    def test_a_play_episode_really_ends(self):
        play, timeout, over = self.gather("play"), self.gather("timeout"), self.gather("over")
        self.assertGreaterEqual(int(over.sum()), 3)
        self.assertGreater(int(timeout.sum()), 1)
        self.assertFalse(bool((over & timeout).any()))
        self.assertFalse(bool((timeout & play).any()))
        fell = self.rewards("chase_fell") < 0
        self.assertFalse(bool((fell & over).any()))

    def test_touching_the_ball_early_ends_the_episode(self):
        """The ball put against the robot: one penalty, done, no time-out, no fall."""
        env = self.base
        env.reset()
        task = self.task
        task.play[:] = True
        xy, _ = task.robot_pose()
        ids = torch.arange(env.num_envs)
        task.put_ball(ids, xy + 0.02)
        paid, over = torch.zeros(env.num_envs), torch.zeros(env.num_envs, dtype=torch.bool)
        for _ in range(4):
            _, _, terminated, timeout, _ = env.step(torch.zeros(env.num_envs, 20))
            now = env.termination_manager.get_term("chase_bumped").clone()
            step = env.reward_manager._step_reward[:, self.names.index("chase_bump")] * env.step_dt
            paid += torch.where(over, 0.0, step)
            self.assertTrue(bool((terminated & ~timeout)[now].all()))
            over |= now
        self.assertGreater(int(over.sum()), env.num_envs // 2)
        self.assertTrue(torch.allclose(paid[over], torch.tensor(-10.0)))

    def test_shots_are_paid_once(self):
        paid = torch.stack([r[:, self.names.index("chase_shot")] for _, r, _ in self.log]) * self.base.step_dt
        self.assertGreater(int((paid > 0).sum()), 5)
        self.assertLessEqual(float(paid.max()), chase.SHOT_DIRECTION + chase.SHOT_SPEED + 1e-3)
        episodes = torch.cumsum(torch.stack([d for _, _, d in self.log]).long(), 0)
        for env in range(paid.shape[1]):
            hits = episodes[:, env][paid[:, env] > 0]
            self.assertEqual(len(hits), len(set(hits.tolist())))


if __name__ == "__main__":
    unittest.main()
