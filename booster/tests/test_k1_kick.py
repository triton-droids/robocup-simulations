"""The gated kick's clip playback, tracking rewards and training setup.

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest discover -s booster/tests

What must hold, and why:
- The clip is laid onto the robot: at a kick's start the reference root is
  where the robot's root is and faces where it faces. Otherwise every
  tracking reward would start low for a reason the policy cannot fix.
- A robot exactly in the reference pose scores 1 on the pose terms (and
  close to 1 on the velocity terms, which compare against the clip's own
  finite differences), and trips none of the kick terminations; moved off
  the reference, it does.
- The clip plays one frame per step and then hands off to loco; with a
  handoff window the episode then ends as a time-out, not a failure.
- KickPPO trains only the kick part of the actor (and the std) and the whole
  critic: walk mode stays Booster's policy. KickWalkPPO does the same from
  kick_v1's actor.
- Walk, stop, kick episodes: loco mode with the ball parked while walking,
  command 0 in the stop, then a kick from frame 0 laid onto the robot where
  it stands, the ball in front, and the kick observations see it at once.
- The speed curriculum scales the walk's velocity ranges and moves up only
  when few started kicks failed; the ball's mass and rolling friction stay
  in their ranges, redrawn per episode, never compounding.
- Aim (Stage 3): the shooting weights start at 0 and grow linearly to the
  paper's (times the group scale 0.5); the predicted miss follows the
  ball's straight, slowing path; KickAimPPO starts from k1_kick.pt's
  actor and critic and trains what KickPPO trains.
- Match kick: robot_dr draws joint friction, foot friction (feet win the
  contact, so it takes effect), trunk mass, PD gains and actuator delay in
  their ranges, and aim_range widens the aim; without robot_dr the robot is
  nominal. A blind kick's actor sees the clip's nominal ball spot from the
  clip's reference root, unmoved when the real ball moves, while the critic
  sees the real ball; seen kicks are unchanged. KickMatchPPO starts from
  k1_kick_aim.pt. K1_BALL_SIZE picks the
  ball (size 1 by default) and rejects other sizes.
- Stance gate: the re-step command follows its schedule; a robot standing
  in its default pose is within tolerance of the clip's first stance; a
  failed check re-steps (0.4 m/s, kick postponed) instead of kicking, and
  after MAX_RESTEPS the kick starts anyway. K1KickPolicy (plain MuJoCo) runs
  the same sequence itself after request_kick().
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import unittest
from unittest import mock

import torch
from k1_contract import CHECKPOINT
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.utils.lab_api.math import matrix_from_quat

from k1_mjlab import kick_rewards, stance_gate
from k1_mjlab.critic_only import CRITIC_CHECKPOINT
from k1_mjlab.env_cfg import (
    BALL_MASS_SCALE,
    BALL_ROLLING_FRICTION_SCALE,
    DELAY_STEPS,
    FOOT_FRICTION,
    JOINT_FRICTION,
    TRUNK_MASS_SCALE,
    VX_RANGE,
    VY_RANGE,
    WZ_RANGE,
    make_k1_kick_env_cfg,
)
from k1_mjlab.gated import GatedMLPModel, load_plain_into
from k1_mjlab.kick_curriculum import (
    REPLAY,
    SPEED_LEVELS,
    STANDING,
    kick_speed,
    sample_walk_commands,
)
from k1_mjlab.kick_train import (
    KICK_CHECKPOINT,
    KICK_V1_CHECKPOINT,
    KICK_WALK_STD,
    MATCH_CHECKPOINT,
    KickAimPPO,
    KickMatchPPO,
    KickPPO,
    KickWalkPPO,
    actor_std_parameters,
)
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS
from k1_mjlab.robot import FOOT_GEOMS


def make_env(num_envs=8, start_frames=None, **kwargs):
    torch.manual_seed(0)
    cfg = make_k1_kick_env_cfg(kick_probability=1.0, **kwargs)
    cfg.scene.num_envs = num_envs
    if start_frames is not None:
        cfg.commands["task"].start_frames = start_frames
    cfg.seed = 0
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


def put_robot_on_reference(env, task):
    """Write the reference's current frame into the robot: root pose and
    velocity, joint positions and velocities."""
    robot = env.scene["robot"]
    state = torch.cat(
        [
            task.ref_body_pos_w()[:, 0],
            task.ref_body_quat_w()[:, 0],
            task.ref_body_vel_w()[:, 0],
            task.ref_body_vel_w(angular=True)[:, 0],
        ],
        dim=-1,
    )
    robot.write_root_state_to_sim(state)
    robot.write_joint_state_to_sim(task.ref_joint_pos(), task.ref_joint_vel())
    env.sim.forward()


class ClipPlaybackTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.env = make_env(handoff_window_s=0.2)
        cls.obs, _ = cls.env.reset()
        cls.task = cls.env.command_manager.get_term("task")

    @classmethod
    def tearDownClass(cls):
        cls.env.close()

    def test_clip_is_laid_onto_the_robot(self):
        robot = self.env.scene["robot"].data
        ref = self.task.ref_body_pos_w()[:, 0]
        # Frame 1 (one step in): the clip's root barely moves from frame 0.
        torch.testing.assert_close(ref[:, :2], robot.root_link_pos_w[:, :2], rtol=0, atol=0.01)
        # Same heading: the reference's x axis, seen from the robot, points ahead.
        rel = matrix_from_quat(self.task.ref_body_quat_w()[:, 0])
        robot_rot = matrix_from_quat(robot.root_link_quat_w)
        x = torch.einsum("nji,nj->ni", robot_rot, rel[..., 0])
        yaw = torch.atan2(x[:, 1], x[:, 0])
        self.assertLess(yaw.abs().max().item(), 0.05)

    def test_episodes_start_at_different_frames(self):
        lo, hi = self.task.cfg.start_frames
        start = self.task.clip_t - 1  # one command update since the reset
        self.assertTrue(((start >= lo) & (start <= hi)).all())
        self.assertGreater(len(start.unique()), 1)
        self.assertLess(hi, self.task.clip.strike_frame)

    def test_target_is_along_the_kick(self):
        # Paper Eq. 3: 5 m from the ball, along the kick's direction (the
        # clip's, laid onto the robot) turned by the aim.
        ball = self.env.scene["ball"].data.root_link_pos_w
        to_target = self.task.target_w - ball
        torch.testing.assert_close(to_target.norm(dim=-1), torch.full((len(ball),), 5.0), rtol=0, atol=1e-4)
        q = self.task.align_quat  # a pure yaw rotation
        align_yaw = 2 * torch.atan2(q[:, 3], q[:, 0])
        expected = align_yaw + self.task.clip.bearing_w + self.task.aim_angle
        angle = torch.atan2(to_target[:, 1], to_target[:, 0])
        diff = torch.atan2(torch.sin(angle - expected), torch.cos(angle - expected))
        self.assertLess(diff.abs().max().item(), 1e-3)

    def test_ball_offset_comes_from_the_strike(self):
        clip = self.task.clip
        self.assertEqual(clip.foot, "R")
        # The strike is the fastest frame of the right foot, mid-clip.
        self.assertTrue(0.3 * clip.num_frames < clip.strike_frame < 0.7 * clip.num_frames)
        # The ball is ahead of the robot and on the striking (right) side.
        x, y = clip.ball_offset_b.tolist()
        self.assertTrue(0.15 < x < 0.45, x)
        self.assertTrue(-0.15 < y < 0.05, y)

    def test_perfect_tracking_scores_one_and_does_not_terminate(self):
        put_robot_on_reference(self.env, self.task)
        for name, func in kick_rewards.TRACKING_FUNCS.items():
            std = kick_rewards.TRACKING_TERMS[name][1]
            value = func(self.env, std=std)
            floor = 0.85 if "vel" in name else 0.99
            self.assertTrue((value > floor).all(), (name, value))
        for func in (kick_rewards.bad_root_height, kick_rewards.bad_root_tilt, kick_rewards.bad_feet_height):
            self.assertFalse(func(self.env).any(), func.__name__)
        # 0.3 m too high: the root-height termination fires.
        robot = self.env.scene["robot"]
        pose = torch.cat([robot.data.root_link_pos_w, robot.data.root_link_quat_w], dim=-1)
        pose[:, 2] += 0.3
        robot.write_root_link_pose_to_sim(pose)
        self.env.sim.forward()
        self.assertTrue(kick_rewards.bad_root_height(self.env).all())
        self.assertLess(kick_rewards.track_root_pos(self.env, std=0.3).max().item(), 0.4)

    def test_playback_hands_off_and_times_out(self):
        env = make_env(num_envs=2, handoff_window_s=0.2, start_frames=(20, 20))
        try:
            obs, _ = env.reset()
            task = env.command_manager.get_term("task")
            booster = torch.jit.load(str(CHECKPOINT), map_location="cpu").actor
            start = task.clip_t.clone()
            steps_to_end = task.clip.num_frames - int(start[0])
            with torch.no_grad():
                for _ in range(steps_to_end - 1):
                    obs, *_ = env.step(booster(obs["actor"]))
                self.assertTrue(task.is_kick.all())
                self.assertTrue(torch.equal(task.clip_t, start + steps_to_end - 1))
                obs, *_ = env.step(booster(obs["actor"]))
                # Clip over: loco mode, kick observations 0, walk command back.
                self.assertFalse(task.is_kick.any())
                self.assertTrue(torch.equal(obs["actor_kick"], torch.zeros_like(obs["actor_kick"])))
                for _ in range(10):  # 0.2 s window
                    obs, _, terminated, truncated, _ = env.step(booster(obs["actor"]))
            self.assertTrue(truncated.all())
            self.assertFalse(terminated.any())
        finally:
            env.close()


class KickPPOTest(unittest.TestCase):
    def test_only_kick_parameters_train(self):
        env = RslRlVecEnvWrapper(make_env(num_envs=2))
        try:
            obs = env.get_observations()
            dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
            actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                                  obs_normalization=False, distribution_cfg=dist)
            critic = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1, hidden_dims=HIDDEN, activation="elu",
                                   obs_normalization=True)
            # critic_v1 (plain) stands in for the warmed critic here.
            with mock.patch.dict(os.environ, {"K1_KICK_CRITIC": str(CRITIC_CHECKPOINT)}):
                ppo = KickPPO(actor, critic, storage=None, learning_rate=1e-3)
            trainable = {id(p) for p in actor.parameters() if p.requires_grad}
            expected = {id(p) for p in [*actor.kick_parameters(), *actor_std_parameters(actor)]}
            self.assertEqual(trainable, expected)
            in_optimizer = {id(p) for g in ppo.optimizer.param_groups for p in g["params"]}
            self.assertEqual(in_optimizer, expected | {id(p) for p in critic.parameters()})
            # A gated state dict loads back into a gated model unchanged.
            copy = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1, hidden_dims=HIDDEN, activation="elu",
                                 obs_normalization=True)
            critic.mlp[0].kick.weight.data.normal_()
            load_plain_into(copy, critic.state_dict())
            for key, value in critic.state_dict().items():
                self.assertTrue(torch.equal(copy.state_dict()[key], value), key)
        finally:
            env.close()

    def test_kick_walk_starts_from_kick_v1(self):
        env = RslRlVecEnvWrapper(make_env(num_envs=2))
        try:
            obs = env.get_observations()
            dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
            actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                                  obs_normalization=False, distribution_cfg=dist)
            critic = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1, hidden_dims=HIDDEN, activation="elu",
                                   obs_normalization=True)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("K1_KICK_INIT", None)
                os.environ.pop("K1_KICK_CRITIC", None)
                os.environ.pop("K1_KICK_STD", None)
                ppo = KickWalkPPO(actor, critic, storage=None, learning_rate=1e-3)
            saved = torch.load(KICK_V1_CHECKPOINT, map_location="cpu", weights_only=False)
            for key, value in saved["actor_state_dict"].items():
                if "std" in key:  # fixed, not kick_v1's
                    self.assertTrue(torch.allclose(actor.state_dict()[key], torch.full_like(value, KICK_WALK_STD)))
                    continue
                self.assertTrue(torch.equal(actor.state_dict()[key], value), key)
            for key, value in saved["critic_state_dict"].items():
                self.assertTrue(torch.equal(critic.state_dict()[key], value), key)
            # Only the kick part trains; the std is fixed.
            trainable = {id(p) for p in actor.parameters() if p.requires_grad}
            self.assertEqual(trainable, {id(p) for p in actor.kick_parameters()})
            in_optimizer = {id(p) for g in ppo.optimizer.param_groups for p in g["params"]}
            self.assertEqual(in_optimizer, trainable | {id(p) for p in critic.parameters()})
        finally:
            env.close()


def make_walk_kick_env(num_envs=4, **kwargs):
    torch.manual_seed(0)
    cfg = make_k1_kick_env_cfg(kick_probability=1.0, handoff_window_s=1.0, walk_before_kick_s=(0.4, 0.4),
                               stop_before_kick_s=(0.2, 0.2), **kwargs)
    cfg.scene.num_envs = num_envs
    cfg.seed = 0
    return ManagerBasedRlEnv(cfg=cfg, device="cpu")


class WalkStopKickTest(unittest.TestCase):
    def test_walk_then_stop_then_kick(self):
        env = make_walk_kick_env()
        try:
            env.reset()
            task = env.command_manager.get_term("task")
            twist = env.command_manager.get_term("twist")
            ball = env.scene["ball"]
            stop_at, kick_at = int(task.stop_at[0]), int(task.kick_at[0])
            self.assertEqual((stop_at, kick_at), (20, 30))
            action = torch.zeros(env.num_envs, 20)
            for _ in range(stop_at - 2):  # walking: loco, ball parked
                env.step(action)
                self.assertFalse(task.is_kick.any())
                self.assertTrue((ball.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0] > 50).all())
            for _ in range(kick_at - stop_at):  # into and through the stop
                env.step(action)
            self.assertTrue(task.stopping.all())
            self.assertFalse(task.is_kick.any())
            self.assertTrue((twist.vel_command_b == 0).all())
            env.step(action)  # the kick starts at the end of this step
            self.assertTrue(task.is_kick.all())
            self.assertTrue((task.clip_t == 0).all())
            self.assertTrue((twist.vel_command_b == 0).all())
            # The ball is in front, and the observation sees it already.
            ball_b = task.kick_value("ball_pos_b")
            self.assertTrue((ball_b[:, 0] > 0.15).all() and (ball_b[:, 0] < 0.5).all(), ball_b)
            # The clip was laid onto the robot where it stood.
            robot = env.scene["robot"].data
            ref = task.ref_body_pos_w()[:, 0]
            torch.testing.assert_close(ref[:, :2], robot.root_link_pos_w[:, :2], rtol=0, atol=1e-4)
        finally:
            env.close()

    def test_speed_curriculum(self):
        env = make_walk_kick_env(speed_curriculum=True)
        try:
            env.reset()
            task = env.command_manager.get_term("task")
            self.assertEqual(task.speed_level, 0)
            ids = torch.arange(env.num_envs)
            task.kick_started[:] = True
            # Too many failures: the level stays.
            env.reset_terminated = torch.tensor([True, False, False, False])
            kick_speed(env, ids, window=4, max_fail_rate=0.05)
            self.assertEqual(task.speed_level, 0)
            # No failures: up one level.
            env.reset_terminated = torch.zeros(env.num_envs, dtype=torch.bool)
            state = kick_speed(env, ids, window=4, max_fail_rate=0.05)
            self.assertEqual(task.speed_level, 1)
            self.assertEqual(float(state["level"]), 1.0)
            # Episodes without a started kick are not counted.
            task.kick_started[:] = False
            kick_speed(env, ids, window=4, max_fail_rate=0.05)
            self.assertEqual(task.level_kicks, 0)
            # Never past the last level.
            task.speed_level = len(SPEED_LEVELS) - 1
            task.kick_started[:] = True
            kick_speed(env, ids, window=4, max_fail_rate=0.05)
            self.assertEqual(task.speed_level, len(SPEED_LEVELS) - 1)
        finally:
            env.close()

    def test_walk_commands_slow_and_straight_first(self):
        env = make_walk_kick_env(speed_curriculum=True)
        try:
            env.reset()
            task = env.command_manager.get_term("task")
            n = 20000

            def draw(level):
                task.speed_level = level
                return sample_walk_commands(task, n)

            first, last = draw(0), draw(len(SPEED_LEVELS) - 1)
            for cmd in (first, last):  # always within the walk's full ranges
                for i, (lo, hi) in enumerate((VX_RANGE, VY_RANGE, WZ_RANGE)):
                    self.assertTrue(((cmd[:, i] >= lo - 1e-6) & (cmd[:, i] <= hi + 1e-6)).all())
            self.assertTrue((first[:, 2] == 0).all())  # no turning at first
            self.assertLess(first[:, 0].abs().mean(), 0.5 * last[:, 0].abs().mean())
            self.assertGreater(last[:, 2].abs().mean(), 0.4)  # fast turns at the end
            # Standing kicks at every level.
            for cmd in (first, last):
                standing = (cmd == 0).all(-1).float().mean().item()
                self.assertAlmostEqual(standing, STANDING, delta=0.02)
            # Replay: about REPLAY of the last level's walks from earlier
            # levels, among them level 0's straight walks.
            straight = ((last[:, 2] == 0) & (last[:, 0] != 0)).float().mean().item()
            expected = (1 - STANDING) * REPLAY / (len(SPEED_LEVELS) - 1)
            self.assertAlmostEqual(straight, expected, delta=0.02)
        finally:
            env.close()

    def test_walk_command_held_until_the_stop(self):
        env = make_walk_kick_env(speed_curriculum=True, physical_ball=False)
        try:
            env.reset()
            task = env.command_manager.get_term("task")
            twist = env.command_manager.get_term("twist")
            task.speed_level = len(SPEED_LEVELS) - 1
            env.reset()
            cmd = twist.vel_command_b.clone()
            action = torch.zeros(env.num_envs, 20)
            for _ in range(int(task.stop_at[0]) - 2):
                env.step(action)
                torch.testing.assert_close(twist.vel_command_b, cmd)
        finally:
            env.close()

    def test_virtual_ball(self):
        env = make_walk_kick_env(physical_ball=False)
        try:
            env.reset()
            task = env.command_manager.get_term("task")
            ball = env.scene["ball"]
            action = torch.zeros(env.num_envs, 20)
            for _ in range(int(task.kick_at[0])):
                env.step(action)
            self.assertTrue(task.is_kick.all())
            # The real ball stays parked; the observation sees a ball in front.
            self.assertTrue((ball.data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0] > 50).all())
            ball_b = task.kick_value("ball_pos_b")
            self.assertTrue((ball_b[:, 0] > 0.15).all() and (ball_b[:, 0] < 0.5).all(), ball_b)
            self.assertTrue((task.kick_value("ball_vel_b") == 0).all())
            # Touched once the clip passes its strike frame.
            while int(task.clip_t[0]) < task.clip.strike_frame:
                self.assertFalse(task.ball_touched.any())
                env.step(action)
            self.assertTrue(task.ball_touched[task.is_kick].all())
        finally:
            env.close()

    def test_ball_randomization_stays_in_range(self):
        env = make_walk_kick_env(num_envs=16, ball_dr=True)
        try:
            m = env.sim.mj_model
            body = next(i for i in range(m.nbody) if m.body(i).name == "ball/ball")
            geom = next(i for i in range(m.ngeom) if m.geom(i).name == "ball/ball_geom")
            mass0, roll0 = float(m.body_mass[body]), float(m.geom_friction[geom, 2])
            draws = []
            for _ in range(3):  # repeated resets must not compound
                env.reset()
                mass = env.sim.model.body_mass[:, body] / mass0
                roll = env.sim.model.geom_friction[:, geom, 2] / roll0
                self.assertTrue(((mass >= BALL_MASS_SCALE[0] - 1e-4) & (mass <= BALL_MASS_SCALE[1] + 1e-4)).all())
                lo, hi = BALL_ROLLING_FRICTION_SCALE
                self.assertTrue(((roll >= lo - 1e-4) & (roll <= hi + 1e-4)).all())
                draws.append(mass.clone())
            self.assertGreater(draws[0].std().item(), 0.0)
            self.assertFalse(torch.equal(draws[0], draws[1]))
        finally:
            env.close()


class ShootingTest(unittest.TestCase):
    def test_predicted_miss(self):
        decel = kick_rewards.ROLL_DECEL
        ball = torch.zeros(5, 3)
        target = torch.tensor([[5.0, 0.0, 0.0]]).expand(5, 3)
        vel = torch.tensor([[2.0, 0, 0], [1.0, 0, 0], [0, 1.0, 0], [0, 0, 0], [-1.0, 0, 0]])
        miss = kick_rewards.predicted_miss(ball, vel, target)
        self.assertAlmostEqual(miss[0].item(), 0.0, places=5)  # rolls 9 m, past the target
        self.assertAlmostEqual(miss[1].item(), 5.0 - 1.0 / (2 * decel), places=4)  # stops short
        for i in (2, 3, 4):  # sideways, still, away: never closer than now
            self.assertAlmostEqual(miss[i].item(), 5.0, places=5)

    def test_weights_ramp_from_zero(self):
        env = make_env(num_envs=2, shooting_ramp_steps=100)
        try:
            env.reset()
            names = [f"kick_shoot_{k}" for k in kick_rewards.SHOOTING_TERMS]
            full = {f"kick_shoot_{k}": 0.5 * w for k, (w, _) in kick_rewards.SHOOTING_TERMS.items()}
            for name in names:
                self.assertEqual(env.reward_manager.get_term_cfg(name).weight, 0.0)
            for step, scale in ((50, 0.5), (100, 1.0), (300, 1.0)):
                env.common_step_counter = step
                env.curriculum_manager.compute(env_ids=torch.arange(2))
                for name in names:
                    self.assertAlmostEqual(env.reward_manager.get_term_cfg(name).weight, scale * full[name])
            # Before the touch the ball terms pay nothing.
            task = env.command_manager.get_term("task")
            self.assertFalse(task.ball_touched.any())
            for key in ("ball_to_target", "ball_velocity", "predicted_to_target"):
                value = kick_rewards.SHOOTING_FUNCS[key](env, **kick_rewards.SHOOTING_TERMS[key][1])
                self.assertTrue(torch.equal(value, torch.zeros(2)), key)
        finally:
            env.close()

    def test_kick_aim_starts_from_k1_kick(self):
        env = RslRlVecEnvWrapper(make_env(num_envs=2))
        try:
            obs = env.get_observations()
            dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
            actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                                  obs_normalization=False, distribution_cfg=dist)
            critic = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1, hidden_dims=HIDDEN, activation="elu",
                                   obs_normalization=True)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("K1_KICK_INIT", None)
                ppo = KickAimPPO(actor, critic, storage=None, learning_rate=1e-3)
            saved = torch.load(KICK_CHECKPOINT, map_location="cpu", weights_only=False)
            for key, value in saved["actor_state_dict"].items():
                self.assertTrue(torch.equal(actor.state_dict()[key], value), key)
            for key, value in saved["critic_state_dict"].items():
                self.assertTrue(torch.equal(critic.state_dict()[key], value), key)
            trainable = {id(p) for p in actor.parameters() if p.requires_grad}
            expected = {id(p) for p in [*actor.kick_parameters(), *actor_std_parameters(actor)]}
            self.assertEqual(trainable, expected)
            in_optimizer = {id(p) for g in ppo.optimizer.param_groups for p in g["params"]}
            self.assertEqual(in_optimizer, expected | {id(p) for p in critic.parameters()})
        finally:
            env.close()


class MatchTest(unittest.TestCase):
    def test_robot_randomization_in_range(self):
        import re

        env = make_env(num_envs=16, robot_dr=True, aim_range=math.radians(30.0))
        try:
            m = env.sim.mj_model
            feet = [m.geom(f"robot/{g}").id for g in FOOT_GEOMS]
            trunk = m.body("robot/trunk").id
            mass0 = float(m.body_mass[trunk])
            self.assertEqual([int(m.geom_priority[g]) for g in feet], [1, 1])
            for actuator in env.scene["robot"].actuators:
                self.assertEqual((actuator.cfg.delay_min_lag, actuator.cfg.delay_max_lag), DELAY_STEPS)
            mass = env.sim.model.body_mass[:, trunk] / mass0
            self.assertTrue(((mass >= TRUNK_MASS_SCALE[0] - 1e-4) & (mass <= TRUNK_MASS_SCALE[1] + 1e-4)).all())
            self.assertGreater(mass.std().item(), 0.0)
            draws = []
            for _ in range(2):
                env.reset()
                friction = env.sim.model.dof_frictionloss
                for j in range(m.njnt):
                    name = m.joint(j).name.removeprefix("robot/")
                    ranges = [r for p, r in JOINT_FRICTION.items() if re.fullmatch(p, name)]
                    if not ranges:
                        continue
                    self.assertEqual(len(ranges), 1, name)
                    lo, hi = ranges[0]
                    f = friction[:, m.jnt_dofadr[j]]
                    self.assertTrue(((f >= lo - 1e-5) & (f <= hi + 1e-5)).all(), name)
                mu = env.sim.model.geom_friction[:, feet, 0]
                self.assertTrue(torch.equal(mu[:, 0], mu[:, 1]))  # both feet, one floor
                self.assertTrue(((mu >= FOOT_FRICTION[0] - 1e-5) & (mu <= FOOT_FRICTION[1] + 1e-5)).all())
                draws.append(friction.clone())
            self.assertFalse(torch.equal(draws[0], draws[1]))  # redrawn per episode
            covered = [m.joint(j).name for j in range(m.njnt)
                       if any(re.fullmatch(p, m.joint(j).name.removeprefix("robot/")) for p in JOINT_FRICTION)]
            self.assertEqual(len(covered), 22)  # every joint but the ball's and the root
            aim = env.command_manager.get_term("task").aim_angle
            self.assertTrue((aim.abs() <= math.radians(30.0) + 1e-6).all())
        finally:
            env.close()

    def test_nominal_robot_without_robot_dr(self):
        env = make_env(num_envs=2)
        try:
            m = env.sim.mj_model
            self.assertEqual([int(m.geom_priority[m.geom(f"robot/{g}").id]) for g in FOOT_GEOMS], [0, 0])
            self.assertEqual(float(env.sim.model.dof_frictionloss.abs().max()), 0.0)
            for actuator in env.scene["robot"].actuators:
                self.assertEqual((actuator.cfg.delay_min_lag, actuator.cfg.delay_max_lag), (0, 0))
        finally:
            env.close()

    def test_kick_match_starts_from_k1_kick_aim(self):
        env = RslRlVecEnvWrapper(make_env(num_envs=2))
        try:
            obs = env.get_observations()
            dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
            actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                                  obs_normalization=False, distribution_cfg=dist)
            critic = GatedMLPModel(obs, KICK_OBS_GROUPS, "critic", 1, hidden_dims=HIDDEN, activation="elu",
                                   obs_normalization=True)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("K1_KICK_INIT", None)
                KickMatchPPO(actor, critic, storage=None, learning_rate=1e-3)
            saved = torch.load(MATCH_CHECKPOINT, map_location="cpu", weights_only=False)
            for key, value in saved["actor_state_dict"].items():
                self.assertTrue(torch.equal(actor.state_dict()[key], value), key)
            for key, value in saved["critic_state_dict"].items():
                self.assertTrue(torch.equal(critic.state_dict()[key], value), key)
        finally:
            env.close()

    def test_blind_kick_sees_the_nominal_spot(self):
        from mjlab.utils.lab_api.math import quat_apply_inverse

        env = make_env(num_envs=16, blind_probability=1.0)
        try:
            cfg = env.cfg.observations
            self.assertTrue(cfg["actor_kick"].terms["ball_pos_b"].params["actor"])
            self.assertFalse(cfg["critic_kick"].terms["ball_pos_b"].params["actor"])
            env.reset()
            task = env.command_manager.get_term("task")
            self.assertTrue(task.blind.all())
            true_ball = task.ball_position()
            offset = (true_ball - task.blind_ball_w)[:, :2]
            # The placement noise (+-0.1 m in x and y of the heading frame), nothing else.
            self.assertTrue((offset.norm(dim=1) <= 0.1 * math.sqrt(2) + 1e-5).all())
            self.assertGreater(offset.abs().max().item(), 0.0)
            torch.testing.assert_close(true_ball[:, 2], task.blind_ball_w[:, 2])
            expected = quat_apply_inverse(task.ref_body_quat_w()[:, 0],
                                          task.blind_ball_w - task.ref_body_pos_w()[:, 0])
            torch.testing.assert_close(task.kick_value("ball_pos_b", actor=True), expected)
            critic = task.kick_value("ball_pos_b")
            self.assertGreater((critic - expected).abs().max().item(), 1e-3)
            # The real ball moves; the blind actor's ball does not.
            ball = env.scene["ball"]
            pos = ball.data.root_link_pos_w.clone()
            pos[:, 0] += 1.0
            ball.write_root_state_to_sim(torch.cat([pos, ball.data.root_link_quat_w, torch.zeros(len(pos), 6)], dim=1))
            env.sim.forward()
            torch.testing.assert_close(task.kick_value("ball_pos_b", actor=True), expected)
            self.assertGreater((task.kick_value("ball_pos_b") - critic).abs().max().item(), 0.5)
        finally:
            env.close()

    def test_blind_share_and_seen_kicks_unchanged(self):
        env = make_env(num_envs=64, blind_probability=0.5)
        try:
            env.reset()
            task = env.command_manager.get_term("task")
            self.assertTrue(10 < int(task.blind.sum()) < 54)
            seen = ~task.blind
            torch.testing.assert_close(task.kick_value("ball_pos_b", actor=True)[seen],
                                       task.kick_value("ball_pos_b")[seen])
        finally:
            env.close()

    def test_ball_size_from_environment(self):
        code = "from k1_mjlab.ball import BALL_RADIUS, BALL_MASS; print(BALL_RADIUS, BALL_MASS)"
        env = dict(os.environ)
        for size, expected in ((None, "0.077 0.2"), ("3", "0.095 0.3"), ("4", "0.103 0.37")):
            env.pop("K1_BALL_SIZE", None)
            if size:
                env["K1_BALL_SIZE"] = size
            out = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True)
            self.assertEqual(out.stdout.strip(), expected, out.stderr[-500:])
        env["K1_BALL_SIZE"] = "2"
        out = subprocess.run([sys.executable, "-c", code], check=False, env=env, capture_output=True, text=True)
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("ValueError", out.stderr)


class StanceGateTest(unittest.TestCase):
    def test_restep_schedule(self):
        G = stance_gate
        t = [0.0, 0.59, G.RESTEP_S + 0.5 * G.RESTEP_RAMP_S, G.RESTEP_S + G.RESTEP_RAMP_S, G.RESTEP_TOTAL_S]
        want = [G.RESTEP_VX, G.RESTEP_VX, 0.5 * G.RESTEP_VX, 0.0, 0.0]
        for ti, wi in zip(t, want, strict=True):
            self.assertAlmostEqual(G.restep_vx(ti), wi, places=6)
        torch.testing.assert_close(G.restep_vx(torch.tensor(t)), torch.tensor(want))

    def test_gate_resteps_then_kicks(self):
        env = make_walk_kick_env(num_envs=2)
        try:
            env.reset()
            task = env.command_manager.get_term("task")
            twist = env.command_manager.get_term("twist")
            # Standing in the default pose: feet side by side, within tolerance.
            self.assertTrue((task.stance_error().abs() < stance_gate.STANCE_TOL).all(), task.stance_error())
            task.cfg.stance_gate = True
            action = torch.zeros(env.num_envs, 20)
            kick_at = int(task.kick_at[0])
            with mock.patch.object(stance_gate, "STANCE_TOL", -1.0):  # every check fails
                for _ in range(kick_at + 1):
                    env.step(action)
                self.assertFalse(task.is_kick.any())
                self.assertTrue((task.resteps == 1).all())
                self.assertTrue(torch.allclose(twist.vel_command_b[:, 0], torch.tensor(stance_gate.RESTEP_VX)))
                restep_steps = round(stance_gate.RESTEP_TOTAL_S / env.step_dt)
                self.assertTrue((task.kick_at == kick_at + restep_steps).all())
                # Out of re-steps: the kick starts anyway.
                for _ in range(stance_gate.MAX_RESTEPS * restep_steps + 1):
                    env.step(action)
                self.assertTrue(task.kick_started.all())
                self.assertTrue((task.resteps == stance_gate.MAX_RESTEPS).all())
        finally:
            env.close()

    def test_policy_runs_the_kick_sequence(self):
        """K1KickPolicy (plain MuJoCo): request_kick -> settle -> gate -> kick,
        with re-steps when the gate fails, the caller's command ignored."""
        import k1_walk as K
        from k1_contract import KICK_POLICY

        model, data = K.make_sim(ball=True)
        policy = K.K1KickPolicy(str(KICK_POLICY))
        policy.physical_ball = False

        def run(n, cmd=(1.0, 0.0, 0.0)):
            for _ in range(n):
                K.pd_step(model, data, policy.step(data, cmd))

        K.reset_robot(model, data)
        policy.request_kick(model, data, settle=0.1)  # 5 steps
        run(5)
        self.assertEqual(policy.phase, "settle")
        run(1)  # the check: standing in the default pose passes
        self.assertEqual((policy.phase, policy.resteps), ("kick", 0))
        self.assertTrue(policy.kicking and policy.busy)

        K.reset_robot(model, data)
        policy.reset()
        restep = round(stance_gate.RESTEP_TOTAL_S / K.POLICY_DT)
        with mock.patch.object(stance_gate, "STANCE_TOL", -1.0), mock.patch.object(stance_gate, "MAX_RESTEPS", 1):
            policy.request_kick(model, data, settle=0.0)
            run(1)
            self.assertEqual((policy.phase, policy.resteps), ("restep", 1))
            run(restep)  # the re-step, then standing
            self.assertEqual(policy.phase, "settle")
            run(1)  # out of re-steps: kicks anyway
            self.assertEqual(policy.phase, "kick")
        self.assertIn("re-step 1", " ".join(policy.events()))


if __name__ == "__main__":
    unittest.main()
