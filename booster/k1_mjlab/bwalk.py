"""B-Human's K1 walk training environment (their IsaacGymRL task K1) in mjlab.

One policy that follows a velocity command (forward, sideways, turn) and
stands still on a zero command. It is the network their robots walk with
(policies/bhuman/K1_walk.onnx, K1_walk.pth) and that bhuman_k1.py runs:
344 inputs with a 10-step history, 13 outputs (12 leg targets and the step
frequency). Their code: github.com/bhuman/MachineLearning, IsaacGymRL
(Apache-2.0), envs/t1.py, envs/K1.yaml and utils/runner_history_symmetry.py.
This file names the same quantities.

What is here:
  BWalkAction    the kick's action (bkick.BKickAction), with the gait stopped
                 while the command is to stand.
  BWalkCommand   the velocity command (their ranges, stand and slow shares),
                 the pushes, the reward terms, the 344 actor inputs with
                 their noise and the 15 privileged critic inputs.
  bwalk_reward, bwalk_done, bwalk_actor_obs, bwalk_critic_obs
                 thin manager terms reading BWalkCommand.
  mirror         left-right mirror of inputs and actions, for rsl_rl's
                 symmetry extension (their mirrored samples and symmetry loss).

Step order: as in bkick.py. BWalkCommand.advance() does the post-physics
update (terminations, reward terms) and is called by the step's first
termination or reward term; BWalkCommand._update_command, which mjlab calls
after the resets, does the pushes, new commands and the observations.

Differences from their training environment (by choice; bwalk_cfg.py has the
robot and physics):
  - Flat ground unless the config asks for rough ground (rough.py, task
    Booster-K1-BWalk-Rough). Theirs: half +-5 cm random heights, half 2 cm steps.
  - The joint velocity input is MuJoCo's, not a 2 ms finite difference.
  - Torque-based penalties use the torque of the last physics step, not the
    mean over the ten.
  - The gait phase starts at a random value each episode (theirs carried on).
  - Stand and slow commands are drawn per command with their probabilities
    (theirs keeps the shares by bookkeeping); no pseudo time-outs at a new
    command.
  - Force pushes act in the world frame (theirs: the trunk's).
  - 15 privileged inputs, as their published checkpoint has (K1.yaml says 16).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from bhuman_k1 import ACTION_CLIP, FEET, FRAME, FREQ_CLIP, HISTORY, LEG, OFFSET, WALK_DIM
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from k1_mjlab.bkick import (
    FEET_DISTANCE_REF,
    SOLE_CORNERS,
    SWING_PERIOD,
    TERMINATE_VELOCITY,
    TORQUE_REFERENCE,
    VEL_FACTOR,
    BKickAction,
    BKickActionCfg,
    quat_rotate,
    roll_of,
    rotate2d,
    wrap,
    yaw_of,
)
from k1_mjlab.robot import TRUNK
from k1_mjlab.rough import HeightMap, wrap_limits

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

ACTOR_DIM = WALK_DIM  # 344
PRIVILEGED_DIM = 15
# After the 10 frames of 32: command 3, phase 2, joint velocities 12, frequency 1, zeros 6.

# K1.yaml "commands" and "rewards".
LIN_VEL_X = (-1.0, 2.0)  # m/s
LIN_VEL_Y = (-1.0, 1.0)
ANG_VEL = (-1.5, 1.5)  # rad/s
STILL_SHARE = 0.1  # of the commands: stand
SLOW_SHARE = 0.1  # of the others: the command scaled to a norm under SLOW_RANGE
SLOW_RANGE = 0.2
COMMAND_SECONDS = (8.0, 12.0)
TERMINATE_HEIGHT = 0.20  # m
TERMINATE_STEPS = 5  # steps below it before the episode ends
BASE_HEIGHT_TARGET = 0.52
FEET_HEIGHT_REF = 0.03
TRACKING_SIGMA = 0.25  # theirs has one per speed range, all 0.25
TRACKING_SPEED = (0.5, 2.0)  # command norms between which the reward factor rises
# Reward factor at norm 0, at TRACKING_SPEED[0] and at TRACKING_SPEED[1], per axis.
TRACKING_FACTOR = ((1.0, 1.33, 3.5), (1.0, 1.33, 2.0), (1.0, 1.33, 2.5))
TRACKING_STAND_FACTOR = (1.33, 1.33, 0.5)
KICK_STEPS = 150  # a velocity push every 3 s
KICK_SIGMA = (0.1, 0.5)  # m/s per axis: two weak pushes, then a strong one
PUSH_STEPS = (250, 100)  # a force push every 5 s, held 2 s
PUSH_FORCE_SIGMA = 10.0  # N per axis
PUSH_TORQUE_SIGMA = 2.0  # N m per axis
# Trunk centre-of-mass offset (m, x y z) and mass scale ranges: the privileged
# inputs give where in its range each is (bwalk_cfg.py randomizes within them).
TRUNK_COM = ((-0.15, 0.1), (-0.1, 0.1), (-0.1, 0.1))
TRUNK_MASS_SCALE = (0.8, 1.2)

REWARDS = (
    "terminate", "tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel", "base_height",
    "orientation", "torques", "torque_tiredness", "power", "lin_vel_z", "ang_vel_xy", "dof_vel",
    "dof_acc", "root_acc", "action_rate", "dof_pos_limits", "actions_in_range", "action_pos_limits",
    "torque_limits", "feet_slip", "feet_yaw_diff", "feet_yaw_mean", "feet_roll", "feet_distance",
    "feet_swing", "ground_pressure", "gait_phase_factor", "hip_roll", "feet_height",
)
DONES = ("fell", "velocity")
METRICS = ("velocity_error_x", "velocity_error_y", "velocity_error_yaw", "walking_steps")


# --- action -------------------------------------------------------------------


@dataclass(kw_only=True)
class BWalkActionCfg(BKickActionCfg):
    def build(self, env: ManagerBasedRlEnv) -> BWalkAction:
        return BWalkAction(self, env)


class BWalkAction(BKickAction):
    """The 12 leg targets and the step frequency. While ``still`` (the
    command is to stand) the step frequency is 0 and the phase holds."""

    def __init__(self, cfg: BWalkActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        self.still = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def process_actions(self, actions: torch.Tensor) -> None:
        phase = self.phase.clone()
        super().process_actions(actions)
        self.freq[self.still] = 0.0
        self.phase[:] = torch.where(self.still, phase, self.phase)


# --- mirror -------------------------------------------------------------------

_LEG_SWAP = tuple(range(6, 12)) + tuple(range(6))
_LEG_SIGN = (1.0, -1.0, -1.0, 1.0, 1.0, -1.0) * 2  # hip roll, hip yaw and ankle roll change sign


def _mirror_tables() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """(index, sign) of the mirrored actor inputs, (sign, offset) of the
    privileged inputs, and the sign of the actions (indexed like the legs)."""
    index, sign = list(range(ACTOR_DIM)), [1.0] * ACTOR_DIM

    def legs(start: int) -> None:
        for i in range(12):
            index[start + i], sign[start + i] = start + _LEG_SWAP[i], _LEG_SIGN[i]

    for f in range(HISTORY):
        base = f * FRAME
        sign[base + 1] = -1.0  # gravity y
        sign[base + 3] = sign[base + 5] = -1.0  # gyro x and z
        legs(base + 6)  # angles
        legs(base + 18)  # last targets
    base = HISTORY * FRAME
    sign[base + 1] = sign[base + 2] = -1.0  # command: sideways and turn
    sign[base + 3] = sign[base + 4] = -1.0  # phase + half a cycle
    legs(base + 5)  # joint velocities
    # Privileged: trunk com x y z and mass (each 0-1 within its range), linear
    # velocity, height, push force, push torque, 0.
    p_sign = [1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0]
    p_offset = [0.0, 1.0] + [0.0] * 13  # com y: u -> 1 - u
    return (torch.tensor(index), torch.tensor(sign), torch.tensor(p_sign), torch.tensor(p_offset),
            torch.tensor(_LEG_SIGN + (1.0,)))


_MIRROR = _mirror_tables()


def mirror_actor_obs(obs: torch.Tensor) -> torch.Tensor:
    index, sign = _MIRROR[0].to(obs.device), _MIRROR[1].to(obs.device)
    return obs[..., index] * sign


def mirror_privileged_obs(obs: torch.Tensor) -> torch.Tensor:
    return obs * _MIRROR[2].to(obs.device) + _MIRROR[3].to(obs.device)


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    index = torch.tensor(_LEG_SWAP + (12,), device=actions.device)
    return actions[..., index] * _MIRROR[4].to(actions.device)


def mirror(env, obs, actions):
    """rsl_rl's symmetry function: the batch followed by its left-right
    mirror. obs: TensorDict with "actor" (344) and "critic" (344 + 15)."""
    if obs is not None:
        mirrored = obs.clone()
        mirrored["actor"] = mirror_actor_obs(obs["actor"])
        critic = obs["critic"]
        mirrored["critic"] = torch.cat([mirror_actor_obs(critic[..., :ACTOR_DIM]),
                                        mirror_privileged_obs(critic[..., ACTOR_DIM:])], dim=-1)
        obs = torch.cat([obs, mirrored], dim=0)
    if actions is not None:
        actions = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs, actions


# --- command ------------------------------------------------------------------


@dataclass(kw_only=True)
class BWalkCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    action_name: str = "joint_pos"
    noise: bool = True
    """Observation noise. False: the actor sees the true state."""
    pushes: bool = True
    """Velocity pushes every 3 s and force pushes every 5 s."""
    rough: bool = False
    """The ground is rough.py's: a robot far in its border moves to the
    opposite border."""
    swing_scaling: bool = True
    """The second phase of their training: the swing reward falls with the
    commanded speed (to a quarter at a norm of 1), so that fast commands are
    learned from the tracking rewards."""
    lin_vel_x: tuple[float, float] = LIN_VEL_X
    lin_vel_y: tuple[float, float] = LIN_VEL_Y
    ang_vel: tuple[float, float] = ANG_VEL
    still_share: float = STILL_SHARE
    slow_share: float = SLOW_SHARE
    resampling_time_range: tuple[float, float] = (1e9, 1e9)  # this term times its own commands

    def build(self, env: ManagerBasedRlEnv) -> BWalkCommand:
        return BWalkCommand(self, env)


class BWalkCommand(CommandTerm):
    cfg: BWalkCommandCfg

    def __init__(self, cfg: BWalkCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        n, dev = self.num_envs, self.device
        ids, names = self.robot.find_bodies(FEET, preserve_order=True)
        assert tuple(names) == FEET, names
        self.foot_ids = list(ids)
        ids, _ = self.robot.find_bodies((TRUNK,), preserve_order=True)
        self.trunk_ids = list(ids)
        self.leg = torch.as_tensor(LEG, device=dev)
        self.offset = torch.as_tensor(OFFSET, device=dev)
        self.corners = torch.tensor(SOLE_CORNERS, device=dev)
        self.torque_ref = torch.tensor(TORQUE_REFERENCE, device=dev)
        self.ground = HeightMap(env.sim.mj_model, dev)  # the ground height under a point
        self.filtered_ground = torch.zeros(n, device=dev)  # under the trunk, smoothed (their base_height reward)
        self._step = -1
        self.fixed = False  # set_command: no new commands

        def z(*shape, dtype=torch.float):
            return torch.zeros(n, *shape, device=dev, dtype=dtype)

        self.commands = z(3)  # vx m/s, vy m/s, wz rad/s
        self.still = z(dtype=torch.bool)
        self.command_steps = z(dtype=torch.long)  # until the next command
        self.history = z(HISTORY, FRAME)  # oldest first
        self.terminate_counter = z()
        self.filtered_lin_vel, self.filtered_ang_vel = z(3), z(3)
        self.feet_vel_filtered = z(2, 3)
        self.walk_direction = torch.ones(n, device=dev)
        self.last_feet_pos = z(2, 3)
        self.last_contact = z(2, dtype=torch.bool)
        self.last_root_vel, self.last_dof_vel = z(6), z(12)
        self.push_force, self.push_torque = z(3), z(3)  # world frame
        self.kick_count = 0
        self.error_sum, self.error_steps = z(3), z()
        self.kin: dict[str, torch.Tensor] = {}
        self.rew = {name: z() for name in REWARDS}
        self.done = {name: z(dtype=torch.bool) for name in DONES}
        self.actor_obs, self.privileged_obs = z(ACTOR_DIM), z(PRIVILEGED_DIM)
        for name in METRICS:
            self.metrics[name] = z()

        model = env.sim.mj_model
        self._trunk_id = int(self.robot.indexing.root_body_id)
        self._trunk_nominal = (torch.as_tensor(model.body_ipos[self._trunk_id], device=dev, dtype=torch.float),
                               float(model.body_mass[self._trunk_id]))
        self._com_lo = torch.tensor([r[0] for r in TRUNK_COM], device=dev)
        self._com_span = torch.tensor([r[1] - r[0] for r in TRUNK_COM], device=dev)

    @property
    def command(self) -> torch.Tensor:
        return self.commands

    @property
    def action(self) -> BWalkAction:
        return self._env.action_manager.get_term(self.cfg.action_name)

    def set_command(self, command) -> None:
        """Hold this command (vx, vy, wz; one for all or one per env) from
        now on, for checks. All zeros: stand."""
        command = torch.as_tensor(command, dtype=torch.float, device=self.device)
        self.commands[:] = command
        self.still[:] = ~self.commands.any(dim=1)
        self.action.still[:] = self.still
        self.fixed = True

    # --- simulator state --------------------------------------------------------

    def _free(self) -> tuple[torch.Tensor, torch.Tensor]:
        """(pose 7, velocity 6: linear in the world, angular in the body) from
        qpos and qvel, which are current even before forward kinematics."""
        data, idx = self.robot.data.data, self.robot.data.indexing
        return data.qpos[:, idx.free_joint_q_adr], data.qvel[:, idx.free_joint_v_adr]

    def _kinematics(self) -> dict[str, torch.Tensor]:
        root, root_vel = self._free()
        data = self.robot.data
        feet_pos = data.body_link_pos_w[:, self.foot_ids]
        feet_quat = data.body_link_quat_w[:, self.foot_ids]
        ground = self.ground(root[:, :2])
        corners = feet_pos.unsqueeze(2) + quat_rotate(feet_quat.unsqueeze(2), self.corners.expand(1, 2, 4, 3))
        self.kin = {
            "root_quat": root[:, 3:7], "yaw": yaw_of(root[:, 3:7]), "root_vel": root_vel,
            "height": root[:, 2] - ground, "ground": ground, "root_z": root[:, 2],
            "feet_pos": feet_pos, "feet_yaw": yaw_of(feet_quat), "feet_roll": roll_of(feet_quat),
            "feet_vel": data.body_link_lin_vel_w[:, self.foot_ids],
            "contact": (corners[..., 2] - self.ground(corners[..., :2]) < 0.01).any(dim=2),
        }
        return self.kin

    # --- resets and commands ------------------------------------------------------

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        """A new episode: its first command is drawn in _update_command."""
        for t in (self.terminate_counter, self.filtered_ground, self.filtered_lin_vel, self.filtered_ang_vel, self.feet_vel_filtered,
                  self.history, self.error_sum, self.error_steps):
            t[env_ids] = 0
        self.last_contact[env_ids] = False
        self.walk_direction[env_ids] = 1.0
        self.command_steps[env_ids] = 0

    def _new_commands(self, env_ids: torch.Tensor) -> None:
        cfg, m, dev = self.cfg, len(env_ids), self.device
        if m == 0:
            return

        def uniform(lo_hi):
            return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(m, device=dev)

        command = torch.stack([uniform(cfg.lin_vel_x), uniform(cfg.lin_vel_y), uniform(cfg.ang_vel)], dim=1)
        still = torch.rand(m, device=dev) < cfg.still_share
        slow = ~still & (torch.rand(m, device=dev) < cfg.slow_share)
        norm = 0.001 + (SLOW_RANGE - 0.001) * torch.rand(m, 1, device=dev)
        command = torch.where(slow.unsqueeze(1), command * norm / (command.norm(dim=1, keepdim=True) + 1e-8),
                              command)
        command[still] = 0.0
        self.commands[env_ids] = command
        self.still[env_ids] = still
        self.action.still[env_ids] = still
        dt = self._env.step_dt
        self.command_steps[env_ids] = torch.randint(int(COMMAND_SECONDS[0] / dt), int(COMMAND_SECONDS[1] / dt),
                                                    (m,), device=dev)

    def _push(self) -> None:
        """Velocity pushes (their "kick") and force pushes on the trunk, all
        envs at once on a global clock."""
        n, dev, step = self.num_envs, self.device, self._env.common_step_counter
        if step % KICK_STEPS == 0:
            sigma = KICK_SIGMA[1] if self.kick_count % 3 == 2 else KICK_SIGMA[0]
            delta = 0.1 * torch.randn(n, 6, device=dev)
            delta[:, :2] = sigma * torch.randn(n, 2, device=dev)
            delta[self.still, :2] *= 0.5
            adr = self.robot.data.indexing.free_joint_v_adr
            self.robot.data.data.qvel[:, adr] += delta
            self.filtered_lin_vel[:, :2] += rotate2d(delta[:, :2], -self.kin["yaw"]) if self.kin else 0.0
            self.filtered_lin_vel[:, 2] += delta[:, 2]
            self.filtered_ang_vel += delta[:, 3:]
            self.kick_count += 1
        phase = step % PUSH_STEPS[0]
        if phase == 0:
            self.push_force = PUSH_FORCE_SIGMA * torch.randn(n, 3, device=dev)
            self.push_torque = PUSH_TORQUE_SIGMA * torch.randn(n, 3, device=dev)
        elif phase == PUSH_STEPS[1]:
            self.push_force = torch.zeros(n, 3, device=dev)
            self.push_torque = torch.zeros(n, 3, device=dev)
        if phase in (0, PUSH_STEPS[1]):
            self.robot.write_external_wrench_to_sim(self.push_force.unsqueeze(1), self.push_torque.unsqueeze(1),
                                                    body_ids=self.trunk_ids)

    # --- one step -----------------------------------------------------------------

    def advance(self) -> None:
        """Once per step, after physics: terminations and every reward term.
        Called by the step's first termination or reward term."""
        if self._step == self._env.common_step_counter:
            return
        self._step = self._env.common_step_counter
        k = self._kinematics()
        data = self.robot.data
        lin_vel_b, ang_vel_b = data.root_link_lin_vel_b, k["root_vel"][:, 3:6]
        # Their velocity filter is slow while walking and faster for small commands.
        ratio = (self.commands.norm(dim=1) / 0.1).clamp(0.0, 1.0)
        weight = (0.1 * ratio + 0.3 * (1.0 - ratio)).unsqueeze(1)
        self.filtered_lin_vel += weight * (lin_vel_b - self.filtered_lin_vel)
        self.filtered_ang_vel += weight * (ang_vel_b - self.filtered_ang_vel)
        self.feet_vel_filtered += 0.3 * (k["feet_vel"] - self.feet_vel_filtered)
        # 1 when the robot moves where the command points, less otherwise; it
        # matters in proportion to the commanded translation.
        cmd = self.commands
        share = torch.maximum(cmd[:, 0].abs(), cmd[:, 1].abs()).clamp(max=1.0)
        heading = wrap(torch.atan2(lin_vel_b[:, 1], lin_vel_b[:, 0]) - torch.atan2(cmd[:, 1], cmd[:, 0]))
        self.walk_direction = share * torch.exp(-torch.square(heading) / 0.5) + (1.0 - share)

        self.terminate_counter += ((self.terminate_counter > 0) | (k["height"] < TERMINATE_HEIGHT)).float()
        self.done["fell"] = self.terminate_counter > TERMINATE_STEPS
        self.done["velocity"] = k["root_vel"].square().sum(dim=1) > TERMINATE_VELOCITY
        self.filtered_ground += 0.2 * (k["ground"] - self.filtered_ground)
        self._rewards(k, self.action, self._env.step_dt)
        walking = (~self.still).float()
        error = torch.stack([(cmd[:, 0] - self.filtered_lin_vel[:, 0]).abs(),
                             (cmd[:, 1] - self.filtered_lin_vel[:, 1]).abs(),
                             (cmd[:, 2] - self.filtered_ang_vel[:, 2]).abs()], dim=1)
        self.error_sum += error * walking.unsqueeze(1)
        self.error_steps += walking
        mean = self.error_sum / self.error_steps.clamp(min=1.0).unsqueeze(1)
        for i, name in enumerate(METRICS[:3]):
            self.metrics[name][:] = mean[:, i]
        self.metrics["walking_steps"][:] = self.error_steps
        if self.cfg.rough:
            self._wrap()

    def _wrap(self) -> None:
        """A robot far in the border continues in the opposite border (flat
        there and here). advance() runs before the step's forward kinematics,
        so everything read afterwards has the new place."""
        data, adr = self.robot.data.data, self.robot.data.indexing.free_joint_q_adr
        for axis, (limit, shift) in enumerate(wrap_limits()):
            pos = data.qpos[:, adr[axis]]
            data.qpos[:, adr[axis]] = pos - shift * torch.sign(pos) * (pos.abs() > limit).float()

    def _tracking(self, axis: int, velocity: torch.Tensor) -> torch.Tensor:
        """Their tracking reward of one command axis: exp(-error^2 / sigma),
        shifted so that a large error is negative, worth more the faster the
        command, and scaled by how well the robot moves where it should."""
        cmd = self.commands
        norm = cmd.norm(dim=1)
        f0, f1, f2 = TRACKING_FACTOR[axis]
        lo, hi = TRACKING_SPEED
        factor = torch.where(norm < lo, f0 + (f1 - f0) * norm / lo,
                             f1 + (f2 - f1) * torch.square((norm - lo) / (hi - lo)).clamp(0.0, 1.0))
        if axis == 0:
            shift = 0.1 + 0.2 * cmd[:, 0].abs().clamp(0.0, 1.0)
        else:
            shift = 0.1 + 0.2 * (cmd[:, axis].abs() - 1.0).clamp(0.0, 1.0)
        direction = (self.walk_direction - shift) / (1.0 - shift)
        reward = (torch.exp(-torch.square(cmd[:, axis] - velocity) / TRACKING_SIGMA) - shift) / (1.0 - shift)
        walking = reward * torch.where(reward < 0.0, factor.clamp(min=1.0) + (1.0 - direction), factor * direction)
        standing = reward * factor * TRACKING_STAND_FACTOR[axis]
        return torch.where(self.still, standing, walking)

    def _rewards(self, k, act: BWalkAction, dt: float) -> None:
        r, data, cmd = self.rew, self.robot.data, self.commands
        phase, a, a_raw = act.phase, act.clipped, act.raw
        q = data.joint_pos[:, self.leg]
        qd = data.joint_vel[:, self.leg]
        tau = data.qfrc_actuator[:, self.leg]
        limits = data.joint_pos_limits[:, self.leg]
        feet_pos, contact = k["feet_pos"], k["contact"]
        speed = cmd.norm(dim=1)
        gait = act.freq > 1e-8

        r["terminate"] = (self.terminate_counter > 0).float()
        r["tracking_lin_vel_x"] = self._tracking(0, self.filtered_lin_vel[:, 0])
        r["tracking_lin_vel_y"] = self._tracking(1, self.filtered_lin_vel[:, 1])
        r["tracking_ang_vel"] = self._tracking(2, self.filtered_ang_vel[:, 2])
        r["base_height"] = torch.square(k["root_z"] - self.filtered_ground - BASE_HEIGHT_TARGET)
        r["orientation"] = data.projected_gravity_b[:, :2].square().sum(dim=1)
        r["torques"] = tau.square().sum(dim=1)
        r["torque_tiredness"] = torch.square(tau / self.torque_ref).clamp(max=1.0).sum(dim=1)
        r["power"] = (tau * qd).clamp(min=0.0).sum(dim=1)
        r["lin_vel_z"] = torch.square(self.filtered_lin_vel[:, 2])
        r["ang_vel_xy"] = k["root_vel"][:, 3:5].square().sum(dim=1)
        r["dof_vel"] = qd.square().sum(dim=1)
        r["dof_acc"] = torch.square((self.last_dof_vel - qd) / dt).sum(dim=1)
        r["root_acc"] = torch.square((self.last_root_vel - k["root_vel"]) / dt).sum(dim=1)
        r["action_rate"] = torch.square(act.last_clipped - a).sum(dim=1)
        span = limits[..., 1] - limits[..., 0]
        r["dof_pos_limits"] = ((q < limits[..., 0] + 0.025 * span) | (q > limits[..., 1] - 0.025 * span)).float().sum(dim=1)
        r["actions_in_range"] = (a_raw[:, :12] - a_raw[:, :12].clamp(-ACTION_CLIP, ACTION_CLIP)).abs().sum(dim=1)
        wanted = self.offset + a_raw[:, :12]
        r["action_pos_limits"] = ((wanted < limits[..., 0]) | (wanted > limits[..., 1])).float().sum(dim=1)
        r["torque_limits"] = (tau.abs() - self.torque_ref).clamp(min=0.0).sum(dim=1)
        not_first = (self._env.episode_length_buf > 1).float()
        r["feet_slip"] = (torch.square((self.last_feet_pos - feet_pos) / dt).sum(dim=2) * contact.float()).sum(dim=1) * not_first
        feet_yaw = k["feet_yaw"]
        r["feet_yaw_diff"] = torch.square(wrap(feet_yaw[:, 1] - feet_yaw[:, 0]))
        yaw_mean = feet_yaw.mean(dim=1) + math.pi * ((feet_yaw[:, 1] - feet_yaw[:, 0]).abs() > math.pi)
        r["feet_yaw_mean"] = torch.square(wrap(k["yaw"] - yaw_mean))
        r["feet_roll"] = k["feet_roll"].square().sum(dim=1)
        delta = feet_pos[:, 1, :2] - feet_pos[:, 0, :2]
        lateral = (torch.cos(k["yaw"]) * delta[:, 1] - torch.sin(k["yaw"]) * delta[:, 0]).abs()
        # Walking: the feet not closer than the reference. Standing: not wider than 80 % of it.
        moving = (speed / 0.1).clamp(0.0, 1.0)
        r["feet_distance"] = (moving * (FEET_DISTANCE_REF - lateral).clamp(0.0, 0.1)
                              + (1.0 - moving) * (lateral - 0.8 * FEET_DISTANCE_REF).clamp(0.0, 0.1) * 3.0)

        # Gait: the left foot swings around phase 0.25, the right around 0.75.
        swing = torch.stack([(phase - 0.25).abs() < 0.5 * SWING_PERIOD, (phase - 0.75).abs() < 0.5 * SWING_PERIOD],
                            dim=1) & gait.unsqueeze(1)
        swing_ratio = 1.0 - 0.75 * ((speed - 0.2) / 0.8).clamp(0.0, 1.0) if self.cfg.swing_scaling else 1.0
        r["feet_swing"] = (swing & ~contact).float().sum(dim=1) * swing_ratio
        touchdown = (~self.last_contact & contact).float()
        r["ground_pressure"] = -(touchdown * self.feet_vel_filtered[:, :, 2].clamp(max=0.0)).sum(dim=1)
        r["gait_phase_factor"] = (a_raw[:, 12] - a_raw[:, 12].clamp(-FREQ_CLIP, FREQ_CLIP)).abs()
        hip_roll = q[:, 1].abs() + q[:, 7].abs()
        r["hip_roll"] = torch.where(self.still, hip_roll, torch.zeros_like(hip_roll))
        other = feet_pos[:, [1, 0], 2]
        lift = torch.exp(-torch.square((feet_pos[:, :, 2] - other - FEET_HEIGHT_REF).clamp(max=0.0)) / 0.0005)
        r["feet_height"] = (swing.float() * (1.0 - lift)).sum(dim=1) * (1.0 - (speed / 0.5).clamp(max=1.0))

    def _update_metrics(self) -> None:
        pass

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        cfg, n, dev = self.cfg, self.num_envs, self.device
        per_step = env_ids is None
        scope = torch.ones(n, dtype=torch.bool, device=dev) if per_step else \
            torch.zeros(n, dtype=torch.bool, device=dev).index_fill_(0, env_ids, True)
        if per_step:
            if cfg.pushes:
                self._push()
            self.command_steps -= 1
        if not self.fixed:
            self._new_commands((scope & (self.command_steps <= 0)).nonzero().flatten())
        k = self._kinematics()
        data = self.robot.data
        act = self.action
        still = self.still

        gravity, gyro = data.projected_gravity_b, k["root_vel"][:, 3:6]
        q = data.joint_pos_biased[:, self.leg] - self.offset
        qd = data.joint_vel[:, self.leg]
        if cfg.noise:
            # More noise while standing (theirs: otherwise the K1 sways slowly).
            s = still.float().unsqueeze(1)
            gravity = gravity + (0.01 + 0.01 * s) * torch.randn(n, 3, device=dev)
            gyro = gyro + (0.1 + 0.05 * s) * torch.randn(n, 3, device=dev)
            q = q + (0.01 + 0.01 * s) * torch.randn(n, 12, device=dev)
            qd = qd + 0.5 * torch.randn(n, 12, device=dev)
        frame = torch.cat([gravity, gyro, q, act.clipped[:, :12], torch.zeros(n, 2, device=dev)], dim=1)
        history = self.history.roll(-1, dims=1) if per_step else self.history.clone()
        history[:, -1] = frame
        if cfg.noise and per_step:
            # While standing the older frames get noise again every step.
            sigma = torch.cat([torch.full((3,), 0.02), torch.full((3,), 0.15), torch.full((12,), 0.02),
                               torch.full((12,), 0.01), torch.zeros(2)]).to(dev)
            aged = history[:, :-1] + sigma * torch.randn(n, HISTORY - 1, FRAME, device=dev)
            history[:, :-1] = torch.where(still[:, None, None], aged, history[:, :-1])
        self.history = torch.where(scope[:, None, None], history, self.history)

        phase = 2 * math.pi * act.phase
        gait = (act.freq > 1e-8).float()
        obs = torch.cat([
            self.history.flatten(1), self.commands,
            (torch.cos(phase) * gait).unsqueeze(1), (torch.sin(phase) * gait).unsqueeze(1),
            qd * VEL_FACTOR, act.clipped[:, 12:13], torch.zeros(n, 6, device=dev),
        ], dim=1)
        self.actor_obs = torch.where(scope.unsqueeze(1), obs, self.actor_obs)

        model = self._env.sim.model
        com = (model.body_ipos[:, self._trunk_id] - self._trunk_nominal[0] - self._com_lo) / self._com_span
        mass = ((model.body_mass[:, self._trunk_id] / self._trunk_nominal[1] - TRUNK_MASS_SCALE[0])
                / (TRUNK_MASS_SCALE[1] - TRUNK_MASS_SCALE[0]))
        lin_vel, height = data.root_link_lin_vel_b, k["height"]
        if cfg.noise:
            lin_vel = lin_vel + 0.05 * torch.randn(n, 3, device=dev)
            height = height + 0.02 * torch.randn(n, device=dev)
        conj = k["root_quat"] * torch.tensor([1.0, -1.0, -1.0, -1.0], device=dev)
        privileged = torch.cat([com, mass.unsqueeze(1), lin_vel, height.unsqueeze(1),
                                0.1 * quat_rotate(conj, self.push_force), 0.5 * quat_rotate(conj, self.push_torque),
                                torch.zeros(n, 1, device=dev)], dim=1)
        self.privileged_obs = torch.where(scope.unsqueeze(1), privileged, self.privileged_obs)

        # What the next step compares with.
        keep = ~scope
        self.last_feet_pos = torch.where(keep[:, None, None], self.last_feet_pos, k["feet_pos"])
        self.last_contact = torch.where(keep.unsqueeze(1), self.last_contact, k["contact"])
        self.last_root_vel = torch.where(keep.unsqueeze(1), self.last_root_vel, k["root_vel"])
        self.last_dof_vel = torch.where(keep.unsqueeze(1), self.last_dof_vel, data.joint_vel[:, self.leg])


# --- manager terms ------------------------------------------------------------


def _term(env: ManagerBasedRlEnv, command_name: str) -> BWalkCommand:
    term = env.command_manager.get_term(command_name)
    term.advance()
    return term


def bwalk_reward(env: ManagerBasedRlEnv, name: str, command_name: str = "walk") -> torch.Tensor:
    return _term(env, command_name).rew[name]


def bwalk_done(env: ManagerBasedRlEnv, name: str, command_name: str = "walk") -> torch.Tensor:
    return _term(env, command_name).done[name]


def bwalk_actor_obs(env: ManagerBasedRlEnv, command_name: str = "walk") -> torch.Tensor:
    return env.command_manager.get_term(command_name).actor_obs


def bwalk_critic_obs(env: ManagerBasedRlEnv, command_name: str = "walk") -> torch.Tensor:
    return env.command_manager.get_term(command_name).privileged_obs
