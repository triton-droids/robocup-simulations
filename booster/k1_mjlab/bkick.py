"""B-Human's K1 kick training environment (their IsaacGymRL task K1_Ball) in mjlab.

One policy, no reference motion: the ball appears 0.4-1.5 m from the robot at
any bearing, the robot walks to it and kicks it in a requested direction at a
requested speed, three or four times per episode. docs/bhuman-kick-spec.md
describes their environment line by line; this file follows it and names the
same quantities. Their code: github.com/bhuman/IsaacGymRL (Apache-2.0),
envs/t1_ball.py and envs/K1_Ball.yaml.

What is here:
  BKickAction    their 13 actions: 12 leg targets (default + clip(a, +-2), no
                 scale) and the step-frequency offset; it also holds the gait
                 phase. Arms and head are held at B-Human's stand pose.
  BKickCommand   everything about the ball and the kick: where the ball is
                 put, the kick request (direction, range, flags), when a kick
                 counts, ball-only resets inside an episode, the reward terms,
                 the 59 actor inputs with their noise and the 16 privileged
                 critic inputs.
  bkick_reward, bkick_done, bkick_actor_obs, bkick_critic_obs
                 thin manager terms reading BKickCommand.

Control touch (ours, off unless control_touch). In their environment any touch
is the kick and the ball is replaced 0.4 s later, so a ball that rolls into
the robot's feet before it is ready counts as a kick in a random direction,
and stopping a pass before kicking it cannot be learned. With control_touch, a
touch of a moving ball that does not make it faster (by CONTROL_MARGIN within
CONTROL_STEPS) is not a kick: no kick reward or penalty, the ball stays, and
the next touch is detected.

Dribble (ours, off unless dribble_probability > 0). A ball can ask for a
dribble instead of a kick: keep the ball rolling in the requested direction at
the requested speed (DRIBBLE_SPEED) and stay with it. The request uses the
kick's inputs (direction, target speed) and sets input 49, which their kick
never uses, to 1. The ball is not replaced after a touch; the direction and
speed change every few seconds; after DRIBBLE_SECONDS the ball gets a new
request, usually without being moved (a kick of the dribbled ball, or another
dribble). Their walk reward leads the robot behind the ball as for a kick; the
kick rewards are off and dribble_velocity and dribble_near take their place.

Step order. mjlab computes terminations and rewards before commands; B-Human
updates the ball state first. So BKickCommand.advance() does the post-physics
update (kick detection, reward terms) and is called by the first termination
or reward term of the step; BKickCommand._update_command, which mjlab calls
after the resets, does the ball-only resets and builds the observations.

Differences from their training environment (by choice, see bkick_cfg.py for
the robot and physics):
  - The step frequency acts in the step it is output (as their robot code
    does); their training used the previous step's.
  - The frequency input is clipped at +-0.5, the ball at 2 m and its speed at
    2 m/s (their robot code); training fed the frequency clipped at +-2 and
    the ball as it was.
  - The gait phase starts at a random value each episode (theirs carried on).
  - The joint velocity input is MuJoCo's, not a 2 ms finite difference.
  - Torque-based penalties use the torque of the last physics step, not the
    mean over the ten.
  - No heavy ball, no "inaccurate kick" flag (both off in their config), no
    teleporting at a field border (there is none), no pseudo time-outs.
  - Privileged inputs 8-13 (push force and torque) are 0: pushes here are
    velocity changes.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from bhuman_k1 import ACTION_CLIP, FEET, FREQ_BASE, FREQ_CLIP, LEG, OFFSET, STAND_POSE
from k1_contract import JOINTS, POLICY_DT
from mjlab.managers.action_manager import ActionTerm, ActionTermCfg
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg

from k1_mjlab.ball import BALL

if TYPE_CHECKING:
    from mjlab.entity import Entity
    from mjlab.envs import ManagerBasedRlEnv

ACTOR_DIM = 59
PRIVILEGED_DIM = 16
ACTION_DIM = 13

# Sole corners and sole origin in the ankle-roll link frame (their
# feet_edge_pos, feet_sole_pos).
SOLE_CORNERS = ((0.1185, 0.035, -0.038), (0.1185, -0.035, -0.038),
                (-0.0665, 0.035, -0.038), (-0.0665, -0.035, -0.038))
SOLE_ORIGIN = (0.0, 0.0, -0.038)
# URDF efforts of their K1 (hip pitch, roll, yaw, knee, ankle pitch, roll):
# only the torque penalties use them.
TORQUE_REFERENCE = (30.0, 35.0, 20.0, 40.0, 20.0, 20.0) * 2

BALL_FACTOR = 0.1  # ball position, velocity and target speed inputs
VEL_FACTOR = 0.1  # joint velocity input
BALL_CLIP = 2.0  # a farther ball is fed at 2 m, a faster one at 2 m/s (their robot code)
BALL_DECELERATION = 0.3  # m/s^2, their ball model: speed = sqrt(2 * 0.3 * range)
STRONG_RANGE = 20.0  # m
NORMAL_RANGE = (0.5, 20.0)  # m, uniform_log
BALL_DISTANCE = (0.4, 1.5)  # m, uniform_log: a still ball
BALL_DISTANCE_MOVING = (0.6, 1.5)  # m: a rolling ball
BALL_SPEED_MOVING = (0.0, 7.5)  # m/s per axis, uniform_log
TIME_AFTER_KICK = 20  # steps a kicked ball is watched before the next one
KICKS_PER_EPISODE = 3
BALL_EPISODE_STEPS = 1500  # 30 s per ball
TERMINATE_HEIGHT = 0.30  # m
TERMINATE_STEPS = 5  # steps below it before the episode ends
TERMINATE_VELOCITY = 400.0  # sum of squared root velocities
BASE_HEIGHT_TARGET = 0.50
SWING_PERIOD = 0.2  # of the gait cycle
FEET_DISTANCE_REF = 0.192
FEET_HEIGHT_REF = 0.02
KICK_POSE_Y = 0.06
KICK_POSE_X = -0.35
BALL_AVOIDANCE = 0.55
CLIP_SPEED_NEAR_BALL = 0.5
ROLLING_DISTANCE = (1.0, 2.0)  # m
ROLLING_SPEED = (0.8, 1.8)  # m/s at the start; rolling friction takes about 0.3 m/s per second
ROLLING_MISS = 0.4  # m: how far beside the robot the ball is aimed, at most
ROLLING_KICK_SPEED = 0.3  # m/s before the kick: above it, the kick counts as one of a rolling ball
CONTROL_STEPS = 5  # steps after a touch of a moving ball until it is a kick or a control touch
CONTROL_MARGIN = 0.2  # m/s: a kick makes the ball at least this much faster than it was
DRIBBLE_SPEED = (0.3, 1.0)  # m/s: the requested ball speed
DRIBBLE_SECONDS = (8.0, 16.0)  # how long one ball is dribbled
DRIBBLE_HOLD_SECONDS = (3.0, 8.0)  # how long a direction and speed are held
DRIBBLE_TURN_SIGMA = 1.0  # rad: the change of direction at a new request
DRIBBLE_REARM = 10  # steps after a touch until the next one is detected
DRIBBLE_NEAR = (0.7, 1.2)  # m from the feet: full reward within the first, none beyond the second
DRIBBLE_VELOCITY_SIGMA = 0.15  # (m/s)^2
DRIBBLE_TURN_GRACE = 2.0  # s after a new direction without a penalty for where the ball still rolls
DRIBBLE_WALK_MARGIN = 0.2  # m/s above the requested ball speed that the walk reward pays near a dribbled ball
DRIBBLE_SMOOTH_SECONDS = 1.0  # the ball velocity the dribble rewards judge is smoothed over this
DRIBBLE_TARGET_DISTANCE = 50.0  # m: the point the direction aims at
BALL_BUFFER = 9  # ball positions kept: up to 160 ms old
BALL_STILL_SPEED = 1e-2  # m/s; theirs 1e-4 (a MuJoCo ball at rest creeps more)

REWARDS = (
    "terminate", "base_height", "orientation", "torques", "torque_tiredness", "power", "lin_vel_z",
    "ang_vel_xy", "dof_vel", "dof_acc", "root_acc", "action_rate", "dof_pos_limits", "actions_in_range",
    "action_pos_limits", "torque_limits", "feet_slip", "feet_yaw_diff", "feet_yaw_mean", "feet_roll",
    "feet_swing", "feet_distance", "ground_pressure", "gait_phase_factor", "feet_height",
    "ball_kick_velocity", "ball_kick_velocity_strong", "ball_kick_direction", "ball_walk_speed",
    "ball_walk_target_overshoot", "ball_sole_yaw", "dribble_velocity", "dribble_near", "dribble_progress",
)
KICK_REWARDS = ("ball_kick_velocity", "ball_kick_velocity_strong", "ball_kick_direction",
                "ball_walk_target_overshoot", "ball_sole_yaw")  # off while dribbling
DONES = ("fell", "velocity", "kicks_done", "ball_time_out")


def wrap(angle: torch.Tensor) -> torch.Tensor:
    return torch.remainder(angle + math.pi, 2 * math.pi) - math.pi


def rotate2d(v: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(angle), torch.sin(angle)
    return torch.stack([c * v[..., 0] - s * v[..., 1], s * v[..., 0] + c * v[..., 1]], dim=-1)


def yaw_of(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def roll_of(quat_wxyz: torch.Tensor) -> torch.Tensor:
    w, x, y, z = quat_wxyz.unbind(-1)
    return torch.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))


def quat_rotate(quat_wxyz: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    w, u = quat_wxyz[..., :1], quat_wxyz[..., 1:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def uniform_log(n: int, lo: float, hi: float, device) -> torch.Tensor:
    """Their "uniform_log": lo + (hi - lo) * U / k, k = -ln(clip(U', 0.0067, 0.37)).
    k is 0.994 in 63 % of draws (nearly uniform), up to 5 otherwise (toward lo)."""
    k = -torch.log(torch.rand(n, device=device).clamp(0.0067, 0.37))
    return lo + (hi - lo) * torch.rand(n, device=device) / k


# --- action -------------------------------------------------------------------


@dataclass(kw_only=True)
class BKickActionCfg(ActionTermCfg):
    def build(self, env: ManagerBasedRlEnv) -> BKickAction:
        return BKickAction(self, env)


class BKickAction(ActionTerm):
    """12 leg targets and the step frequency. The encoder bias (the joint
    calibration error, mjlab's dr.encoder_bias) shifts the targets as it
    shifts the measured angles, as on a robot whose motors control the angle
    they measure (their dof_pos_offset)."""

    cfg: BKickActionCfg
    _entity: Entity

    def __init__(self, cfg: BKickActionCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg=cfg, env=env)
        assert list(self._entity.joint_names) == JOINTS, self._entity.joint_names
        n, dev = self.num_envs, self.device
        self.leg = torch.as_tensor(LEG, device=dev)
        self.offset = torch.as_tensor(OFFSET, device=dev)
        self.stand = torch.as_tensor(STAND_POSE, device=dev)
        self.raw = torch.zeros(n, ACTION_DIM, device=dev)
        self.clipped = torch.zeros(n, ACTION_DIM, device=dev)  # legs +-2, frequency +-0.5
        self.last_clipped = torch.zeros(n, ACTION_DIM, device=dev)
        self.freq = torch.full((n,), FREQ_BASE, device=dev)
        self.phase = torch.rand(n, device=dev)
        self.target = self.stand.repeat(n, 1)

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def raw_action(self) -> torch.Tensor:
        return self.raw

    def process_actions(self, actions: torch.Tensor) -> None:
        self.raw[:] = actions
        self.last_clipped[:] = self.clipped
        self.clipped[:, :12] = actions[:, :12].clamp(-ACTION_CLIP, ACTION_CLIP)
        self.clipped[:, 12] = actions[:, 12].clamp(-FREQ_CLIP, FREQ_CLIP)
        self.freq[:] = FREQ_BASE + self.clipped[:, 12]
        self.phase[:] = torch.fmod(self.phase + POLICY_DT * self.freq, 1.0)
        data = self._entity.data
        limits = data.joint_pos_limits[:, self.leg]
        legs = self.offset - data.encoder_bias[:, self.leg] + self.clipped[:, :12]
        self.target[:, self.leg] = torch.maximum(torch.minimum(legs, limits[..., 1]), limits[..., 0])

    def apply_actions(self) -> None:
        self._entity.set_joint_position_target(self.target)

    def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
        if env_ids is None:
            env_ids = slice(None)
        data = self._entity.data
        self.raw[env_ids] = 0.0
        # Their robot code starts the "last targets" at the measured angles.
        start = (data.joint_pos_biased[env_ids][:, self.leg] - self.offset).clamp(-ACTION_CLIP, ACTION_CLIP)
        self.clipped[env_ids] = 0.0
        self.clipped[env_ids, :12] = start
        self.last_clipped[env_ids] = self.clipped[env_ids]
        self.freq[env_ids] = FREQ_BASE
        self.phase[env_ids] = torch.rand_like(self.phase[env_ids])
        self.target[env_ids] = self.stand


# --- command ------------------------------------------------------------------


@dataclass
class BKickStage:
    """The values their staged training changes (envs/readme.md, "Training
    kick"). The defaults are K1_Ball.yaml's, the first stage; FINAL_STAGE is
    the last. The reward weights that change are in bkick_cfg.py."""

    random_ball_reset: tuple[float, float, float] = (1e-4, 1e-4, 1e-4)
    """Per step: a ball near the feet or just kicked is replaced. By (no
    deviation, deviation allowed, deviation allowed and strong)."""
    random_ball_distance_reset: float = 5e-5
    reset_ball_request: float = 1e-4
    """Per step, while approaching: a new direction and range for the same ball."""
    add_ball_vel: float = 1e-5
    add_ball_vel_in_direction: float = 1e-5
    kick_direction_sigma: float = 1.0
    ball_velocity_sigma: float = 1.0
    ball_distance_offset: float = 0.3
    ball_rotation_offset: float = 0.1
    kick_pose_increase: float = 0.025
    kick_direction_negative_factor: float = 0.1
    target_sole_yaw_angle: float = 0.0
    target_sole_yaw_sigma: float = 1.0
    sole_yaw_direction_penalty: bool = True
    allow_deviation_probability: float = 0.0


FINAL_STAGE = BKickStage(
    random_ball_reset=(0.01, 0.02, 0.02),
    random_ball_distance_reset=5e-4,
    reset_ball_request=5e-3,
    add_ball_vel=1e-4,
    add_ball_vel_in_direction=1e-4,
    kick_direction_sigma=0.2,
    ball_velocity_sigma=0.5,
    ball_distance_offset=0.7,
    ball_rotation_offset=0.2,
    kick_pose_increase=0.2,
    kick_direction_negative_factor=3.0,
    target_sole_yaw_angle=1.5705,
    target_sole_yaw_sigma=0.1,
    allow_deviation_probability=0.5,
)


@dataclass(kw_only=True)
class BKickCommandCfg(CommandTermCfg):
    entity_name: str = "robot"
    ball_name: str = BALL
    action_name: str = "joint_pos"
    ball_radius: float = 0.095
    stage: BKickStage = field(default_factory=BKickStage)
    noise: bool = True
    """Observation noise, ball delay and ball freeze. False: the actor sees
    the true, current state."""
    moving_ball_probability: float = 0.5
    force_ball_close: float = 0.1
    keep_old_ball: float = 0.2
    ball_freeze_at_kick: float = 0.2
    strong_probability: float = 0.5
    perception_delay_ms: tuple[float, float] | None = None
    """Our perception instead of their 20-60 ms ball delay (needs ``noise``):
    the ball position is sampled at ``perception_rate_hz`` and arrives this
    late; both are drawn per ball. The robot's own motion since the sample
    is taken as known (odometry), as in their model."""
    perception_rate_hz: tuple[float, float] = (20.0, 30.0)
    fix_ball_motion: bool = False
    """Their code rolls every moving ball toward +x +y of the world and pushes
    balls only to the robot's right. True: rolling balls go in any direction
    and pushes go to either side."""
    rolling_ball_probability: float = 0.0
    """Share of new balls that roll in toward the robot (ROLLING_*): from
    1-2 m away at 0.8-1.8 m/s, aimed up to 0.4 m beside it, so that the ball
    is still moving when the robot meets it. Their moving balls are mostly
    fast, slowed down by rule and at rest before the kick."""
    escape_distance: float | None = None
    """A ball not yet kicked and farther than this from the robot (m) is
    replaced, without counting as a kick. None: never (theirs)."""
    control_touch: bool = False
    """A touch that only slows or deflects a moving ball is not the kick
    (module docstring, "Control touch")."""
    dribble_probability: float = 0.0
    """Share of requests that are a dribble (module docstring)."""
    dribble_speed: tuple[float, float] = DRIBBLE_SPEED
    dribble_keep_ball: float = 0.6
    """After a dribble the ball stays where it is with this probability and
    gets a new request (``keep_old_ball`` after a kick)."""
    record: bool = False
    """Keep one dict per finished kick in ``kicks`` (for checks)."""
    resampling_time_range: tuple[float, float] = (1e9, 1e9)  # per episode only

    def build(self, env: ManagerBasedRlEnv) -> BKickCommand:
        return BKickCommand(self, env)


class BKickCommand(CommandTerm):
    cfg: BKickCommandCfg

    def __init__(self, cfg: BKickCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot: Entity = env.scene[cfg.entity_name]
        self.ball: Entity = env.scene[cfg.ball_name]
        n, dev = self.num_envs, self.device
        ids, names = self.robot.find_bodies(FEET, preserve_order=True)
        assert tuple(names) == FEET, names
        self.foot_ids = list(ids)
        self.leg = torch.as_tensor(LEG, device=dev)
        self.offset = torch.as_tensor(OFFSET, device=dev)
        self.corners = torch.tensor(SOLE_CORNERS, device=dev)
        self.sole_origin = torch.tensor(SOLE_ORIGIN, device=dev)
        self.torque_ref = torch.tensor(TORQUE_REFERENCE, device=dev)
        self.env_ids = torch.arange(n, device=dev)
        self._step = -1
        self.kicks: list[dict] = []

        def z(*shape, dtype=torch.float):
            return torch.zeros(n, *shape, device=dev, dtype=dtype)

        # request
        self.strong, self.allow_deviation = z(dtype=torch.bool), z(dtype=torch.bool)
        self.target = z(2)  # where the ball should end up (world)
        self.range, self.direction = z(), z()  # m; rad in the trunk-yaw frame
        self.global_direction = z()
        self.request_changed = z()
        # ball and kick state
        self.ball_steps = z(dtype=torch.long)
        self.kicked_counter, self.still_counter = z(), z()
        self.ball_reset_counter = z(dtype=torch.long)
        self.close = torch.ones(n, device=dev)  # ball_close_to_kick_pose (C)
        self.inside = z()  # inside_kick_pose_counter (K)
        self.vel_before_kick, self.vel_at_kick = z(), z()
        self.pos_at_kick = z(3)
        self.changed_ball_vel, self.freeze = z(dtype=torch.bool), z(dtype=torch.bool)
        self.overshoot, self.obvious_leg = z(), z()
        self.sole_yaw_ratio = z()
        self.filtered_ball = z(2)
        self.kick_pose = z(2)
        self.translation_ratio = z()
        self.reset_ball = z(dtype=torch.bool)
        self.ball_fresh, self.env_fresh = z(dtype=torch.bool), z(dtype=torch.bool)
        self.kick_foot_right = z(dtype=torch.bool)
        self.escaped = 0  # balls replaced because they rolled away
        self.pending = z(dtype=torch.bool)  # touched, not yet known to be a kick (control_touch)
        self.control_touches = z(dtype=torch.long)  # of the current ball
        self.control_total = 0
        # dribble
        self.dribble, self.touched = z(dtype=torch.bool), z(dtype=torch.bool)
        self.dribble_speed = z()
        self.ball_vel_smooth = z(2)  # the ball's velocity, smoothed over DRIBBLE_SMOOTH_SECONDS
        self.smooth_restart = z(dtype=torch.bool)  # a new request: the smoothing starts at the ball's velocity
        self.dribble_grace = z(dtype=torch.long)  # steps left of DRIBBLE_TURN_GRACE
        self.dribble_hold, self.dribble_end = z(dtype=torch.long), z(dtype=torch.long)
        # Sums over all envs, for checks: steps count from a ball's first touch.
        self.dribble_totals = dict.fromkeys(
            ("steps", "near_steps", "along_speed", "target_speed", "velocity_error", "touches", "balls",
             "untouched", "lost", "smooth_error"), 0.0)
        # observation of the ball
        self.ball_buffer = z(BALL_BUFFER, 3)  # world positions, newest last
        self.ball_age = z(dtype=torch.long)  # policy steps the observed ball is old
        self.perception = z(3)  # delay s, sampling period s, sampling phase s
        self.ball_rel, self.last_ball_rel, self.ball_vel_rel = z(2), z(2), z(2)
        self.odo_buffer, self.odo_factor = z(10, 3), z(2)
        # robot state kept between steps
        self.terminate_counter = z()
        self.filtered_lin_vel, self.filtered_ang_vel = z(3), z(3)
        self.feet_vel_filtered = z(2, 3)
        self.swing_counter = z(2)
        self.last_feet_pos, self.last_world_pose = z(2, 3), z(3)
        self.last_contact = z(2, dtype=torch.bool)
        self.last_ball_vel, self.last_root_vel, self.last_dof_vel = z(3), z(6), z(12)
        self.kin: dict[str, torch.Tensor] = {}
        self.rew = {name: z() for name in REWARDS}
        self.done = {name: z(dtype=torch.bool) for name in DONES}
        self.actor_obs, self.privileged_obs = z(ACTOR_DIM), z(PRIVILEGED_DIM)
        for name in ("kicks", "kick_direction_error", "kick_speed_error", "kick_speed", "left_kicks",
                     "rolling_kicks", "rolling_kick_direction_error", "balls_escaped",
                     "dribble_steps", "dribble_near_steps", "dribble_velocity_error", "dribble_touches",
                     "control_touches"):
            self.metrics[name] = z()

        model = env.sim.mj_model
        trunk = self.robot.indexing.root_body_id
        self._trunk_id = int(trunk)
        self._trunk_nominal = (torch.as_tensor(model.body_ipos[self._trunk_id], device=dev, dtype=torch.float),
                               float(model.body_mass[self._trunk_id]))

    @property
    def command(self) -> torch.Tensor:
        """[direction (trunk-yaw frame, rad), target ball speed (m/s), strong]."""
        return torch.stack([self.direction, self.target_speed(), self.strong.float()], dim=1)

    @property
    def action(self) -> BKickAction:
        return self._env.action_manager.get_term(self.cfg.action_name)

    def target_speed(self) -> torch.Tensor:
        return torch.where(self.dribble, self.dribble_speed, torch.sqrt(2 * BALL_DECELERATION * self.range))

    # --- simulator state --------------------------------------------------------

    def _free(self, entity: Entity) -> tuple[torch.Tensor, torch.Tensor]:
        """(pose 7, velocity 6: linear in the world, angular in the body) from
        qpos and qvel, which are current even before forward kinematics."""
        data, idx = entity.data.data, entity.data.indexing
        return data.qpos[:, idx.free_joint_q_adr], data.qvel[:, idx.free_joint_v_adr]

    def _set_ball_velocity(self, env_ids: torch.Tensor, vel_xy: torch.Tensor) -> None:
        adr = self.ball.data.indexing.free_joint_v_adr
        self.ball.data.data.qvel[env_ids[:, None], adr[None, :2]] = vel_xy

    def _kinematics(self) -> dict[str, torch.Tensor]:
        root, root_vel = self._free(self.robot)
        ball, ball_vel = self._free(self.ball)
        data = self.robot.data
        feet_pos = data.body_link_pos_w[:, self.foot_ids]
        feet_quat = data.body_link_quat_w[:, self.foot_ids]
        ground = self._env.scene.env_origins[:, 2]
        corners = feet_pos.unsqueeze(2) + quat_rotate(feet_quat.unsqueeze(2), self.corners.expand(1, 2, 4, 3))
        height = corners[..., 2] - ground[:, None, None]
        origin = (feet_pos + quat_rotate(feet_quat, self.sole_origin.expand(1, 2, 3))).mean(dim=1)
        sole_distance = torch.linalg.norm(corners[..., :2] - ball[:, None, None, :2], dim=-1).min(dim=2).values
        self.kin = {
            "root_pos": root[:, :3], "yaw": yaw_of(root[:, 3:7]), "root_vel": root_vel,
            "height": root[:, 2] - ground,
            "ball_pos": ball[:, :3], "ball_vel": ball_vel[:, :3],
            "feet_pos": feet_pos, "feet_yaw": yaw_of(feet_quat), "feet_roll": roll_of(feet_quat),
            "feet_vel": data.body_link_lin_vel_w[:, self.foot_ids],
            "contact": (height < 0.01).any(dim=2), "feet_height": height.min(dim=2).values,
            "origin": origin, "sole_distance": sole_distance,
        }
        return self.kin

    def _observed_ball(self, k: dict[str, torch.Tensor]) -> torch.Tensor:
        """The ball in the robot frame (sole origin, trunk yaw) as perception
        gives it: late by its delay, or frozen at the kick."""
        if self.cfg.noise and self.cfg.perception_delay_ms is not None:
            # The newest camera sample that has arrived: taken at a multiple of
            # the period, at least the delay ago.
            delay, period, phase = self.perception.unbind(1)
            arrived = self.ball_steps * self._env.step_dt - delay - phase
            age = delay + torch.remainder(arrived, period)
            self.ball_age = torch.round(age / self._env.step_dt).long().clamp(0, BALL_BUFFER - 1)
        delayed = self.ball_buffer[self.env_ids, BALL_BUFFER - 1 - self.ball_age]
        pos = torch.where(self.freeze.unsqueeze(1), self.pos_at_kick, delayed)
        return rotate2d(pos[:, :2] - k["origin"][:, :2], -k["yaw"])

    # --- resets -------------------------------------------------------------------

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        """A new episode. The robot was just written to qpos; forward
        kinematics has not run, so what needs the feet waits for
        _update_command (env_fresh, ball_fresh)."""
        for t in (self.terminate_counter, self.filtered_lin_vel, self.filtered_ang_vel, self.feet_vel_filtered,
                  self.swing_counter, self.ball_reset_counter):
            t[env_ids] = 0
        # Theirs: the ball is seen 20, 40 or 60 ms late, drawn per episode.
        self.ball_age[env_ids] = (torch.randint(1, 4, (len(env_ids),), device=self.device)
                                  if self.cfg.noise else 0)
        self.reset_ball[env_ids] = False
        self.env_fresh[env_ids] = True
        self._reset_ball(env_ids, keep_old=False)

    def _reset_ball(self, env_ids: torch.Tensor, keep_old: bool = True) -> None:
        """A new ball and request (their _reset_ball_idx)."""
        if len(env_ids) == 0:
            return
        n, dev, cfg = len(env_ids), self.device, self.cfg
        self.strong[env_ids] = torch.rand(n, device=dev) < cfg.strong_probability
        self.allow_deviation[env_ids] = torch.rand(n, device=dev) < cfg.stage.allow_deviation_probability
        self.changed_ball_vel[env_ids] = False
        keep = torch.where(self.dribble[env_ids], cfg.dribble_keep_ball, cfg.keep_old_ball)
        new = torch.rand(n, device=dev) > keep if keep_old else torch.ones(n, dtype=torch.bool, device=dev)
        dribble = self._draw_dribble(env_ids)
        self.dribble[env_ids] = dribble
        self.strong[env_ids] &= ~dribble
        self.allow_deviation[env_ids] &= ~dribble
        self.touched[env_ids] = False
        self.smooth_restart[env_ids] = True
        self.dribble_grace[env_ids] = 0
        self.control_touches[env_ids] = 0
        self.dribble_end[env_ids] = (torch.empty(n, device=dev).uniform_(*DRIBBLE_SECONDS) / self._env.step_dt).long()
        self._spawn_ball(env_ids[new])
        self._request(env_ids)
        self.ball_steps[env_ids] = 0
        for t in (self.overshoot, self.obvious_leg, self.sole_yaw_ratio, self.odo_buffer):
            t[env_ids] = 0
        self.freeze[env_ids] = False
        self.odo_factor[env_ids] = 0.01 * torch.randn(n, 2, device=dev)
        if cfg.perception_delay_ms is not None:
            lo, hi = cfg.perception_delay_ms
            rate = torch.empty(n, device=dev).uniform_(*cfg.perception_rate_hz)
            self.perception[env_ids, 0] = torch.empty(n, device=dev).uniform_(lo, hi) / 1000.0
            self.perception[env_ids, 1] = 1.0 / rate
            self.perception[env_ids, 2] = torch.rand(n, device=dev) / rate

    def _draw_dribble(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Which of the new requests are a dribble."""
        return torch.rand(len(env_ids), device=self.device) < self.cfg.dribble_probability

    def _spawn_ball(self, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        n, dev, cfg = len(env_ids), self.device, self.cfg
        self.request_changed[env_ids] = 0
        root, _ = self._free(self.robot)
        root = root[env_ids]
        moving = torch.rand(n, device=dev) < cfg.moving_ball_probability
        distance = torch.where(moving, uniform_log(n, *BALL_DISTANCE_MOVING, dev), uniform_log(n, *BALL_DISTANCE, dev))
        vel = torch.zeros(n, 2, device=dev)
        vel[moving] = torch.stack([uniform_log(n, *BALL_SPEED_MOVING, dev),
                                   uniform_log(n, *BALL_SPEED_MOVING, dev)], dim=1)[moving]
        if cfg.fix_ball_motion:
            heading = 2 * math.pi * torch.rand(n, device=dev)
            vel = torch.linalg.norm(vel, dim=1, keepdim=True) * torch.stack([torch.cos(heading), torch.sin(heading)], dim=1)
        bearing = yaw_of(root[:, 3:7]) + torch.randint(-180, 180, (n,), device=dev) * (math.pi / 180)
        unit = torch.stack([torch.cos(bearing), torch.sin(bearing)], dim=1)
        # 5 % of the rolling balls roll straight at the robot.
        at_robot = moving & (torch.rand(n, device=dev) < 0.05)
        vel = torch.where(at_robot.unsqueeze(1), -unit * torch.linalg.norm(vel, dim=1, keepdim=True), vel)
        # Some balls start at rest at the nearest distance (walking around it).
        close = torch.rand(n, device=dev) < cfg.force_ball_close
        vel[close] = 0.0
        distance = torch.where(close, torch.where(moving, BALL_DISTANCE_MOVING[0], BALL_DISTANCE[0]), distance)
        # Balls that roll in: toward a point near the robot, slow enough to meet.
        rolling = torch.rand(n, device=dev) < cfg.rolling_ball_probability
        if rolling.any():
            distance = torch.where(rolling, torch.empty(n, device=dev).uniform_(*ROLLING_DISTANCE), distance)
            miss = torch.empty(n, device=dev).uniform_(-ROLLING_MISS, ROLLING_MISS)
            aim = -distance.unsqueeze(1) * unit + miss.unsqueeze(1) * torch.stack([-unit[:, 1], unit[:, 0]], dim=1)
            roll = torch.empty(n, 1, device=dev).uniform_(*ROLLING_SPEED) * aim / torch.linalg.norm(aim, dim=1, keepdim=True)
            vel = torch.where(rolling.unsqueeze(1), roll, vel)

        state = torch.zeros(n, 13, device=dev)
        state[:, :2] = root[:, :2] + distance.unsqueeze(1) * unit
        state[:, 2] = self._env.scene.env_origins[env_ids, 2] + cfg.ball_radius
        state[:, 3] = 1.0
        state[:, 7:9] = vel
        self.ball.write_root_state_to_sim(state, env_ids)
        self.ball_buffer[env_ids] = state[:, None, :3]
        self.last_ball_vel[env_ids, :2] = vel
        self.last_ball_vel[env_ids, 2] = 0.0

    def _request(self, env_ids: torch.Tensor, turn: bool = False) -> None:
        """A new kick direction and range for the ball where it is (their
        _resample_kick_ball). A dribble: a direction, a ball speed and how
        long they hold; ``turn``: the direction changes from the current one."""
        if len(env_ids) == 0:
            return
        n, dev = len(env_ids), self.device
        root, _ = self._free(self.robot)
        ball, _ = self._free(self.ball)
        yaw = yaw_of(root[env_ids, 3:7])
        direction = wrap(yaw + math.pi * (2 * torch.rand(n, device=dev) - 1))
        rng = torch.where(self.strong[env_ids], STRONG_RANGE, uniform_log(n, *NORMAL_RANGE, dev))
        dribble = self.dribble[env_ids]
        if turn:
            direction = wrap(self.global_direction[env_ids] + DRIBBLE_TURN_SIGMA * torch.randn(n, device=dev))
        rng = torch.where(dribble, DRIBBLE_TARGET_DISTANCE, rng)
        self.dribble_speed[env_ids] = torch.empty(n, device=dev).uniform_(*self.cfg.dribble_speed)
        self.dribble_hold[env_ids] = (torch.empty(n, device=dev).uniform_(*DRIBBLE_HOLD_SECONDS)
                                      / self._env.step_dt).long()
        unit = torch.stack([torch.cos(direction), torch.sin(direction)], dim=1)
        self.target[env_ids] = ball[env_ids, :2] + rng.unsqueeze(1) * unit
        self.range[env_ids] = rng
        self.global_direction[env_ids] = direction
        self.direction[env_ids] = wrap(direction - yaw)
        self.kick_pose[env_ids] = ball[env_ids, :2] + KICK_POSE_X * unit
        self.close[env_ids] = 1.0
        for t in (self.kicked_counter, self.inside, self.still_counter, self.vel_before_kick, self.vel_at_kick):
            t[env_ids] = 0
        self.ball_fresh[env_ids] = True

    # --- post-physics update (before terminations and rewards) ------------------

    def advance(self) -> None:
        """Once per step, after physics: is the ball kicked, where is the kick
        pose, which balls reset, and every reward term. Called by the step's
        first termination or reward term."""
        if self._step == self._env.common_step_counter:
            return
        self._step = self._env.common_step_counter
        cfg, st, dev, n = self.cfg, self.cfg.stage, self.device, self.num_envs
        dt = self._env.step_dt
        radius = cfg.ball_radius
        k = self._kinematics()
        act = self.action
        data = self.robot.data
        yaw, ball_pos, ball_vel = k["yaw"], k["ball_pos"], k["ball_vel"].clone()

        self.ball_steps += 1
        self.request_changed += 1
        lin_vel_b, ang_vel_b = data.root_link_lin_vel_b, k["root_vel"][:, 3:6]
        self.filtered_lin_vel += 0.1 * (lin_vel_b - self.filtered_lin_vel)
        self.filtered_ang_vel += 0.1 * (ang_vel_b - self.filtered_ang_vel)
        self.feet_vel_filtered += 0.3 * (k["feet_vel"] - self.feet_vel_filtered)
        self.ball_buffer = self.ball_buffer.roll(-1, dims=1)
        self.ball_buffer[:, -1] = ball_pos

        # 1) Is the ball kicked? The nearer sole kicks.
        l_dis, r_dis = k["sole_distance"].unbind(1)
        min_dis = torch.minimum(l_dis, r_dis)
        right = l_dis >= r_dis
        foot = right.long()
        ball_acc = torch.linalg.norm(ball_vel[:, :2] - self.last_ball_vel[:, :2], dim=1)
        foot_xy = k["feet_pos"][self.env_ids, foot, :2]
        sole_move = foot_xy - self.last_feet_pos[self.env_ids, foot, :2]
        sole_to_ball = ball_pos[:, :2] - foot_xy
        toward = wrap(torch.atan2(sole_move[:, 1], sole_move[:, 0])
                      - torch.atan2(sole_to_ball[:, 1], sole_to_ball[:, 0])).abs() < math.pi / 2
        allow_kick = ((toward & (self.ball_steps > 5) & (torch.linalg.norm(sole_move, dim=1) / dt > 0.1)
                       & (k["feet_height"][self.env_ids, foot] > 0.003)) | (self.ball_steps > 50))
        kicked_now = (((self.still_counter > 10) & (ball_acc > 0.01)) | ((ball_acc > 0.1) & allow_kick)) \
            & (min_dis < radius + 0.05)
        first = kicked_now & (self.kicked_counter == 0)
        self.kick_foot_right = torch.where(first, right, self.kick_foot_right)
        self.metrics["dribble_touches"] += (first & self.dribble).float()
        self.dribble_totals["touches"] += float((first & self.dribble).sum())
        self.touched |= first
        self.kicked_counter += ((self.kicked_counter > 0) | kicked_now).float()
        kicked = self.kicked_counter > 0
        self.pos_at_kick = torch.where(kicked.unsqueeze(1), self.pos_at_kick, ball_pos)

        # 3) The ball as observed. A kick may freeze it (the robot often does
        # not see the ball while kicking).
        if cfg.noise:
            self.freeze |= (self.kicked_counter == 1) & (torch.rand(n, device=dev) < cfg.ball_freeze_at_kick)
        self.ball_rel = self._observed_ball(k)
        self.ball_vel_rel = rotate2d(ball_vel[:, :2], -yaw)
        speed = torch.linalg.norm(ball_vel, dim=1)

        # 4) Direction and range point at the fixed target from where the ball is.
        to_target = self.target - ball_pos[:, :2]
        self.global_direction = torch.atan2(to_target[:, 1], to_target[:, 0])
        self.range = torch.linalg.norm(to_target, dim=1).clamp(max=STRONG_RANGE)
        self.direction = wrap(self.global_direction - yaw)
        direction = self.direction

        # 5) Counters; a fast ball not yet kicked is slowed down.
        ball_distance = torch.linalg.norm(self.ball_rel, dim=1)
        self.still_counter = torch.where(kicked, self.still_counter,
                                         torch.where(speed < BALL_STILL_SPEED, self.still_counter + 1, 0.0))
        self.vel_at_kick = torch.where(self.kicked_counter <= 1, speed, torch.maximum(self.vel_at_kick, speed))
        self.vel_before_kick = torch.where(kicked, self.vel_before_kick, speed)
        self.pending = (kicked & ~self.dribble & (self.vel_before_kick > ROLLING_KICK_SPEED)
                        & (self.vel_at_kick < self.vel_before_kick + CONTROL_MARGIN)) if cfg.control_touch \
            else torch.zeros_like(kicked)
        slow = (~kicked & (speed > 1.5) & ~(self.dribble & self.touched)).nonzero().flatten()
        if len(slow):
            factor = 0.97 - 0.2 * (ball_distance[slow] - 2).clamp(min=0.0)
            ball_vel[slow] *= factor.unsqueeze(1)
            self._set_ball_velocity(slow, ball_vel[slow, :2])

        # 6-8) The ball in the kick-direction frame; how close the robot is to
        # the kick pose (C: -1 in it, 1 far), and for how long (K).
        bk = rotate2d(self.ball_rel, -direction)
        rotation_ratio = ((direction.abs() - st.ball_rotation_offset) / 0.4).clamp(0.0, 1.0)
        old_obvious = self.obvious_leg.clone()
        self.obvious_leg = torch.where((self.obvious_leg * bk[:, 1] > 0) | (bk[:, 1].abs() > 0.05),
                                       torch.sign(bk[:, 1]), 0.0)
        self.overshoot = torch.where((old_obvious != self.obvious_leg) & (self.obvious_leg == 0)
                                     & (self.ball_steps > 25), 10.0, self.overshoot - 1)
        y_ratio = ((bk[:, 1].abs() - 2 * KICK_POSE_Y) / (2 * radius)).clamp(0.0, 1.0)
        self.translation_ratio = ((torch.atan2(bk[:, 1], bk[:, 0]).abs() - 0.3) / 1.2).clamp(0.0, 1.0)
        distance_ratio = ((ball_distance - st.ball_distance_offset) / 0.4).clamp(0.0, 1.0)
        pose_ratio = torch.stack([y_ratio, distance_ratio, rotation_ratio, self.translation_ratio]).max(dim=0).values
        self.close = torch.maximum(torch.minimum(-1.0 + 2.0 * pose_ratio, self.close + 2 * dt), self.close - 2 * dt)
        increase = torch.where(kicked, 0.0, st.kick_pose_increase)
        self.inside = torch.where((self.close < 1) | (self.kicked_counter > 1),
                                  (self.inside + increase).clamp(max=1.0), 0.0)
        lowpass = torch.where(pose_ratio == 1.0, 0.9, 0.2).unsqueeze(1)
        self.filtered_ball = (1 - lowpass) * self.filtered_ball + lowpass * bk
        unit = torch.stack([torch.cos(self.global_direction), torch.sin(self.global_direction)], dim=1)
        self.kick_pose = ball_pos[:, :2] + (KICK_POSE_X * self.close.clamp(min=0.0)).unsqueeze(1) * unit

        # 9) Rarely, the ball is pushed while the robot approaches.
        candidates = ~kicked & ~self.changed_ball_vel & (min_dis > 0.35) & (min_dis < 0.55)
        push = (candidates & (torch.rand(n, device=dev) < st.add_ball_vel)).nonzero().flatten()
        if len(push):
            v = torch.stack([0.5 * torch.rand(len(push), device=dev),
                             (0.5 * torch.rand(len(push), device=dev) - 0.5) * 2.0], dim=1)  # y in [-1, 0]
            if cfg.fix_ball_motion:
                v[:, 1] = torch.rand(len(push), device=dev) - 0.5
            self._set_ball_velocity(push, rotate2d(v, yaw[push]))
            self.changed_ball_vel[push] = True
        candidates = candidates & ~self.changed_ball_vel & (self.translation_ratio < 1) & (self.ball_rel[:, 0] > 0)
        push = (candidates & (torch.rand(n, device=dev) < st.add_ball_vel_in_direction)).nonzero().flatten()
        if len(push):
            angle = direction[push] + 0.5 * torch.randn(len(push), device=dev)
            strength = 0.5 * (torch.rand(len(push), device=dev) + 1.0) / 2.0
            v = strength.unsqueeze(1) * torch.stack([torch.cos(angle), torch.sin(angle)], dim=1)
            self._set_ball_velocity(push, rotate2d(v, yaw[push]))
            self.changed_ball_vel[push] = True

        # 10) The kicking sole's yaw against the kick direction.
        target_yaw = torch.where(right, -1.0, 1.0) * st.target_sole_yaw_angle
        sole_yaw = k["feet_yaw"][self.env_ids, foot]
        yaw_ratio = torch.exp(-torch.square(wrap(target_yaw - (sole_yaw - self.global_direction)))
                              / st.target_sole_yaw_sigma)
        self.sole_yaw_ratio = torch.where(self.kicked_counter <= 1, yaw_ratio,
                                          torch.minimum(yaw_ratio, self.sole_yaw_ratio))

        # A new request for the same ball while approaching.
        again = ((self.close < 1.0) & (min_dis < 0.5) & (min_dis > 0.25) & ~kicked & ~self.dribble
                 & (torch.rand(n, device=dev) < st.reset_ball_request)).nonzero().flatten()
        if len(again):
            self._request(again)
            self.request_changed[again] = 0
            kicked = self.kicked_counter > 0
            direction = self.direction
        # A dribble's direction and speed change when their time is up.
        self.dribble_hold -= 1
        turn = (self.dribble & (self.dribble_hold <= 0) & ~kicked).nonzero().flatten()
        if len(turn):
            self._request(turn, turn=True)
            self.request_changed[turn] = 0
            self.dribble_grace[turn] = int(DRIBBLE_TURN_GRACE / dt)
            direction = self.direction

        self._update_odometry(k)
        self._terminations(k, min_dis, kicked & ~self.pending)
        self._rewards(k, act, kicked, direction, speed, dt)
        # A control touch: the ball was not made faster. It stays and the
        # next touch is detected.
        control = self.pending & (self.kicked_counter >= CONTROL_STEPS) & ~self.reset_ball
        self.control_touches += control.long()
        self.metrics["control_touches"] += control.float()
        self.control_total += int(control.sum())
        self.kicked_counter[control] = 0
        self.still_counter[control] = 0
        self.freeze &= ~control
        # A dribbled ball stays: the touch is over after DRIBBLE_REARM steps
        # and the next one is detected.
        rearm = self.dribble & (self.kicked_counter >= DRIBBLE_REARM)
        self.kicked_counter[rearm] = 0
        self.still_counter[rearm] = 0
        self.freeze &= ~rearm

    def _update_odometry(self, k: dict[str, torch.Tensor]) -> None:
        """How far the robot's step odometry moved in the last 10 steps: the
        ball noise grows with it."""
        def soles(feet_pos, pose):
            rel = rotate2d(feet_pos[:, :, :2] - pose[:, None, :2], -pose[:, None, 2])
            return rel[:, 0], rel[:, 1]
        pose = torch.cat([k["origin"][:, :2], k["yaw"].unsqueeze(1)], dim=1)
        last_l, last_r = soles(self.last_feet_pos, self.last_world_pose)
        cur_l, cur_r = soles(k["feet_pos"], pose)
        left_up = (k["feet_height"][:, 0] > k["feet_height"][:, 1]).unsqueeze(1)
        trans = 0.5 * torch.where(left_up, (last_l - last_r) - (cur_l - cur_r), (cur_r - cur_l) - (last_r - last_l))
        rot = pose[:, 2] - self.last_world_pose[:, 2]
        self.odo_buffer = self.odo_buffer.roll(-1, dims=1)
        self.odo_buffer[:, -1] = torch.cat([trans.abs(), rot.abs().unsqueeze(1)], dim=1)
        self.kin["pose"] = pose

    def _terminations(self, k, min_dis, kicked) -> None:
        cfg, st, n, dev = self.cfg, self.cfg.stage, self.num_envs, self.device
        self.terminate_counter += ((self.terminate_counter > 0) | (k["height"] < TERMINATE_HEIGHT)).float()
        self.done["fell"] = self.terminate_counter > TERMINATE_STEPS
        self.done["velocity"] = k["root_vel"].square().sum(dim=1) > TERMINATE_VELOCITY

        dribble = self.dribble
        reset_ball = (self.kicked_counter >= TIME_AFTER_KICK) & ~dribble
        probability = torch.full((n,), st.random_ball_reset[0], device=dev)
        probability[self.allow_deviation] = st.random_ball_reset[1]
        probability[self.allow_deviation & self.strong] = st.random_ball_reset[2]
        more_kicks = self.ball_reset_counter < KICKS_PER_EPISODE
        reset_ball |= ((torch.rand(n, device=dev) < probability) & more_kicks & ~dribble
                       & (((self.close < 1.0) & (min_dis < SOLE_CORNERS[0][0] + cfg.ball_radius))
                          | (self.kicked_counter > 1)))
        reset_ball |= (more_kicks & (min_dis > 0.3) & (min_dis < 0.5) & ~dribble
                       & (torch.rand(n, device=dev) < st.random_ball_distance_reset))
        if cfg.escape_distance is not None:
            away = torch.linalg.norm(k["ball_pos"][:, :2] - k["root_pos"][:, :2], dim=1) > cfg.escape_distance
            escaped = away & ~kicked & ~reset_ball
            self.metrics["balls_escaped"] += escaped.float()
            self.escaped += int(escaped.sum())
            self.dribble_totals["lost"] += float((escaped & dribble & self.touched).sum())
            reset_ball |= escaped
        # A dribble ends after its time and counts as one of the episode's kicks.
        ended = dribble & (self.ball_steps >= self.dribble_end) & ~reset_ball
        self.dribble_totals["balls"] += float(ended.sum())
        self.dribble_totals["untouched"] += float((ended & ~self.touched).sum())
        reset_ball |= ended
        kicked = (kicked & ~dribble) | ended
        self.ball_reset_counter += (reset_ball & kicked).long()
        self.done["kicks_done"] = (self.ball_reset_counter > KICKS_PER_EPISODE) & reset_ball
        self.done["ball_time_out"] = self.ball_steps > BALL_EPISODE_STEPS
        self.reset_ball = reset_ball
        self._record_kicks((reset_ball & kicked & ~dribble).nonzero().flatten(), k)

    def _record_kicks(self, env_ids: torch.Tensor, k) -> None:
        """Statistics of the kicks that end now (their ball is replaced)."""
        if len(env_ids) == 0:
            return
        travel = k["ball_pos"][env_ids, :2] - self.pos_at_kick[env_ids, :2]
        wanted = self.target[env_ids] - self.pos_at_kick[env_ids, :2]
        error = wrap(torch.atan2(travel[:, 1], travel[:, 0]) - torch.atan2(wanted[:, 1], wanted[:, 0])).abs()
        target_speed = torch.sqrt(2 * BALL_DECELERATION * torch.linalg.norm(wanted, dim=1).clamp(max=STRONG_RANGE))
        speed = self.vel_at_kick[env_ids]
        self.metrics["kicks"][env_ids] += 1
        self.metrics["kick_direction_error"][env_ids] += torch.rad2deg(error)
        self.metrics["kick_speed_error"][env_ids] += (speed - target_speed).abs()
        self.metrics["kick_speed"][env_ids] += speed
        self.metrics["left_kicks"][env_ids] += (~self.kick_foot_right[env_ids]).float()
        rolling = (self.vel_before_kick[env_ids] > ROLLING_KICK_SPEED).float()
        self.metrics["rolling_kicks"][env_ids] += rolling
        self.metrics["rolling_kick_direction_error"][env_ids] += rolling * torch.rad2deg(error)
        if self.cfg.record:
            for i, e in enumerate(env_ids.tolist()):
                self.kicks.append({
                    "env": e, "direction_error_deg": float(torch.rad2deg(error[i])), "speed": float(speed[i]),
                    "target_speed": float(target_speed[i]), "strong": bool(self.strong[e]),
                    "ball_speed_before": float(self.vel_before_kick[e]),
                    "right_foot": bool(self.kick_foot_right[e]), "steps": int(self.ball_steps[e]),
                    "full_window": bool(self.kicked_counter[e] >= TIME_AFTER_KICK),
                    "control_touches": int(self.control_touches[e]),
                })

    # --- rewards ----------------------------------------------------------------

    def _rewards(self, k, act: BKickAction, kicked, direction, speed, dt) -> None:
        st, r, data = self.cfg.stage, self.rew, self.robot.data
        phase, a, a_raw = act.phase, act.clipped, act.raw
        q = data.joint_pos[:, self.leg]
        qd = data.joint_vel[:, self.leg]
        tau = data.qfrc_actuator[:, self.leg]
        limits = data.joint_pos_limits[:, self.leg]
        height = k["height"]
        gravity = data.projected_gravity_b
        feet_pos, contact = k["feet_pos"], k["contact"]
        not_first = (self.ball_steps > 1).float()

        r["terminate"] = (self.terminate_counter > 0).float()
        r["base_height"] = torch.square(height - BASE_HEIGHT_TARGET)
        r["orientation"] = gravity[:, :2].square().sum(dim=1) * torch.where(kicked, 2.0, 1.0)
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
        wanted = self.offset + a[:, :12]
        r["action_pos_limits"] = ((wanted < limits[..., 0]) | (wanted > limits[..., 1])).float().sum(dim=1)
        r["torque_limits"] = (tau.abs() - self.torque_ref).clamp(min=0.0).sum(dim=1)
        r["feet_slip"] = (torch.square((self.last_feet_pos - feet_pos) / dt).sum(dim=2) * contact.float()).sum(dim=1) * not_first
        feet_yaw = k["feet_yaw"]
        r["feet_yaw_diff"] = torch.square(wrap(feet_yaw[:, 1] - feet_yaw[:, 0]))
        yaw_mean = feet_yaw.mean(dim=1) + math.pi * ((feet_yaw[:, 1] - feet_yaw[:, 0]).abs() > math.pi)
        r["feet_yaw_mean"] = torch.square(wrap(k["yaw"] - yaw_mean))
        r["feet_roll"] = k["feet_roll"].square().sum(dim=1)
        delta = feet_pos[:, 1, :2] - feet_pos[:, 0, :2]
        lateral = (torch.cos(k["yaw"]) * delta[:, 1] - torch.sin(k["yaw"]) * delta[:, 0]).abs()
        r["feet_distance"] = (FEET_DISTANCE_REF - lateral).clamp(0.0, 0.1)

        # Gait: the left foot swings around phase 0.25, the right around 0.75.
        swing = torch.stack([(phase - 0.25).abs() < 0.5 * SWING_PERIOD, (phase - 0.75).abs() < 0.5 * SWING_PERIOD], dim=1)
        in_air = swing & ~contact
        self.swing_counter = (self.swing_counter + torch.where(in_air, 1.0, -0.2)).clamp(min=0.0)
        r["feet_swing"] = (in_air & (self.swing_counter < 7.1)).float().sum(dim=1)
        touchdown = (~self.last_contact & contact).float()
        r["ground_pressure"] = -(touchdown * (self.feet_vel_filtered[:, :, 2] + 0.2).clamp(max=0.0)).sum(dim=1)
        r["gait_phase_factor"] = torch.square(a_raw[:, 12].clamp(-ACTION_CLIP, ACTION_CLIP) - a[:, 12])
        other = feet_pos[:, [1, 0], 2]
        lift = torch.exp(-torch.square((feet_pos[:, :, 2] - other - FEET_HEIGHT_REF).clamp(max=0.0)) / 0.0005)
        r["feet_height"] = (swing.float() * (1.0 - lift)).sum(dim=1)

        # The kick: direction (D), then speed scaled by it.
        n_kick = self.kicked_counter
        window = kicked.float() * (1.0 - ((n_kick - 1) / 50).clamp(0.0, 1.0)) * (n_kick - 1 <= 10).float()
        angle_error = wrap(direction - torch.atan2(self.ball_vel_rel[:, 1], self.ball_vel_rel[:, 0]))
        d = (2.0 * torch.exp(-torch.square(angle_error) / st.kick_direction_sigma) - 1.0) * window
        inside = torch.where(self.allow_deviation, 1.0, torch.square(self.inside))
        sole_yaw = torch.where(self.allow_deviation, 1.0, 0.5 + 0.5 * self.sole_yaw_ratio)
        if not st.sole_yaw_direction_penalty:
            sole_yaw = torch.ones_like(sole_yaw)
        height_ratio = ((height - 0.45) / 0.04).clamp(0.0, 1.0)
        negative = (st.kick_direction_negative_factor * (1.0 - 0.9 * self.vel_before_kick.clamp(max=2.0) / 2.0)
                    * (0.1 + 0.9 * ((self.request_changed - 0.25 / dt) / (0.5 / dt)).clamp(0.0, 1.0)))
        d = torch.where(d < 0, d * negative, d * height_ratio * inside * sole_yaw)
        d = torch.where(self.pending, 0.0, d)  # not a kick yet, perhaps a control touch
        r["ball_kick_direction"] = d
        v_kick = self.vel_at_kick
        hit = torch.exp(-torch.square(self.target_speed() - v_kick) / st.ball_velocity_sigma) * (n_kick > 1).float()
        r["ball_kick_velocity"] = torch.where(d < 0, d * 0.1 * v_kick, hit * d)
        r["ball_kick_velocity_strong"] = v_kick * torch.where(d < 0, 0.1 * d, d) * self.strong.float()
        r["ball_walk_target_overshoot"] = ((self.overshoot.clamp(min=0.0) / 10.0)
                                           * (1.0 - ((speed - 0.3) / 0.7).clamp(0.0, 1.0)) * (~kicked).float())
        r["ball_sole_yaw"] = inside * self.sole_yaw_ratio * (d > 0).float()
        r["ball_walk_speed"] = self._walk_speed_reward(k, d, direction)
        vel = k["ball_vel"][:, :2]
        self.ball_vel_smooth += (self._env.step_dt / DRIBBLE_SMOOTH_SECONDS) * (vel - self.ball_vel_smooth)
        self.ball_vel_smooth = torch.where(self.smooth_restart.unsqueeze(1), vel, self.ball_vel_smooth)
        self.smooth_restart[:] = False
        self.dribble_grace = (self.dribble_grace - 1).clamp(min=0)
        self._dribble_rewards(k)

    def _dribble_rewards(self, k) -> None:
        """Both velocity rewards judge the ball's velocity smoothed over
        DRIBBLE_SMOOTH_SECONDS: a robot dribbles by taps, after each the ball
        is faster than asked and then slows, and it is the mean that counts.
        (On the velocity of the moment, dribble_v0 and v1 rolled the ball at
        55-60 % of the request; v1's dribble_progress summed to nothing, the
        fast and sideways moments after a tap cancelling the rest.)
        dribble_velocity: against the requested velocity, 0 for a ball at
        rest, 1 on the request, negative the wrong way. dribble_progress: the
        speed along the request as a share of the requested speed, less the
        speed above it and the speed sideways; it grows with every bit of
        speed, where dribble_velocity is flat far from the request. Both only
        while the ball is near the feet, and neither is negative for
        DRIBBLE_TURN_GRACE after a new direction: the ball still rolls where
        it was asked to a moment ago, and a penalty for that teaches a slow
        ball. dribble_near: the ball is near."""
        r, dribble = self.rew, self.dribble
        unit = torch.stack([torch.cos(self.global_direction), torch.sin(self.global_direction)], dim=1)
        raw, vel = k["ball_vel"][:, :2], self.ball_vel_smooth
        wanted = self.dribble_speed
        error = torch.linalg.norm(vel - wanted.unsqueeze(1) * unit, dim=1)
        raw_error = torch.linalg.norm(raw - wanted.unsqueeze(1) * unit, dim=1)
        at_rest = torch.exp(-torch.square(wanted) / DRIBBLE_VELOCITY_SIGMA)
        track = ((torch.exp(-torch.square(error) / DRIBBLE_VELOCITY_SIGMA) - at_rest) / (1.0 - at_rest)).clamp(min=-1.0)
        distance = torch.linalg.norm(k["ball_pos"][:, :2] - k["origin"][:, :2], dim=1)
        near = 1.0 - ((distance - DRIBBLE_NEAR[0]) / (DRIBBLE_NEAR[1] - DRIBBLE_NEAR[0])).clamp(0.0, 1.0)
        floor = torch.where(self.dribble_grace > 0, 0.0, -1.0)
        r["dribble_velocity"] = torch.maximum(track, floor) * near * dribble.float()
        r["dribble_near"] = near * dribble.float()
        along = (vel * unit).sum(dim=1)
        sideways = torch.abs(vel[:, 0] * unit[:, 1] - vel[:, 1] * unit[:, 0])
        progress = (torch.minimum(along, wanted) - (along - wanted).clamp(min=0.0) - sideways) / wanted.clamp(min=0.1)  # 0 off a dribble
        r["dribble_progress"] = torch.maximum(progress.clamp(-1.0, 1.0), floor) * near * dribble.float()
        for name in KICK_REWARDS:
            r[name] = torch.where(dribble, 0.0, r[name])
        active = (dribble & self.touched).float()
        within = active * (distance < DRIBBLE_NEAR[1]).float()
        self.metrics["dribble_steps"] += active
        self.metrics["dribble_near_steps"] += within
        self.metrics["dribble_velocity_error"] += active * raw_error
        t = self.dribble_totals
        t["steps"] += float(active.sum())
        t["near_steps"] += float(within.sum())
        t["along_speed"] += float((active * (raw * unit).sum(dim=1)).sum())
        t["target_speed"] += float((active * wanted).sum())
        t["velocity_error"] += float((active * raw_error).sum())
        t["smooth_error"] += float((active * error).sum())

    def _walk_target(self, k, direction) -> torch.Tensor:
        """Where to walk (trunk-yaw frame): the kick pose, a little to one
        side so one foot is behind the ball; around the ball when the robot
        stands on its wrong side."""
        yaw, root, ball = k["yaw"], k["root_pos"][:, :2], k["ball_pos"][:, :2]
        pose = rotate2d(self.kick_pose - root, -yaw)
        extra = ((self.translation_ratio - 0.5) / 0.5).clamp(min=0.0) * (self.cfg.ball_radius + 0.1)
        side = torch.stack([-torch.sin(direction), torch.cos(direction)], dim=1) * (KICK_POSE_Y + extra).unsqueeze(1)
        left = (self.filtered_ball[:, 1] < 0)
        walk_target = torch.where(left.unsqueeze(1), pose + side, pose - side)

        b = rotate2d(ball - root, -self.global_direction)  # the ball in the kick-direction frame
        ratio = torch.where(self.close < 1, 0.0, (-b[:, 0] / 0.3).clamp(0.0, 1.0))
        bx = b[:, 0] + (b[:, 1].abs() / 0.3).clamp(0.0, 1.0) * -0.2 \
            + torch.maximum(-b[:, 0], 1.0 - b[:, 1].abs() / 0.3).clamp(0.0, 1.0) * 0.3
        by = b[:, 1] + torch.where(left, 1.0, -1.0) * BALL_AVOIDANCE
        side_target = rotate2d(torch.stack([bx, by], dim=1), self.global_direction - yaw)
        return walk_target * (1.0 - ratio).unsqueeze(1) + side_target * ratio.unsqueeze(1)

    def _walk_speed_reward(self, k, d, direction) -> torch.Tensor:
        """Walk toward the walk target, turn toward the ball, slow down near it."""
        allow_positive = (d >= 0).float()
        v = self.filtered_lin_vel[:, :2]
        w = self.filtered_ang_vel[:, 2]
        too_much_rotation = 1.0 - ((w.abs() - 4.0) / 0.5).clamp(min=0.0)
        ball_b = rotate2d(k["ball_pos"][:, :2] - k["root_pos"][:, :2], -k["yaw"])
        vision = 2.0 * torch.exp(-torch.square(torch.atan2(ball_b[:, 1], ball_b[:, 0])) / 0.75) - 1.0
        negative_turn = torch.minimum(-(w.abs() - 0.3).clamp(0.0, 1.0), vision.clamp(max=0.0))
        turn = torch.where(w * self.ball_rel[:, 1] >= 0.0, allow_positive, negative_turn)

        target = self._walk_target(k, direction)
        angle = wrap(torch.atan2(target[:, 1], target[:, 0]) - torch.atan2(v[:, 1], v[:, 0]))
        walk = 2.0 * torch.exp(-torch.square(angle) / 0.75) - 1.0
        walk = torch.where(walk < 0, -4.0, walk)  # their -1 times (3 + 1) times negative_walk_speed_factor 1
        walk = torch.where(self.close < 1, walk.clamp(min=-1.0), walk * allow_positive)

        turn = w.abs() * turn
        turn = turn * torch.where(turn < 0, 1.0, too_much_rotation)
        far = torch.where((self.close < 1.0) & (torch.linalg.norm(self.ball_rel, dim=1) < 0.6), 0.0, 1.0)
        # Near the ball the paid speed is capped for a kick. A dribbled ball is
        # no faster than the robot behind it, so there the cap is the requested
        # ball speed and a margin (with the kick's cap, dribble_v0 to v2 rolled
        # the ball at 0.36-0.39 m/s whatever was asked).
        near_cap = torch.where(self.dribble, (self.dribble_speed + DRIBBLE_WALK_MARGIN).clamp(min=CLIP_SPEED_NEAR_BALL),
                               CLIP_SPEED_NEAR_BALL)
        cap = near_cap * (1.0 - far) + 3.0 * far
        speed = torch.where((walk < 0).unsqueeze(1), v.abs(), torch.minimum(v.abs(), cap.unsqueeze(1)))
        turn = torch.where(turn < 0, turn, torch.minimum(turn.abs(), 3.0 * ((far - 0.5) * 2).clamp(min=0.0)))
        return torch.linalg.norm(speed, dim=1) * walk + turn

    # --- after the resets: ball resets and observations ---------------------------

    def _update_metrics(self) -> None:
        pass

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        cfg, n, dev = self.cfg, self.num_envs, self.device
        scope = torch.ones(n, dtype=torch.bool, device=dev) if env_ids is None else \
            torch.zeros(n, dtype=torch.bool, device=dev).index_fill_(0, env_ids, True)
        self._reset_ball((self.reset_ball & scope & ~self.env_fresh).nonzero().flatten())
        self.reset_ball &= ~scope
        k = self._kinematics()
        data = self.robot.data
        act = self.action
        yaw = k["yaw"]
        pose = torch.cat([k["origin"][:, :2], yaw.unsqueeze(1)], dim=1)

        ball_rel = self._observed_ball(k)
        fresh = self.ball_fresh & scope
        exact = rotate2d(k["ball_pos"][:, :2] - k["origin"][:, :2], -yaw)
        ball_rel = torch.where(fresh.unsqueeze(1), exact, ball_rel)
        self.last_ball_rel = torch.where(fresh.unsqueeze(1), ball_rel, self.last_ball_rel)
        self.filtered_ball = torch.where(fresh.unsqueeze(1), rotate2d(ball_rel, -self.direction), self.filtered_ball)
        self.ball_vel_rel = rotate2d(k["ball_vel"][:, :2], -yaw)  # after any slow-down or push of this step
        self.ball_rel = ball_rel
        self.ball_fresh &= ~scope
        new_env = self.env_fresh & scope
        self.last_feet_pos = torch.where(new_env[:, None, None], k["feet_pos"], self.last_feet_pos)
        self.last_world_pose = torch.where(new_env.unsqueeze(1), pose, self.last_world_pose)
        self.env_fresh &= ~scope

        direction, target_speed = self.direction, self.target_speed()
        ball, last_ball, ball_vel = ball_rel, self.last_ball_rel, self.ball_vel_rel
        gravity, gyro = data.projected_gravity_b, k["root_vel"][:, 3:6]
        q = data.joint_pos_biased[:, self.leg] - self.offset
        qd = data.joint_vel[:, self.leg]
        if cfg.noise:
            # The ball: more noise the farther it is and the more the robot
            # moved; the same sample on the current and the previous ball.
            scale = lambda v, hi: 0.03 + (hi - 0.03) * ((v.abs() - 0.5) / 9.5).clamp(0.0, 1.0)
            sigma = torch.stack([scale(ball[:, 0], 2.0), scale(ball[:, 1], 0.35)], dim=1)
            moved = self.odo_buffer.sum(dim=1)
            noise = torch.randn(n, 2, device=dev) * sigma + self.odo_factor * moved[:, :2] \
                + 0.2 * (self.odo_factor[:, 1] * moved[:, 2]).unsqueeze(1)
            ball, last_ball = ball + noise, last_ball + noise
            ball_vel = (ball_vel + 0.01 * torch.randn(n, 2, device=dev)) * 2.0 * torch.rand(n, 2, device=dev)
            direction = direction + 0.01 * torch.randn(n, device=dev)
            target_speed = target_speed + 0.05 * torch.randn(n, device=dev)
            gravity = gravity + 0.01 * torch.randn(n, 3, device=dev)
            gyro = gyro + 0.1 * torch.randn(n, 3, device=dev)
            q = q + 0.01 * torch.randn(n, 12, device=dev)
            qd = qd + 0.5 * torch.randn(n, 12, device=dev)
        clip = lambda p: p * (BALL_CLIP / torch.linalg.norm(p, dim=1, keepdim=True).clamp(min=BALL_CLIP))
        phase = 2 * math.pi * act.phase
        zero = torch.zeros(n, 1, device=dev)
        obs = torch.cat([
            gravity, gyro, clip(ball) * BALL_FACTOR, (direction / math.pi).unsqueeze(1),
            torch.cos(phase).unsqueeze(1), torch.sin(phase).unsqueeze(1),
            q, qd * VEL_FACTOR, act.clipped,
            self.strong.float().unsqueeze(1), self.dribble.float().unsqueeze(1),
            self.allow_deviation.float().unsqueeze(1),
            clip(ball_vel) * BALL_FACTOR, zero,
            torch.sin(direction).unsqueeze(1), torch.cos(direction).unsqueeze(1),
            (target_speed * BALL_FACTOR).unsqueeze(1), clip(last_ball) * BALL_FACTOR,
        ], dim=1)
        self.actor_obs = torch.where(scope.unsqueeze(1), obs, self.actor_obs)

        model = self._env.sim.model
        com = (model.body_ipos[:, self._trunk_id] - self._trunk_nominal[0] + 0.1) / 0.2
        mass = (model.body_mass[:, self._trunk_id] / self._trunk_nominal[1] - 0.8) / 0.4
        lin_vel, height = data.root_link_lin_vel_b, k["height"]
        if cfg.noise:
            lin_vel = lin_vel + 0.05 * torch.randn(n, 3, device=dev)
            height = height + 0.02 * torch.randn(n, device=dev)
        privileged = torch.cat([com, mass.unsqueeze(1), lin_vel, height.unsqueeze(1), torch.zeros(n, 6, device=dev),
                                self.inside.unsqueeze(1), self.close.unsqueeze(1)], dim=1)
        self.privileged_obs = torch.where(scope.unsqueeze(1), privileged, self.privileged_obs)

        # What the next step compares with.
        keep = ~scope
        self.last_ball_rel = torch.where(keep.unsqueeze(1), self.last_ball_rel, self.ball_rel)
        self.last_feet_pos = torch.where(keep[:, None, None], self.last_feet_pos, k["feet_pos"])
        self.last_world_pose = torch.where(keep.unsqueeze(1), self.last_world_pose, pose)
        self.last_contact = torch.where(keep.unsqueeze(1), self.last_contact, k["contact"])
        self.last_ball_vel = torch.where(keep.unsqueeze(1), self.last_ball_vel, k["ball_vel"])
        self.last_root_vel = torch.where(keep.unsqueeze(1), self.last_root_vel, k["root_vel"])
        self.last_dof_vel = torch.where(keep.unsqueeze(1), self.last_dof_vel, data.joint_vel[:, self.leg])


# --- manager terms ------------------------------------------------------------


def _term(env: ManagerBasedRlEnv, command_name: str) -> BKickCommand:
    term = env.command_manager.get_term(command_name)
    term.advance()
    return term


def bkick_reward(env: ManagerBasedRlEnv, name: str, command_name: str = "kick") -> torch.Tensor:
    return _term(env, command_name).rew[name]


def bkick_done(env: ManagerBasedRlEnv, name: str, command_name: str = "kick") -> torch.Tensor:
    return _term(env, command_name).done[name]


def bkick_actor_obs(env: ManagerBasedRlEnv, command_name: str = "kick") -> torch.Tensor:
    return env.command_manager.get_term(command_name).actor_obs


def bkick_critic_obs(env: ManagerBasedRlEnv, command_name: str = "kick") -> torch.Tensor:
    return env.command_manager.get_term(command_name).privileged_obs


def collision_count(env: ManagerBasedRlEnv, sensor_names: tuple[str, ...]) -> torch.Tensor:
    """How many robot bodies other than the feet touch the ground or the ball
    (their "collision": a ball on the shin or ankle counts)."""
    total = torch.zeros(env.num_envs, device=env.device)
    for name in sensor_names:
        found = env.scene[name].data.found
        total += (found > 0).float().reshape(env.num_envs, -1).sum(dim=1)
    return total
