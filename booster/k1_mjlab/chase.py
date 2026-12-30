"""Walk to the ball and kick it, with the ball in view all the way.

The blind kick (Booster-K1-Kick-Blind-Stance) has to be placed: a controller
walks it to the ball with velocity commands, stops, checks and tries again.
Here one network does the last 1.5 m itself. It is told where the ball is, in
both modes and at every step, and is paid for where the ball goes.

An episode is one of two kinds, drawn at reset:

  play   (PLAY_PROBABILITY) the ball lies BALL_DISTANCE from the robot in any
         direction, to be kicked in any direction. Three phases:
           approach  loco mode, velocity command 0: walk by the ball inputs
           kick      starts by itself once the ball lies in a window around
                     the spot the clip kicks from (KICK_WINDOW, by what the
                     robot believes); the ball stays where it is
           after     loco mode, command 0, ball inputs 0: stand
  drive  the blind-stance episode unchanged: walk by velocity commands, stop,
         kick blind, stand. Keeps the walk that a remote or a far approach
         drives.

Ball inputs (observation group "ball", BALL_DIM = 6, always on: it belongs to
the network's walk part, gated.py). All 0 in drive episodes and after a kick,
so there the network is the blind-stance policy's to the last digit:

  ball_xy    2  the ball as the robot believes it, m ahead and left of the
                trunk in its heading frame, clipped to +-BALL_CLIP
  age        1  s since the image it was last seen in, / AGE_MAX, at most 1
  goal       2  sin, cos of the direction the ball is to go, from the heading
  active     1  1 while approaching or kicking

What the robot believes (BallBelief) is what the deployed controller's memory
holds (booster_deploy tasks/k1_kick/chase_kick.py: BallMemory): images at most
5 times a second, 0.2-0.6 s late, some missed, noisy; none used closer than
NEAR_M, where the camera reads a partly hidden ball short; between them the
ball is carried by the legs' odometry, which is a few percent off. The
``vision`` level scales all of that from none (0) to the K1's (1). From the
start of the kick no image is used: only memory and odometry.

Teacher. With the command gone, a policy starting from the blind-stance one
would just stand. ``steer`` is the velocity command a simple rule would give
to walk behind the ball; the "teacher" observation group is the walk frame
with that command in it. The blind-stance policy on that group walks to the
ball: chase_train.py clones it first, then lets go of it.

Rewards of a play episode (weights in CHASE_TERMS; the rest of the episode's
rewards are rescaled by scale_rewards):

  shot       once, SCORE_STEPS after the touch: SHOT_DIRECTION
             exp(-(error / 10 deg)^2) + SHOT_SPEED min(speed / 4 m/s, 1)
  time       -0.5 per second from the start until the ball is touched
  progress   per metre of way to the strike pose covered (way: distance_left);
             standing still earns nothing
  fell       -20 once
  ball_lost  -5 once: the ball was pushed LOST_M away before the kick
  bump       -10 once, and the episode is over: the ball was touched before
             the kick. The robot does not see the ball at its feet, so it then
             kicks at where the ball was. Played on, such an episode earned 20
             less, but the critic put it at 4 less and touches grew from 4 to
             20% of the episodes (run chase_v5)
  tilt       -5 x the horizontal part of gravity squared, while approaching

An approach earns nothing for being on its feet: the walk's own rewards pay a
standing robot about 6 per second, which would drown the time term and teach
it to linger. NO_KICK_S without a kick ends the episode, as a failure.

A play episode really ends (done, no time-out) once the robot has stood
handoff_window_s after its kick. As a time-out PPO would add the critic's
value of standing on for ever, about 75, to every kick, hit or miss, four
times what the episode itself can earn: the policy then hurries to kick at
all, cuts the corner around the ball and runs into it (runs chase_v1, _v2).
"""

from __future__ import annotations

import dataclasses
import inspect
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.manager_base import ManagerTermBase

from k1_mjlab.ball import BALL_CONTACT_SENSOR, BALL_RADIUS
from k1_mjlab.kick import TARGET_DISTANCE, TaskModeCommand, TaskModeCommandCfg
from k1_mjlab.kick_rewards import handoff_timeout
from k1_mjlab.stance_gate import yaw_of

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

PLAY_PROBABILITY = 0.7
BALL_DISTANCE = (0.3, 1.5)  # m from the trunk
NO_KICK_S = 20.0
LOST_M = 3.0

BALL_DIM = 6
CRITIC_BALL_DIM = 12
BALL_CLIP = 2.0  # m
AGE_MAX = 2.0  # s

# The kick, as measured in MuJoCo (as chase_kick.py's settings): where the
# ball goes at aim 0, from the heading, and the middle of the patch it kicks
# well from, from the clip's nominal ball spot (m ahead, m left).
KICK_DIR = math.radians(25.0)
STRIKE_OFFSET = (0.045, 0.032)
AIM_LIMIT = math.radians(15.0)  # what the kick was trained to aim
# The ball from the middle of that patch when the kick starts. Wider than the
# controller's box: the kick sees the ball and has 0.9 s of standing in the
# clip before its swing to step into place.
KICK_WINDOW = {"ahead": (-0.06, 0.10), "left": (-0.07, 0.07), "yaw": math.radians(15.0)}

# K1 vision at level 1 (measured on the robot, chase_sim.py's "k1").
IMAGE_PERIOD_S = (0.2, 0.25)
IMAGE_LATENCY_S = (0.2, 0.6)
IMAGE_MISSED = 0.1
HALF_FOV = math.radians(90.0)
SIGMA, SIGMA_PER_M, SIGMA_PER_M2 = 0.015, 0.005, 0.004  # m, sideways; the last along the ray
RANGE_ERROR = 0.03  # share of the distance, per episode
SIDE_ERROR = 0.01  # m, per episode
ODOM_ERROR = (0.03, 0.08)  # share of the way ahead, sideways; per episode
GOAL_ERROR = math.radians(2.0)  # per episode
NEAR_M = 0.45
# chase_kick.py's BallMemory.
MEMORY_STD, MEMORY_STD_PER_M, MEMORY_ODOM = 0.015, 0.03, 0.04
MOVED_M = 0.12

# (vision, share of the time penalty), raised as the kicks work (chase_levels).
LEVELS = ((0.0, 0.0), (0.33, 0.33), (0.67, 0.67), (1.0, 1.0))
LEVEL_WINDOW = 4000  # play episodes
LEVEL_SUCCESS = 0.8  # kicked, touched the ball, did not fall

SCORE_STEPS = 10  # policy steps (0.2 s) after the touch: the ball's course is set
SHOT_DIRECTION, SHOT_SPEED = 15.0, 5.0
SHOT_ERROR_STD = math.radians(10.0)
SHOT_MAX_SPEED = 4.0  # m/s
SHOT_MIN_SPEED = 0.5  # m/s; slower is no shot
AROUND_M = 0.5  # m of way per rad around the ball
CLEARANCE = 0.2  # m further from the ball than the strike pose while CLEAR_ANGLE or more around it
CLEAR_ANGLE = 1.0  # rad
TURN_M = 0.3  # m of way per rad of heading

APPROACH, KICKING, AFTER = "approach", "kick", "after"


def turn(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """(n, 2) vectors turned by yaw."""
    c, s = torch.cos(yaw), torch.sin(yaw)
    return torch.stack([c * v[:, 0] - s * v[:, 1], s * v[:, 0] + c * v[:, 1]], dim=1)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class BallBelief:
    """Where each env's robot believes its ball is (see the module docstring).

    ``xy`` and ``odom`` are in the odometry frame: the world's axes, the
    robot's believed place, which drifts from the true one."""

    SLOTS = 8  # images in flight

    def __init__(self, n: int, dt: float, device) -> None:
        self.n, self.dt, self.device = n, dt, device
        z = lambda *shape: torch.zeros(n, *shape, device=device)  # noqa: E731
        self.vision = z()
        self.odom, self.last_xy, self.xy = z(2), z(2), z(2)
        self.var, self.t, self.seen_t = z(), z(), z()
        self.outliers = z().long()
        self.range_error, self.side_error, self.odom_error = z(), z(), z(2)
        self.next_image, self.last_arrival = z(), z()
        self.img_xy = z(self.SLOTS, 2)
        self.img_dist, self.img_taken = z(self.SLOTS), z(self.SLOTS)
        self.img_arrival = torch.full((n, self.SLOTS), math.inf, device=device)

    def _draw(self, n: int, lo: float, hi: float) -> torch.Tensor:
        return torch.rand(n, device=self.device) * (hi - lo) + lo

    def reset(self, ids: torch.Tensor, robot_xy: torch.Tensor, ball_xy: torch.Tensor, vision: float) -> None:
        """The controller has just found the ball: a belief from one image."""
        n = len(ids)
        self.vision[ids] = vision
        self.odom[ids] = robot_xy
        self.last_xy[ids] = robot_xy
        self.range_error[ids] = vision * self._draw(n, -RANGE_ERROR, RANGE_ERROR)
        self.side_error[ids] = vision * self._draw(n, -SIDE_ERROR, SIDE_ERROR)
        for i, e in enumerate(ODOM_ERROR):
            self.odom_error[ids, i] = vision * self._draw(n, -e, e)
        d = (ball_xy - robot_xy).norm(dim=1)
        self.xy[ids] = robot_xy + self._measure(ids, ball_xy - robot_xy)
        self.var[ids] = (MEMORY_STD + MEMORY_STD_PER_M * d) ** 2
        self.t[ids] = self.seen_t[ids] = self.next_image[ids] = self.last_arrival[ids] = 0.0
        self.outliers[ids] = 0
        self.img_arrival[ids] = math.inf

    def _measure(self, ids: torch.Tensor, rel: torch.Tensor) -> torch.Tensor:
        """The ball as an image shows it, from the robot (world axes)."""
        v = self.vision[ids]
        d = rel.norm(dim=1).clamp(min=1e-6)
        ray = rel / d.unsqueeze(1)
        side = torch.stack([-ray[:, 1], ray[:, 0]], dim=1)
        std = SIGMA + SIGMA_PER_M * d
        far = d * (1 + self.range_error[ids]) + v * (std + SIGMA_PER_M2 * d * d) * torch.randn_like(d)
        off = self.side_error[ids] + v * std * torch.randn_like(d)
        return far.unsqueeze(1) * ray + off.unsqueeze(1) * side

    def step(self, robot_xy: torch.Tensor, yaw: torch.Tensor, ball_xy: torch.Tensor, looking: torch.Tensor) -> None:
        """One policy step. looking: envs whose camera counts now."""
        self.t += self.dt
        moved = turn(-yaw, robot_xy - self.last_xy) * (1 + self.odom_error)
        self.last_xy = robot_xy.clone()
        self.odom += turn(yaw, moved)
        self.var += (MEMORY_ODOM * moved.norm(dim=1)) ** 2 + 2e-7
        self._take(robot_xy, yaw, ball_xy, looking)
        self._use(looking)
        # No vision error at all: the ball itself.
        exact = (self.vision == 0.0) & looking
        self.xy = torch.where(exact.unsqueeze(1), self.odom + ball_xy - robot_xy, self.xy)
        self.seen_t = torch.where(exact, self.t, self.seen_t)

    def _take(self, robot_xy, yaw, ball_xy, looking) -> None:
        v = self.vision
        free, slot = self.img_arrival.max(dim=1)
        due = (v > 0) & (self.t >= self.next_image)
        period = v * self._draw(self.n, *IMAGE_PERIOD_S)
        self.next_image = torch.where(due, self.t + period, self.next_image)
        ids = (due & looking & torch.isinf(free)).nonzero().squeeze(-1)
        if len(ids) == 0:
            return
        rel = ball_xy[ids] - robot_xy[ids]
        bearing = wrap(torch.atan2(rel[:, 1], rel[:, 0]) - yaw[ids])
        seen = (bearing.abs() < HALF_FOV) & (torch.rand(len(ids), device=self.device) >= v[ids] * IMAGE_MISSED)
        ids, rel = ids[seen], rel[seen]
        if len(ids) == 0:
            return
        slot = slot[ids]
        # One image is worked on at a time, so they arrive in order.
        arrival = torch.maximum(self.t[ids] + v[ids] * self._draw(len(ids), *IMAGE_LATENCY_S), self.last_arrival[ids])
        self.last_arrival[ids] = arrival
        self.img_arrival[ids, slot] = arrival
        self.img_taken[ids, slot] = self.t[ids]
        seen_rel = self._measure(ids, rel)
        self.img_xy[ids, slot] = self.odom[ids] + seen_rel
        self.img_dist[ids, slot] = seen_rel.norm(dim=1)

    def _use(self, looking) -> None:
        """The oldest image that has arrived, at most one a step (BallMemory.detect)."""
        arrival, slot = self.img_arrival.min(dim=1)
        row = torch.arange(self.n, device=self.device)
        here = arrival <= self.t
        z, d = self.img_xy[row, slot], self.img_dist[row, slot]
        taken = self.img_taken[row, slot]
        self.img_arrival[row, slot] = torch.where(here, math.inf, arrival)
        use = here & looking & (d > NEAR_M)
        r = (MEMORY_STD + MEMORY_STD_PER_M * d) ** 2
        delta = z - self.xy
        far = delta.norm(dim=1) > MOVED_M + 3 * torch.sqrt(self.var + r)
        self.outliers = torch.where(use, torch.where(far, self.outliers + 1, 0), self.outliers)
        fresh = use & far & (self.outliers >= 2)  # one stray detection is not a moved ball
        good = use & ~far
        k = self.var / (self.var + r)
        self.xy = torch.where(good.unsqueeze(1), self.xy + k.unsqueeze(1) * delta, self.xy)
        self.xy = torch.where(fresh.unsqueeze(1), z, self.xy)
        self.var = torch.where(good, self.var * (1 - k), torch.where(fresh, r, self.var))
        self.outliers = torch.where(fresh, 0, self.outliers)
        self.seen_t = torch.where(good | fresh, taken, self.seen_t)

    def relative(self, yaw: torch.Tensor) -> torch.Tensor:
        """The ball from the trunk, m ahead and left, heading frame."""
        return turn(-yaw, self.xy - self.odom)

    @property
    def age(self) -> torch.Tensor:
        return self.t - self.seen_t


# --- the rule that steers the teacher (chase_kick.py's approach and final) ---

MAX_V = (0.6, 0.3, 0.8)  # m/s ahead, m/s sideways, rad/s
MAX_BACK = 0.35
MIN_SPEED, MIN_WZ = 0.35, 0.5  # slower commands do not make the walk step
STAGE_BACK, STAGE_TOL = 0.30, 0.10  # m: the last steps are straight ahead from here
ORBIT_RADIUS, ORBIT_STEP = 0.6, 0.8  # m, rad: around a ball on the wrong side
FINAL_VX = 0.35


def strike_error(ball: torch.Tensor, goal: torch.Tensor, nominal: torch.Tensor, back: float = 0.0
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """From the robot to the strike pose moved ``back`` m away from the ball:
    ((n, 2) m ahead and left, (n,) rad to turn). ball: (n, 2) in the heading
    frame; goal: (n,) the ball's wanted direction from the heading; nominal:
    (2,) where the ball must lie in the strike pose's own frame."""
    want = wrap(goal - KICK_DIR)
    spot = nominal.expand(len(ball), 2).clone()
    spot[:, 0] += back
    return ball - turn(want, spot), want


def steer(ball: torch.Tensor, goal: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
    """(n, 3) velocity command that brings the robot behind its ball."""
    pose, yaw = strike_error(ball, goal, nominal)
    stage, _ = strike_error(ball, goal, nominal, STAGE_BACK)
    # Behind the ball, in line and turned right: straight on.
    line = turn(-yaw, pose)  # along the strike heading, across it
    final = (line[:, 1].abs() < 0.08) & (yaw.abs() < 0.3) & (line[:, 0] > -0.05) & (line[:, 0] < 0.6)
    # On the wrong side of the ball: the next point on a circle around it.
    around = torch.atan2(-ball[:, 1], -ball[:, 0])
    left = wrap(yaw + math.pi - around)
    orbit = left.abs() > ORBIT_STEP
    a = around + torch.sign(left) * ORBIT_STEP
    waypoint = ball + ORBIT_RADIUS * torch.stack([torch.cos(a), torch.sin(a)], dim=1)
    to = torch.where(orbit.unsqueeze(1), waypoint, stage)
    face = torch.where(orbit, torch.atan2(ball[:, 1], ball[:, 0]), yaw)
    d = to.norm(dim=1).clamp(min=1e-6)
    speed = (0.9 * d).clamp(MIN_SPEED, MAX_V[0])
    v = to / d.unsqueeze(1) * speed.unsqueeze(1)
    # Keep the direction when the sideways limit cuts.
    v = v * (MAX_V[1] / v[:, 1].abs().clamp(min=1e-6)).clamp(max=1.0).unsqueeze(1)
    wz = 1.8 * face
    slow = (d < STAGE_TOL) & (wz.abs() < MIN_WZ)
    wz = torch.where(slow, torch.sign(face) * MIN_WZ, wz)
    walk = torch.cat([v, wz.unsqueeze(1)], dim=1)
    straight = torch.stack([torch.full_like(d, FINAL_VX), 2.5 * line[:, 1], 1.8 * yaw], dim=1)
    cmd = torch.where(final.unsqueeze(1), straight, walk)
    return torch.stack([cmd[:, 0].clamp(-MAX_BACK, MAX_V[0]), cmd[:, 1].clamp(-MAX_V[1], MAX_V[1]),
                        cmd[:, 2].clamp(-MAX_V[2], MAX_V[2])], dim=1)


def distance_left(ball: torch.Tensor, goal: torch.Tensor, nominal: torch.Tensor) -> torch.Tensor:
    """Way to the strike pose in m: nearer to the ball or away from it, around
    it (AROUND_M per rad, so the way does not lead through the ball) and the
    turn (TURN_M per rad). Beside or beyond the ball the right distance is
    CLEARANCE more, so that the feet pass it."""
    want = wrap(goal - KICK_DIR)
    at = turn(-want, -ball)  # the robot from the ball, strike heading's frame
    angle = wrap(torch.atan2(at[:, 1], at[:, 0]) - math.atan2(-float(nominal[1]), -float(nominal[0])))
    radius = nominal.norm() + CLEARANCE * (angle.abs() / CLEAR_ANGLE).clamp(max=1.0)
    return (ball.norm(dim=1) - radius).abs() + AROUND_M * angle.abs() + TURN_M * want.abs()


# --- the command term ---------------------------------------------------------


@dataclass(kw_only=True)
class ChaseCommandCfg(TaskModeCommandCfg):
    play_probability: float = PLAY_PROBABILITY
    ball_distance: tuple[float, float] = BALL_DISTANCE
    start_level: int = 0
    """Index into LEVELS at the start (chase_levels raises it)."""

    def build(self, env: ManagerBasedRlEnv) -> ChaseCommand:
        return ChaseCommand(self, env)


class ChaseCommand(TaskModeCommand):
    cfg: ChaseCommandCfg

    def __init__(self, cfg: ChaseCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        z = lambda *shape: torch.zeros(n, *shape, device=dev)  # noqa: E731
        no = lambda: torch.zeros(n, dtype=torch.bool, device=dev)  # noqa: E731
        self.belief = BallBelief(n, env.step_dt, dev)
        # Where the ball lies in the strike pose's heading frame.
        self.nominal = self.clip.ball_offset_b + torch.tensor(STRIKE_OFFSET, device=dev)
        self.play = no()
        self.goal_yaw = z()  # world: where the ball is to go
        self.goal_error = z()
        self.steer = z(3)
        self.way = z()
        self.progress = z()  # m of way covered in the last step
        self.touch_steps = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.shot_now = no()  # for one step: the shot is scored
        self.shot_error, self.shot_speed = z(), z()
        self.kick_time = z()
        self.bumped = no()
        self.bump_now = no()  # for one step: the first touch before the kick
        self.level = cfg.start_level
        self.outcomes: dict[str, float] = {}

    # --- phases ---

    @property
    def active(self) -> torch.Tensor:
        """Play episodes until the clip has ended."""
        return self.play & (self.handoff_steps < 0)

    @property
    def approaching(self) -> torch.Tensor:
        return self.active & ~self.is_kick

    def phase(self, name: str) -> torch.Tensor:
        if name == APPROACH:
            return self.approaching
        if name == KICKING:
            return self.play & self.is_kick
        return self.play & (self.handoff_steps >= 0)

    # --- geometry (qpos: right after a reset kinematics have not run yet) ---

    def robot_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """((n, 2) trunk in the world, (n,) heading)."""
        robot = self._env.scene[self.cfg.robot_name]
        root = robot.data.data.qpos[:, robot.data.indexing.free_joint_q_adr]
        return root[:, :2], yaw_of(root[:, 3:7])

    def true_ball(self) -> tuple[torch.Tensor, torch.Tensor]:
        """((n, 2) the ball in the heading frame, (n,) the goal's direction from the heading)."""
        xy, yaw = self.robot_pose()
        return turn(-yaw, self.ball_position()[:, :2] - xy), wrap(self.goal_yaw - yaw)

    def believed_ball(self) -> tuple[torch.Tensor, torch.Tensor]:
        _, yaw = self.robot_pose()
        return self.belief.relative(yaw), wrap(self.goal_yaw + self.goal_error - yaw)

    # --- observations ---

    def ball_obs(self) -> torch.Tensor:
        ball, goal = self.believed_ball()
        value = torch.cat([ball.clamp(-BALL_CLIP, BALL_CLIP),
                           (self.belief.age / AGE_MAX).clamp(max=1.0).unsqueeze(1),
                           torch.sin(goal).unsqueeze(1), torch.cos(goal).unsqueeze(1),
                           torch.ones_like(goal).unsqueeze(1)], dim=1)
        return value * self.active.float().unsqueeze(1)

    def critic_ball_obs(self) -> torch.Tensor:
        """The actor's inputs, the true ball, the true way, the episode's
        clock, and whether this is a play episode, also after the kick: its
        end is near then, a drive episode's is not."""
        ball, _ = self.true_ball()
        dt = self._env.step_dt
        extra = torch.cat([ball.clamp(-BALL_CLIP, BALL_CLIP), self.way.unsqueeze(1),
                           (self.episode_step * dt / NO_KICK_S).unsqueeze(1),
                           self.ball_touched.float().unsqueeze(1)], dim=1)
        return torch.cat([self.ball_obs(), extra * self.active.float().unsqueeze(1),
                          self.play.float().unsqueeze(1)], dim=1)

    # --- episode flow ---

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)  # a drive episode, the ball parked
        n, dev = len(env_ids), self.device
        self.play[env_ids] = torch.rand(n, device=dev) < self.cfg.play_probability
        self.goal_yaw[env_ids] = torch.rand(n, device=dev) * 2 * math.pi - math.pi
        self.progress[env_ids] = self.shot_error[env_ids] = self.shot_speed[env_ids] = 0.0
        self.kick_time[env_ids] = 0.0
        self.touch_steps[env_ids] = -1
        self.shot_now[env_ids] = self.bumped[env_ids] = self.bump_now[env_ids] = False
        self.steer[env_ids] = 0.0
        ids = env_ids[self.play[env_ids]]
        if len(ids) == 0:
            return
        n = len(ids)
        self.kick_at[ids] = self.stop_at[ids] = -1
        vision = LEVELS[self.level][0]
        self.goal_error[ids] = vision * (torch.rand(n, device=dev) * 2 - 1) * GOAL_ERROR
        robot_xy = self.robot_pose()[0][ids]
        lo, hi = self.cfg.ball_distance
        d = torch.rand(n, device=dev) * (hi - lo) + lo
        a = torch.rand(n, device=dev) * 2 * math.pi
        self.put_ball(ids, robot_xy + d.unsqueeze(1) * torch.stack([torch.cos(a), torch.sin(a)], dim=1))
        self.way[ids] = distance_left(*self.true_ball(), self.nominal)[ids]
        self._zero_velocity_command()

    def put_ball(self, ids: torch.Tensor, xy: torch.Tensor) -> None:
        """The ball at rest at xy (world), found by the robot."""
        state = torch.zeros(len(ids), 13, device=self.device)
        state[:, :2] = xy
        state[:, 2] = self._env.scene.env_origins[ids, 2] + BALL_RADIUS
        state[:, 3] = 1.0
        self._env.scene[self.cfg.ball_name].write_root_state_to_sim(state, ids)
        self.belief.reset(ids, self.robot_pose()[0][ids], xy, LEVELS[self.level][0])

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        super()._update_command(env_ids)
        robot_xy, yaw = self.robot_pose()
        self.belief.step(robot_xy, yaw, self.ball_position()[:, :2], self.approaching)
        start = self.approaching & self.in_window() & (self.episode_step > 1)
        if bool(start.any()):
            self._start_play_kick(start.nonzero().squeeze(-1))
        self.steer = torch.where(self.approaching.unsqueeze(1), steer(*self.believed_ball(), self.nominal), 0.0)
        way = distance_left(*self.true_ball(), self.nominal)
        self.progress = torch.where(self.approaching, self.way - way, 0.0)
        self.way = way
        self._score()

    def in_window(self) -> torch.Tensor:
        """The ball, as believed, lies where a kick can start."""
        ball, goal = self.believed_ball()
        off = ball - self.nominal
        w = KICK_WINDOW
        return ((off[:, 0] >= w["ahead"][0]) & (off[:, 0] <= w["ahead"][1])
                & (off[:, 1] >= w["left"][0]) & (off[:, 1] <= w["left"][1])
                & (wrap(goal - KICK_DIR).abs() <= w["yaw"]))

    def _start_play_kick(self, ids: torch.Tensor) -> None:
        """The blind kick's inputs (the nominal ball, the aim) for a ball that
        stays where it is; the ball inputs tell the network where that is."""
        from mjlab.utils.lab_api.math import quat_apply

        _, align, align_pos = self._lay_clip(ids)
        self.kick_time[ids] = self.episode_step[ids] * self._env.step_dt
        _, goal = self.believed_ball()
        self.aim_angle[ids] = wrap(goal[ids] - KICK_DIR).clamp(-AIM_LIMIT, AIM_LIMIT)
        self.blind[ids] = True
        spot = quat_apply(align, self.clip.ball_pos_w.expand(len(ids), 3)) + align_pos
        spot[:, 2] = self._env.scene.env_origins[ids, 2] + BALL_RADIUS
        self.blind_ball_w[ids] = spot
        g = self.goal_yaw[ids]
        direction = torch.stack([torch.cos(g), torch.sin(g), torch.zeros_like(g)], dim=1)
        self.target_w[ids] = self.ball_position()[ids] + TARGET_DISTANCE * direction

    def _score(self) -> None:
        sensor = self._env.scene[BALL_CONTACT_SENSOR]
        hit = sensor.data.force_history.norm(dim=-1).amax(dim=(1, 2)) > 0.0
        self.bump_now = hit & self.approaching & (self._env.episode_length_buf > 0) & ~self.bumped
        self.bumped |= self.bump_now
        started = self.play & self.ball_touched
        self.touch_steps = torch.where(started, self.touch_steps + 1, self.touch_steps)
        self.shot_now = started & (self.touch_steps == SCORE_STEPS)
        if bool(self.shot_now.any()):
            v = self.ball_velocity()[:, :2]
            speed = v.norm(dim=1)
            error = wrap(torch.atan2(v[:, 1], v[:, 0]) - self.goal_yaw)
            error = torch.where(speed > SHOT_MIN_SPEED, error, math.pi)
            self.shot_error = torch.where(self.shot_now, error, self.shot_error)
            self.shot_speed = torch.where(self.shot_now, speed, self.shot_speed)

    def _zero_velocity_command(self) -> None:
        super()._zero_velocity_command()
        twist = self._env.command_manager.get_term(self.cfg.velocity_command_name)
        twist.vel_command_b[self.play] = 0.0


@dataclass(kw_only=True)
class SteerCommandCfg(CommandTermCfg):
    """The velocity the walk is really asked for: steer while a play episode
    approaches, else the walk's command. The teacher's frame and the walk's
    foot rewards read it. After the task term in cfg.commands."""

    resampling_time_range: tuple[float, float] = (1.0e9, 1.0e9)
    task_name: str = "task"

    def build(self, env: ManagerBasedRlEnv) -> SteerCommand:
        return SteerCommand(self, env)


class SteerCommand(CommandTerm):
    cfg: SteerCommandCfg

    @property
    def command(self) -> torch.Tensor:
        task = self._env.command_manager.get_term(self.cfg.task_name)
        twist = self._env.command_manager.get_term(task.cfg.velocity_command_name)
        return torch.where(task.approaching.unsqueeze(1), task.steer, twist.command[:, :3])

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        pass

    def _update_command(self, env_ids: torch.Tensor | None = None) -> None:
        pass

    def _update_metrics(self) -> None:
        pass


# --- observation, reward, termination and curriculum terms -------------------


def _task(env, command_name: str = "task") -> ChaseCommand:
    return env.command_manager.get_term(command_name)


def ball(env) -> torch.Tensor:
    return _task(env).ball_obs()


def critic_ball(env) -> torch.Tensor:
    return _task(env).critic_ball_obs()


def shot_value(error: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """What a shot is worth: error (rad) from the goal's direction, m/s."""
    good = (speed > SHOT_MIN_SPEED).float()
    return good * (SHOT_DIRECTION * torch.exp(-(error / SHOT_ERROR_STD).square())
                   + SHOT_SPEED * (speed / SHOT_MAX_SPEED).clamp(max=1.0) * (error.abs() < math.pi / 2))


def shot(env) -> torch.Tensor:
    task = _task(env)
    return task.shot_now * shot_value(task.shot_error, task.shot_speed) / env.step_dt


def time_used(env) -> torch.Tensor:
    task = _task(env)
    return (task.active & ~task.ball_touched).float() * LEVELS[task.level][1]


def progress(env) -> torch.Tensor:
    task = _task(env)
    return task.approaching * task.progress / env.step_dt


# Terminations that are not a fall.
NOT_FALLS = ("chase_no_kick", "chase_ball_lost", "chase_bumped", "chase_done")


def fallen(env) -> torch.Tensor:
    """(num_envs,) bool: the episode ends now in a fall."""
    tm = env.termination_manager
    other = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for name in NOT_FALLS:
        other |= tm.get_term(name)
    return tm.terminated & ~other


def fell(env) -> torch.Tensor:
    return (_task(env).play & fallen(env)).float() / env.step_dt


def lost(env) -> torch.Tensor:
    return env.termination_manager.get_term("chase_ball_lost").float() / env.step_dt


def bump(env) -> torch.Tensor:
    return _task(env).bump_now.float() / env.step_dt


def tilt(env) -> torch.Tensor:
    g = env.scene["robot"].data.projected_gravity_b[:, :2]
    return _task(env).approaching * g.square().sum(dim=1)


CHASE_TERMS = {"shot": (shot, 1.0), "time": (time_used, -0.5), "progress": (progress, 1.5), "fell": (fell, -20.0),
               "ball_lost": (lost, -5.0), "bump": (bump, -10.0), "tilt": (tilt, -5.0)}


def no_kick(env) -> torch.Tensor:
    task = _task(env)
    return task.approaching & (task.episode_step * env.step_dt >= NO_KICK_S)


def bumped(env) -> torch.Tensor:
    return _task(env).bump_now


def done(env) -> torch.Tensor:
    """A play episode is over (see the module docstring)."""
    return _task(env).play & handoff_timeout(env)


def drive_timeout(env) -> torch.Tensor:
    return ~_task(env).play & handoff_timeout(env)


def ball_lost(env) -> torch.Tensor:
    task = _task(env)
    rel, _ = task.true_ball()
    return task.approaching & (rel.norm(dim=1) > LOST_M)


class phase_scaled(ManagerTermBase):
    """A reward term times a factor per phase of a play episode; drive
    episodes keep it as it is."""

    _OWN = ("scale_inner", "scale_factors")

    def __init__(self, cfg, env):
        super().__init__(env)
        inner = cfg.params["scale_inner"]
        if inspect.isclass(inner):  # a class term: build it as mjlab would
            own = {k: v for k, v in cfg.params.items() if k not in self._OWN}
            inner = inner(cfg=dataclasses.replace(cfg, func=inner, params=own), env=env)
        self.inner = inner

    def __call__(self, env, scale_inner, scale_factors, **params):
        del scale_inner
        value = self.inner(env, **params)
        task = _task(env)
        for name, factor in scale_factors.items():
            if factor != 1.0:
                value = torch.where(task.phase(name), factor * value, value)
        return value

    def reset(self, env_ids=None):
        if callable(getattr(self.inner, "reset", None)):
            self.inner.reset(env_ids=env_ids)


# Rescaling of the rewards a play episode shares with the others. Tracking the
# clip pays about 47 per kick, standing after it 12 per second: far more than
# the 20 of a perfect shot. At these factors the two are about 10 and 3.
KICK_TRACK_SCALE = 0.25
AFTER_SCALE = 0.1


def scale_rewards(rewards: dict) -> dict:
    """The blind-stance task's reward terms for the chase. Penalties count
    everywhere. What pays the walk (or a stop) for being on its feet counts
    not at all while approaching and little after the kick."""
    out = {}
    for name, term in rewards.items():
        if name.startswith("kick_shoot"):
            factors = {KICKING: 0.0}  # the shot term instead
        elif name.startswith("kick_track") or name == "kick_alive":
            factors = {KICKING: KICK_TRACK_SCALE}
        elif not name.startswith("kick_") and term.weight > 0:
            factors = {APPROACH: 0.0, AFTER: AFTER_SCALE}
        else:
            out[name] = term
            continue
        params = {**term.params, "scale_inner": term.func, "scale_factors": factors}
        out[name] = dataclasses.replace(term, func=phase_scaled, params=params)
    return out


def chase_levels(env, env_ids, raise_level: bool = True) -> dict[str, torch.Tensor]:
    """Counts how the play episodes ending now went and, every LEVEL_WINDOW of
    them, logs the shares and raises the level if LEVEL_SUCCESS is reached."""
    task = _task(env)
    if not hasattr(task, "counts"):
        task.counts = torch.zeros(8, device=env.device)
    if hasattr(env, "reset_terminated"):  # not at the very first reset
        ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        ids = ids[task.play[ids] & (task.episode_step[ids] > 1)]
        scored = (task.touch_steps[ids] >= SCORE_STEPS).float()
        started = task.kick_started[ids].float()
        error = task.shot_error[ids].abs()
        task.counts += torch.stack([
            torch.ones_like(scored), started, scored * ~fallen(env)[ids], scored * (error < math.radians(10)),
            task.bumped[ids].float(), scored, scored * error, started * task.kick_time[ids],
        ]).sum(dim=1)
    n, kicked, ok, within, bumped, scored, error, seconds = (float(v) for v in task.counts)
    if n >= LEVEL_WINDOW:
        task.outcomes = {"kicked": kicked / n, "success": ok / n, "within_10deg": within / n, "bumped": bumped / n,
                         "error_deg": math.degrees(error / max(scored, 1)), "kick_time_s": seconds / max(kicked, 1)}
        task.counts.zero_()
        if raise_level and ok / n >= LEVEL_SUCCESS and task.level < len(LEVELS) - 1:
            task.level += 1
    names = ("kicked", "success", "within_10deg", "bumped", "error_deg", "kick_time_s")
    logged = {k: torch.tensor(task.outcomes.get(k, 0.0)) for k in names}
    return {"level": torch.tensor(float(task.level)), **logged}
