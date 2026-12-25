"""Walk to a ball, dribble it, kick it at a goal: three frozen skills, chained (plain MuJoCo).

    WALK     policies/k1_walk.pt               Booster's walk (22 joints, booster_deploy's gains)
    DRIBBLE  policies/k1_bkick_dribble_v0.pt   Booster-K1-BKick-Dribble, dribble request
    KICK     policies/k1_bkick_plus_v1.pt      Booster-K1-BKick-Plus, strong kick
    then WALK again with a zero command (stand).

No skill is retrained. What is ours is the chain: when to switch, and how.

How (every switch). The walk and the ball skills are different controllers:
joints driven, gains, neutral pose, action filter. For BLEND_S both run and
their targets and gains are mixed, the soft skill transition of SkillX (arXiv
2609.06718), here on actions instead of the command. The incoming ball skill's
gait phase starts at the leg that is in the air. Dribble and kick share inputs,
outputs, gains and gait phase, so that switch only swaps the network.

When. A skill fails from states it never saw in training (T-STAR, arXiv
2111.07999). Sequential Dexterity (arXiv 2309.00987) learns a transition
feasibility function, the next skill's expected outcome from the last 10
observations, and switches once it passes a threshold. skill_chain_train.py
fits one per switch, as success probabilities, on states the previous skill
really ends in (as the transition state initialization of arXiv 2611.06564).
``Chain(feasibility=None)`` is the baseline: switch as soon as allowed.

Not the papers' methods in full: they also fine-tune the skills through the
switch, which needs a GPU run.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/skill_chain.py --video runs/skill_chain/chain.mp4
    PYTHONPATH=booster mjlab/.venv/bin/python booster/skill_chain.py --episodes 200            # success rates
    PYTHONPATH=booster mjlab/.venv/bin/python booster/skill_chain.py --episodes 200 --naive    # the baseline

Simulation only: the ball and the robot's position come from the simulator.
--match makes it harder: the ball is seen 20-60 ms late with 3 cm and 0.1 m/s
noise, every episode draws its own physics (kick_benchmark.Physics: the joint
friction measured on our K1, actuator delay, gains, foot friction, trunk and
ball), and the robot is pushed every 2-4 s (k1_mjlab/env_cfg.py).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np
import torch
from bhuman_k1 import (
    ACTION_CLIP,
    BALL_CLIP,
    BALL_FACTOR,
    FEET,
    FREQ_BASE,
    FREQ_CLIP,
    LEG,
    OFFSET,
    STAND_POSE,
    VEL_FACTOR,
    down,
    robot_frame,
    rotate,
    wrap,
)
from bhuman_k1 import KD as BALL_KD
from bhuman_k1 import KP as BALL_KP
from k1_ankle import MARGIN, MOTOR_LIMIT, ankle_indices, load_table
from k1_contract import DECIMATION, EFFORT_LIMIT, JOINTS, KD, KP, POLICY_DT
from k1_walk import NQ, NV, K1WalkPolicy, make_sim, projected_gravity, reset_robot

HERE = Path(__file__).resolve().parent
DRIBBLE_POLICY = HERE / "policies" / "k1_bkick_dribble_v0.pt"
KICK_POLICY = HERE / "policies" / "k1_bkick_plus_v1.pt"
FEASIBILITY = HERE / "policies" / "k1_skill_chain_feasibility.npz"
BALL_SIZE = (0.103, 0.37)  # radius m, mass kg: size 4, what both ball skills trained on

WALK, DRIBBLE, KICK, STAND = "walk", "dribble", "kick", "stand"

BLEND_S = 0.20  # both controllers run this long at a switch between walk and ball skills
HISTORY = 10  # observations a feasibility function sees

# The task.
DRIBBLE_MIN = 3.0  # m the ball must travel toward the goal before a kick is allowed
DRIBBLE_MAX = 4.5  # m: kick from here at the latest
DRIBBLE_TOUCHES = 2  # and it must have been touched this often: one hard push also rolls it 3 m
TOUCH_JUMP = 0.35  # m/s: a touch, between the mean ball velocities of 3 steps and the 3 before
DRIBBLE_DONE = (2.7, 2)  # m, touches: a dribble, for the score (the chain measures with a noisy ball)
DRIBBLE_SPEED = 0.65  # m/s requested (trained on 0.3-1.0)
GOAL_DISTANCE = 7.0  # m from the ball's start to the goal line
GOAL_WIDTH = 2.6  # m

# When walk may hand the ball over (the ball skills trained on balls 0.4-1.5 m away).
APPROACH_MAX = 1.2  # m: first allowed
APPROACH_MIN = 0.55  # m: hand over from here at the latest
BALL_LOST = 1.9  # m: dribbling, the ball got away: walk to it again
KICKED_SPEED = 1.5  # m/s: a ball this fast while kicking has been kicked
AFTER_KICK_S = 0.4  # follow-through before the walk takes over (their TIME_AFTER_KICK)


class Mlp:
    """The actor of an rsl_rl checkpoint (Linear, ELU), in numpy."""

    def __init__(self, checkpoint: Path) -> None:
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
        ids = sorted(int(k.split(".")[1]) for k in state if k.startswith("mlp.") and k.endswith("weight"))
        self.layers = [(state[f"mlp.{i}.weight"].numpy(), state[f"mlp.{i}.bias"].numpy()) for i in ids]

    def __call__(self, x: np.ndarray) -> np.ndarray:
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))
        return x


@dataclass
class BallView:
    """The ball as the robot knows it: robot frame (between the feet, trunk yaw)."""

    pos: np.ndarray  # m
    vel: np.ndarray  # m/s
    goal: float  # direction from the ball to the goal, rad


class BallSkills:
    """The dribble and kick networks and the state they share (last action,
    gait phase, last ball). Inputs as k1_mjlab/bkick.py builds them."""

    def __init__(self, dribble: Path = DRIBBLE_POLICY, kick: Path = KICK_POLICY) -> None:
        self.nets = {DRIBBLE: Mlp(dribble), KICK: Mlp(kick)}

    def start(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.action = np.zeros(13, np.float32)
        self.action[:12] = np.clip(data.qpos[7:NQ][LEG] - OFFSET, -ACTION_CLIP, ACTION_CLIP)
        self.last_ball: np.ndarray | None = None
        # The left foot swings around phase 0.25, the right around 0.75.
        left, right = (data.xpos[model.body(f).id, 2] for f in FEET)
        self.phase = 0.25 if left > right else 0.75

    def step(self, skill: str, model, data, ball: BallView) -> np.ndarray:
        clip = lambda v: v * min(1.0, BALL_CLIP / max(float(np.linalg.norm(v)), 1e-9))
        pos = clip(ball.pos)
        if self.last_ball is None:
            self.last_ball = pos
        dribble = skill == DRIBBLE
        speed = DRIBBLE_SPEED if dribble else math.sqrt(2 * 0.3 * 20.0)  # strong: their 20 m range
        phase = 2 * math.pi * self.phase
        x = np.concatenate([
            projected_gravity(data.qpos[3:7]), data.qvel[3:6], pos * BALL_FACTOR, [ball.goal / math.pi],
            [math.cos(phase), math.sin(phase)],
            data.qpos[7:NQ][LEG] - OFFSET, data.qvel[6:NV][LEG] * VEL_FACTOR, self.action,
            [float(not dribble), float(dribble), 0.0],
            clip(ball.vel) * BALL_FACTOR, [0.0], [math.sin(ball.goal), math.cos(ball.goal)],
            [speed * BALL_FACTOR], self.last_ball * BALL_FACTOR,
        ]).astype(np.float32)
        out = self.nets[skill](x)
        self.last_ball = pos
        self.action = np.clip(out, -ACTION_CLIP, ACTION_CLIP).astype(np.float32)
        self.action[12] = np.clip(out[12], -FREQ_CLIP, FREQ_CLIP)
        self.phase = (self.phase + POLICY_DT * (FREQ_BASE + float(self.action[12]))) % 1.0
        target = STAND_POSE.copy()
        lo, hi = model.jnt_range[1:1 + len(JOINTS)].T
        target[LEG] = np.clip(OFFSET + self.action[:12], lo[LEG], hi[LEG])
        return target


def approach_command(ball: BallView) -> tuple[float, float, float]:
    """Walk to a point behind the ball as seen from the goal, then face the
    goal: (vx, vy, wz) for k1_walk.pt, inside its training ranges."""
    unit = np.array([math.cos(ball.goal), math.sin(ball.goal)])
    spot = ball.pos - 0.45 * unit
    side = ball.pos[0] * unit[1] - ball.pos[1] * unit[0]  # robot to the left (+) or right of the ball's line
    if float(ball.pos @ unit) < 0.3:  # beside or beyond the ball: walk around it
        spot = ball.pos - 0.45 * unit + 0.6 * math.copysign(1.0, side) * np.array([-unit[1], unit[0]])
    distance = float(np.linalg.norm(spot))
    bearing = math.atan2(spot[1], spot[0])
    near = float(np.clip((1.0 - distance) / 0.6, 0.0, 1.0))  # 0 far: face the way; 1 there: face the goal
    turn = wrap(bearing + near * wrap(ball.goal - bearing))
    vx = np.clip(1.2 * spot[0], -0.3, 1.0) * max(0.0, math.cos(bearing) if distance > 0.4 else 1.0)
    # Booster's walk does not step below about 0.35 m/s (stance_gate.py).
    return float(max(vx, 0.4)), float(np.clip(spot[1], -0.3, 0.3)), float(np.clip(1.5 * turn, -1.2, 1.2))


class Feasibility:
    """Success probability of the next skill from the last HISTORY features:
    an ensemble of small MLPs (skill_chain_train.py), averaged."""

    def __init__(self, path: Path = FEASIBILITY) -> None:
        f = np.load(path)
        self.params = {k: f[k] for k in f.files}

    def threshold(self, skill: str) -> float:
        return float(self.params[f"{skill}/threshold"])

    def __call__(self, skill: str, history: np.ndarray) -> float:
        p = self.params
        x = (history.reshape(-1) - p[f"{skill}/mean"]) / p[f"{skill}/std"]
        x = np.clip(x, -5.0, 5.0)
        h = np.tanh(np.einsum("mij,j->mi", p[f"{skill}/w0"], x) + p[f"{skill}/b0"])
        h = np.tanh(np.einsum("mij,mj->mi", p[f"{skill}/w1"], h) + p[f"{skill}/b1"])
        logit = np.einsum("mj,mj->m", p[f"{skill}/w2"], h) + p[f"{skill}/b2"]
        return float(np.mean(1.0 / (1.0 + np.exp(-logit))))


class Chain:
    """One 50 Hz controller out of the three skills. step() returns (joint
    targets, kp, kd, torque limits), MJCF order.

    feasibility: None switches as soon as a switch is allowed (baseline).
    switch_at: {DRIBBLE: seconds, KICK: seconds} after a switch is first
    allowed, for collecting training data."""

    def __init__(self, feasibility: Feasibility | None = None, blend_s: float = BLEND_S,
                 switch_at: dict[str, float] | None = None, dribble: Path = DRIBBLE_POLICY,
                 kick: Path = KICK_POLICY) -> None:
        self.walk = K1WalkPolicy()
        self.ball_skills = BallSkills(dribble, kick)
        self.feasibility = feasibility
        self.blend_steps = round(blend_s / POLICY_DT)
        self.switch_at = switch_at
        self.reset()

    def reset(self) -> None:
        self.walk.reset()
        self.skill = WALK
        self.previous: str | None = None
        self.blend = 0
        self.steps = 0
        self.allowed_since: int | None = None
        self.features: deque = deque(maxlen=HISTORY)
        self.switches: list[dict] = []  # step, from, to, features, score
        self.dribble_from: np.ndarray | None = None
        self.kicked_at: int | None = None
        self.ball_vel_w: deque = deque(maxlen=6)
        self.touches, self.last_touch = 0, -100

    # --- when ---------------------------------------------------------------

    def _feature(self, model, data, ball: BallView, progress: float) -> np.ndarray:
        """What a feasibility function sees of one step: only what the robot
        can measure, in the robot's frame."""
        left, right = (data.xpos[model.body(f).id] for f in FEET)
        yaw = robot_frame(model, data)[1]
        feet = rotate((left - right)[:2], -yaw)
        phase = 2 * math.pi * self.ball_skills.phase if self.skill in (DRIBBLE, KICK) else 0.0
        return np.concatenate([
            projected_gravity(data.qpos[3:7]), data.qvel[3:6], ball.pos, ball.vel,
            [math.sin(ball.goal), math.cos(ball.goal)], feet, [left[2] - right[2]],
            rotate(data.qvel[:2], -yaw), data.qpos[7:NQ][LEG], VEL_FACTOR * data.qvel[6:NV][LEG],
            [math.sin(phase), math.cos(phase), progress],
        ]).astype(np.float32)

    def _should_switch(self, to: str, allowed: bool, last_chance: bool) -> tuple[bool, float]:
        """Switch to skill ``to`` now? And its feasibility (nan: not asked)."""
        allowed = allowed or last_chance
        if not allowed or len(self.features) < HISTORY:
            self.allowed_since = None if not allowed else self.allowed_since
            return False, math.nan
        if self.allowed_since is None:
            self.allowed_since = self.steps
        if self.switch_at is not None:
            waited = (self.steps - self.allowed_since) * POLICY_DT
            return waited >= self.switch_at[to] or last_chance, math.nan
        if self.feasibility is None:
            return True, math.nan
        score = self.feasibility(to, np.stack(self.features))
        return score >= self.feasibility.threshold(to) or last_chance, score

    def _switch(self, to: str, model, data, score: float = math.nan) -> None:
        self.switches.append({"step": self.steps, "from": self.skill, "to": to, "score": score,
                              "features": np.stack(self.features) if self.features else None})
        ball_skills = (DRIBBLE, KICK)
        if to in ball_skills and self.skill not in ball_skills:
            self.ball_skills.start(model, data)
            self.previous, self.blend = WALK, self.blend_steps
        elif to not in ball_skills and self.skill in ball_skills:
            self.walk.reset()
            self.walk.filtered_target = data.qpos[7:NQ].astype(np.float32).copy()
            self.previous, self.blend = self.skill, self.blend_steps
        self.skill = to
        self.allowed_since = None

    def _select(self, model, data, ball: BallView, ball_w: np.ndarray, goal_dir_w: np.ndarray) -> None:
        distance = float(np.linalg.norm(ball.pos))
        progress = 0.0 if self.dribble_from is None else float((ball_w - self.dribble_from) @ goal_dir_w)
        self.features.append(self._feature(model, data, ball, progress))
        self.ball_vel_w.append(rotate(ball.vel, robot_frame(model, data)[1]))
        if self.skill == DRIBBLE and len(self.ball_vel_w) == 6 and self.steps - self.last_touch > 10:
            v = np.array(self.ball_vel_w)
            if np.linalg.norm(v[3:].mean(axis=0) - v[:3].mean(axis=0)) > TOUCH_JUMP:
                self.touches, self.last_touch = self.touches + 1, self.steps
        if self.skill == WALK:
            go, score = self._should_switch(DRIBBLE, distance < APPROACH_MAX, distance < APPROACH_MIN)
            if go:
                if self.dribble_from is None:
                    self.dribble_from = ball_w.copy()
                self._switch(DRIBBLE, model, data, score)
        elif self.skill == DRIBBLE:
            if distance > BALL_LOST:
                self._switch(WALK, model, data)
                return
            go, score = self._should_switch(KICK, progress >= DRIBBLE_MIN and self.touches >= DRIBBLE_TOUCHES,
                                            progress >= DRIBBLE_MAX)
            if go:
                self._switch(KICK, model, data, score)
        elif self.skill == KICK:
            if self.kicked_at is None and np.linalg.norm(ball.vel) > KICKED_SPEED:
                self.kicked_at = self.steps
            done = self.kicked_at is not None and (self.steps - self.kicked_at) * POLICY_DT >= AFTER_KICK_S
            if done:
                self._switch(STAND, model, data)
            elif self.kicked_at is None and distance > BALL_LOST:
                self._switch(WALK, model, data)

    # --- how ------------------------------------------------------------------

    def _run(self, skill: str, model, data, ball: BallView):
        if skill in (DRIBBLE, KICK):
            return self.ball_skills.step(skill, model, data, ball), BALL_KP, BALL_KD, model.actuator_forcerange[:, 1]
        command = approach_command(ball) if skill == WALK and self.skill == WALK else (0.0, 0.0, 0.0)
        if self.skill in (DRIBBLE, KICK):  # the outgoing walk keeps its last command
            command = self.last_command
        self.last_command = command
        return self.walk.step(data, command), KP, KD, EFFORT_LIMIT

    def step(self, model, data, ball: BallView, ball_w: np.ndarray, goal_dir_w: np.ndarray):
        self._select(model, data, ball, ball_w, goal_dir_w)
        out = self._run(self.skill, model, data, ball)
        if self.blend > 0:
            old = self._run(self.previous, model, data, ball)
            a = 1.0 - self.blend / (self.blend_steps + 1)
            out = tuple(a * n + (1.0 - a) * o for n, o in zip(out, old))
            self.blend -= 1
        self.steps += 1
        return out


# --- the task -----------------------------------------------------------------


class AnkleLimits:
    """k1_ankle.limit_torques for one robot in plain floats: the same numbers
    (tests/test_skill_chain.py), without numpy's cost per call, which was most
    of an episode's run time."""

    def __init__(self) -> None:
        t = load_table()
        self.pitch, self.roll = ((float(t[k][0]), float(t[k][1] - t[k][0]), len(t[k])) for k in ("pitch", "roll"))
        self.sides = [(i, t[f"{side}_jacobian"].tolist()) for side, i in ankle_indices(JOINTS).items()]
        self.limit = MOTOR_LIMIT * MARGIN

    def __call__(self, tau: list[float], q: list[float]) -> None:
        """Limits the ankle entries of ``tau`` in place."""
        (p0, dp, n), (r0, dr, m), hi = self.pitch, self.roll, self.limit
        for (ip, ir), jac in self.sides:
            x = min(max((q[ip] - p0) / dp, 0.0), n - 1 - 1e-9)
            y = min(max((q[ir] - r0) / dr, 0.0), m - 1 - 1e-9)
            i, k = int(x), int(y)
            a, b = x - i, y - k
            c00, c10, c01, c11 = (1 - a) * (1 - b), a * (1 - b), (1 - a) * b, a * b
            j00, j10, j01, j11 = jac[i][k], jac[i + 1][k], jac[i][k + 1], jac[i + 1][k + 1]
            e, f, g, h = (c00 * j00[u][v] + c10 * j10[u][v] + c01 * j01[u][v] + c11 * j11[u][v]
                          for u, v in ((0, 0), (0, 1), (1, 0), (1, 1)))
            # J^T motors = tau, the motors clipped, and back.
            det = e * h - f * g
            tp, tr = tau[ip], tau[ir]
            m0 = min(max((h * tp - g * tr) / det, -hi), hi)
            m1 = min(max((e * tr - f * tp) / det, -hi), hi)
            tau[ip], tau[ir] = e * m0 + g * m1, f * m0 + h * m1


def pd_step(physics, ankles: AnkleLimits, data, target, kp, kd, limit) -> None:
    """kick_benchmark.Physics.pd_step with AnkleLimits: DECIMATION physics
    steps of PD on the target from ``lag`` physics steps ago."""
    n = len(JOINTS)
    target = np.asarray(target, float).copy()
    if physics.buffer is None:
        physics.buffer = deque([target] * (physics.lag + 1), maxlen=physics.lag + 1)
    kp, kd = kp * physics.kp_scale, kd * physics.kd_scale
    for _ in range(DECIMATION):
        physics.buffer.append(target)
        q = data.qpos[7:NQ]
        tau = kp * (physics.buffer[0] - q) - kd * data.qvel[6:NV]
        tau = np.minimum(np.maximum(tau, -limit), limit).tolist()
        ankles(tau, q.tolist())
        data.ctrl[:n] = tau
        mujoco.mj_step(physics.model, data)


def push(data, rng: np.random.Generator) -> None:
    """A push, as k1_mjlab trains with: a sudden change of the trunk's velocity."""
    from k1_mjlab.env_cfg import PUSH_VELOCITY

    names = ("x", "y", "z", "roll", "pitch", "yaw")
    data.qvel[:6] += [rng.uniform(*PUSH_VELOCITY.get(n, (0.0, 0.0))) for n in names]


def ball_hit(model, data, before: np.ndarray) -> bool:
    """Did the robot touch the ball in this policy step? Contacts last a few
    ms, so as in k1_mjlab/bkick.py: its velocity jumped, near a foot."""
    ball = data.qpos[NQ:NQ + 2]
    near = min(float(np.linalg.norm(data.xpos[model.body(f).id, :2] - ball)) for f in FEET)
    return float(np.linalg.norm(data.qvel[NV:NV + 2] - before)) > 0.1 and near < BALL_SIZE[0] + 0.2


def new_episode(model, data, rng: np.random.Generator) -> np.ndarray:
    """Robot standing at the origin facing +x; the ball 2-4 m away within +-45
    deg; the goal GOAL_DISTANCE beyond it, within +-45 deg of the line robot to
    ball. Returns the goal's centre."""
    reset_robot(model, data)
    distance, bearing = rng.uniform(2.0, 4.0), rng.uniform(-math.pi / 4, math.pi / 4)
    ball = distance * np.array([math.cos(bearing), math.sin(bearing)])
    angle = bearing + rng.uniform(-math.pi / 4, math.pi / 4)
    data.qpos[NQ:NQ + 7] = [*ball, BALL_SIZE[0], 1.0, 0.0, 0.0, 0.0]
    data.qpos[7:NQ] += rng.uniform(-0.03, 0.03, len(JOINTS))
    mujoco.mj_forward(model, data)
    return ball + GOAL_DISTANCE * np.array([math.cos(angle), math.sin(angle)])


def run_episode(model, data, chain: Chain, seed: int, match: bool = False, max_s: float = 40.0,
                on_step=None) -> dict:
    """One episode. Success is the whole chain: no fall (until 2 s after the
    kick), the ball dribbled (DRIBBLE_DONE), kicked, and in the goal."""
    from kick_benchmark import Physics

    rng = np.random.default_rng(seed)
    physics = Physics(model, {"seed": [seed]}, random=match)  # the nominal model if not match
    ankles = AnkleLimits()
    goal = new_episode(model, data, rng)
    chain.reset()
    start = data.qpos[NQ:NQ + 2].copy()
    axis = (goal - start) / np.linalg.norm(goal - start)
    delay = int(rng.integers(1, 4)) if match else 0  # 20-60 ms
    seen: deque = deque(maxlen=delay + 1)
    r = {"seed": seed, "fell": False, "fell_in": None, "dribbled_m": 0.0, "kicked": False, "goal": False,
         "kick_error_deg": None, "kick_speed": 0.0, "dribble_touches": 0}
    kick_ball = kick_from = None
    last_hit = -100
    next_push = rng.uniform(2.0, 4.0) if match else math.inf
    end = round(max_s / POLICY_DT)
    i = 0
    while i < end:
        ball_w, vel_w = data.qpos[NQ:NQ + 2].copy(), data.qvel[NV:NV + 2].copy()
        seen.append((ball_w, vel_w))
        pos_seen, vel_seen = seen[0]
        if match:
            pos_seen = pos_seen + rng.normal(0.0, 0.03, 2)
            vel_seen = vel_seen + rng.normal(0.0, 0.1, 2)
        origin, yaw = robot_frame(model, data)
        to_goal = goal - pos_seen
        view = BallView(rotate(pos_seen - origin, -yaw), rotate(vel_seen, -yaw),
                        wrap(math.atan2(to_goal[1], to_goal[0]) - yaw))
        if i * POLICY_DT >= next_push:
            push(data, rng)
            next_push += rng.uniform(2.0, 4.0)
        target, kp, kd, limit = chain.step(model, data, view, pos_seen, axis)
        pd_step(physics, ankles, data, target, kp, kd, limit)
        if ball_hit(model, data, vel_w):  # hits within 0.2 s of each other are one touch
            r["dribble_touches"] += int(i - last_hit > 10 and chain.skill == DRIBBLE)
            last_hit = i
        if on_step is not None:
            on_step(chain, goal)
        i += 1
        if down(data):
            r["fell"], r["fell_in"] = True, chain.skill
            break
        ball_new, speed = data.qpos[NQ:NQ + 2], float(np.linalg.norm(data.qvel[NV:NV + 2]))
        if chain.skill == DRIBBLE:
            r["dribbled_m"] = max(r["dribbled_m"], float((ball_new - start) @ axis))
        if chain.skill == KICK and kick_ball is None and speed > KICKED_SPEED:
            kick_ball, kick_from = ball_w, i
            end = min(end, i + round(5.0 / POLICY_DT))
        if kick_from is not None:
            r["kick_speed"] = max(r["kick_speed"], speed)
            if i == kick_from + 20:  # the direction 0.4 s after the touch, as check_bkick
                d, w = ball_new - kick_ball, goal - kick_ball
                r["kicked"] = True
                r["kick_error_deg"] = abs(math.degrees(wrap(math.atan2(d[1], d[0]) - math.atan2(w[1], w[0]))))
        before, after = float((ball_w - goal) @ axis), float((ball_new - goal) @ axis)
        if before < 0 <= after:
            across = float((ball_new - goal) @ np.array([-axis[1], axis[0]]))
            r["goal"] = kick_from is not None and abs(across) < GOAL_WIDTH / 2 - BALL_SIZE[0]
            if kick_from is None:
                break
        if r["kicked"] and i >= kick_from + round(2.0 / POLICY_DT) and (after >= 0 or speed < 0.05):
            break
    r["seconds"] = i * POLICY_DT
    r["reached"] = [s["to"] for s in chain.switches]
    r["success"] = bool(not r["fell"] and r["kicked"] and r["goal"] and r["dribbled_m"] >= DRIBBLE_DONE[0]
                        and r["dribble_touches"] >= DRIBBLE_DONE[1])
    return r


# --- many episodes --------------------------------------------------------------

_worker: dict = {}


def _init(naive: bool, blend_s: float, dribble: Path = DRIBBLE_POLICY, kick: Path = KICK_POLICY) -> None:
    torch.set_num_threads(1)
    model, data = make_sim(ball=True, ball_size=BALL_SIZE)
    _worker.update(model=model, data=data, chain=Chain(None if naive else Feasibility(), blend_s, dribble=dribble, kick=kick))


def _episode(args: tuple[int, bool]) -> dict:
    return run_episode(_worker["model"], _worker["data"], _worker["chain"], args[0], args[1])


def workers() -> int:
    return max(1, (os.cpu_count() or 2) * 3 // 4)


def evaluate(seeds, naive: bool, match: bool, blend_s: float = BLEND_S, dribble: Path = DRIBBLE_POLICY,
             kick: Path = KICK_POLICY) -> list[dict]:
    import multiprocessing as mp

    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    with mp.get_context("spawn").Pool(workers(), _init, (naive, blend_s, dribble, kick)) as pool:
        return pool.map(_episode, [(s, match) for s in seeds], chunksize=2)


def summary(results: list[dict]) -> dict:
    n = len(results)
    share = lambda f: sum(map(f, results)) / n
    errors = [r["kick_error_deg"] for r in results if r["kick_error_deg"] is not None]
    p = share(lambda r: r["success"])
    return {
        "episodes": n, "success": p, "success_se": math.sqrt(p * (1 - p) / n),
        "reached_dribble": share(lambda r: DRIBBLE in r["reached"]),
        "reached_kick": share(lambda r: KICK in r["reached"]),
        "kicked": share(lambda r: r["kicked"]), "goal": share(lambda r: r["goal"]),
        "fell": share(lambda r: r["fell"]),
        "fell_in": {s: sum(r["fell_in"] == s for r in results) for s in (WALK, DRIBBLE, KICK, STAND)},
        "kick_error_deg_median": float(np.median(errors)) if errors else None,
        "kick_within_10_deg": float(np.mean(np.array(errors) <= 10)) if errors else None,
        "kick_speed_mean": float(np.mean([r["kick_speed"] for r in results if r["kicked"]] or [0.0])),
        "dribble_touches_median": float(np.median([r["dribble_touches"] for r in results])),
        "seconds_mean": float(np.mean([r["seconds"] for r in results])),
    }


def film(path: str, chain: Chain, seed: int, match: bool) -> dict:
    import imageio.v2 as imageio

    model, data = make_sim(ball=True, ball_size=BALL_SIZE)
    renderer = mujoco.Renderer(model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation = 4.0, -20
    frames, count = [], [0]

    def on_step(chain: Chain, goal: np.ndarray) -> None:
        count[0] += 1
        if count[0] % 2:
            return
        cam.lookat[:] = [*(0.5 * (data.qpos[:2] + data.qpos[:2] + np.clip(
            data.qpos[NQ:NQ + 2] - data.qpos[:2], -2.0, 2.0))), 0.4]
        cam.azimuth = math.degrees(math.atan2(goal[1], goal[0])) + 60
        renderer.update_scene(data, cam)
        scene = renderer.scene
        side = np.array([-goal[1], goal[0]]) / np.linalg.norm(goal)
        for s in (-0.5, 0.5):  # goal posts, only drawn
            g = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(g, mujoco.mjtGeom.mjGEOM_CYLINDER, np.array([0.05, 0.6, 0.0]),
                                np.array([*(goal + s * GOAL_WIDTH * side), 0.6]), np.eye(3).ravel(),
                                np.array([1.0, 1.0, 1.0, 1.0], np.float32))
            scene.ngeom += 1
        image = renderer.render().copy()
        color = {WALK: (60, 120, 220), DRIBBLE: (240, 170, 30), KICK: (220, 50, 50), STAND: (70, 170, 90)}
        image[:14] = color[chain.skill]  # the skill that is running
        frames.append(image)

    result = run_episode(model, data, chain, seed, match, on_step=on_step)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=25)
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--video", help="film one episode (bar: blue walk, orange dribble, red kick, green stand)")
    p.add_argument("--episodes", type=int, default=0, help="success rates over this many episodes")
    p.add_argument("--seed", type=int, default=0, help="the (first) episode")
    p.add_argument("--naive", action="store_true", help="no feasibility functions: switch as soon as allowed")
    p.add_argument("--match", action="store_true", help="late, noisy ball, randomized physics, pushes")
    p.add_argument("--blend", type=float, default=BLEND_S, help="seconds of blending at a switch")
    p.add_argument("--dribble", type=Path, default=DRIBBLE_POLICY, help="checkpoint that dribbles")
    p.add_argument("--kick", type=Path, default=KICK_POLICY, help="checkpoint that kicks")
    p.add_argument("--out", help="write the results as JSON here")
    args = p.parse_args()
    if args.episodes:
        results = evaluate(range(args.seed, args.seed + args.episodes), args.naive, args.match, args.blend,
                           args.dribble, args.kick)
        out = summary(results)
        if args.out:
            Path(args.out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.out).write_text(json.dumps({"summary": out, "episodes": results}, indent=1))
    else:
        chain = Chain(None if args.naive else Feasibility(), args.blend, dribble=args.dribble, kick=args.kick)
        if args.video:
            out = film(args.video, chain, args.seed, args.match)
        else:
            out = run_episode(*make_sim(ball=True, ball_size=BALL_SIZE), chain, args.seed, args.match)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
