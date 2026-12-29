"""B-Human's K1 get-up (RoboCup 2026) in plain MuJoCo, then their walk.

Their two networks (policies/bhuman/K1_getup*.onnx, see UPSTREAM.txt there)
run on our K1 MJCF as their robot code runs them: GetUpEngine.cpp/.h,
BoosterProvider.cpp and Config/Robots/Default/K1/{getUpEngine,
motorParameters}.cfg in bhuman/BHumanCodeRelease, commit 8ab2b6e. When the
robot is up, their walk (bhuman_k1.py) takes over. This is for judging the
get-up in simulation; it is not a deploy path.

What their code does, and this file copies:
  - First try: the fast network, at once. If it fails: limp for 2 s, move to
    a prepare pose in 1 s, then the slow network. Three tries in all (fast,
    slow, slow), then "help me". Without the fast one: three slow tries.
  - One network call every 20 ms, 22 joints in our MJCF order.
  - Fast (72 inputs): gyro; gravity; angles - offset; velocities * 0.1; its
    last clipped output. Output: clip(+-3), added to the angles measured at
    the call. Run as torque control: tau = clip(kp (target - q), +-max) with
    the "low" gains at 500 Hz on the measured angles, kd in the motor.
  - Slow (73 inputs): gravity; gyro; phase; angles - offset; velocities *
    0.1; last targets - offset. Output: clip(+-3) + offset, position control
    with the walk's gains, ankle pitch at 50 % stiffness. One network for
    face up and face down. The phase runs 1.5x: 3.5 s from face down, 4 s
    from face up.
  - A try is given up when the trunk angle leaves the range expected at that
    time (slow), or tips back 20 deg from its best or takes too long (fast).
  - Up: hips over 0.43 m, neck over 0.755 m, not falling; the slow one also
    needs 95 % of its time. Then the walk, stepping for at least 1 s.

Assumptions (not in their code, or simplified):
  - Their states are checked every 20 ms here, every 2 ms there.
  - "Not falling" is their FallDownState without its Kalman filter: first
    the centre of mass over the feet (20 % margin) and the trunk turning
    under 50 deg/s, then it holds while the trunk stays within 45 deg.
  - A try that neither ends nor fails within 10 s counts as failed ("stuck");
    their code would wait.
  - Position mode has the MJCF torque limits; the ankles also get the real
    linkage's (k1_ankle.py). Their extra head pitch torque is left out.
  - Angles, gyro and gravity are exact.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_getup.py                    # table
    PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_getup.py --video runs/bhuman/getup.mp4
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

import bhuman_k1 as B
from k1_contract import DECIMATION, JOINTS, POLICY_DT
from k1_walk import NQ, NV, make_sim, projected_gravity

GETUP_MODEL = B.MODELS / "K1_getup.onnx"
FAST_MODEL = B.MODELS / "K1_getup_fast.onnx"

N = len(JOINTS)
ACTION_CLIP = 3.0
VEL_FACTOR = 0.1
SPEED = 1.5  # speedFactor
MAX_TRIES = 3
LIMP_S = 2.0  # breakUpTime
EARLIEST_DONE = 0.95
MIN_HIP = 0.43  # m, minStandHeightWhenDone
FAST_TIME = 1.5  # s of phase time (1 s real); twice this ends the try
FAST_TIP = math.radians(20.0)  # maxTorsoAngleDiff
ANKLE_PITCH_STIFFNESS = 0.5
MIN_COM_HEIGHT = 0.25  # maxTorsoHeightToKeepSquatting
UPRIGHT_RATIO = 1.2  # torsoUprightRatio
STEADY_GYRO = math.radians(50.0)  # maxGyroToRegainStableState
FALLING_TILT = math.radians(45.0)
STUCK_S = 10.0  # ours

HIP_Z = -0.077  # hip axes' midpoint in the trunk frame (their torso origin)
HIP_TO_NECK = np.array([0.0056, 0.0, 0.3249])
FOOT_HEIGHT = 0.038  # sole below the ankle

OFFSET = np.zeros(N, np.float32)
OFFSET[B.LEG] = B.OFFSET
# Head, arms (shoulder pitch, roll, elbow pitch, yaw), legs.
FAST_OFFSET = np.array([0, 0, 0, -1.4, -0.4, 0, 0, 1.4, 0.4, 0] + [-0.2, 0, 0, 0.4, -0.2, 0] * 2, np.float32)

# Their expected trunk angles: phase time s, then min/max about x and y in deg.
_FRONT = [(1.0, -40, 40, 70, 130), (2.0, -40, 40, 70, 140), (2.5, -40, 40, 70, 120), (3.5, -40, 40, 50, 110),
          (4.0, -30, 30, 20, 70), (4.25, -20, 20, 0, 60), (5.25, -20, 20, -30, 45)]
_BACK = [(1.0, -40, 40, -110, -70), (2.5, -40, 40, -110, -70), (3.0, -40, 40, -110, -70),
         (3.5, -40, 40, -150, -90), (4.25, -40, 40, -150, -100), (5.0, -30, 30, -120, -50),
         (6.0, -20, 20, -30, 30)]
FRONT, BACK = np.array(_FRONT, float), np.array(_BACK, float)


def _pose(head_pitch, shoulder_roll, left_leg, right_leg) -> np.ndarray:
    """A prepare pose: legs given as (hip pitch, hip roll, knee), in deg."""
    q = np.zeros(N)
    q[1], q[3], q[7] = head_pitch, -shoulder_roll, shoulder_roll
    q[[10, 11, 13]], q[[16, 17, 19]] = left_leg, right_leg
    return np.radians(q).astype(np.float32)


# (pose, seconds); signs as in getUpEngine.cfg, odd right hip pitch included.
PREPARE_FRONT = [(_pose(-20, 40, (-50, 20, 0), (50, -20, 0)), 0.5), (_pose(-20, 83, (-40, 10, 20), (-40, -10, 20)), 0.5)]
PREPARE_BACK = [(_pose(20, 40, (-60, 20, 0), (60, -20, 0)), 0.5), (_pose(20, 83, (-40, 10, 20), (40, -10, 20)), 0.5)]
PREPARE = [(_pose(0, 83, (0, 0, 0), (0, 0, 0)), 1.0)]


def _low_gains() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """motorParameters.cfg, "low": kp, kd, maxTorque."""
    kp, kd, limit = np.zeros(N), np.zeros(N), np.zeros(N)
    for i, name in enumerate(JOINTS):
        for key, values in (("head", (10, 1.2, 7)), ("shoulder", (10, 1, 14)), ("elbow", (10, 1, 14)),
                            ("hip_pitch", (50, 4, 40)), ("hip_roll", (50, 4, 50)), ("hip_yaw", (50, 4, 36)),
                            ("knee", (50, 4, 56)), ("ankle", (25, 2, 36))):
            if key in name:
                kp[i], kd[i], limit[i] = values
    return kp, kd, limit


LOW_KP, LOW_KD, LOW_LIMIT = _low_gains()
LIMP_KD = np.array([0.0] * 2 + [0.5] * 8 + [1.0] * 12)  # dDamping


@dataclass
class Request:
    """What one 20 ms call asks of the motors."""

    target: np.ndarray
    kp: np.ndarray
    kd: np.ndarray
    torque_limit: np.ndarray | None = None  # set: torque control on the measured angles


def limp(data: mujoco.MjData) -> Request:
    return Request(data.qpos[7:NQ].copy(), np.zeros(N), LIMP_KD)


def tilt(data: mujoco.MjData) -> np.ndarray:
    """InertialData.angle: the trunk's rotation without yaw, as an axis angle's
    x and y (rad). Face down y = +90 deg, face up y = -90 deg."""
    up = -projected_gravity(data.qpos[3:7]).astype(float)
    side = np.linalg.norm(up[:2])
    if side < 1e-9:
        return np.zeros(2)
    return math.atan2(side, up[2]) / side * np.array([up[1], -up[0]])


def heights(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, float]:
    """Hip and neck height over the lower sole (their TorsoMatrix), m."""
    rot = data.xmat[model.jnt_bodyid[0]].reshape(3, 3)
    hip = data.qpos[2] + rot[2, 2] * HIP_Z
    soles = []
    for f in B.FEET:
        foot = model.body(f).id
        soles.append(data.xpos[foot, 2] - FOOT_HEIGHT * data.xmat[foot].reshape(3, 3)[2, 2])
    hip -= min(soles)
    return hip, hip + rot[2] @ HIP_TO_NECK


def _foot_corners(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    corners = []
    for f in B.FEET:
        body = model.body(f).id
        for g in np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0)):
            local = np.array([[x, y, -1.0] for x in (-1, 1) for y in (-1, 1)]) * model.geom_size[g]
            corners.append(data.geom_xpos[g] + local @ data.geom_xmat[g].reshape(3, 3).T)
    return np.concatenate(corners)


def balanced(model: mujoco.MjModel, data: mujoco.MjData) -> bool:
    """The centre of mass is above the feet: within 1.2x the distance from
    their middle to the edge of their hull, and over 0.25 m high."""
    corners = _foot_corners(model, data)
    com = data.subtree_com[model.jnt_bodyid[0]]
    if com[2] - corners[:, 2].min() < MIN_COM_HEIGHT:
        return False
    points = corners[:, :2]
    offset = com[:2] - points.mean(0)
    distance = np.linalg.norm(offset)
    if distance < 1e-6:
        return True
    # Inside the hull scaled by 1.2: no edge direction separates the offset.
    rel = points - points.mean(0)
    angles = np.linspace(0, 2 * math.pi, 72, endpoint=False)
    normals = np.stack([np.cos(angles), np.sin(angles)], 1)
    return bool(np.all(normals @ offset <= UPRIGHT_RATIO * (rel @ normals.T).max(0) + 1e-9))


class BHumanGetUp:
    """Their GetUpPhase. step() is one 20 ms call; state ends as "done" (up)
    or "help" (out of tries)."""

    def __init__(self, fast: bool = True) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.slow_net, self.fast_net = (
            ort.InferenceSession(str(f), opts, providers=["CPUExecutionProvider"]) for f in (GETUP_MODEL, FAST_MODEL))
        self.fast = fast
        self.reset()

    def reset(self) -> None:
        self.time = 0.0
        self.state = "start"
        self.tries = 0
        self.trying_fast = False
        self.request: Request | None = None
        self.gave_up: list[str] = []  # why each failed try ended

    # --- states -------------------------------------------------------------

    def _enter(self, state: str) -> None:
        self.state, self.start = state, self.time

    def _stand_up(self, data: mujoco.MjData, fast: bool) -> None:
        self._enter("stand_up")
        self.tries += 1
        self.trying_fast = fast
        self.front = tilt(data)[1] > 0
        self.last_action = np.zeros(N, np.float32)
        self.lowest = np.zeros(2)  # minTorsoAngle, maxTorsoAngle, closestToZeroAngle
        self.highest = np.zeros(2)
        self.best = np.zeros(2)
        self.rising = False
        self.upright = False

    def _prepare(self, data: mujoco.MjData) -> None:
        self._enter("prepare")
        x, y = np.degrees(tilt(data))
        self.motion = PREPARE if abs(x) < 40 else PREPARE_BACK if y < 30 else PREPARE_FRONT
        self.part = 0
        self.part_from = data.qpos[7:NQ].copy()

    @property
    def phase_time(self) -> float:
        return (self.time - self.start) * SPEED

    def _give_up_fast(self, model, data) -> str | None:
        angle, t = tilt(data), self.phase_time
        self.lowest = np.minimum(np.minimum(self.lowest, angle), -FAST_TIP)
        self.highest = np.maximum(np.maximum(self.highest, angle), FAST_TIP)
        was_rising = self.rising
        if self.front:
            self.rising |= self.highest[1] - angle[1] > FAST_TIP
        else:
            self.rising |= self.lowest[1] - angle[1] < -FAST_TIP
        if self.rising:
            if not was_rising:
                self.best = angle.copy()
            else:
                self.best[0] = min(abs(angle[0]), abs(self.best[0])) * (1.0 if angle[0] > 0 else -1.0)
                self.best[1] = (max(0.0, min(angle[1], self.best[1])) if self.front
                                else min(0.0, max(angle[1], self.best[1])))
            if np.any(np.abs(angle - self.best) > FAST_TIP):
                return "tipped back"
        if t > 2 * FAST_TIME or (t > FAST_TIME and abs(angle[0]) > math.radians(45)
                                 and heights(model, data)[1] < MIN_HIP):
            return "too slow"
        return None

    def _give_up_slow(self, data) -> str | None:
        table, t = FRONT if self.front else BACK, self.phase_time
        if t <= table[0, 0]:
            return None
        x0, x1, y0, y1 = (np.interp(t, table[:, 0], table[:, k]) for k in range(1, 5))
        x, y = np.degrees(tilt(data))
        return None if x0 <= x <= x1 and y0 <= y <= y1 else "trunk angle"

    def _is_up(self, model, data) -> bool:
        hip, neck = heights(model, data)
        high = hip > MIN_HIP and neck > MIN_HIP + HIP_TO_NECK[2]
        if not self.trying_fast:
            ratio = self.phase_time / (FRONT if self.front else BACK)[-1, 0]
            high = ratio >= 1.0 or (ratio >= EARLIEST_DONE and high)
        if self.upright:
            self.upright = bool(np.all(np.abs(tilt(data)) < FALLING_TILT))
        else:
            self.upright = bool(np.all(np.abs(data.qvel[3:5]) <= STEADY_GYRO)) and balanced(model, data)
        return high and self.upright

    # --- one call -------------------------------------------------------------

    def step(self, model: mujoco.MjModel, data: mujoco.MjData) -> Request:
        if self.state == "start":
            if self.fast:
                self._stand_up(data, fast=True)
            else:
                self._prepare(data)
        if self.state == "stand_up":
            why = self._give_up_fast(model, data) if self.trying_fast else self._give_up_slow(data)
            if why is None and self.time - self.start > STUCK_S:
                why = "stuck"
            if why:
                self.gave_up.append(why)
                self._enter("limp" if self.tries < MAX_TRIES else "help")
            elif self._is_up(model, data):
                self._enter("done")
        elif self.state == "limp" and self.time - self.start >= LIMP_S - 1e-9:
            self._prepare(data)
        elif self.state == "prepare" and self.time - self.start >= self.motion[self.part][1] - 1e-9:
            self.part_from = self.motion[self.part][0]
            self.part += 1
            self.start = self.time
            if self.part == len(self.motion):
                self._stand_up(data, fast=False)

        if self.state in ("limp", "help"):
            self.request = limp(data)
        elif self.state == "prepare":
            pose, seconds = self.motion[self.part]
            ratio = min((self.time + POLICY_DT - self.start) / seconds, 1.0)
            self.request = Request(self.part_from + ratio * (pose - self.part_from), B.KP, B.KD)
        elif self.state == "stand_up":
            self.request = self._fast(model, data) if self.trying_fast else self._slow(model, data)
        # "done": the last request stands; the walk takes over from it.
        self.time += POLICY_DT
        return self.request

    @staticmethod
    def _measured(model, data) -> tuple[np.ndarray, ...]:
        lo, hi = model.jnt_range[1:1 + N].T
        return (projected_gravity(data.qpos[3:7]), data.qvel[3:6], np.clip(data.qpos[7:NQ], lo, hi),
                data.qvel[6:NV] * VEL_FACTOR)

    def _fast(self, model, data) -> Request:
        gravity, gyro, q, qd = self._measured(model, data)
        x = np.concatenate([gyro, gravity, q - FAST_OFFSET, qd, self.last_action]).astype(np.float32)
        out = self.fast_net.run(None, {"obs": x[None]})[0][0]
        self.last_action = np.clip(out, -ACTION_CLIP, ACTION_CLIP)
        return Request(q + self.last_action, LOW_KP, LOW_KD, LOW_LIMIT)

    def _slow(self, model, data) -> Request:
        gravity, gyro, q, qd = self._measured(model, data)
        phase = min(self.phase_time / (FRONT if self.front else BACK)[-1, 0], 1.0)
        x = np.concatenate([gravity, gyro, [phase], q - OFFSET, qd,
                            self.request.target - OFFSET]).astype(np.float32)
        out = self.slow_net.run(None, {"input": x[None]})[0][0]
        kp, kd = B.KP.copy(), B.KD.copy()
        kp[B.STAND_ANKLE] *= ANKLE_PITCH_STIFFNESS
        kd[B.STAND_ANKLE] *= ANKLE_PITCH_STIFFNESS
        return Request(np.clip(out, -ACTION_CLIP, ACTION_CLIP) + OFFSET, kp, kd)


# --- simulation ------------------------------------------------------------------


class Physics:
    """The robot and one physics sample. nominal: the model as compiled (floor
    friction 1.0), no delay. random: the ranges our walk training uses
    (k1_mjlab/env_cfg.py), the floor friction for every body, not the feet only."""

    _FIELDS = ("dof_frictionloss", "geom_friction", "geom_priority", "geom_condim", "body_mass", "body_inertia",
               "body_ipos")

    def __init__(self) -> None:
        self.model, self.data = make_sim()
        self.nominal = {f: getattr(self.model, f).copy() for f in self._FIELDS}
        self.limits = self.model.actuator_forcerange[:N].T.copy()
        self.sample(None)

    def sample(self, rng: np.random.Generator | None) -> None:
        m = self.model
        for f, v in self.nominal.items():
            getattr(m, f)[:] = v
        self.lag, self.kp_scale, self.kd_scale, self.friction = 0, 1.0, 1.0, 1.0
        self.buffer: deque | None = None
        self.peak_speed = 0.0
        if rng is None:
            mujoco.mj_setConst(m, self.data)
            return
        import re

        from k1_mjlab import env_cfg as E

        for name in JOINTS:
            for pattern, (lo, hi) in E.JOINT_FRICTION.items():
                if re.fullmatch(pattern, name):
                    m.dof_frictionloss[m.jnt_dofadr[m.joint(name).id]] = rng.uniform(lo, hi)
        self.lag = int(rng.integers(E.DELAY_STEPS[0], E.DELAY_STEPS[1] + 1))
        self.kp_scale, self.kd_scale = rng.uniform(*E.KP_SCALE, N), rng.uniform(*E.KD_SCALE, N)
        self.friction = rng.uniform(*E.FOOT_FRICTION)
        ground = m.geom("ground").id  # priority: its friction holds for every contact with it
        m.geom_priority[ground], m.geom_condim[ground], m.geom_friction[ground, 0] = 1, 3, self.friction
        trunk = m.jnt_bodyid[0]
        scale = rng.uniform(*E.TRUNK_MASS_SCALE)
        m.body_mass[trunk] *= scale
        m.body_inertia[trunk] *= scale
        m.body_ipos[trunk] += [rng.uniform(*E.TRUNK_COM[k]) for k in range(3)]
        mujoco.mj_setConst(m, self.data)  # subtree masses: without it subtree_com is wrong

    def step(self, r: Request) -> None:
        """20 ms of physics. The request (in torque control: each torque
        computed from the measured angles) arrives `lag` steps late."""
        from k1_ankle import limit_torques

        d, (lo, hi) = self.data, self.limits
        for _ in range(DECIMATION):
            q, qd = d.qpos[7:NQ], d.qvel[6:NV]
            command = r if r.torque_limit is None else np.clip(r.kp * (r.target - q), -r.torque_limit, r.torque_limit)
            if self.buffer is None:
                self.buffer = deque([(command, r.kd)] * (self.lag + 1), maxlen=self.lag + 1)
            self.buffer.append((command, r.kd))
            command, kd = self.buffer[0]
            push = command.kp * (command.target - q) if isinstance(command, Request) else command
            tau = np.clip(self.kp_scale * push - self.kd_scale * kd * qd, lo, hi)
            d.ctrl[:N] = limit_torques(tau, q)
            mujoco.mj_step(self.model, d)
            self.peak_speed = max(self.peak_speed, float(np.abs(qd).max()))


STARTS = ("front", "back", "left", "right", "pushed")


def _quat(axis, angle: float) -> np.ndarray:
    q = np.zeros(4)
    mujoco.mju_axisAngle2Quat(q, np.asarray(axis, float), angle)
    return q


def _tilted(rng: np.random.Generator) -> np.ndarray:
    """A rotation of up to 15 deg about a random axis."""
    axis = rng.normal(size=3)
    return _quat(axis / np.linalg.norm(axis), rng.uniform(0, math.radians(15)))


def lie_down(sim: Physics, start: str, rng: np.random.Generator, walk: B.BHumanK1, on_step=None) -> None:
    """Put the robot on the floor, limp, at rest. "pushed": it walks, a push
    in a random direction throws it down. Else it drops from just above the
    floor onto that side with random joint angles."""
    m, d = sim.model, sim.data
    B.reset_robot(m, d)

    def run(request: Request) -> None:
        sim.step(request)
        if on_step:
            on_step()

    if start == "pushed":
        walk.reset()
        command = (rng.uniform(0.2, 0.6), 0.0, rng.uniform(-0.5, 0.5))
        heading = rng.uniform(-math.pi, math.pi)
        for i in range(500):
            if i == 60 or (i > 60 and i % 40 == 0):  # again if it stayed up
                d.qvel[:2] += rng.uniform(1.8, 2.5) * np.array([math.cos(heading), math.sin(heading)])
            run(Request(*walk.step(m, d, command)))
            if B.down(d):
                break
    else:
        axis, angle = {"front": ((0, 1, 0), 90), "back": ((0, 1, 0), -90),
                       "left": ((1, 0, 0), -90), "right": ((1, 0, 0), 90)}[start]
        quat = np.zeros(4)
        mujoco.mju_mulQuat(quat, _quat((0, 0, 1), rng.uniform(-math.pi, math.pi)), _quat(axis, math.radians(angle)))
        mujoco.mju_mulQuat(d.qpos[3:7], quat, _tilted(rng))
        lo, hi = m.jnt_range[1:1 + N].T
        d.qpos[7:NQ] = np.clip(B.STAND_POSE + rng.uniform(-0.4, 0.4, N), lo, hi)
        for z in np.arange(0.1, 1.0, 0.02):
            d.qpos[2] = z
            mujoco.mj_forward(m, d)
            ground = m.geom("ground").id
            if not any(ground in c.geom for c in d.contact[: d.ncon]):
                break
    for _ in range(round(1.5 / POLICY_DT)):
        run(limp(d))


def run_getup(sim: Physics, getup: BHumanGetUp, walk: B.BHumanK1, start: str, rng: np.random.Generator,
              stand_s: float = 2.0, walk_s: float = 3.0, on_step=None) -> dict:
    """Lie down, get up, hand over to the walk: command 0 for stand_s, then
    0.5 m/s for walk_s. on_step(label) is called every 20 ms."""
    label = [f"{start}: down"]
    film = (lambda: on_step(label[0])) if on_step else None
    lie_down(sim, start, rng, walk, film)
    m, d = sim.model, sim.data
    x, y = np.degrees(tilt(d))
    side = ("left" if x < 0 else "right") if abs(x) > abs(y) else ("front" if y > 0 else "back")
    getup.reset()
    sim.peak_speed = 0.0
    while getup.state not in ("done", "help"):
        request = getup.step(m, d)
        kind = "fast" if getup.trying_fast else "slow"
        label[0] = f"{start}: {getup.state.replace('_', ' ')}" + (
            f" ({kind}, try {getup.tries})" if getup.state == "stand_up" else "")
        if getup.state in ("done", "help"):
            break
        sim.step(request)
        if film:
            film()
    result = {"start": start, "side": side, "up": getup.state == "done", "tries": getup.tries,
              "time_s": round(getup.time - POLICY_DT, 2), "gave_up": getup.gave_up,
              "peak_joint_speed": round(sim.peak_speed, 1), "friction": round(float(sim.friction), 2),
              "delay_ms": 2 * sim.lag, "walked": False}
    if not result["up"]:
        return result
    walk.reset(request=getup.request.target)
    for seconds, command, text in ((stand_s, (0.0, 0.0, 0.0), "stand"), (walk_s, (0.5, 0.0, 0.0), "walk 0.5 m/s")):
        label[0] = f"{start}: up in {result['time_s']:.1f} s, {text}"
        for _ in range(round(seconds / POLICY_DT)):
            sim.step(Request(*walk.step(m, d, command)))
            if film:
                film()
            if B.down(d):
                return result
    result["walked"] = True
    return result


_WORKER: dict = {}


def _trial(job: tuple) -> dict:
    fast, start, physics, i, seed = job
    if not _WORKER:
        _WORKER.update(sim=Physics(), walk=B.BHumanK1(), **{str(f): BHumanGetUp(f) for f in (True, False)})
    rng = np.random.default_rng([seed, STARTS.index(start), i])
    _WORKER["sim"].sample(rng if physics == "random" else None)
    r = run_getup(_WORKER["sim"], _WORKER[str(fast)], _WORKER["walk"], start, rng)
    return {"policy": "fast+slow" if fast else "slow", "physics": physics, "trial": i, **r}


def table(rows: list[dict]) -> str:
    lines = [f"{'policy':10} {'physics':8} {'start':7} {'n':>4} {'up':>6} {'1st try':>8} {'up+walk':>8} "
             f"{'median s':>9} {'p90 s':>6} {'peak rad/s':>11}"]
    keys = list(dict.fromkeys((r["policy"], r["physics"], r["start"]) for r in rows))
    for key in keys:
        group = [r for r in rows if (r["policy"], r["physics"], r["start"]) == key]
        up = [r for r in group if r["up"]]
        times = [r["time_s"] for r in up] or [math.nan]
        rate = lambda k: f"{100 * k / len(group):.0f}%"  # noqa: E731
        lines.append(f"{key[0]:10} {key[1]:8} {key[2]:7} {len(group):4d} {rate(len(up)):>6} "
                     f"{rate(sum(r['tries'] == 1 for r in up)):>8} {rate(sum(r['walked'] for r in group)):>8} "
                     f"{np.median(times):9.2f} {np.percentile(times, 90):6.2f} "
                     f"{np.median([r['peak_joint_speed'] for r in group]):11.1f}")
    return "\n".join(lines)


def record(path: Path, fasts: list[bool], starts: list[str], random: bool, seed: int) -> None:
    import imageio.v2 as imageio
    from PIL import Image, ImageDraw, ImageFont

    sim, walk = Physics(), B.BHumanK1()
    renderer = mujoco.Renderer(sim.model, 480, 640)
    cam = mujoco.MjvCamera()
    cam.distance, cam.elevation, cam.azimuth = 2.4, -15, 135
    font = ImageFont.load_default(size=22)
    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(path, fps=25) as video:
        for fast in fasts:
            getup = BHumanGetUp(fast)
            for start in starts:
                rng = np.random.default_rng([seed, STARTS.index(start), 0])
                sim.sample(rng if random else None)
                count = [0]

                def film(label: str) -> None:
                    count[0] += 1
                    if count[0] % 2:  # 25 fps
                        return
                    cam.lookat[:] = [*sim.data.qpos[:2], 0.35]
                    renderer.update_scene(sim.data, cam)
                    image = Image.fromarray(renderer.render())
                    text = f"B-Human {'fast+slow' if fast else 'slow only'} | {label}"
                    ImageDraw.Draw(image).text((12, 10), text, font=font, fill="white", stroke_width=2,
                                               stroke_fill="black")
                    video.append_data(np.asarray(image))

                r = run_getup(sim, getup, walk, start, rng, on_step=film)
                print(f"{'fast+slow' if fast else 'slow':10} {start:7} up {r['up']} in {r['time_s']} s, "
                      f"tries {r['tries']}, walked {r['walked']}")
    print(f"wrote {path}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--policies", choices=("fast", "slow"), nargs="+", default=["fast", "slow"],
                   help="fast: their match setup (fast, then slow); slow: the slow one only")
    p.add_argument("--starts", choices=STARTS, nargs="+", default=list(STARTS))
    p.add_argument("--physics", choices=("nominal", "random"), nargs="+", default=["nominal", "random"])
    p.add_argument("--runs", type=int, default=40, help="trials per table row")
    p.add_argument("--jobs", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, help="write every trial to this .json")
    p.add_argument("--video", type=Path, help="film one trial per start instead of the table")
    args = p.parse_args()
    fasts = [name == "fast" for name in args.policies]
    if args.video:
        record(args.video, fasts, args.starts, args.physics == ["random"], args.seed)
        return 0
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(f, s, ph, i, args.seed) for f in fasts for ph in args.physics for s in args.starts
            for i in range(args.runs)]
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(_trial, jobs, chunksize=2))
    print(table(rows))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=1))
        print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
