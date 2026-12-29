"""B-Human's K1 walk and kick (RoboCup 2026, Middle division) in plain MuJoCo.

Their networks (policies/bhuman/, see UPSTREAM.txt there) run on our K1
MJCF with the inputs, outputs, PD gains and arm pose their robot code gives
them: WalkingEngine.cpp (WalkPhase::getNextTargetRequest, calcJoints,
calcArmJoints) and Config/Robots/Default/K1/{walkingEngine,motorParameters}.cfg
in bhuman/BHumanCodeRelease, commit 8ab2b6e. This is for comparing their
policies with ours in simulation (k1_mjlab/scripts/kick_table.py --policy
bhuman). It is not a deploy path, and it is not their whole stack: their
behaviour, ball model and walk-to-ball step generator are left out.

What their code does, and this file copies:
  - One network call every 20 ms; the targets are held for the 10 physics
    steps between calls (500 Hz PD, as in k1_walk.py).
  - The network drives the 12 leg joints only (L hip pitch, roll, yaw, knee,
    ankle pitch, roll, then R). Target = clip(output, +-2) + offset. There
    is no action scale and no filter.
  - Output 13 is a step-frequency offset: f = 1.5 + clip(out, +-0.5) Hz.
    While walking, the gait phase advances 0.02 f per call.
  - Walk input (344 numbers):
      10 history frames, oldest first, each [gravity 3, gyro 3,
        leg angles - offset 12, last targets - offset 12, 0, 0];
      the command (m/s, m/s, rad/s); cos and sin of the phase;
      leg velocities * 0.1; the raw frequency output; 6 zeros.
  - Kick input (59 numbers), in this order:
      gravity; gyro; ball (robot frame, m * 0.1); target direction / pi;
      cos and sin of the phase; angles - offset; velocities * 0.1;
      last targets - offset; raw frequency;
      flags [strong, 0, imprecise];
      ball velocity (m/s * 0.1: x, y, 0); sin and cos of the direction;
      target ball speed (m/s * 0.1); the previous call's ball (m * 0.1).
  - The kick network runs instead of the walk once the robot is walking to
    a ball closer than 1.2 m, and keeps running until the ball is past
    1.8 m. It walks up to the ball and kicks it by itself.
  - Standing: a zero command makes the robot stand only after 1 s of slow
    commands. While standing, the ankle pitch stiffness swings between 60 %
    and 80 % with a 0.5 s period.
  - Arms: B-Human's swing (shoulder pitch and elbow yaw follow the feet).

Assumptions (not in their code, or not checkable from it):
  - The robot frame: the ground point between the feet, with the trunk's yaw.
  - Torque limits: the MJCF forceranges. Their position mode has no
    software limit.
  - Measured angles are clipped to the MJCF joint ranges.
  - The ball is seen exactly: true position and velocity, no latency.
  - Far from the ball (over 1.2 m) a plain proportional walk-to-ball command
    stands in for their step generator.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_k1.py            # walk schedule
    PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_k1.py --kick \\
        --video runs/bhuman/kick.mp4                                          # walk, stop, kick
"""

from __future__ import annotations

import argparse
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from k1_contract import DECIMATION, JOINTS, POLICY_DT
from k1_walk import INIT_BASE, NQ, NV, SCHEDULE, make_sim, projected_gravity

HERE = Path(__file__).resolve().parent
MODELS = HERE / "policies" / "bhuman"
WALK_MODEL = MODELS / "K1_walk.onnx"
# name: (file, target ball speed range in m/s, B-Human's "old" kick)
KICK_MODELS = {
    "inner": ("K1_kick_inner.onnx", (0.5, 3.4), False),
    "soft": ("K1_kick_inner_soft.onnx", (0.1, 1.7), True),
}
BALL_SIZE = (0.095, 0.3)  # radius m, mass kg: their K1 ball (ballSpecification.cfg), size 3

_LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee_pitch", "ankle_pitch", "ankle_roll")
LEG_JOINTS = [f"{side}_{j}_joint" for side in ("left", "right") for j in _LEG]
LEG = np.array([JOINTS.index(n) for n in LEG_JOINTS])
OFFSET = np.array([-0.2, 0.0, 0.0, 0.4, -0.25, 0.0] * 2, dtype=np.float32)

ACTION_CLIP = 2.0
FREQ_BASE = 1.5  # Hz
FREQ_CLIP = 0.5
VEL_FACTOR = 0.1
HISTORY = 10
FRAME = 32  # one history frame
WALK_DIM = HISTORY * FRAME + 3 + 2 + 12 + 1 + 6  # 344
KICK_DIM = 59

# A command under all three is "slow" (slowWalkStepSpeed): m/s, m/s, rad/s.
SLOW_STEP = (0.075, 0.030, math.radians(10.0))
LOW_SPEED_STAND_S = 1.0  # timeLowWalkSpeedForStand
ARM_BLEND_S = 1.0  # armInterpolationTime, after another motion (reset(request))
STAND_ANKLE_STIFFNESS = (0.6, 0.8)  # standAnkleStiffness, of the ankle pitch gains
STAND_ANKLE = np.array([JOINTS.index("left_ankle_pitch_joint"), JOINTS.index("right_ankle_pitch_joint")])

BALL_FACTOR = 0.1  # ballFactor, ballVelFactor, kickRangeFactor (of metres, m/s)
BALL_CLIP = 2.0  # m: a farther ball is fed at 2 m
BALL_VEL_CLIP = 2.0  # m/s
OLD_BALL_JUMP = 0.2  # m: a ball that jumped more resets the previous ball
POLICY_SWITCH = 1.5  # m, ballDistancePolicySwitch
HYSTERESIS = 0.3  # m, ballHysteresisPolicySwitch

SHOULDER_ROLL = math.radians(78.0)  # left -78 deg, right +78 deg
ELBOW_YAW = math.radians(30.0)  # left -30 deg, right +30 deg
ARM_PITCH_FACTOR = 1.5  # rad per m of foot x in the trunk frame
ELBOW_YAW_FACTOR = 1.3

FEET = ("left_ankle_roll_link", "right_ankle_roll_link")
FALL_TILT = math.radians(70.0)  # kick_table's fall criteria (mjlab's walk terminations)
FALL_HEIGHT = 0.30


def _gains() -> tuple[np.ndarray, np.ndarray]:
    """motorParameters.cfg, "regular" (stiffness 100 %), in MJCF order."""
    kp, kd = np.zeros(len(JOINTS), np.float32), np.zeros(len(JOINTS), np.float32)
    for i, name in enumerate(JOINTS):
        if "head" in name:
            kp[i], kd[i] = 10.0, 1.2
        elif "shoulder" in name or "elbow" in name:
            kp[i], kd[i] = 40.0, 1.0
        elif "ankle_pitch" in name:
            kp[i], kd[i] = 50.0, 2.0
        elif "ankle_roll" in name:
            kp[i], kd[i] = 25.0, 2.0
        else:  # hips, knees
            kp[i], kd[i] = 80.0, 4.0
    return kp, kd


KP, KD = _gains()


def arm_pose(left_x: float = 0.0, right_x: float = 0.0) -> np.ndarray:
    """calcArmJoints: the 8 arm angles (MJCF order) for the feet's x in the
    trunk frame (m). The shoulder-roll widening with the hips is left out."""
    return np.array([
        ARM_PITCH_FACTOR * left_x, -SHOULDER_ROLL, 0.0, -ELBOW_YAW + ARM_PITCH_FACTOR * ELBOW_YAW_FACTOR * left_x,
        ARM_PITCH_FACTOR * right_x, SHOULDER_ROLL, 0.0, ELBOW_YAW - ARM_PITCH_FACTOR * ELBOW_YAW_FACTOR * right_x,
    ], dtype=np.float32)


ARMS = slice(2, 10)  # MJCF indices of the arm joints
STAND_POSE = np.zeros(len(JOINTS), np.float32)
STAND_POSE[ARMS] = arm_pose()
STAND_POSE[LEG] = OFFSET


def yaw_of(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotate(v: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def robot_frame(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, float]:
    """B-Human's robot frame, as assumed here: (origin xy, yaw)."""
    left, right = (model.body(b).id for b in FEET)
    return 0.5 * (data.xpos[left, :2] + data.xpos[right, :2]), yaw_of(data.qpos[3:7])


@dataclass
class Ball:
    """What the kick network is told about the ball, in the robot frame."""

    pos: np.ndarray  # m
    vel: np.ndarray  # m/s
    direction: float  # where to kick it (rad, 0 = straight ahead)


def ball_input(model: mujoco.MjModel, data: mujoco.MjData, kick_dir_w: float) -> Ball:
    """The simulated ball (the model's free body after the robot) as the
    kick sees it, to be kicked toward world heading kick_dir_w."""
    origin, yaw = robot_frame(model, data)
    return Ball(rotate(data.qpos[NQ:NQ + 2] - origin, -yaw), rotate(data.qvel[NV:NV + 2], -yaw),
                wrap(kick_dir_w - yaw))


class BHumanK1:
    """B-Human's walking engine around their two networks. step() is one
    20 ms call: it returns the 22 joint targets and the PD gains."""

    def __init__(self, kick: str = "inner", strong: bool = True, target_speed: float | None = None,
                 precise: bool = True, arm_swing: bool = True, walk_model=None, kick_model=None) -> None:
        """kick: "inner" (their current kick) or "soft" (the old one).
        strong: rlKickStrong (target speed = the top of the range); else
        target_speed (m/s, default the top) is clipped to the kick's range.
        precise: False sets the "just hit the ball" flag.
        arm_swing: False holds the arms at their stand pose (booster_deploy's
        port has no forward kinematics for the feet).
        walk_model, kick_model: another walk or kick network with their inputs and outputs
        (bwalk_export.py); the kick keeps the speed range of ``kick``."""
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        session = lambda f: ort.InferenceSession(str(f), opts, providers=["CPUExecutionProvider"])  # noqa: E731
        file, speeds, old = KICK_MODELS[kick]
        self.walk_net, self.kick_net = session(walk_model or WALK_MODEL), session(kick_model or MODELS / file)
        self.arm_swing = arm_swing
        self.strong = strong and not old
        self.imprecise = not old and not precise
        self.target_speed = speeds[1] if self.strong else float(np.clip(target_speed or speeds[1], *speeds))
        self.reset()

    def reset(self, request: np.ndarray | None = None) -> None:
        """request: the joint targets of the motion before (the get-up,
        bhuman_getup.py). The walk then starts as theirs does after another
        motion: from those targets, stepping for LOW_SPEED_STAND_S before it
        may stand, the arms blended over ARM_BLEND_S. None: from rest."""
        self.request = None if request is None else np.asarray(request, np.float32).copy()
        self.history: deque | None = None  # newest first, as their ring buffer
        self.last_target = STAND_POSE.copy()
        self.t_base = 0.0
        self.raw_freq = self.freq = FREQ_BASE  # WalkPhase starts both at the base
        self.walking = False
        # From rest a zero command stands at once.
        self.slow_walk_start = -LOW_SPEED_STAND_S if request is None else 0.0
        self.last_ball_dist = 0.0
        self.old_ball = np.zeros(2)
        self.time = 0.0
        self.kicking = False  # the last call ran the kick network

    # --- inputs -----------------------------------------------------------

    @staticmethod
    def _joints(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[np.ndarray, np.ndarray]:
        lo, hi = model.jnt_range[1:1 + len(JOINTS)].T
        q = np.clip(data.qpos[7:NQ], lo, hi)[LEG].astype(np.float32)
        return q, data.qvel[6:NV][LEG].astype(np.float32)

    def _push(self, model: mujoco.MjModel, data: mujoco.MjData, init: bool) -> None:
        """updateHistoryData: gravity, gyro (0 when init), leg angles and the
        last targets, minus the offsets."""
        q, _ = self._joints(model, data)
        gyro = np.zeros(3, np.float32) if init else data.qvel[3:6].astype(np.float32)
        self.history.appendleft(np.concatenate([
            projected_gravity(data.qpos[3:7].astype(np.float32)), gyro,
            q - OFFSET, self.last_target[LEG] - OFFSET, np.zeros(2, np.float32)]))

    def walk_input(self, model, data, command, walking: bool) -> np.ndarray:
        _, qd = self._joints(model, data)
        phase = 2 * math.pi * self.t_base
        return np.concatenate([
            np.concatenate(list(reversed(self.history))),
            np.asarray(command, np.float32) if walking else np.zeros(3, np.float32),
            [math.cos(phase), math.sin(phase)] if walking else [0.0, 0.0],
            qd * VEL_FACTOR, [self.raw_freq], np.zeros(6),
        ]).astype(np.float32)

    def kick_input(self, model, data, ball: Ball, ball_pos: np.ndarray) -> np.ndarray:
        q, qd = self._joints(model, data)
        phase = 2 * math.pi * self.t_base  # the kick only runs while walking
        vel = ball.vel * min(1.0, BALL_VEL_CLIP / max(np.linalg.norm(ball.vel), 1e-9))
        return np.concatenate([
            projected_gravity(data.qpos[3:7].astype(np.float32)), data.qvel[3:6],
            ball_pos * BALL_FACTOR, [wrap(ball.direction) / math.pi],
            [math.cos(phase), math.sin(phase)],
            q - OFFSET, qd * VEL_FACTOR, self.last_target[LEG] - OFFSET, [self.raw_freq],
            [float(self.strong), 0.0, float(self.imprecise)],
            [vel[0] * BALL_FACTOR, vel[1] * BALL_FACTOR, 0.0],
            [math.sin(ball.direction), math.cos(ball.direction)],
            [self.target_speed * BALL_FACTOR], self.old_ball * BALL_FACTOR,
        ]).astype(np.float32)

    # --- one call ------------------------------------------------------------

    def step(self, model: mujoco.MjModel, data: mujoco.MjData, command=(0.0, 0.0, 0.0),
             ball: Ball | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """One 20 ms call. command: (vx m/s, vy m/s, wz rad/s), used while
        walking without a ball. ball: walk to it and kick it (their
        walkToBallAndKick); command is then ignored. Returns (targets, kp,
        kd), MJCF order."""
        if ball is not None:  # beyond the kick's range: walk to the ball
            d = ball.pos
            command = (float(np.clip(0.8 * d[0], -0.5, 1.0)), float(np.clip(0.8 * d[1], -0.5, 0.5)),
                       float(np.clip(1.5 * math.atan2(d[1], d[0]), -2.0, 2.0)))
        cmd = np.asarray(command, np.float64)
        should_stop = ball is None and not cmd.any()
        if self.history is None:  # a walk phase after something else: fill the history
            # Their last targets start as the joint request before the walk;
            # the measured angles stand in for it (on the robot, after
            # Booster's walk, they are all this port has).
            self.last_target = (data.qpos[7:NQ].astype(np.float32).copy() if self.request is None
                                else self.request.copy())
            self.history = deque(maxlen=HISTORY)
            for _ in range(HISTORY):
                self._push(model, data, init=True)

        slow = all(abs(c) < s for c, s in zip(cmd, SLOW_STEP))
        if self.kicking or not slow:
            self.slow_walk_start = self.time
        walking = not should_stop
        if should_stop and self.time - self.slow_walk_start < LOW_SPEED_STAND_S - 1e-6:
            walking, cmd = True, np.array([1e-6, 0.0, 0.0])  # their Pose2f(0.001 mm, 0)
        if walking and not self.walking:  # from standing: the first step's leg
            self.t_base = 0.5 if cmd[1] < 0 or (cmd[1] == 0 and cmd[2] < 0) else 0.0
        if not walking:
            self.t_base = 0.0

        self._push(model, data, init=False)
        dist = float(np.linalg.norm(ball.pos)) if ball is not None else math.inf
        ball_pos = old_ball = None
        if ball is not None:
            ball_pos = ball.pos * min(1.0, BALL_CLIP / max(dist, 1e-9))
            if np.linalg.norm(ball_pos - self.old_ball) > OLD_BALL_JUMP:
                self.old_ball = ball_pos.copy()
            old_ball = ball_pos
        threshold = POLICY_SWITCH + (HYSTERESIS if self.last_ball_dist < POLICY_SWITCH else -HYSTERESIS)
        self.kicking = ball is not None and walking and dist <= threshold
        if self.kicking:
            self.last_ball_dist = dist - HYSTERESIS
            x = self.kick_input(model, data, ball, ball_pos)
            out = self.kick_net.run(None, {"input": x[None]})[0][0]
        else:
            self.last_ball_dist = dist + HYSTERESIS
            x = self.walk_input(model, data, cmd, walking)
            out = self.walk_net.run(None, {"input": x[None]})[0][0]
        if old_ball is not None:
            self.old_ball = old_ball.copy()
        self.raw_freq = float(np.clip(out[12], -FREQ_CLIP, FREQ_CLIP))
        self.freq = FREQ_BASE + self.raw_freq

        target = STAND_POSE.copy()
        target[LEG] = np.clip(out[:12], -ACTION_CLIP, ACTION_CLIP) + OFFSET
        if self.arm_swing:
            target[ARMS] = arm_pose(*self._feet_x(model, data))
        if self.request is not None:  # their two blends (calcArmJoints, calcJoints), both linear
            ratio = min(self.time / ARM_BLEND_S, 1.0)
            target[ARMS] = self.request[ARMS] + ratio**2 * (target[ARMS] - self.request[ARMS])
        self.last_target = target.copy()
        kp, kd = KP.copy(), KD.copy()
        if not walking:
            ratio = (math.sin(2 * math.pi * self.time / 0.5) + 1) / 2
            stiffness = STAND_ANKLE_STIFFNESS[0] * ratio + STAND_ANKLE_STIFFNESS[1] * (1 - ratio)
            kp[STAND_ANKLE] *= stiffness
            kd[STAND_ANKLE] *= stiffness

        self.walking = walking
        self.t_base = (self.t_base + POLICY_DT * self.freq * walking) % 1.0
        self.time += POLICY_DT
        return target, kp, kd

    @staticmethod
    def _feet_x(model: mujoco.MjModel, data: mujoco.MjData) -> tuple[float, float]:
        trunk = model.jnt_bodyid[0]
        rot = data.xmat[trunk].reshape(3, 3)
        return tuple(float((rot.T @ (data.xpos[model.body(f).id] - data.xpos[trunk]))[0]) for f in FEET)


# --- simulation ---------------------------------------------------------------


def reset_robot(model: mujoco.MjModel, data: mujoco.MjData) -> None:
    """B-Human's stand pose at the origin, the foot boxes' lowest corner on
    the floor, at rest; a ball goes back to its parking spot."""
    mujoco.mj_resetData(model, data)
    data.qpos[:NQ] = np.concatenate([INIT_BASE, STAND_POSE])
    mujoco.mj_forward(model, data)
    lowest = math.inf
    for f in FEET:
        body = model.body(f).id
        for g in np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0)):
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
            world = data.geom_xpos[g] + (corners * model.geom_size[g]) @ data.geom_xmat[g].reshape(3, 3).T
            lowest = min(lowest, world[:, 2].min())
    data.qpos[2] -= lowest - 0.001
    mujoco.mj_forward(model, data)


def pd_step(model: mujoco.MjModel, data: mujoco.MjData, target: np.ndarray, kp: np.ndarray,
            kd: np.ndarray, ankle_linkage: bool = False) -> None:
    """DECIMATION physics steps of joint PD, torques at the MJCF forceranges. With
    ``ankle_linkage`` the ankle torques are then cut to what the real ankle's two drive
    motors give at 80 % (k1_ankle.py)."""
    lo, hi = model.actuator_forcerange[:len(JOINTS)].T
    if ankle_linkage:
        from k1_ankle import limit_torques
    for _ in range(DECIMATION):
        q, qd = data.qpos[7:NQ], data.qvel[6:NV]
        tau = np.clip(kp * (target - q) - kd * qd, lo, hi)
        data.ctrl[:len(JOINTS)] = limit_torques(tau, q) if ankle_linkage else tau
        mujoco.mj_step(model, data)


def down(data: mujoco.MjData) -> bool:
    """kick_table's fall: trunk tilted over 70 deg, or trunk below 0.30 m."""
    return projected_gravity(data.qpos[3:7])[2] > -math.cos(FALL_TILT) or data.qpos[2] < FALL_HEIGHT


def run_kick(model: mujoco.MjModel, data: mujoco.MjData, bh: BHumanK1, vx: float, walk_s: float,
             stop_s: float, ball_offset=(0.5, 0.0), kick_s: float = 6.0, after_s: float = 1.0,
             on_step=None, ankle_linkage: bool = False) -> dict:
    """Walk at vx for walk_s, command 0 for stop_s, then a ball appears at
    ball_offset (robot frame, m) and the robot walks to it and kicks it
    straight ahead (its heading then). The kick ends after_s after the ball
    first moves, or after kick_s without a touch.

    Returns fell, speed_at_kick (m/s), hit (the ball moved > 1 cm),
    time_to_hit (s), ball_speed (peak horizontal, m/s) and dir_error_deg
    (|ball travel vs the kick direction|; nan if it moved under 5 cm). ``ankle_linkage``:
    see pd_step."""
    reset_robot(model, data)
    bh.reset()
    nan = float("nan")
    result = {"fell": False, "speed_at_kick": nan, "hit": False, "time_to_hit": nan, "ball_speed": nan,
              "dir_error_deg": nan}

    def tick(cmd=(0.0, 0.0, 0.0), ball=None) -> bool:
        pd_step(model, data, *bh.step(model, data, cmd, ball), ankle_linkage=ankle_linkage)
        if on_step is not None:
            on_step()
        return down(data)

    for seconds, cmd in ((walk_s, (vx, 0.0, 0.0)), (stop_s, (0.0, 0.0, 0.0))):
        for _ in range(round(seconds / POLICY_DT)):
            if tick(cmd):
                result["fell"] = True
                return result
    result["speed_at_kick"] = float(np.linalg.norm(data.qvel[:2]))
    origin, yaw = robot_frame(model, data)
    start = origin + rotate(np.asarray(ball_offset, float), yaw)
    radius = model.geom_size[-1, 0]  # the ball is the model's last geom (make_sim)
    data.qpos[NQ:NQ + 7] = [*start, radius, 1.0, 0.0, 0.0, 0.0]
    data.qvel[NV:NV + 6] = 0.0
    mujoco.mj_forward(model, data)

    hit_step, peak = None, 0.0
    for i in range(round((kick_s + after_s) / POLICY_DT)):
        if tick(ball=ball_input(model, data, yaw)):
            result["fell"] = True
            break
        if hit_step is None and np.linalg.norm(data.qpos[NQ:NQ + 2] - start) > 0.01:
            hit_step = i
        if hit_step is not None:
            peak = max(peak, float(np.linalg.norm(data.qvel[NV:NV + 2])))
            if (i - hit_step) * POLICY_DT >= after_s:
                break
        elif i * POLICY_DT >= kick_s:
            break
    travel = data.qpos[NQ:NQ + 2] - start
    if hit_step is not None:
        result.update(hit=True, time_to_hit=hit_step * POLICY_DT, ball_speed=peak)
    if np.linalg.norm(travel) > 0.05:
        result["dir_error_deg"] = abs(math.degrees(wrap(math.atan2(travel[1], travel[0]) - yaw)))
    return result


def make_bhuman_sim() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """Our K1 with B-Human's ball, parked."""
    model, data = make_sim(ball=True, ball_size=BALL_SIZE)
    reset_robot(model, data)
    return model, data


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--kick", action="store_true", help="walk, stop, then walk to a ball and kick it")
    p.add_argument("--kick-model", choices=sorted(KICK_MODELS), default="inner")
    p.add_argument("--vx", type=float, default=0.5, help="--kick: walk speed before the stop (m/s)")
    p.add_argument("--walk-s", type=float, default=2.0)
    p.add_argument("--stop-s", type=float, default=1.0)
    p.add_argument("--ball", type=float, nargs=2, default=(0.5, 0.0), help="--kick: ball x y, robot frame (m)")
    p.add_argument("--video", help="write an mp4 here")
    args = p.parse_args()

    model, data = make_bhuman_sim()
    bh = BHumanK1(args.kick_model)
    frames, renderer, cam = [], None, None
    if args.video:
        renderer = mujoco.Renderer(model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 2.2, -15, 135
    count = [0]

    def film() -> None:
        count[0] += 1
        if renderer is not None and count[0] % 2 == 0:  # 25 fps
            cam.lookat[:] = data.qpos[:3]
            renderer.update_scene(data, cam)
            frames.append(renderer.render())

    status = 0
    if args.kick:
        r = run_kick(model, data, bh, args.vx, args.walk_s, args.stop_s, args.ball, on_step=film)
        print(", ".join(f"{k} {v:.2f}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items()))
        status = int(r["fell"])
    else:
        for seconds, cmd, label in SCHEDULE:
            start = data.qpos[:2].copy()
            n = round(seconds / POLICY_DT)
            yaw_rate = []
            for _ in range(n):
                pd_step(model, data, *bh.step(model, data, cmd))
                film()
                yaw_rate.append(data.qvel[5])
                if down(data):
                    print(f"FELL during '{label}'")
                    status = 1
                    break
            if status:
                break
            print(f"{label:9s} cmd={cmd}  avg planar speed={np.linalg.norm(data.qpos[:2] - start) / seconds:.2f} m/s"
                  f"  yaw rate={np.mean(yaw_rate[n // 4:]):+.2f} rad/s  base z={data.qpos[2]:.3f} m")
    if renderer is not None:
        import imageio.v2 as imageio

        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(args.video, frames, fps=25)
        print(f"wrote {args.video}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())
