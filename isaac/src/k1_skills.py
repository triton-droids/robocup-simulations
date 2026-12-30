"""B-Human slow get-up + BKick dribble/kick controllers for Isaac 3v3.

Provenance / license:
- Get-up: B-Human's RoboCup 2026 K1 get-up network (slow only; the fast
  net pushes off the head, camera risk, excluded as on Yanhao's
  k1-getup branch robot task). Sequencer logic adapted from Yanhao Wu's
  booster/bhuman_getup.py (branch k1-getup, 2026-12-28), which copies
  B-Human's GetUpEngine (bhuman/BHumanCodeRelease 8ab2b6e). Network
  weights converted ONNX -> npz (plain ELU MLP, no onnxruntime needed);
  original ONNX + License.md + UPSTREAM.txt in policies/bhuman/.
  B-Human code is BSD-style with acknowledgment; declare in the TDP.
- Dribble/kick: k1_bkick_dribble_v0.pt (Yanhao, results/bkick-dribble-v0)
  and k1_bkick_plus_v1.pt (Gustavo, codex/bkick-plus-v1-results),
  chained per Clayton Ma's booster/skill_chain.py (branch
  k1-walk-dribble-kick, 2026-12-25): 0.2 s target/gain blending at
  walk<->ball-skill switches, gait phase seeded from the airborne leg.
  Trained on a size-4 ball; Isaac 3v3 uses size-3 (transfer risk noted
  in every report).

Both controllers are pure numpy over measured state (gravity, gyro,
joint pos/vel in MJCF JOINTS order) and return (target, kp, kd) in
MJCF order, like the MuJoCo originals. Isaac gain switching is done by
the caller (Player._write_gains).
"""
from __future__ import annotations

import math
import os

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLICY_DT = 0.02
N = 22
# MJCF joint ranges, JOINTS order (assets/K1/K1_22dof.xml).
JOINT_LO = np.array([-1.012, -0.314, -2.932, -1.642, -1.885, -2.242,
                     -2.932, -0.375, -1.885, -2.242,
                     -2.958, -0.375, -1.012, 0.0, -0.87, -0.345,
                     -2.958, -1.536, -1.012, 0.0, -0.87, -0.345], np.float32)
JOINT_HI = np.array([1.012, 0.794, 1.196, 1.629, 1.885, 2.242,
                     1.196, 1.642, 1.885, 2.242,
                     2.226, 1.536, 1.012, 2.321, 0.345, 0.345,
                     2.226, 0.375, 1.012, 2.321, 0.345, 0.345], np.float32)
LEG = np.arange(10, 22)
LEG_OFFSET = np.array([-0.2, 0.0, 0.0, 0.4, -0.25, 0.0] * 2, np.float32)
OFFSET = np.zeros(N, np.float32)
OFFSET[LEG] = LEG_OFFSET
STAND_ANKLE = np.array([14, 20])
VEL_FACTOR = 0.1
ACTION_CLIP = 3.0


def _bhuman_gains():
    """motorParameters.cfg "regular" (bhuman_k1.py _gains), MJCF order."""
    from k1_contract import JOINTS
    kp, kd = np.zeros(N, np.float32), np.zeros(N, np.float32)
    for i, name in enumerate(JOINTS):
        if "head" in name:
            kp[i], kd[i] = 10.0, 1.2
        elif "shoulder" in name or "elbow" in name:
            kp[i], kd[i] = 40.0, 1.0
        elif "ankle_pitch" in name:
            kp[i], kd[i] = 50.0, 2.0
        elif "ankle_roll" in name:
            kp[i], kd[i] = 25.0, 2.0
        else:
            kp[i], kd[i] = 80.0, 4.0
    return kp, kd


BH_KP, BH_KD = _bhuman_gains()
# B-Human arm pose (shoulder roll +-78 deg, elbow yaw -+30 deg).
STAND_POSE = np.zeros(N, np.float32)
STAND_POSE[2:10] = [0.0, -math.radians(78), 0.0, -math.radians(30),
                    0.0, math.radians(78), 0.0, math.radians(30)]
STAND_POSE[LEG] = LEG_OFFSET


def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


class MlpNumpy:
    """ELU MLP from an rsl_rl checkpoint's actor_state_dict (skill_chain
    Mlp) or from the converted get-up npz."""

    def __init__(self, layers):
        self.layers = layers  # list of (W, b), W [out, in]

    @classmethod
    def from_checkpoint(cls, path):
        import torch
        state = torch.load(path, map_location="cpu",
                           weights_only=False)["actor_state_dict"]
        ids = sorted(int(k.split(".")[1]) for k in state
                     if k.startswith("mlp.") and k.endswith("weight"))
        return cls([(state[f"mlp.{i}.weight"].numpy().astype(np.float32),
                     state[f"mlp.{i}.bias"].numpy().astype(np.float32))
                    for i in ids])

    @classmethod
    def from_npz(cls, path):
        w = np.load(path)
        ids = sorted(int(k.split(".")[0]) for k in w.files
                     if k.endswith(".weight"))
        return cls([(w[f"{i}.weight"].astype(np.float32),
                     w[f"{i}.bias"].astype(np.float32)) for i in ids])

    def __call__(self, x):
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = _elu(x)
        return x


# --- B-Human slow get-up (bhuman_getup.py, slow-only path) ---------------

SPEED = 1.5
MAX_TRIES = 3
LIMP_S = 2.0
EARLIEST_DONE = 0.95
MIN_HIP = 0.43
ANKLE_PITCH_STIFFNESS = 0.5
STEADY_GYRO = math.radians(50.0)
FALLING_TILT = math.radians(45.0)
STUCK_S = 10.0
HIP_Z = -0.077
HIP_TO_NECK_Z = 0.3249
LIMP_KD = np.array([0.0] * 2 + [0.5] * 8 + [1.0] * 12, np.float32)

_FRONT = [(1.0, -40, 40, 70, 130), (2.0, -40, 40, 70, 140),
          (2.5, -40, 40, 70, 120), (3.5, -40, 40, 50, 110),
          (4.0, -30, 30, 20, 70), (4.25, -20, 20, 0, 60),
          (5.25, -20, 20, -30, 45)]
_BACK = [(1.0, -40, 40, -110, -70), (2.5, -40, 40, -110, -70),
         (3.0, -40, 40, -110, -70), (3.5, -40, 40, -150, -90),
         (4.25, -40, 40, -150, -100), (5.0, -30, 30, -120, -50),
         (6.0, -20, 20, -30, 30)]
FRONT, BACK = np.array(_FRONT, float), np.array(_BACK, float)


def _pose(head_pitch, shoulder_roll, left_leg, right_leg):
    q = np.zeros(N)
    q[1], q[3], q[7] = head_pitch, -shoulder_roll, shoulder_roll
    q[[10, 11, 13]], q[[16, 17, 19]] = left_leg, right_leg
    return np.radians(q).astype(np.float32)


PREPARE_FRONT = [(_pose(-20, 40, (-50, 20, 0), (50, -20, 0)), 0.5),
                 (_pose(-20, 83, (-40, 10, 20), (-40, -10, 20)), 0.5)]
PREPARE_BACK = [(_pose(20, 40, (-60, 20, 0), (60, -20, 0)), 0.5),
                (_pose(20, 83, (-40, 10, 20), (40, -10, 20)), 0.5)]
PREPARE = [(_pose(0, 83, (0, 0, 0), (0, 0, 0)), 1.0)]


def tilt_from_gravity(gravity):
    """Trunk rotation without yaw as axis-angle x/y (rad), from the
    body-frame gravity vector. Face down y=+90 deg, face up y=-90."""
    up = -np.asarray(gravity, float)
    side = np.linalg.norm(up[:2])
    if side < 1e-9:
        return np.zeros(2)
    return math.atan2(side, up[2]) / side * np.array([up[1], -up[0]])


class SlowGetUp:
    """Yanhao's BHumanGetUp with fast=False: prepare -> slow net,
    limp 2 s between tries, 3 tries then "help". One step() per
    20 ms call with measured state; returns (target, kp, kd)."""

    def __init__(self, net=None):
        self.net = net or MlpNumpy.from_npz(os.path.join(
            ROOT, "policies/bhuman/K1_getup_weights.npz"))
        self.reset()

    def reset(self):
        self.time = 0.0
        self.state = "start"
        self.tries = 0
        self.front = True
        self.request_target = np.zeros(N, np.float32)
        self.gave_up = []
        self.upright = False
        self.start = 0.0
        self.motion = PREPARE
        self.part = 0
        self.part_from = np.zeros(N, np.float32)

    def _enter(self, state):
        self.state, self.start = state, self.time

    @property
    def phase_time(self):
        return (self.time - self.start) * SPEED

    def _prepare(self, gravity, q):
        self._enter("prepare")
        x, y = np.degrees(tilt_from_gravity(gravity))
        self.motion = PREPARE if abs(x) < 40 else (
            PREPARE_BACK if y < 30 else PREPARE_FRONT)
        self.part = 0
        self.part_from = q.copy()

    def _stand_up(self, gravity):
        self._enter("stand_up")
        self.tries += 1
        self.front = tilt_from_gravity(gravity)[1] > 0
        self.upright = False

    def _give_up_slow(self, gravity):
        table, t = FRONT if self.front else BACK, self.phase_time
        if t <= table[0, 0]:
            return None
        x0, x1, y0, y1 = (np.interp(t, table[:, 0], table[:, k])
                          for k in range(1, 5))
        x, y = np.degrees(tilt_from_gravity(gravity))
        return None if x0 <= x <= x1 and y0 <= y <= y1 else "trunk angle"

    def _is_up(self, gravity, gyro, trunk_z, feet_mid_xy, trunk_xy):
        # Hip/neck height over the soles, approximated from trunk z and
        # tilt (Yanhao: hip = trunk z + R[2,2]*HIP_Z - min sole z; sole
        # z ~0 when standing on the field).
        cos_tilt = float(np.clip(-gravity[2], -1.0, 1.0))
        hip = trunk_z + cos_tilt * HIP_Z
        neck = hip + cos_tilt * HIP_TO_NECK_Z
        high = hip > MIN_HIP and neck > MIN_HIP + HIP_TO_NECK_Z
        table = FRONT if self.front else BACK
        ratio = self.phase_time / table[-1, 0]
        high = ratio >= 1.0 or (ratio >= EARLIEST_DONE and high)
        if self.upright:
            self.upright = bool(np.all(
                np.abs(tilt_from_gravity(gravity)) < FALLING_TILT))
        else:
            # COM-over-feet approximated by trunk xy near feet midpoint.
            balanced = (trunk_z > 0.45 and float(np.linalg.norm(
                np.asarray(trunk_xy) - np.asarray(feet_mid_xy))) < 0.40)
            self.upright = bool(np.all(np.abs(gyro[:2]) <= STEADY_GYRO)
                                and balanced)
        return high and self.upright

    def step(self, gravity, gyro, q, qd, trunk_z, feet_mid_xy, trunk_xy):
        q = np.clip(np.asarray(q, np.float32), JOINT_LO, JOINT_HI)
        if self.state == "start":
            self._prepare(gravity, q)
        if self.state == "stand_up":
            why = self._give_up_slow(gravity)
            if why is None and self.time - self.start > STUCK_S:
                why = "stuck"
            if why:
                self.gave_up.append(why)
                self._enter("limp" if self.tries < MAX_TRIES else "help")
            elif self._is_up(gravity, gyro, trunk_z, feet_mid_xy, trunk_xy):
                self._enter("done")
        elif self.state == "limp" and self.time - self.start >= LIMP_S - 1e-9:
            self._prepare(gravity, q)
        elif (self.state == "prepare"
              and self.time - self.start >= self.motion[self.part][1] - 1e-9):
            self.part_from = self.motion[self.part][0]
            self.part += 1
            self.start = self.time
            if self.part == len(self.motion):
                self._stand_up(gravity)

        if self.state in ("limp", "help"):
            target, kp, kd = q.copy(), np.zeros(N, np.float32), LIMP_KD
        elif self.state == "prepare":
            pose, seconds = self.motion[self.part]
            ratio = min((self.time + POLICY_DT - self.start) / seconds, 1.0)
            target = self.part_from + ratio * (pose - self.part_from)
            kp, kd = BH_KP, BH_KD
        elif self.state == "stand_up":
            table = FRONT if self.front else BACK
            phase = min(self.phase_time / table[-1, 0], 1.0)
            x = np.concatenate([gravity, gyro, [phase], q - OFFSET,
                                np.asarray(qd, np.float32) * VEL_FACTOR,
                                self.request_target - OFFSET]).astype(np.float32)
            out = self.net(x)
            target = np.clip(out, -ACTION_CLIP, ACTION_CLIP) + OFFSET
            kp, kd = BH_KP.copy(), BH_KD.copy()
            kp[STAND_ANKLE] *= ANKLE_PITCH_STIFFNESS
            kd[STAND_ANKLE] *= ANKLE_PITCH_STIFFNESS
        else:  # done: last request stands, walk takes over
            target, kp, kd = self.request_target, BH_KP, BH_KD
        self.request_target = np.asarray(target, np.float32)
        self.time += POLICY_DT
        return self.request_target, kp, kd


# --- BKick dribble/kick (skill_chain BallSkills) --------------------------

BALL_CLIP = 2.0
BALL_FACTOR = 0.1
FREQ_BASE, FREQ_CLIP = 1.5, 0.5
DRIBBLE_SPEED = 0.65
KICK_SPEED = math.sqrt(2 * 0.3 * 20.0)  # strong: their 20 m range
BLEND_S = 0.20


class BallSkills:
    """Dribble + kick nets sharing last action / gait phase / last ball.
    step(skill, state..., ball_pos_r, ball_vel_r, goal_dir_r) with ball
    in the robot frame (between feet, trunk yaw), goal_dir relative to
    robot yaw. Returns (target, BH_KP, BH_KD) in MJCF order."""

    def __init__(self, nets=None, kick_range_m=20.0):
        self.kick_speed = math.sqrt(2 * 0.3 * kick_range_m)
        self.nets = nets or {
            "dribble": MlpNumpy.from_checkpoint(os.path.join(
                ROOT, "policies/k1_bkick_dribble_v0.pt")),
            "kick": MlpNumpy.from_checkpoint(os.path.join(
                ROOT, "policies/k1_bkick_plus_v1.pt")),
        }
        self.action = np.zeros(13, np.float32)
        self.last_ball = None
        self.phase = 0.25

    def start(self, q, left_foot_z, right_foot_z):
        self.action = np.zeros(13, np.float32)
        self.action[:12] = np.clip(q[LEG] - LEG_OFFSET, -2.0, 2.0)
        self.last_ball = None
        # Left foot swings around phase 0.25, right around 0.75.
        self.phase = 0.25 if left_foot_z > right_foot_z else 0.75

    def step(self, skill, gravity, gyro, q, qd, ball_pos_r, ball_vel_r,
             goal_dir_r):
        def clip(v):
            v = np.asarray(v, np.float32)
            return v * min(1.0, BALL_CLIP / max(float(np.linalg.norm(v)), 1e-9))
        pos = clip(ball_pos_r)
        if self.last_ball is None:
            self.last_ball = pos
        dribble = skill == "dribble"
        speed = DRIBBLE_SPEED if dribble else self.kick_speed
        phase = 2 * math.pi * self.phase
        x = np.concatenate([
            gravity, gyro, pos * BALL_FACTOR, [goal_dir_r / math.pi],
            [math.cos(phase), math.sin(phase)],
            q[LEG] - LEG_OFFSET, qd[LEG] * VEL_FACTOR, self.action,
            [float(not dribble), float(dribble), 0.0],
            clip(ball_vel_r) * BALL_FACTOR, [0.0],
            [math.sin(goal_dir_r), math.cos(goal_dir_r)],
            [speed * BALL_FACTOR], self.last_ball * BALL_FACTOR,
        ]).astype(np.float32)
        out = self.nets[skill](x)
        self.last_ball = pos
        self.action = np.clip(out, -2.0, 2.0).astype(np.float32)
        self.action[12] = np.clip(out[12], -FREQ_CLIP, FREQ_CLIP)
        self.phase = (self.phase + POLICY_DT
                      * (FREQ_BASE + float(self.action[12]))) % 1.0
        target = STAND_POSE.copy()
        target[LEG] = np.clip(LEG_OFFSET + self.action[:12],
                              JOINT_LO[LEG], JOINT_HI[LEG])
        return target, BH_KP, BH_KD
