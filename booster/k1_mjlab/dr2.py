"""Robot domain randomization, level 2 (env_cfg robot_dr_level=2).

Level 1 (env_cfg.add_robot_dr) is what k1_Kick_Blind_Aim_Sim2real.pt trained
with. Level 2 widens it where the robot run of 2026-12-25 showed a gap, and
adds what level 1 did not model:

  sustained push    a horizontal force on the trunk, any heading, magnitude
                    0-PUSH_FORCE_MAX N, held PUSH_DURATION_S, every
                    PUSH_COOLDOWN_S; its maximum ramps from 0 over
                    PUSH_RAMP_ITERATIONS (push_ramp). In plain MuJoCo the
                    kick fell under a steady 5-8 N side pull (the hoist rope,
                    a cable); level 1 had only short velocity pushes
  latency           0-30 ms (level 1: 0-20 ms); the robot's policy period
                    peaked at 63 ms
  PD gains          +-15 % (level 1: +-10 %); the gantry fit hit its bounds
  motor torque      every actuator's torque cap x 0.85-1.0 (battery sag)
  ankle linkage     the drive motors' usable share 0.70-0.85 (level 1: 0.80);
                    the right ankle roll saturated even in the good kick
  encoder bias      +-0.02 rad (level 1: +-0.01)
  trunk COM         +-3 cm on every axis (level 1: +-2, +-2, +-3)
  foot friction     0.4-1.25 (level 1: 0.5-1.2)
  sensor noise      uniform noise on the actor's walk frame (gyro, gravity,
                    joint position and velocity; WALK_FRAME_NOISE), before
                    the history: the real IMU and encoders are noisy

Trunk mass, joint friction and the velocity pushes stay as level 1.
"""

from __future__ import annotations

import math

import torch
from k1_contract import DOF_VEL_SCALE, POLICY_JOINTS
from mjlab.envs.mdp.events import apply_body_impulse
from mjlab.utils.lab_api.math import sample_uniform

from k1_mjlab.ankle_actuator import AnkleLinkageActuator

DELAY_STEPS = (0, 15)  # physics steps of 2 ms: 0-30 ms
KP_SCALE = KD_SCALE = (0.85, 1.15)
EFFORT_SCALE = (0.85, 1.0)
ANKLE_MARGIN = (0.70, 0.85)
ENCODER_BIAS = (-0.02, 0.02)  # rad
TRUNK_COM = {0: (-0.03, 0.03), 1: (-0.03, 0.03), 2: (-0.03, 0.03)}  # m
FOOT_FRICTION = (0.4, 1.25)
PUSH_FORCE_MAX = 8.0  # N
PUSH_DURATION_S = (0.5, 2.0)
PUSH_COOLDOWN_S = (1.0, 3.0)
PUSH_RAMP_ITERATIONS = 500

GYRO_NOISE = 0.1  # rad/s
GRAVITY_NOISE = 0.03
JOINT_POS_NOISE = 0.01  # rad
JOINT_VEL_NOISE = 0.15  # rad/s (the frame holds it x DOF_VEL_SCALE)


def walk_frame_noise() -> list[float]:
    """Half-width of the uniform noise on each of the walk frame's 69 values
    (mdp.booster_frame's order); the command and the last action get none."""
    n = len(POLICY_JOINTS)
    return ([GYRO_NOISE] * 3 + [GRAVITY_NOISE] * 3 + [0.0] * 3 + [JOINT_POS_NOISE] * n
            + [JOINT_VEL_NOISE * DOF_VEL_SCALE] * n + [0.0] * n)


class sustained_push(apply_body_impulse):
    """apply_body_impulse with a horizontal force of uniform heading and a
    magnitude uniform in [0, scale * force_max] (no torque). ``scale`` is set
    by push_ramp. Use with mode="step"."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.scale = 1.0

    def __call__(self, env, env_ids, force_max: float, duration_s, cooldown_s, asset_cfg,
                 **_) -> None:
        del env, env_ids, asset_cfg, cooldown_s
        dt = self._step_dt
        self._time_remaining[self._active] -= dt
        expired = self._active & (self._time_remaining <= 0)
        if expired.any():
            ids = expired.nonzero(as_tuple=False).squeeze(-1)
            zeros = torch.zeros((len(ids), self._num_bodies, 3), device=self._device)
            self._asset.write_external_wrench_to_sim(zeros, zeros, env_ids=ids, body_ids=self._body_ids)
            self._active[ids] = False
            self._time_remaining[ids] = 0.0
            self._interval_time_left[ids] = self._sample_cooldown(len(ids))
        self._interval_time_left -= dt
        eligible = (~self._active) & (self._interval_time_left <= 0)
        if not eligible.any():
            return
        ids = eligible.nonzero(as_tuple=False).squeeze(-1)
        n = len(ids)
        heading = sample_uniform(-math.pi, math.pi, (n,), self._device)
        magnitude = sample_uniform(0.0, self.scale * force_max, (n,), self._device)
        force = torch.zeros((n, self._num_bodies, 3), device=self._device)
        force[..., 0] = (magnitude * torch.cos(heading)).unsqueeze(1)
        force[..., 1] = (magnitude * torch.sin(heading)).unsqueeze(1)
        self._asset.write_external_wrench_to_sim(force, torch.zeros_like(force), env_ids=ids,
                                                 body_ids=self._body_ids)
        lo, hi = duration_s
        self._time_remaining[ids] = torch.rand(n, device=self._device) * (hi - lo) + lo
        self._active[ids] = True
        self._interval_time_left[ids] = self._sample_cooldown(n)


def push_ramp(env, env_ids, event_name: str, ramp_steps: int) -> dict[str, torch.Tensor]:
    """Curriculum: sustained_push's maximum grows linearly from 0 to full over
    ``ramp_steps`` env steps (common_step_counter)."""
    del env_ids
    term = env.event_manager.get_term_cfg(event_name).func
    term.scale = min(1.0, env.common_step_counter / ramp_steps) if ramp_steps > 0 else 1.0
    return {"force_max": torch.tensor(term.scale * PUSH_FORCE_MAX)}


def ankle_margin(env, env_ids, margin_range: tuple[float, float], asset_name: str = "robot") -> None:
    """Redraw the ankle linkage actuator's motor share per env (reset event)."""
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    for actuator in env.scene[asset_name].actuators:
        if isinstance(actuator, AnkleLinkageActuator):
            actuator.margin[env_ids] = sample_uniform(*margin_range, (len(env_ids),), env.device)
