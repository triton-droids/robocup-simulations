"""Stop into the default stance: walk-mode rewards for a robot asked to stand.

Why: Booster's walk, told to stop, leaves the feet wherever the gait caught
them (up to about 0.15 m staggered). The kick trains from the default stance
(the walk's reset pose), so a deployed kick needed a stance gate: measure
the feet, re-step if they are off. After a kick the feet also stay where the
kick left them (0.106 m off on the robot, 2026-12-25). Both go away if the
walk itself steps back into the default stance whenever it stops: then every
`k` starts from the stance the kick trained on, and after every kick the walk
that takes over (velocity command 0) brings the feet back for the next one.

So these terms reward the walk, in loco mode and only while its velocity
command is 0 (``TaskModeCommand.stop_steps`` counts those steps), for:

  stop_stance    3.0  exp(-(e_dx^2 + e_w^2) / 0.04^2), from the first step of
                      the stop: the feet's front/back offset and their width
                      against the default stance (stance_gate.DEFAULT_*)
  stop_still     1.0  after SETTLE_S of the stop: exp(-(|v_xy|^2 / 0.1^2 +
                      w_z^2 / 0.3^2)) with both feet on the ground, so the
                      correcting steps end and the robot stands calmly
  stop_settled   2.0  after SETTLE_S: 1 while the stance is within
                      SETTLED_TOL on both axes, both feet down and the trunk
                      slower than 0.1 m/s ("stood well")

Weights against the walk's own terms (mjlab velocity, env_cfg): a still robot
earns about 6 per second from them (velocity tracking 2 + 2, upright 1, pose
1, survival 0.25). These add up to 6 per second when stood well. A robot
standing 0.1 m off loses about 5 per second (stance and settled), i.e. about
10 over a 2 s stop, while a correcting step costs a fraction of that (velocity
tracking with sigma 0.5 m/s barely notices a 0.2 m/s step). Stepping is worth
it; standing in place stepping forever is not (stop_still). The first run
(stance_v1) had 2 / 1 / 1: the robot learned the stance within 250
iterations, then traded it for a staggered stance that holds the sustained
pushes better (stood well after a kick 0.65 -> 0.17 by iteration 1300).

Every function returns 0 for envs that are moving or kicking; env_cfg gates
them to loco mode as well (gating.py).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from k1_mjlab import stance_gate

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

    from k1_mjlab.kick import TaskModeCommand

SETTLE_S = 1.0  # s into a stop before stop_still and stop_settled count
SETTLED_TOL = 0.03  # m, front/back and width
STANCE_STD = 0.04  # m
STILL_LIN_STD = 0.1  # m/s
STILL_ANG_STD = 0.3  # rad/s
SETTLED_MAX_SPEED = 0.1  # m/s
FEET_SENSOR = "feet_ground_contact"

# name: (weight, params)
STOP_TERMS = {
    "stance": (3.0, {"std": STANCE_STD}),
    "still": (1.0, {}),
    "settled": (2.0, {}),
}


def _task(env: ManagerBasedRlEnv, command_name: str) -> TaskModeCommand:
    return env.command_manager.get_term(command_name)


def stance_errors(env: ManagerBasedRlEnv, command_name: str = "task") -> tuple[torch.Tensor, torch.Tensor]:
    """(front/back, width) of the feet minus the default stance's, m."""
    task = _task(env, command_name)
    robot = env.scene[task.cfg.robot_name].data
    pos = robot.body_link_pos_w
    left, right = pos[:, task.feet_ids[0]], pos[:, task.feet_ids[1]]
    yaw = stance_gate.yaw_of(robot.root_link_quat_w)
    dx = stance_gate.stance_dx(left, right, yaw) - stance_gate.DEFAULT_STANCE_DX
    width = stance_gate.stance_width(left, right, yaw) - stance_gate.DEFAULT_STANCE_WIDTH
    return dx, width


def both_feet_down(env: ManagerBasedRlEnv) -> torch.Tensor:
    found = env.scene[FEET_SENSOR].data.found
    return (found.reshape(found.shape[0], -1) > 0).all(dim=1)


def _settled_steps(env: ManagerBasedRlEnv) -> int:
    return round(SETTLE_S / env.step_dt)


def stop_stance(env: ManagerBasedRlEnv, std: float = STANCE_STD, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    dx, width = stance_errors(env, command_name)
    value = torch.exp(-(dx.square() + width.square()) / std**2)
    return value * (task.stop_steps > 0).float()


def stop_still(env: ManagerBasedRlEnv, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    robot = env.scene[task.cfg.robot_name].data
    lin = robot.root_link_lin_vel_w[:, :2].square().sum(-1) / STILL_LIN_STD**2
    ang = robot.root_link_ang_vel_w[:, 2].square() / STILL_ANG_STD**2
    value = torch.exp(-(lin + ang)) * both_feet_down(env).float()
    return value * (task.stop_steps >= _settled_steps(env)).float()


def settled(env: ManagerBasedRlEnv, command_name: str = "task") -> torch.Tensor:
    """Bool per env: stance within SETTLED_TOL, both feet down, trunk slow."""
    task = _task(env, command_name)
    robot = env.scene[task.cfg.robot_name].data
    dx, width = stance_errors(env, command_name)
    slow = robot.root_link_lin_vel_w[:, :2].norm(dim=-1) < SETTLED_MAX_SPEED
    return (dx.abs() < SETTLED_TOL) & (width.abs() < SETTLED_TOL) & both_feet_down(env) & slow


def stop_settled(env: ManagerBasedRlEnv, command_name: str = "task") -> torch.Tensor:
    task = _task(env, command_name)
    on = task.stop_steps >= _settled_steps(env)
    return (settled(env, command_name) & on).float()


STOP_FUNCS = {"stance": stop_stance, "still": stop_still, "settled": stop_settled}


class stop_stance_metrics:
    """Curriculum term that changes nothing: logs, over the episodes ending
    now that kicked (their last state is SETTLE_S or more after the kick's
    handoff, standing), the stance errors and the share stood well. These
    are the numbers the deployed robot cares about: is it ready for the next
    kick. Steps where no such episode ends repeat the last values (a NaN
    would spoil the logged means)."""

    def __init__(self, cfg, env: ManagerBasedRlEnv):
        del cfg
        zero = torch.tensor(0.0, device=env.device)
        self.last = {"dx_abs": zero, "width_abs": zero, "settled": zero}

    def __call__(self, env: ManagerBasedRlEnv, env_ids, command_name: str = "task") -> dict[str, torch.Tensor]:
        task = _task(env, command_name)
        ids = torch.arange(env.num_envs, device=env.device)[env_ids]
        after = ids[task.handoff_steps[ids] >= _settled_steps(env)]
        if len(after) > 0:
            dx, width = stance_errors(env, command_name)
            self.last = {
                "dx_abs": dx[after].abs().mean(),
                "width_abs": width[after].abs().mean(),
                "settled": settled(env, command_name)[after].float().mean(),
            }
        return self.last

    def reset(self, env_ids=None) -> None:
        pass
