"""Training through the switches of the skill chain (task Booster-K1-BKick-Chain).

skill_chain.py runs Booster's walk, then a dribble, then a kick. The ball
skills were trained on requests that come at random; here one network learns
them in the order they are used, so that each request starts where the last
one ends:

  walk -> dribble  HANDOVER_SHARE of the episodes start from states recorded
                   when Booster's walk handed over in skill_chain.py (robot
                   pose and velocities, ball, goal direction, gait phase, last
                   action): the transition state initialization of
                   arXiv 2611.06564 and the forward initialization of Sequential
                   Dexterity (arXiv 2309.00987). skill_chain_train.py
                   --handovers records them.
  dribble -> kick  a dribble ends once the ball has rolled DRIBBLE_DISTANCE,
                   was touched DRIBBLE_TOUCHES times and is within DRIBBLE_CLOSE
                   of the feet. (Without the last two, run chain_v1 learned
                   one hard push: the shortest way to the kick's reward.) The next
                   request is a kick of the same ball at the same target. The
                   return runs through the switch, so the dribble is also paid
                   for leaving a ball that can be kicked (what Sequential
                   Dexterity's backward fine-tuning adds as a reward).

Then a new ball. Rewards, inputs, outputs, noise and randomization are those of
Booster-K1-BKick-Dribble (bkick.py). RANDOM_SHARE of the requests keep its
random directions, so the skills stay general.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch
from bhuman_k1 import FREQ_BASE

from k1_mjlab.bkick import (
    KICK_POSE_X,
    BKickCommand,
    BKickCommandCfg,
    rotate2d,
    wrap,
    yaw_of,
)

if TYPE_CHECKING:
    from mjlab.envs import ManagerBasedRlEnv

HANDOVERS = Path(__file__).resolve().parent.parent / "policies" / "k1_skill_chain_handovers.npz"
HANDOVER_SHARE = 0.7
RANDOM_SHARE = 0.2
DRIBBLE_DISTANCE = (1.5, 4.0)  # m
DRIBBLE_TOUCHES = 3
DRIBBLE_CLOSE = 0.7  # m
BALL_AHEAD = (0.5, 1.3)  # m: a new ball that is not from a recorded handover
BALL_BEARING = math.radians(50.0)
GOAL_ANGLE = math.radians(50.0)  # of the goal direction from the line robot to ball
REREQUEST_SIGMA = 0.25  # rad: a changed request stays near the old direction


@dataclass(kw_only=True)
class ChainCommandCfg(BKickCommandCfg):
    handovers: str = str(HANDOVERS)

    def build(self, env: ManagerBasedRlEnv) -> ChainCommand:
        return ChainCommand(self, env)


class ChainCommand(BKickCommand):
    cfg: ChainCommandCfg

    def __init__(self, cfg: ChainCommandCfg, env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        n, dev = self.num_envs, self.device
        f = np.load(cfg.handovers)
        self.handovers = {k: torch.as_tensor(f[k], dtype=torch.float, device=dev) for k in f.files}
        self.handover = torch.full((n,), -1, dtype=torch.long, device=dev)  # this episode's start, -1: none
        self.free = torch.zeros(n, dtype=torch.bool, device=dev)  # random requests for this ball
        self.new_ball = torch.zeros(n, dtype=torch.bool, device=dev)
        self.switching = False  # in _reset_ball: a new request, not a change of the current one
        self.dribble_start = torch.zeros(n, 2, device=dev)
        self.dribble_distance = torch.zeros(n, device=dev)
        self.touches = torch.zeros(n, dtype=torch.long, device=dev)  # of the dribbled ball

    # --- the order of the requests ------------------------------------------------

    def _draw_dribble(self, env_ids: torch.Tensor) -> torch.Tensor:
        """Dribble, kick, new ball, dribble, ... (cfg: a dribbled ball is
        always kept, a kicked one never)."""
        was = self.dribble[env_ids] & (self.ball_steps[env_ids] > 0) & ~self.env_fresh[env_ids]
        return ~was

    def _reset_ball(self, env_ids: torch.Tensor, keep_old: bool = True) -> None:
        if len(env_ids) == 0:
            return
        # A dribbled ball that got away: not kicked, a new one is dribbled.
        rel = self._free(self.ball)[0][env_ids, :2] - self._free(self.robot)[0][env_ids, :2]
        self.dribble[env_ids[torch.linalg.norm(rel, dim=1) > self.cfg.escape_distance]] = False
        self.switching = True
        super()._reset_ball(env_ids, keep_old)
        self.switching = False

    def _spawn_ball(self, env_ids: torch.Tensor) -> None:
        super()._spawn_ball(env_ids)
        if len(env_ids) == 0:
            return
        n, dev = len(env_ids), self.device
        self.new_ball[env_ids] = True
        self.touches[env_ids] = 0
        self.free[env_ids] = torch.rand(n, device=dev) < RANDOM_SHARE
        self.free[env_ids] &= self.handover[env_ids] < 0
        ids = env_ids[~self.free[env_ids]]
        if len(ids) == 0:
            return
        n = len(ids)
        root = self._free(self.robot)[0][ids]
        yaw = yaw_of(root[:, 3:7])
        distance = torch.empty(n, device=dev).uniform_(*BALL_AHEAD)
        bearing = torch.empty(n, device=dev).uniform_(-BALL_BEARING, BALL_BEARING)
        rel = distance.unsqueeze(1) * torch.stack([torch.cos(bearing), torch.sin(bearing)], dim=1)
        vel = torch.zeros(n, 2, device=dev)
        h = self.handover[ids]
        rel = torch.where((h >= 0).unsqueeze(1), self.handovers["ball_pos"][h.clamp(min=0)], rel)
        vel = torch.where((h >= 0).unsqueeze(1), self.handovers["ball_vel"][h.clamp(min=0)], vel)
        state = torch.zeros(n, 13, device=dev)
        state[:, :2] = root[:, :2] + rotate2d(rel, yaw)
        state[:, 2] = self._env.scene.env_origins[ids, 2] + self.cfg.ball_radius
        state[:, 3] = 1.0
        state[:, 7:9] = rotate2d(vel, yaw)
        self.ball.write_root_state_to_sim(state, ids)
        self.ball_buffer[ids] = state[:, None, :3]
        self.last_ball_vel[ids, :2] = state[:, 7:9]

    def _request(self, env_ids: torch.Tensor, turn: bool = False) -> None:
        if len(env_ids) == 0:
            return
        before = self.global_direction[env_ids].clone()
        super()._request(env_ids, turn)
        n, dev = len(env_ids), self.device
        root, ball = self._free(self.robot)[0][env_ids], self._free(self.ball)[0][env_ids]
        yaw = yaw_of(root[:, 3:7])
        rel = ball[:, :2] - root[:, :2]
        fresh = torch.atan2(rel[:, 1], rel[:, 0]) + torch.empty(n, device=dev).uniform_(-GOAL_ANGLE, GOAL_ANGLE)
        h = self.handover[env_ids]
        fresh = torch.where(h >= 0, yaw + self.handovers["goal"][h.clamp(min=0)], fresh)
        # The kick after a dribble: the same target. Changed on the way: near it.
        same = before if self.switching else before + REREQUEST_SIGMA * torch.randn(n, device=dev)
        direction = wrap(torch.where(self.new_ball[env_ids], fresh, same))
        direction = torch.where(self.free[env_ids], self.global_direction[env_ids], direction)
        unit = torch.stack([torch.cos(direction), torch.sin(direction)], dim=1)
        self.target[env_ids] = ball[:, :2] + self.range[env_ids].unsqueeze(1) * unit
        self.global_direction[env_ids] = direction
        self.direction[env_ids] = wrap(direction - yaw)
        self.kick_pose[env_ids] = ball[:, :2] + KICK_POSE_X * unit
        self.dribble_start[env_ids] = torch.where(self.new_ball[env_ids].unsqueeze(1), ball[:, :2],
                                                  self.dribble_start[env_ids])
        self.dribble_distance[env_ids] = torch.where(
            self.new_ball[env_ids], torch.empty(n, device=dev).uniform_(*DRIBBLE_DISTANCE), self.dribble_distance[env_ids])
        self.new_ball[env_ids] = False

    def _terminations(self, k, min_dis, kicked) -> None:
        """A dribble also ends when it has arrived (module docstring)."""
        rolled = torch.linalg.norm(k["ball_pos"][:, :2] - self.dribble_start, dim=1)
        self.touches += (self.dribble & (self.kicked_counter == 1)).long()
        close = torch.linalg.norm(k["ball_pos"][:, :2] - k["origin"][:, :2], dim=1) < DRIBBLE_CLOSE
        arrived = (self.dribble & (self.touches >= DRIBBLE_TOUCHES) & close
                   & (rolled >= self.dribble_distance))
        self.dribble_end = torch.where(arrived, torch.zeros_like(self.dribble_end), self.dribble_end)
        super()._terminations(k, min_dis, kicked)

    # --- episodes that start where the walk hands over ------------------------------

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n, dev, s = len(env_ids), self.device, self.handovers
        pick = torch.randint(len(s["goal"]), (n,), device=dev)
        self.handover[env_ids] = torch.where(torch.rand(n, device=dev) < HANDOVER_SHARE, pick, -1)
        ids = env_ids[self.handover[env_ids] >= 0]
        if len(ids):
            h = self.handover[ids]
            root = self._free(self.robot)[0][ids].clone()
            yaw = yaw_of(root[:, 3:7])  # keep the place and heading the reset drew
            pose = root.clone()
            pose[:, 2] = self._env.scene.env_origins[ids, 2] + s["height"][h]
            c, si = torch.cos(yaw / 2), torch.sin(yaw / 2)
            w, x, y, z = s["quat"][h].unbind(1)  # yaw * tilt
            pose[:, 3:7] = torch.stack([c * w - si * z, c * x - si * y, c * y + si * x, c * z + si * w], dim=1)
            self.robot.write_root_link_pose_to_sim(pose, ids)
            idx, data = self.robot.data.indexing, self.robot.data.data
            vel = s["root_vel"][h].clone()  # qvel's layout: linear in the world, angular in the body
            vel[:, :2] = rotate2d(vel[:, :2], yaw)
            data.qvel[ids[:, None], idx.free_joint_v_adr[None]] = vel
            self.robot.write_joint_state_to_sim(s["joint_pos"][h], s["joint_vel"][h], env_ids=ids)
        super()._resample_command(env_ids)

    def _update_command(self, env_ids: torch.Tensor | None) -> None:
        fresh = self.env_fresh & (self.handover >= 0)
        if env_ids is not None:
            fresh &= torch.zeros_like(fresh).index_fill_(0, env_ids, True)
        ids = fresh.nonzero().flatten()
        if len(ids):
            h, act = self.handover[ids], self.action
            act.clipped[ids] = act.last_clipped[ids] = self.handovers["action"][h]
            act.freq[ids] = FREQ_BASE + self.handovers["action"][h, 12]
            act.phase[ids] = self.handovers["phase"][h]
        super()._update_command(env_ids)
        self.handover[ids] = -1  # only the first ball comes from the recording


def make_chain_env_cfg(play: bool = False):
    """Booster-K1-BKick-Dribble's environment with ChainCommand."""
    from dataclasses import fields

    from k1_mjlab.bkick_cfg import make_bkick_env_cfg

    cfg = make_bkick_env_cfg(play=play, dribble=True)
    old = cfg.commands["kick"]
    values = {f.name: getattr(old, f.name) for f in fields(old) if f.init}
    values.update(dribble_keep_ball=1.0, keep_old_ball=0.0, strong_probability=0.8,
                  moving_ball_probability=0.2, rolling_ball_probability=0.1)
    cfg.commands["kick"] = ChainCommandCfg(**values)
    return cfg
