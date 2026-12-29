"""Per-robot walk/kick policy for a multi-K1 MuJoCo scene (draft).

Adapted from booster/k1_walk.py, which assumes one robot at qpos[:NQ].
Differences needed for a game:
  * every qpos/qvel/ctrl access goes through this robot's offsets;
  * the kick does NOT teleport the ball to the strike point — the ball is
    wherever play put it, and the actor sees its true position;
  * the aim input is settable (k1_walk.py hardcodes aim 0), so a strategy
    can aim at a goal corner or a teammate within the trained +-15 deg;
  * stance-gate foot bodies are looked up with this robot's name prefix.

Locomotion is Booster's k1_walk.pt; kicking is a gated k1_mjlab checkpoint
(default k1_kick_aim.pt). Perception is privileged state for now — swap
Game.ball_pos / robot poses for estimates when perception lands.
"""

from __future__ import annotations

import numpy as np
import torch

from k1_contract import (
    ACTION_FILTER, ACTION_SCALE, ARM_FIX_JOINT, ARM_FIX_OFFSET, CHECKPOINT,
    CLIP, DEFAULT_POS, DOF_VEL_SCALE, HISTORY, JOINTS, POLICY_DT,
    POLICY_TO_MJ,
)
from k1_walk import projected_gravity

NQ = 7 + len(JOINTS)
NV = 6 + len(JOINTS)


class RobotPolicy:
    """One K1's walk + gated-kick policy inside a shared MjData."""

    def __init__(self, prefix: str, kick_checkpoint: str,
                 qpos_adr: int, qvel_adr: int, ctrl_adr: int,
                 ball_qpos_adr: int):
        from k1_mjlab.kick import FUTURE_FRAMES, policy_clip
        from k1_mjlab.kick_clip import TRACKED_BODIES, KickClip

        self.prefix = prefix
        self.qpos_adr, self.qvel_adr, self.ctrl_adr = qpos_adr, qvel_adr, ctrl_adr
        self.ball_qpos_adr = ball_qpos_adr
        walk = torch.jit.load(str(CHECKPOINT), map_location="cpu").eval()
        self.actor = walk.actor
        state = torch.load(kick_checkpoint, map_location="cpu",
                           weights_only=False)["actor_state_dict"]
        self.weights = {k: v.float() for k, v in state.items()}
        self.clip = KickClip(policy_clip(kick_checkpoint), JOINTS, [],
                             TRACKED_BODIES, "cpu")
        self.future = FUTURE_FRAMES
        self.policy_ids = torch.as_tensor(POLICY_TO_MJ)
        self.default = torch.as_tensor(DEFAULT_POS, dtype=torch.float32)
        self.aim_rad = 0.0          # set by strategy before request_kick
        self.kick_power = 1.0       # 1.0 shot, <1 softer pass (experimental)
        self.phase = "walk"         # walk | settle | restep | kick
        self.phase_steps = 0
        self.resteps = 0
        self.kicking = False
        self.clip_t = 0
        self.model = None
        self.align_quat = self.align_pos = None
        self.reset_history()

    def reset_history(self) -> None:
        self.history = None
        self.last_action = np.zeros(len(POLICY_TO_MJ), dtype=np.float32)
        self.filtered_target = DEFAULT_POS.copy()

    @property
    def busy(self) -> bool:
        return self.phase != "walk"

    # -- state slices -----------------------------------------------------
    def root_qpos(self, data) -> np.ndarray:
        return data.qpos[self.qpos_adr:self.qpos_adr + 7]

    def joints_qpos(self, data) -> np.ndarray:
        return data.qpos[self.qpos_adr + 7:self.qpos_adr + NQ]

    def joints_qvel(self, data) -> np.ndarray:
        return data.qvel[self.qvel_adr + 6:self.qvel_adr + NV]

    def gravity_z(self, data) -> float:
        return float(projected_gravity(
            self.root_qpos(data)[3:7].astype(np.float32))[2])

    def fallen(self, data) -> bool:
        return self.gravity_z(data) > -0.5

    # -- kick sequence ----------------------------------------------------
    def request_kick(self, model, data, settle: float = 1.0) -> None:
        if self.busy:
            return
        self.model = model
        self.phase, self.phase_steps, self.resteps = "settle", round(settle / POLICY_DT), 0

    def _stance_error(self, data) -> float:
        from k1_mjlab import stance_gate as G

        left, right = (self.model.body(self.prefix + b).id for b in G.FEET)
        return float(G.stance_error(data.xpos[left], data.xpos[right],
                                    self.root_qpos(data)[3:7],
                                    G.clip_stance_dx(self.clip)))

    def _sequence_command(self, data, command):
        from k1_mjlab import stance_gate as G

        stand = (0.0, 0.0, 0.0)
        if self.phase == "settle":
            if self.phase_steps > 0:
                self.phase_steps -= 1
                return stand
            err = self._stance_error(data)
            if abs(err) > G.STANCE_TOL and self.resteps < G.MAX_RESTEPS:
                self.resteps += 1
                self.phase, self.phase_steps = "restep", 0
            else:
                self._start_kick(data)
                return stand
        if self.phase == "restep":
            t = self.phase_steps * POLICY_DT
            self.phase_steps += 1
            if t >= G.RESTEP_TOTAL_S:
                self.phase, self.phase_steps = "settle", 0
                return stand
            return (float(G.restep_vx(t)), 0.0, 0.0)
        if self.phase == "kick":
            return stand
        return command

    def _start_kick(self, data) -> None:
        """Lay the clip onto the robot. The ball stays where play put it."""
        from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

        root = torch.as_tensor(self.root_qpos(data), dtype=torch.float32)[None]
        clip_yaw = yaw_quat(self.clip.body_quat_w[0, 0][None])
        self.align_quat = quat_mul(yaw_quat(root[:, 3:7]), quat_inv(clip_yaw))
        self.align_pos = root[:, :3] - quat_apply(
            self.align_quat, self.clip.body_pos_w[0, 0][None])
        self.align_pos[:, 2] = 0.0
        self.clip_t = 0
        self.kicking = True
        self.phase = "kick"

    def _kick_observation(self, data) -> torch.Tensor:
        from mjlab.utils.lab_api.math import (
            matrix_from_quat, quat_apply_inverse, quat_inv, quat_mul,
        )

        f32 = lambda x: torch.as_tensor(x, dtype=torch.float32)[None]  # noqa: E731
        root_pos = f32(self.root_qpos(data)[:3])
        root_quat = f32(self.root_qpos(data)[3:7])
        ball_pos = f32(data.qpos[self.ball_qpos_adr:self.ball_qpos_adr + 3])
        clip, ids = self.clip, self.policy_ids
        frame = lambda k: clip.frame(torch.tensor([self.clip_t + k]))  # noqa: E731
        ref_joint_pos = [clip.joint_pos[frame(k)][:, ids] - self.default[ids]
                         for k in self.future]
        inv = quat_inv(root_quat)
        ref_ori = [
            matrix_from_quat(quat_mul(inv, quat_mul(
                self.align_quat, clip.body_quat_w[frame(k), 0])))[..., :2].reshape(-1, 6)
            for k in self.future
        ]
        ref_joint_vel = clip.joint_vel[frame(0)][:, ids] * DOF_VEL_SCALE
        ball_pos_b = quat_apply_inverse(root_quat, ball_pos - root_pos)
        # Training obs is aim/45deg (k1_mjlab/kick.py AIM_REF); raw radians
        # fed the policy a 3x-too-large aim (up to 0.79 vs trained 0.33).
        aim = torch.tensor([[self.aim_rad / 0.7853981633974483, 0.0]])
        return torch.cat([*ref_joint_pos, *ref_ori, ref_joint_vel,
                          ball_pos_b, aim], dim=1)

    def _gated_forward(self, walk: torch.Tensor, kick: torch.Tensor) -> torch.Tensor:
        w = self.weights
        h = walk @ w["mlp.0.loco.weight"].T + w["mlp.0.loco.bias"]
        h = h + kick @ w["mlp.0.kick.weight"].T + w["mlp.0.kick_bias"]
        for i in (2, 4, 6):
            h = torch.nn.functional.elu(h) @ w[f"mlp.{i}.weight"].T + w[f"mlp.{i}.bias"]
        return h

    # -- one 50 Hz step ----------------------------------------------------
    def step(self, data, command) -> np.ndarray:
        # Recovery behavior (no trained get-up policy yet; Yanhao's
        # k1-getup is the real one): past ~30 deg tilt, cancel any kick,
        # stop walking, and damp joints toward the default pose instead
        # of letting the walk actor flail. Swap this branch for the
        # get-up skill when it lands.
        gravity = projected_gravity(
            self.root_qpos(data)[3:7].astype(np.float32))
        if gravity[2] > -0.85:
            self.kicking = False
            self.phase = "walk"
            self.last_action *= 0.8
            self.filtered_target += 0.2 * (DEFAULT_POS - self.filtered_target)
            return self.filtered_target.copy()
        command = self._sequence_command(data, command)
        if self.kicking:
            command = (0.0, 0.0, 0.0)
        q = self.joints_qpos(data).astype(np.float32)
        qd = self.joints_qvel(data).astype(np.float32)
        obs = np.concatenate([
            data.qvel[self.qvel_adr + 3:self.qvel_adr + 6].astype(np.float32),
            projected_gravity(self.root_qpos(data)[3:7].astype(np.float32)),
            np.asarray(command, dtype=np.float32),
            (q - DEFAULT_POS)[POLICY_TO_MJ],
            qd[POLICY_TO_MJ] * DOF_VEL_SCALE,
            self.last_action,
        ])
        obs = np.clip(obs, -CLIP, CLIP)
        if self.history is None:
            self.history = np.repeat(obs[None], HISTORY, axis=0)
        else:
            self.history = np.roll(self.history, -1, axis=0)
            self.history[-1] = obs
        history = torch.from_numpy(self.history.reshape(-1))
        with torch.inference_mode():
            if self.kicking:
                action = self._gated_forward(
                    history[None], self._kick_observation(data))[0].numpy()
            else:
                action = self.actor(history).numpy()
        action = np.clip(action, -CLIP, CLIP).astype(np.float32)
        self.last_action = action.copy()
        if self.kicking and self.kick_power < 1.0:
            action = action * self.kick_power
        action_mj = np.zeros(len(JOINTS), dtype=np.float32)
        action_mj[POLICY_TO_MJ] = action
        action_mj[ARM_FIX_JOINT] -= ARM_FIX_OFFSET
        scale_mj = np.zeros(len(JOINTS), dtype=np.float32)
        scale_mj[POLICY_TO_MJ] = ACTION_SCALE
        target = DEFAULT_POS + action_mj * scale_mj
        self.filtered_target += ACTION_FILTER * (target - self.filtered_target)
        if self.kicking:
            self.clip_t += 1
            if self.clip_t >= self.clip.num_frames:
                self.kicking = False
                self.phase = "walk"
        return self.filtered_target.copy()
