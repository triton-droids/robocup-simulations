"""PPO for walking to the ball and kicking it (chase.py).

Both steps start from the blind-stance policy ($K1_KICK_INIT, default
policies/k1_Kick_Blind_Stance.pt), whose networks get the ball inputs with
zero weights: until those move, it behaves as before to the last digit.

1. ChaseClonePPO (Booster-K1-Chase-Clone). In a play episode that policy has
   no velocity command, so it would stand. The same policy fed with the
   steering rule's command (observation group "teacher") does walk to the
   ball. The actor learns to act like it from the ball inputs, on the states
   it visits itself; the critic learns the returns. No policy gradient.
2. ChasePPO (Booster-K1-Chase). PPO from step 1's networks ($K1_CHASE_INIT,
   required; to go on from a checkpoint of step 2 set $K1_CHASE_ITERATION to
   its iteration, which the hold's fading and the push ramp go by, and
   --env.commands.task.start-level). The first CRITIC_ITERATIONS only fit the
   critic, the actor is kept as it is. ChaseAnchor keeps pulling, by what the step is:
     walking on a command, blind kick,
     standing                           DRIVE_WEIGHT: the old skills stay
     approaching the ball               1, falling to TEACHER_FLOOR over
                                        TEACHER_ITERATIONS
     kicking the ball it sees           KICK_WEIGHT: free to correct
   Only play episodes teach by reward; a drive episode's return is 0 to the
   critic and its advantage 0 to the actor. The old skills need no improving, and their returns, ten times a play
   episode's, made the critic's errors as large as a shot is worth; walking
   and stopping got worse for it (run chase_v3).
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO
from rsl_rl.utils.utils import resolve_optimizer

from k1_mjlab.chase import BALL_DIM, CRITIC_BALL_DIM
from k1_mjlab.kick_train import (
    ANCHOR_COEF,
    POLICIES,
    ActionAnchor,
    _require_blind_setup,
    actor_std_parameters,
)

CHASE_START = POLICIES / "k1_Kick_Blind_Stance.pt"
TEACHER_ITERATIONS = 1000
TEACHER_FLOOR = 0.05
KICK_WEIGHT = 0.1
DRIVE_WEIGHT = 2.0
CRITIC_ITERATIONS = 60  # at the start of step 2: only the critic learns
CRITIC_LR = 1.0e-3


def start_checkpoint() -> str:
    return os.environ.get("K1_KICK_INIT", str(CHASE_START))


def chase_iteration() -> int:
    return int(os.environ.get("K1_CHASE_ITERATION", 0))


def widen(state: dict[str, torch.Tensor], extra: int) -> dict[str, torch.Tensor]:
    """A gated network's state with ``extra`` inputs added at the end of its
    walk part: weights 0, normalizer mean 0 and std 1."""
    loco = state["mlp.0.loco.weight"]
    width = loco.shape[1]
    out = {**state, "mlp.0.loco.weight": torch.cat([loco, loco.new_zeros(len(loco), extra)], dim=1)}
    for name, fill in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
        key = f"obs_normalizer.{name}"
        if key in state:
            old = state[key]
            out[key] = torch.cat([old[:, :width], old.new_full((1, extra), fill), old[:, width:]], dim=1)
    return out


def load_chase(model: torch.nn.Module, checkpoint, name: str) -> None:
    """name: "actor" or "critic". A blind-stance checkpoint is widened."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)[f"{name}_state_dict"]
    if state["mlp.0.loco.weight"].shape != model.state_dict()["mlp.0.loco.weight"].shape:
        state = widen(state, BALL_DIM if name == "actor" else CRITIC_BALL_DIM)
    model.load_state_dict(state)


class ChaseAnchor(ActionAnchor):
    """ActionAnchor towards the start policy fed with the teacher's frames."""

    def __init__(self, actor: torch.nn.Module, coef: float, kick: float, drive: float):
        super().__init__(actor, coef, kick_weight=1.0)
        self.kick, self.drive, self.teacher = kick, drive, 1.0

    def weights(self, obs) -> torch.Tensor:
        kick, active = obs["mode"][:, -1] > 0.5, obs["ball"][:, -1] > 0.5
        weight = torch.full_like(obs["ball"][:, -1], self.drive)
        weight = torch.where(kick & active, self.kick, weight)
        return torch.where(~kick & active, self.teacher, weight)

    def reference_mean(self, obs) -> torch.Tensor:
        seen = {name: obs[name] for name in self.reference.obs_groups}
        seen["actor"] = obs["teacher"]
        # The start policy knows no ball; its weights there are 0 anyway.
        seen["ball"] = torch.zeros_like(obs["ball"])
        return self.reference(seen)

    def compute_loss(self, actor, batch, original_batch_size: int) -> torch.Tensor:
        obs = batch.observations[:original_batch_size]
        with torch.no_grad():
            reference = self.reference_mean(obs)
        mean = actor.output_mean[:original_batch_size]
        return (self.weights(obs) * (mean - reference).square().mean(dim=-1)).mean()


class _ChaseBase(PPO):
    KICK, DRIVE = KICK_WEIGHT, DRIVE_WEIGHT

    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        _require_blind_setup()
        load_chase(self.actor, start_checkpoint(), "actor")
        coef = float(os.environ.get("K1_ANCHOR_COEF", ANCHOR_COEF))
        self.symmetry = ChaseAnchor(self.actor, coef, self.KICK, self.DRIVE)  # copies the actor
        self.load_networks()
        std = {id(p) for p in actor_std_parameters(self.actor)}
        for p in self.actor.parameters():
            p.requires_grad_(id(p) not in std)
        trained = [p for p in self.actor.parameters() if p.requires_grad]
        self.optimizer = resolve_optimizer(kwargs.get("optimizer", "adam"))(
            [*trained, *self.critic.parameters()], lr=self.learning_rate
        )

    def load_networks(self) -> None:
        raise NotImplementedError

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)

    def update(self) -> dict[str, float]:
        losses = super().update()
        losses["anchor"] = losses.pop("symmetry")
        return losses


class ChaseClonePPO(_ChaseBase):
    KICK = DRIVE = 1.0

    def load_networks(self) -> None:
        load_chase(self.critic, start_checkpoint(), "critic")

    def compute_returns(self, obs) -> None:
        super().compute_returns(obs)
        self.storage.advantages.zero_()  # no policy gradient: only the anchor moves the actor


class ChasePPO(_ChaseBase):
    def load_networks(self) -> None:
        path = os.environ.get("K1_CHASE_INIT")
        if not path or not Path(path).is_file():
            raise RuntimeError(f"set K1_CHASE_INIT to Booster-K1-Chase-Clone's checkpoint (got {path!r})")
        load_chase(self.actor, path, "actor")
        load_chase(self.critic, path, "critic")
        self.iteration = chase_iteration()
        self.critic_iterations = CRITIC_ITERATIONS
        self.settings = (self.schedule, self.learning_rate, self.symmetry.mirror_loss_coeff)

    def compute_returns(self, obs) -> None:
        super().compute_returns(obs)
        storage = self.storage
        play = storage.observations["critic_ball"][..., -1:] > 0.5  # chase.critic_ball_obs
        storage.returns = torch.where(play, storage.returns, 0.0)
        if self.critic_iterations > 0:
            storage.advantages.zero_()
            return
        gained = storage.returns - storage.values
        used = gained[play]
        storage.advantages = torch.where(play, (gained - used.mean()) / (used.std() + 1e-8), 0.0)

    def _set(self, schedule: str, learning_rate: float, anchor: float) -> None:
        self.schedule, self.learning_rate, self.symmetry.mirror_loss_coeff = schedule, learning_rate, anchor
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def update(self) -> dict[str, float]:
        if self.critic_iterations > 0:  # neither gradient nor anchor on the actor
            self._set("fixed", CRITIC_LR, 0.0)
            losses = super().update()
            self.critic_iterations -= 1
            if self.critic_iterations == 0:
                self._set(*self.settings)
            return losses
        fade = max(0.0, 1.0 - self.iteration / TEACHER_ITERATIONS)
        self.symmetry.teacher = max(TEACHER_FLOOR, fade)
        self.iteration += 1
        return super().update()
