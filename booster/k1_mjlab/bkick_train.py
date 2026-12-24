"""PPO for the B-Human kick environment: starts from their published
networks, or from a run of ours ($K1_BKICK_INIT), and keeps the action noise
in their entropy band.

Their checkpoints (policies/bhuman/*.pth, from bhuman/IsaacGymRL
pre-trained/WalkAndKick, Apache-2.0) hold {"model": {actor.N.*, critic.N.*,
logstd}}: actor 59-256-128-128-13, critic 75-256-256-128-1, ELU, one log
standard deviation per action.

Entropy band (their utils/runner.py). Their loss has -0.01 H plus
0.01 (clamp(H, lo, hi) - H)^2, H the policy's entropy. Its gradient in H is
that of a plain entropy bonus with coefficient 0.01 + 0.02 (clamp(H) - H),
which is what BKickPPO sets before every update: above the band the bonus
shrinks and turns into a penalty, below it grows. The policy's standard
deviation does not depend on the state, so H is known from its parameters.
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import torch
from rsl_rl.algorithms import PPO

POLICIES = Path(__file__).resolve().parent.parent / "policies" / "bhuman"
KICK_CHECKPOINT = POLICIES / "K1_kick_inner.pth"
WALK_CHECKPOINT = POLICIES / "K1_walk_start_for_kick.pth"
ENTROPY_COEF = 0.01
# (lo, hi) of the summed entropy of the 13 actions. Their last stage: a
# standard deviation of about 0.068 per action; their first: about 0.11.
ENTROPY_BAND_FINAL = (-16.6, -16.5)
ENTROPY_BAND_FIRST = (-11.0, -10.0)


def _linears(module: torch.nn.Module) -> list[torch.nn.Linear]:
    return [m for m in module.modules() if isinstance(m, torch.nn.Linear)]


def load_bhuman(actor: torch.nn.Module, critic: torch.nn.Module | None, checkpoint) -> None:
    """Copy a B-Human checkpoint into rsl_rl networks of the same sizes."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["model"]
    with torch.no_grad():
        for net, prefix in ((actor, "actor"), (critic, "critic")):
            if net is None:
                continue
            layers = _linears(net)
            keys = sorted({int(k.split(".")[1]) for k in state if k.startswith(prefix + ".")})
            assert len(layers) == len(keys), (prefix, len(layers), keys)
            for layer, i in zip(layers, keys):
                assert layer.weight.shape == state[f"{prefix}.{i}.weight"].shape, (prefix, i, layer.weight.shape)
                layer.weight.copy_(state[f"{prefix}.{i}.weight"])
                layer.bias.copy_(state[f"{prefix}.{i}.bias"])
        actor.distribution.log_std_param.copy_(state["logstd"].flatten())


def load_start(actor: torch.nn.Module, critic: torch.nn.Module | None, checkpoint) -> None:
    """Start training from a checkpoint: B-Human's ({"model": ...}) or one
    saved by a run of ours ({"actor_state_dict": ...}), so that runs chain.
    Networks and action noise only; the optimizer starts fresh either way."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "actor_state_dict" not in state:
        load_bhuman(actor, critic, checkpoint)
        return
    actor.load_state_dict(state["actor_state_dict"])
    if critic is not None:
        critic.load_state_dict(state["critic_state_dict"])


def action_entropy(actor: torch.nn.Module) -> float:
    log_std = actor.distribution.log_std_param
    log_std = log_std.detach()
    return float(log_std.sum() + len(log_std) * 0.5 * math.log(2 * math.pi * math.e))


class BKickPPO(PPO):
    """From $K1_BKICK_INIT (their checkpoint or a model_*.pt of ours);
    default their trained kick, K1_kick_inner.pth."""

    checkpoint = KICK_CHECKPOINT
    entropy_band = ENTROPY_BAND_FINAL
    init_variable = "K1_BKICK_INIT"
    tag = "bkick"

    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        start = os.environ.get(self.init_variable) or self.checkpoint
        load_start(self.actor, self.critic, start)
        print(f"[{self.tag}] training starts from {start}", flush=True)

    def update(self) -> dict[str, float]:
        entropy = action_entropy(self.actor)
        lo, hi = self.entropy_band
        self.entropy_coef = ENTROPY_COEF + 2 * ENTROPY_COEF * (min(max(entropy, lo), hi) - entropy)
        return super().update()

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


class BKickFromWalkPPO(BKickPPO):
    """From their walk prepared for kick training, first-stage entropy band."""

    checkpoint = WALK_CHECKPOINT
    entropy_band = ENTROPY_BAND_FIRST
