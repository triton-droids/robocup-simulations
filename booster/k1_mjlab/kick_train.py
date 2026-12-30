"""PPO for the gated kick: first warm the critic, then train the kick.

Both start from Booster's k1_walk.pt in the gated actor (gated.py): its walk
part holds Booster's weights, its kick part is 0, so at the start the robot
in kick mode does what Booster does with a zero velocity command: it stands.

1. KickCriticWarmupPPO (task Booster-K1-Kick-Critic). The actor is frozen,
   the critic is trained alone, as for critic_v1. Its walk part starts from
   critic_v1, its kick part from 0. Why first: PPO's first actor updates
   follow the critic's advantages; a critic that knows nothing about kick
   mode would push the kick weights in random directions. A frozen actor
   makes these updates pure value regression, so they cannot hurt anything.
2. KickPPO (task Booster-K1-Kick). Loads the warmed critic
   (KICK_CRITIC_CHECKPOINT, or $K1_KICK_CRITIC) and trains:
     - the actor's kick parameters only (first layer, kick part), so walk
       mode is Booster's policy by construction (the user's choice; the
       paper trains everything, but our walk reward does not pin the gait,
       see research notes, drift_v1);
     - the action std (shared by both modes; it only sets the training
       noise, the deployed policy uses the mean);
     - the whole critic.

Then walk, stop, kick (tasks Booster-K1-Kick-Walk-Critic, Booster-K1-Kick-Walk):
the same two steps, starting from kick_v1 (KICK_V1_CHECKPOINT, or
$K1_KICK_INIT): its actor (the kick learned from standing) and its critic.
3. KickWalkCriticWarmupPPO: kick_v1's actor frozen, its critic re-warmed on
   the new episodes (they now begin with a walk and a stop).
4. KickWalkPPO: as KickPPO, from kick_v1's actor and the re-warmed critic
   ($K1_KICK_CRITIC; default kick_v1's critic), but with the action std
   fixed (KICK_WALK_STD, or $K1_KICK_STD), not trained. Why: the std is
   shared by both modes, and most steps of these episodes are walk mode,
   where the actor's mean is frozen and the std is the only trainable thing
   left. There the entropy bonus pushes the std up and nothing pulls it
   back: in run kick_walk_v1 it went 0.19 -> 0.42 in 500 iterations, and
   falls and failed kicks rose with it.

Aim (paper Stage 3, task Booster-K1-Kick-Aim):
5. KickAimPPO: as KickPPO (kick parameters and std trained, whole critic),
   from a Stage 2 policy's actor and critic ($K1_KICK_INIT; default
   policies/k1_kick.pt, the swing15 clip), on that policy's clip, with the shooting
   rewards ramping up (env_cfg shooting_ramp_steps). No critic warm-up: the
   critic already knows the tracking returns, and the ramp starts the
   shooting ones at 0, so it can follow them as they grow.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch
from k1_contract import KICK_POLICY
from rsl_rl.algorithms import PPO
from rsl_rl.utils.utils import resolve_optimizer

from k1_mjlab.critic_only import CriticOnlyPPO, load_booster_actor, load_critic

POLICIES = Path(__file__).resolve().parent.parent / "policies"
KICK_CRITIC_CHECKPOINT = POLICIES / "k1_kick_critic_warm.pt"
KICK_V1_CHECKPOINT = POLICIES / "k1_kick_v1.pt"
KICK_WALK_STD = 0.2  # about kick_v1's final std (0.19)
KICK_CHECKPOINT = KICK_POLICY  # the current kick (swing15 clip)


def kick_init_checkpoint() -> str:
    return os.environ.get("K1_KICK_INIT", str(KICK_V1_CHECKPOINT))


def load_gated_actor(actor: torch.nn.Module, checkpoint) -> None:
    """A gated actor saved by a kick run (strict: same network)."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["actor_state_dict"]
    actor.load_state_dict(state)


class KickCriticWarmupPPO(CriticOnlyPPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)  # Booster actor, frozen
        load_critic(self.critic)  # critic_v1 into the walk part

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


def actor_std_parameters(actor: torch.nn.Module) -> list[torch.nn.Parameter]:
    dist = actor.distribution
    return [p for name, p in dist.named_parameters() if "std" in name]


class KickPPO(PPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        self.load_start()
        trained = self.trained_actor_parameters()
        ids = {id(p) for p in trained}
        for p in self.actor.parameters():
            p.requires_grad_(id(p) in ids)
        self.optimizer = resolve_optimizer(kwargs.get("optimizer", "adam"))(
            [*trained, *self.critic.parameters()], lr=self.learning_rate
        )

    def trained_actor_parameters(self) -> list[torch.nn.Parameter]:
        return [*self.actor.kick_parameters(), *actor_std_parameters(self.actor)]

    def load_start(self) -> None:
        load_booster_actor(self.actor)
        load_critic(self.critic, os.environ.get("K1_KICK_CRITIC", KICK_CRITIC_CHECKPOINT))

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


class KickWalkCriticWarmupPPO(CriticOnlyPPO):
    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)  # actor frozen
        load_gated_actor(self.actor, kick_init_checkpoint())
        load_critic(self.critic, kick_init_checkpoint())

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


class KickWalkPPO(KickPPO):
    def load_start(self) -> None:
        load_gated_actor(self.actor, kick_init_checkpoint())
        load_critic(self.critic, os.environ.get("K1_KICK_CRITIC", kick_init_checkpoint()))
        std = float(os.environ.get("K1_KICK_STD", KICK_WALK_STD))
        with torch.no_grad():
            for p in actor_std_parameters(self.actor):
                p.fill_(std)

    def trained_actor_parameters(self) -> list[torch.nn.Parameter]:
        return list(self.actor.kick_parameters())  # the std stays fixed


def aim_start_checkpoint() -> str:
    """Where Booster-K1-Kick-Aim starts: $K1_KICK_INIT, else k1_kick.pt."""
    return os.environ.get("K1_KICK_INIT", str(KICK_CHECKPOINT))


class KickAimPPO(KickPPO):
    def load_start(self) -> None:
        start = aim_start_checkpoint()
        load_gated_actor(self.actor, start)
        load_critic(self.critic, start)


MATCH_CHECKPOINT = Path(KICK_POLICY).parent / "k1_kick_aim.pt"


def match_start_checkpoint() -> str:
    """Where Booster-K1-Kick-Match starts: $K1_KICK_INIT, else k1_kick_aim.pt."""
    return os.environ.get("K1_KICK_INIT", str(MATCH_CHECKPOINT))


class KickMatchPPO(KickPPO):
    def load_start(self) -> None:
        start = match_start_checkpoint()
        load_gated_actor(self.actor, start)
        load_critic(self.critic, start)


# Blind kick from scratch (Booster-K1-Kick-Blind-Critic, -Blind, -Blind-Aim):
# only k1_walk.pt and critic_v1 are reused; no earlier kick policy. Each step
# names its start explicitly, so a missing variable cannot fall back to an old
# kick, and the ball must be the league's (K1_BALL_SIZE=3).
BLIND_BALL_SIZE = 3


def _require_blind_setup(var: str | None = None) -> str | None:
    from k1_mjlab.ball import BALL_SIZE

    if BALL_SIZE != BLIND_BALL_SIZE:
        raise RuntimeError(f"the blind kick trains on a size {BLIND_BALL_SIZE} ball: "
                           f"set K1_BALL_SIZE={BLIND_BALL_SIZE} (got {BALL_SIZE})")
    if var is None:
        return None
    path = os.environ.get(var)
    if not path or not Path(path).is_file():
        raise RuntimeError(f"set {var} to the previous blind-kick step's checkpoint (got {path!r})")
    return path


class KickBlindCriticWarmupPPO(KickCriticWarmupPPO):
    def __init__(self, actor, critic, storage, **kwargs):
        _require_blind_setup()
        super().__init__(actor, critic, storage, **kwargs)


class KickBlindPPO(KickPPO):
    def load_start(self) -> None:
        critic = _require_blind_setup("K1_KICK_CRITIC")
        load_booster_actor(self.actor)  # walk part = k1_walk.pt, kick part zero
        load_critic(self.critic, critic)


class KickBlindAimPPO(KickPPO):
    def load_start(self) -> None:
        start = _require_blind_setup("K1_KICK_INIT")
        load_gated_actor(self.actor, start)
        load_critic(self.critic, start)


# Stop into the default stance (Booster-K1-Kick-Blind-Stance-Critic,
# -Blind-Stance; stop_stance.py): the walk itself learns to step back into the
# default stance whenever it stops, so the kick needs no stance gate and every
# kick ends ready for the next. That changes the walk, so here, unlike every
# kick step before, the whole actor trains (the hidden layers are shared by
# both modes: the walk cannot change alone). drift_v1 (research notes 2)
# showed our walk reward does not pin Booster's gait, so an anchor holds it:
# a behaviour-cloning loss towards the start actor's mean action (ActionAnchor),
# on walking steps (command not 0) and kick steps in full, and not at all while
# the walk is asked to stand: there the stop-stance rewards decide. Kick steps
# at 0.1 (run stance_v1) lost the aim within 250 iterations (aim slope 0.79 ->
# 0.41, suc@0.5 43 -> 32 %): walk steps are most of the batch and move the
# shared layers, so the kick needs the same hold as the walk. The action std stays the start's (the
# kick_walk_v1 lesson: in walk steps the entropy bonus only pushes it up).
STANCE_START = POLICIES / "k1_Kick_Blind_Aim_Sim2real.pt"
ANCHOR_COEF = 2.0  # $K1_ANCHOR_COEF
ANCHOR_KICK_WEIGHT = 1.0


def stance_start_checkpoint() -> str:
    """$K1_KICK_INIT, else the deployed blind kick (STANCE_START)."""
    return os.environ.get("K1_KICK_INIT", str(STANCE_START))


def walk_command_columns() -> slice:
    """Where the newest frame's velocity command sits in the actor's walk
    group (HISTORY frames of 69, oldest first; mdp.booster_frame's order:
    gyro 3, gravity 3, command 3, ...)."""
    from k1_contract import HISTORY

    start = (HISTORY - 1) * 69 + 6
    return slice(start, start + 3)


class ActionAnchor:
    """A behaviour-cloning loss towards a frozen copy of the start actor,
    plugged into rsl_rl PPO's symmetry hook (PPO.update adds
    ``mirror_loss_coeff * compute_loss(...)`` to its loss and logs it as
    "symmetry"; KickStancePPO.update renames it "anchor").

    Per sample: mean over the 20 actions of (mean - reference mean)^2, in
    action units (0.25 rad each), weighted 1 for walk steps with a command,
    kick_weight for kick steps, 0 for walk steps asked to stand."""

    use_mirror_loss = True

    def __init__(self, actor: torch.nn.Module, coef: float, kick_weight: float):
        import copy

        self.reference = copy.deepcopy(actor).eval()
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.mirror_loss_coeff = coef
        self.kick_weight = kick_weight
        self.command = walk_command_columns()

    def augment_batch(self, batch, original_batch_size: int) -> None:
        del batch, original_batch_size

    def weights(self, obs) -> torch.Tensor:
        kick = obs["mode"][:, -1] > 0.5
        moving = obs["actor"][:, self.command].abs().amax(dim=-1) > 0.0
        one = torch.ones_like(kick, dtype=torch.float)
        return torch.where(kick, self.kick_weight * one, torch.where(moving, one, 0.0 * one))

    def compute_loss(self, actor, batch, original_batch_size: int) -> torch.Tensor:
        obs = batch.observations[:original_batch_size]
        with torch.no_grad():
            reference = self.reference(obs)
        mean = actor.output_mean[:original_batch_size]  # PPO.update's forward on this batch
        return (self.weights(obs) * (mean - reference).square().mean(dim=-1)).mean()


class KickStanceCriticWarmupPPO(CriticOnlyPPO):
    """Step 1: the start actor frozen (k1_walk.pt in walk mode, the blind
    kick in kick mode), a critic warmed on the stop-stance episodes: its walk
    part from critic_v1, its kick part from 0, as the blind kick's own
    warm-up. Not the start checkpoint's critic: it only ever saw kicks from
    the reset stand, and on kicks that begin right after a walk it
    extrapolates to values of -10^4 (plain MuJoCo, 2026-12-26; critic_v1's
    walk part with a zero kick part stays within +-50), which blew the
    value loss up to 10^5 on the first try."""

    def __init__(self, actor, critic, storage, **kwargs):
        _require_blind_setup()
        super().__init__(actor, critic, storage, **kwargs)  # actor frozen
        load_gated_actor(self.actor, stance_start_checkpoint())
        load_critic(self.critic)  # critic_v1 into the walk part, kick part 0

    @staticmethod
    def construct_algorithm(obs, env, cfg, device):
        return PPO.construct_algorithm(obs, env, cfg, device)


class KickStancePPO(KickPPO):
    """Step 2: the whole actor but the std, the anchor, step 1's critic
    ($K1_KICK_CRITIC, required)."""

    def __init__(self, actor, critic, storage, **kwargs):
        super().__init__(actor, critic, storage, **kwargs)
        coef = float(os.environ.get("K1_ANCHOR_COEF", ANCHOR_COEF))
        self.symmetry = ActionAnchor(self.actor, coef, ANCHOR_KICK_WEIGHT)

    def load_start(self) -> None:
        critic = _require_blind_setup("K1_KICK_CRITIC")
        load_gated_actor(self.actor, stance_start_checkpoint())
        load_critic(self.critic, critic)

    def trained_actor_parameters(self) -> list[torch.nn.Parameter]:
        std = {id(p) for p in actor_std_parameters(self.actor)}
        return [p for p in self.actor.parameters() if id(p) not in std]

    def update(self) -> dict[str, float]:
        losses = super().update()
        if "symmetry" in losses:
            losses["anchor"] = losses.pop("symmetry")
        return losses
