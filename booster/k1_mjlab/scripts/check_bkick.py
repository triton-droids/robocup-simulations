"""Run a kick policy in the B-Human kick environment and print how it kicks.

The parity check of the port: B-Human's own trained kick
(policies/bhuman/K1_kick_inner.pth), in this environment without noise or
randomization, should kick as it does in kick_benchmark.py.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bkick
    ... --checkpoint logs/rsl_rl/k1_bkick/<run>/model_3000.pt   # one of ours
    ... --noise --dr                                            # training conditions
    ... --plus                                                  # Booster-K1-BKick-Plus conditions
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from k1_mjlab.bkick_train import KICK_CHECKPOINT


def load_actor(checkpoint) -> torch.nn.Sequential:
    """The actor MLP of a B-Human checkpoint ({"model": ...}) or of an rsl_rl
    run of ours ({"actor_state_dict": ...}), as Linear-ELU layers."""
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if "model" in state:
        weights = {k[len("actor."):]: v for k, v in state["model"].items() if k.startswith("actor.")}
    else:
        weights = {k: v for k, v in state["actor_state_dict"].items() if v.ndim in (1, 2) and "std" not in k}
    names = sorted({k.rsplit(".", 1)[0] for k in weights if k.endswith(".weight")},
                   key=lambda s: [int(p) if p.isdigit() else p for p in s.split(".")])
    layers: list[torch.nn.Module] = []
    for i, name in enumerate(names):
        w, b = weights[f"{name}.weight"], weights[f"{name}.bias"]
        linear = torch.nn.Linear(w.shape[1], w.shape[0])
        linear.weight.data.copy_(w)
        linear.bias.data.copy_(b)
        layers += [linear] if i == len(names) - 1 else [linear, torch.nn.ELU()]
    return torch.nn.Sequential(*layers)


def run(checkpoint, num_envs: int, steps: int, noise: bool, dr: bool, final: bool, device: str, seed: int,
        plus: bool = False) -> dict:
    from mjlab.envs import ManagerBasedRlEnv

    from k1_mjlab.bkick_cfg import make_bkick_env_cfg

    cfg = make_bkick_env_cfg(final=final, dr=dr, noise=noise, record=True, plus=plus)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    actor = load_actor(checkpoint).to(device)
    term = env.command_manager.get_term("kick")
    obs, _ = env.reset()
    episodes = falls = 0
    reward = 0.0
    with torch.inference_mode():
        for _ in range(steps):
            obs, rew, terminated, time_out, _ = env.step(actor(obs["actor"]))
            episodes += int((terminated | time_out).sum())
            falls += int(terminated.sum())
            reward += float(rew.mean())
    env.close()
    kicks = term.kicks
    full = [k for k in kicks if k["full_window"]]
    err = np.array([k["direction_error_deg"] for k in full])
    strong = [k for k in full if k["strong"]]
    normal = [k for k in full if not k["strong"]]
    seconds = steps * num_envs * env.step_dt
    return {
        "checkpoint": str(checkpoint), "envs": num_envs, "steps": steps, "noise": noise, "dr": dr, "plus": plus,
        "falls_per_minute": 60 * falls / seconds,
        "kicks_per_minute": 60 * len(kicks) / seconds,
        "kicks": len(kicks), "kicks_watched_0.4s": len(full),
        "direction_error_deg_median": float(np.median(err)) if len(err) else None,
        "direction_error_deg_mean": float(err.mean()) if len(err) else None,
        "within_10_deg": float((err <= 10).mean()) if len(err) else None,
        "strong_speed_mean": float(np.mean([k["speed"] for k in strong])) if strong else None,
        "normal_speed_error_mean": float(np.mean([abs(k["speed"] - k["target_speed"]) for k in normal])) if normal else None,
        "right_foot_share": float(np.mean([k["right_foot"] for k in full])) if full else None,
        "steps_to_kick_median": float(np.median([k["steps"] for k in full])) - 20 if full else None,
        "reward_per_step": reward / steps,
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", default=str(KICK_CHECKPOINT))
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=1500, help="policy steps (50 per second)")
    p.add_argument("--noise", action="store_true", help="observation noise, ball delay and freeze")
    p.add_argument("--dr", action="store_true", help="robot and ball randomization, pushes")
    p.add_argument("--plus", action="store_true",
                   help="Booster-K1-BKick-Plus conditions (implies --noise --dr): our friction and perception")
    p.add_argument("--first-stage", action="store_true", help="their first training stage's ball handling")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the result as JSON here")
    args = p.parse_args()
    result = run(args.checkpoint, args.num_envs, args.steps, args.noise or args.plus, args.dr or args.plus,
                 not args.first_stage, args.device, args.seed, args.plus)
    for key, value in result.items():
        print(f"{key:28s} {value:.3f}" if isinstance(value, float) else f"{key:28s} {value}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
