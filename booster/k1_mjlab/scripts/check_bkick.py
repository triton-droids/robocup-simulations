"""Run a kick policy in the B-Human kick environment and print how it kicks.

The parity check of the port: B-Human's own trained kick
(policies/bhuman/K1_kick_inner.pth), in this environment without noise or
randomization, should kick as it does in kick_benchmark.py.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bkick
    ... --checkpoint logs/rsl_rl/k1_bkick/<run>/model_3000.pt   # one of ours
    ... --noise --dr                                            # training conditions
    ... --plus                                                  # Booster-K1-BKick-Plus conditions
    ... --rolling                                               # Booster-K1-BKick-Rolling conditions
    ... --receive                                               # Booster-K1-BKick-Receive conditions
    ... --dribble                                               # every request a dribble: how it dribbles
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from k1_mjlab.bkick import ROLLING_KICK_SPEED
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
        plus: bool = False, rolling: bool = False, dribble: float = 0.0, receive: bool = False) -> dict:
    from mjlab.envs import ManagerBasedRlEnv

    from k1_mjlab.bkick_cfg import make_bkick_env_cfg

    cfg = make_bkick_env_cfg(final=final, dr=dr, noise=noise, record=True, plus=plus, rolling=rolling,
                             dribble=dribble, receive=receive)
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
    moving = np.array([k["ball_speed_before"] > ROLLING_KICK_SPEED for k in full], dtype=bool)
    seconds = steps * num_envs * env.step_dt
    t = term.dribble_totals
    dribbled = t["steps"] > 0
    result = {
        "checkpoint": str(checkpoint), "envs": num_envs, "steps": steps, "noise": noise, "dr": dr, "plus": plus, "rolling": rolling,
        "falls_per_minute": 60 * falls / seconds,
        "kicks_per_minute": 60 * len(kicks) / seconds,
        "kicks": len(kicks), "kicks_watched_0.4s": len(full),
        "direction_error_deg_median": float(np.median(err)) if len(err) else None,
        "direction_error_deg_mean": float(err.mean()) if len(err) else None,
        "within_10_deg": float((err <= 10).mean()) if len(err) else None,
        "rolling_kicks": int(moving.sum()),
        "rolling_within_10_deg": float((err[moving] <= 10).mean()) if moving.any() else None,
        "rolling_direction_error_deg_median": float(np.median(err[moving])) if moving.any() else None,
        "rolling_ball_speed_before_mean": float(np.mean([k["ball_speed_before"] for k, r in zip(full, moving) if r]))
        if moving.any() else None,
        "still_within_10_deg": float((err[~moving] <= 10).mean()) if (~moving).any() else None,
        "balls_escaped_per_minute": 60 * term.escaped / seconds,
        "strong_speed_mean": float(np.mean([k["speed"] for k in strong])) if strong else None,
        "normal_speed_error_mean": float(np.mean([abs(k["speed"] - k["target_speed"]) for k in normal])) if normal else None,
        "right_foot_share": float(np.mean([k["right_foot"] for k in full])) if full else None,
        "steps_to_kick_median": float(np.median([k["steps"] for k in full])) - 20 if full else None,
        "reward_per_step": reward / steps,
    }
    if receive:
        after = np.array([k["control_touches"] > 0 for k in full], dtype=bool)
        result.update({
            "receive": True,
            "control_touches_per_minute": 60 * term.control_total / seconds,
            "kicks_after_control_touch": int(after.sum()),
            "after_control_touch_within_10_deg": float((err[after] <= 10).mean()) if after.any() else None,
        })
    if dribble > 0:
        # Counted from a ball's first touch to the end of its dribble.
        result.update({
            "dribble": dribble,
            "dribble_seconds": t["steps"] * env.step_dt,
            "dribble_balls": int(t["balls"]),
            "dribble_never_touched": t["untouched"] / t["balls"] if t["balls"] else None,
            "dribble_lost_per_minute": 60 * t["lost"] / (t["steps"] * env.step_dt) if dribbled else None,
            "dribble_ball_within_1.2m": t["near_steps"] / t["steps"] if dribbled else None,
            "dribble_speed_along_request": t["along_speed"] / t["steps"] if dribbled else None,
            "dribble_speed_requested": t["target_speed"] / t["steps"] if dribbled else None,
            "dribble_velocity_error": t["velocity_error"] / t["steps"] if dribbled else None,
            "dribble_velocity_error_smoothed_1s": t["smooth_error"] / t["steps"] if dribbled else None,
            "dribble_touches_per_second": t["touches"] / (t["steps"] * env.step_dt) if dribbled else None,
        })
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", default=str(KICK_CHECKPOINT))
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--steps", type=int, default=1500, help="policy steps (50 per second)")
    p.add_argument("--noise", action="store_true", help="observation noise, ball delay and freeze")
    p.add_argument("--dr", action="store_true", help="robot and ball randomization, pushes")
    p.add_argument("--plus", action="store_true",
                   help="Booster-K1-BKick-Plus conditions (implies --noise --dr): our friction and perception")
    p.add_argument("--rolling", action="store_true",
                   help="Booster-K1-BKick-Rolling conditions (implies --plus): a third of the balls roll in")
    p.add_argument("--receive", action="store_true",
                   help="Booster-K1-BKick-Receive conditions (implies --rolling): a control touch is not the kick")
    p.add_argument("--dribble", nargs="?", const=1.0, type=float, default=0.0, metavar="SHARE",
                   help="dribble requests (implies --receive): every request, or this share (training: 0.6)")
    p.add_argument("--first-stage", action="store_true", help="their first training stage's ball handling")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the result as JSON here")
    args = p.parse_args()
    args.receive = args.receive or args.dribble > 0  # the dribble task's kicks follow the Receive rule
    args.rolling = args.rolling or args.receive
    ours = args.plus or args.rolling
    result = run(args.checkpoint, args.num_envs, args.steps, args.noise or ours, args.dr or ours,
                 not args.first_stage, args.device, args.seed, ours, args.rolling, args.dribble,
                 args.receive)
    for key, value in result.items():
        print(f"{key:36s} {value:.3f}" if isinstance(value, float) else f"{key:36s} {value}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
