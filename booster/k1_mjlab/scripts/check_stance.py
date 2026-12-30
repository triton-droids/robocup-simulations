"""Does the robot stop into the default stance, before and after a kick?

One walk, stop, kick episode per env, as Booster-K1-Kick-Blind-Stance trains
them: walk --walk-s seconds at the walk's random commands, stop (command 0)
--stop-s seconds, kick blind, then stand --after-s seconds with the command
held at 0. The actor acts deterministically. Reported over all envs:

  fell before / in kick / after   where an episode ended in a fall
  stance at kick    abs(front/back) and abs(width) offset of the feet from
                    the default stance (stop_stance.py) when the kick began,
                    mean and 90th percentile, and the share within 0.03 m
                    and within 0.07 m (the old stance gate's tolerance)
  stance at end     the same, --after-s seconds after the kick's handoff,
                    and the share stood well (stop_stance.settled)
  ball              share touched, mean peak ball speed (m/s)

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_stance \
        --checkpoint policies/k1_Kick_Blind_Aim_Sim2real.pt --dr-level 2
"""

from __future__ import annotations

import argparse

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import k1_mjlab
from k1_mjlab import stop_stance
from k1_mjlab.env_cfg import make_k1_kick_env_cfg
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.kick_train import STANCE_START
from k1_mjlab.rl_cfg import ACTION_STD, HIDDEN, KICK_OBS_GROUPS


def _row(name: str, dx: torch.Tensor, width: torch.Tensor) -> str:
    off = torch.maximum(dx.abs(), width.abs())
    if len(off) == 0:
        return f"{name:16s} n/a"
    q = lambda x: float(torch.quantile(x, 0.9))  # noqa: E731
    return (f"{name:16s} dx {dx.abs().mean():.3f} (p90 {q(dx.abs()):.3f})  width {width.abs().mean():.3f}"
            f" (p90 {q(width.abs()):.3f}) m;  within 0.03 m {float((off < 0.03).float().mean()):.0%},"
            f" within 0.07 m {float((off < 0.07).float().mean()):.0%}  (n={len(off)})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default=str(STANCE_START))
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--dr-level", type=int, default=2, choices=(0, 1, 2),
                        help="robot and ball randomization: 0 none, 1 or 2 (dr2.py)")
    parser.add_argument("--walk-s", type=float, nargs=2, default=(1.0, 4.0))
    parser.add_argument("--stop-s", type=float, nargs=2, default=(1.5, 1.5))
    parser.add_argument("--after-s", type=float, default=2.5)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    env_args = {**k1_mjlab.BLIND_STANCE_ENV, "handoff_window_s": args.after_s,
                "walk_before_kick_s": tuple(args.walk_s), "stop_before_kick_s": tuple(args.stop_s),
                "robot_dr": args.dr_level > 0, "ball_dr": args.dr_level > 0,
                "robot_dr_level": max(args.dr_level, 1)}
    cfg = make_k1_kick_env_cfg(**env_args)
    cfg.scene.num_envs = args.num_envs
    cfg.episode_length_s = 1e6  # one episode per env, ended by the handoff time-out
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    obs = env.get_observations()
    dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
    actor = GatedMLPModel(obs, KICK_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                          obs_normalization=False, distribution_cfg=dist).to(args.device)
    state = torch.load(args.checkpoint, map_location=args.device, weights_only=False)
    actor.load_state_dict(state["actor_state_dict"])
    actor.eval()

    base = env.unwrapped
    task = base.command_manager.get_term("task")
    ball = base.scene["ball"]
    n, dev = args.num_envs, args.device
    nan = lambda: torch.full((n,), float("nan"), device=dev)  # noqa: E731
    running = torch.ones(n, dtype=torch.bool, device=dev)
    outcome = torch.zeros(n, dtype=torch.long, device=dev)  # 0 ok, 1 fell before, 2 in kick, 3 after
    kick_dx, kick_w, end_dx, end_w = nan(), nan(), nan(), nan()
    end_settled = torch.zeros(n, dtype=torch.bool, device=dev)
    touched = torch.zeros(n, dtype=torch.bool, device=dev)
    peak = torch.zeros(n, device=dev)
    while bool(running.any()):
        dx, width = stop_stance.stance_errors(base)
        settled = stop_stance.settled(base)
        started, kicking = task.kick_started.clone(), task.is_kick.clone()
        with torch.no_grad():
            actions = actor(obs)
        obs, _, dones, extras = env.step(actions)
        # A kick starts in the command update at the end of a step: the feet
        # as they stand after it.
        new = running & ~dones.bool() & task.kick_started & ~started
        dx_now, width_now = stop_stance.stance_errors(base)
        kick_dx = torch.where(new, dx_now, kick_dx)
        kick_w = torch.where(new, width_now, kick_w)
        speed = ball.data.root_link_lin_vel_w[:, :2].norm(dim=-1)
        peak = torch.where(running & started, torch.maximum(peak, speed), peak)
        touched |= running & ~dones.bool() & task.ball_touched
        done = running & dones.bool()
        timeout = extras["time_outs"].bool()
        ok = done & timeout & started
        end_dx = torch.where(ok, dx, end_dx)
        end_w = torch.where(ok, width, end_w)
        end_settled |= ok & settled
        fell = done & ~ok
        outcome = torch.where(fell & ~started, 1, outcome)
        outcome = torch.where(fell & started & kicking, 2, outcome)
        outcome = torch.where(fell & started & ~kicking, 3, outcome)
        running &= ~done

    ok = outcome == 0
    kicked = ~torch.isnan(kick_dx)
    print(f"checkpoint {args.checkpoint}, dr level {args.dr_level}, {n} envs, stop {args.stop_s} s")
    print(f"fell before {float((outcome == 1).float().mean()):.1%}, in kick {float((outcome == 2).float().mean()):.1%},"
          f" after {float((outcome == 3).float().mean()):.1%}")
    print(_row("stance at kick", kick_dx[kicked], kick_w[kicked]))
    print(_row("stance at end", end_dx[ok], end_w[ok]))
    print(f"stood well at end {float(end_settled[ok].float().mean()):.0%};  ball touched"
          f" {float(touched[kicked].float().mean()):.0%}, peak speed {float(peak[kicked & touched].mean()):.2f} m/s")


if __name__ == "__main__":
    main()
