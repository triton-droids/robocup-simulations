"""How well does a policy walk to the ball and kick it (chase.py)?

One play episode per env, at the hardest level (the K1's vision), with the
training's randomization unless --dr-level 0. The actor acts
deterministically. --teacher scores the start policy fed with the steering
rule's commands instead: the baseline that step 1 copies. Reported over all
envs: how the episodes ended, the shots, the time to the kick, and the mean
return per reward group.

    K1_BALL_SIZE=3 PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_chase --teacher
    K1_BALL_SIZE=3 PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_chase --checkpoint <model_N.pt>
"""

from __future__ import annotations

import argparse
import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper

import k1_mjlab
from k1_mjlab import chase
from k1_mjlab.chase_train import CHASE_START, load_chase
from k1_mjlab.env_cfg import make_k1_chase_env_cfg
from k1_mjlab.gated import GatedMLPModel
from k1_mjlab.rl_cfg import ACTION_STD, CHASE_OBS_GROUPS, HIDDEN


def make_actor(obs, device: str, checkpoint) -> GatedMLPModel:
    dist = {"class_name": "GaussianDistribution", "init_std": ACTION_STD, "std_type": "scalar"}
    actor = GatedMLPModel(obs, CHASE_OBS_GROUPS, "actor", 20, hidden_dims=HIDDEN, activation="elu",
                          obs_normalization=False, distribution_cfg=dist).to(device)
    load_chase(actor, checkpoint, "actor")
    return actor.eval()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--checkpoint", default=str(CHASE_START))
    parser.add_argument("--teacher", action="store_true")
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--dr-level", type=int, default=2, choices=(0, 1, 2))
    parser.add_argument("--level", type=int, default=len(chase.LEVELS) - 1, help="index into chase.LEVELS")
    parser.add_argument("--distance", type=float, nargs=2, default=chase.BALL_DISTANCE)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    dr = {"robot_dr": args.dr_level > 0, "ball_dr": args.dr_level > 0, "robot_dr_level": max(args.dr_level, 1)}
    cfg = make_k1_chase_env_cfg(**{**k1_mjlab.CHASE_ENV, **dr}, start_level=args.level, raise_level=False,
                                play_probability=1.0)
    cfg.scene.num_envs = args.num_envs
    cfg.seed = args.seed
    cfg.commands["task"].ball_distance = tuple(args.distance)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device))
    obs = env.get_observations()
    actor = make_actor(obs, args.device, args.checkpoint)

    base = env.unwrapped
    task = base.command_manager.get_term("task")
    rm, tm = base.reward_manager, base.termination_manager
    n = args.num_envs
    running = torch.ones(n, dtype=torch.bool)
    ended = [""] * n
    log = {k: torch.zeros(n) for k in ("kicked", "time", "error", "speed", "bumped", "offx", "offy", "scored")}
    returns = torch.zeros(n, len(rm.active_terms))
    while bool(running.any()):
        before = {"kicked": task.kick_started, "time": task.kick_time, "error": task.shot_error,
                  "speed": task.shot_speed, "bumped": task.bumped, "scored": task.touch_steps >= chase.SCORE_STEPS}
        before = {k: v.clone().cpu() for k, v in before.items()}
        if args.teacher:
            obs["actor"] = obs["teacher"]
            obs["ball"] = torch.zeros_like(obs["ball"])
        with torch.no_grad():
            obs, _, dones, extras = env.step(actor(obs))
        returns += rm._step_reward.cpu() * base.step_dt * running.unsqueeze(1)
        for k, v in before.items():
            log[k] = torch.where(running, v.float(), log[k])
        new = running & task.kick_started.cpu() & ~before["kicked"] & ~dones.bool().cpu()
        off = (task.true_ball()[0] - task.nominal).cpu()
        log["offx"] = torch.where(new, off[:, 0], log["offx"])
        log["offy"] = torch.where(new, off[:, 1], log["offy"])
        for i in (running & dones.bool().cpu()).nonzero().squeeze(-1).tolist():
            ended[i] = "+".join(t for t in tm.active_terms if bool(tm.get_term(t)[i]))
        running &= ~dones.bool().cpu()

    kicked, scored = log["kicked"] > 0, log["scored"] > 0
    err = log["error"].abs() * 180 / math.pi
    fell = torch.tensor([bool(e) and not any(x in e for x in (*chase.NOT_FALLS, "handoff", "time_out"))
                         for e in ended])
    share = lambda x: f"{float(x.float().mean()):.0%}"  # noqa: E731
    print(f"{'teacher' if args.teacher else args.checkpoint}, level {args.level}, dr {args.dr_level}, {n} envs")
    print("ended:", {k: ended.count(k) for k in sorted(set(ended))})
    print(f"kicked {share(kicked)}, fell {share(fell)}, bumped {share(log['bumped'])}, shots {share(scored)};"
          f" within 10 deg {share(scored & (err < 10))}, 20 deg {share(scored & (err < 20))} of all")
    if bool(scored.any()):
        signed = log["error"][scored] * 180 / math.pi
        print(f"shot error median {err[scored].median():.1f} deg, mean {signed.mean():+.1f}; speed"
              f" {log['speed'][scored].mean():.2f} m/s; start to kick {log['time'][kicked].median():.1f} s median,"
              f" {torch.quantile(log['time'][kicked], 0.9):.1f} s p90")
        x, y = log["offx"][kicked], log["offy"][kicked]
        print(f"ball at the kick's start, off its spot: ahead {x.mean():+.3f} +- {x.std():.3f},"
              f" left {y.mean():+.3f} +- {y.std():.3f} m")
    bumped = log["bumped"] > 0
    for name, group in (("bumped the ball first", bumped & kicked), ("did not", ~bumped & kicked)):
        if bool(group.any()):
            far = torch.hypot(log["offx"], log["offy"])[group]
            print(f"kicks that {name}: {int(group.sum())}, shots {share(scored[group])}, within 10 deg"
                  f" {share((scored & (err < 10))[group])}, ball off its spot {far.median():.3f} m median,"
                  f" {torch.quantile(far, 0.9):.3f} p90")
    print("mean return:", f"{returns.sum(1).mean():.2f} =")
    for i, name in sorted(enumerate(rm.active_terms), key=lambda t: -returns[:, t[0]].mean().abs()):
        if abs(float(returns[:, i].mean())) >= 0.02:
            print(f"  {name:32s} {returns[:, i].mean():+.2f}")


if __name__ == "__main__":
    main()
