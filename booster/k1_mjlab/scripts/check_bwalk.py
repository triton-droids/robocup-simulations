"""Run a walk policy in the B-Human walk environment at fixed commands and
print how it follows them.

The parity check of the port: B-Human's own trained walk
(policies/bhuman/K1_walk.pth), in this environment without noise or
randomization, should follow its commands without falling.

    PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bwalk
    ... --checkpoint logs/rsl_rl/k1_bwalk/<run>/model_2999.pt   # one of ours
    ... --noise --dr                                            # training conditions, with pushes
    ... --plus                                                  # Booster-K1-BWalk-Plus conditions
    ... --rough                                                 # on rough ground (k1_mjlab/rough.py)

Each command is held by an equal share of the robots for the whole run; a
robot that falls starts again with the same command. Sideways and turning
commands alternate sign between robots. Measured from 2 s after each start.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from k1_mjlab.bwalk_train import WALK_CHECKPOINT
from k1_mjlab.scripts.check_bkick import load_actor

# name: (vx m/s, vy m/s, wz rad/s)
COMMANDS = {
    "stand": (0.0, 0.0, 0.0),
    "forward_0.5": (0.5, 0.0, 0.0),
    "forward_1.0": (1.0, 0.0, 0.0),
    "forward_1.5": (1.5, 0.0, 0.0),
    "forward_2.0": (2.0, 0.0, 0.0),
    "back_0.5": (-0.5, 0.0, 0.0),
    "back_1.0": (-1.0, 0.0, 0.0),
    "side_0.5": (0.0, 0.5, 0.0),
    "side_1.0": (0.0, 1.0, 0.0),
    "turn_1.0": (0.0, 0.0, 1.0),
    "turn_1.5": (0.0, 0.0, 1.5),
    "curve": (0.6, 0.2, 0.5),
}
SETTLE_STEPS = 100


def run(checkpoint, num_envs: int, steps: int, noise: bool, dr: bool, device: str, seed: int,
        plus: bool = False, rough: bool = False) -> dict:
    from mjlab.envs import ManagerBasedRlEnv

    from k1_mjlab.bwalk_cfg import make_bwalk_env_cfg

    cfg = make_bwalk_env_cfg(dr=dr, noise=noise, plus=plus, rough=rough)
    cfg.scene.num_envs = num_envs
    cfg.seed = seed
    env = ManagerBasedRlEnv(cfg, device=device)
    actor = load_actor(checkpoint).to(device)
    term = env.command_manager.get_term("walk")
    names = list(COMMANDS)
    which = torch.arange(num_envs, device=device) % len(names)
    command = torch.tensor([COMMANDS[n] for n in names], device=device)[which]
    flip = (torch.arange(num_envs, device=device) // len(names)) % 2 == 1
    command[flip, 1:] *= -1.0
    obs, _ = env.reset()
    term.set_command(command)

    count = torch.zeros(num_envs, device=device)
    velocity = torch.zeros(num_envs, 3, device=device)
    error = torch.zeros(num_envs, 3, device=device)
    falls = torch.zeros(num_envs, device=device)
    reward = 0.0
    with torch.inference_mode():
        for _ in range(steps):
            obs, rew, terminated, _, _ = env.step(actor(obs["actor"]))
            falls += terminated.float()
            reward += float(rew.mean())
            data = term.robot.data
            now = torch.cat([data.root_link_lin_vel_b[:, :2], term._free()[1][:, 5:6]], dim=1)
            measured = (env.episode_length_buf > SETTLE_STEPS).float()
            count += measured
            velocity += now * measured.unsqueeze(1)
            error += (term.commands - torch.cat([term.filtered_lin_vel[:, :2], term.filtered_ang_vel[:, 2:3]],
                                                dim=1)).abs() * measured.unsqueeze(1)
    step_dt = env.step_dt
    env.close()

    velocity[flip, 1:] *= -1.0  # back to the command's sign
    minutes = steps * step_dt / 60.0
    result: dict = {"checkpoint": str(checkpoint), "envs": num_envs, "steps": steps, "noise": noise, "dr": dr,
                    "plus": plus, "rough": rough, "falls_per_minute": float(falls.sum()) / (minutes * num_envs),
                    "reward_per_step": reward / steps}
    walking = which != names.index("stand")
    total = count[walking].sum().clamp(min=1.0)
    result["velocity_error_x"] = float(error[walking, 0].sum() / total)
    result["velocity_error_y"] = float(error[walking, 1].sum() / total)
    result["velocity_error_yaw"] = float(error[walking, 2].sum() / total)
    for i, name in enumerate(names):
        mine = which == i
        n = count[mine].sum().clamp(min=1.0)
        mean = velocity[mine].sum(dim=0) / n
        result[name] = {"command": list(COMMANDS[name]), "velocity": [round(float(v), 3) for v in mean],
                        "falls_per_minute": float(falls[mine].sum()) / (minutes * max(int(mine.sum()), 1))}
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--checkpoint", default=str(WALK_CHECKPOINT))
    p.add_argument("--num-envs", type=int, default=48)
    p.add_argument("--steps", type=int, default=1500, help="policy steps (50 per second)")
    p.add_argument("--noise", action="store_true", help="observation noise")
    p.add_argument("--dr", action="store_true", help="robot randomization and pushes")
    p.add_argument("--plus", action="store_true", help="Booster-K1-BWalk-Plus conditions (noise, dr, our friction)")
    p.add_argument("--rough", action="store_true", help="rough ground, as in B-Human's training")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", help="write the result as JSON here")
    args = p.parse_args()
    result = run(args.checkpoint, args.num_envs, args.steps, args.noise or args.plus, args.dr or args.plus,
                 args.device, args.seed, args.plus, args.rough)
    for key, value in result.items():
        if isinstance(value, dict):
            print(f"{key:20s} asked {value['command']}  got {value['velocity']}  "
                  f"falls/min {value['falls_per_minute']:.2f}")
        else:
            print(f"{key:20s} {value:.3f}" if isinstance(value, float) else f"{key:20s} {value}")
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
