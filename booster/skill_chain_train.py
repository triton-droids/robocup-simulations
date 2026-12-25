"""Fit the transition feasibility functions of skill_chain.py.

One per switch: P(the next skill succeeds | the last 10 observations), after
the transition feasibility function of Sequential Dexterity (arXiv 2309.00987,
Sec. 4.2; there a regression of the next skill's return, here of its success).

  collect  runs the chain in match conditions, each switch at a random time
           after it is first allowed. So the data holds states the previous
           skill really ends in, good and bad ones, and not only those a rule
           would pick. Per switch: the features, and did the next skill work?
             dribble  the kick was reached without a fall and without losing
                      the ball, with a real dribble (DRIBBLE_DONE)
             kick     no fall, and the ball left within 10 deg of the goal's centre
  fit      an ensemble of small MLPs per switch, on 80 % of the episodes; the
           AUC is of the other 20 %.

The threshold is a quantile of the held-out scores: with THRESHOLD_QUANTILE q
the chain waits in the worst q of the states and switches in the others.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/skill_chain_train.py --episodes 3000

Seeds: training from 100000, tests from 500000 (skill_chain.py --seed 500000),
development below 10000.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import os
from pathlib import Path

import numpy as np
import skill_chain as S
import torch

TRAIN_SEED = 100_000
HANDOVER_SEED = 200_000
WAIT_S = {S.DRIBBLE: 0.8, S.KICK: 3.0}  # a switch happens up to this long after it is allowed
THRESHOLD_QUANTILE = 0.5
MEMBERS, HIDDEN = 8, 32


def sample(seed: int) -> list[tuple[str, int, np.ndarray, float]]:
    """(next skill, episode, features, success) of one episode's switches."""
    rng = np.random.default_rng([seed, 1])
    chain = S._worker["chain"]
    chain.switch_at = {k: rng.uniform(0.0, w) for k, w in WAIT_S.items()}
    r = S.run_episode(S._worker["model"], S._worker["data"], chain, seed, match=True)
    rows = []
    for i, s in enumerate(chain.switches):
        if s["to"] == S.DRIBBLE:
            after = chain.switches[i + 1]["to"] if i + 1 < len(chain.switches) else None
            ok = after == S.KICK and r["dribbled_m"] >= S.DRIBBLE_DONE[0] and r["dribble_touches"] >= S.DRIBBLE_DONE[1]
        elif s["to"] == S.KICK:
            ok = not r["fell"] and r["kick_error_deg"] is not None and r["kick_error_deg"] <= 10.0
        else:
            continue
        rows.append((s["to"], seed, s["features"], float(ok)))
    return rows


def collect(episodes: int) -> dict[str, np.ndarray]:
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    seeds = range(TRAIN_SEED, TRAIN_SEED + episodes)
    with mp.get_context("spawn").Pool(S.workers(), S._init, (True, S.BLEND_S)) as pool:
        rows = [row for part in pool.imap(sample, seeds, chunksize=5) for row in part]
    out = {}
    for skill in (S.DRIBBLE, S.KICK):
        mine = [r for r in rows if r[0] == skill]
        out[f"{skill}/episode"] = np.array([r[1] for r in mine])
        out[f"{skill}/x"] = np.stack([r[2].reshape(-1) for r in mine])
        out[f"{skill}/y"] = np.array([r[3] for r in mine], np.float32)
    return out


def handover(seed: int) -> dict[str, np.ndarray] | None:
    """The state where Booster's walk has handed over (the blend is done), at
    a random moment after it is allowed: a start for Booster-K1-BKick-Chain
    (k1_mjlab/chain.py). Positions relative to the trunk, in its yaw frame."""
    chain, model, data = (S._worker[k] for k in ("chain", "model", "data"))
    rng = np.random.default_rng([seed, 2])
    chain.switch_at = {S.DRIBBLE: rng.uniform(0.0, WAIT_S[S.DRIBBLE]), S.KICK: 0.0}
    found: dict = {}

    def on_step(chain, goal) -> None:
        if found or chain.skill != S.DRIBBLE or chain.blend > 0:
            return
        q, v = data.qpos.copy(), data.qvel.copy()
        yaw = S.robot_frame(model, data)[1]
        w, x, y, z = q[3:7]
        c, s = np.cos(-yaw / 2), np.sin(-yaw / 2)
        ball = q[S.NQ:S.NQ + 2]
        found.update(
            height=q[2], quat=[c * w - s * z, c * x - s * y, c * y + s * x, c * z + s * w],
            root_vel=[*S.rotate(v[:2], -yaw), *v[2:6]], joint_pos=q[7:S.NQ], joint_vel=v[6:S.NV],
            ball_pos=S.rotate(ball - q[:2], -yaw), ball_vel=S.rotate(v[S.NV:S.NV + 2], -yaw),
            goal=S.wrap(np.arctan2(*(goal - ball)[::-1]) - yaw),
            action=chain.ball_skills.action.copy(), phase=chain.ball_skills.phase)

    S.run_episode(model, data, chain, seed, match=True, max_s=8.0, on_step=on_step)
    return found or None


def record_handovers(episodes: int, out: str) -> None:
    os.environ.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    seeds = range(HANDOVER_SEED, HANDOVER_SEED + episodes)
    with mp.get_context("spawn").Pool(S.workers(), S._init, (True, S.BLEND_S)) as pool:
        rows = [r for r in pool.imap(handover, seeds, chunksize=5) if r]
    np.savez_compressed(out, **{k: np.array([r[k] for r in rows], np.float32) for k in rows[0]})
    print(f"wrote {len(rows)} handovers to {out}")


def auc(score: np.ndarray, y: np.ndarray) -> float:
    """P(a success scores higher than a failure)."""
    good, bad = score[y > 0.5], score[y <= 0.5]
    if not len(good) or not len(bad):
        return float("nan")
    return float(((good[:, None] > bad[None]) + 0.5 * (good[:, None] == bad[None])).mean())


def fit(x: np.ndarray, y: np.ndarray, valid: np.ndarray, seed: int = 0) -> tuple[dict, np.ndarray]:
    """MEMBERS networks, each on its own bootstrap sample, trained at once,
    each stopped at its best held-in loss. Returns (parameters, scores of
    the ``valid`` rows)."""
    torch.manual_seed(seed)
    train = ~valid
    mean, std = x[train].mean(axis=0), x[train].std(axis=0) + 1e-3
    z = torch.as_tensor(np.clip((x - mean) / std, -5.0, 5.0), dtype=torch.float32)
    t = torch.as_tensor(y)
    rows = torch.as_tensor(np.flatnonzero(train))
    n, d = len(rows), z.shape[1]
    # Early stopping looks at each member's rows left out of its bootstrap
    # sample, never at ``valid``.
    weight = torch.stack([torch.bincount(torch.randint(n, (n,)), minlength=n) for _ in range(MEMBERS)]).float()
    left_out = (weight == 0).float()
    p = {"w0": torch.randn(MEMBERS, HIDDEN, d) / d**0.5, "b0": torch.zeros(MEMBERS, HIDDEN),
         "w1": torch.randn(MEMBERS, HIDDEN, HIDDEN) / HIDDEN**0.5, "b1": torch.zeros(MEMBERS, HIDDEN),
         "w2": torch.zeros(MEMBERS, HIDDEN), "b2": torch.full((MEMBERS,), float(np.log(y.mean() / (1.0001 - y.mean()))))}
    for v in p.values():
        v.requires_grad_()
    optimizer = torch.optim.AdamW(p.values(), lr=1e-3, weight_decay=0.1)

    def logits(z: torch.Tensor) -> torch.Tensor:
        h = torch.tanh(torch.einsum("mij,nj->mni", p["w0"], z) + p["b0"][:, None])
        h = torch.tanh(torch.einsum("mij,mnj->mni", p["w1"], h) + p["b1"][:, None])
        return torch.einsum("mj,mnj->mn", p["w2"], h) + p["b2"][:, None]

    best = torch.full((MEMBERS,), float("inf"))
    keep = {k: v.detach().clone() for k, v in p.items()}
    for _ in range(400):
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits(z[rows]), t[rows].expand(MEMBERS, -1), reduction="none")
        with torch.no_grad():
            out = (loss * left_out).sum(dim=1) / left_out.sum(dim=1)
            better = out < best
            best = torch.where(better, out, best)
            for k, v in p.items():
                keep[k][better] = v.detach()[better]
        optimizer.zero_grad()
        ((loss * weight).sum(dim=1) / weight.sum(dim=1)).sum().backward()
        optimizer.step()
    with torch.no_grad():
        for k, v in p.items():
            v.copy_(keep[k])
        score = torch.sigmoid(logits(z)).mean(dim=0).numpy()
    params = {k: v.detach().numpy() for k, v in p.items()}
    return {**params, "mean": mean, "std": std}, score[valid]


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--episodes", type=int, default=3000)
    p.add_argument("--data", default="runs/skill_chain/feasibility_data.npz", help="reused if it exists")
    p.add_argument("--out", default=str(S.FEASIBILITY))
    p.add_argument("--handovers", metavar="NPZ", help="record --episodes handovers for Booster-K1-BKick-Chain, no fit")
    args = p.parse_args()
    if args.handovers:
        record_handovers(args.episodes, args.handovers)
        return 0
    data_file = Path(args.data)
    if data_file.exists():
        data = dict(np.load(data_file))
    else:
        data = collect(args.episodes)
        data_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(data_file, **data)
    out = {}
    for skill in (S.DRIBBLE, S.KICK):
        x, y, episode = (data[f"{skill}/{k}"] for k in ("x", "y", "episode"))
        valid = episode % 5 == 0
        params, score = fit(x, y, valid)
        threshold = float(np.quantile(score, THRESHOLD_QUANTILE))
        above = score >= threshold
        print(f"{skill:8s} {len(y)} switches, {y.mean():.3f} succeed; held out ({valid.sum()}): AUC {auc(score, y[valid]):.3f}, "
              f"threshold {threshold:.3f}: {y[valid][above].mean():.3f} succeed above, {y[valid][~above].mean():.3f} below")
        out.update({f"{skill}/{k}": v.astype(np.float32) for k, v in params.items()})
        out[f"{skill}/threshold"] = np.float32(threshold)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
