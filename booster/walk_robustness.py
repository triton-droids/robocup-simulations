"""Walk robustness sweep in plain MuJoCo: Booster's k1_walk.pt against
B-Human's K1_walk.onnx (bhuman_k1.py), under the same seeded perturbations.

Each run: stand 1 s, then vx 0.5 for 3 s, vx 1.0 for 3 s, vy 0.3 for 2 s,
turn (0.3, 0, 1.0) for 3 s, stop 2 s. A fall is a trunk tilt over 70 deg
or a trunk below 0.30 m (kick_table's criteria). Reported per condition and
policy: the share of runs that never fell, and the mean |forward speed -
commanded vx| over the two vx phases (their last 2 s each, runs still up).

Both policies run in the same PD loop here, so the perturbations act the
same way on both. Each keeps its own gains and torque limits: Booster's
k1_contract KP/KD clipped at EFFORT_LIMIT, B-Human's per-call kp/kd clipped
at the MJCF forceranges. Conditions (ranges drawn per run, the same draws
for both policies):

  nominal       no perturbation
  latency_10ms  targets reach the PD loop 5 physics steps late
  latency_20ms  targets reach the PD loop one policy step (10 physics steps) late
  friction      every geom's sliding friction scaled by U(0.4, 1.0)
  trunk_mass    U(0, 2) kg added to the trunk (inertia unchanged)
  gains         kp and kd each scaled by U(0.8, 1.2), per joint
  pushes        every U(2, 3) s, 0.1 s of U(40, 80) N on the trunk, random
                horizontal direction
  encoder_bias  a constant U(-0.03, 0.03) rad bias per joint in the angles
                the policy sees
  imu_noise     gyro noise N(0, 0.05) rad/s per step, and the orientation
                the policy sees tilted by U(0, 2) deg about a random
                horizontal axis
  combined      latency_20ms + friction + trunk_mass + gains + pushes
  pushes_hard   as pushes, U(100, 160) N (stress: to separate the two)
  friction_low  sliding friction scaled by U(0.2, 0.4) (stress)

    PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python booster/walk_robustness.py \\
        --runs 50 --workers 4 --out runs/walk_robustness

A walk of ours (bwalk_export.py's .onnx) joins as the policy "ours", run by the same
B-Human engine: set K1_WALK_ONNX to its path and add --policies bhuman ours.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import numpy as np

POLICIES = ("booster", "bhuman", "ours")
LABELS = {"booster": "Booster", "bhuman": "B-Human", "ours": "Ours"}
CONDITIONS = ("nominal", "latency_10ms", "latency_20ms", "friction", "trunk_mass", "gains", "pushes",
              "encoder_bias", "imu_noise", "combined", "pushes_hard", "friction_low")
COMBINED = ("latency_20ms", "friction", "trunk_mass", "gains", "pushes")
STAND_S = 1.0
SCHEDULE = [  # (seconds, command, label)
    (3.0, (0.5, 0.0, 0.0), "vx 0.5"),
    (3.0, (1.0, 0.0, 0.0), "vx 1.0"),
    (2.0, (0.0, 0.3, 0.0), "vy 0.3"),
    (3.0, (0.3, 0.0, 1.0), "turn"),
    (2.0, (0.0, 0.0, 0.0), "stop"),
]
TRACK_SKIP_S = 1.0  # the first second of a vx phase is not scored

_W = {}  # per worker: policy -> (model, data, policy object, originals)


def _setup(name: str):
    if name in _W:
        return _W[name]
    import torch

    torch.set_num_threads(1)
    import k1_walk as K

    model, data = K.make_sim()
    if name == "booster":
        policy = K.K1WalkPolicy()
    else:
        import bhuman_k1 as B

        policy = B.BHumanK1(walk_model=os.environ["K1_WALK_ONNX"] if name == "ours" else None)
    orig = {"friction": model.geom_friction.copy(), "mass": model.body_mass.copy()}
    _W[name] = (model, data, policy, orig)
    return _W[name]


def _draw(condition: str, seed: int, nj: int) -> dict:
    """The perturbation of one run (the same for both policies)."""
    rng = np.random.default_rng([CONDITIONS.index(condition), seed])
    parts = COMBINED if condition == "combined" else (condition,)
    p = {"delay": 0, "friction": 1.0, "mass": 0.0, "kp": np.ones(nj), "kd": np.ones(nj), "push": False,
         "bias": np.zeros(nj), "gyro_std": 0.0, "tilt": None, "rng_seed": int(rng.integers(1 << 31))}
    for part in parts:
        if part == "latency_10ms":
            p["delay"] = 5
        elif part == "latency_20ms":
            p["delay"] = 10
        elif part == "friction":
            p["friction"] = float(rng.uniform(0.4, 1.0))
        elif part == "trunk_mass":
            p["mass"] = float(rng.uniform(0.0, 2.0))
        elif part == "gains":
            p["kp"], p["kd"] = rng.uniform(0.8, 1.2, nj), rng.uniform(0.8, 1.2, nj)
        elif part == "pushes":
            p["push"] = (40.0, 80.0)
        elif part == "pushes_hard":
            p["push"] = (100.0, 160.0)
        elif part == "friction_low":
            p["friction"] = float(rng.uniform(0.2, 0.4))
        elif part == "encoder_bias":
            p["bias"] = rng.uniform(-0.03, 0.03, nj)
        elif part == "imu_noise":
            p["gyro_std"] = 0.05
            axis = rng.uniform(0, 2 * math.pi)
            angle = math.radians(rng.uniform(0.0, 2.0))
            p["tilt"] = np.array([math.cos(angle / 2), math.sin(angle / 2) * math.cos(axis),
                                  math.sin(angle / 2) * math.sin(axis), 0.0])
    return p


def run(job: tuple[str, str, int]) -> dict:
    name, condition, seed = job
    import mujoco

    import k1_walk as K
    from k1_contract import DECIMATION, EFFORT_LIMIT, JOINTS, KD, KP, POLICY_DT

    model, data, policy, orig = _setup(name)
    nj = len(JOINTS)
    p = _draw(condition, seed, nj)
    rng = np.random.default_rng(p["rng_seed"])
    model.geom_friction[:] = orig["friction"]
    model.geom_friction[:, 0] *= p["friction"]
    model.body_mass[:] = orig["mass"]
    trunk = int(model.jnt_bodyid[0])
    model.body_mass[trunk] += p["mass"]

    if name == "booster":
        K.reset_robot(model, data)
        policy.reset()
        lo, hi = -EFFORT_LIMIT, EFFORT_LIMIT
    else:
        import bhuman_k1 as B

        B.reset_robot(model, data)
        policy.reset()
        lo, hi = model.actuator_forcerange[:nj].T
    data.xfrc_applied[:] = 0.0

    def act(cmd):
        """The policy's targets and gains, from what it is shown."""
        q_true = data.qpos[3:NQ].copy()
        w_true = data.qvel[3:6].copy()
        data.qpos[7:NQ] += p["bias"]
        if p["tilt"] is not None:
            quat = np.empty(4)
            mujoco.mju_mulQuat(quat, data.qpos[3:7], p["tilt"])
            data.qpos[3:7] = quat
        if p["gyro_std"] > 0:
            data.qvel[3:6] += rng.normal(0.0, p["gyro_std"], 3)
        if name == "booster":
            target, kp, kd = policy.step(data, cmd), KP, KD
        else:
            target, kp, kd = policy.step(model, data, cmd)
        data.qpos[3:NQ] = q_true
        data.qvel[3:6] = w_true
        return np.asarray(target, np.float64), kp * p["kp"], kd * p["kd"]

    NQ, NV = K.NQ, K.NV
    tilt_limit = -math.cos(math.radians(70.0))

    def down() -> bool:
        return K.projected_gravity(data.qpos[3:7].astype(np.float32))[2] > tilt_limit or data.qpos[2] < 0.30

    prev = None
    t = 0.0
    next_push = rng.uniform(2.0, 3.0) if p["push"] else math.inf
    push_end, push_force = -1.0, np.zeros(2)
    phases = [(STAND_S, (0.0, 0.0, 0.0), "stand"), *SCHEDULE]
    errors = {}
    for seconds, cmd, label in phases:
        speeds = []
        n = round(seconds / POLICY_DT)
        for i in range(n):
            if t >= next_push:
                ang = rng.uniform(0, 2 * math.pi)
                push_force = rng.uniform(*p["push"]) * np.array([math.cos(ang), math.sin(ang)])
                push_end, next_push = t + 0.1, t + rng.uniform(2.0, 3.0)
            data.xfrc_applied[trunk, :2] = push_force if t < push_end - 1e-9 else 0.0
            new = act(cmd)
            if prev is None:
                prev = new
            for k in range(DECIMATION):
                target, kp, kd = new if k >= p["delay"] else prev
                q, qd = data.qpos[7:NQ], data.qvel[6:NV]
                data.ctrl[:nj] = np.clip(kp * (target - q) - kd * qd, lo, hi)
                mujoco.mj_step(model, data)
            prev = new
            t += POLICY_DT
            if down():
                return {"policy": name, "condition": condition, "seed": seed, "survived": False,
                        "fell_in": label, "fell_at": round(t, 2), "vx_error": errors}
            if label.startswith("vx") and i * POLICY_DT >= TRACK_SKIP_S:
                w, x, y, z = data.qpos[3:7]
                yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
                v = data.qvel[:2]
                speeds.append(math.cos(yaw) * v[0] + math.sin(yaw) * v[1])
        if speeds:
            errors[label] = abs(float(np.mean(speeds)) - cmd[0])
    return {"policy": name, "condition": condition, "seed": seed, "survived": True, "fell_in": None,
            "fell_at": None, "vx_error": errors}


def summarize(results: list[dict], conditions) -> dict:
    table = {}
    for c in conditions:
        for name in POLICIES:
            rs = [r for r in results if r["condition"] == c and r["policy"] == name]
            if not rs:
                continue
            errs = [np.mean(list(r["vx_error"].values())) for r in rs if len(r["vx_error"]) == 2]
            falls = {}
            for r in rs:
                if r["fell_in"]:
                    falls[r["fell_in"]] = falls.get(r["fell_in"], 0) + 1
            table.setdefault(c, {})[name] = {
                "runs": len(rs), "survived": sum(r["survived"] for r in rs) / len(rs),
                "vx_error": float(np.mean(errs)) if errs else float("nan"), "falls_by_phase": falls}
    return table


def render(table: dict, runs: int) -> str:
    names = [n for n in POLICIES if any(n in row for row in table.values())]
    lines = [f"Walk robustness, plain MuJoCo, {runs} runs per cell (same perturbation draws for all)", "",
             "| Condition | " + " | ".join(f"{LABELS[n]} survived | {LABELS[n]} vx err (m/s)" for n in names) + " |",
             "|---" * (1 + 2 * len(names)) + "|"]
    for c, row in table.items():
        cells = []
        for name in names:
            r = row.get(name)
            cells += ["-", "-"] if r is None else [f"{100 * r['survived']:.0f}%", f"{r['vx_error']:.3f}"]
        lines.append(f"| {c} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("Falls by phase: " + "; ".join(
        f"{c}/{n}: {r['falls_by_phase']}" for c, row in table.items() for n, r in row.items()
        if r["falls_by_phase"]))
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--runs", type=int, default=50, help="runs per condition and policy")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--policies", nargs="+", default=list(POLICIES[:2]), choices=POLICIES)
    ap.add_argument("--out", default="runs/walk_robustness")
    args = ap.parse_args()

    jobs = [(name, c, s) for c in args.conditions for name in args.policies for s in range(args.runs)]
    start = time.time()
    with mp.get_context("spawn").Pool(args.workers) as pool:
        results = pool.map(run, jobs, chunksize=2)
    table = summarize(results, args.conditions)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps({"runs": args.runs, "table": table, "results": results},
                                                 indent=1))
    md = render(table, args.runs)
    (out / "table.md").write_text(md)
    print(md)
    print(f"{len(jobs)} runs in {time.time() - start:.0f} s; wrote {out}/table.md, results.json")


if __name__ == "__main__":
    main()
