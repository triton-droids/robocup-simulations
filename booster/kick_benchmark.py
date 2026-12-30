"""Kick benchmark: B-Human's K1 kick against ours, under the same conditions, in
plain MuJoCo.

Every policy runs the same trials. Trial i draws, from (--seed, i), the same
conditions for each policy:
  - the ball placement error (uniform within +-placement in x and y,
    robot frame)
  - the walk time
  - with randomized physics, the same physics sample
So a difference between two policies on the same trial comes from the policy.

The grid. Each cell gets --runs trials.
  ball      size 3 (0.095 m, 0.3 kg) and size 4 (0.103 m, 0.37 kg), k1_mjlab/ball.py
  start     "stand": stand --stand-s s. "walk": walk --walk-vx m/s for 2-3 s,
            then command 0 for --stop-s s, as a person would stop it
  aim       0, +-15, +-30 deg from the robot's heading (ours: from its
            clip's kick direction)
  physics   "nominal": the MJCF as it is. "random": what Booster-K1-Kick-Match
            trains on (env_cfg.add_robot_dr, ball_dr). Joint friction around
            the gantry sysid fit, 0-20 ms actuator delay, PD gains x0.9-1.1,
            foot-floor friction 0.5-1.2 (the feet get contact priority),
            trunk mass x0.9-1.15 and COM +-2/2/3 cm, ball mass and rolling
            friction. Left out: encoder bias and pushes.

Policies (--policies):
  bhuman        B-Human's K1_kick_inner.onnx (bhuman_k1.py), told the true
                ball every step (perfect perception). Their network takes
                over once the ball is in reach, walks to it and kicks.
                The kick window ends --touch-s after the first touch, or
                --kick-s without one; then their walk with no ball, which
                stands
  bhuman_blind  as deployed on our robot today (booster_deploy k1_bhuman_kick).
                The network is told the ball lies still at (0.25, -0.05) m
                for 1.0 s, whatever the real ball does; then the walk. Arms
                held still, as in that port
  ours          our gated kick. Each --checkpoint (default
                policies/k1_kick_aim.pt) is one policy, named after its
                file. It sees the true ball and is told the aim. The stance
                gate runs first (k1_mjlab/stance_gate.py); then the clip,
                then the walk at command 0
  ours_blind    the same, but the kick is told the ball lies at its
                nominal spot, seen from the clip's reference root, whatever
                the real ball does: what the robot can compute without
                perception, as Booster-K1-Kick-Match trains half its kicks
                (kick.TaskModeCommandCfg.blind_probability)

Ball placement: each kick's own nominal spot, plus the trial's error.
  - B-Human: (0.25, -0.05) m, robot frame (where k1_bhuman_kick assumes it)
  - ours: where its clip's strike meets the ball (kick_clip.py)
"Seen" and "blind" separate what the kick does with a perfect ball estimate
from what it does with none. --ball-delay-ms and --ball-rate-hz make the
seen estimate late and slow, as a camera pipeline does: the ball's world
position and velocity are sampled at that rate and delivered that late
(the robot's own odometry is taken as exact). A still ball looks the same
late, so delay only shows with --ball-roll: the ball then rolls in toward
the kick spot from a random direction in front, to arrive 0.5 s after the
kick request; it counts as hit when its velocity jumps, and its travel and
aim error are measured from where it was hit.

Both get the same robot model and the same torque path:
  - the torques are clipped at the policy's own per-joint limits (ours:
    k1_contract.EFFORT_LIMIT, as trained; B-Human: the MJCF forceranges,
    bhuman_k1.pd_step)
  - then the ankles are cut to what the real two-motor linkage gives, at 80%
    (k1_ankle.py)
  - 500 Hz PD, 50 Hz policy

Per trial: fell (trunk tilted over 70 deg or below 0.30 m, from the kick
request until --after-s after the kick ends), hit (the ball moved over 1 cm),
time to hit (s from the kick request), ball speed (peak horizontal, m/s),
aim error (|ball travel direction - target direction|, deg, when it moved
over 5 cm), ball travel (m, at the end) and on target (aim error <= 10 deg
and travel >= 1 m). A trial whose ball, placed, already touches the robot
(a -10 cm error can put it against a foot) is not a kick: it is counted
in ball_on_robot and left out of the scores.

Writes trials.jsonl (one line per trial), summary.json and summary.md (by
policy, then by each condition) into --out.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/kick_benchmark.py --out runs/kick_benchmark/v1
    PYTHONPATH=booster mjlab/.venv/bin/python booster/kick_benchmark.py --runs 2 --workers 8 \\
        --policies bhuman ours --checkpoint booster/policies/k1_kick_aim.pt runs/antioch/.../model_2999.pt
"""

from __future__ import annotations

import argparse
import json
import math
import os
from collections import deque
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
BHUMAN_SPOT = (0.25, -0.05)  # booster_deploy BHumanKickPolicyCfg.ball_xy
BHUMAN_BLIND_S = 1.0  # BHumanKickPolicyCfg.kick_s
AIMS_DEG = (0.0, 15.0, -15.0, 30.0, -30.0)
ON_TARGET_DEG, ON_TARGET_M = 10.0, 1.0
ROLL_LEAD_S = 0.5  # a rolling ball reaches the kick spot this long after the kick request
nan = float("nan")


# --- trial conditions ------------------------------------------------------------


def trials(args) -> list[dict]:
    """The grid, each trial with its own seed; policy-independent."""
    out = []
    for size in args.ball_sizes:
        for start in args.starts:
            for aim in args.aims:
                for physics in args.physics:
                    for _ in range(args.runs):
                        i = len(out)
                        rng = np.random.default_rng([args.seed, i])
                        out.append({
                            "trial": i, "ball_size": size, "start": start, "aim_deg": aim,
                            "physics": physics, "seed": [args.seed, i],
                            "error": rng.uniform(-args.placement, args.placement, 2).tolist(),
                            "walk_s": 2.0 + rng.uniform(0.0, 1.0),
                            # A rolling ball's direction of travel, robot frame: toward the
                            # robot or across its front (drawn last: earlier draws keep their values).
                            "roll_dir": math.radians(rng.uniform(90.0, 270.0)),
                        })
    return out


class Physics:
    """One physics sample applied to a model, and the delayed PD that goes with it.
    nominal: the model as compiled, no delay, gains x1."""

    def __init__(self, model, trial: dict, random: bool) -> None:
        from k1_contract import JOINTS

        self.model = model
        self.n = len(JOINTS)
        self._save()
        rng = np.random.default_rng([*trial["seed"], 7])
        self.lag = 0
        self.kp_scale = np.ones(self.n)
        self.kd_scale = np.ones(self.n)
        if random:
            self._randomize(rng, JOINTS)
        self.buffer: deque | None = None

    # The fields a sample changes, saved once per model, restored per trial.
    _FIELDS = ("dof_frictionloss", "geom_friction", "geom_priority", "body_mass", "body_inertia", "body_ipos")

    def _save(self) -> None:
        m = self.model
        key = id(m)
        if key not in _NOMINAL:
            _NOMINAL[key] = {f: getattr(m, f).copy() for f in self._FIELDS}
        for f, v in _NOMINAL[key].items():
            getattr(m, f)[:] = v

    def _randomize(self, rng, joints) -> None:
        import re

        import mujoco
        from k1_mjlab.env_cfg import (
            BALL_MASS_SCALE,
            BALL_ROLLING_FRICTION_SCALE,
            DELAY_STEPS,
            FOOT_FRICTION,
            JOINT_FRICTION,
            KD_SCALE,
            KP_SCALE,
            TRUNK_COM,
            TRUNK_MASS_SCALE,
        )

        m = self.model
        for j, name in enumerate(joints):
            for pattern, (lo, hi) in JOINT_FRICTION.items():
                if re.fullmatch(pattern, name):
                    m.dof_frictionloss[m.jnt_dofadr[m.joint(name).id]] = rng.uniform(lo, hi)
        self.lag = int(rng.integers(DELAY_STEPS[0], DELAY_STEPS[1] + 1))
        self.kp_scale = rng.uniform(*KP_SCALE, self.n)
        self.kd_scale = rng.uniform(*KD_SCALE, self.n)
        mu = rng.uniform(*FOOT_FRICTION)
        for g in foot_geoms(m):
            m.geom_priority[g] = 1
            m.geom_friction[g, 0] = mu
        trunk = m.jnt_bodyid[0]
        s = rng.uniform(*TRUNK_MASS_SCALE)
        m.body_mass[trunk] *= s
        m.body_inertia[trunk] *= s
        m.body_ipos[trunk] += [rng.uniform(*TRUNK_COM[k]) for k in range(3)]
        ball = m.nbody - 1  # the ball is the model's last body (k1_walk.make_sim)
        s = rng.uniform(*BALL_MASS_SCALE)
        m.body_mass[ball] *= s
        m.body_inertia[ball] *= s
        m.geom_friction[m.ngeom - 1, 2] *= rng.uniform(*BALL_ROLLING_FRICTION_SCALE)
        assert mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, ball).endswith("ball")

    def pd_step(self, data, target, kp, kd, limit_lo, limit_hi) -> None:
        """DECIMATION physics steps: PD on the target from `lag` physics steps
        ago, gains scaled, torques clipped, ankles cut by the linkage."""
        import mujoco
        from k1_ankle import limit_torques
        from k1_contract import DECIMATION
        from k1_walk import NQ, NV

        target = np.asarray(target, float).copy()
        if self.buffer is None:
            self.buffer = deque([target] * (self.lag + 1), maxlen=self.lag + 1)
        kp, kd = kp * self.kp_scale, kd * self.kd_scale
        for _ in range(DECIMATION):
            self.buffer.append(target)
            applied = self.buffer[0]
            q, qd = data.qpos[7:NQ], data.qvel[6:NV]
            tau = np.clip(kp * (applied - q) - kd * qd, limit_lo, limit_hi)
            data.ctrl[: self.n] = limit_torques(tau, q)
            mujoco.mj_step(self.model, data)


_NOMINAL: dict = {}


def foot_geoms(model) -> list[int]:
    """The feet's collision boxes (the geoms that touch the floor)."""
    from bhuman_k1 import FEET

    ids = []
    for f in FEET:
        body = model.body(f).id
        ids += [int(g) for g in np.flatnonzero((model.geom_bodyid == body) & (model.geom_contype != 0))]
    return ids


# --- one trial -------------------------------------------------------------------


def rotate(v, angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


_SIM: dict = {}


def sim(size: int):
    import k1_walk as K
    from k1_mjlab.ball import BALL_SIZES

    if size not in _SIM:
        _SIM[size] = K.make_sim(ball=True, ball_size=BALL_SIZES[size])
    return _SIM[size]


_POLICY: dict = {}


def policy_for(name: str, checkpoint: str | None):
    key = (name, checkpoint)
    if key not in _POLICY:
        if name.startswith("bhuman"):
            import bhuman_k1 as B

            _POLICY[key] = B.BHumanK1("inner", arm_swing=not name.endswith("blind"))
        else:
            _POLICY[key] = make_our_policy(checkpoint)
    return _POLICY[key]


def make_our_policy(checkpoint: str):
    import k1_walk as K
    import torch
    from k1_mjlab.kick import AIM_REF

    class Ours(K.K1KickPolicy):
        aim = 0.0
        blind = False
        blind_ball = None  # (1, 3) world: the nominal spot a blind kick is told
        seen_ball = None  # (1, 3) world: the perceived ball of a seen kick (delayed), None: the true one

        def kick_observation(self, root_pos, root_quat, ball_pos) -> torch.Tensor:
            """The aim, and for a blind kick the ball input as training's
            (kick.TaskModeCommand.blind_ball_pos_b): the nominal spot in the
            frame of the clip's reference root."""
            from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul

            if self.seen_ball is not None:
                ball_pos = self.seen_ball
            obs = super().kick_observation(root_pos, root_quat, ball_pos)
            obs[0, -2] = self.aim / AIM_REF
            if self.blind:
                frame = self.clip.frame(torch.tensor([self.clip_t]))
                ref_pos = quat_apply(self.align_quat, self.clip.body_pos_w[frame, 0]) + self.align_pos
                ref_quat = quat_mul(self.align_quat, self.clip.body_quat_w[frame, 0])
                obs[:, -5:-2] = quat_apply_inverse(ref_quat, self.blind_ball - ref_pos)
            return obs

    return Ours(checkpoint)


def run_trial(job: dict) -> dict:
    """One trial for one policy. job: the trial plus policy, checkpoint and settings."""
    os.environ["K1_BALL_SIZE"] = str(job["ball_size"])  # before k1_mjlab.ball is imported
    import bhuman_k1 as B
    import k1_walk as K
    import mujoco
    import torch
    from k1_contract import EFFORT_LIMIT, KD, KP, POLICY_DT
    from k1_mjlab import ball as ball_module

    assert ball_module.BALL_SIZE == job["ball_size"], "one ball size per worker process"
    model, data = sim(job["ball_size"])
    phys = Physics(model, job, job["physics"] == "random")
    name = job["policy"]
    ours = name.startswith("ours")
    pol = policy_for(name, job.get("checkpoint"))
    aim = math.radians(job["aim_deg"])
    result = {**{k: job[k] for k in ("trial", "ball_size", "start", "aim_deg", "physics", "error")},
              "policy": job["label"], "fell": False, "fell_before": False, "hit": False, "time_to_hit": nan,
              "ball_speed": nan, "aim_error_deg": nan, "travel": 0.0, "on_target": False, "resteps": 0,
              "ball_on_robot": False,
              "lag_steps": phys.lag}

    if ours:
        K.reset_robot(model, data)
        lo, hi = -EFFORT_LIMIT, EFFORT_LIMIT

        def step(cmd):
            phys.pd_step(data, pol.step(data, cmd), KP, KD, lo, hi)
    else:
        B.reset_robot(model, data)
        lo, hi = model.actuator_forcerange[: phys.n].T

        def step(cmd, ball=None):
            phys.pd_step(data, *pol.step(model, data, cmd, ball), lo, hi)
    pol.reset()

    # Walk (or stand), then stop.
    vx = job["walk_vx"] if job["start"] == "walk" else 0.0
    phases = ((job["walk_s"], (vx, 0.0, 0.0)), (job["stop_s"], (0.0, 0.0, 0.0))) if vx else \
        ((job["stand_s"], (0.0, 0.0, 0.0)),)
    for seconds, cmd in phases:
        for _ in range(round(seconds / POLICY_DT)):
            step(cmd)
            if B.down(data):
                result.update(fell=True, fell_before=True)
                return result
    if ours and job["stance_gate"]:
        from k1_mjlab import stance_gate as G

        pol.model = model  # request_kick() is not used here
        while abs(pol.stance_error(data)) > G.STANCE_TOL and result["resteps"] < G.MAX_RESTEPS:
            result["resteps"] += 1
            for i in range(round(G.RESTEP_TOTAL_S / POLICY_DT)):
                step((G.restep_vx(i * POLICY_DT), 0.0, 0.0))
                if B.down(data):
                    result.update(fell=True, fell_before=True)
                    return result

    # The kick: place the ball at the policy's nominal spot plus the error.
    nq, nv = K.NQ, K.NV
    radius = float(model.geom_size[-1, 0])
    if ours:
        pol.physical_ball = True
        pol.aim = aim
        pol.start_kick(model, data)  # lays the clip on the robot, puts the ball at the strike
        q = pol.align_quat[0]
        heading = math.atan2(2 * float(q[0] * q[3]), 1 - 2 * float(q[3]) ** 2)
        target_dir = float(pol.clip.bearing_w) + heading + aim
        nominal = data.qpos[nq:nq + 2].copy()
        yaw = B.yaw_of(data.qpos[3:7])
        pol.blind = name.endswith("blind")
        pol.blind_ball = torch.tensor([[*nominal, radius]], dtype=torch.float32)
    else:
        origin, yaw = B.robot_frame(model, data)
        nominal = origin + rotate(BHUMAN_SPOT, yaw)
        target_dir = yaw + aim
    start = nominal + rotate(job["error"], yaw)
    data.qpos[nq:nq + 7] = [*start, radius, 1.0, 0.0, 0.0, 0.0]
    data.qvel[nv:nv + 6] = 0.0
    rolling = job.get("ball_roll", 0.0) > 0.0
    if rolling:  # rolls in to reach the spot (plus the error) after ROLL_LEAD_S
        v = job["ball_roll"] * rotate((1.0, 0.0), yaw + job["roll_dir"])
        start = start - v * ROLL_LEAD_S
        data.qpos[nq:nq + 2] = start
        data.qvel[nv:nv + 6] = [v[0], v[1], 0.0, -v[1] / radius, v[0] / radius, 0.0]  # no slip
    mujoco.mj_forward(model, data)
    ball_geom = model.ngeom - 1
    for c in data.contact[: data.ncon]:  # placed touching the robot: not a kick, left out of the scores
        other = c.geom2 if c.geom1 == ball_geom else c.geom1 if c.geom2 == ball_geom else None
        if other is not None and model.geom_bodyid[other] != 0:
            result["ball_on_robot"] = True
            return result

    hit_step, peak, i = None, 0.0, 0
    hit_pos, last_vel = start.copy(), data.qvel[nv:nv + 2].copy()

    def after_step() -> bool:
        """Track the ball; True if the robot fell."""
        nonlocal hit_step, peak, hit_pos, last_vel
        vel = data.qvel[nv:nv + 2].copy()
        # A still ball is hit once it moved 1 cm; a rolling one once its velocity jumps.
        moved = np.linalg.norm(vel - last_vel) > 0.2 if rolling else np.linalg.norm(data.qpos[nq:nq + 2] - start) > 0.01
        last_vel = vel
        if hit_step is None and moved:
            hit_step = i
            if rolling:
                hit_pos = data.qpos[nq:nq + 2].copy()
        if hit_step is not None:
            peak = max(peak, float(np.linalg.norm(data.qvel[nv:nv + 2])))
        return bool(B.down(data))

    # Perception of a seen kick: the ball's world position and velocity,
    # sampled at ball_rate_hz and delivered ball_delay_s late (0, 0: the true
    # ball every step). World frame: the robot's odometry is taken as exact.
    delay, period = job.get("ball_delay_s", 0.0), 1.0 / job["ball_rate_hz"] if job.get("ball_rate_hz") else 0.0
    samples: deque = deque()
    seen = {"t": 0.0, "next": 0.0, "obs": (np.array([*start, radius]), np.zeros(3))}

    def perceive():
        t = seen["t"]
        if t >= seen["next"] - 1e-9:
            samples.append((t, data.qpos[nq:nq + 3].copy(), data.qvel[nv:nv + 3].copy()))
            seen["next"] = t + period if period else t
        while samples and samples[0][0] <= t - delay + 1e-9:
            seen["obs"] = samples.popleft()[1:]
        seen["t"] = t + POLICY_DT
        return seen["obs"]

    fell = False
    if ours:
        for i in range(pol.clip.num_frames):
            pol.seen_ball = torch.tensor(perceive()[0][None], dtype=torch.float32)
            step((0.0, 0.0, 0.0))
            if fell := after_step():
                break
    elif name.endswith("blind"):
        frozen = B.Ball(np.array(BHUMAN_SPOT), np.zeros(2), aim)
        for i in range(round(BHUMAN_BLIND_S / POLICY_DT)):
            step((0.0, 0.0, 0.0), frozen)
            if fell := after_step():
                break
    else:
        for i in range(round(job["kick_s"] / POLICY_DT)):
            pos, vel = perceive()
            origin, yaw_now = B.robot_frame(model, data)
            step((0.0, 0.0, 0.0), B.Ball(rotate(pos[:2] - origin, -yaw_now), rotate(vel[:2], -yaw_now),
                                         wrap(target_dir - yaw_now)))
            if fell := after_step():
                break
            if hit_step is not None and (i - hit_step) * POLICY_DT >= job["touch_s"]:
                break
    end = i
    if not fell:  # then the walk, command 0, no ball
        for i in range(end + 1, end + 1 + round(job["after_s"] / POLICY_DT)):
            step((0.0, 0.0, 0.0))
            if fell := after_step():
                break
    travel = data.qpos[nq:nq + 2] - hit_pos  # a rolling ball: from where it was hit
    if rolling and hit_step is None:
        travel = np.zeros(2)
    result.update(fell=fell, travel=float(np.linalg.norm(travel)))
    if hit_step is not None:
        result.update(hit=True, time_to_hit=hit_step * POLICY_DT, ball_speed=peak)
    if result["travel"] > 0.05:
        err = abs(math.degrees(wrap(math.atan2(travel[1], travel[0]) - target_dir)))
        result.update(aim_error_deg=err, on_target=bool(err <= ON_TARGET_DEG and result["travel"] >= ON_TARGET_M))
    return result


# --- summary -------------------------------------------------------------------


def summarize(rows: list[dict]) -> dict:
    placed_on_robot = sum(r["ball_on_robot"] for r in rows)
    rows = [r for r in rows if not r["ball_on_robot"]]

    def mean(vals):
        vals = [v for v in vals if not (isinstance(v, float) and math.isnan(v))]
        return sum(vals) / len(vals) if vals else nan

    n = max(len(rows), 1)
    hits = [r for r in rows if r["hit"]]
    return {
        "n": len(rows),
        "ball_on_robot": placed_on_robot,
        "no_fall": 1.0 - sum(r["fell"] for r in rows) / n,
        "fell_before": sum(r["fell_before"] for r in rows) / n,
        "hit": len(hits) / n,
        "on_target": sum(r["on_target"] for r in rows) / n,
        "ball_speed": mean([r["ball_speed"] for r in hits]),
        "aim_error_deg": mean([r["aim_error_deg"] for r in hits]),
        "travel": mean([r["travel"] for r in hits]),
        "time_to_hit": mean([r["time_to_hit"] for r in hits]),
    }


GROUPS = (("ball_size", "Ball size"), ("start", "Start"), ("aim_deg", "Aim (deg)"), ("physics", "Physics"))


def report(rows: list[dict], out: Path, header: str) -> dict:
    policies = list(dict.fromkeys(r["policy"] for r in rows))
    summary = {"overall": {p: summarize([r for r in rows if r["policy"] == p]) for p in policies}}
    for key, _ in GROUPS:
        values = list(dict.fromkeys(r[key] for r in rows))
        summary[key] = {str(v): {p: summarize([r for r in rows if r["policy"] == p and r[key] == v])
                                 for p in policies} for v in values}

    def fmt(s):
        f = lambda x, d=2: "-" if math.isnan(x) else f"{x:.{d}f}"
        return [f"{100 * s['no_fall']:.0f}%", f"{100 * s['hit']:.0f}%", f"{100 * s['on_target']:.0f}%",
                f(s["ball_speed"]), f(s["aim_error_deg"], 1), f(s["travel"]), f(s["time_to_hit"])]

    cols = ["No fall", "Hit", "On target", "Ball speed (m/s)", "Aim error (deg)", "Travel (m)", "Time to hit (s)"]
    md = ["# Kick benchmark", "", header, "", "## Overall", "",
          "| Policy | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    md += [f"| {p} | " + " | ".join(fmt(summary["overall"][p])) + " |" for p in policies]
    for key, title in GROUPS:
        md += ["", f"## By {title.lower()}", "", f"| {title} | Policy | " + " | ".join(cols) + " |",
               "|---" * (len(cols) + 2) + "|"]
        for v, per in summary[key].items():
            md += [f"| {v} | {p} | " + " | ".join(fmt(per[p])) + " |" for p in policies]
    md += ["", "Left out (ball placed touching the robot): "
           + ", ".join(f"{p} {summary['overall'][p]['ball_on_robot']}" for p in policies) + "."]
    md += ["", (f"On target: aim error <= {ON_TARGET_DEG:.0f} deg and ball travel >= {ON_TARGET_M:.0f} m. "
           "Speed, aim error, travel and time to hit are means over hits.")]
    (out / "summary.md").write_text("\n".join(md) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


# --- main ------------------------------------------------------------------------


def _init_worker(size: int) -> None:
    os.environ["K1_BALL_SIZE"] = str(size)
    import torch

    torch.set_num_threads(1)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--policies", nargs="+", default=["bhuman", "bhuman_blind", "ours", "ours_blind"],
                   choices=["bhuman", "bhuman_blind", "ours", "ours_blind"])
    p.add_argument("--checkpoint", nargs="+", default=[str(HERE / "policies" / "k1_kick_aim.pt")],
                   help="our kick policies (each one runs as ours / ours_blind)")
    p.add_argument("--ball-sizes", type=int, nargs="+", default=[3, 4], choices=[1, 3, 4])
    p.add_argument("--starts", nargs="+", default=["stand", "walk"], choices=["stand", "walk"])
    p.add_argument("--aims", type=float, nargs="+", default=list(AIMS_DEG), help="aim angles, deg")
    p.add_argument("--physics", nargs="+", default=["nominal", "random"], choices=["nominal", "random"])
    p.add_argument("--placement", type=float, default=0.10, help="ball placement error, +- m in x and y")
    p.add_argument("--runs", type=int, default=10, help="trials per grid cell")
    p.add_argument("--stand-s", type=float, default=1.0)
    p.add_argument("--walk-vx", type=float, default=0.5)
    p.add_argument("--stop-s", type=float, default=1.0)
    p.add_argument("--kick-s", type=float, default=3.0, help="bhuman: longest kick window without a touch")
    p.add_argument("--touch-s", type=float, default=0.3, help="bhuman: kick window after the first touch")
    p.add_argument("--after-s", type=float, default=2.0, help="seconds after the kick that still count")
    p.add_argument("--ball-roll", type=float, default=0.0,
                   help="m/s: the ball rolls in toward the kick spot at this speed, from a random direction "
                        "in front (0: a still ball)")
    p.add_argument("--ball-delay-ms", type=float, default=0.0,
                   help="seen kicks: the ball estimate arrives this late (perception delay)")
    p.add_argument("--ball-rate-hz", type=float, default=0.0,
                   help="seen kicks: the ball estimate updates at this rate (0: every policy step, 50 Hz)")
    p.add_argument("--no-stance-gate", action="store_true", help="ours: kick without the stance gate")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="runs/kick_benchmark")
    args = p.parse_args()

    import multiprocessing as mp

    grid = trials(args)
    labels = []
    for name in args.policies:
        if name.startswith("ours"):
            labels += [(name, c, f"{Path(c).stem}{'_blind' if name.endswith('blind') else ''}")
                       for c in args.checkpoint]
        else:
            labels.append((name, None, name))
    settings = {"ball_roll": args.ball_roll, "ball_delay_s": args.ball_delay_ms / 1000.0, "ball_rate_hz": args.ball_rate_hz,
                "walk_vx": args.walk_vx, "stand_s": args.stand_s, "stop_s": args.stop_s, "kick_s": args.kick_s,
                "touch_s": args.touch_s, "after_s": args.after_s, "stance_gate": not args.no_stance_gate}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    print(f"{len(grid)} trials x {len(labels)} policies", flush=True)
    for size in args.ball_sizes:  # one pool per ball size: k1_mjlab.ball reads it at import
        jobs = [{**t, **settings, "policy": n, "checkpoint": c, "label": lab}
                for n, c, lab in labels for t in grid if t["ball_size"] == size]
        with mp.get_context("spawn").Pool(args.workers, initializer=_init_worker, initargs=(size,)) as pool:
            for r in pool.imap_unordered(run_trial, jobs, chunksize=2):
                rows.append(r)
                if len(rows) % 100 == 0:
                    print(f"  {len(rows)} done", flush=True)
    rows.sort(key=lambda r: (r["policy"], r["trial"]))
    with open(out / "trials.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    header = (f"Plain MuJoCo, {args.runs} trials per cell, seed {args.seed}, placement +-{args.placement} m, "
              f"walk {args.walk_vx} m/s then stop {args.stop_s} s, ball rolling {args.ball_roll} m/s, seen-ball delay {args.ball_delay_ms:.0f} ms at "
              f"{args.ball_rate_hz or 50:.0f} Hz. Policies: "
              + ", ".join(f"{lab} ({c or n})" for n, c, lab in labels))
    summary = report(rows, out, header)
    for pol, s in summary["overall"].items():
        print(f"{pol:28s} no fall {100 * s['no_fall']:5.1f}%  hit {100 * s['hit']:5.1f}%  "
              f"on target {100 * s['on_target']:5.1f}%  speed {s['ball_speed']:.2f} m/s  "
              f"aim err {s['aim_error_deg']:.1f} deg")
    print(f"wrote {out}/trials.jsonl, summary.json, summary.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
