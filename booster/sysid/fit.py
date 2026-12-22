"""Fit the K1's MuJoCo joint dynamics to a recording from the real robot.

Input: a directory written by ``record.py`` on the robot, made while the robot hangs on the
gantry (feet off the ground) and a task such as ``k1_sysid_chirp`` moves one joint at a time.
The fitter replays the recorded commands (q, dq, tau, kp, kd, exactly as sent) on a fixed-base
copy of our MJCF, with the motor's PD law

    tau = kp_scale * kp * (q_cmd - q) + kd * (dq_cmd - dq) + tau_cmd,  clipped to the forcerange

applied every 1 ms of simulation, and adjusts the parameters until the simulated joint angles
match the measured ones. Fitted:

- one command-to-motion latency for the whole robot (grid search), and per joint
- ``armature`` (reflected rotor inertia), ``damping`` (viscous), ``frictionloss`` (Coulomb),
- ``kp_scale`` (how stiff the motor really is relative to the kp sent).

Windows of ``--window-s`` (1 s) each start from the measured state, so errors do not pile up.
Only windows where a joint's command moves are used for that joint.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/sysid/fit.py <log dir>
    PYTHONPATH=booster mjlab/.venv/bin/python booster/sysid/fit.py <log dir> --write-mjcf
    PYTHONPATH=booster mjlab/.venv/bin/python booster/sysid/fit.py --selftest

``--write-mjcf`` writes ``assets/K1/K1_22dof_fitted.xml`` with the fitted armature, damping
and frictionloss; kp_scale and the latency are for training's randomisation ranges.

Limits of the model: the real ankles are two motors driving pitch and roll through rods
(Booster's ``K1_22dof_parallel.xml``); this fits the serial joints our training uses, so the
ankle numbers are effective values. The trunk is taken as fixed in the orientation the IMU
reports, which holds for a robot hanging still.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from k1_contract import DEFAULT_POS, JOINTS, MJCF

DT = 0.001
DELAY_GRID = tuple(np.arange(0.0, 0.0305, 0.004))  # s
NJ = len(JOINTS)
BOUNDS = {"armature": (1e-4, 0.5), "damping": (0.0, 5.0),
          "frictionloss": (0.0, 5.0), "kp_scale": (0.5, 1.5)}
PARAMS = tuple(BOUNDS)


@dataclass
class JointParams:
    armature: np.ndarray
    damping: np.ndarray
    frictionloss: np.ndarray
    kp_scale: np.ndarray = field(default_factory=lambda: np.ones(NJ))

    @classmethod
    def of_model(cls, m: mujoco.MjModel) -> JointParams:
        dof = m.jnt_dofadr[_joint_ids(m)]
        return cls(m.dof_armature[dof].copy(), m.dof_damping[dof].copy(),
                   m.dof_frictionloss[dof].copy())

    def copy(self) -> JointParams:
        return JointParams(*(getattr(self, p).copy() for p in PARAMS))

    def apply(self, m: mujoco.MjModel) -> None:
        dof = m.jnt_dofadr[_joint_ids(m)]
        m.dof_armature[dof] = self.armature
        m.dof_damping[dof] = self.damping
        m.dof_frictionloss[dof] = self.frictionloss


def _joint_ids(m: mujoco.MjModel) -> np.ndarray:
    return np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINTS])


def rpy_to_quat(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    cr, sr = np.cos(roll / 2), np.sin(roll / 2)
    cp, sp = np.cos(pitch / 2), np.sin(pitch / 2)
    cy, sy = np.cos(yaw / 2), np.sin(yaw / 2)
    return np.array([cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                     cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy])


def hanging_model(roll: float = 0.0, pitch: float = 0.0, mjcf: Path = MJCF) -> mujoco.MjModel:
    """Our MJCF with the trunk welded in the air at the given tilt."""
    spec = mujoco.MjSpec.from_file(str(mjcf))
    trunk = spec.body("trunk")
    for joint in list(trunk.joints):
        spec.delete(joint)
    trunk.pos = [0.0, 0.0, 1.5]
    trunk.quat = rpy_to_quat(roll, pitch)
    m = spec.compile()
    assert m.nq == NJ and m.nu == NJ, (m.nq, m.nu)
    assert [m.actuator(i).name for i in range(NJ)] == JOINTS
    m.opt.timestep = DT
    return m


# ---------------------------------------------------------------------------- log handling

@dataclass
class Window:
    t: np.ndarray          # state sample times
    q: np.ndarray          # measured joint angles at t, (n, 22)
    dq0: np.ndarray        # measured joint velocities at t[0]


@dataclass
class Log:
    t: np.ndarray
    q: np.ndarray
    dq: np.ndarray
    tau_est: np.ndarray
    cmd_t: np.ndarray
    cmd: dict              # q, dq, tau, kp, kd: (m, 22)
    rpy: np.ndarray        # mean trunk roll, pitch, yaw

    @classmethod
    def from_recording(cls, data: dict) -> Log:
        keep = data["cmd_cmd_type"] == 1 if "cmd_cmd_type" in data else slice(None)
        cmd = {k: data[f"cmd_{k}"][keep].astype(float) for k in ("q", "dq", "tau", "kp", "kd")}
        if cmd["q"].shape[1] != NJ:
            raise ValueError(f"commands have {cmd['q'].shape[1]} joints, expected {NJ}")
        rpy = data["state_imu_rpy"].mean(axis=0) if "state_imu_rpy" in data else np.zeros(3)
        return cls(data["state_t"].astype(float), data["state_serial_q"].astype(float),
                   data["state_serial_dq"].astype(float),
                   data["state_serial_tau_est"].astype(float),
                   data["cmd_t"][keep].astype(float), cmd, rpy)

    def windows(self, joint: int | None, window_s: float, delay_max: float,
                min_std: float = 0.004) -> list[Window]:
        """Windows inside the commanded span; with ``joint``, only where it is excited."""
        t_start = self.cmd_t[0] + delay_max + 0.05
        t_end = self.cmd_t[-1]
        out = []
        t0 = max(t_start, self.t[0])
        while t0 + window_s <= min(t_end, self.t[-1]):
            sel = (self.t >= t0) & (self.t < t0 + window_s)
            if sel.sum() > 10:
                csel = (self.cmd_t >= t0) & (self.cmd_t < t0 + window_s)
                moving = (np.arange(NJ) if joint is None else [joint])
                if csel.sum() > 2 and self.cmd["q"][csel][:, moving].std(axis=0).max() >= min_std:
                    i0 = np.flatnonzero(sel)[0]
                    out.append(Window(self.t[sel], self.q[sel], self.dq[i0]))
            t0 += window_s
        return out


def simulate(m: mujoco.MjModel, d: mujoco.MjData, log: Log, w: Window, delay: float,
             kp_scale: np.ndarray) -> np.ndarray:
    """Simulated joint angles at the window's sample times."""
    n_steps = int(np.ceil((w.t[-1] - w.t[0]) / DT)) + 1
    times = w.t[0] + DT * np.arange(n_steps)
    idx = np.clip(np.searchsorted(log.cmd_t, times - delay, side="right") - 1, 0, None)
    c = log.cmd
    lo, hi = m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1]
    mujoco.mj_resetData(m, d)
    d.qpos[:] = w.q[0]
    d.qvel[:] = w.dq0
    out = np.empty((n_steps, NJ))
    for k in range(n_steps):
        i = idx[k]
        out[k] = d.qpos
        u = (kp_scale * c["kp"][i] * (c["q"][i] - d.qpos) + c["kd"][i] * (c["dq"][i] - d.qvel)
             + c["tau"][i])
        d.ctrl[:] = np.clip(u, lo, hi)
        mujoco.mj_step(m, d)
    pos = np.clip(np.round((w.t - w.t[0]) / DT).astype(int), 0, n_steps - 1)
    return out[pos]


# ---------------------------------------------------------------------------- fitting

def window_error(m, d, log, windows, delay, kp_scale, joints=None) -> np.ndarray:
    res = []
    for w in windows:
        err = simulate(m, d, log, w, delay, kp_scale) - w.q
        res.append((err if joints is None else err[:, joints]).ravel() / np.sqrt(len(w.t)))
    return np.concatenate(res) if res else np.zeros(0)


def fit_joint(m, log, windows, delay, params: JointParams, j: int) -> dict:
    """Fit one joint's four parameters; others stay at ``params``."""
    d = mujoco.MjData(m)
    lo = np.array([BOUNDS[p][0] for p in PARAMS])
    hi = np.array([BOUNDS[p][1] for p in PARAMS])
    x0 = np.clip([getattr(params, p)[j] for p in PARAMS], lo, hi)

    def residual(x):
        trial = params.copy()
        for p, v in zip(PARAMS, x):
            getattr(trial, p)[j] = v
        trial.apply(m)
        return window_error(m, d, log, windows, delay, trial.kp_scale, [j])

    r0 = residual(x0)
    sol = least_squares(residual, x0, bounds=(lo, hi), x_scale=hi - lo, diff_step=1e-3,
                        max_nfev=200)
    params.apply(m)  # leave the model as it was
    rms = lambda r: float(np.sqrt(np.sum(r ** 2) / len(windows)))
    return {"x": dict(zip(PARAMS, map(float, sol.x))), "rms_before": rms(r0),
            "rms_after": rms(sol.fun), "windows": len(windows)}


def profile_delay(m, log, per_joint: dict, grid, probe_joints: int = 3,
                  probe_windows: int = 6) -> dict:
    """For each latency, fit a few strongly excited joints and return the residual rms.
    (At a wrong latency the joint parameters compensate, so latency and parameters are
    fitted together: the true latency gives the lowest residual.)"""
    probe = sorted(per_joint, key=lambda j: -len(per_joint[j]))[:probe_joints]
    scores = {}
    for g in grid:
        params = JointParams.of_model(m)
        sq = n = 0.0
        for j in probe:
            r = fit_joint(m, log, per_joint[j][:probe_windows], float(g), params, j)
            sq += r["rms_after"] ** 2 * r["windows"]
            n += r["windows"]
        scores[round(float(g), 4)] = float(np.sqrt(sq / n))
    return scores


def fit(log: Log, joints: list[int] | None = None, window_s: float = 1.0,
        delay_grid=DELAY_GRID, verbose: bool = True) -> dict:
    m = hanging_model(*log.rpy[:2])
    dmax = float(np.max(delay_grid)) + 0.004
    per_joint = {j: ws for j in (range(NJ) if joints is None else joints)
                 if (ws := log.windows(j, window_s, dmax))}
    if not per_joint:
        raise ValueError("no window where a joint's command moves")
    scores = profile_delay(m, log, per_joint, delay_grid)
    best = min(scores, key=scores.get)
    fine = [g for g in np.arange(best - 0.003, best + 0.0035, 0.001) if 0 <= g <= dmax]
    scores.update(profile_delay(m, log, per_joint, [g for g in fine if round(g, 4) not in scores]))
    delay = min(scores, key=scores.get)
    if verbose:
        print(f"latency {delay * 1000:.0f} ms  (rms mrad by ms: "
              + ", ".join(f"{k * 1000:.0f}:{v * 1000:.2f}" for k, v in sorted(scores.items())) + ")",
              flush=True)
    params = JointParams.of_model(m)
    fitted = {}
    for j, ws in per_joint.items():
        r = fitted[j] = fit_joint(m, log, ws, delay, params, j)
        for p, v in r["x"].items():
            getattr(params, p)[j] = v
        if verbose:
            x = r["x"]
            print(f"{JOINTS[j]:30s} armature {x['armature']:.4f}  damping {x['damping']:.3f}  "
                  f"friction {x['frictionloss']:.3f}  kp x{x['kp_scale']:.2f}   "
                  f"rms {r['rms_before'] * 1000:.1f} -> {r['rms_after'] * 1000:.1f} mrad "
                  f"({r['windows']} windows)", flush=True)
    return {"trunk_rpy": log.rpy.tolist(), "delay_s": delay, "delay_scores": scores,
            "joints": {JOINTS[j]: r for j, r in fitted.items()},
            "params": {p: getattr(params, p).tolist() for p in PARAMS}}


def gain_check(log: Log, delay: float) -> dict:
    """Without simulation: does the motors' torque estimate follow the PD law sent?"""
    idx = np.clip(np.searchsorted(log.cmd_t, log.t - delay, side="right") - 1, 0, None)
    c = {k: v[idx] for k, v in log.cmd.items()}
    pd = c["kp"] * (c["q"] - log.q) + c["kd"] * (c["dq"] - log.dq) + c["tau"]
    out = {}
    for j in range(NJ):
        x, y = pd[:, j], log.tau_est[:, j]
        if np.std(x) < 1e-3:
            continue
        g = float(x @ y / (x @ x))
        r2 = float(1 - np.sum((y - g * x) ** 2) / max(np.sum((y - y.mean()) ** 2), 1e-12))
        out[JOINTS[j]] = {"gain": g, "r2": r2}
    return out


def write_mjcf(params: dict, out: Path) -> Path:
    spec = mujoco.MjSpec.from_file(str(MJCF))
    for j, name in enumerate(JOINTS):
        joint = spec.joint(name)
        joint.armature = params["armature"][j]
        joint.damping = params["damping"][j]
        joint.frictionloss = params["frictionloss"][j]
    out.write_text(spec.to_xml())
    return out


# ---------------------------------------------------------------------------- self-test

GAINS = {"head": (10.0, 1.2), "shoulder": (40.0, 1.0), "elbow": (40.0, 1.0),
         "hip": (80.0, 4.0), "knee": (80.0, 4.0), "ankle_pitch": (50.0, 2.0),
         "ankle_roll": (25.0, 2.0)}


def default_gains() -> tuple[np.ndarray, np.ndarray]:
    kp, kd = np.zeros(NJ), np.zeros(NJ)
    for j, name in enumerate(JOINTS):
        key = next(k for k in GAINS if k in name)
        kp[j], kd[j] = GAINS[key]
    return kp, kd


def synthetic_log(true: JointParams, delay: float, joints: list[int], seconds: float = 6.0,
                  amplitude: float = 0.15, noise: float = 2e-4, seed: int = 0) -> dict:
    """A recording-format dict from simulation with known parameters (chirps, 50 Hz commands,
    state at 500 Hz)."""
    rng = np.random.default_rng(seed)
    m = hanging_model()
    true.apply(m)
    d = mujoco.MjData(m)
    kp, kd = default_gains()
    lo, hi = m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1]
    rng_lo, rng_hi = m.jnt_range[_joint_ids(m)].T
    hold = np.clip(DEFAULT_POS, rng_lo + 0.15, rng_hi - 0.15)
    per = seconds / len(joints)
    n_cmd = int(seconds / 0.02) + int(0.5 / 0.02)
    cmd_t = 0.02 * np.arange(n_cmd)
    cmd_q = np.tile(hold, (n_cmd, 1))
    for k, j in enumerate(joints):
        tt = cmd_t - 0.5 - k * per
        on = (tt >= 0) & (tt < per)
        f0, f1 = 0.5, 5.0
        phase = 2 * np.pi * f0 * per / np.log(f1 / f0) * (np.exp(np.log(f1 / f0) * tt / per) - 1)
        env = np.clip(np.minimum(tt, per - tt) / 0.3, 0, 1)
        cmd_q[on, j] += amplitude * env[on] * np.sin(phase[on])
    d.qpos[:] = hold
    state = {"t": [], "q": [], "dq": [], "tau": []}
    times = DT * np.arange(int(cmd_t[-1] / DT))
    idx = np.clip(np.searchsorted(cmd_t, times - delay, side="right") - 1, 0, None)
    for k, t in enumerate(times):
        i = idx[k]
        u = np.clip(true.kp_scale * kp * (cmd_q[i] - d.qpos) + kd * (0 - d.qvel), lo, hi)
        if k % 2 == 0:
            state["t"].append(t)
            state["q"].append(d.qpos + rng.normal(0, noise, NJ))
            state["dq"].append(d.qvel + rng.normal(0, noise * 50, NJ))
            state["tau"].append(u.copy())
        d.ctrl[:] = u
        mujoco.mj_step(m, d)
    zeros = np.zeros_like(cmd_q)
    return {"state_t": np.array(state["t"]), "state_serial_q": np.array(state["q"]),
            "state_serial_dq": np.array(state["dq"]),
            "state_serial_tau_est": np.array(state["tau"]),
            "state_imu_rpy": np.zeros((len(state["t"]), 3)),
            "cmd_t": cmd_t, "cmd_q": cmd_q, "cmd_dq": zeros, "cmd_tau": zeros,
            "cmd_kp": np.tile(kp, (n_cmd, 1)), "cmd_kd": np.tile(kd, (n_cmd, 1)),
            "cmd_cmd_type": np.ones(n_cmd, np.int8)}


def selftest(joint_names=("left_knee_pitch_joint",), seconds: float = 6.0) -> dict:
    """Recover known parameters from a synthetic recording."""
    m = hanging_model()
    true = JointParams.of_model(m)
    joints = [JOINTS.index(n) for n in joint_names]
    for j in joints:
        true.armature[j] *= 1.6
        true.damping[j] = 0.4
        true.frictionloss[j] = 0.3
        true.kp_scale[j] = 0.85
    delay = 0.008
    log = Log.from_recording(synthetic_log(true, delay, joints, seconds))
    result = fit(log, joints, delay_grid=np.arange(0.0, 0.0165, 0.004))
    print(f"\ntrue latency {delay * 1000:.0f} ms, fitted {result['delay_s'] * 1000:.0f} ms")
    for j in joints:
        got = result["joints"][JOINTS[j]]["x"]
        print(f"{JOINTS[j]}: " + "  ".join(
            f"{p} true {getattr(true, p)[j]:.4f} fit {got[p]:.4f}" for p in PARAMS))
    result["true"] = {"delay_s": delay, **{p: getattr(true, p).tolist() for p in PARAMS}}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("log", nargs="?", help="directory from record.py")
    parser.add_argument("--joints", nargs="*", help="joint names to fit (default: every excited one)")
    parser.add_argument("--window-s", type=float, default=1.0)
    parser.add_argument("--out", help="JSON result (default <log>/fit.json)")
    parser.add_argument("--write-mjcf", nargs="?", const=str(MJCF.with_name("K1_22dof_fitted.xml")),
                        help="write the fitted MJCF (default assets/K1/K1_22dof_fitted.xml)")
    parser.add_argument("--selftest", action="store_true")
    args = parser.parse_args()

    if args.selftest:
        selftest()
        return
    if not args.log:
        parser.error("give a log directory, or --selftest")
    from record import load

    log = Log.from_recording(load(args.log))
    print(f"{len(log.t)} states over {log.t[-1] - log.t[0]:.1f} s, {len(log.cmd_t)} commands; "
          f"trunk roll {np.degrees(log.rpy[0]):.1f} deg, pitch {np.degrees(log.rpy[1]):.1f} deg")
    joints = [JOINTS.index(n) for n in args.joints] if args.joints else None
    result = fit(log, joints, args.window_s)
    result["gain_check"] = gain_check(log, result["delay_s"])
    print("\ntau_est against the PD torque sent (gain, R^2):")
    for name, g in result["gain_check"].items():
        print(f"  {name:30s} {g['gain']:5.2f}  {g['r2']:5.2f}")
    out = Path(args.out) if args.out else Path(args.log) / "fit.json"
    out.write_text(json.dumps(result, indent=1))
    print(f"\nwrote {out}")
    if args.write_mjcf:
        print(f"wrote {write_mjcf(result['params'], Path(args.write_mjcf))}")


if __name__ == "__main__":
    main()
