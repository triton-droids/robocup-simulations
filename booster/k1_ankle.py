"""The K1's ankle torque limits as the real parallel linkage gives them.

Each ankle of the real K1 is driven by two motors (``ankle_drive_a``, ``ankle_drive_b``,
38.3 N·m each) through rods, so ankle pitch and roll share them. Our training model
(``assets/K1/K1_22dof.xml``, Booster's serial model) has independent pitch and roll joints
and clips each at 38.3 N·m. At our stand pose that gives 20 % too much roll torque and a
third too little pitch torque, and far too much roll with the foot pointed down and rolled.
See docs/k1-robot-reference.md.

This module keeps the serial joints and instead limits their torques as the linkage does:

    tau_motor = J^-T tau_serial      J = d(motor angles) / d(pitch, roll), at the current pose
    tau_motor = clip(tau_motor, +-MOTOR_LIMIT * MARGIN)
    tau_serial = J^T tau_motor

``MARGIN`` is 0.8: a policy trained with it never needs the motors' last 20 %, so the real
motors keep that reserve (38.3 N·m is taken as their peak).

J comes from Booster's parallel model (``assets/K1/K1_22dof_parallel.xml``, copied from the
robot's firmware): for each (pitch, roll) on a grid the drive angles are solved from the rod
lengths, and J by central differences. The table is ``assets/K1/ankle_linkage.npz``; rebuild
it with ``python booster/k1_ankle.py --build``. ``--report`` prints the torque limits.

numpy: ``limit_torques(tau22, q22)``. torch (mjlab): ``limit_ankle_torch``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PARALLEL_MJCF = HERE / "assets" / "K1" / "K1_22dof_parallel.xml"
TABLE = HERE / "assets" / "K1" / "ankle_linkage.npz"

MOTOR_LIMIT = 38.3  # N·m, each ankle drive motor (Booster's forcerange)
MARGIN = 0.8
SIDES = ("left", "right")
# Serial joint ranges (rad) from K1_22dof.xml; the table spans them.
PITCH_RANGE = (-0.87, 0.345)
ROLL_RANGE = (-0.345, 0.345)
# A serial-model forcerange high enough never to bind before this module's limit does.
SERIAL_FORCERANGE = 100.0
# |dmotor/djoint| stays below 2 over the ankle's range except at its extreme corner
# (pitch -0.87 with full roll; 5 of 1450 table cells), where one rod nears dead centre and
# the entries reach 15. Capping them there gives the policy less torque than the real
# ankle, never more.
JACOBIAN_CAP = 2.0


# ------------------------------------------------------------------------- table build

def _solve_drives(m, d, side: str, pitch: float, roll: float, guess: np.ndarray) -> np.ndarray:
    """Drive angles (a, b) that close both rods at this ankle pitch and roll."""
    import mujoco
    from scipy.optimize import brentq

    def q(name):
        return m.jnt_qposadr[m.joint(name).id]

    def site(name):
        return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)

    out = np.empty(2)
    for k, motor in enumerate("ab"):
        tip, anchor = site(f"{side}_ankle_drive_{motor}_tip"), site(f"{side}_ankle_{motor}_anchor")
        rod_end = site(f"{side}_ankle_rod_{motor}_end")
        length = float(np.linalg.norm(m.site_pos[rod_end]))  # rod body origin is at the tip

        def gap(x, motor=motor, tip=tip, anchor=anchor, length=length):
            d.qpos[:] = m.qpos0
            d.qpos[q(f"{side}_ankle_pitch_joint")] = pitch
            d.qpos[q(f"{side}_ankle_roll_joint")] = roll
            d.qpos[q(f"{side}_ankle_drive_{motor}_joint")] = x
            mujoco.mj_kinematics(m, d)
            return float(np.linalg.norm(d.site_xpos[tip] - d.site_xpos[anchor]) - length)

        lo, hi = m.jnt_range[m.joint(f"{side}_ankle_drive_{motor}_joint").id]
        xs = np.linspace(lo - 0.3, hi + 0.3, 121)
        gs = np.array([gap(x) for x in xs])
        roots = [brentq(gap, xs[i], xs[i + 1], xtol=1e-12)
                 for i in range(len(xs) - 1) if gs[i] * gs[i + 1] < 0]
        if not roots:
            raise RuntimeError(f"no closure for {side} {motor} at pitch {pitch}, roll {roll}")
        out[k] = min(roots, key=lambda r: abs(r - guess[k]))  # stay on the assembled branch
    return out


def build_table(n_pitch: int = 50, n_roll: int = 29, h: float = 1e-4) -> dict:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(PARALLEL_MJCF))
    d = mujoco.MjData(m)
    pitch = np.linspace(*PITCH_RANGE, n_pitch)
    roll = np.linspace(*ROLL_RANGE, n_roll)
    table = {"pitch": pitch, "roll": roll}
    for side in SIDES:
        jac = np.empty((n_pitch, n_roll, 2, 2))
        drives = np.empty((n_pitch, n_roll, 2))
        for i, p in enumerate(pitch):
            guess = np.zeros(2) if i == 0 else drives[i - 1, 0]
            for k, r in enumerate(roll):
                guess = drives[i, k - 1] if k else guess
                drives[i, k] = x = _solve_drives(m, d, side, p, r, guess)
                jac[i, k, :, 0] = (_solve_drives(m, d, side, p + h, r, x)
                                   - _solve_drives(m, d, side, p - h, r, x)) / (2 * h)
                jac[i, k, :, 1] = (_solve_drives(m, d, side, p, r + h, x)
                                   - _solve_drives(m, d, side, p, r - h, x)) / (2 * h)
        table[f"{side}_jacobian"] = jac
        table[f"{side}_drives"] = drives
    return table


_cache: dict | None = None


def load_table() -> dict:
    global _cache
    if _cache is None:
        _cache = dict(np.load(TABLE))
        for side in SIDES:
            _cache[f"{side}_jacobian"] = np.clip(_cache[f"{side}_jacobian"], -JACOBIAN_CAP,
                                                 JACOBIAN_CAP)
    return _cache


# ------------------------------------------------------------------------- numpy

def _bilinear(table: dict, values: np.ndarray, pitch, roll) -> np.ndarray:
    pg, rg = table["pitch"], table["roll"]
    fp = np.clip((np.asarray(pitch) - pg[0]) / (pg[1] - pg[0]), 0, len(pg) - 1)
    fr = np.clip((np.asarray(roll) - rg[0]) / (rg[1] - rg[0]), 0, len(rg) - 1)
    i = np.minimum(fp.astype(int), len(pg) - 2)  # outside the range: the edge value
    k = np.minimum(fr.astype(int), len(rg) - 2)
    a, b = (fp - i)[..., None, None], (fr - k)[..., None, None]
    return ((1 - a) * (1 - b) * values[i, k] + a * (1 - b) * values[i + 1, k]
            + (1 - a) * b * values[i, k + 1] + a * b * values[i + 1, k + 1])


def jacobian(side: str, pitch, roll) -> np.ndarray:
    """d(drive a, drive b) / d(pitch, roll), shape (..., 2, 2)."""
    t = load_table()
    return _bilinear(t, t[f"{side}_jacobian"], pitch, roll)


def limit_ankle(side: str, tau_pitch, tau_roll, pitch, roll, margin: float = MARGIN):
    """Serial ankle torques after the two drive motors saturate at MOTOR_LIMIT * margin."""
    jac = jacobian(side, pitch, roll)
    tau_s = np.stack([np.asarray(tau_pitch, float), np.asarray(tau_roll, float)], -1)[..., None]
    jt = np.swapaxes(jac, -1, -2)
    tau_m = np.clip(np.linalg.solve(jt, tau_s), -MOTOR_LIMIT * margin, MOTOR_LIMIT * margin)
    out = (jt @ tau_m)[..., 0]
    return out[..., 0], out[..., 1]


def ankle_indices(joints: list[str]) -> dict[str, tuple[int, int]]:
    return {s: (joints.index(f"{s}_ankle_pitch_joint"), joints.index(f"{s}_ankle_roll_joint"))
            for s in SIDES}


def limit_torques(tau: np.ndarray, q: np.ndarray, joints: list[str] | None = None,
                  margin: float = MARGIN) -> np.ndarray:
    """A 22-joint torque vector with the ankle entries limited by the linkage."""
    if joints is None:
        from k1_contract import JOINTS as joints
    tau = np.array(tau, float)
    for side, (ip, ir) in ankle_indices(list(joints)).items():
        tau[..., ip], tau[..., ir] = limit_ankle(side, tau[..., ip], tau[..., ir],
                                                 q[..., ip], q[..., ir], margin)
    return tau


def max_torques(side: str, pitch: float, roll: float, margin: float = 1.0) -> tuple[float, float]:
    """Largest pure pitch and pure roll torque at a pose (the other axis at zero)."""
    jt = jacobian(side, pitch, roll).T
    lim = MOTOR_LIMIT * margin
    best = [0.0, 0.0]
    for axis in (0, 1):
        other = 1 - axis
        for fixed in (0, 1):
            for sign in (-1, 1):
                tm = np.zeros(2)
                tm[fixed] = sign * lim
                if abs(jt[other, 1 - fixed]) < 1e-9:
                    continue
                tm[1 - fixed] = -jt[other, fixed] * tm[fixed] / jt[other, 1 - fixed]
                if abs(tm[1 - fixed]) <= lim + 1e-9:
                    best[axis] = max(best[axis], abs(float((jt @ tm)[axis])))
    return best[0], best[1]


# ------------------------------------------------------------------------- torch

def limit_ankle_torch(tau_pitch, tau_roll, pitch, roll, side: str, margin: float = MARGIN,
                      motor_limit=None):
    """limit_ankle for torch tensors of shape (N,); ``motor_limit`` may be a tensor (N,)."""
    import torch

    t = load_table()
    key = (side, str(tau_pitch.device))
    cache = limit_ankle_torch.__dict__.setdefault("tables", {})
    if key not in cache:
        cache[key] = (torch.tensor(t[f"{side}_jacobian"], dtype=torch.float32,
                                   device=tau_pitch.device),
                      float(t["pitch"][0]), float(t["pitch"][1] - t["pitch"][0]),
                      float(t["roll"][0]), float(t["roll"][1] - t["roll"][0]))
    jac_t, p0, dp, r0, dr = cache[key]
    n_p, n_r = jac_t.shape[:2]
    fp = ((pitch - p0) / dp).clamp(0, n_p - 1)
    fr = ((roll - r0) / dr).clamp(0, n_r - 1)
    i = fp.long().clamp(max=n_p - 2)  # (float32 rounds n-1-eps up to n-1)
    k = fr.long().clamp(max=n_r - 2)
    a, b = (fp - i)[:, None, None], (fr - k)[:, None, None]
    jac = ((1 - a) * (1 - b) * jac_t[i, k] + a * (1 - b) * jac_t[i + 1, k]
           + (1 - a) * b * jac_t[i, k + 1] + a * b * jac_t[i + 1, k + 1])
    jt = jac.transpose(-1, -2)
    tau_s = torch.stack([tau_pitch, tau_roll], -1).unsqueeze(-1)
    tau_m = torch.linalg.solve(jt, tau_s)
    lim = (MOTOR_LIMIT if motor_limit is None else motor_limit) * margin
    if torch.is_tensor(lim):
        lim = lim.reshape(-1, 1, 1)
    tau_m = torch.maximum(torch.minimum(tau_m, torch.as_tensor(lim, device=tau_m.device)),
                          -torch.as_tensor(lim, device=tau_m.device))
    out = (jt @ tau_m).squeeze(-1)
    return out[:, 0], out[:, 1]


# ------------------------------------------------------------------------- CLI

def report() -> None:
    t = load_table()
    for side in SIDES:
        det = np.linalg.det(t[f"{side}_jacobian"])
        print(f"{side}: |det J| {np.abs(det).min():.3f}..{np.abs(det).max():.3f} over the table")
    print(f"\nlargest pure torques, N·m, at {MARGIN:.0%} of {MOTOR_LIMIT} N·m per motor "
          f"(serial model: {MOTOR_LIMIT} each axis)")
    print("pitch   roll |  left pitch  roll | right pitch  roll")
    for p in (-0.6, -0.25, 0.0, 0.3):
        for r in (-0.3, 0.0, 0.3):
            lp, lr = max_torques("left", p, r, MARGIN)
            rp, rr = max_torques("right", p, r, MARGIN)
            print(f"{p:5.2f}  {r:5.2f} |  {lp:9.1f} {lr:5.1f} | {rp:10.1f} {rr:5.1f}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--build", action="store_true", help=f"rebuild {TABLE.name}")
    parser.add_argument("--report", action="store_true")
    args = parser.parse_args()
    if args.build:
        table = build_table()
        np.savez_compressed(TABLE, **table)
        global _cache
        _cache = None
        print(f"wrote {TABLE}")
    if args.report or not args.build:
        report()


if __name__ == "__main__":
    main()
