"""Rehearse a booster_deploy task in MuJoCo, headless, as the robot runs it.

booster_deploy's own MuJoCo mode (scripts/deploy.py --mujoco) needs a
window and typed commands. This drives the same controller and policy code
(booster_deploy's MujocoController) from a command schedule, with no window,
and reports falls and speeds. Use it on any task before it goes on the
robot.

--handover copies what the robot does at X, by the task's prepare_mode.
"walking": Booster's k1_walk stands the robot for --prepare-s seconds with a
zero command. "standing": 1 s of interpolation to prepare_state.joint_pos at
prepare_state's gains (from the zero pose, limp, with --hang; from the task's
default pose on the ground), then a hold for --prepare-s. The task then
takes over from that state (the A button). Without it the task starts from
its own default pose.

--hang welds the trunk to the world where the model places it (1 m up, feet
off the ground), as a robot hanging on a gantry. --track prints, per joint,
the tracking error q - target (RMS over the joint's own excitation, max over
the run), the closest approach to the joint range and the peak |torque|
against the effort limit, at every physics step. --set key=value changes a
field of the task's policy cfg before it is built.

--lying front|back|left|right starts with the robot limp on the floor on that
side, for a get-up task; use it with --handover. Falls count from the moment
the policy says the robot is up (its state "up").

    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_bhuman_getup --handover --lying back
    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_bhuman_walk --handover
    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_walk --video runs/deploy/k1_walk.mp4
    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_sysid_chirp \
        --handover --hang --track

booster_assets is not needed: the K1 model comes from booster/assets (the
same file, see assets/K1/UPSTREAM.txt).
"""

from __future__ import annotations

import argparse
import math
import pkgutil
import sys
import types
from pathlib import Path

import numpy as np

from k1_contract import MJCF
from k1_walk import SCHEDULE, projected_gravity

DEPLOY = Path(__file__).resolve().parent / "booster_deploy"


def load_tasks() -> dict:
    """booster_deploy's task registry, every task imported (as deploy.py does)."""
    if str(DEPLOY) not in sys.path:
        sys.path.insert(0, str(DEPLOY))
    try:
        import booster_assets  # noqa: F401
    except ImportError:  # the MJCF path is replaced below
        sys.modules["booster_assets"] = types.SimpleNamespace(BOOSTER_ASSETS_DIR="")
    import tasks as tasks_pkg

    for mod in pkgutil.walk_packages(tasks_pkg.__path__, prefix="tasks."):
        __import__(mod.name)
    from booster_deploy.utils.registry import list_tasks

    return list_tasks()


def make_controller(task: str, hang: bool = False, policy_overrides: dict | None = None):
    """A MujocoController for task, on booster/assets' K1, typed commands off.
    hang: the trunk welded to the world at the model's own pose (1 m up).
    policy_overrides: {field: value} set on the task's policy cfg first."""
    from copy import deepcopy

    registry = load_tasks()  # first: it puts booster_deploy on the path
    from booster_deploy.controllers.mujoco_controller import MujocoController

    cfg = deepcopy(registry[task])
    cfg.robot.mjcf_path = str(MJCF)
    for key, value in (policy_overrides or {}).items():
        if not hasattr(cfg.policy, key):
            raise KeyError(f"{type(cfg.policy).__name__} has no field {key!r}")
        setattr(cfg.policy, key, value)
    controller = MujocoController(cfg)
    controller.update_vel_command = lambda: None  # commands come from the schedule
    if hang:
        _hang(controller)
    return controller


def _hang(ctrl) -> None:
    """Replace ctrl's model with one whose trunk is welded to the world at
    qpos0 (the MJCF's trunk pose). The free joint stays, so qpos and qvel keep
    their layout; the weld (time constant 4 ms) holds the trunk within a few mm."""
    import mujoco

    spec = mujoco.MjSpec.from_file(ctrl.robot.cfg.mjcf_path)
    weld = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                             name1="trunk")  # body2 = world; relpose from qpos0
    weld.solref = (0.004, 1.0)
    model = spec.compile()
    model.opt.timestep = ctrl.mj_model.opt.timestep
    data = mujoco.MjData(model)
    data.qpos[:7] = model.qpos0[:7]
    data.qpos[7:] = ctrl.mj_data.qpos[7:]
    mujoco.mj_forward(model, data)
    ctrl.mj_model, ctrl.mj_data = model, data
    ctrl._ghost_mj_data = mujoco.MjData(model)


def _prepare_standing(ctrl, hold_s: float, on_step=None, limp: bool = False) -> None:
    """prepare_mode "standing" at X, as BoosterRobotPortal runs it: from the
    current pose (limp: the zero pose, a hanging robot in damping mode), 500
    commands 2 ms apart interpolating to prepare_state.joint_pos at
    prepare_state's gains, then that pose held until A (hold_s)."""
    import mujoco

    ps = ctrl.cfg.robot.prepare_state
    kp = np.array(ps.stiffness, dtype=np.float64)
    kd = np.array(ps.damping, dtype=np.float64)
    limit = ctrl.robot.effort_limit.numpy().astype(np.float64)
    model, data = ctrl.mj_model, ctrl.mj_data
    if limp:
        data.qpos[7:] = 0.0
        data.qvel[:] = 0.0
        mujoco.mj_forward(model, data)
    start, goal = data.qpos[7:].copy(), np.array(ps.joint_pos, dtype=np.float64)
    sub = max(1, round(0.002 / model.opt.timestep))
    n_hold = round(hold_s / 0.002)
    for i in range(500 + n_hold):
        target = start + (goal - start) * min(i, 499) / 499
        for _ in range(sub):
            torque = kp * (target - data.qpos[7:]) - kd * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, -limit, limit)
            mujoco.mj_step(model, data)
        if on_step is not None and i % 10 == 9:
            on_step(model, data)


def _lie_down(ctrl, side: str, seed: int, on_step=None) -> None:
    """Drop the robot limp onto its side, random joint angles (bhuman_getup.lie_down)."""
    import mujoco
    from bhuman_getup import lie_down

    model, data = ctrl.mj_model, ctrl.mj_data
    limit = ctrl.robot.effort_limit.numpy().astype(np.float64)

    def step(request) -> None:
        for _ in range(ctrl.decimation):
            torque = request.kp * (request.target - data.qpos[7:]) - request.kd * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, -limit, limit)
            mujoco.mj_step(model, data)

    lie_down(types.SimpleNamespace(model=model, data=data, step=step), side, np.random.default_rng(seed), None,
             (lambda: on_step(model, data)) if on_step is not None else None)


def fell(data) -> bool:
    """kick_table's fall: trunk tilted over 70 deg, or trunk below 0.30 m."""
    return projected_gravity(data.qpos[3:7].astype(np.float32))[2] > -math.cos(math.radians(70)) \
        or data.qpos[2] < 0.30


def run(task: str, schedule=SCHEDULE, handover: bool = False, prepare_s: float = 2.0, on_step=None,
        quiet: bool = False, hang: bool = False, policy_overrides: dict | None = None,
        track: bool = False, lying: str | None = None, seed: int = 0) -> dict:
    """Run task through schedule [(seconds, (vx, vy, wz), label)]. Returns
    {"fell": label or None, "speeds": {label: planar speed m/s}, "stopped": the
    policy's safety stop fired}; with lying also "up_s", when the robot was up (s
    after the policy started, None: never); with track also "tracker" (a Tracker, see
    Tracker.summary) and "policy", the task's policy object."""
    ctrl = make_controller(task, hang=hang, policy_overrides=policy_overrides)
    if lying:
        _lie_down(ctrl, lying, seed, on_step)
        if handover and ctrl.cfg.robot.prepare_mode.strip().lower() != "standing":
            raise ValueError(f"{task} is prepared by a walk: the robot refuses that unless it is upright")
    if handover and ctrl.cfg.robot.prepare_mode.strip().lower() == "standing":
        _prepare_standing(ctrl, prepare_s, on_step, limp=hang)
        if not lying and fell(ctrl.mj_data):
            return {"fell": "prepare", "speeds": {}, "stopped": False}
    elif handover:  # Booster's walk stands the robot first, zero command
        prep = make_controller("k1_walk")
        prep.update_state()
        prep.start()
        for _ in range(round(prepare_s / prep.cfg.policy_dt)):
            prep.update_state()
            prep.ctrl_step(prep.policy_step())
            if on_step is not None:
                on_step(prep.mj_model, prep.mj_data)
        ctrl.mj_data.qpos[:] = prep.mj_data.qpos
        ctrl.mj_data.qvel[:] = prep.mj_data.qvel
        import mujoco

        mujoco.mj_forward(ctrl.mj_model, ctrl.mj_data)
        if fell(ctrl.mj_data):
            return {"fell": "prepare", "speeds": {}, "stopped": False}
    ctrl.update_state()
    ctrl.start()
    result = {"fell": None, "speeds": {}, "stopped": False}
    if lying:
        result["up_s"] = None
    elapsed = 0.0
    tracker = Tracker(ctrl) if track else None
    if track:
        result.update(tracker=tracker, policy=ctrl.policy)
    for seconds, cmd, label in schedule:
        if ctrl.vel_command is not None:
            c = ctrl.vel_command
            c.lin_vel_x, c.lin_vel_y, c.ang_vel_yaw = cmd
        start = ctrl.mj_data.qpos[:2].copy()
        for _ in range(round(seconds / ctrl.cfg.policy_dt)):
            ctrl.update_state()
            targets = ctrl.policy_step()
            if not ctrl.is_running:  # the policy's safety stop
                result.update(fell=label, stopped=True)
                return result
            if tracker is not None:
                tracker.ctrl_step(targets)
            else:
                ctrl.ctrl_step(targets)
            if on_step is not None:
                on_step(ctrl.mj_model, ctrl.mj_data)
            elapsed += ctrl.cfg.policy_dt
            if lying and result["up_s"] is None:
                if getattr(ctrl.policy, "state", "up") != "up":
                    continue
                result["up_s"] = elapsed
            if fell(ctrl.mj_data):
                result["fell"] = label
                return result
        result["speeds"][label] = float(np.linalg.norm(ctrl.mj_data.qpos[:2] - start) / seconds)
        if not quiet:
            print(f"{label:9s} cmd={cmd}  avg planar speed={result['speeds'][label]:.2f} m/s  "
                  f"base z={ctrl.mj_data.qpos[2]:.3f} m")
    return result


class Tracker:
    """Runs ctrl_step one physics step at a time (ctrl_step with decimation 1,
    called decimation times: the same arithmetic) and records, per joint, the
    target, the position and the applied torque at every physics step."""

    def __init__(self, ctrl) -> None:
        self.ctrl = ctrl
        self.names = list(ctrl.robot.cfg.joint_names)
        self.limit = ctrl.robot.effort_limit.numpy().copy()
        jid = [ctrl.mj_model.joint(n).id for n in self.names]
        self.range = ctrl.mj_model.jnt_range[jid].copy()
        self.targets, self.q, self.tau = [], [], []

    def ctrl_step(self, targets) -> None:
        ctrl, n = self.ctrl, self.ctrl.decimation
        target = targets.cpu().numpy().copy()
        ctrl.decimation = 1
        try:
            for _ in range(n):
                ctrl.ctrl_step(targets)
                self.targets.append(target)
                self.q.append(ctrl.mj_data.qpos[7:].copy())
                self.tau.append(ctrl.mj_data.ctrl.copy())
        finally:
            ctrl.decimation = n

    def summary(self) -> dict:
        """{joint: {"rms", "max" (|q - target|, rad; rms over the samples from
        the first to the last time the target left its starting value, max over
        the whole run), "range_margin" (closest q to a range end, rad),
        "tau_max", "tau_limit" (N m), "saturated" (fraction of steps at the
        limit)}}."""
        if not self.targets:
            return {}
        target, q, tau = np.array(self.targets), np.array(self.q), np.array(self.tau)
        err = q - target
        out = {}
        for j, name in enumerate(self.names):
            moved = np.flatnonzero(np.abs(target[:, j] - target[0, j]) > 1e-6)
            window = err[moved[0]:moved[-1] + 1, j] if len(moved) else err[:, j]
            out[name] = {
                "rms": float(np.sqrt(np.mean(window ** 2))),
                "max": float(np.abs(err[:, j]).max()),
                "range_margin": float(min(q[:, j].min() - self.range[j, 0],
                                          self.range[j, 1] - q[:, j].max())),
                "tau_max": float(np.abs(tau[:, j]).max()),
                "tau_limit": float(self.limit[j]),
                "saturated": float(np.mean(np.abs(tau[:, j]) >= self.limit[j] - 1e-6)),
            }
        return out


def print_track(track: dict) -> None:
    print(f"{'joint':30s} {'rms err':>8s} {'max err':>8s} {'range':>7s} {'|tau|max':>9s} "
          f"{'limit':>6s} {'sat %':>6s}")
    for name, t in track.items():
        print(f"{name:30s} {t['rms']:8.4f} {t['max']:8.4f} {t['range_margin']:7.3f} "
              f"{t['tau_max']:9.2f} {t['tau_limit']:6.1f} {100 * t['saturated']:6.2f}")


def _parse_set(items: list[str]) -> dict:
    import ast

    out = {}
    for item in items:
        key, _, value = item.partition("=")
        try:
            out[key] = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            out[key] = value
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", help="a booster_deploy task (--list to see them)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--handover", action="store_true",
                   help="start from Booster's k1_walk standing, as the robot does")
    p.add_argument("--prepare-s", type=float, default=2.0)
    p.add_argument("--hang", action="store_true",
                   help="weld the trunk 1 m up, feet off the ground (a robot on a gantry)")
    p.add_argument("--lying", choices=("front", "back", "left", "right"),
                   help="start limp on the floor, on this side (a get-up task)")
    p.add_argument("--seed", type=int, default=0, help="--lying: the random joint angles and heading")
    p.add_argument("--track", action="store_true",
                   help="print per-joint tracking error, range margin and peak torque")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="set a policy cfg field, e.g. --set amplitude_scale=0.3 --set joints=legs")
    p.add_argument("--seconds", type=float,
                   help="run this long at a zero command instead of the walk schedule "
                        "(default for a task whose policy has duration_s: that + 2 s)")
    p.add_argument("--video", help="write an mp4 here")
    args = p.parse_args()
    if args.list or not args.task:
        print("\n".join(load_tasks()))
        return 0

    frames, renderer = [], {}

    def film(model, data) -> None:
        import mujoco

        if "r" not in renderer:
            renderer["r"] = mujoco.Renderer(model, 480, 640)
            cam = renderer["cam"] = mujoco.MjvCamera()
            cam.distance, cam.elevation, cam.azimuth = 2.2, -15, 135
        renderer["n"] = renderer.get("n", 0) + 1
        if renderer["n"] % 2 == 0:  # 25 fps
            renderer["cam"].lookat[:] = data.qpos[:3]
            renderer["r"].update_scene(data, renderer["cam"])
            frames.append(renderer["r"].render())

    overrides = _parse_set(args.set)
    seconds = args.seconds
    if seconds is None:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):  # run() builds and prints it again
            policy = make_controller(args.task, policy_overrides=overrides).policy
        if hasattr(policy, "duration_s"):
            seconds = policy.duration_s + 2.0
    schedule = SCHEDULE if seconds is None else [(seconds, (0.0, 0.0, 0.0), "run")]
    if args.lying:
        schedule = [(8.0, (0.0, 0.0, 0.0), "get up"), *schedule]
    r = run(args.task, schedule, handover=args.handover, prepare_s=args.prepare_s,
            on_step=film if args.video else None, hang=args.hang, policy_overrides=overrides,
            track=args.track, lying=args.lying, seed=args.seed)
    if args.lying:
        print("never up" if r["up_s"] is None else f"up {r['up_s']:.2f} s after A")
    if "tracker" in r:
        print_track(r["tracker"].summary())
    if r["fell"]:
        print(f"FELL during '{r['fell']}'" + (" (policy safety stop)" if r["stopped"] else ""))
    if args.video:
        import imageio.v2 as imageio

        Path(args.video).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimwrite(args.video, frames, fps=25)
        print(f"wrote {args.video}")
    return int(bool(r["fell"]))


if __name__ == "__main__":
    raise SystemExit(main())
