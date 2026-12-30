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

    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_bhuman_walk --handover
    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_walk --video runs/deploy/k1_walk.mp4
    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_sysid_chirp \
        --handover --hang --track

A kick task (k1_kick_blind) gets a ball and a kick script instead of the
walk schedule. --script is a list of steps, run in order:

  stand:S             zero command for S seconds
  walk:VX,VY,WZ:S     that velocity command for S seconds
  kick:S              press k (the remote's Y), zero command, run S seconds
  estop:S             the operator's emergency stop: the policy is stopped at
                      once and the motors go to damping (what the robot's
                      damping mode does: no stiffness, the task's joint
                      damping), for S seconds; the run ends there

The ball (the policy's size) is put where the kick expects it on the step
the kick starts, as a person places it before pressing k, plus --ball-error
(m, robot frame). Each kick reports the ball's travel, peak speed and
direction against the one the kick aims for. --ankle-linkage cuts the ankle
torques to what the K1's two-motor linkage gives (k1_ankle.py), as training
did.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_kick_blind --handover \
        --ankle-linkage --script "stand:2 kick:4 walk:0.6,0,0:3 stand:1.5 kick:8 kick:4 estop:2"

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


def make_controller(task: str, hang: bool = False, policy_overrides: dict | None = None,
                    ball_radius: float | None = None, ankle_linkage: bool = False):
    """A MujocoController for task, on booster/assets' K1, typed commands off.
    hang: the trunk welded to the world at the model's own pose (1 m up).
    policy_overrides: {field: value} set on the task's policy cfg first.
    ball_radius: add a ball of that radius (k1_mjlab/ball.py), parked.
    ankle_linkage: cut the ankle torques as the K1's linkage does.
    press_kick() makes the controller's kick_requested() true once, as the
    remote's Y does on the robot."""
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
    pressed = {"kick": False}

    def kick_requested() -> bool:
        was, pressed["kick"] = pressed["kick"], False
        return was

    controller.kick_requested = kick_requested
    controller.press_kick = lambda: pressed.update(kick=True)
    if hang or ball_radius is not None:
        _rebuild(controller, hang, ball_radius)
    if ankle_linkage:
        _cut_ankles(controller)
    return controller


def _rebuild(ctrl, hang: bool, ball_radius: float | None) -> None:
    """Replace ctrl's model. hang: the trunk welded to the world at qpos0
    (the MJCF's trunk pose); the free joint stays, so qpos and qvel keep their
    layout, and the weld (time constant 4 ms) holds the trunk within a few mm.
    ball_radius: a ball after the robot (its joint after the robot's), parked."""
    import mujoco

    spec = mujoco.MjSpec.from_file(ctrl.robot.cfg.mjcf_path)
    if hang:
        weld = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                                 name1="trunk")  # body2 = world; relpose from qpos0
        weld.solref = (0.004, 1.0)
    if ball_radius is not None:
        from k1_mjlab.ball import BALL_SIZES, ball_spec

        mass = {r: m for r, m in BALL_SIZES.values()}.get(round(ball_radius, 3))
        spec.attach(ball_spec(ball_radius, mass), frame=spec.worldbody.add_frame())
    model = spec.compile()
    model.opt.timestep = ctrl.mj_model.opt.timestep
    data = mujoco.MjData(model)
    n = ctrl._nq
    data.qpos[:7] = model.qpos0[:7] if hang else ctrl.mj_data.qpos[:7]
    data.qpos[7:n] = ctrl.mj_data.qpos[7:n]
    mujoco.mj_forward(model, data)
    ctrl.mj_model, ctrl.mj_data = model, data
    ctrl._ghost_mj_data = mujoco.MjData(model)


def _cut_ankles(ctrl) -> None:
    """ctrl_step with the ankle torques limited by the linkage (k1_ankle.py)
    after the effort clip, at every physics step."""
    import mujoco
    from k1_ankle import limit_torques

    names = list(ctrl.robot.cfg.joint_names)

    def ctrl_step(dof_targets) -> None:
        target = dof_targets.cpu().numpy()
        kp, kd = ctrl.robot.joint_stiffness.numpy(), ctrl.robot.joint_damping.numpy()
        limit = ctrl.robot.effort_limit.numpy()
        m, d, n, v = ctrl.mj_model, ctrl.mj_data, ctrl._nq, ctrl._nv
        for _ in range(ctrl.decimation):
            q, qd = d.qpos[7:n].astype(np.float32), d.qvel[6:v].astype(np.float32)
            tau = np.clip(kp * (target - q) - kd * qd, -limit, limit)
            d.ctrl[:] = limit_torques(tau, q, names)
            mujoco.mj_step(m, d)

    ctrl.ctrl_step = ctrl_step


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


def fell(data) -> bool:
    """kick_table's fall: trunk tilted over 70 deg, or trunk below 0.30 m."""
    return projected_gravity(data.qpos[3:7].astype(np.float32))[2] > -math.cos(math.radians(70)) \
        or data.qpos[2] < 0.30


def run(task: str, schedule=SCHEDULE, handover: bool = False, prepare_s: float = 2.0, on_step=None,
        quiet: bool = False, hang: bool = False, policy_overrides: dict | None = None,
        track: bool = False, ball: bool = False, ball_error=(0.0, 0.0),
        ankle_linkage: bool = False) -> dict:
    """Run task through schedule [(seconds, command, label)]; a command is
    (vx, vy, wz), "kick" (press k, zero command) or "estop" (see the module
    docstring). Returns {"fell": label or None, "speeds": {label: planar speed
    m/s}, "stopped": the policy's safety stop fired, "kicks": [one dict per
    kick], "estop": a dict or None}; with track also "tracker" (a Tracker,
    see Tracker.summary) and "policy", the task's policy object. ball: a ball
    of the policy's size, placed where each kick expects it (+ ball_error,
    m, robot heading frame)."""
    radius = None
    if ball:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            radius = make_controller(task, policy_overrides=policy_overrides).policy.ball_radius
    ctrl = make_controller(task, hang=hang, policy_overrides=policy_overrides, ball_radius=radius,
                           ankle_linkage=ankle_linkage)
    if handover and ctrl.cfg.robot.prepare_mode.strip().lower() == "standing":
        _prepare_standing(ctrl, prepare_s, on_step, limp=hang)
        if fell(ctrl.mj_data):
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
        ctrl.mj_data.qpos[:ctrl._nq] = prep.mj_data.qpos
        ctrl.mj_data.qvel[:ctrl._nv] = prep.mj_data.qvel
        import mujoco

        mujoco.mj_forward(ctrl.mj_model, ctrl.mj_data)
        if fell(ctrl.mj_data):
            return {"fell": "prepare", "speeds": {}, "stopped": False}
    ctrl.update_state()
    ctrl.start()
    result = {"fell": None, "speeds": {}, "stopped": False, "kicks": [], "estop": None}
    tracker = Tracker(ctrl) if track else None
    if track:
        result.update(tracker=tracker, policy=ctrl.policy)
    balls = _Balls(ctrl, ball_error) if radius is not None else None
    for seconds, cmd, label in schedule:
        if cmd == "estop":
            result["estop"] = _estop(ctrl, seconds, label, on_step, quiet)
            break
        if cmd == "kick":
            ctrl.press_kick()
        if ctrl.vel_command is not None:
            c = ctrl.vel_command
            c.lin_vel_x, c.lin_vel_y, c.ang_vel_yaw = (0.0, 0.0, 0.0) if cmd == "kick" else cmd
        start = ctrl.mj_data.qpos[:2].copy()
        for _ in range(round(seconds / ctrl.cfg.policy_dt)):
            ctrl.update_state()
            targets = ctrl.policy_step()
            if not ctrl.is_running:  # the policy's safety stop
                result.update(fell=label, stopped=True)
                break
            if balls is not None:
                balls.after_policy_step()
            if tracker is not None:
                tracker.ctrl_step(targets)
            else:
                ctrl.ctrl_step(targets)
            if balls is not None:
                balls.after_physics()
            if on_step is not None:
                on_step(ctrl.mj_model, ctrl.mj_data)
            if fell(ctrl.mj_data):
                result["fell"] = label
                break
        if result["fell"]:
            break
        result["speeds"][label] = float(np.linalg.norm(ctrl.mj_data.qpos[:2] - start) / seconds)
        if not quiet:
            print(f"{label:16s} cmd={cmd}  avg planar speed={result['speeds'][label]:.2f} m/s  "
                  f"base z={ctrl.mj_data.qpos[2]:.3f} m")
    if balls is not None:
        result["kicks"] = balls.finish()
        if not quiet:
            for k in result["kicks"]:
                print(f"kick {k['n']}: ball travelled {k['travel']:.2f} m, peak {k['peak_speed']:.2f} m/s, "
                      f"direction {k['direction']:+.1f} deg from the heading (aimed {k['aimed']:+.1f}), "
                      f"re-steps before it {k['resteps']}, feet {k['stance_dx']:+.3f} m front/back at its start")
    return result


class _Balls:
    """Puts the ball where each kick expects it, on the step the kick starts,
    and measures where it goes."""

    def __init__(self, ctrl, error) -> None:
        self.ctrl, self.error = ctrl, np.asarray(error, float)
        self.q = ctrl._nq  # the ball's free joint comes after the robot's
        self.v = ctrl._nv
        self.kicks: list[dict] = []
        self.resteps = 0

    def after_policy_step(self) -> None:
        import mujoco

        p = self.ctrl.policy
        if p.state == "restep" and getattr(self, "_last_state", "") != "restep":
            self.resteps += 1
        self._last_state = p.state
        if not p.kick_started:
            return
        self._close()
        d = self.ctrl.mj_data
        w, x, y, z = d.qpos[3:7]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        ball = p.kick_ball_w.numpy().astype(float)
        c, s = math.cos(yaw), math.sin(yaw)
        ball[:2] += (c * self.error[0] - s * self.error[1], s * self.error[0] + c * self.error[1])
        d.qpos[self.q:self.q + 7] = np.concatenate([ball, [1.0, 0.0, 0.0, 0.0]])
        d.qvel[self.v:self.v + 6] = 0.0
        mujoco.mj_forward(self.ctrl.mj_model, d)
        self.kicks.append({"n": len(self.kicks) + 1, "start": ball[:2].copy(), "yaw": yaw, "peak_speed": 0.0,
                           "aimed": math.degrees(p.kick_bearing + p.aim), "resteps": self.resteps,
                           # the feet's front/back offset as the kick starts (0 = the default stance)
                           "stance_dx": p.stance_error() + p.clip_stance_dx})
        self.resteps = 0

    def after_physics(self) -> None:
        if self.kicks:
            k = self.kicks[-1]
            k["peak_speed"] = max(k["peak_speed"], float(np.linalg.norm(self.ctrl.mj_data.qvel[self.v:self.v + 2])))

    def _close(self) -> None:
        if self.kicks and "travel" not in self.kicks[-1]:
            k = self.kicks[-1]
            moved = self.ctrl.mj_data.qpos[self.q:self.q + 2] - k["start"]
            k["travel"] = float(np.linalg.norm(moved))
            k["direction"] = math.degrees(math.remainder(math.atan2(moved[1], moved[0]) - k["yaw"], 2 * math.pi))

    def finish(self) -> list[dict]:
        self._close()
        return self.kicks


def _estop(ctrl, seconds: float, label: str, on_step, quiet: bool) -> dict:
    """The operator's emergency stop, as BoosterRobotPortal handles it: the
    policy is stopped (safety_stop) and the robot goes to damping. Booster's
    damping mode is approximated by zero stiffness and the task's joint
    damping. Returns what the policy was doing, and the trunk afterwards."""
    import mujoco

    policy_state = getattr(ctrl.policy, "state", "")
    ctrl.safety_stop()
    stepped = False
    try:  # nothing may run the policy after the stop
        ctrl.policy_step()
        stepped = True
    except RuntimeError:
        pass
    m, d, n, v = ctrl.mj_model, ctrl.mj_data, ctrl._nq, ctrl._nv
    kd = ctrl.robot.joint_damping.numpy().astype(float)
    limit = ctrl.robot.effort_limit.numpy().astype(float)
    z0, tilt = float(d.qpos[2]), 0.0
    for i in range(round(seconds / m.opt.timestep)):
        d.ctrl[:] = np.clip(-kd * d.qvel[6:v], -limit, limit)
        mujoco.mj_step(m, d)
        tilt = max(tilt, math.degrees(math.acos(max(-1.0, min(1.0, -projected_gravity(
            d.qpos[3:7].astype(np.float32))[2])))))
        if on_step is not None and i % ctrl.decimation == 0:
            on_step(m, d)
    out = {"label": label, "policy_state": policy_state, "policy_ran_after": stepped,
           "trunk_z_before": z0, "trunk_z_after": float(d.qpos[2]), "max_tilt_deg": tilt}
    if not quiet:
        print(f"{label:16s} e-stop while '{policy_state}': policy stopped "
              f"({'STILL RAN' if stepped else 'no further steps'}), damping {seconds:.1f} s: "
              f"trunk z {z0:.2f} -> {d.qpos[2]:.2f} m, tilt up to {tilt:.0f} deg")
    return out


def parse_script(text: str) -> list:
    """--script "stand:2 walk:0.5,0,0:3 kick:6 estop:2" -> a run() schedule."""
    out = []
    for i, step in enumerate(text.split()):
        parts = step.split(":")
        kind = parts[0]
        if kind == "stand" and len(parts) == 2:
            out.append((float(parts[1]), (0.0, 0.0, 0.0), f"{i + 1} stand"))
        elif kind == "walk" and len(parts) == 3:
            cmd = tuple(float(x) for x in parts[1].split(","))
            if len(cmd) != 3:
                raise ValueError(f"{step}: walk:VX,VY,WZ:SECONDS")
            out.append((float(parts[2]), cmd, f"{i + 1} walk"))
        elif kind in ("kick", "estop") and len(parts) == 2:
            out.append((float(parts[1]), kind, f"{i + 1} {kind}"))
        else:
            raise ValueError(f"bad step {step!r}: stand:S, walk:VX,VY,WZ:S, kick:S or estop:S")
    return out


KICK_SCRIPT = ("stand:2 kick:4 walk:0.6,0,0:3 stand:1.5 kick:8 kick:4 "
               "walk:0.4,0,0.4:3 stand:1.5 kick:8 kick:4 walk:0.5,0,0:2 stand:2")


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
                self.q.append(ctrl.mj_data.qpos[7:ctrl._nq].copy())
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
    p.add_argument("--track", action="store_true",
                   help="print per-joint tracking error, range margin and peak torque")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="set a policy cfg field, e.g. --set amplitude_scale=0.3 --set joints=legs")
    p.add_argument("--seconds", type=float,
                   help="run this long at a zero command instead of the walk schedule "
                        "(default for a task whose policy has duration_s: that + 2 s)")
    p.add_argument("--video", help="write an mp4 here")
    p.add_argument("--script", help="kick tasks: steps to run (see the module docstring); "
                                    f"default {KICK_SCRIPT!r}")
    p.add_argument("--ball-error", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX", "DY"),
                   help="kick tasks: ball placed this far from the kick's spot (m, ahead, left)")
    p.add_argument("--ankle-linkage", action="store_true",
                   help="cut the ankle torques to the K1's two-motor linkage (k1_ankle.py)")
    args = p.parse_args()
    if args.list or not args.task:
        print("\n".join(load_tasks()))
        return 0

    frames, renderer = [], {}

    def film(model, data) -> None:
        import mujoco

        if renderer.get("model") is not model:  # the handover's model differs (no ball)
            renderer["model"] = model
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
        kick_task = hasattr(policy, "kick_bearing")
    else:
        kick_task = False
    if args.script or (kick_task and args.seconds is None):
        schedule = parse_script(args.script or KICK_SCRIPT)
    else:
        schedule = SCHEDULE if seconds is None else [(seconds, (0.0, 0.0, 0.0), "run")]
    r = run(args.task, schedule, handover=args.handover, prepare_s=args.prepare_s,
            on_step=film if args.video else None, hang=args.hang, policy_overrides=overrides,
            track=args.track, ball=kick_task, ball_error=args.ball_error,
            ankle_linkage=args.ankle_linkage)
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
