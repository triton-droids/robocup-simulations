"""Rehearse a booster_deploy task in MuJoCo, headless, as the robot runs it.

booster_deploy's own MuJoCo mode (scripts/deploy.py --mujoco) needs a
window and typed commands. This drives the same controller and policy code
(booster_deploy's MujocoController) from a command schedule, with no window,
and reports falls and speeds. Use it on any task before it goes on the
robot.

--handover copies what the robot does with prepare_mode "walking": Booster's
k1_walk stands the robot for --prepare-s seconds with a zero command, then
the task takes over from that state (the A button). Without it the task
starts from its own default pose.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_bhuman_walk --handover
    PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_walk --video runs/deploy/k1_walk.mp4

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


def make_controller(task: str):
    """A MujocoController for task, on booster/assets' K1, typed commands off."""
    from copy import deepcopy

    registry = load_tasks()  # first: it puts booster_deploy on the path
    from booster_deploy.controllers.mujoco_controller import MujocoController

    cfg = deepcopy(registry[task])
    cfg.robot.mjcf_path = str(MJCF)
    controller = MujocoController(cfg)
    controller.update_vel_command = lambda: None  # commands come from the schedule
    return controller


def fell(data) -> bool:
    """kick_table's fall: trunk tilted over 70 deg, or trunk below 0.30 m."""
    return projected_gravity(data.qpos[3:7].astype(np.float32))[2] > -math.cos(math.radians(70)) \
        or data.qpos[2] < 0.30


def run(task: str, schedule=SCHEDULE, handover: bool = False, prepare_s: float = 2.0, on_step=None,
        quiet: bool = False) -> dict:
    """Run task through schedule [(seconds, (vx, vy, wz), label)]. Returns
    {"fell": label or None, "speeds": {label: planar speed m/s}, "stopped": the
    policy's safety stop fired}."""
    ctrl = make_controller(task)
    if handover:  # Booster's walk stands the robot first, zero command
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
            ctrl.ctrl_step(targets)
            if on_step is not None:
                on_step(ctrl.mj_model, ctrl.mj_data)
            if fell(ctrl.mj_data):
                result["fell"] = label
                return result
        result["speeds"][label] = float(np.linalg.norm(ctrl.mj_data.qpos[:2] - start) / seconds)
        if not quiet:
            print(f"{label:9s} cmd={cmd}  avg planar speed={result['speeds'][label]:.2f} m/s  "
                  f"base z={ctrl.mj_data.qpos[2]:.3f} m")
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--task", help="a booster_deploy task (--list to see them)")
    p.add_argument("--list", action="store_true")
    p.add_argument("--handover", action="store_true",
                   help="start from Booster's k1_walk standing, as the robot does")
    p.add_argument("--prepare-s", type=float, default=2.0)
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

    r = run(args.task, handover=args.handover, prepare_s=args.prepare_s,
            on_step=film if args.video else None)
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
