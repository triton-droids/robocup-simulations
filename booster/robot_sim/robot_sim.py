"""A simulated K1 for rehearsing deploy.py on the Mac exactly as on the robot.

Terminal A runs this: the robot. A MuJoCo K1 (booster/assets/K1) plus a size 3 ball, in
real time (physics 500 Hz), behind what Booster's firmware offers booster_deploy:

  /low_state            published at 500 Hz: imu_state.rpy / gyro, motor_state_serial q /
                        dq / tau_est (no position: the robot has none either)
  /joint_ctrl           LowCmd, applied per motor in Custom mode as
                        kp (q* - q) + kd (dq* - dq) + tau, clipped to the motors' limits,
                        the ankles cut by the two-motor linkage (k1_ankle.py)
  booster_rpc_service   api 2000 changes the mode, 2018 returns {"current_mode": ...}

Modes:
  PREP (1)    holds Booster's stand pose (K1_CFG.prepare_state); the robot starts here, as
              after LT+Start
  CUSTOM (3)  booster_deploy's LowCmd; only from PREP or DAMP, as on the robot
  DAMP (0)    no stiffness, joint damping only
  WALK (2)    Booster's walk (k1_walk.pt) with a zero command: it stands

Terminal B is the ssh shell: `source booster/robot_sim/env.sh`, then the robot's command,
e.g. `python scripts/deploy.py --task k1_kick_blind --exit-mode damping --max-speed 0.3
--max-yaw 0.5`. Keys in this terminal are the robot side's, not the operator's:

  b          a person places the ball where the kick expects it, in front of the robot
  Backspace  LT+Back on the remote: the hardware emergency stop, DAMP at once
  p          LT+Start: back to PREP (on the robot, lifting it and standing it up)
  Ctrl-C     power off

Not modelled: PROTECT mode on a fall, IMU drift, sensor noise, the remote.

    booster/robot_sim/robot_sim.sh [--hang] [--ball-error DX DY] [--no-ankle-linkage]
"""

from __future__ import annotations

import argparse
import json
import math
import select
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE / "shim"), str(HERE.parent / "booster_deploy")]

import mujoco  # noqa: E402

import robot_bus  # noqa: E402
from k1_contract import DECIMATION, JOINTS, KD, KP, MJCF, POLICY_DT  # noqa: E402
from k1_walk import INIT_BASE  # noqa: E402

PREP, WALK, CUSTOM, DAMP = 1, 2, 3, 0
MODE_NAMES = {DAMP: "DAMP", PREP: "PREP", WALK: "WALK", CUSTOM: "CUSTOM"}
API_CHANGE_MODE, API_GET_STATUS = 2000, 2018
CLIP = HERE.parent / "booster_deploy" / "tasks" / "k1_kick" / "models" / "kick_R_p000_t01_swing15.npz"
SUBSCRIBER_TIMEOUT_S = 1.0
PREP_RAMP_S = 1.0


def _robot_cfg():
    from booster_deploy.robots.k1 import K1_CFG

    assert list(K1_CFG.joint_names) == JOINTS, "K1_CFG and the MJCF disagree on the joint order"
    return K1_CFG


def rpy_from_quat(w: float, x: float, y: float, z: float) -> list[float]:
    """Roll, pitch, yaw (rad) with quat = Rz(yaw) Ry(pitch) Rx(roll), as the IMU reports
    them and booster_deploy's quat_from_euler_xyz reads them."""
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return [roll, pitch, yaw]


def nominal_ball(clip: Path = CLIP) -> tuple[np.ndarray, float, float]:
    """Where the blind kick expects the ball, (x ahead, y left) of the trunk in its heading
    frame (m); the ball radius (m); the kick's bearing from the heading (rad)."""
    z = np.load(clip)
    trunk = list(z["body_names"]).index("trunk")
    w, x, y, qz = z["body_quat_w"][0, trunk]
    yaw0 = rpy_from_quat(w, x, y, qz)[2]
    d = z["ball_pos_w"][:2] - z["body_pos_w"][0, trunk, :2]
    c, s = math.cos(yaw0), math.sin(yaw0)
    return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]]), float(z["ball_radius"]), float(z["kick_bearing"])


class Robot:
    """The simulated K1 and its firmware, without a window (step() advances 2 ms)."""

    def __init__(self, hang: bool = False, ankle_linkage: bool = True, ball_error=(0.0, 0.0),
                 port: int = robot_bus.ROBOT_PORT, log=print) -> None:
        from k1_mjlab.ball import BALL_SIZES, ball_spec

        self.log = log
        cfg = _robot_cfg()
        self.n = len(JOINTS)
        self.limit = np.array(cfg.effort_limit, float)
        self.damp_kd = np.array(cfg.joint_damping, float)
        self.prep_pos = np.array(cfg.prepare_state.joint_pos, float)
        self.prep_kp = np.array(cfg.prepare_state.stiffness, float)
        self.prep_kd = np.array(cfg.prepare_state.damping, float)
        self.ankle_linkage = ankle_linkage

        self.ball_b, radius, self.kick_bearing = nominal_ball()
        self.ball_error = np.asarray(ball_error, float)
        spec = mujoco.MjSpec.from_file(str(MJCF))
        if hang:
            weld = spec.add_equality(type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY,
                                     name1="trunk")  # held at qpos0, the MJCF's trunk pose
            weld.solref = (0.004, 1.0)
        mass = {round(r, 3): m for r, m in BALL_SIZES.values()}[round(radius, 3)]
        spec.attach(ball_spec(radius, mass), frame=spec.worldbody.add_frame())
        self.model = spec.compile()
        self.model.opt.timestep = POLICY_DT / DECIMATION
        self.data = mujoco.MjData(self.model)
        self.nq, self.nv = 7 + self.n, 6 + self.n
        self.data.qpos[:7] = self.model.qpos0[:7] if hang else INIT_BASE
        self.data.qpos[7:self.nq] = np.array(cfg.default_joint_pos, float)
        mujoco.mj_forward(self.model, self.data)
        self.radius = radius

        self.cmd_q = np.zeros(self.n)
        self.cmd_dq = np.zeros(self.n)
        self.cmd_tau = np.zeros(self.n)
        self.cmd_kp = np.zeros(self.n)
        self.cmd_kd = np.zeros(self.n)
        self.tau = np.zeros(self.n)
        self.walk = None
        self.walk_target = None
        self.step_count = 0
        self.mode = DAMP
        self._set_mode(PREP, "power on, standing (as after LT+Start)")

        self.sock = robot_bus.open_socket_at(port)
        self.subscribers: dict[str, dict[tuple, float]] = {}
        self.ball_track: dict | None = None

    # --- firmware ------------------------------------------------------------

    def _set_mode(self, mode: int, why: str = "") -> None:
        if mode == PREP:
            self._prep_from = self.data.qpos[7:self.nq].copy()
            self._prep_t0 = self.data.time
        if mode == WALK:
            from k1_walk import K1WalkPolicy

            if self.walk is None:
                self.walk = K1WalkPolicy()
            self.walk.reset()
            self.walk_target = None
        if mode != self.mode:
            self.log(f"[robot] mode {MODE_NAMES[self.mode]} -> {MODE_NAMES[mode]}" + (f" ({why})" if why else ""))
        self.mode = mode

    def change_mode(self, mode: int) -> tuple[int, str]:
        """booster_rpc_service api 2000. (status, body); status 0 is success."""
        if mode not in MODE_NAMES:
            return 400, json.dumps({"error": f"unknown mode {mode}"})
        if mode == CUSTOM and self.mode not in (PREP, DAMP, CUSTOM):
            return 400, json.dumps({"error": "Custom mode only from PREP or DAMP"})
        self._set_mode(mode, "requested over booster_rpc_service")
        return 0, ""

    def handle_rpc(self, api_id: int, body: str) -> tuple[int, str]:
        if api_id == API_CHANGE_MODE:
            return self.change_mode(int(json.loads(body or "{}").get("mode", -1)))
        if api_id == API_GET_STATUS:
            return 0, json.dumps({"current_mode": self.mode})
        return 404, json.dumps({"error": f"api {api_id} is not simulated"})

    def apply_low_cmd(self, wire: dict) -> None:
        motors = wire["motor_cmd"]
        if len(motors) != self.n:
            return
        for i, m in enumerate(motors):
            self.cmd_q[i], self.cmd_dq[i], self.cmd_tau[i] = m["q"], m["dq"], m["tau"]
            self.cmd_kp[i], self.cmd_kd[i] = m["kp"], m["kd"]

    def _torques(self) -> np.ndarray:
        q = self.data.qpos[7:self.nq]
        dq = self.data.qvel[6:self.nv]
        if self.mode == CUSTOM:
            tau = self.cmd_kp * (self.cmd_q - q) + self.cmd_kd * (self.cmd_dq - dq) + self.cmd_tau
        elif self.mode == PREP:
            a = min((self.data.time - self._prep_t0) / PREP_RAMP_S, 1.0)
            target = (1 - a) * self._prep_from + a * self.prep_pos
            tau = self.prep_kp * (target - q) - self.prep_kd * dq
        elif self.mode == WALK:
            if self.step_count % DECIMATION == 0 or self.walk_target is None:
                self.walk_target = self.walk.step(self.data, (0.0, 0.0, 0.0))
            tau = KP * (self.walk_target - q) - KD * dq
        else:  # DAMP
            tau = -self.damp_kd * dq
        tau = np.clip(tau, -self.limit, self.limit)
        if self.ankle_linkage:
            from k1_ankle import limit_torques

            tau = limit_torques(tau, q, JOINTS)
        return tau

    def step(self) -> None:
        """2 ms: commands in, physics, /low_state out."""
        self.serve()
        self.tau = self._torques()
        self.data.ctrl[:] = self.tau
        mujoco.mj_step(self.model, self.data)
        self.step_count += 1
        self.publish_low_state()
        self._track_ball()

    # --- the wire ------------------------------------------------------------

    def serve(self) -> None:
        while True:
            packet, addr = robot_bus.receive(self.sock)
            if packet is None:
                return
            kind = packet[0]
            if kind == "sub":
                self.subscribers.setdefault(packet[1], {})[addr] = time.monotonic()
            elif kind == "pub" and packet[1] == "/joint_ctrl":
                self.apply_low_cmd(packet[2])
            elif kind == "rpc":
                status, body = self.handle_rpc(packet[2], packet[3])
                robot_bus.send(self.sock, ("rpc", packet[1], status, body), addr)
            elif kind == "ping":
                robot_bus.send(self.sock, ("pong", {"publishes": ["/low_state"], "subscribes": ["/joint_ctrl"],
                                                    "services": ["booster_rpc_service"]}), addr)

    def low_state(self) -> dict:
        d = self.data
        q, dq = d.qpos[7:self.nq], d.qvel[6:self.nv]
        return {
            "imu_state": {"rpy": rpy_from_quat(*d.qpos[3:7]), "gyro": d.qvel[3:6].tolist(),  # body frame
                          "acc": [0.0, 0.0, 9.81]},
            "motor_state_parallel": [],
            "motor_state_serial": [
                {"mode": 0, "q": float(q[i]), "dq": float(dq[i]), "ddq": 0.0, "tau_est": float(self.tau[i]),
                 "temperature": 40, "lost": 0} for i in range(self.n)],
        }

    def publish_low_state(self) -> None:
        subs = self.subscribers.get("/low_state")
        if not subs:
            return
        now = time.monotonic()
        packet = ("msg", "/low_state", self.low_state())
        for addr, seen in list(subs.items()):
            if now - seen > SUBSCRIBER_TIMEOUT_S:
                del subs[addr]
            else:
                robot_bus.send(self.sock, packet, addr)

    # --- the robot side's keys -----------------------------------------------

    def heading(self) -> float:
        return rpy_from_quat(*self.data.qpos[3:7])[2]

    def place_ball(self) -> None:
        """A person puts the ball where the blind kick expects it."""
        yaw = self.heading()
        c, s = math.cos(yaw), math.sin(yaw)
        b = self.ball_b + self.ball_error
        x = self.data.qpos[0] + c * b[0] - s * b[1]
        y = self.data.qpos[1] + s * b[0] + c * b[1]
        self.data.qpos[self.nq:self.nq + 7] = [x, y, self.radius, 1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self.nv:self.nv + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self.ball_track = {"start": np.array([x, y]), "yaw": yaw, "peak": 0.0}
        self.log(f"[robot] ball placed {b[0]:.2f} m ahead of the trunk, {-b[1]:.2f} m to its right")

    def _track_ball(self) -> None:
        """Report a kicked ball 1 s after it starts to move: peak speed, direction, distance so far."""
        t = self.ball_track
        if t is None:
            return
        speed = float(np.linalg.norm(self.data.qvel[self.nv:self.nv + 2]))
        t["peak"] = max(t["peak"], speed)
        if speed > 0.3 and "moved_at" not in t:
            t["moved_at"] = self.data.time
        if "moved_at" in t and self.data.time - t["moved_at"] >= 1.0:
            moved = self.data.qpos[self.nq:self.nq + 2] - t["start"]
            direction = math.degrees(math.remainder(math.atan2(moved[1], moved[0]) - t["yaw"], 2 * math.pi))
            self.log(f"[robot] ball kicked: peak {t['peak']:.2f} m/s, {direction:+.1f} deg from the heading "
                     f"(the kick aims {math.degrees(self.kick_bearing):+.1f}), {np.linalg.norm(moved):.2f} m "
                     "in its first second")
            self.ball_track = None

    def key(self, ch: str) -> None:
        if ch == "b":
            self.place_ball()
        elif ch in ("\x7f", "\b"):
            self._set_mode(DAMP, "LT+Back: hardware emergency stop")
        elif ch == "p":
            self._set_mode(PREP, "LT+Start")

    def trunk_report(self) -> str:
        roll, pitch, _ = rpy_from_quat(*self.data.qpos[3:7])
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(roll) * math.cos(pitch)))))
        return f"trunk z {self.data.qpos[2]:.2f} m, tilt {tilt:.0f} deg"

    def close(self) -> None:
        self.sock.close()


class Keys:
    """Single key presses from this terminal (cbreak, no Enter), as booster_deploy reads its own."""

    def __init__(self) -> None:
        self.old = None
        if sys.stdin.isatty():
            import termios
            import tty

            self.old = termios.tcgetattr(sys.stdin.fileno())
            tty.setcbreak(sys.stdin.fileno())

    def poll(self) -> str | None:
        if select.select([sys.stdin], [], [], 0)[0]:
            ch = sys.stdin.read(1)
            return ch or None
        return None

    def restore(self) -> None:
        if self.old is not None:
            import termios

            termios.tcsetattr(sys.stdin.fileno(), termios.TCSADRAIN, self.old)


def run(robot: Robot, viewer: bool = True, seconds: float | None = None) -> None:
    """Real time until Ctrl-C, the window closes or seconds pass."""
    dt = robot.model.opt.timestep
    keys = Keys() if sys.stdin.isatty() else None
    win = None
    if viewer:
        import mujoco.viewer

        win = mujoco.viewer.launch_passive(robot.model, robot.data, show_left_ui=False, show_right_ui=False)
        win.cam.elevation = -20
        win.cam.distance = 2.5
    start = time.perf_counter()
    try:
        while seconds is None or robot.data.time < seconds:
            if win is not None and not win.is_running():
                break
            if keys is not None and (ch := keys.poll()):
                robot.key(ch)
            robot.step()
            if win is not None and robot.step_count % 8 == 0:
                win.cam.lookat[:] = robot.data.qpos[:3]
                win.sync()
            lag = start + robot.data.time - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
            elif lag < -0.1:  # fell behind (e.g. the window stalled): don't race to catch up
                start = time.perf_counter() - robot.data.time
    except KeyboardInterrupt:
        pass
    finally:
        if keys is not None:
            keys.restore()
        if win is not None:
            win.close()
        robot.log(f"[robot] power off ({robot.trunk_report()})")
        robot.close()


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--hang", action="store_true", help="on a gantry: the trunk welded 1 m up")
    p.add_argument("--no-ankle-linkage", action="store_true",
                   help="serial ankles (each axis its own motor limit) instead of the real linkage")
    p.add_argument("--ball-error", type=float, nargs=2, default=(0.0, 0.0), metavar=("DX", "DY"),
                   help="'b' places the ball this far off the kick's spot (m, ahead, left)")
    p.add_argument("--no-viewer", action="store_true", help="no window (tests, or no mjpython)")
    p.add_argument("--seconds", type=float, help="power off after this long (sim time)")
    p.add_argument("--port", type=int, default=robot_bus.ROBOT_PORT)
    args = p.parse_args()
    robot = Robot(hang=args.hang, ankle_linkage=not args.no_ankle_linkage, ball_error=args.ball_error,
                  port=args.port)
    print(f"[robot] simulated K1 on udp://127.0.0.1:{args.port}"
          f"{', on a gantry' if args.hang else ''}. Keys here: b = place the ball, "
          "Backspace = LT+Back (DAMP), p = LT+Start (PREP), Ctrl-C = power off.")
    print("[robot] in another terminal: source booster/robot_sim/env.sh, then the robot's deploy.py command")
    run(robot, viewer=not args.no_viewer, seconds=args.seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
