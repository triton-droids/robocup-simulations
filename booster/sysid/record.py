"""Record the K1's joint commands and joint states on the robot, for system identification.

Runs on the robot next to booster_deploy (or anything else that commands the robot). It only
subscribes: to ``/low_state`` (joint states from both the serial and the parallel/motor
side, and the IMU, about 500 Hz) and to ``/joint_ctrl`` (the LowCmd commands, 50 Hz from
booster_deploy). It never publishes, so it cannot move the robot and does not change the run.

On the robot, in its own shell (copy this file to ~/triton/sysid/ first)::

    source ~/triton/env.sh
    taskset -c 3 python ~/triton/sysid/record.py --out ~/triton/logs/sysid --note "chirp, hanging"

Ctrl-C stops it. Data goes to ``<out>/<start time>/part_000.npz, part_001.npz, ...`` (a part
every ``--chunk-s`` seconds, so a crash loses at most one part) plus ``meta.json``. Copy the
directory back and fit it with ``booster/sysid/fit.py``. Times are ``time.monotonic()`` at
receipt, so the robot's unsynchronised wall clock does not matter.

The message conversion is plain Python (``state_row``, ``command_row``) so it is tested
without ROS.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import threading
import time
from pathlib import Path

import numpy as np

MOTOR_FIELDS = ("q", "dq", "ddq", "tau_est")
COMMAND_FIELDS = ("q", "dq", "tau", "kp", "kd", "weight")


def state_row(msg, t: float) -> dict:
    """One LowState message as flat arrays."""
    row = {"t": t}
    for side in ("serial", "parallel"):
        motors = getattr(msg, f"motor_state_{side}")
        for field in MOTOR_FIELDS:
            row[f"{side}_{field}"] = np.array([getattr(m, field) for m in motors], np.float32)
        row[f"{side}_temperature"] = np.array([m.temperature for m in motors], np.int8)
        row[f"{side}_mode"] = np.array([m.mode for m in motors], np.int8)
        row[f"{side}_lost"] = np.array([m.lost for m in motors], np.uint32)
    imu = msg.imu_state
    for field in ("rpy", "gyro", "acc"):
        row[f"imu_{field}"] = np.array(getattr(imu, field), np.float32)
    return row


def command_row(msg, t: float) -> dict:
    """One LowCmd message as flat arrays."""
    row = {"t": t, "cmd_type": np.int8(msg.cmd_type)}
    for field in COMMAND_FIELDS:
        row[field] = np.array([getattr(m, field) for m in msg.motor_cmd], np.float32)
    row["mode"] = np.array([m.mode for m in msg.motor_cmd], np.int8)
    return row


def stack(rows: list[dict], prefix: str) -> dict:
    """Rows of equal-shaped arrays -> one array per key, keys prefixed."""
    if not rows:
        return {}
    out = {}
    for key in rows[0]:
        try:
            out[prefix + key] = np.stack([np.asarray(r[key]) for r in rows])
        except ValueError:  # a message with a different joint count: keep what matches
            n = np.asarray(rows[0][key]).shape
            out[prefix + key] = np.stack([np.asarray(r[key]) for r in rows
                                          if np.asarray(r[key]).shape == n])
    return out


class Recorder:
    """Buffers rows and writes a part file every ``chunk_s`` seconds."""

    def __init__(self, out_dir: Path, chunk_s: float = 30.0):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.chunk_s = chunk_s
        self.states: list[dict] = []
        self.commands: list[dict] = []
        self.part = 0
        self.last_flush = time.monotonic()
        self.counts = {"state": 0, "command": 0}

    def on_state(self, msg) -> None:
        self.states.append(state_row(msg, time.monotonic()))
        self.counts["state"] += 1

    def on_command(self, msg) -> None:
        self.commands.append(command_row(msg, time.monotonic()))
        self.counts["command"] += 1

    def maybe_flush(self) -> None:
        if time.monotonic() - self.last_flush >= self.chunk_s:
            self.flush()

    def flush(self, wait: bool = False) -> Path | None:
        """Write the buffered rows to the next part file. The compression runs in a
        background thread: done inline it held up the subscriptions for about a second every
        part, and /low_state messages were lost (gaps up to 1.25 s in the first robot log)."""
        self.last_flush = time.monotonic()
        if not self.states and not self.commands:
            if wait:
                self.join()
            return None
        states, commands = self.states, self.commands
        self.states, self.commands = [], []
        path = self.out_dir / f"part_{self.part:03d}.npz"
        self.part += 1
        self.join()  # one write at a time, parts in order

        def write():
            data = {**stack(states, "state_"), **stack(commands, "cmd_")}
            np.savez_compressed(path, **data)

        self._writer = threading.Thread(target=write, daemon=False)
        self._writer.start()
        if wait:
            self.join()
        return path

    def join(self) -> None:
        writer = getattr(self, "_writer", None)
        if writer is not None:
            writer.join()
            self._writer = None


def load(log_dir: str | os.PathLike) -> dict:
    """All parts of a recording, concatenated, plus ``meta``."""
    log_dir = Path(log_dir)
    parts = sorted(log_dir.glob("part_*.npz"))
    if not parts:
        raise FileNotFoundError(f"no part_*.npz in {log_dir}")
    chunks = []
    for p in parts:
        try:
            chunks.append(dict(np.load(p)))
        except (EOFError, OSError, ValueError) as e:  # e.g. cut short by a power-off
            print(f"skipping {p.name}: {e}")
    if not chunks:
        raise FileNotFoundError(f"no readable part in {log_dir}")
    keys = sorted({k for c in chunks for k in c})
    data = {k: np.concatenate([c[k] for c in chunks if k in c]) for k in keys}
    meta = log_dir / "meta.json"
    data["meta"] = json.loads(meta.read_text()) if meta.exists() else {}
    return data


def _firmware_version() -> str:
    """The last ``Version:`` entry of /opt/booster/version.txt (it holds every install)."""
    try:
        text = Path("/opt/booster/version.txt").read_bytes().decode("utf-8", "replace")
    except OSError:
        return ""
    versions = [line.split(":", 1)[1].strip() for line in text.splitlines()
                if line.startswith("Version:")]
    return versions[-1] if versions else ""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", default=os.path.expanduser("~/triton/logs/sysid"))
    parser.add_argument("--note", default="", help="what the run is (written to meta.json)")
    parser.add_argument("--chunk-s", type=float, default=30.0)
    parser.add_argument("--duration", type=float, default=0.0, help="stop after N s (0 = Ctrl-C)")
    args = parser.parse_args()

    import rclpy
    from booster_interface.msg import LowCmd, LowState
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    out = Path(args.out) / time.strftime("%Y%m%d_%H%M%S")
    rec = Recorder(out, args.chunk_s)
    meta = {"note": args.note, "host": socket.gethostname(), "firmware": _firmware_version(),
            "robot_wall_clock_start": time.time(), "monotonic_start": time.monotonic(),
            "warning": "robot wall clock is not synchronised; use monotonic times"}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    rclpy.init()
    node = rclpy.create_node("triton_sysid_recorder")
    # Best effort with a deep queue: keeps up at 500 Hz and never back-pressures publishers.
    qos = QoSProfile(depth=200, reliability=ReliabilityPolicy.BEST_EFFORT,
                     history=HistoryPolicy.KEEP_LAST)
    node.create_subscription(LowState, "/low_state", rec.on_state, qos)
    node.create_subscription(LowCmd, "/joint_ctrl", rec.on_command, qos)
    print(f"recording to {out} (Ctrl-C to stop)", flush=True)

    start = last_print = time.monotonic()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.05)
            rec.maybe_flush()
            now = time.monotonic()
            if now - last_print >= 5.0:
                dt = now - last_print
                print(f"{now - start:7.1f} s  state {rec.counts['state'] / dt:5.0f} Hz  "
                      f"command {rec.counts['command'] / dt:4.0f} Hz", flush=True)
                rec.counts = {"state": 0, "command": 0}
                last_print = now
            if args.duration and now - start >= args.duration:
                break
    except KeyboardInterrupt:
        pass
    finally:
        path = rec.flush(wait=True)
        print(f"saved {rec.part} part(s) in {out}" + (f" (last {path.name})" if path else ""))
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
