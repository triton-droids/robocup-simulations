#!/usr/bin/env python3
"""Motor temperatures of the K1, for k1_soccer.sh. Only reads, warns and beeps: it never moves or limps the robot.

On 2026-12-31 she fell while standing in PREP: the left hip roll motor (joint 11) had overheated. Its
"over temperature" had been in the device_gateway log for 19 s, and nobody was told.

  k1_motor_guard.py check               exit 1 if a leg motor is too hot or in error, or the remote is off
  k1_motor_guard.py watch CSV [TMUX]    until SIGINT: log every 10 s; warn on the screen of TMUX and by voice
"""
import glob
import os
import re
import signal
import subprocess
import sys
import time

START_MAX_C = 45  # a leg motor hotter than this: do not start
WARN_C = 50  # she has to sit down; the motor's own cut-off is not known, 57 C was read 4 min after the fall
LEGS = range(10, 22)  # the head motors sit at 45-48 C all the time, next to the computer
NAMES = ["head yaw", "head pitch"] + [
    f"{s} {j}" for s in ("left", "right") for j in ("shoulder pitch", "shoulder roll", "elbow pitch", "elbow yaw")
] + [f"{s} {j}" for s in ("left", "right") for j in ("hip pitch", "hip roll", "hip yaw", "knee", "ankle up", "ankle down")]
LOGS = "/var/log/booster/2*"
PERIOD_S = 2.0
NO_DATA_S = 8.0
FRESH_S = 5.0


def boot_logs():
    """(log directory of this boot, age of its device_gateway log in s). That log gets a line every second.
    Until the clock is set, every boot starts at 09:02, so logs of earlier boots can lie in the future."""
    now = time.time()
    files = [(abs(now - os.path.getmtime(f)), f) for f in glob.glob(f"{LOGS}/device_gateway/device_gateway.log")]
    if not files:
        return None, None
    age, path = min(files)
    return os.path.dirname(os.path.dirname(path)), age


def tail(path, size):
    with open(path, "rb") as f:
        f.seek(max(0, os.path.getsize(path) - size))
        return f.read().decode(errors="replace")


def remote_connected():
    """From Booster's remote service: its topic has a publisher also without a remote."""
    boot, age = boot_logs()
    path = f"{boot}/remote_controller/remote_controller.log"
    if boot is None or age > FRESH_S or not os.path.exists(path):
        return False
    seen = re.findall(r"Number of joysticks : (\d+)|(No joystick found)", tail(path, 200000))
    return bool(seen) and seen[-1][0] not in ("", "0")


def over_temperature():
    """Joints that device_gateway reported in the last lines of its log (about 1 s of them)."""
    boot, age = boot_logs()
    if boot is None or age > FRESH_S:
        return set()
    return {int(j) for j in re.findall(r"Joint\((\d+)\).*over temperature",
                                       tail(f"{boot}/device_gateway/device_gateway.log", 3000))}


def name(joint):
    return NAMES[joint] if joint < len(NAMES) else f"joint {joint}"


def judge(temps, errors, limit):
    """What is wrong, worst first: [(joint, text)]."""
    bad = [(j, f"{name(j)}: over temperature") for j in sorted(errors)]
    hot = sorted((j for j in LEGS if temps and temps[j] >= limit and j not in errors), key=lambda j: -temps[j])
    return bad + [(j, f"{name(j)} {temps[j]} C") for j in hot]


class Motors:
    """Latest /low_state. Taken every PERIOD_S only: 500 messages/s would cost a core on the hot computer."""

    def __init__(self):
        import rclpy
        from booster_interface.msg import LowState
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from rclpy.signals import SignalHandlerOptions

        self.rclpy = rclpy
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("k1_motor_guard")
        self.msg = None
        self.node.create_subscription(
            LowState, "/low_state", self._on, QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT))

    def _on(self, msg):
        self.msg = msg

    def read(self, timeout_s=1.0):
        """(temperatures, joints in error), or (None, set()) without a message."""
        self.msg = None
        end = time.monotonic() + timeout_s
        while self.msg is None and time.monotonic() < end:
            self.rclpy.spin_once(self.node, timeout_sec=0.2)
        if self.msg is None or len(self.msg.motor_state_parallel) < 22:
            return None, set()
        motors = self.msg.motor_state_parallel[:22]
        return [int(m.temperature) for m in motors], {j for j, m in enumerate(motors) if m.reserve[0] != 0}


def check():
    temps, errors = Motors().read(10.0)
    ok = True
    if temps is None:
        print("no motor temperatures (/low_state)")
        ok = False
    else:
        print(f"leg motors: hottest {max(temps[j] for j in LEGS)} C; hip roll left {temps[11]} C, right {temps[17]} C")
        for _, text in judge(temps, errors | over_temperature(), START_MAX_C):
            print(f"TOO HOT TO START: {text} (limit {START_MAX_C} C). Let her sit or lie, limp, not stand")
            ok = False
    if not remote_connected():
        print("the remote is not connected, so its emergency stop does nothing: switch it on, press a button, try again")
        ok = False
    return 0 if ok else 1


class Alarm:
    def __init__(self, session):
        self.session = session
        self.voice = None
        self.next_voice = 0.0
        self.said = None
        self.shown = None

    def tmux(self, *args):
        if self.session:
            subprocess.run(["tmux", *args], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5, check=False)

    def bar(self, text, style):
        if (text, style) != self.shown:
            self.shown = (text, style)
            self.tmux("set-option", "-t", self.session or "", "status-left-length", "90")
            self.tmux("set-option", "-t", self.session or "", "status-style", style)
            self.tmux("set-option", "-t", self.session or "", "status-left", f" {text} ")

    def warn(self, text, say, every_s):
        self.bar(text, "bg=red,fg=white,bold")
        now = time.monotonic()
        if now < self.next_voice and say == self.said:  # something new is said at once
            return
        self.next_voice, self.said = now + every_s, say
        print(f"\a{time.strftime('%T')} {text}", flush=True)
        self.tmux("display-message", "-d", "3000", "-t", f"{self.session}:", f"*** {text} ***")
        if self.voice is None or self.voice.poll() is not None:
            try:
                self.voice = subprocess.Popen(["espeak", "-a", "200", "-s", "150", say], stdin=subprocess.DEVNULL,
                                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError as e:
                print(f"no voice: {e}", flush=True)


def watch(csv, session):
    stop = []
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.append(1))
    motors, alarm = Motors(), Alarm(session)
    last_data, next_row = time.monotonic(), 0.0
    temps, state = None, set()
    with open(csv, "a", buffering=1) as f:
        f.write("time," + ",".join(NAMES) + ",over temperature\n")
        while not stop:
            new, flags = motors.read()
            now = time.monotonic()
            if new:  # a missed message does not end a warning
                temps, state = new, flags
            errors = set(state)
            errors |= over_temperature()
            bad = judge(temps, errors, WARN_C)
            if new:
                last_data = now
            if now - last_data > NO_DATA_S and not errors:
                alarm.warn("读不到电机温度，别让它继续站着", "No motor temperature.", 20.0)
            elif errors:
                alarm.warn(f"电机过热报警！马上扶它坐下：{bad[0][1]}", "Motor over temperature! Sit me down now!", 4.0)
            elif bad:
                alarm.warn(f"电机太热，现在扶它坐下：{bad[0][1]}", "Motor hot. Please sit me down.", 10.0)
            elif temps:
                alarm.bar(f"髋 {temps[11]}/{temps[17]} C，腿最高 {max(temps[j] for j in LEGS)} C", "bg=green,fg=black")
            if new and (now >= next_row or bad):
                next_row = now + 10.0
                f.write(time.strftime("%F %T,") + ",".join(map(str, temps)) + "," + " ".join(map(str, sorted(errors))) + "\n")
            end = now + PERIOD_S
            while not stop and time.monotonic() < end:
                time.sleep(0.1)


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        sys.exit(check())
    if len(sys.argv) in (3, 4) and sys.argv[1] == "watch":
        watch(sys.argv[2], sys.argv[3] if len(sys.argv) == 4 else "")
    else:
        sys.exit(__doc__)
