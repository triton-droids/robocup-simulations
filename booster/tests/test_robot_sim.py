"""robot_sim: the simulated K1 behind booster_deploy's robot interface, and the real deploy.py
run against it as on the robot. Both sides run as their own processes, as in a rehearsal
(the stand-in rclpy must not leak into this test process).

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_robot_sim
"""

import json
import os
import pty
import re
import socket
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BOOSTER = ROOT / "booster"
DEPLOY = BOOSTER / "booster_deploy"
SHIM = BOOSTER / "robot_sim" / "shim"
CLIP = DEPLOY / "tasks" / "k1_kick" / "models" / "kick_R_p000_t01_swing15.npz"


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


class Terminal:
    """A process on a pty, as in a terminal: keys in, output collected."""

    def __init__(self, args, cwd, env) -> None:
        self.fd, slave = pty.openpty()
        self.proc = subprocess.Popen(args, cwd=cwd, env=env, stdin=slave, stdout=slave, stderr=slave)
        os.close(slave)
        self.chunks: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        while True:
            try:
                data = os.read(self.fd, 4096)
            except OSError:
                return
            if not data:
                return
            self.chunks.append(data.decode(errors="replace"))

    @property
    def text(self) -> str:
        return "".join(self.chunks).replace("\r", "")

    def wait_for(self, pattern: str, timeout: float) -> bool:
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if re.search(pattern, self.text):
                return True
            if self.proc.poll() is not None:
                return bool(re.search(pattern, self.text))
            time.sleep(0.05)
        return False

    def key(self, ch: str) -> None:
        os.write(self.fd, ch.encode())

    def stop(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(2)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


CLIENT = r'''
import json, sys, time
import rclpy
from rclpy.executors import SingleThreadedExecutor
from booster_interface.msg import LowState, LowCmd, MotorCmd
from booster_interface.srv import RpcService
from booster_deploy.robots.k1 import K1_CFG

rclpy.init()
node = rclpy.create_node("test")
states = []
node.create_subscription(LowState, "/low_state", states.append, None)
ex = SingleThreadedExecutor(); ex.add_node(node)
cli = node.create_client(RpcService, "booster_rpc_service")
out = {"service": cli.wait_for_service(timeout_sec=10)}
t = time.monotonic()
while time.monotonic() - t < 1.0:
    ex.spin_once(timeout_sec=0.1)
out["low_state_per_s"] = len(states)
out["low_state_publishers"] = node.count_publishers("/low_state")
pub = node.create_publisher(LowCmd, "joint_ctrl")
out["joint_ctrl_subscribers"] = pub.get_subscription_count()

def rpc(api, body=None):
    req = RpcService.Request(); req.msg.api_id = api; req.msg.body = json.dumps(body) if body else ""
    f = cli.call_async(req); rclpy.spin_until_future_complete(node, f, timeout_sec=2)
    return [f.result().msg.status, json.loads(f.result().msg.body or "{}")] if f.done() else None

def z():
    for _ in range(50):
        ex.spin_once(timeout_sec=0.05)
    return states[-1]

ps = K1_CFG.prepare_state
pub.publish(LowCmd(cmd_type=1, motor_cmd=[MotorCmd(q=q, kp=kp, kd=kd) for q, kp, kd in
                                          zip(ps.joint_pos, ps.stiffness, ps.damping)]))
out["prep_status"] = rpc(2018)
out["custom"] = rpc(2000, {"mode": 3})
out["custom_status"] = rpc(2018)
time.sleep(1.0)
s = z()
out["custom_knee"] = s.motor_state_serial[13].q
out["custom_roll_pitch"] = s.imu_state.rpy[:2]
out["walk"] = rpc(2000, {"mode": 2})
out["custom_from_walk"] = rpc(2000, {"mode": 3})
out["damp"] = rpc(2000, {"mode": 0})
time.sleep(1.5)
out["damp_roll_pitch"] = z().imu_state.rpy[:2]
print("RESULT " + json.dumps(out))
'''


@unittest.skipIf(sys.platform == "win32" or not CLIP.exists(), "needs a pty and the exported blind kick")
class RobotSimTest(unittest.TestCase):
    def robot(self, port: int, *extra) -> Terminal:
        env = dict(os.environ, PYTHONPATH=str(BOOSTER))
        t = Terminal([sys.executable, str(BOOSTER / "robot_sim" / "robot_sim.py"), "--no-viewer",
                      "--port", str(port), *extra], ROOT, env)
        self.addCleanup(t.stop)
        self.assertTrue(t.wait_for(r"simulated K1 on", 60), t.text)
        return t

    def test_firmware_over_the_wire(self):
        """/low_state at 500 Hz, joint_ctrl applied in Custom mode, the mode RPC and its rules."""
        port = free_port()
        robot = self.robot(port)
        env = dict(os.environ, ROBOT_SIM_PORT=str(port), PYTHONPATH=f"{SHIM}{os.pathsep}{DEPLOY}")
        done = subprocess.run([sys.executable, "-c", CLIENT], env=env, capture_output=True, text=True,
                              timeout=120)
        line = [x for x in done.stdout.splitlines() if x.startswith("RESULT ")]
        self.assertTrue(line, done.stdout + done.stderr)
        r = json.loads(line[0][len("RESULT "):])
        self.assertTrue(r["service"])
        self.assertGreater(r["low_state_per_s"], 400)
        self.assertEqual((r["low_state_publishers"], r["joint_ctrl_subscribers"]), (1, 1))
        self.assertEqual(r["prep_status"], [0, {"current_mode": 1}])  # PREP at power on
        self.assertEqual(r["custom"][0], 0)
        self.assertEqual(r["custom_status"], [0, {"current_mode": 3}])
        self.assertAlmostEqual(r["custom_knee"], 0.105, delta=0.03)  # the LowCmd's pose holds
        self.assertLess(max(map(abs, r["custom_roll_pitch"])), 0.1)
        self.assertEqual(r["walk"][0], 0)
        self.assertNotEqual(r["custom_from_walk"][0], 0)  # Custom only from PREP or DAMP
        self.assertEqual(r["damp"][0], 0)
        self.assertGreater(max(map(abs, r["damp_roll_pitch"])), 0.5)  # no stiffness: it falls
        self.assertIn("mode CUSTOM -> WALK", robot.text)

    def test_deploy_py_as_on_the_robot(self):
        """The robot's own command and keys: x, r, w, space, (ball placed), k, z."""
        port = free_port()
        robot = self.robot(port)
        env = dict(os.environ, ROBOT_SIM_PORT=str(port), PYTHONPATH=str(SHIM),
                   PATH=f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}")
        deploy = Terminal([sys.executable, "scripts/deploy.py", "--task", "k1_kick_blind", "--exit-mode",
                           "damping", "--max-speed", "0.3", "--max-yaw", "0.5"], DEPLOY, env)
        self.addCleanup(deploy.stop)
        self.assertTrue(deploy.wait_for(r"keyboard 'x'", 120), deploy.text)
        deploy.key("x")
        self.assertTrue(deploy.wait_for(r"keyboard 'r'", 30), deploy.text)
        self.assertIn("Robot switched to Custom mode", deploy.text)
        time.sleep(1.5)
        deploy.key("r")
        self.assertTrue(deploy.wait_for(r"\[kick\] place the ball", 15), deploy.text)
        deploy.key("w")
        self.assertTrue(deploy.wait_for(r"VX: 0.0 => 0.1", 5), deploy.text)
        time.sleep(1.5)
        deploy.key(" ")
        time.sleep(1.5)
        robot.key("b")
        self.assertTrue(robot.wait_for(r"ball placed", 5), robot.text)
        deploy.key("k")
        self.assertTrue(deploy.wait_for(r"\[kick\] #1: kicking", 5), deploy.text)
        self.assertTrue(robot.wait_for(r"ball kicked", 5), robot.text)
        self.assertTrue(deploy.wait_for(r"done; standing", 5), deploy.text)
        deploy.key("z")
        self.assertTrue(deploy.wait_for(r"Cleanup complete", 20), deploy.text)
        self.assertIn("operator emergency stop", deploy.text)
        self.assertIn("Robot switched to Damping mode", deploy.text)
        self.assertNotIn("Falling detected", deploy.text)
        kicked = re.search(r"ball kicked: peak ([\d.]+) m/s, ([+-][\d.]+) deg", robot.text)
        self.assertGreater(float(kicked.group(1)), 3.0)
        self.assertLess(abs(float(kicked.group(2)) - 20.0), 10.0)
        self.assertIn("mode CUSTOM -> DAMP", robot.text)


if __name__ == "__main__":
    unittest.main()
