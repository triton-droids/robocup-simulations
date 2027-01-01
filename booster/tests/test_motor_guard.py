"""scripts/k1_motor_guard.py: the log lines are those of the K1 on the evening it fell (2026-12-31)."""
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("guard", Path(__file__).parents[1] / "scripts/k1_motor_guard.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)

NONE = "[01-01 10:10:13.449174] [info] [T-4953] [remote_controller_service.cpp:127] Number of joysticks : 0\n" \
       "[01-01 10:10:13.449200] [info] [T-4953] [remote_controller_service.cpp:129] No joystick found\n"
ONE = "[01-01 10:01:25.116342] [info] [T-4953] [remote_controller_service.cpp:127] Number of joysticks : 1\n" \
      "[01-01 10:01:25.200000] [info] [T-4953] [remote_controller_service.cpp:283] Button Pressed: [ X ]\n"
HOT = "[01-01 10:10:15.017735] [info] [T-5399] [joint_manager.cpp:516] Joint(11) on channel0 motorId=2  error: 1 > over temperature\n\n"
SOC = "[01-01 10:10:14.285357] [info] [T-5385] [device_gateway.cpp:1199] battery soc: 59.3, voltage: 48.5, average_voltage: 48.5028, current: -2.7\n"
# 10:14, four minutes after the fall: head 44, hip roll 57 and 56
TEMPS = [44, 44, 43, 37, 35, 32, 42, 36, 35, 32, 41, 57, 35, 33, 32, 31, 41, 56, 36, 33, 31, 31]


class MotorGuardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(setattr, guard, "LOGS", guard.LOGS)
        guard.LOGS = f"{tmp.name}/2*"
        self.root = Path(tmp.name)

    def log(self, boot, name, text, age=0.0):
        path = self.root / boot / name / f"{name}.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        t = guard.time.time() - age
        os.utime(path, (t, t))

    def test_remote(self):
        self.assertFalse(guard.remote_connected())  # no log
        self.log("20270101_090242", "device_gateway", SOC)
        self.log("20270101_090242", "remote_controller", NONE + ONE)
        self.assertTrue(guard.remote_connected())
        self.log("20270101_090242", "remote_controller", ONE + NONE)  # it went to sleep
        self.assertFalse(guard.remote_connected())
        self.log("20270101_090242", "remote_controller", NONE)
        self.log("20270101_090243", "remote_controller", ONE, age=600)  # an earlier boot does not count
        self.assertFalse(guard.remote_connected())

    def test_over_temperature(self):
        self.assertEqual(guard.over_temperature(), set())
        self.log("20270101_090243", "device_gateway", SOC * 50 + HOT * 20 + SOC)
        self.assertEqual(guard.over_temperature(), {11})
        self.log("20270101_090243", "device_gateway", HOT * 20 + SOC * 50)  # over since a while
        self.assertEqual(guard.over_temperature(), set())
        self.log("20270101_090243", "device_gateway", HOT * 20, age=60)
        self.assertEqual(guard.over_temperature(), set())

    def test_earlier_boots_in_the_future(self):
        """Switched on again: the clock is back at 09:02, the log of the fall ends at 10:10."""
        self.log("20270101_090243", "device_gateway", HOT * 20, age=-4080)
        self.log("20270101_090243", "remote_controller", ONE, age=-4080)
        self.log("20270101_090244", "device_gateway", SOC, age=0.5)
        self.log("20270101_090244", "remote_controller", NONE, age=1)
        self.assertEqual(guard.over_temperature(), set())
        self.assertFalse(guard.remote_connected())
        self.log("20270101_090244", "remote_controller", ONE, age=120)  # connected: it writes nothing more
        self.assertTrue(guard.remote_connected())
        self.log("20270101_090244", "device_gateway", HOT, age=0.5)
        self.assertEqual(guard.over_temperature(), {11})

    def test_judge(self):
        self.assertEqual([j for j, _ in guard.judge(TEMPS, set(), guard.WARN_C)], [11, 17])
        self.assertEqual(guard.judge(TEMPS, {17}, guard.WARN_C)[0], (17, "right hip roll: over temperature"))
        cool = [47, 48] + [44] * 20  # the head is always warm
        self.assertEqual(guard.judge(cool, set(), guard.START_MAX_C), [])
        cool[13] = 45
        self.assertEqual(guard.judge(cool, set(), guard.START_MAX_C), [(13, "left knee 45 C")])
        self.assertEqual(guard.judge(None, {11}, guard.WARN_C), [(11, "left hip roll: over temperature")])

    def test_a_worse_warning_is_said_at_once(self):
        said = []
        alarm = guard.Alarm("")
        self.addCleanup(setattr, guard.subprocess, "Popen", guard.subprocess.Popen)
        guard.subprocess.Popen = lambda cmd, **_: said.append(cmd[-1]) or type("P", (), {"poll": lambda s: 0})()
        for say in ("hot", "hot", "over", "over", "hot"):
            alarm.warn(say, say, 10.0)
        self.assertEqual(said, ["hot", "over", "hot"])

    def test_joint_names(self):
        self.assertEqual(len(guard.NAMES), 22)
        self.assertEqual((guard.name(11), guard.name(17), guard.name(13)), ("left hip roll", "right hip roll", "left knee"))


if __name__ == "__main__":
    unittest.main()
