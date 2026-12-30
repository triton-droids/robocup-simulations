"""booster_deploy's gamepad axes: an Xbox (XInput) pad must turn with its right stick, not with
its left trigger (ABS_Z), whose resting value reads as a full-speed turn.

evdev, ROS 2 and booster_interface exist only on the robot, so they are stubbed here.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_remote_axes
"""

import importlib
import sys
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS

DEPLOY = Path(__file__).resolve().parents[1] / "booster_deploy"

ABS_X, ABS_Y, ABS_Z, ABS_RX, ABS_RY, ABS_RZ = 0, 1, 2, 3, 4, 5
EV_KEY, EV_ABS = 1, 3


def _stub(name, **attrs):
    mod = types.ModuleType(name)
    mod.__dict__.update(attrs)
    sys.modules[name] = mod
    return mod


def load_service(devices):
    """remote_control_service with stub evdev listing ``devices`` (name -> abs axes)."""
    ecodes = NS(ABS_X=ABS_X, ABS_Y=ABS_Y, ABS_Z=ABS_Z, ABS_RX=ABS_RX, ABS_RY=ABS_RY,
                ABS_RZ=ABS_RZ, EV_KEY=EV_KEY, EV_ABS=EV_ABS, BTN_X=307, BTN_A=304, BTN_Y=308, BTN_B=305)

    class InputDevice:
        def __init__(self, path):
            self.name = path
            self._axes = devices[path]

        def capabilities(self):
            return {EV_KEY: [304, 307], EV_ABS: list(self._axes.items())}

    _stub("evdev", ecodes=ecodes, InputDevice=InputDevice, list_devices=lambda: list(devices))
    _stub("rclpy", ok=lambda: True, init=lambda: None)
    _stub("rclpy.executors", SingleThreadedExecutor=object)
    _stub("rclpy.qos", QoSProfile=object, ReliabilityPolicy=NS(BEST_EFFORT=0))
    _stub("booster_interface")
    _stub("booster_interface.msg", RemoteControllerState=object)
    sys.path.insert(0, str(DEPLOY))
    try:
        sys.modules.pop("booster_deploy.utils.remote_control_service", None)
        return importlib.import_module("booster_deploy.utils.remote_control_service")
    finally:
        sys.path.remove(str(DEPLOY))


def stick(lo=-32768, hi=32767):
    return NS(min=lo, max=hi)


XBOX = {ABS_X: stick(), ABS_Y: stick(), ABS_Z: stick(0, 1023), ABS_RX: stick(), ABS_RY: stick(),
        ABS_RZ: stick(0, 1023)}
DIRECTINPUT = {ABS_X: stick(0, 255), ABS_Y: stick(0, 255), ABS_Z: stick(0, 255),
               ABS_RZ: stick(0, 255)}


@unittest.skipUnless((DEPLOY / "booster_deploy").is_dir(), "needs the booster_deploy submodule")
class RemoteAxesTest(unittest.TestCase):
    def tearDown(self):
        for name in ("evdev", "rclpy", "rclpy.executors", "rclpy.qos", "booster_interface",
                     "booster_interface.msg", "booster_deploy.utils.remote_control_service"):
            sys.modules.pop(name, None)

    def service(self, devices):
        rcs = load_service(devices)
        svc = rcs.RemoteControlService.__new__(rcs.RemoteControlService)
        svc.config = rcs.JoystickConfig()
        svc._lock = __import__("threading").Lock()
        svc.vx = svc.vy = svc.vyaw = 0.0
        svc._init_joystick()
        return svc

    def test_xbox_turns_with_the_right_stick(self):
        svc = self.service({"Xbox pad": XBOX})
        self.assertEqual(svc.config.yaw_axis, ABS_RX)
        svc._handle_axis(ABS_Z, 0)  # left trigger released: must not turn
        self.assertEqual(svc.vyaw, 0.0)
        svc._handle_axis(ABS_RX, 0)  # right stick centred
        self.assertEqual(svc.vyaw, 0.0)
        svc._handle_axis(ABS_RX, 32767)  # right stick fully right
        self.assertAlmostEqual(abs(svc.vyaw), svc.config.max_vyaw, places=3)

    def test_speed_cap_scales_the_stick(self):
        """--max-speed / remote_max_vx: a full stick push asks for the cap, not 1 m/s."""
        rcs = load_service({})
        svc = rcs.RemoteControlService.__new__(rcs.RemoteControlService)
        svc.config = rcs.JoystickConfig(max_vx=0.3, max_vy=0.3, max_vyaw=0.5)
        svc._lock = __import__("threading").Lock()
        svc.vx = svc.vy = svc.vyaw = 0.0
        svc.axis_ranges = {ABS_Y: stick(), ABS_X: stick(), ABS_Z: stick()}
        svc._handle_axis(ABS_Y, -32768)  # full forward on evdev
        self.assertAlmostEqual(abs(svc.vx), 0.3, places=3)

    def test_directinput_pad_keeps_abs_z(self):
        svc = self.service({"Logitech D mode": DIRECTINPUT})
        self.assertEqual(svc.config.yaw_axis, ABS_Z)
        svc._handle_axis(ABS_Z, 127)  # centred
        self.assertEqual(svc.vyaw, 0.0)

    def test_kick_request_is_consumed_once(self):
        """Keyboard 'k' (and the topic's Y) ask for one kick; reading it clears it."""
        rcs = load_service({})
        svc = rcs.RemoteControlService.__new__(rcs.RemoteControlService)
        svc.config = rcs.JoystickConfig()
        svc._lock = __import__("threading").Lock()
        svc.vx = svc.vy = svc.vyaw = 0.0
        svc.joystick = None
        svc._topic_kick = svc._joystick_kick_held = False
        svc._init_keyboard_control()
        self.assertFalse(svc.kick_requested())
        svc._handle_keyboard_press("k")
        self.assertTrue(svc.kick_requested())
        self.assertFalse(svc.kick_requested())
        svc._topic_kick = True
        self.assertTrue(svc.kick_requested())
        self.assertFalse(svc.kick_requested())


if __name__ == "__main__":
    unittest.main()
