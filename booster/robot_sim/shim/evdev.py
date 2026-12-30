"""Stand-in for evdev (Linux only): no input devices, so RemoteControlService finds no
joystick and falls back to the /remote_controller_state topic and the keyboard, as it does
on the K1 with no gamepad plugged in."""

from types import SimpleNamespace

ecodes = SimpleNamespace(
    EV_KEY=1, EV_ABS=3,
    ABS_X=0, ABS_Y=1, ABS_Z=2, ABS_RX=3, ABS_RY=4, ABS_RZ=5, ABS_HAT0X=16, ABS_HAT0Y=17,
    BTN_A=304, BTN_B=305, BTN_X=307, BTN_Y=308,
    BTN_TL=310, BTN_TR=311, BTN_SELECT=314, BTN_START=315,
)


def list_devices():
    return []


class InputDevice:
    def __init__(self, path):
        raise OSError(f"no input device {path}")
