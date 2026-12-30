"""Stand-ins for booster_interface's messages, with the fields booster_deploy uses.

The real definitions are in /opt/booster/BoosterRos2Interface on the robot. Only the
fields read or written by booster_deploy are here; to_wire() / from_wire() turn a message
into plain Python for robot_bus.
"""

from __future__ import annotations


class _Msg:
    _fields: dict = {}

    def __init__(self, **kwargs) -> None:
        for name, default in self._fields.items():
            setattr(self, name, default() if callable(default) else default)
        for name, value in kwargs.items():
            setattr(self, name, value)

    def to_wire(self) -> dict:
        return {name: _to_wire(getattr(self, name)) for name in self._fields}

    @classmethod
    def from_wire(cls, wire: dict):
        msg = cls()
        for name, value in wire.items():
            setattr(msg, name, value)
        return msg

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.to_wire()})"


def _to_wire(value):
    if isinstance(value, _Msg):
        return value.to_wire()
    if isinstance(value, (list, tuple)):
        return [_to_wire(v) for v in value]
    return value


class ImuState(_Msg):
    _fields = {"rpy": lambda: [0.0] * 3, "gyro": lambda: [0.0] * 3, "acc": lambda: [0.0] * 3}


class MotorState(_Msg):
    _fields = {"mode": 0, "q": 0.0, "dq": 0.0, "ddq": 0.0, "tau_est": 0.0,
               "temperature": 0, "lost": 0}


class LowState(_Msg):
    _fields = {"imu_state": ImuState, "motor_state_parallel": list, "motor_state_serial": list}

    @classmethod
    def from_wire(cls, wire: dict):
        return cls(imu_state=ImuState.from_wire(wire["imu_state"]),
                   motor_state_parallel=[MotorState.from_wire(m) for m in wire["motor_state_parallel"]],
                   motor_state_serial=[MotorState.from_wire(m) for m in wire["motor_state_serial"]])


class MotorCmd(_Msg):
    _fields = {"mode": 0, "q": 0.0, "dq": 0.0, "tau": 0.0, "kp": 0.0, "kd": 0.0, "weight": 0.0}


class LowCmd(_Msg):
    CMD_TYPE_PARALLEL = 0
    CMD_TYPE_SERIAL = 1
    _fields = {"cmd_type": 0, "motor_cmd": list}

    @classmethod
    def from_wire(cls, wire: dict):
        return cls(cmd_type=wire["cmd_type"], motor_cmd=[MotorCmd.from_wire(m) for m in wire["motor_cmd"]])


class BoosterApiReqMsg(_Msg):
    _fields = {"api_id": 0, "body": ""}


class BoosterApiRespMsg(_Msg):
    _fields = {"status": 0, "body": ""}


class RemoteControllerState(_Msg):
    """Nobody publishes it here: like the robot with no remote paired."""
    _fields = {"event": 0, "lx": 0.0, "ly": 0.0, "rx": 0.0, "ry": 0.0,
               "a": False, "b": False, "x": False, "y": False,
               "hat_u": False, "hat_d": False, "hat_l": False, "hat_r": False}
