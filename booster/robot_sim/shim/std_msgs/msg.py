"""Stand-in for std_msgs.msg: the types booster_deploy subscribes to."""

from booster_interface.msg import _Msg


class String(_Msg):
    _fields = {"data": ""}


class Bool(_Msg):
    _fields = {"data": False}
