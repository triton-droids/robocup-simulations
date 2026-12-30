"""Stand-in for rclpy.qos: the names booster_deploy passes; delivery is always depth 1, keep last."""

from __future__ import annotations

from types import SimpleNamespace

ReliabilityPolicy = SimpleNamespace(RELIABLE=1, BEST_EFFORT=2, SYSTEM_DEFAULT=0)
HistoryPolicy = SimpleNamespace(KEEP_LAST=1, KEEP_ALL=2, SYSTEM_DEFAULT=0)
DurabilityPolicy = SimpleNamespace(TRANSIENT_LOCAL=1, VOLATILE=2, SYSTEM_DEFAULT=0)


class QoSProfile:
    def __init__(self, **kwargs) -> None:
        self.__dict__.update(kwargs)
