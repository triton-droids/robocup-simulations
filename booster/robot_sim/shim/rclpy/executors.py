"""Stand-in for rclpy.executors.SingleThreadedExecutor."""

from __future__ import annotations

import select
import time


class ExternalShutdownException(Exception):
    pass


class SingleThreadedExecutor:
    def __init__(self) -> None:
        self.nodes = []

    def add_node(self, node) -> None:
        self.nodes.append(node)

    def remove_node(self, node) -> None:
        if node in self.nodes:
            self.nodes.remove(node)

    def spin_once(self, timeout_sec: float | None = None) -> None:
        """Run at most one callback: the newest message of the first subscription with one."""
        subs = [s for node in self.nodes for s in node.subscriptions]
        deadline = time.monotonic() + (1e9 if timeout_sec is None else timeout_sec)
        while True:
            for sub in subs:
                sub.heartbeat()
            left = deadline - time.monotonic()
            if left <= 0 or not subs:
                if not subs and left > 0:
                    time.sleep(min(left, 0.05))
                return
            ready = select.select([s.sock for s in subs], [], [], min(left, 0.05))[0]
            for sub in subs:
                if sub.sock in ready:
                    msg = sub.take()
                    if msg is not None:
                        sub.callback(msg)
                        return

    def shutdown(self, timeout_sec: float | None = None) -> bool:
        self.nodes = []
        return True
