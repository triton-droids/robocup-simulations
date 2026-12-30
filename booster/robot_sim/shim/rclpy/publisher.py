"""Stand-in for rclpy.publisher."""

from __future__ import annotations

import robot_bus


class Publisher:
    def __init__(self, msg_type, topic: str) -> None:
        self.msg_type, self.topic = msg_type, topic
        self.sock = robot_bus.open_socket()

    def publish(self, msg) -> None:
        robot_bus.send(self.sock, ("pub", self.topic, msg.to_wire()))

    def get_subscription_count(self) -> int:
        import rclpy

        info = rclpy._robot_info()
        return int(info is not None and self.topic in info["subscribes"])

    def destroy(self) -> None:
        self.sock.close()
