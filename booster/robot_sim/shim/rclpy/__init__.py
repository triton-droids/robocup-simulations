"""Stand-in for rclpy, for rehearsing deploy.py on the Mac against robot_sim.py.

Only what booster_deploy's BoosterRobotPortal and RemoteControlService call is here:
nodes with subscriptions, publishers and service clients, a single-threaded executor and
spin_until_future_complete. Topics and the booster_rpc_service travel to robot_sim.py over
localhost UDP (robot_bus.py). A topic robot_sim does not publish is silent, as on a robot
where nothing publishes it.

The K1 runs Linux, where multiprocessing forks; macOS spawns by default. deploy.py's
inference process must be forked as on the robot (it is the code path being rehearsed), so
importing this module sets the start method to fork, and applies macos_compat.py.
"""

from __future__ import annotations

import itertools
import multiprocessing
import select
import time

import macos_compat
import robot_bus

from . import executors, publisher, qos  # noqa: F401  (rclpy.executors etc. as attributes)

macos_compat.patch()

try:
    multiprocessing.set_start_method("fork")
except RuntimeError:  # already set (and used) by someone else
    pass

_ok = False


def init(args=None) -> None:
    global _ok
    _ok = True


def ok() -> bool:
    return _ok


def shutdown() -> None:
    global _ok
    _ok = False


def _topic(name: str) -> str:
    return name if name.startswith("/") else "/" + name


def _robot_info(timeout: float = 0.2) -> dict | None:
    """What the robot publishes, subscribes to and serves, or None if it does not answer."""
    sock = robot_bus.open_socket()
    try:
        robot_bus.send(sock, ("ping",))
        deadline = time.monotonic() + timeout
        while (left := deadline - time.monotonic()) > 0:
            if not select.select([sock], [], [], left)[0]:
                break
            packet, _ = robot_bus.receive(sock)
            if packet and packet[0] == "pong":
                return packet[1]
    finally:
        sock.close()
    return None


class Subscription:
    HEARTBEAT_S = 0.2

    def __init__(self, msg_type, topic: str, callback) -> None:
        self.msg_type, self.topic, self.callback = msg_type, _topic(topic), callback
        self.sock = robot_bus.open_socket()
        self._last_heartbeat = 0.0

    def heartbeat(self) -> None:
        now = time.monotonic()
        if now - self._last_heartbeat >= self.HEARTBEAT_S:
            robot_bus.send(self.sock, ("sub", self.topic))
            self._last_heartbeat = now

    def take(self):
        """The newest waiting message (depth 1, keep last), or None."""
        latest = None
        while True:
            packet, _ = robot_bus.receive(self.sock)
            if packet is None:
                break
            if packet[0] == "msg" and packet[1] == self.topic:
                latest = packet[2]
        return None if latest is None else self.msg_type.from_wire(latest)

    def destroy(self) -> None:
        self.sock.close()


class Future:
    def __init__(self, client: "Client", request_id: int) -> None:
        self.client, self.request_id = client, request_id
        self._result = None
        self._done = False

    def done(self) -> bool:
        return self._done

    def result(self):
        return self._result

    def set_result(self, result) -> None:
        self._result, self._done = result, True


class Client:
    _ids = itertools.count(1)

    def __init__(self, srv_type, name: str) -> None:
        self.srv_type, self.name = srv_type, name
        self.sock = robot_bus.open_socket()
        self._pending: dict[int, Future] = {}

    def wait_for_service(self, timeout_sec: float | None = None) -> bool:
        deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
        while deadline is None or time.monotonic() < deadline:
            info = _robot_info()
            if info is not None and self.name in info["services"]:
                return True
            time.sleep(0.1)
        return False

    def call_async(self, request) -> Future:
        future = Future(self, next(self._ids))
        self._pending[future.request_id] = future
        robot_bus.send(self.sock, ("rpc", future.request_id, request.msg.api_id, request.msg.body))
        return future

    def remove_pending_request(self, future: Future) -> None:
        self._pending.pop(future.request_id, None)

    def poll(self, timeout: float) -> None:
        """Wait up to timeout for answers and complete their futures."""
        if not select.select([self.sock], [], [], max(timeout, 0.0))[0]:
            return
        while True:
            packet, _ = robot_bus.receive(self.sock)
            if packet is None:
                return
            if packet[0] == "rpc":
                _, request_id, status, body = packet
                future = self._pending.pop(request_id, None)
                if future is not None:
                    future.set_result(self.srv_type.Response(status, body))

    def destroy(self) -> None:
        self.sock.close()


class Node:
    def __init__(self, name: str) -> None:
        self.name = name
        self.subscriptions: list[Subscription] = []
        self.publishers: list[publisher.Publisher] = []
        self.clients: list[Client] = []

    def create_subscription(self, msg_type, topic: str, callback, qos_profile=None) -> Subscription:
        sub = Subscription(msg_type, topic, callback)
        self.subscriptions.append(sub)
        return sub

    def create_publisher(self, msg_type, topic: str, qos_profile=None) -> publisher.Publisher:
        pub = publisher.Publisher(msg_type, _topic(topic))
        self.publishers.append(pub)
        return pub

    def create_client(self, srv_type, name: str) -> Client:
        client = Client(srv_type, name)
        self.clients.append(client)
        return client

    def count_publishers(self, topic: str) -> int:
        info = _robot_info(timeout=0.05)
        return int(info is not None and _topic(topic) in info["publishes"])

    def destroy_node(self) -> None:
        for item in (*self.subscriptions, *self.publishers, *self.clients):
            item.destroy()
        self.subscriptions, self.publishers, self.clients = [], [], []


def create_node(name: str, **kwargs) -> Node:
    return Node(name)


def spin_until_future_complete(node: Node, future: Future, timeout_sec: float | None = None) -> None:
    deadline = None if timeout_sec is None else time.monotonic() + timeout_sec
    while not future.done():
        left = 0.1 if deadline is None else deadline - time.monotonic()
        if left <= 0:
            return
        future.client.poll(min(left, 0.1))
