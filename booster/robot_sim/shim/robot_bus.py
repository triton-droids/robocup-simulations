"""The wire between the stand-in rclpy (deploy.py's side) and robot_sim.py (the robot).

The Mac has no ROS 2, so the topics and the RPC service booster_deploy uses on the K1 travel
as pickled tuples over localhost UDP to robot_sim.py, which listens on ROBOT_PORT:

  to the robot     ("sub", topic)                 a subscriber's heartbeat (every 0.2 s)
                   ("pub", topic, payload)        a published message (joint_ctrl)
                   ("rpc", id, api_id, body)      a booster_rpc_service call
                   ("ping",)                      is the robot there?
  from the robot   ("msg", topic, payload)        a message on a topic it publishes
                   ("rpc", id, status, body)      the answer to a call
                   ("pong", topics)               it is there, and publishes these topics

A payload is the message's fields as plain Python (msg.to_wire()).
"""

from __future__ import annotations

import os
import pickle
import socket

ROBOT_PORT = int(os.environ.get("ROBOT_SIM_PORT", "47510"))
ROBOT_ADDR = ("127.0.0.1", ROBOT_PORT)
MAX_PACKET = 65000


def open_socket() -> socket.socket:
    """A UDP socket on an ephemeral localhost port, for one publisher, subscriber or client."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    s.setblocking(False)
    return s


def open_socket_at(port: int) -> socket.socket:
    """The robot's own socket, on the port everyone sends to."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", port))
    s.setblocking(False)
    return s


def send(sock: socket.socket, packet: tuple, addr=None) -> None:
    """To addr, or to the robot."""
    try:
        sock.sendto(pickle.dumps(packet, protocol=pickle.HIGHEST_PROTOCOL), addr or ROBOT_ADDR)
    except OSError:  # the robot is not running: like DDS, nobody gets it
        pass


def receive(sock: socket.socket):
    """(packet, addr) of the next waiting packet, or (None, None)."""
    try:
        data, addr = sock.recvfrom(MAX_PACKET)
    except (BlockingIOError, InterruptedError):
        return None, None
    except OSError:  # e.g. ECONNREFUSED after a send to a closed port
        return None, None
    return pickle.loads(data), addr
