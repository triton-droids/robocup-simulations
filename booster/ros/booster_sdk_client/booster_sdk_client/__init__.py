"""Booster K1/T1 SDK client: protocol constants, real SDK backends, dry-run stub, capability manifests.

No ROS import at module level: the real backends take an optional ROS node by injection, and
import ``booster_robotics_sdk_python`` / ``booster_msgs`` lazily when they are constructed.
"""
