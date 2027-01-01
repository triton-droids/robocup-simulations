"""Start K1 vision on existing camera and TF streams, optionally with gaze tracking."""

import math

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    config = LaunchConfiguration("params_file")
    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "params_file",
                default_value=PathJoinSubstitution(
                    [
                        FindPackageShare("booster_k1_vision"),
                        "config",
                        "k1_vision.yaml",
                    ]
                ),
            ),
            DeclareLaunchArgument(
                "publish_camera_tf",
                default_value="false",
                choices=["true", "false"],
                description="Publish the legacy default_cam transform for raw RGB.",
            ),
            DeclareLaunchArgument(
                "enable_gaze_tracking", default_value="false", choices=["true", "false"]
            ),
            # The legacy raw RGB profile uses default_cam. Match the 2.4 degree
            # upward correction from embedded's K1 robot.launch.py.
            Node(
                package="tf2_ros",
                executable="static_transform_publisher",
                name="k1_camera_frame_tf",
                condition=IfCondition(LaunchConfiguration("publish_camera_tf")),
                arguments=[
                    "--frame-id",
                    "head_booster_stereo_rgb_link",
                    "--child-frame-id",
                    "default_cam",
                    "--roll",
                    f"{math.radians(2.4):.6f}",
                ],
            ),
            Node(
                package="booster_k1_vision",
                executable="ball_chase_vision",
                output="screen",
                parameters=[config],
                # Match the upstream behavior-tree launch, isolating legacy motion requests.
                remappings=[
                    ("/ball_chase/cmd_vel", "/ball_chase/legacy_cmd_vel"),
                    ("/walk/kick", "/ball_chase/legacy_kick"),
                ],
            ),
            # From triton-droids/embedded, as in booster_platform_adapter's booster_robot.launch.py.
            Node(
                package="humanoid_vision",
                executable="gaze_tracker_node",
                name="gaze_tracker_node",
                output="screen",
                condition=IfCondition(LaunchConfiguration("enable_gaze_tracking")),
                parameters=[config],
            ),
        ]
    )
