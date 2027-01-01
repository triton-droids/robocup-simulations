"""Booster K1/T1 under triton-droids/embedded's generic stack (adapter + safety + optional vision/mux/gaze).

Besides this package, it launches three packages from triton-droids/embedded that this repo does
not contain: `humanoid_safety` (safety.launch.py), `humanoid_vision` (gaze_tracker_node) and
`humanoid_bringup` (action_mux_node). Build them from embedded in the same workspace, or turn
each off (enable_safety / enable_gaze_tracking / enable_action_mux:=false).
enable_vision:=true (K1 only) adds this repo's `booster_k1_vision`.
`booster_adapter.launch.py` starts the adapter alone and needs none of them.
"""
from __future__ import annotations

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    GroupAction,
    IncludeLaunchDescription,
    OpaqueFunction,
    SetEnvironmentVariable,
)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

from booster_sdk_client.caps import load_caps


def _flag(context, name: str) -> bool:
    val = LaunchConfiguration(name).perform(context).strip().lower()
    if val not in ('true', 'false'):
        raise ValueError(f'{name} must be true or false, got {val!r}')
    return val == 'true'


def _build_booster_nodes(context):
    arg = LaunchConfiguration
    model = arg('platform_model').perform(context).strip().lower()
    caps_file = arg('caps_file').perform(context).strip()
    caps = load_caps(model, caps_file)
    head_caps = caps.get('head') or {}

    enable_safety = _flag(context, 'enable_safety')
    req_estop = arg('require_estop_mode').perform(context).strip().lower()
    if not enable_safety and req_estop == 'auto':
        req_estop = 'false'

    actions = [
        Node(
            package='booster_platform_adapter',
            executable='booster_adapter_node',
            name='booster_adapter_node',
            output='screen',
            ros_arguments=['--log-level', arg('log_level')],
            parameters=[{
                'platform_model': model,
                'dry_run': _flag(context, 'dry_run'),
                'sdk_backend': arg('sdk_backend').perform(context),
                'sim_booster_dir': arg('sim_booster_dir').perform(context),
                'sim_realtime_factor': float(arg('sim_realtime_factor').perform(context)),
                'sdk_domain_id': int(arg('sdk_domain_id').perform(context)),
                'network_interface': arg('network_interface').perform(context),
                'robot_name': arg('robot_name').perform(context),
                'head_only': _flag(context, 'head_only'),
                'use_soccer_mode': _flag(context, 'use_soccer_mode'),
                'estop_mode': arg('estop_mode').perform(context),
                'require_estop_mode': req_estop,
                'restamp_imu_to_local_clock': _flag(context, 'restamp_imu_to_local_clock'),
                'booster_topic_prefix': arg('booster_topic_prefix').perform(context),
                'booster_imu_topic': arg('booster_imu_topic').perform(context),
                'booster_odom_topic': arg('booster_odom_topic').perform(context),
                'caps_file': caps_file,
            }],
        )
    ]

    if enable_safety:
        safety_cfg = arg('safety_config_file').perform(context).strip()
        if not safety_cfg:
            safety_cfg = PathJoinSubstitution([
                FindPackageShare('booster_platform_adapter'),
                'config',
                'safety_booster.yaml',
            ])
        actions.append(
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            PathJoinSubstitution([
                                FindPackageShare('humanoid_safety'),
                                'launch',
                                'safety.launch.py',
                            ])
                        ),
                        launch_arguments={
                            'mode': 'supervisor',
                            'log_level': arg('log_level'),
                            'safety_config': safety_cfg,
                            'fall_detection_enabled': arg('fall_detection_enabled'),
                            'trip_on_imu_timeout': arg('trip_on_imu_timeout'),
                            'status_reliability': 'best_effort',
                            'ros_domain_id': arg('ros_domain_id'),
                        }.items(),
                    )
                ],
            )
        )

    enable_gaze = _flag(context, 'enable_gaze_tracking')
    if _flag(context, 'enable_vision'):
        if model != 'booster_k1':
            raise ValueError(f'enable_vision:=true supports only booster_k1, got {model!r}')
        vision_args = {
            'publish_camera_tf': arg('vision_publish_camera_tf'),
            'enable_gaze_tracking': str(enable_gaze).lower(),
        }
        vision_params = arg('vision_params_file').perform(context).strip()
        if vision_params:
            vision_args['params_file'] = vision_params
        actions.append(
            GroupAction(
                scoped=True,
                actions=[
                    IncludeLaunchDescription(
                        PythonLaunchDescriptionSource(
                            PathJoinSubstitution([
                                FindPackageShare('booster_k1_vision'),
                                'launch',
                                'k1_vision.launch.py',
                            ])
                        ),
                        launch_arguments=vision_args.items(),
                    )
                ],
            )
        )
        # The vision launch starts the one gaze node, with the timeout, delay and
        # CameraInfo topic that match the detector.
        enable_gaze = False

    if enable_gaze:
        yaw_min = float(head_caps.get('yaw_min_rad') if head_caps.get('yaw_min_rad') is not None else -1.0)
        yaw_max = float(head_caps.get('yaw_max_rad') if head_caps.get('yaw_max_rad') is not None else 1.0)
        pitch_min = float(head_caps.get('pitch_min_rad') if head_caps.get('pitch_min_rad') is not None else -0.3)
        pitch_max = float(head_caps.get('pitch_max_rad') if head_caps.get('pitch_max_rad') is not None else 0.8)
        camera_info_topic = arg('camera_info_topic').perform(context).strip()
        if not camera_info_topic:
            camera_info_topic = (
                '/boostercamera/head/depth/camera_info'
                if model == 'booster_k1'
                else '/camera/camera/color/camera_info'
            )
        actions.append(
            Node(
                package='humanoid_vision',
                executable='gaze_tracker_node',
                name='gaze_tracker_node',
                output='screen',
                ros_arguments=['--log-level', arg('log_level')],
                parameters=[{
                    'imu_topic': '/imu/data',
                    'camera_info_topic': camera_info_topic,
                    'gaze_topic': '/platform/gaze_target',
                    'yaw_min_rad': yaw_min,
                    'yaw_max_rad': yaw_max,
                    'pitch_min_rad': pitch_min,
                    'pitch_max_rad': pitch_max,
                }],
            )
        )

    if _flag(context, 'enable_action_mux'):
        actions.append(
            Node(
                package='humanoid_bringup',
                executable='action_mux_node',
                name='action_mux_node',
                output='screen',
                ros_arguments=['--log-level', arg('log_level')],
                parameters=[{
                    'require_estop_signal': _flag(context, 'enable_safety'),
                }],
            )
        )

    return actions


def generate_launch_description():
    arg = LaunchConfiguration
    return LaunchDescription([
        DeclareLaunchArgument(
            'platform_model', default_value='booster_k1',
            choices=['booster_k1', 'booster_t1'],
            description='Booster model identifier (booster_k1 or booster_t1)',
        ),
        DeclareLaunchArgument(
            'dry_run', default_value='true',
            description='true: SDK stub; false: real Booster SDK / ROS 2 RPC',
        ),
        DeclareLaunchArgument(
            'sdk_backend', default_value='auto',
            choices=['auto', 'stub', 'python_sdk', 'ros2_rpc', 'mujoco'],
            description='Booster SDK transport when dry_run:=false (mujoco: a simulated K1, no robot)',
        ),
        DeclareLaunchArgument(
            'sim_booster_dir', default_value='',
            description='sdk_backend:=mujoco: robocup-simulations/booster (default: $K1_BOOSTER_DIR or the source tree)',
        ),
        DeclareLaunchArgument(
            'sim_realtime_factor', default_value='1.0',
            description='sdk_backend:=mujoco: simulation speed relative to real time',
        ),
        DeclareLaunchArgument('sdk_domain_id', default_value='0'),
        DeclareLaunchArgument('network_interface', default_value=''),
        DeclareLaunchArgument('robot_name', default_value=''),
        DeclareLaunchArgument(
            'head_only', default_value='false', choices=['true', 'false'],
            description='Forward RotateHead only and allow kCustom mode (for booster_deploy RL policies)',
        ),
        DeclareLaunchArgument('use_soccer_mode', default_value='false'),
        DeclareLaunchArgument(
            'estop_mode', default_value='kDamping',
            choices=['kDamping', 'kPrepare'],
            description='Booster RobotMode requested on /safety/estop=True',
        ),
        DeclareLaunchArgument(
            'require_estop_mode', default_value='auto',
            choices=['auto', 'true', 'false'],
            description='Fail-closed before first /safety/estop (auto=true when dry_run:=false)',
        ),
        DeclareLaunchArgument('caps_file', default_value=''),
        DeclareLaunchArgument('booster_topic_prefix', default_value=''),
        DeclareLaunchArgument('booster_imu_topic', default_value='rt/imu/data'),
        DeclareLaunchArgument('booster_odom_topic', default_value='rt/odom'),
        DeclareLaunchArgument('restamp_imu_to_local_clock', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument(
            'enable_safety', default_value='true',
            choices=['true', 'false'],
            description='Start generic humanoid_safety supervisor (IMU fall/timeout/stuck)',
        ),
        DeclareLaunchArgument('safety_config_file', default_value=''),
        DeclareLaunchArgument('fall_detection_enabled', default_value=''),
        DeclareLaunchArgument('trip_on_imu_timeout', default_value=''),
        DeclareLaunchArgument('enable_action_mux', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument('enable_gaze_tracking', default_value='false', choices=['true', 'false']),
        DeclareLaunchArgument(
            'enable_vision', default_value='false', choices=['true', 'false'],
            description='booster_k1 only: start booster_k1_vision (ball detection and tracking)',
        ),
        DeclareLaunchArgument(
            'vision_params_file', default_value='',
            description='enable_vision:=true: parameters for vision and gaze (empty: k1_vision.yaml)',
        ),
        DeclareLaunchArgument(
            'vision_publish_camera_tf', default_value='false', choices=['true', 'false'],
            description='enable_vision:=true: publish the default_cam transform for raw RGB',
        ),
        DeclareLaunchArgument(
            'camera_info_topic', default_value='',
            description='enable_gaze_tracking:=true: CameraInfo topic for gaze_tracker_node (empty: /boostercamera/head/depth/camera_info on booster_k1, /camera/camera/color/camera_info on booster_t1)',
        ),
        DeclareLaunchArgument('log_level', default_value='info'),
        DeclareLaunchArgument(
            'ros_domain_id',
            default_value=EnvironmentVariable('ROS_DOMAIN_ID', default_value='0'),
        ),
        DeclareLaunchArgument(
            'localhost_only', default_value='0',
            description='0 allows DDS discovery across Booster compute/motion boards; 1 confines to localhost',
        ),
        SetEnvironmentVariable('ROS_DOMAIN_ID', arg('ros_domain_id')),
        SetEnvironmentVariable('ROS_LOCALHOST_ONLY', arg('localhost_only')),
        OpaqueFunction(function=_build_booster_nodes),
    ])
