"""Unit tests and live launch smoke test for booster_platform_adapter."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import pytest

rclpy = pytest.importorskip('rclpy')
platform_msgs = pytest.importorskip('platform_interfaces.msg')
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from platform_interfaces.msg import GazeTarget, HighLevelAction, PlatformStatus
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from std_msgs.msg import Bool
from tf2_msgs.msg import TFMessage

from booster_platform_adapter.adapter_node import (
    BoosterAdapterNode,
    is_stamp_expired,
    point_in_base_to_gaze_angles,
)
from booster_sdk_client.sdk_protocol import FallDownStateCode
from booster_sdk_client.sdk_stub import BoosterSdkStub


def test_is_stamp_expired():
    assert is_stamp_expired(0, 0, 10_000_000_000) is False
    assert is_stamp_expired(10, 0, 9_999_999_999) is False
    assert is_stamp_expired(10, 0, 10_000_000_000) is False
    assert is_stamp_expired(10, 0, 10_000_000_001) is True


def test_adapter_dispatches_actions_clamps_and_enforces_valid_until():
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        node = BoosterAdapterNode(sdk=stub)
        try:
            now_ns = node.get_clock().now().nanoseconds

            # 1. Valid HighLevelAction with velocity > cap, gaze > cap, mode=WALK
            action = HighLevelAction()
            action.header.frame_id = 'base_footprint'
            future_ns = now_ns + 5_000_000_000
            action.valid_until.sec = future_ns // 1_000_000_000
            action.valid_until.nanosec = future_ns % 1_000_000_000
            action.velocity_valid = True
            action.vx = 5.0   # clamped to 1.0
            action.vy = -2.0  # clamped to -0.3
            action.wz = 3.0   # clamped to 1.0
            action.gaze_valid = True
            action.gaze.mode = GazeTarget.MODE_ANGLES
            action.gaze.gaze_yaw_rad = 3.0     # clamped to 1.012
            action.gaze.gaze_pitch_rad = -3.0  # clamped to -0.314
            action.mode_request = HighLevelAction.MODE_WALK

            node._on_action(action)

            apis = [c.api for c in stub.calls]
            assert apis == ['ChangeMode', 'Move', 'RotateHead']
            assert stub.calls[0].args['mode'] == 'kWalking'
            assert stub.calls[1].args == {'vx': pytest.approx(1.0), 'vy': pytest.approx(-0.3), 'vyaw': pytest.approx(1.0)}
            assert stub.calls[2].args['pitch'] == pytest.approx(-0.314)
            assert stub.calls[2].args['yaw'] == pytest.approx(1.012)

            # 1b. Kick suppresses Move() on same frame (even with velocity_valid=True)
            stub.calls.clear()
            kick_act = HighLevelAction()
            kick_act.valid_until = action.valid_until
            kick_act.velocity_valid = True
            kick_act.vx = 0.0
            kick_act.kick_type = HighLevelAction.KICK_KICK
            kick_act.kick_foot = HighLevelAction.FOOT_RIGHT
            kick_act.kick_direction_rad = 0.2
            kick_act.kick_ball_speed_m_s = 4.0
            node._on_action(kick_act)
            assert [c.api for c in stub.calls] == ['VisualKick']
            assert stub.calls[0].args['kick_type'] == 'kick'
            assert stub.calls[0].args['foot'] == 'right'
            assert node._state == PlatformStatus.STATE_KICK

            # 2. Expired HighLevelAction must be rejected and fail-closed to Move(0, 0, 0)
            stub.calls.clear()
            expired = HighLevelAction()
            expired.valid_until.sec = 1
            expired.valid_until.nanosec = 0
            expired.velocity_valid = True
            expired.vx = 0.5
            expired.kick_type = HighLevelAction.KICK_PASS
            node._on_action(expired)
            assert len(stub.calls) == 1
            assert stub.calls[0].api == 'Move'
            assert stub.calls[0].args == {'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0}

            # 3. MODE_DAMPING accepted even when valid_until expired; repeated 20Hz calls are edge-triggered
            stub.calls.clear()
            damp = HighLevelAction()
            damp.valid_until.sec = 1
            damp.mode_request = HighLevelAction.MODE_DAMPING
            node._on_action(damp)
            assert [c.api for c in stub.calls] == ['Move', 'StopVisualKick', 'ChangeMode']
            assert stub.calls[-1].args['mode'] == 'kDamping'

            stub.calls.clear()
            for _ in range(10):
                node._on_action(damp)
            assert stub.calls == []  # Edge-triggered: zero redundant ChangeMode RPC spam!

            # 4. MODE_GETUP suppresses Move(0,0,0) + dispatches 3D GazeTarget
            stub.calls.clear()
            getup = HighLevelAction()
            getup.velocity_valid = True
            getup.vx = 0.0
            getup.mode_request = HighLevelAction.MODE_GETUP
            getup.gaze_valid = True
            getup.gaze.mode = GazeTarget.MODE_POINT_3D
            getup.gaze.target_point.header.frame_id = 'odom'
            getup.gaze.target_point.point.x = 2.5
            node._on_action(getup)
            assert [c.api for c in stub.calls] == ['GetUp', 'RotateHead']
            assert stub.calls[1].args['frame_id'] == 'odom'
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_adapter_relays_booster_rt_topics():
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        adapter = BoosterAdapterNode(sdk=stub)
        probe = rclpy.create_node('booster_relay_probe')
        received = {'imu': 0, 'imu_raw': 0, 'odom': 0, 'joints': 0, 'tf': 0}
        try:
            probe.create_subscription(
                Imu, '/imu/data', lambda _: received.__setitem__('imu', received['imu'] + 1),
                qos_profile_sensor_data,
            )
            probe.create_subscription(
                Imu, '/imu/data_raw', lambda _: received.__setitem__('imu_raw', received['imu_raw'] + 1),
                qos_profile_sensor_data,
            )
            probe.create_subscription(Odometry, '/odom', lambda _: received.__setitem__('odom', received['odom'] + 1), 10)
            probe.create_subscription(JointState, '/joint_states', lambda _: received.__setitem__('joints', received['joints'] + 1), 10)
            probe.create_subscription(TFMessage, '/tf', lambda _: received.__setitem__('tf', received['tf'] + 1), 10)

            imu_pub = probe.create_publisher(Imu, 'rt/imu/data', 10)
            odom_pub = probe.create_publisher(Odometry, 'rt/odom', 10)
            joint_pub = probe.create_publisher(JointState, 'rt/joint_states', 10)
            tf_pub = probe.create_publisher(TFMessage, 'rt/tf', 10)

            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and any(v == 0 for v in received.values()):
                imu_pub.publish(Imu())
                odom_pub.publish(Odometry())
                joint_pub.publish(JointState(name=['aahead_yaw_joint'], position=[0.1]))
                tf_pub.publish(TFMessage())
                rclpy.spin_once(adapter, timeout_sec=0.05)
                rclpy.spin_once(probe, timeout_sec=0.05)

            assert all(v >= 1 for v in received.values()), f'Missing relayed topics: {received}'
        finally:
            probe.destroy_node()
            adapter.destroy_node()
    finally:
        rclpy.shutdown()


def test_booster_launch_smoke_fake_high_level_action():
    """Launch booster_adapter.launch.py, publish a fake HighLevelAction, and verify
    the adapter prints the planned Booster SDK calls."""
    env = os.environ.copy()
    env['ROS_DOMAIN_ID'] = '97'
    env['ROS_LOCALHOST_ONLY'] = '1'
    # A CycloneDDS config that already selects lo makes Humble abort with
    # "lo: the same interface may not be selected twice" under ROS_LOCALHOST_ONLY=1.
    env.pop('CYCLONEDDS_URI', None)

    proc = subprocess.Popen(
        [
            'ros2', 'launch', 'booster_platform_adapter', 'booster_adapter.launch.py',
            'platform_model:=booster_k1', 'dry_run:=true', 'log_level:=info',
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=env,
        start_new_session=True,
    )

    output = ''
    sender = None
    sender_error: BaseException | None = None
    try:
        # Run a short isolated sender process in the same ROS_DOMAIN_ID=97 so
        # this test does not depend on parent-process domain state.
        sender_code = (
            'import time, rclpy\n'
            'from rclpy.qos import QoSProfile, ReliabilityPolicy, DurabilityPolicy\n'
            'from platform_interfaces.msg import GazeTarget, HighLevelAction, PlatformStatus\n'
            'rclpy.init()\n'
            'node = rclpy.create_node("booster_smoke_sender")\n'
            'qos = QoSProfile(depth=2, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)\n'
            'got_status = []\n'
            'node.create_subscription(PlatformStatus, "/platform/status", lambda m: got_status.append(m), qos)\n'
            'pub = node.create_publisher(HighLevelAction, "/platform/high_level_action", qos)\n'
            't0 = time.monotonic()\n'
            'while time.monotonic() - t0 < 12.0 and not got_status:\n'
            '    rclpy.spin_once(node, timeout_sec=0.1)\n'
            'assert got_status, "Did not receive /platform/status from booster_adapter_node"\n'
            'assert got_status[-1].platform_name == "booster_k1"\n'
            'msg = HighLevelAction()\n'
            'msg.header.frame_id = "base_footprint"\n'
            'msg.velocity_valid = True\n'
            'msg.vx = 0.45\n'
            'msg.vy = 0.10\n'
            'msg.wz = -0.25\n'
            'msg.gaze_valid = True\n'
            'msg.gaze.mode = GazeTarget.MODE_ANGLES\n'
            'msg.gaze.gaze_yaw_rad = 0.35\n'
            'msg.gaze.gaze_pitch_rad = 0.15\n'
            'msg.mode_request = HighLevelAction.MODE_WALK\n'
            'for _ in range(3):\n'
            '    pub.publish(msg)\n'
            '    rclpy.spin_once(node, timeout_sec=0.1)\n'
            'kick_msg = HighLevelAction()\n'
            'kick_msg.kick_type = HighLevelAction.KICK_KICK\n'
            'kick_msg.kick_foot = HighLevelAction.FOOT_LEFT\n'
            'kick_msg.kick_direction_rad = 0.05\n'
            'kick_msg.kick_ball_speed_m_s = 3.0\n'
            'pub.publish(kick_msg)\n'
            'rclpy.spin_once(node, timeout_sec=0.1)\n'
            'getup = HighLevelAction()\n'
            'getup.mode_request = HighLevelAction.MODE_GETUP\n'
            'pub.publish(getup)\n'
            'for _ in range(5):\n'
            '    rclpy.spin_once(node, timeout_sec=0.1)\n'
            'node.destroy_node()\n'
            'rclpy.shutdown()\n'
        )
        try:
            sender = subprocess.run(
                ['python3', '-c', sender_code],
                env=env,
                capture_output=True,
                text=True,
                timeout=20,
            )
        except subprocess.TimeoutExpired as exc:
            sender_error = exc
    finally:
        # Stop the launch first so its output can be attached to any failure below.
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGINT)
        except ProcessLookupError:
            pass
        try:
            output, _ = proc.communicate(timeout=8)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            output, _ = proc.communicate(timeout=5)
        output = output or ''

    if sender_error is not None:
        raise AssertionError(f'Sender timed out: {sender_error}\nLAUNCH OUTPUT:\n{output}')
    assert sender is not None and sender.returncode == 0, (
        f'Sender failed:\nSTDOUT:{sender.stdout}\nSTDERR:{sender.stderr}\nLAUNCH OUTPUT:\n{output}'
    )
    assert '[BOOSTER_SDK_STUB] B1LocoClient::ChangeMode(mode=kWalking)' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::Move(vx=0.450, vy=0.100, vyaw=-0.250)' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::RotateHead(pitch=0.150, yaw=0.350)' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::VisualKick + rt/kick_ball(type=kick, foot=left' in output, output
    assert '[BOOSTER_SDK_STUB] B1LocoClient::GetUp()' in output, output


def test_point_in_base_gaze_projection_and_booster_status_callbacks():
    import math
    from types import SimpleNamespace

    # Point straight ahead and down (x=1, y=0, z=-1) -> yaw=0, pitch=+pi/4 (REP-103 +Y down)
    pitch, yaw = point_in_base_to_gaze_angles(1.0, 0.0, -1.0)
    assert yaw == pytest.approx(0.0, abs=1e-6)
    assert pitch == pytest.approx(math.pi / 4.0, abs=1e-6)

    # Point left (x=1, y=1, z=0) -> yaw=+pi/4, pitch=0
    pitch, yaw = point_in_base_to_gaze_angles(1.0, 1.0, 0.0)
    assert yaw == pytest.approx(math.pi / 4.0, abs=1e-6)
    assert pitch == pytest.approx(0.0, abs=1e-6)

    # Elevation measured from the head pitch axis: a point at head height is pitch 0,
    # a point 1 m below it at 1 m range is +pi/4.
    pitch, yaw = point_in_base_to_gaze_angles(2.0, 0.0, 0.248, head_height_m=0.248)
    assert pitch == pytest.approx(0.0, abs=1e-6)
    pitch, _ = point_in_base_to_gaze_angles(1.0, 0.0, -0.752, 0.248)
    assert pitch == pytest.approx(math.pi / 4.0, abs=1e-6)
    assert point_in_base_to_gaze_angles(0.0, 0.0, 0.248, 0.248) is None

    rclpy.init()
    try:
        stub = BoosterSdkStub()
        node = BoosterAdapterNode(sdk=stub)
        try:
            # booster_k1 default: head pitch axis 0.248 m above base_link (K1_22dof.xml)
            assert node._head_pitch_height_m == pytest.approx(0.248)
            # 3D GazeTarget directly in base_link projects to RotateHead(pitch, yaw)
            gaze = GazeTarget()
            gaze.mode = GazeTarget.MODE_POINT_3D
            gaze.target_point.header.frame_id = 'base_link'
            gaze.target_point.point.x = 1.0
            gaze.target_point.point.y = 0.0
            gaze.target_point.point.z = -0.752  # 1 m below the head pitch axis
            node._on_gaze(gaze)
            assert stub.calls[-1].api == 'RotateHead'
            assert stub.calls[-1].args['pitch'] == pytest.approx(math.pi / 4.0, abs=1e-4)
            assert stub.calls[-1].args['yaw'] == pytest.approx(0.0, abs=1e-4)

            # FallDownState & BatteryState map into PlatformStatus fields
            node._on_fall_down_msg(SimpleNamespace(fall_down_state=int(FallDownStateCode.HAS_FALLEN)))
            assert node._fallen is True
            assert node._state == PlatformStatus.STATE_FALLEN

            node._on_fall_down_msg(SimpleNamespace(fall_down_state=int(FallDownStateCode.IS_READY)))
            assert node._fallen is False
            assert node._state == PlatformStatus.STATE_STAND

            node._on_battery_msg(SimpleNamespace(soc=82.5, voltage=49.3))
            assert node._battery_percentage == pytest.approx(82.5)
            assert node._battery_voltage_v == pytest.approx(49.3)
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_adapter_estop_fail_closed_gaze_gate_kick_recovery_caps_and_tf():
    rclpy.init()
    try:
        stub = BoosterSdkStub()
        node = BoosterAdapterNode(sdk=stub)
        try:
            # 1. Explicit /safety/estop=True triggers safe-stop and blocks BOTH action and direct gaze
            node._on_action(HighLevelAction(kick_type=HighLevelAction.KICK_KICK))
            stub.calls.clear()
            node._on_estop(Bool(data=True))
            assert node._estop_active is True
            assert node._state == PlatformStatus.STATE_ESTOP
            assert [c.api for c in stub.calls] == ['Move', 'StopVisualKick', 'ChangeMode']
            assert stub.calls[-1].args['mode'] == 'kDamping'

            # Direct /platform/gaze_target MUST be rejected while estopped
            stub.calls.clear()
            g = GazeTarget()
            g.mode = GazeTarget.MODE_ANGLES
            g.gaze_yaw_rad = 0.4
            g.gaze_pitch_rad = 0.2
            node._on_gaze(g)
            act = HighLevelAction()
            act.velocity_valid = True
            act.vx = 0.5
            node._on_action(act)
            assert stub.calls == []

            # Clear estop after kDamping -> STATE_DAMPING; after kPrepare -> STATE_PREPARE
            node._on_estop(Bool(data=False))
            assert node._estop_active is False
            assert node._state == PlatformStatus.STATE_DAMPING

            node._estop_mode = 'kPrepare'
            node._on_estop(Bool(data=True))
            assert node._state == PlatformStatus.STATE_ESTOP
            node._on_estop(Bool(data=False))
            assert node._state == PlatformStatus.STATE_PREPARE

            # Topic prefix helper rewrites rt/X -> /X
            node._topic_prefix = '/'
            assert node._apply_topic_prefix('rt/low_state') == '/low_state'
            assert node._apply_topic_prefix('rt/fall_down') == '/fall_down'
            node._topic_prefix = ''

            # 2. Direct gaze deduplicates embedded HighLevelAction.gaze (single writer)
            stub.calls.clear()
            node._on_gaze(g)
            assert [c.api for c in stub.calls] == ['RotateHead']
            stub.calls.clear()
            act_with_gaze = HighLevelAction()
            act_with_gaze.gaze_valid = True
            act_with_gaze.gaze = g
            node._on_action(act_with_gaze)
            assert stub.calls == []  # deduplicated within gaze_dedup_window_s

            # 3. Kick holds undisturbed on subsequent zero-vel ticks, then auto-stops & increments kicks
            stub.calls.clear()
            node._on_action(HighLevelAction(kick_type=HighLevelAction.KICK_KICK))
            assert node._state == PlatformStatus.STATE_KICK
            stub.calls.clear()
            # Subsequent 20Hz mux zero-vel tick MUST NOT send Move(0,0,0) during active kick
            node._on_action(HighLevelAction(velocity_valid=True, vx=0.0, vy=0.0, wz=0.0))
            assert stub.calls == []
            node._kick_active_since_ns -= int(2.0 * 1_000_000_000)
            node._on_timer()
            assert 'StopVisualKick' in [c.api for c in stub.calls]
            assert node._state == PlatformStatus.STATE_STAND
            assert node._kicks_completed == 1

            # 3b. Explicit non-estop mode_request is NOT deduplicated away (retries after firmware rejection)
            stub.calls.clear()
            node._on_action(HighLevelAction(mode_request=HighLevelAction.MODE_WALK))
            node._on_action(HighLevelAction(mode_request=HighLevelAction.MODE_WALK))
            assert [c.api for c in stub.calls] == ['ChangeMode', 'ChangeMode']

            # 3c. /mode_manager/state & /walk/status published for task_bt_node compatibility
            import json
            mode_msgs: list[str] = []
            walk_msgs: list[str] = []
            node._mode_state_pub = type('P', (), {'publish': lambda self, m: mode_msgs.append(m.data)})()
            node._walk_status_pub = type('P', (), {'publish': lambda self, m: walk_msgs.append(m.data)})()
            node._state = PlatformStatus.STATE_STAND
            node._velocity_active = False
            node._on_timer()
            assert json.loads(mode_msgs[-1])['mode'] == 'stand'
            ws = json.loads(walk_msgs[-1])
            assert ws['standing'] is True and ws['kicks'] == 1

            # 4. _clamp_velocity preserves 0.0 and fails closed on None (no `or 1.0` bug)
            node.caps = {
                'locomotion': {'max_vx_m_s': 0.0, 'max_vy_m_s': None, 'max_wz_rad_s': 0.5},
                'head': {'yaw_min_rad': None, 'yaw_max_rad': 0.5, 'pitch_min_rad': -0.2, 'pitch_max_rad': None},
            }
            assert node._clamp_velocity(0.8, 0.5, 1.0) == (0.0, 0.0, 0.5)
            pitch, yaw = node._clamp_head(0.1, 0.2)
            assert pitch == pytest.approx(0.1)
            assert yaw == pytest.approx(0.2)

            # 5. rt/tf and rt/tf_static normalize Booster `trunk` -> REP-105 `base_link`,
            #    and rt/odom broadcasts odom -> base_link when rt/tf omits it
            relayed_tfs: list[TFMessage] = []
            relayed_static_tfs: list[TFMessage] = []
            node._tf_pub = type('P', (), {'publish': lambda self, m: relayed_tfs.append(m)})()
            node._tf_static_pub = type('P', (), {'publish': lambda self, m: relayed_static_tfs.append(m)})()
            tf_msg = TFMessage()
            ts = TransformStamped()
            ts.header.frame_id = 'odom'
            ts.child_frame_id = 'trunk'
            tf_msg.transforms.append(ts)
            node._on_rt_tf(tf_msg)
            assert len(relayed_tfs) == 1
            assert relayed_tfs[0].transforms[0].child_frame_id == 'base_link'

            static_msg = TFMessage()
            ts_s = TransformStamped()
            ts_s.header.frame_id = 'trunk'
            ts_s.child_frame_id = 'camera_link'
            static_msg.transforms.append(ts_s)
            node._on_rt_tf_static(static_msg)
            # Merged /tf_static must contain BOTH base_link->base_footprint AND base_link->camera_link
            by_child = {t.child_frame_id: t for t in relayed_static_tfs[-1].transforms}
            assert 'base_footprint' in by_child
            assert by_child['camera_link'].header.frame_id == 'base_link'

            # Odom fallback TF broadcast when no recent rt/tf odom->base_link
            relayed_tfs.clear()
            node._last_tf_odom_to_base_ns = None
            relayed_odoms: list[Odometry] = []
            node._odom_pub = type('P', (), {'publish': lambda self, m: relayed_odoms.append(m)})()
            odom = Odometry()
            odom.header.frame_id = 'odom'
            odom.child_frame_id = 'trunk'  # Booster's (and sdk_mujoco's) body frame
            odom.pose.pose.position.x = 1.25
            node._on_rt_odom(odom)
            assert len(relayed_tfs) == 1
            assert relayed_tfs[0].transforms[0].header.frame_id == 'odom'
            assert relayed_tfs[0].transforms[0].child_frame_id == 'base_link'
            assert relayed_tfs[0].transforms[0].transform.translation.x == pytest.approx(1.25)
            # /odom is normalized trunk -> base_link without modifying the received message
            assert relayed_odoms[-1].child_frame_id == 'base_link'
            assert relayed_odoms[-1].header.frame_id == 'odom'
            assert relayed_odoms[-1].pose.pose.position.x == pytest.approx(1.25)
            assert odom.child_frame_id == 'trunk'

            # rt/imu/data in trunk -> /imu/data and /imu/data_raw in base_link
            imu_out: list[Imu] = []
            imu_raw_out: list[Imu] = []
            node._imu_pub = type('P', (), {'publish': lambda self, m: imu_out.append(m)})()
            node._imu_raw_pub = type('P', (), {'publish': lambda self, m: imu_raw_out.append(m)})()
            rt_imu = Imu()
            rt_imu.header.frame_id = 'trunk'
            rt_imu.angular_velocity.z = 0.7
            node._on_rt_imu(rt_imu)
            assert imu_out[-1].header.frame_id == 'base_link'
            assert imu_raw_out[-1].header.frame_id == 'base_link'
            assert imu_out[-1].angular_velocity.z == pytest.approx(0.7)
            assert rt_imu.header.frame_id == 'trunk'

            # 5b. LowState fallback produces valid sensor_msgs/Imu when rt/imu/data absent
            from types import SimpleNamespace
            relayed_imus: list[Imu] = []
            node._imu_pub = type('P', (), {'publish': lambda self, m: relayed_imus.append(m)})()
            node._last_rt_imu_rx_ns = None
            node._on_low_state_msg(
                SimpleNamespace(
                    imu_state=SimpleNamespace(rpy=[0.0, 0.0, 0.0], gyro=[0.1, 0.2, 0.3], acc=[0.0, 0.0, 9.81])
                )
            )
            assert len(relayed_imus) == 1
            assert relayed_imus[0].orientation.w == pytest.approx(1.0)
            assert relayed_imus[0].angular_velocity.z == pytest.approx(0.3)
        finally:
            node.destroy_node()

        # 6. require_estop_mode='true' fails closed BEFORE any /safety/estop arrives,
        #    and MUST NOT emit ChangeMode(kDamping) while estop is still unknown (None)
        stub2 = BoosterSdkStub()
        node2 = BoosterAdapterNode(sdk=stub2)
        try:
            node2._require_estop = True
            node2._estop_received = None
            node2._estop_active = node2._is_estopped()
            assert node2._estop_active is True
            node2._on_action(HighLevelAction(velocity_valid=True, vx=0.4, mode_request=HighLevelAction.MODE_DAMPING))
            node2._on_gaze(GazeTarget(mode=GazeTarget.MODE_ANGLES, gaze_yaw_rad=0.2))
            assert stub2.calls == []
        finally:
            node2.destroy_node()
    finally:
        rclpy.shutdown()


def test_adapter_async_sdk_dispatcher_non_blocking_and_preempts_on_estop():
    import threading

    rclpy.init()
    try:
        release = threading.Event()
        started = threading.Event()
        stub = BoosterSdkStub()
        orig_move = stub.move

        def slow_move(vx, vy, vyaw):
            if abs(vx) > 0.1:
                started.set()
                release.wait(timeout=2.0)
            return orig_move(vx, vy, vyaw)

        stub.move = slow_move  # type: ignore[method-assign]
        node = BoosterAdapterNode(sdk=stub)
        # Reconfigure dispatcher to async worker mode explicitly
        from booster_platform_adapter.adapter_node import _SdkDispatcher

        node._dispatcher.close()
        node._dispatcher = _SdkDispatcher(stub, async_enabled=True)
        try:
            t0 = time.monotonic()
            node._on_action(HighLevelAction(velocity_valid=True, vx=0.5))
            # Callback returned immediately without blocking on slow_move!
            assert (time.monotonic() - t0) < 0.2
            assert started.wait(timeout=1.0)

            # Enqueue stale move + estop preemption
            node._on_action(HighLevelAction(velocity_valid=True, vx=0.8))
            node._on_estop(Bool(data=True))
            release.set()
            assert node.flush_sdk_dispatch(timeout_s=2.0)

            # Final SDK calls must end with Move(0,0,0) and ChangeMode(kDamping), NOT vx=0.8
            assert stub.calls[-2].api == 'Move'
            assert stub.calls[-2].args == {'vx': 0.0, 'vy': 0.0, 'vyaw': 0.0}
            assert stub.calls[-1].api == 'ChangeMode'
            assert stub.calls[-1].args['mode'] == 'kDamping'
        finally:
            release.set()
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_async_dispatcher_slow_change_mode_does_not_starve_move():
    """20 Hz MODE_WALK + vx=0.5 with a 50 ms ChangeMode: Move(0.5, 0, 0) still reaches the SDK
    promptly, and identical ChangeMode requests do not pile up in the queue."""
    import threading

    from booster_platform_adapter.adapter_node import _SdkDispatcher

    rclpy.init()
    try:
        stub = BoosterSdkStub()
        orig_change_mode = stub.change_mode
        lock = threading.Lock()
        first_move_t: list[float] = []

        def slow_change_mode(mode):
            time.sleep(0.05)  # as slow as the 20 Hz action period: the queue never drains
            with lock:
                return orig_change_mode(mode)

        orig_move = stub.move

        def timed_move(vx, vy, vyaw):
            with lock:
                if abs(vx - 0.5) < 1e-6 and not first_move_t:
                    first_move_t.append(time.monotonic())
                return orig_move(vx, vy, vyaw)

        stub.change_mode = slow_change_mode  # type: ignore[method-assign]
        stub.move = timed_move  # type: ignore[method-assign]
        node = BoosterAdapterNode(sdk=stub)
        node._dispatcher.close()
        node._dispatcher = _SdkDispatcher(stub, async_enabled=True)
        try:
            walk = HighLevelAction(mode_request=HighLevelAction.MODE_WALK, velocity_valid=True, vx=0.5)
            t0 = time.monotonic()
            max_pending = 0
            for _ in range(30):  # 1.5 s at 20 Hz
                node._on_action(walk)
                with node._dispatcher._cond:
                    max_pending = max(max_pending, len(node._dispatcher._discrete_queue))
                time.sleep(0.05)
            assert node.flush_sdk_dispatch(timeout_s=2.0)

            with lock:
                apis = [c.api for c in stub.calls]
                moves = [c.args for c in stub.calls if c.api == 'Move']
            assert first_move_t, f'Move(0.5) never dispatched: {apis}'
            assert first_move_t[0] - t0 < 0.3, first_move_t[0] - t0  # behind one ChangeMode at most
            assert len(moves) >= 10, apis  # Move keeps flowing while ChangeMode is requested at 20 Hz
            assert all(m == {'vx': pytest.approx(0.5), 'vy': 0.0, 'vyaw': 0.0} for m in moves)
            assert apis[0] == 'ChangeMode' and apis[1] == 'Move'  # dispatch order kept
            assert max_pending <= 1, max_pending  # identical pending ChangeMode coalesced
            assert 1 <= apis.count('ChangeMode') <= 30
        finally:
            node.destroy_node()
    finally:
        rclpy.shutdown()


def test_async_dispatcher_coalesces_only_identical_pending_change_mode():
    import threading

    from booster_platform_adapter.adapter_node import _SdkDispatcher

    release = threading.Event()
    started = threading.Event()
    ran: list[str] = []

    def blocker():
        started.set()
        release.wait(timeout=2.0)

    d = _SdkDispatcher(BoosterSdkStub(), async_enabled=True)
    try:
        d.dispatch_discrete(blocker)
        assert started.wait(timeout=1.0)
        mk = lambda m: (lambda: ran.append(m))  # noqa: E731
        assert d.dispatch_discrete(mk('walk'), tag=('ChangeMode', 'kWalking'))
        assert not d.dispatch_discrete(mk('walk'), tag=('ChangeMode', 'kWalking'))  # coalesced
        assert d.dispatch_discrete(mk('damp'), tag=('ChangeMode', 'kDamping'))
        assert d.dispatch_discrete(mk('walk'), tag=('ChangeMode', 'kWalking'))  # mode changed between
        assert d.dispatch_discrete(mk('getup'), tag=('GetUp',))
        assert d.dispatch_discrete(mk('walk'), tag=('ChangeMode', 'kWalking'))  # GetUp changes mode
        release.set()
        assert d.flush(timeout_s=2.0)
        assert ran == ['walk', 'damp', 'walk', 'getup', 'walk']
        # Once run, the same request is queued again (recovery retries reach the SDK).
        assert d.dispatch_discrete(mk('walk'), tag=('ChangeMode', 'kWalking'))
        assert d.flush(timeout_s=2.0)
        assert ran[-1] == 'walk'
    finally:
        release.set()
        d.close()


def test_booster_robot_launch_evaluates_without_embedded_packages():
    """booster_robot.launch.py builds its node list without humanoid_safety, humanoid_vision or
    humanoid_bringup installed: they are only named, and resolved when the launch runs.
    (Moved from embedded's test_platform_architecture.py.)"""
    import importlib.util

    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, OpaqueFunction
    from launch_ros.actions import Node

    path = Path(__file__).resolve().parents[1] / 'launch' / 'booster_robot.launch.py'
    spec = importlib.util.spec_from_file_location('booster_robot_launch_under_test', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    desc = mod.generate_launch_description()
    ctx = LaunchContext()
    for ent in desc.entities:
        if isinstance(ent, DeclareLaunchArgument):
            ent.visit(ctx)
    opaques = [e for e in desc.entities if isinstance(e, OpaqueFunction)]
    actions = opaques[-1].execute(ctx)

    nodes = set()
    for act in actions:
        if isinstance(act, Node):
            pkg = act._Node__package
            exe = act._Node__node_executable
            perform = lambda v: ''.join(  # noqa: E731
                p.perform(ctx) if hasattr(p, 'perform') else str(p) for p in v
            ) if isinstance(v, list) else str(v)
            nodes.add((perform(pkg), perform(exe)))
    assert ('booster_platform_adapter', 'booster_adapter_node') in nodes


def _robot_launch_actions(**overrides):
    import importlib.util

    from launch import LaunchContext
    from launch.actions import DeclareLaunchArgument, OpaqueFunction

    path = Path(__file__).resolve().parents[1] / 'launch' / 'booster_robot.launch.py'
    spec = importlib.util.spec_from_file_location('booster_robot_launch_under_test', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ctx = LaunchContext()
    ctx.launch_configurations.update(overrides)
    entities = mod.generate_launch_description().entities
    for ent in entities:
        if isinstance(ent, DeclareLaunchArgument):
            ent.visit(ctx)
    return [e for e in entities if isinstance(e, OpaqueFunction)][-1].execute(ctx)


@pytest.mark.parametrize('vision', ['false', 'true'])
def test_robot_launch_starts_one_gaze_node(vision):
    """With vision on, k1_vision.launch.py starts the gaze node, so this launch must not."""
    from launch.actions import GroupAction
    from launch_ros.actions import Node

    actions = _robot_launch_actions(
        enable_safety='false', enable_vision=vision, enable_gaze_tracking='true')
    own_gaze = [a for a in actions if isinstance(a, Node)
                and a._Node__node_executable == 'gaze_tracker_node']
    groups = [a for a in actions if isinstance(a, GroupAction)]
    assert (len(own_gaze), len(groups)) == ((0, 1) if vision == 'true' else (1, 0))


def test_robot_launch_rejects_vision_on_t1():
    with pytest.raises(ValueError, match='booster_k1'):
        _robot_launch_actions(platform_model='booster_t1', enable_vision='true')


def test_adapter_drives_mujoco_k1_end_to_end():
    """HighLevelAction topic -> adapter -> simulated K1 walking -> rt/odom -> adapter -> /odom.

    sdk_backend:=mujoco runs Booster's walk on the K1 MJCF (booster_sdk_client/sdk_mujoco.py),
    in real time. Needs mujoco and torch; skipped without them.
    """
    pytest.importorskip('mujoco')
    pytest.importorskip('torch')
    from booster_sdk_client.sdk_protocol import RobotMode

    from rclpy.executors import SingleThreadedExecutor

    rclpy.init(args=['--ros-args', '-p', 'dry_run:=false', '-p', 'sdk_backend:=mujoco'])
    try:
        adapter = BoosterAdapterNode()
        sim = adapter.sdk
        ctx_node = rclpy.create_node('booster_sim_probe')
        executor = SingleThreadedExecutor()
        executor.add_node(adapter)
        executor.add_node(ctx_node)
        odom = {'n': 0, 'x0': None, 'x': None}
        joints = {'names': None}
        status = {'state': None}

        def on_odom(msg):
            odom['n'] += 1
            if odom['x0'] is None:
                odom['x0'] = msg.pose.pose.position.x
            odom['x'] = msg.pose.pose.position.x

        ctx_node.create_subscription(Odometry, '/odom', on_odom, 10)
        ctx_node.create_subscription(JointState, '/joint_states', lambda m: joints.__setitem__('names', list(m.name)), 10)
        ctx_node.create_subscription(PlatformStatus, '/platform/status', lambda m: status.__setitem__('state', m.state), 10)
        latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                             durability=DurabilityPolicy.TRANSIENT_LOCAL)  # as safety_node publishes it
        estop_pub = ctx_node.create_publisher(Bool, '/safety/estop', latched)
        action_pub = ctx_node.create_publisher(HighLevelAction, '/platform/high_level_action', 10)

        def spin_for(seconds: float, action: HighLevelAction | None = None) -> None:
            end = time.monotonic() + seconds
            next_pub = 0.0
            while time.monotonic() < end:
                now = time.monotonic()
                if now >= next_pub:  # 20 Hz, like action_mux
                    estop_pub.publish(Bool(data=False))
                    if action is not None:
                        valid_ns = adapter.get_clock().now().nanoseconds + 300_000_000
                        action.valid_until.sec = valid_ns // 1_000_000_000
                        action.valid_until.nanosec = valid_ns % 1_000_000_000
                        action_pub.publish(action)
                    next_pub = now + 0.05
                executor.spin_once(timeout_sec=0.01)

        try:
            spin_for(1.0)  # estop clear, robot standing in kPrepare
            assert sim.get_mode() == RobotMode.kPrepare
            assert joints['names'] is not None and len(joints['names']) == 22

            walk = HighLevelAction()
            walk.header.frame_id = 'base_footprint'
            walk.mode_request = HighLevelAction.MODE_WALK
            walk.velocity_valid = True
            walk.vx = 0.5
            start = sim.state()
            spin_for(4.0, walk)
            moved = sim.state()
            diag = (f'calls={[c.formatted for c in sim.calls][-6:]} actions={adapter._actions_received} '
                    f'expired={adapter._actions_expired} estop={adapter._estop_active} state={adapter._state}')
            assert sim.get_mode() == RobotMode.kWalking, diag
            assert not moved.fallen
            assert moved.base_pos[0] - start.base_pos[0] > 1.0  # 0.5 m/s for 4 s, minus start-up
            assert odom['n'] > 50 and odom['x'] - odom['x0'] > 1.0  # relayed rt/odom
            assert status['state'] == PlatformStatus.STATE_WALK

            # Fail-closed estop: Move(0,0,0) and ChangeMode(kDamping) reach the simulated robot.
            adapter._on_estop(Bool(data=True))
            assert adapter.flush_sdk_dispatch(timeout_s=1.0)
            assert sim.get_mode() == RobotMode.kDamping
            assert sim.state().command == (0.0, 0.0, 0.0)
        finally:
            executor.shutdown()
            ctx_node.destroy_node()
            adapter.destroy_node()
        assert sim._thread is None  # destroy_node stopped the simulation
    finally:
        rclpy.shutdown()


def test_root_prefix_passthrough_prevents_imu_dual_publish_and_bridges_tf():
    """Physical K1 publishes /imu/data, /odom, /tf at '/'. With booster_topic_prefix:='/':
      - /imu/data is passthrough (no _imu_pub, _on_low_state_msg must NOT publish onto /imu/data)
      - static trunk -> base_link and base_link -> base_footprint TFs are published
      - native /odom still drives odom -> trunk TF without republishing /odom
      - booster_kick_topic respects booster_topic_prefix
    """
    from types import SimpleNamespace

    rclpy.init(args=['--ros-args', '-p', 'dry_run:=true', '-p', 'booster_topic_prefix:=/'])
    try:
        adapter = BoosterAdapterNode()
        try:
            assert adapter._native_imu_passthrough is True
            assert adapter._imu_pub is None
            assert adapter._native_odom_passthrough is True
            assert adapter._odom_pub is None
            assert adapter._odom_tf_only_sub is not None
            assert adapter._native_tf_passthrough is True

            # Static TF map bridges Booster's native trunk -> base_link -> base_footprint.
            assert 'base_link' in adapter._static_tf_map
            assert adapter._static_tf_map['base_link'].header.frame_id == 'trunk'
            assert 'base_footprint' in adapter._static_tf_map
            assert adapter._static_tf_map['base_footprint'].header.frame_id == 'base_link'

            # _on_low_state_msg must not crash or publish onto /imu/data or /imu/data_raw
            # when native /imu/data is passthrough.
            raw_msgs = []
            if adapter._imu_raw_pub is not None:
                adapter._imu_raw_pub.publish = raw_msgs.append
            fake_low = SimpleNamespace(
                imu_state=SimpleNamespace(
                    rpy=[0.0, 1.4, 0.0],
                    gyro=[0.0, 0.0, 0.0],
                    acc=[-9.6, 0.0, 1.5],
                )
            )
            adapter._on_low_state_msg(fake_low)
            assert raw_msgs == []

            # Passthrough /odom broadcasts odom -> trunk TF without republishing /odom.
            tf_msgs = []
            adapter._tf_pub.publish = tf_msgs.append
            odom = Odometry()
            odom.header.frame_id = 'odom'
            odom.child_frame_id = 'trunk'
            odom.pose.pose.position.x = 1.25
            odom.pose.pose.orientation.w = 1.0
            adapter._on_passthrough_odom_tf(odom)
            assert len(tf_msgs) == 1
            assert tf_msgs[0].transforms[0].header.frame_id == 'odom'
            assert tf_msgs[0].transforms[0].child_frame_id == 'trunk'
            assert tf_msgs[0].transforms[0].transform.translation.x == pytest.approx(1.25)

            # Prefix helper maps kick_ball consistently.
            assert adapter._apply_topic_prefix('rt/kick_ball') == '/kick_ball'
        finally:
            adapter.destroy_node()
    finally:
        rclpy.shutdown()


def test_head_only_reaches_the_sdk_with_rotate_head_only():
    """head_only: velocity, kick, get-up, mode changes, e-stop and shutdown never reach the SDK."""
    import rclpy
    from booster_platform_adapter.adapter_node import BoosterAdapterNode
    from booster_sdk_client.sdk_stub import BoosterSdkStub
    from platform_interfaces.msg import GazeTarget, HighLevelAction
    from std_msgs.msg import Bool

    rclpy.init(args=['--ros-args', '-p', 'dry_run:=false', '-p', 'head_only:=true',
                     '-p', 'estop_mode:=kPrepare', '-p', 'gaze_point_tf:=false'])
    try:
        stub = BoosterSdkStub()
        adapter = BoosterAdapterNode(sdk=stub)
        assert adapter._tf_listener is None

        def action(**fields):
            msg = HighLevelAction()
            for key, value in fields.items():
                setattr(msg, key, value)
            adapter._on_action(msg)

        gaze = GazeTarget()
        gaze.mode = GazeTarget.MODE_ANGLES
        gaze.gaze_yaw_rad, gaze.gaze_pitch_rad = 0.4, 0.2

        adapter._on_gaze(gaze)  # fail-closed until the first /safety/estop
        assert stub.calls == []
        adapter._on_estop(Bool(data=False))
        adapter._on_gaze(gaze)
        assert [c.api for c in stub.calls] == ['RotateHead']

        action(velocity_valid=True, vx=0.3, wz=0.5)
        action(kick_type=HighLevelAction.KICK_KICK)
        action(velocity_valid=True, vx=0.3)  # stops the kick
        for mode in ('WALK', 'STAND', 'PREPARE', 'GETUP', 'DAMPING', 'DISABLE'):
            action(mode_request=getattr(HighLevelAction, f'MODE_{mode}'))
        adapter._on_estop(Bool(data=True))
        adapter._on_gaze(gaze)  # gated by the e-stop
        adapter._on_estop(Bool(data=False))  # its ChangeMode was blocked: the robot still stands
        assert adapter._state == PlatformStatus.STATE_STAND
        adapter.destroy_node()
        assert [c.api for c in stub.calls] == ['RotateHead']
    finally:
        rclpy.shutdown()


@pytest.mark.parametrize('rate,low,high', [(50.0, 35, 55), (0.0, 250, 450)])
def test_native_odom_tf_rate(rate, low, high):
    """At a limited rate a timer takes the newest odometry; the topic does not wake the node."""
    import threading
    import time

    import rclpy
    from booster_platform_adapter.adapter_node import BoosterAdapterNode
    from booster_sdk_client.sdk_stub import BoosterSdkStub
    from nav_msgs.msg import Odometry
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.qos import qos_profile_sensor_data

    rclpy.init(args=['--ros-args', '-p', 'dry_run:=true', '-p', 'booster_topic_prefix:=/',
                     '-p', f'odom_tf_max_rate_hz:={rate}'])
    try:
        adapter = BoosterAdapterNode(sdk=BoosterSdkStub())
        source = rclpy.create_node('odom_source')
        pub = source.create_publisher(Odometry, '/odom', qos_profile_sensor_data)
        sent, last, stop = [], [0.0], threading.Event()
        adapter._tf_pub.publish = lambda m: sent.append((m.transforms[0].transform.translation.x, last[0]))

        def publish():
            odom = Odometry()
            odom.header.frame_id = 'odom'
            odom.pose.pose.orientation.w = 1.0
            while not stop.wait(1 / 450):
                odom.pose.pose.position.x += 1.0
                pub.publish(odom)
                last[0] = odom.pose.pose.position.x

        executor = SingleThreadedExecutor()
        executor.add_node(adapter)
        thread = threading.Thread(target=publish)
        thread.start()
        try:
            end = time.monotonic() + 0.5  # discovery
            while time.monotonic() < end:
                executor.spin_once(timeout_sec=0.05)
            sent.clear()
            end = time.monotonic() + 1.0
            while time.monotonic() < end:
                executor.spin_once(timeout_sec=0.05)
        finally:
            stop.set()
            thread.join()
        assert low <= len(sent) <= high
        behind = sorted(now - x for x, now in sent)
        assert behind[len(behind) // 2] <= 5  # messages of 2 ms
        executor.shutdown()
        source.destroy_node()
        adapter.destroy_node()
    finally:
        rclpy.shutdown()


def _verifying_adapter(*params):
    import rclpy
    from booster_platform_adapter.adapter_node import BoosterAdapterNode
    from booster_sdk_client.sdk_stub import BoosterSdkStub
    from std_msgs.msg import Bool

    args = ['--ros-args', '-p', 'dry_run:=false', '-p', 'verify_mode:="true"', '-p', 'gaze_point_tf:=false']
    for param in params:
        args += ['-p', param]
    rclpy.init(args=args)
    stub = BoosterSdkStub()
    adapter = BoosterAdapterNode(sdk=stub)
    adapter._mode_timer.cancel()  # the tests answer for the robot
    adapter._on_estop(Bool(data=False))
    clock = [time.monotonic_ns()]
    adapter._mono_ns = lambda: clock[0]
    sent = []
    adapter._status_pub.publish = sent.append

    def status(mode=None, later_s=2.0):
        """The status after the robot reported this mode, later_s after the last call."""
        clock[0] += int(later_s * 1e9)
        if mode is not None:
            adapter._on_robot_mode(mode, clock[0])
        adapter._on_timer()
        return sent[-1]

    return adapter, stub, status


def test_adapter_reports_the_mode_the_robot_is_really_in():
    import rclpy
    from booster_sdk_client.sdk_protocol import RobotMode
    from platform_interfaces.msg import HighLevelAction, PlatformStatus
    from std_msgs.msg import Bool

    adapter, stub, status = _verifying_adapter()
    try:
        first = status()
        assert (first.state, first.ready_for_commands) == (PlatformStatus.STATE_UNKNOWN, False)
        assert first.fault_reason == 'robot_mode_unreadable'
        limp = status(RobotMode.kDamping)
        assert (limp.state, limp.ready_for_commands, limp.fault_reason) == (
            PlatformStatus.STATE_DAMPING, False, '')
        assert status(RobotMode.kPrepare).state == PlatformStatus.STATE_PREPARE
        assert status(RobotMode.kWalking).state == PlatformStatus.STATE_STAND
        custom = status(RobotMode.kCustom)  # booster_deploy or someone else has the joints
        assert (custom.state, custom.ready_for_commands) == (PlatformStatus.STATE_UNKNOWN, False)
        assert custom.fault_reason == 'robot_mode_not_ours'

        # An answer while the robot still changes does not undo the request; a later one does.
        status(RobotMode.kPrepare)
        adapter._on_action(HighLevelAction(mode_request=HighLevelAction.MODE_WALK))
        assert status(RobotMode.kPrepare, later_s=0.5).state == PlatformStatus.STATE_WALK
        assert status(RobotMode.kPrepare).state == PlatformStatus.STATE_PREPARE

        # Silence: not ready again.
        status(RobotMode.kWalking)
        assert status(later_s=2.9).ready_for_commands
        assert not status(later_s=0.2).ready_for_commands

        # The remote brought a damped robot back up: the next e-stop has to damp it again.
        adapter._on_action(HighLevelAction(mode_request=HighLevelAction.MODE_DAMPING))
        status(RobotMode.kWalking)
        before = [c.api for c in stub.calls].count('ChangeMode')
        adapter._on_estop(Bool(data=True))
        assert [c.api for c in stub.calls].count('ChangeMode') == before + 1
        assert status(RobotMode.kDamping).state == PlatformStatus.STATE_ESTOP
        adapter.destroy_node()
    finally:
        rclpy.shutdown()


def test_head_only_adapter_lets_booster_deploy_walk_in_custom():
    import rclpy
    from booster_sdk_client.sdk_protocol import RobotMode
    from platform_interfaces.msg import PlatformStatus

    adapter, _, status = _verifying_adapter('head_only:=true')
    try:
        assert status(RobotMode.kDamping).state == PlatformStatus.STATE_DAMPING
        walking = status(RobotMode.kCustom)
        assert walking.state == PlatformStatus.STATE_STAND and walking.ready_for_commands
        adapter.destroy_node()
    finally:
        rclpy.shutdown()


def test_adapter_reads_the_mode_from_the_robots_service():
    """The service booster_deploy uses, with stand-ins for Booster's messages."""
    import json
    from types import SimpleNamespace as NS

    import rclpy
    from booster_sdk_client.sdk_protocol import RobotMode

    adapter, _, _ = _verifying_adapter()
    try:
        def answer(status=0, body='{"current_mode": 1}'):
            adapter._seen_mode = None
            adapter._on_mode_answer(NS(result=lambda: NS(msg=NS(status=status, body=body))), 5)
            return adapter._seen_mode

        assert answer() == RobotMode.kPrepare and adapter._seen_mode_ns == 5
        for bad in (dict(status=1), dict(body=''), dict(body='{}'), dict(body=json.dumps({'current_mode': 99}))):
            assert answer(**bad) is None, bad

        asked = []
        client = NS(srv_type=NS(Request=lambda: NS(msg=None)), service_is_ready=lambda: True,
                    call_async=lambda r: asked.append(r) or NS(done=lambda: False, add_done_callback=lambda f: None),
                    remove_pending_request=lambda f: asked.append('gave up'))
        fake = NS(BoosterApiReqMsg=lambda: NS(api_id=0, body=''))
        with mock.patch.dict(sys.modules, {'booster_interface': NS(msg=fake), 'booster_interface.msg': fake}):
            adapter._mode_client = client
            adapter._poll_robot_mode()
            adapter._poll_robot_mode()  # one question at a time
            assert [r.msg.api_id for r in asked] == [2018]
            adapter._mode_asked_ns -= 1_100_000_000
            adapter._poll_robot_mode()
            assert asked[1] == 'gave up' and len(asked) == 3
        adapter._mode_client = None
        adapter.destroy_node()
    finally:
        rclpy.shutdown()


def test_velocity_watchdog_ignores_system_clock_jumps():
    import rclpy
    from booster_platform_adapter.adapter_node import BoosterAdapterNode
    from booster_sdk_client.sdk_stub import BoosterSdkStub
    from platform_interfaces.msg import HighLevelAction
    from rclpy.clock import ClockType
    from rclpy.time import Time

    rclpy.init(args=['--ros-args', '-p', 'gaze_point_tf:=false'])
    try:
        stub = BoosterSdkStub()
        adapter = BoosterAdapterNode(sdk=stub)
        assert adapter._timer.clock.clock_type == ClockType.STEADY_TIME
        real, steady = adapter.get_clock(), time.monotonic_ns
        for jump_s in (-3.0, 3.0):
            until = real.now().nanoseconds + 250_000_000
            action = HighLevelAction(velocity_valid=True, vx=0.2)
            action.valid_until.sec, action.valid_until.nanosec = until // 10**9, until % 10**9
            adapter._mono_ns = steady
            adapter._on_action(action)
            jumped = mock.Mock(now=lambda: Time(nanoseconds=real.now().nanoseconds + int(jump_s * 1e9),
                                                clock_type=ClockType.ROS_TIME))
            with mock.patch.object(adapter, 'get_clock', lambda: jumped):
                adapter._on_timer()
                assert adapter._velocity_active, 'fresh stays fresh'
                adapter._mono_ns = lambda: steady() + 350_000_000
                adapter._on_timer()
                assert not adapter._velocity_active, 'stale stops'
        adapter.destroy_node()
    finally:
        rclpy.shutdown()
