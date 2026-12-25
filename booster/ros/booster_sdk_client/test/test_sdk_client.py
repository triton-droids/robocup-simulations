"""Tests for booster_sdk_client that need no ROS: wire format, backends with mocks, caps."""
from __future__ import annotations

import pytest

from booster_sdk_client.caps import load_caps
from booster_sdk_client.sdk_protocol import (
    FallDownStateCode,
    GetUpVersion,
    LocoApiId,
    RobotMode,
    VisualKickVersion,
    build_change_mode_body,
    build_get_up_body,
    build_move_body,
    build_rotate_head_body,
    build_rpc_header,
    build_visual_kick_body,
    loco_api_req_topic,
)
from booster_sdk_client.sdk_real import BoosterPythonSdkClient, BoosterRos2RpcClient
from booster_sdk_client.sdk_stub import BoosterSdkStub


def test_load_caps_k1_and_t1(monkeypatch, tmp_path):
    k1 = load_caps('booster_k1')
    t1 = load_caps('booster_t1')
    assert k1['platform_id'] == 'booster_k1'
    assert k1['head']['yaw_min_rad'] == pytest.approx(-1.012)
    assert t1['platform_id'] == 'booster_t1'
    assert t1['size_class'] == 'large'

    # A bare file name resolves from the packaged caps/ directory regardless of cwd; a missing file raises.
    monkeypatch.chdir(tmp_path)
    slow = load_caps('booster_k1', 'platform_caps_k1_slow.yaml')
    assert slow['locomotion']['max_vx_m_s'] == pytest.approx(0.30)
    assert slow['locomotion']['max_vy_m_s'] == pytest.approx(0.10)
    assert slow['locomotion']['max_wz_rad_s'] == pytest.approx(0.50)

    with pytest.raises(FileNotFoundError):
        load_caps('booster_k1', 'does_not_exist_caps.yaml')


def test_sdk_protocol_wire_format_matches_upstream():
    import json

    assert int(LocoApiId.kChangeMode) == 2000
    assert int(LocoApiId.kMove) == 2001
    assert int(LocoApiId.kRotateHead) == 2004
    assert int(LocoApiId.kGetUp) == 2008
    assert int(LocoApiId.kShoot) == 2024
    assert int(LocoApiId.kVisualKick) == 2038

    assert int(RobotMode.kDamping) == 0
    assert int(RobotMode.kPrepare) == 1
    assert int(RobotMode.kWalking) == 2
    assert int(RobotMode.kCustom) == 3
    assert int(RobotMode.kSoccer) == 4

    assert loco_api_req_topic() == 'LocoApiTopicReq'
    assert loco_api_req_topic('k1_01') == 'LocoApiTopic/k1_01Req'
    assert json.loads(build_rpc_header(LocoApiId.kMove)) == {'api_id': 2001}
    assert json.loads(build_change_mode_body(RobotMode.kSoccer)) == {'mode': 4}
    assert json.loads(build_move_body(0.5, -0.1, 0.2)) == {'vx': 0.5, 'vy': -0.1, 'vyaw': 0.2}
    assert json.loads(build_rotate_head_body(0.25, -0.4)) == {'pitch': 0.25, 'yaw': -0.4}
    assert json.loads(build_get_up_body(GetUpVersion.kV2)) == {'version': 1}
    assert json.loads(build_visual_kick_body(True, VisualKickVersion.kV1)) == {'start': True, 'version': 0}


def test_booster_python_sdk_client_with_mock_sdk_module():
    """Verify exact B1LocoClient / ChannelFactory call signatures against a mock SDK."""
    from types import SimpleNamespace

    calls = []

    class FakeFactory:
        def Init(self, *args):
            calls.append(('ChannelFactory.Init', args))

    class FakeClient:
        def Init(self, *args):
            calls.append(('B1LocoClient.Init', args))

        def ChangeMode(self, mode):
            calls.append(('ChangeMode', mode))
            return 0

        def MoveCommand(self, vx, vy, vyaw):
            calls.append(('MoveCommand', (vx, vy, vyaw)))
            return 0

        def RotateHead(self, pitch, yaw):
            calls.append(('RotateHead', (pitch, yaw)))
            return 0

        def VisualKick(self, start, version):
            calls.append(('VisualKick', (start, version)))
            return 0

        def GetUp(self, *args):
            calls.append(('GetUp', args))
            return 0

        def GetMode(self, resp):
            resp.mode = 2
            calls.append(('GetMode', ()))
            return 0

    class FakeGetModeResp:
        def __init__(self):
            self.mode = -1

    fake_sdk = SimpleNamespace(
        ChannelFactory=SimpleNamespace(Instance=lambda: FakeFactory()),
        B1LocoClient=FakeClient,
        GetModeResponse=FakeGetModeResp,
        RobotMode=SimpleNamespace(kDamping=0, kPrepare=1, kWalking=2, kCustom=3, kSoccer=4),
        VisualKickVersion=SimpleNamespace(kV1=0, kV2=1),
        GetUpVersion=SimpleNamespace(kV1=0, kV2=1),
    )

    client = BoosterPythonSdkClient(
        domain_id=0,
        network_interface='eth0',
        robot_name='k1_01',
        sdk_module=fake_sdk,
    )
    client.change_mode('kWalking')
    client.move(0.4, 0.1, -0.2)
    client.rotate_head(0.2, -0.3)
    client.visual_kick('kick', 'right', 0.05, 3.0)
    client.stop_visual_kick()
    client.get_up()
    mode = client.get_mode()

    assert ('ChannelFactory.Init', (0, 'eth0')) in calls
    assert ('B1LocoClient.Init', ('k1_01',)) in calls
    assert ('ChangeMode', 2) in calls
    assert ('MoveCommand', (0.4, 0.1, -0.2)) in calls
    assert ('RotateHead', (0.2, -0.3)) in calls
    assert ('VisualKick', (True, 0)) in calls
    assert ('VisualKick', (False, 0)) in calls
    assert ('GetUp', ()) in calls
    assert mode == RobotMode.kWalking


def test_booster_ros2_rpc_client_publishes_exact_rpc_req_msgs():
    import json

    published = []

    class FakeRpcReqMsg:
        def __init__(self):
            self.uuid = ''
            self.header = ''
            self.body = ''

    class FakePub:
        def publish(self, msg):
            published.append(msg)

    class FakeNode:
        def __init__(self):
            self.created_topics = []

        def create_publisher(self, msg_cls, topic, qos):
            self.created_topics.append(topic)
            return FakePub()

    node = FakeNode()
    client = BoosterRos2RpcClient(ros_node=node, rpc_msg_cls=FakeRpcReqMsg)
    assert node.created_topics == ['LocoApiTopicReq']

    client.change_mode('kPrepare')
    client.move(0.3, 0.0, 0.1)
    client.rotate_head(0.15, 0.25)
    client.visual_kick('kick', 'left', 0.0, 2.5)
    client.stop_visual_kick()
    client.get_up()

    assert len(published) == 6
    decoded = [(json.loads(m.header)['api_id'], json.loads(m.body)) for m in published]
    assert decoded == [
        (2000, {'mode': 1}),
        (2001, {'vx': 0.3, 'vy': 0.0, 'vyaw': 0.1}),
        (2004, {'pitch': 0.15, 'yaw': 0.25}),
        (2038, {'start': True, 'version': 0}),
        (2038, {'start': False, 'version': 0}),
        (2008, {'version': 0}),
    ]
    assert all(len(m.uuid) == 32 for m in published)


def test_python_sdk_strict_k1_bindings_do_not_raise_type_error():
    """Physical K1 booster_robotics_sdk_python exposes only B1LocoApiId.{kChangeMode,kMove,kRotateHead}
    and RobotMode without kSoccer, and pybind11 rejects raw ints in SendApiRequest/ChangeMode."""
    from enum import Enum

    class StrictApiId(Enum):
        kChangeMode = 2000
        kMove = 2001
        kRotateHead = 2004

    class StrictRobotMode(Enum):
        kUnknown = -1
        kDamping = 0
        kPrepare = 1
        kWalking = 2
        kCustom = 3

    calls = []
    warnings = []

    class FakeChannelFactory:
        @classmethod
        def Instance(cls):
            return cls()

        def Init(self, domain_id, iface=''):
            calls.append(('InitFactory', domain_id, iface))

    class StrictK1LocoClient:
        def Init(self, robot_name=''):
            calls.append(('Init', robot_name))

        def ChangeMode(self, mode):
            if not isinstance(mode, StrictRobotMode):
                raise TypeError(f'expected StrictRobotMode, got {type(mode)}')
            calls.append(('ChangeMode', mode.name))
            return 0

        def SendApiRequest(self, api_id, body):
            if not isinstance(api_id, StrictApiId):
                raise TypeError(f'expected StrictApiId, got {type(api_id)}')
            calls.append(('SendApiRequest', api_id.name, body))
            return 0

        def GetUp(self):
            calls.append(('GetUp', ()))
            return 0

    class FakeK1Sdk:
        ChannelFactory = FakeChannelFactory
        B1LocoClient = StrictK1LocoClient
        B1LocoApiId = StrictApiId
        RobotMode = StrictRobotMode

    client = BoosterPythonSdkClient(
        sdk_module=FakeK1Sdk,
        warn_logger=warnings.append,
    )
    # Normal modes and 0-arg GetUp work via Python SDK directly.
    assert 'OK' in client.change_mode('kPrepare')
    assert 'OK' in client.get_up()
    # Missing enum members (kVisualKick, kSoccer) must warn cleanly instead of raising TypeError.
    vk_res = client.visual_kick('kick', 'left', 0.0, 2.0)
    assert 'unavailable' in vk_res.lower()
    stop_res = client.stop_visual_kick()
    assert 'skipped' in stop_res.lower()
    soccer_res = client.change_mode('kSoccer')
    assert 'not exposed' in soccer_res.lower()
    assert ('ChangeMode', 'kPrepare') in calls
    assert ('GetUp', ()) in calls
    assert len(warnings) >= 2
