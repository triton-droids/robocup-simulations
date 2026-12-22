"""The MuJoCo backend (sdk_mujoco.py): Booster's walk on the K1 MJCF behind the B1LocoClient calls.

Needs mujoco and torch; skipped without them. No ROS.
Thresholds leave margin under values measured on 2026-12-21 (in the comments).
"""
from __future__ import annotations

import importlib.util
import inspect
import math
import time

import pytest

from booster_sdk_client.sdk_mujoco import BoosterMujocoSim  # imports mujoco and torch only when constructed
from booster_sdk_client.sdk_protocol import RobotMode
from booster_sdk_client.sdk_stub import BoosterSdkInterface

# A mark, not a module-level importorskip: pytest 6.2 (Humble's) then drops the other test files in this folder.
pytestmark = pytest.mark.skipif(
    importlib.util.find_spec('mujoco') is None or importlib.util.find_spec('torch') is None,
    reason='needs mujoco and torch',
)


@pytest.fixture
def sim():
    s = BoosterMujocoSim(autostart=False)
    yield s
    s.close()


def _run(sim: BoosterMujocoSim, seconds: float) -> None:
    sim.step(round(seconds / sim.dt))


def _body_delta(s0, s1) -> tuple[float, float, float]:
    """Displacement in the start pose's heading frame, and the yaw change."""
    dx, dy = s1.base_pos[0] - s0.base_pos[0], s1.base_pos[1] - s0.base_pos[1]
    c, s = math.cos(s0.yaw), math.sin(s0.yaw)
    dyaw = math.atan2(math.sin(s1.yaw - s0.yaw), math.cos(s1.yaw - s0.yaw))
    return c * dx + s * dy, -s * dx + c * dy, dyaw


def test_implements_the_sdk_interface():
    wanted = {n for n, _ in inspect.getmembers(BoosterSdkInterface, inspect.isfunction) if not n.startswith('_')}
    assert wanted <= set(dir(BoosterMujocoSim)), wanted - set(dir(BoosterMujocoSim))


def test_prepare_stands_and_ignores_move(sim):
    s0 = sim.state()
    assert s0.mode == RobotMode.kPrepare
    _run(sim, 2.0)
    s1 = sim.state()
    assert not s1.fallen and s1.base_pos[2] > 0.5  # 0.551
    assert math.dist(s0.base_pos[:2], s1.base_pos[:2]) < 0.05  # 0.008
    sim.move(0.5, 0.0, 0.0)
    _run(sim, 1.0)
    assert math.dist(s1.base_pos[:2], sim.state().base_pos[:2]) < 0.05  # 0.001


def test_walking_follows_move(sim):
    _run(sim, 1.0)
    assert 'returned error code' not in sim.change_mode('kWalking')
    sim.move(0.5, 0.0, 0.0)
    s0 = sim.state()
    _run(sim, 4.0)
    dx, dy, dyaw = _body_delta(s0, sim.state())
    assert dx > 1.2 and abs(dy) < 0.2 and abs(dyaw) < 0.2  # 1.57, -0.01, 0.01

    sim.move(0.0, 0.0, 1.0)
    s0 = sim.state()
    _run(sim, 3.0)
    assert _body_delta(s0, sim.state())[2] > 2.0  # 2.93

    sim.move(5.0, -5.0, 5.0)  # clipped to the ranges k1_walk.pt was trained on
    assert sim.state().command == (1.6, -0.3, 1.8)
    sim.move(0.0, 0.0, 0.0)
    _run(sim, 2.0)
    assert not sim.state().fallen


def test_head_follows_rotate_head_within_limits(sim):
    sim.rotate_head(0.5, 0.6)  # pitch, yaw
    _run(sim, 1.0)
    s = sim.state()
    assert s.head_target == (0.6, 0.5)
    assert abs(s.head_q[0] - 0.6) < 0.1 and abs(s.head_q[1] - 0.5) < 0.15  # 0.590, 0.579
    sim.rotate_head(2.0, -3.0)
    _run(sim, 1.0)
    s = sim.state()
    assert s.head_target == (-1.0, 0.8)
    assert abs(s.head_q[0] + 1.0) < 0.1 and abs(s.head_q[1] - 0.8) < 0.1  # -0.974, 0.795


def test_damping_fall_then_get_up(sim):
    _run(sim, 1.0)
    sim.change_mode('kDamping')
    for _ in range(150):  # 3 s
        sim.step(1)
        if sim.state().fallen:
            break
    s = sim.state()
    assert s.fallen and s.falls == 1 and s.mode == RobotMode.kDamping  # fell after 0.8 s
    assert 'returned error code' in sim.change_mode('kWalking')
    assert 'reset to standing' in sim.get_up()
    _run(sim, 2.0)
    s = sim.state()
    assert not s.fallen and s.mode == RobotMode.kPrepare and s.base_pos[2] > 0.5  # 0.551
    assert 'returned error code' not in sim.change_mode('kWalking')


def test_unknown_mode_is_an_error_and_kick_is_recorded(sim):
    assert 'returned error code' in sim.change_mode('kFlying')
    assert sim.get_mode() == RobotMode.kPrepare
    assert 'not simulated' in sim.visual_kick('kick', 'left', 0.0, 3.0)
    assert [c.api for c in sim.calls][-1] == 'VisualKick'


def test_background_thread_runs_in_real_time():
    sim = BoosterMujocoSim(realtime_factor=1.0)
    try:
        time.sleep(1.0)
        steps = sim.state().steps
    finally:
        sim.close()
    assert 35 <= steps <= 65, steps  # 50 policy steps per second
    after = sim.state().steps
    time.sleep(0.2)
    assert sim.state().steps == after  # stopped
