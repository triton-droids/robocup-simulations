"""booster_deploy's robot controller: speed caps in m/s, stop on lost /low_state, damping
after any abnormal end, and a zero command when the remote goes away.

evdev, ROS 2 and booster_interface exist only on the robot, so they are stubbed here.

    PYTHONPATH=booster <python with torch> -m unittest booster.tests.test_deploy_safety
"""

import importlib
import multiprocessing as mp
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np
import torch  # noqa: F401  before the stubs: torch cannot be imported twice

DEPLOY = Path(__file__).resolve().parents[1] / "booster_deploy"
READY = (DEPLOY / "booster_deploy").is_dir()


def _stubs() -> dict:
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        return m

    codes = NS(ABS_X=0, ABS_Y=1, ABS_Z=2, ABS_RX=3, EV_KEY=1, EV_ABS=3, BTN_X=307, BTN_A=304, BTN_Y=308)
    mods = [
        mod("evdev", ecodes=codes, InputDevice=object, list_devices=lambda: []),
        mod("rclpy", ok=lambda: True, init=lambda: None, spin_until_future_complete=mock.Mock()),
        mod("rclpy.executors", SingleThreadedExecutor=mock.Mock, ExternalShutdownException=Exception),
        mod("rclpy.qos", QoSProfile=mock.Mock, ReliabilityPolicy=NS(BEST_EFFORT=0, RELIABLE=1),
            HistoryPolicy=NS(KEEP_LAST=0), DurabilityPolicy=NS(TRANSIENT_LOCAL=1)),
        mod("booster_interface"),
        mod("booster_interface.msg", BoosterApiReqMsg=mock.Mock, LowState=object, LowCmd=object,
            MotorCmd=object, RemoteControllerState=object),
        mod("booster_interface.srv", RpcService=mock.Mock()),
    ]
    return {m.__name__: m for m in mods}


@unittest.skipUnless(READY, "needs the booster_deploy submodule")
class DeploySafetyTest(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.dict(sys.modules, _stubs())
        patcher.start()
        self.addCleanup(patcher.stop)
        sys.path.insert(0, str(DEPLOY))
        self.addCleanup(sys.path.remove, str(DEPLOY))
        self.rc = importlib.import_module("booster_deploy.utils.remote_control_service")
        self.ctl = importlib.import_module("booster_deploy.controllers.booster_robot_controller")
        self.base = importlib.import_module("booster_deploy.controllers.base_controller")
        self.cfg = importlib.import_module("booster_deploy.controllers.controller_cfg")

    # --- helpers -----------------------------------------------------------

    def portal(self, age=0.0, exit_mode="walking"):
        P = self.ctl.BoosterRobotPortal
        p = P.__new__(P)
        p.logger = mock.Mock()
        p.exit_event, p.safety_abort_event = mp.Event(), mp.Event()
        p.velocity_commands_enabled_event, p.task_start_event = mp.Event(), mp.Event()
        p.kick_request_event = mp.Event()
        p._low_state_time = mp.Value("d", time.monotonic() - age, lock=False)
        p.metrics = {"policy_step": mock.Mock()}
        p.is_running = True
        p.cfg = NS(robot=NS(prepare_mode="standing"), vel_command=None,
                   booster=self.cfg.BoosterRobotControllerCfg(exit_mode=exit_mode))
        p.remoteControlService = mock.Mock()
        p.remoteControlService.kick_requested.return_value = False
        p._change_robot_mode = mock.Mock(return_value=True)
        p.start_custom_mode_conditionally = lambda: True
        p.start_rl_gait_conditionally = lambda wait_for_trigger=True: True
        return p

    def controller(self, portal, steps=3):
        C = self.ctl.BoosterRobotController
        c = C.__new__(C)
        c.cfg = NS(policy_dt=0.002, booster=portal.cfg.booster)
        c.portal, c.vel_command, c._velocity_commands_enabled = portal, None, True
        c.policy, c.sent = mock.Mock(), []
        c.update_state = lambda: None

        def send(_):
            c.sent.append(1)
            if len(c.sent) >= steps:
                c.stop()
        c.ctrl_step = send
        return c

    def remote(self):
        R = self.rc.RemoteControlService
        r = R.__new__(R)
        r.config, r._lock, r._running = self.rc.JoystickConfig(), threading.Lock(), True
        r.vx, r.vy, r.vyaw = 0.5, 0.2, 0.3
        r._topic_custom_mode = r._topic_rl_gait = r._topic_had_publisher = False
        r.keyboard_start_custom_mode = r.keyboard_start_rl_gait = False
        return r

    def speeds(self, r):
        return r.get_vx_cmd(), r.get_vy_cmd(), r.get_vyaw_cmd()

    # --- speed caps ----------------------------------------------------------

    def test_command_is_not_scaled_twice(self):
        limits = self.cfg.VelocityCommandCfg(vx_forward_max=1.6, vx_backward_max=0.3, vy_max=0.3,
                                             vyaw_max=1.8)
        portal = self.portal()
        c = self.controller(portal)
        c.vel_command = self.base.VelocityCommand(limits)
        for sent, want in (((0.3, 0.1, 0.5), (0.3, 0.1, 0.5)), ((2.0, 2.0, 2.0), (1.6, 0.3, 1.8)),
                           ((-1.0, -1.0, -2.0), (-0.3, -0.3, -1.8))):
            portal.synced_command = NS(read=lambda s=sent: [dict(zip(("vx", "vy", "vyaw"), s))])
            c.update_vel_command()
            v = c.vel_command
            self.assertEqual((v.lin_vel_x, v.lin_vel_y, v.ang_vel_yaw), want)

    # --- abnormal ends ---------------------------------------------------------

    def test_lost_low_state_stops_before_commanding(self):
        portal = self.portal(age=5.0)
        c = self.controller(portal)
        c.run()
        self.assertEqual(c.sent, [])
        self.assertTrue(portal.safety_abort_event.is_set() and portal.exit_event.is_set())

    def test_fresh_low_state_runs_and_ends_normally(self):
        portal = self.portal()
        c = self.controller(portal)
        c.run()
        self.assertEqual(len(c.sent), 3)
        self.assertTrue(portal.exit_event.is_set())
        self.assertFalse(portal.safety_abort_event.is_set())

    def test_exit_mode_only_after_a_normal_end(self):
        for how, mode in (("normal", "walking"), ("fall", "damping"), ("died", "damping")):
            with self.subTest(how):
                portal = self.portal()
                portal.inference_process = NS(is_alive=lambda: how != "died")
                if how == "normal":
                    self.controller(portal).stop()
                elif how == "fall":
                    self.controller(portal).safety_stop()
                portal.run()
                portal._change_robot_mode.assert_called_once_with(mode)

    def test_kick_reaches_the_inference_process_only_after_a(self):
        """k1_bhuman_kick: the main process forwards a 'k' / Y press on kick_request_event
        once the task policy runs (after A); the inference process's controller reads it once."""
        for started in (False, True):
            with self.subTest(task_started=started):
                portal = self.portal()
                portal.cfg.robot.prepare_mode = "walking"
                portal.remoteControlService.start_rl_gait.return_value = False
                portal.remoteControlService.kick_requested.return_value = True
                if started:
                    portal.task_start_event.set()
                portal.inference_process = NS(is_alive=lambda: False)  # one loop pass
                portal.run()
                c = self.controller(portal)
                self.assertEqual(c.kick_requested(), started)
                self.assertFalse(c.kick_requested())  # consumed

    def test_x_on_a_robot_lying_down(self):
        """The get-up task's X moves the lying robot to its start pose, from the measured
        angles at the walk's gains. A walk task's X refuses and goes to damping."""
        k1 = importlib.import_module("tasks.bhuman.robots.k1")
        for cfg, accepted in ((k1.K1BHumanGetUpTaskCfg(), True), (k1.K1BHumanWalkTaskCfg(), False)):
            with self.subTest(task=type(cfg).__name__):
                p = self.portal()
                del p.start_custom_mode_conditionally
                n = len(cfg.robot.joint_names)
                p.cfg, p.robot = cfg, NS(num_joints=n, cfg=cfg.robot)
                p.low_state_received_event = threading.Event()
                p.low_state_received_event.set()
                p.synced_state = NS(read=lambda: [{
                    "joint_pos": np.full(n, 0.1), "root_rpy_w": np.array([0.0, -np.pi / 2, 0.0])}])  # face up
                p.motor_cmd = [NS(q=0.0, kp=0.0, kd=0.0, tau=0.0) for _ in range(n)]
                p.low_cmd, sent = None, []
                p.low_cmd_publisher = NS(get_subscription_count=lambda: 1, publish=lambda _: sent.append(
                    ([m.q for m in p.motor_cmd], [m.kp for m in p.motor_cmd])))
                self.assertEqual(p.start_custom_mode_conditionally(), accepted)
                self.assertEqual(p.safety_abort_event.is_set(), not accepted)
                p._change_robot_mode.assert_called_once_with("custom" if accepted else "damping")
                if accepted:
                    np.testing.assert_allclose(sent[0][0], 0.1)
                    np.testing.assert_allclose(sent[-1][0], cfg.robot.prepare_state.joint_pos)
                    self.assertTrue(all(kp == list(cfg.robot.joint_stiffness) for _, kp in sent))
                    self.assertEqual(cfg.booster.exit_mode, "damping")
                else:
                    self.assertFalse(sent)

    def test_rpc_without_an_answer_returns(self):
        portal = self.portal()
        future = NS(done=lambda: False)
        portal.publish_node = object()
        portal.rpc_service_client = mock.Mock(call_async=lambda _: future)
        self.assertEqual(portal._call_booster_rpc(2000, {"mode": 0}), (False, None))
        portal.rpc_service_client.remove_pending_request.assert_called_once_with(future)
        call = self.ctl.rclpy.spin_until_future_complete.call_args
        self.assertGreater(call.kwargs["timeout_sec"], 0)

    # --- the remote ------------------------------------------------------------

    def test_unplugged_joystick_stops_motion(self):
        r = self.remote()
        r.joystick = mock.Mock()
        r.joystick.read_one.side_effect = OSError(19, "No such device")
        r.joystick.active_keys.side_effect = OSError(19, "No such device")
        r._run_joystick()  # returns: the loop ends
        self.assertEqual(self.speeds(r), (0.0, 0.0, 0.0))
        self.assertFalse(r.start_custom_mode() or r.start_rl_gait())

    def test_vanished_publisher_stops_motion_once(self):
        r = self.remote()
        r.ros_node = mock.Mock()
        r.ros_node.count_publishers.return_value = 0
        r._check_topic_publisher()  # never had one: keyboard commands stay
        self.assertEqual(r.get_vx_cmd(), 0.5)
        r.ros_node.count_publishers.return_value = 1
        r._check_topic_publisher()
        self.assertEqual(r.get_vx_cmd(), 0.5)
        r.ros_node.count_publishers.return_value = 0
        r._check_topic_publisher()
        self.assertEqual(self.speeds(r), (0.0, 0.0, 0.0))

    def test_topic_dpad_and_removed_event(self):
        r = self.remote()
        node = mock.Mock()
        node.count_publishers.return_value = 1
        self.rc.rclpy.create_node = lambda _: node
        with mock.patch.object(self.rc.threading, "Thread"):
            r._init_topic_fallback()
        callback = node.create_subscription.call_args.args[2]

        def msg(event=0, **kw):
            base = dict(event=event, lx=0.0, ly=0.0, rx=0.0, hat_r=False, hat_l=False, hat_u=False,
                        hat_d=False, x=False, a=False)
            return NS(**{**base, **kw})

        callback(msg(rx=1.0))  # stick right
        right = r.get_vyaw_cmd()
        callback(msg(hat_r=True))  # D-pad right turns the same way
        self.assertLess(right, 0)
        self.assertLess(r.get_vyaw_cmd(), 0)
        callback(msg(ly=-1.0))
        self.assertGreater(r.get_vx_cmd(), 0)
        callback(msg(event=0x654, ly=-1.0))
        self.assertEqual(self.speeds(r), (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
