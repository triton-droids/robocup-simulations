"""booster_deploy's robot controller: speed caps in m/s, stop on lost /low_state, damping
after any abnormal end, and a zero command when the remote goes away.

evdev, ROS 2 and booster_interface exist only on the robot, so they are stubbed here.

    PYTHONPATH=booster <python with torch> -m unittest booster.tests.test_deploy_safety
"""

import importlib
import math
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
        p._estop = mp.Value("i", -1, lock=False)
        p._safety_time = mp.Value("d", 0.0, lock=False)
        p._stack_kick_time = mp.Value("d", 0.0, lock=False)
        p._init_watch()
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

    def test_a_hanging_policy_ends_in_damping(self):
        # Alive, but no command for too long. 0.5 s has happened in good runs; 0: no policy runs yet.
        for age, mode in ((5.0, "damping"), (0.5, "walking"), (None, "walking")):
            portal = self.portal()
            portal.inference_process = NS(is_alive=lambda: True)
            portal._step_time.value = 0.0 if age is None else time.monotonic() - age
            threading.Timer(0.3, portal.exit_event.set).start()  # a normal end, if nothing else ends it
            portal.run()
            portal._change_robot_mode.assert_called_once_with(mode)
        portal = self.portal()
        self.controller(portal).run()
        self.assertEqual(portal._step_time.value, 0.0)  # the next policy has time to load
        self.assertGreater(portal._step_gap.value, 0.0)

    def test_a_command_that_is_not_finite_is_not_sent(self):
        C = self.ctl.BoosterRobotController
        for where in ("target", "kp", "kd", None):
            portal = self.portal()
            portal.motor_cmd = [NS(q=0.0, kp=0.0, kd=0.0) for _ in range(3)]
            portal.low_cmd_publisher, portal.low_cmd = mock.Mock(), None
            c = C.__new__(C)
            c.portal, c.is_running = portal, True
            v = {k: torch.zeros(3) for k in ("target", "kp", "kd")}
            if where:
                v[where][1] = float("nan") if where != "kd" else float("inf")
            c.robot = NS(num_joints=3, joint_stiffness=v["kp"], joint_damping=v["kd"])
            c.ctrl_step(v["target"])
            self.assertEqual(portal.low_cmd_publisher.publish.called, where is None, where)
            self.assertEqual(portal.safety_abort_event.is_set(), where is not None, where)
            self.assertEqual(c.is_running, where is None, where)

    def low_state(self, rpy=(0.0, 0.0, 0.0), q=0.0, temps=None, error=None):
        motors = [NS(q=q, dq=0.0, tau_est=0.0, temperature=(temps or {}).get(j, 48 if j < 2 else 40),
                     reserve=[int(j == error)]) for j in range(22)]
        return NS(imu_state=NS(rpy=rpy, gyro=(0.0, 0.0, 0.0)), motor_state_serial=motors, motor_state_parallel=motors)

    def receiving(self, **kw):
        portal = self.portal(**kw)
        portal.robot = NS(num_joints=22)
        portal._init_synced_buffer()
        portal.metrics["low_state_handler"] = mock.Mock()
        portal.low_state_received_event = threading.Event()
        for get in ("get_vx_cmd", "get_vy_cmd", "get_vyaw_cmd"):
            getattr(portal.remoteControlService, get).return_value = 0.0
        return portal

    def test_low_state_that_is_not_finite_counts_as_lost(self):
        portal = self.receiving(age=0.5)
        for bad in (dict(rpy=(float("nan"), 0.0, 0.0)), dict(q=float("inf"))):
            portal._low_state_handler(self.low_state(**bad))
            self.assertGreater(portal.low_state_age(), 0.4)
            self.assertFalse(portal.safety_abort_event.is_set())  # one alone does not drop her
        portal._low_state_handler(self.low_state(rpy=(0.1, 0.0, 0.0)))
        self.assertLess(portal.low_state_age(), 0.1)
        self.assertAlmostEqual(float(portal.synced_state.read()[0]["root_rpy_w"][0]), 0.1, places=5)

    def test_a_hot_motor_or_old_state_stops_the_stack_but_not_the_robot(self):
        portal = self.receiving()
        b = portal.cfg.booster
        b.estop_topic, b.motor_hot_c = "/safety/estop", 50.0
        portal._estop.value = 0
        c = self.controller(portal)

        def after(**kw):
            portal._motor_check_at = 0.0
            portal._low_state_handler(self.low_state(**kw))
            why, estop = c.stack_stop()
            self.assertFalse(estop)
            self.assertFalse(portal.safety_abort_event.is_set() or portal.exit_event.is_set())
            return why

        self.assertEqual(after(temps={0: 60}), "")  # the head is always warm
        self.assertEqual(after(temps={11: 50}), "")  # one reading may be wrong
        self.assertIn("motor 11 is too hot (51 C)", after(temps={11: 51}))
        self.assertIn("motor 11", after(temps={11: 47}))  # until it has cooled down
        self.assertEqual(after(temps={11: 44}), "")
        self.assertEqual(after(error=3), "")
        self.assertIn("motor 3", after(error=3))
        self.assertEqual(after(), "")
        b.motor_hot_c = None
        after(temps={11: 90})
        self.assertEqual(after(temps={11: 90}), "")
        portal._low_state_time.value -= b.low_state_pause_s + 0.1
        self.assertIn("no /low_state", c.stack_stop()[0])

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

    def test_auto_exit_mode_follows_the_posture(self):
        nan = float("nan")
        for rpy, gyro, age, want in (
            ((0.0, 0.05, 2.0), (0.1, 0.1, 1.5), 0.0, "prepare"),  # standing, any heading, turning
            ((0.0, 1.57, 0.0), (0.0, 0.0, 0.0), 0.0, "damping"),  # face down
            ((0.0, -1.57, 0.0), (0.0, 0.0, 0.0), 0.0, "damping"),  # face up
            ((1.57, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, "damping"),  # on a side
            ((3.14, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, "damping"),  # upside down
            ((0.45, 0.45, 0.0), (0.0, 0.0, 0.0), 0.0, "damping"),  # 36 deg from two small angles
            ((0.0, 0.3, 0.0), (0.0, 3.0, 0.0), 0.0, "damping"),  # still upright, but falling
            ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), 2.0, "damping"),  # old state
            ((nan, 0.0, 0.0), (0.0, 0.0, 0.0), 0.0, "damping"),
            ((0.0, 0.0, 0.0), (nan, 0.0, 0.0), 0.0, "damping"),
        ):
            portal = self.portal(age=age, exit_mode="auto")
            portal.synced_state = NS(read=lambda r=rpy, g=gyro: [{"root_rpy_w": r, "root_ang_vel_b": g}])
            portal.inference_process = None
            portal.exit_event.set()
            portal.run()
            portal._change_robot_mode.assert_called_once_with(want)

        # A safety stop damps even an upright robot; a refused PREP ends in damping.
        for abort, answers, want in ((True, [True], ["damping"]), (False, [False, True], ["prepare", "damping"])):
            portal = self.portal(exit_mode="auto")
            portal.synced_state = NS(read=lambda: [{"root_rpy_w": (0.0,) * 3, "root_ang_vel_b": (0.0,) * 3}])
            portal.inference_process = None
            portal._change_robot_mode.side_effect = answers
            if abort:
                portal.safety_abort("test")
            portal.exit_event.set()
            portal.run()
            self.assertEqual([c.args[0] for c in portal._change_robot_mode.call_args_list], want)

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

    # --- the head and the ball chase -------------------------------------------

    def test_stack_messages_reach_the_controller(self):
        portal = self.portal()

        class Shared:
            def __init__(self, *names):
                self.dtype = np.dtype([(n, float) for n in names])
                self.data = np.zeros((1,), dtype=self.dtype)

            def write(self, data):
                self.data = data.copy()

            def read(self):
                return self.data

        portal.synced_gaze = Shared("yaw", "pitch", "time")
        portal.synced_action_vel = Shared("vx", "vy", "wz", "time")
        c = self.controller(portal)
        self.assertIsNone(c.gaze_target())
        self.assertIsNone(c.action_velocity())
        gaze = dict(MODE_ANGLES=1, gaze_pitch_rad=0.2)
        portal._gaze_handler(NS(mode=1, gaze_yaw_rad=0.4, **gaze))
        portal._gaze_handler(NS(mode=1, gaze_yaw_rad=float("nan"), **gaze))
        portal._gaze_handler(NS(mode=2, gaze_yaw_rad=9.0, **gaze))
        self.assertEqual(c.gaze_target()[:2], (0.4, 0.2))
        no_kick = dict(kick_type=0, KICK_NONE=0)
        portal._action_handler(NS(velocity_valid=True, vx=0.1, vy=0.0, wz=-0.2, **no_kick))
        self.assertEqual(c.action_velocity()[:3], (0.1, 0.0, -0.2))
        self.assertLess(c.action_velocity()[3], 0.5)
        for bad in (dict(velocity_valid=False, vx=0.1), dict(velocity_valid=True, vx=float("inf"))):
            portal._action_handler(NS(vy=0.0, wz=0.0, **bad, **no_kick))
            self.assertEqual(c.action_velocity()[:3], (0.0, 0.0, 0.0))
        self.assertFalse(c.stack_kick())
        portal._action_handler(NS(velocity_valid=True, vx=0.0, vy=0.0, wz=0.0, kick_type=1, KICK_NONE=0))
        self.assertTrue(c.stack_kick())
        self.assertFalse(c.stack_kick())  # one request, one kick
        portal._stack_kick_time.value = time.monotonic() - 0.6
        self.assertFalse(c.stack_kick())

    def test_stack_stop_needs_a_clear_signal_from_a_live_safety_node(self):
        portal = self.portal()
        c = self.controller(portal)
        self.assertEqual(c.stack_stop(), ("", False))  # tasks without the stack: nothing to obey
        portal.cfg.booster.estop_topic = "/safety/estop"
        portal.cfg.booster.safety_status_topic = "/safety/status"

        def report(level, name="humanoid_safety/supervisor"):
            return NS(status=[NS(name=name, level=level)])

        self.assertTrue(c.stack_stop()[0])  # nothing received yet
        portal._estop_handler(NS(data=False))
        self.assertIn("silent", c.stack_stop()[0])
        # The diagnostics process goes on sending an error after the safety node died.
        for bad in (report(b"\x00", "something/else"), report(b"\x02"), report(b"\x01"), report(2)):
            portal._safety_status_handler(bad)
            self.assertIn("silent", c.stack_stop()[0])
        portal._safety_status_handler(report(b"\x00"))
        self.assertEqual(c.stack_stop(), ("", False))
        portal._estop_handler(NS(data=True))
        self.assertEqual(c.stack_stop(), ("emergency stop", True))
        portal._estop_handler(NS(data=False))
        portal._safety_time.value -= portal.cfg.booster.safety_status_timeout_s + 0.1
        why, estop = c.stack_stop()
        self.assertTrue("silent" in why and not estop)

    def test_chase_starts_on_request_and_always_yields(self):
        chase = importlib.import_module("tasks.bhuman.bhuman_chase")
        p = chase.BHumanChasePolicy.__new__(chase.BHumanChasePolicy)
        p.cfg = chase.BHumanChasePolicyCfg(checkpoint_path="")
        p.chasing, p.chase_cmd = False, [0.0, 0.0, 0.0]
        stick, action, presses = NS(lin_vel_x=0.0, lin_vel_y=0.0, ang_vel_yaw=0.0), [None], []
        p.controller = NS(
            vel_command=stick, action_velocity=lambda: action[0],
            kick_requested=lambda: bool(presses and presses.pop()),
            cfg=NS(policy_dt=0.02, booster=NS(remote_max_vx=0.15, remote_max_vy=1.0, remote_max_vyaw=1.0)))

        def run(n=100):
            for _ in range(n):
                cmd = p._command()
            return cmd

        zero = (0.0, 0.0, 0.0)
        action[0] = (1.0, 0.0, 2.0, 0.1)
        self.assertEqual(run(), zero)  # off until asked
        presses.append(1)
        first = p._command()
        self.assertLess(first[0], 0.01)  # a ramp, not a jump
        for got, want in zip(run(), (0.15, 0.0, 0.4)):  # --max-speed and chase_max both hold
            self.assertAlmostEqual(got, want)
        action[0] = (1.0, 0.0, 2.0, 0.6)  # stale
        self.assertEqual(p._command(), zero)
        action[0] = (0.1, 0.0, 0.0, 0.1)
        self.assertGreater(run()[0], 0.09)
        stick.lin_vel_x = -0.1  # the remote takes over, and chasing stays off after it
        self.assertEqual(p._command(), (-0.1, 0.0, 0.0))
        stick.lin_vel_x = 0.0
        self.assertEqual(run(), zero)
        presses.append(1)
        self.assertGreater(run()[0], 0.09)
        presses.append(1)
        self.assertEqual(p._command(), zero)

        stop = [("", False)]
        p.controller.stack_stop = lambda: stop[0]
        for why in (("emergency stop", True), ("the safety node is silent", False)):
            presses.append(1)
            self.assertGreater(run()[0], 0.09)
            stop[0] = why
            self.assertEqual(p._command(), zero)
            presses.append(1)  # refused, and not remembered
            self.assertEqual(run(), zero)
            stick.lin_vel_x = -0.1
            self.assertEqual(p._command(), zero if why[1] else (-0.1, 0.0, 0.0))
            stick.lin_vel_x, stop[0] = 0.0, ("", False)
            self.assertEqual(run(), zero, "nothing resumes by itself")

    def test_tracked_ball_from_the_chase_status(self):
        import json

        portal = self.portal()
        shared = NS(dtype=np.dtype([(k, float) for k in ("x", "y", "std", "unseen", "time")]))
        shared.write = lambda data: setattr(shared, "data", data.copy())
        shared.read = lambda: shared.data
        shared.write(np.zeros((1,), dtype=shared.dtype))
        portal.synced_ball = shared
        c = self.controller(portal)
        self.assertIsNone(c.tracked_ball())
        ball = dict(status="tracking", position_robot=[0.6, -0.1], position_std_m=0.04, since_seen_s=0.2)

        def send(**changes):
            portal._ball_handler(NS(data=json.dumps({"world_model": {**ball, **changes}})))

        send()
        self.assertEqual(c.tracked_ball()[:3], (0.6, -0.1, 0.04))
        self.assertGreaterEqual(c.tracked_ball()[3], 0.2)
        for bad in (dict(status="lost"), dict(position_robot=None), dict(position_std_m=float("nan"))):
            send()
            send(**bad)
            self.assertIsNone(c.tracked_ball(), bad)
        for text in ("not json", "{}", "[]"):
            send()
            portal._ball_handler(NS(data=text))
            self.assertIsNone(c.tracked_ball(), text)
        send()
        shared.data["time"] -= 0.6
        self.assertIsNone(c.tracked_ball())

    def test_soccer_kicks_once_and_yields(self):
        soccer = importlib.import_module("tasks.bhuman.bhuman_soccer")
        p = soccer.BHumanSoccerPolicy.__new__(soccer.BHumanSoccerPolicy)
        p.cfg = soccer.BHumanSoccerPolicyCfg(checkpoint_path="", kick_checkpoint_path="")
        stick, seen, presses = NS(lin_vel_x=0.0, lin_vel_y=0.0, ang_vel_yaw=0.0), [None], []
        p.robot = NS(data=NS(root_quat_w=[1.0, 0.0, 0.0, 0.0]))
        p.controller = NS(vel_command=stick, tracked_ball=lambda: seen[0],
                          kick_requested=lambda: bool(presses and presses.pop()))

        def fresh():
            p.time, p.chasing, p.chase_cmd, p._kick_until, p.kicks = 0.0, True, [0.0] * 3, None, 0
            p._next_note = 0.0
            p._hold_until = p._after_until = p._held = None
            p._hold_yaw = p._kick_t0 = p._trace_at = p._seen_at = p.t_base = 0.0
            p.walking = False
            seen[0] = (0.6, 0.0, 0.55, 1.6)  # as the K1 reports a ball lying still
            stick.lin_vel_x = 0.0

        fresh()
        p.chasing = False
        self.assertIsNone(p._ball())  # never without Y
        for far in (None, (0.9, 0.0, 0.05, 0.1), (0.4, 0.4, 0.05, 0.1), (0.6, 0.0, 1.0, 0.1),
                    (0.6, 0.0, 0.05, 2.5)):
            fresh()
            seen[0] = far
            self.assertIsNone(p._ball(), far)
        ends = dict(stick=lambda: setattr(stick, "lin_vel_x", 0.1), y=lambda: presses.append(1),
                    left=lambda: (seen.__setitem__(0, (1.5, 0.0, 0.05, 0.0)), p._ball(),
                                  setattr(p, "time", 0.25)),  # a second detection of it out there
                    lost=lambda: (seen.__setitem__(0, None), setattr(p, "time", p.cfg.lost_s + 0.1)),
                    time=lambda: setattr(p, "time", p.cfg.kick_s))
        for why, end in ends.items():
            fresh()
            self.assertIsNotNone(p._ball(), why)
            end()
            self.assertIsNone(p._ball(), why)
            self.assertFalse(p.chasing, why)
            stick.lin_vel_x, seen[0] = 0.0, (0.6, 0.0, 0.05, 0.1)
            self.assertIsNone(p._ball(), why)  # one Y, one kick
            self.assertEqual(p.kicks, 1)

        # One detection out there does not end it, however long it is carried on; nor one that is taken back.
        fresh()
        self.assertIsNotNone(p._ball())
        for t, far, unseen in ((0.02, 1.3, 0.3), (0.10, 1.4, 0.38), (0.25, 1.5, 0.53), (0.26, 0.7, 0.3),
                               (0.50, 1.4, 0.3), (0.60, 1.4, 0.4)):
            p.time, seen[0] = t, (far, 0.0, 0.05, unseen)
            self.assertIsNotNone(p._ball(), t)
        p.time, seen[0] = 0.74, (1.4, 0.0, 0.05, 0.3)
        self.assertIsNone(p._ball())
        p.time, p.chasing = 0.0, False

        # No kick at a ball under the robot; a kick ends once it turns on past its start and its direction.
        p.cfg.trigger_min_distance = 0.15
        fresh()
        seen[0] = (0.06, 0.0, 0.05, 0.1)
        self.assertIsNone(p._ball())
        p.cfg.max_turn, p.cfg.max_turn_unseen = math.radians(45), math.radians(25)

        def facing(deg):
            p.robot.data.root_quat_w = [math.cos(math.radians(deg) / 2), 0.0, 0.0, math.sin(math.radians(deg) / 2)]

        for aim, unseen, ok, over in ((0, 0.1, (40, -40), (50, -50)), (0, 0.7, (20, -20), (30, -30)),
                                      (18, 0.1, (60, -40), (66, -50))):
            for deg, runs in [(d, True) for d in ok] + [(d, False) for d in over]:
                facing(0)
                fresh()
                seen[0] = (0.6 * math.cos(math.radians(aim)), 0.6 * math.sin(math.radians(aim)), 0.05, 0.1)
                self.assertIsNotNone(p._ball())
                facing(deg)
                seen[0] = (0.6, 0.0, 0.05, unseen)
                self.assertEqual(p._ball() is not None, runs, (aim, unseen, deg))
        facing(0)
        p.cfg.max_turn = p.cfg.max_turn_unseen = p.cfg.trigger_min_distance = 0.0

        # The stack's stop ends a kick at once, and none starts under it.
        stop = [("", False)]
        p.controller.stack_stop = lambda: stop[0]
        fresh()
        self.assertIsNotNone(p._ball())
        stop[0] = ("emergency stop", True)
        self.assertIsNone(p._ball())
        self.assertFalse(p.chasing)
        p.chasing = True
        self.assertIsNone(p._ball())
        self.assertEqual(p.kicks, 1)

        # k1_bhuman_soccer_bt: the behavior tree says when, the ball must still be there.
        p.cfg.kick_from_stack, stop[0], asked = True, ("", False), []
        p.controller.stack_kick = lambda: bool(asked and asked.pop())
        fresh()
        self.assertIsNone(p._ball())  # near enough, but not asked for
        for far in (None, (0.9, 0.0, 0.05, 0.1), (0.4, 0.4, 0.05, 0.1)):
            seen[0] = far
            asked.append(1)
            self.assertIsNone(p._ball(), far)
            seen[0] = (0.6, 0.0, 0.55, 1.6)
            self.assertIsNone(p._ball(), "a refused request is not kept")
        for why, end in ends.items():
            fresh()
            asked.append(1)
            self.assertIsNotNone(p._ball(), why)
            asked.append(1)  # a second request during the kick starts nothing after it
            end()
            self.assertIsNone(p._ball(), why)
            self.assertEqual(p.chasing, why not in ("stick", "y"), why)
            stick.lin_vel_x, seen[0] = 0.0, (0.6, 0.0, 0.05, 0.1)
            self.assertIsNone(p._ball(), why)
            self.assertEqual(p.kicks, 1)
        fresh()
        asked.append(1)
        self.assertIsNotNone(p._ball())
        stop[0] = ("emergency stop", True)
        self.assertIsNone(p._ball())
        self.assertFalse(p.chasing)

    def test_our_kick_does_not_start_on_a_ball_that_would_end_it(self):
        importlib.import_module("tasks.bhuman.robots.k1")
        policy = importlib.import_module("booster_deploy.utils.registry").get_task("k1_soccer_bt_ours_v1").policy
        self.assertLess(policy.trigger_unseen_s, policy.unseen_s)

    def test_soccer_tasks_obey_the_emergency_stop(self):
        importlib.import_module("tasks.bhuman.robots.k1")
        get = importlib.import_module("booster_deploy.utils.registry").get_task
        for name in (
            "k1_bhuman_chase",
            "k1_bhuman_soccer",
            "k1_bhuman_soccer_bt",
            "k1_soccer_bt_kick_v1",
            "k1_soccer_bt_ours_v1",
            "k1_rolling_kick_v1",
        ):
            b = get(name).booster
            self.assertEqual((b.estop_topic, b.safety_status_topic), ("/safety/estop", "/safety/status"), name)
        self.assertFalse(get("k1_bhuman_soccer").policy.kick_from_stack)
        self.assertTrue(get("k1_bhuman_soccer_bt").policy.kick_from_stack)
        self.assertTrue(get("k1_soccer_bt_kick_v1").policy.kick_from_stack)
        self.assertTrue(get("k1_soccer_bt_ours_v1").policy.kick_from_stack)
        self.assertFalse(get("k1_rolling_kick_v1").policy.kick_from_stack)
        for name in ("k1_soccer_bt_kick_v1", "k1_soccer_bt_ours_v1", "k1_rolling_kick_v1"):
            p = get(name).policy
            self.assertTrue(p.kick_checkpoint_path.endswith("K1_kick_rolling_v1.onnx"), name)
            self.assertEqual(p.rolling_trigger_distance, 1.2, name)

    def test_tracked_ball_velocity_and_stack_kick_request(self):
        import json

        portal = self.portal()
        ball_dtype = np.dtype([(k, float) for k in ("x", "y", "vx", "vy", "std", "unseen", "time")])
        kick_dtype = np.dtype([("kick_type", int), ("direction", float), ("speed", float), ("time", float)])

        def make_shared(dtype):
            s = NS(dtype=dtype)
            s.write = lambda data: setattr(s, "data", data.copy())
            s.read = lambda: s.data
            s.write(np.zeros((1,), dtype=dtype))
            return s

        portal.synced_ball = make_shared(ball_dtype)
        portal.synced_action_vel = make_shared(np.dtype([(k, float) for k in ("vx", "vy", "wz", "time")]))
        portal.synced_stack_kick = make_shared(kick_dtype)
        c = self.controller(portal)

        self.assertEqual(c.tracked_ball_velocity(), (0.0, 0.0))
        payload = dict(
            status="tracking", position_robot=[1.0, -0.1], velocity_robot=[-1.2, 0.3],
            position_std_m=0.05, since_seen_s=0.1,
        )
        portal._ball_handler(NS(data=json.dumps({"world_model": payload})))
        self.assertEqual(c.tracked_ball()[:2], (1.0, -0.1))
        self.assertEqual(c.tracked_ball_velocity(), (-1.2, 0.3))
        # Missing or non-finite velocity_robot safely falls back to (0, 0) without losing position.
        portal._ball_handler(NS(data=json.dumps({"world_model": {**payload, "velocity_robot": [float("nan"), 0.0]}})))
        self.assertEqual(c.tracked_ball()[:2], (1.0, -0.1))
        self.assertEqual(c.tracked_ball_velocity(), (0.0, 0.0))
        portal.synced_ball.data["time"] -= 0.6
        self.assertEqual(c.tracked_ball_velocity(), (0.0, 0.0))

        # Kick request carries type, direction, and target speed; consumed once; non-finite sanitized.
        self.assertIsNone(c.stack_kick_request())
        portal._action_handler(NS(
            velocity_valid=True, vx=0.0, vy=0.0, wz=0.0,
            kick_type=2, KICK_NONE=0, kick_direction_rad=-0.25, kick_ball_speed_m_s=2.4,
        ))
        self.assertEqual(c.stack_kick_request(), (2, -0.25, 2.4))
        self.assertIsNone(c.stack_kick_request())
        portal._action_handler(NS(
            velocity_valid=True, vx=0.0, vy=0.0, wz=0.0,
            kick_type=1, KICK_NONE=0, kick_direction_rad=float("nan"), kick_ball_speed_m_s=-5.0,
        ))
        self.assertEqual(c.stack_kick_request(), (1, 0.0, 0.0))

    def test_rolling_kick_feeds_velocity_direction_and_approaching_trigger(self):
        soccer = importlib.import_module("tasks.bhuman.bhuman_soccer")
        p = soccer.BHumanSoccerPolicy.__new__(soccer.BHumanSoccerPolicy)
        p.cfg = soccer.BHumanSoccerPolicyCfg(
            checkpoint_path="", kick_checkpoint_path="",
            trigger_distance=0.8, rolling_trigger_distance=1.2, rolling_approach_speed=0.3,
            strong=True, target_speed=1.5,
        )
        stick = NS(lin_vel_x=0.0, lin_vel_y=0.0, ang_vel_yaw=0.0)
        seen, vel, reqs = [None], [(0.0, 0.0)], []
        p.robot = NS(data=NS(
            root_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]),
            root_ang_vel_b=torch.zeros(3),
            joint_pos=torch.zeros(22),
            joint_vel=torch.zeros(22),
        ))
        p.leg = torch.arange(12)
        p.q_lo = torch.full((12,), -3.0)
        p.q_hi = torch.full((12,), 3.0)
        p.offset = torch.zeros(12)
        p.last_target = torch.zeros(22)
        p.t_base = 0.0
        p.raw_freq = 0.0
        p.old_ball = torch.zeros(2)
        p.controller = NS(
            vel_command=stick,
            tracked_ball=lambda: seen[0],
            tracked_ball_velocity=lambda: vel[0],
            stack_kick_request=lambda: reqs.pop() if reqs else None,
            stack_stop=lambda: ("", False),
        )

        def fresh():
            p.time, p.chasing, p.chase_cmd, p._kick_until, p.kicks = 0.0, True, [0.0] * 3, None, 0
            p._next_note, p.kick_heading = 0.0, 0.0
            p._hold_until = p._after_until = p._held = None
            p._hold_yaw = p._kick_t0 = p._trace_at = p._seen_at = 0.0
            p.walking = False
            p.ball_vel = torch.zeros(2)
            p.kick_speed = p.cfg.target_speed
            p.kick_strong = p.cfg.strong

        # At 1.05 m: stationary or receding ball stays outside 0.8 m trigger; approaching pass triggers!
        fresh()
        seen[0], vel[0] = (1.05, 0.0, 0.1, 0.1), (0.0, 0.0)
        self.assertIsNone(p._ball())
        vel[0] = (0.8, 0.0)  # rolling away
        self.assertIsNone(p._ball())
        vel[0] = (-1.1, 0.2)  # rolling in toward robot
        self.assertIsNotNone(p._ball())
        self.assertEqual(p.kicks, 1)
        self.assertTrue(torch.allclose(p._ball_velocity(), torch.tensor([-1.1, 0.2])))

        # Check 59-dim _kick_obs carries clipped ball_vel * 0.1, pass direction, speed, and strong=False.
        p.cfg.kick_from_stack = True
        fresh()
        seen[0], vel[0] = (0.6, 0.0, 0.1, 0.1), (-3.0, 0.0)  # > 2.0 m/s clipped to -2.0 m/s
        reqs.append((2, 0.35, 2.5))  # KICK_PASS, +0.35 rad, 2.5 m/s
        ball_pos = p._ball()
        self.assertIsNotNone(ball_pos)
        self.assertAlmostEqual(p._kick_direction(), 0.35, places=5)
        self.assertAlmostEqual(p._kick_target_speed(), 2.5, places=5)
        self.assertFalse(p._kick_strong())
        obs = p._kick_obs(torch.tensor([0.0, 0.0, -1.0]), ball_pos)
        self.assertEqual(obs.shape, (59,))
        # Indices: 3+3+2+1+2+12+12+12+1 = 48 -> [48:51] flags, [51:54] ball_vel*0.1, [54:56] sin/cos, [56] speed*0.1
        self.assertAlmostEqual(float(obs[48]), 0.0, places=5)  # strong=False for KICK_PASS
        self.assertAlmostEqual(float(obs[51]), -0.2, places=5)  # clipped -2.0 * 0.1
        self.assertAlmostEqual(float(obs[52]), 0.0, places=5)
        self.assertAlmostEqual(float(obs[56]), 0.25, places=5)  # 2.5 * 0.1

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
