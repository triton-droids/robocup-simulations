"""booster_deploy tasks rehearsed in MuJoCo (deploy_sim.py), and the
B-Human walk port in booster_deploy checked against bhuman_k1.py.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_deploy_sim
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

try:
    import onnxruntime  # noqa: F401
except ImportError:  # pragma: no cover
    onnxruntime = None

DEPLOY = Path(__file__).resolve().parents[1] / "booster_deploy"
SHORT = [(1.0, (0.0, 0.0, 0.0), "stand"), (2.0, (0.6, 0.0, 0.0), "vx 0.6"),
         (1.5, (0.0, 0.0, 0.8), "turn"), (1.5, (0.0, 0.0, 0.0), "stop")]


@unittest.skipIf(onnxruntime is None or not (DEPLOY / "tasks").is_dir(),
                 "needs onnxruntime and the booster_deploy submodule")
class DeploySimTest(unittest.TestCase):
    def test_onnx_runner_returns_each_calls_output(self):
        """A model with a dynamic batch dimension (B-Human's) used to get its
        first output back on every later call."""
        import deploy_sim
        import onnxruntime as ort
        import torch

        deploy_sim.load_tasks()
        from booster_deploy.utils.policy_runner import CpuOnnxRunner

        path = str(DEPLOY / "tasks/bhuman/robots/k1/models/K1_walk.onnx")
        runner = CpuOnnxRunner(path, torch.device("cpu"))
        session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        rng = np.random.default_rng(0)
        for _ in range(3):
            x = (0.3 * rng.standard_normal(344)).astype(np.float32)
            np.testing.assert_allclose(runner(torch.from_numpy(x)).numpy().reshape(-1),
                                       session.run(None, {"input": x[None]})[0][0], atol=1e-5)

    def test_bhuman_port_matches_reference(self):
        """k1_bhuman_walk (booster_deploy) and BHumanK1 without arm swing give
        the same targets and gains, fed the same states."""
        import bhuman_k1 as B
        import deploy_sim
        import mujoco
        import torch

        ctrl = deploy_sim.make_controller("k1_bhuman_walk")
        model, data = B.make_bhuman_sim()
        bh = B.BHumanK1(arm_swing=False)
        ctrl.update_state()
        ctrl.start()
        commands = [(0.0, 0.0, 0.0)] * 30 + [(0.6, 0.1, 0.3)] * 80 + [(0.0, 0.0, 0.0)] * 80
        for cmd in commands:
            c = ctrl.vel_command
            c.lin_vel_x, c.lin_vel_y, c.ang_vel_yaw = cmd
            data.qpos[:B.NQ], data.qvel[:B.NV] = ctrl.mj_data.qpos, ctrl.mj_data.qvel
            mujoco.mj_forward(model, data)
            ctrl.update_state()
            target = ctrl.policy_step().numpy().copy()
            ref, kp, kd = bh.step(model, data, cmd)
            np.testing.assert_allclose(target, ref, atol=1e-5)
            np.testing.assert_allclose(ctrl.robot.joint_stiffness.numpy(), kp, atol=1e-4)
            np.testing.assert_allclose(ctrl.robot.joint_damping.numpy(), kd, atol=1e-4)
            ctrl.ctrl_step(torch.from_numpy(target))
        self.assertFalse(bh.walking)  # it stood again after the last second

    def test_bhuman_kick_port_matches_reference(self):
        """k1_bhuman_kick: stand, a kick request, the kick window, standing again: the same
        targets and gains as BHumanK1 told the same still ball, fed the same states."""
        import bhuman_k1 as B
        import deploy_sim
        import mujoco
        import torch

        ctrl = deploy_sim.make_controller("k1_bhuman_kick")
        cfg = ctrl.cfg.policy
        model, data = B.make_bhuman_sim()
        bh = B.BHumanK1(kick="inner", arm_swing=False)
        ball = B.Ball(np.asarray(cfg.ball_xy, float), np.zeros(2), cfg.kick_direction)
        ctrl.update_state()
        ctrl.start()
        window = round(cfg.kick_s / ctrl.cfg.policy_dt)
        plan = [None] * 30 + [ball] * window + [None] * 120
        kicked = 0
        for i, b in enumerate(plan):
            if i == 30:
                ctrl.policy.request_kick()
            data.qpos[:B.NQ], data.qvel[:B.NV] = ctrl.mj_data.qpos, ctrl.mj_data.qvel
            mujoco.mj_forward(model, data)
            ctrl.update_state()
            target = ctrl.policy_step().numpy().copy()
            ref, kp, kd = bh.step(model, data, (0.0, 0.0, 0.0), b)
            np.testing.assert_allclose(target, ref, atol=1e-5, err_msg=f"call {i}")
            np.testing.assert_allclose(ctrl.robot.joint_stiffness.numpy(), kp, atol=1e-4)
            np.testing.assert_allclose(ctrl.robot.joint_damping.numpy(), kd, atol=1e-4)
            self.assertEqual(ctrl.policy.kicking, bh.kicking, f"call {i}")
            kicked += ctrl.policy.kicking
            ctrl.ctrl_step(torch.from_numpy(target))
        self.assertEqual(kicked, window)
        self.assertFalse(bh.walking)  # it stood again
        self.assertFalse(deploy_sim.fell(ctrl.mj_data))

    def test_bhuman_kick_request_from_another_process(self):
        """As on the robot: the remote service runs in deploy.py's main process and the
        policy in the inference process. A kick set on an mp.Event by another process
        reaches the policy through controller.kick_requested (BoosterRobotController's)."""
        import multiprocessing as mp

        import deploy_sim

        event = mp.get_context("spawn").Event()
        ctrl = deploy_sim.make_controller("k1_bhuman_kick")

        def kick_requested():  # BoosterRobotController.kick_requested
            if event.is_set():
                event.clear()
                return True
            return False

        ctrl.kick_requested = kick_requested
        ctrl.update_state()
        ctrl.start()
        for i in range(120):
            if i == 30:
                setter = mp.get_context("spawn").Process(target=event.set)
                setter.start()
                setter.join()
            ctrl.update_state()
            ctrl.ctrl_step(ctrl.policy_step())
        self.assertEqual(ctrl.policy.kicks, 1)
        self.assertFalse(event.is_set())  # consumed

    def test_bhuman_kick_ignored_while_walking(self):
        import deploy_sim

        ctrl = deploy_sim.make_controller("k1_bhuman_kick")
        ctrl.update_state()
        ctrl.start()
        c = ctrl.vel_command
        c.lin_vel_x = 0.4
        for i in range(60):
            if i == 30:
                ctrl.policy.request_kick()
            ctrl.update_state()
            ctrl.ctrl_step(ctrl.policy_step())
            self.assertFalse(ctrl.policy.kicking)
        self.assertEqual(ctrl.policy.kicks, 0)

    def test_bhuman_walk_after_booster_handover(self):
        """As on the robot: Booster's k1_walk stands, then B-Human's walk takes over."""
        import deploy_sim

        r = deploy_sim.run("k1_bhuman_walk", SHORT, handover=True, quiet=True)
        self.assertIsNone(r["fell"])
        self.assertGreater(r["speeds"]["vx 0.6"], 0.45)

    def test_walk_export_reproduces_their_file(self):
        """bwalk_export.py on B-Human's checkpoint gives their K1_walk.onnx: same
        input and output names and sizes, same numbers."""
        import tempfile

        import bwalk_export
        import onnxruntime as ort

        theirs = Path(__file__).resolve().parents[1] / "policies/bhuman"
        with tempfile.TemporaryDirectory() as tmp:
            made = bwalk_export.export(theirs / "K1_walk.pth", Path(tmp) / "walk")
            self.assertTrue(made.with_suffix(".txt").is_file())
            a, b = (ort.InferenceSession(str(f), providers=["CPUExecutionProvider"])
                    for f in (made, theirs / "K1_walk.onnx"))
        for x, y in zip(a.get_inputs() + a.get_outputs(), b.get_inputs() + b.get_outputs()):
            self.assertEqual((x.name, x.shape), (y.name, y.shape))
        x = (0.5 * np.random.default_rng(1).standard_normal((8, 344))).astype(np.float32)
        np.testing.assert_allclose(a.run(None, {"input": x})[0], b.run(None, {"input": x})[0], rtol=1e-5, atol=1e-5)

    @unittest.skipUnless((DEPLOY / "tasks/bhuman/robots/k1/models/K1_walk_rough_v1.onnx").is_file(),
                         "needs the exported walk in the booster_deploy checkout")
    def test_walk_rough_v1_task(self):
        """Our walk under B-Human's engine, after Booster's handover: stands, walks, turns, stops."""
        import deploy_sim

        r = deploy_sim.run("k1_walk_rough_v1", SHORT, handover=True, quiet=True)
        self.assertIsNone(r["fell"])
        self.assertFalse(r["stopped"])
        self.assertGreater(r["speeds"]["vx 0.6"], 0.45)
        self.assertLess(r["speeds"]["stop"], 0.25)

    def test_kick_export_reproduces_their_file(self):
        """bwalk_export.py on B-Human's own kick checkpoint gives their K1_kick_inner.onnx."""
        import bhuman_k1 as B
        import bwalk_export
        import onnxruntime as ort

        with tempfile.TemporaryDirectory() as tmp:
            ours = bwalk_export.export(B.MODELS / "K1_kick_inner.pth", Path(tmp) / "kick")
            run = lambda f, v: ort.InferenceSession(str(f), providers=["CPUExecutionProvider"]).run(  # noqa: E731
                None, {"input": v})[0]
            v = np.random.default_rng(0).standard_normal((16, B.KICK_DIM)).astype(np.float32)
            np.testing.assert_allclose(run(ours, v), run(B.MODELS / "K1_kick_inner.onnx", v), atol=1e-6)

    def test_soccer_tasks_with_our_networks(self):
        """k1_soccer_bt_kick_v1 and k1_soccer_bt_ours_v1: our files are the ones loaded; chase on,
        the stack asks for a kick at a tracked ball, the kick network runs its window and the
        walk stands the robot again, without a fall. (No ball in this model: the hit itself is
        checked with a ball in bhuman_k1.run_kick.)"""
        import deploy_sim

        for task, walk, kick in (("k1_soccer_bt_kick_v1", "K1_walk.onnx", "K1_kick_rolling_v1.onnx"),
                                 ("k1_soccer_bt_ours_v1", "K1_walk_rough_v1.onnx", "K1_kick_rolling_v1.onnx")):
            with self.subTest(task=task):
                ctrl = deploy_sim.make_controller(task)
                cfg = ctrl.cfg.policy
                self.assertTrue(cfg.checkpoint_path.endswith(walk))
                self.assertTrue(cfg.kick_checkpoint_path.endswith(kick))
                self.assertTrue(cfg.kick_from_stack)
                asked, pressed = [], []
                ctrl.tracked_ball = lambda: (0.5, 0.05, 0.3, 0.2)
                ctrl.stack_kick = lambda: bool(asked and asked.pop())
                ctrl.stack_stop = lambda: ("", False)
                ctrl.kick_requested = lambda: bool(pressed and pressed.pop())  # Y
                ctrl.action_velocity = lambda: (0.15, 0.0, 0.0, 0.0)  # the stack: walk to the ball
                ctrl.update_state()
                ctrl.start()
                kicking = 0
                for i in range(round((3.0 + cfg.kick_s + 3.0) / ctrl.cfg.policy_dt)):
                    if i == 50:
                        pressed.append(True)
                    if i == 150:  # out of the chase's walk, as on the robot
                        asked.append(True)
                    ctrl.update_state()
                    ctrl.ctrl_step(ctrl.policy_step())
                    kicking += ctrl.policy.kicking
                    if i == 149:
                        self.assertTrue(ctrl.policy.chasing)
                        self.assertGreater(float(ctrl.mj_data.qvel[0]), 0.05)  # it walks
                    self.assertFalse(deploy_sim.fell(ctrl.mj_data), f"call {i}")
                self.assertEqual(ctrl.policy.kicks, 1)
                window = cfg.kick_s_near or cfg.kick_s  # this ball lies still
                self.assertAlmostEqual(kicking * ctrl.cfg.policy_dt, window, delta=0.1 * window)
                self.assertFalse(ctrl.policy.kicking)  # the walk has the robot again

    def lying_getup(self, side="back", **policy):
        """k1_bhuman_getup's controller with the robot on the floor, in the X pose."""
        import contextlib
        import io

        import deploy_sim

        with contextlib.redirect_stdout(io.StringIO()):
            ctrl = deploy_sim.make_controller("k1_bhuman_getup", policy_overrides=policy)
        deploy_sim._lie_down(ctrl, side, 1)
        deploy_sim._prepare_standing(ctrl, 0.5)
        ctrl.update_state()
        ctrl.start()
        return ctrl

    def test_getup_port_matches_reference(self):
        """k1_bhuman_getup and bhuman_getup.py's slow get-up give the same targets and
        gains, fed the same states, until the robot is up."""
        import bhuman_getup as G

        for side in ("front", "back"):
            with self.subTest(side=side):
                ctrl, ref, n = self.lying_getup(side), G.BHumanGetUp(fast=False), 0
                for _ in range(400):
                    ctrl.update_state()
                    target = ctrl.policy_step()
                    request = ref.step(ctrl.mj_model, ctrl.mj_data)
                    if ctrl.policy.state == "up":  # the same call or, by rounding, one before
                        if ref.state != "done":
                            ref.step(ctrl.mj_model, ctrl.mj_data)
                        break
                    self.assertEqual(ctrl.policy.state, ref.state)
                    np.testing.assert_allclose(target.numpy(), request.target, atol=2e-4)
                    np.testing.assert_allclose(ctrl.robot.joint_stiffness.numpy(), request.kp, atol=1e-4)
                    np.testing.assert_allclose(ctrl.robot.joint_damping.numpy(), request.kd, atol=1e-4)
                    ctrl.ctrl_step(target)
                    n += 1
                self.assertGreater(n, 200)
                self.assertEqual((ctrl.policy.state, ref.state), ("up", "done"))

    def test_getup_hip_height_matches_the_model(self):
        import bhuman_getup as G
        import mujoco

        ctrl = self.lying_getup()
        from tasks.bhuman.bhuman_getup import hip_height

        rng, m, d = np.random.default_rng(0), ctrl.mj_model, ctrl.mj_data
        lo, hi = m.jnt_range[11:23].T
        for _ in range(20):
            d.qpos[17:29] = rng.uniform(lo, hi)
            quat = rng.normal(size=4)
            d.qpos[3:7] = quat / np.linalg.norm(quat)
            mujoco.mj_forward(m, d)
            ctrl.update_state()
            p = ctrl.policy
            self.assertAlmostEqual(hip_height(p._q()[p.leg], p._gravity()), G.heights(m, d)[0], delta=1e-3)

    def test_getup_then_walk(self):
        import deploy_sim

        for side in ("front", "back", "left", "right"):
            with self.subTest(side=side):
                r = deploy_sim.run("k1_bhuman_getup", [(8.0, (0.0, 0.0, 0.0), "get up"), *SHORT],
                                   handover=True, quiet=True, lying=side)
                self.assertIsNone(r["fell"])
                self.assertLess(r["up_s"], 5.2)
                self.assertGreater(r["speeds"]["vx 0.6"], 0.4)

    def test_getup_ends_limp(self):
        """Not lying down, or a failed try: the run stops for damping, the motors limp."""
        import deploy_sim

        r = deploy_sim.run("k1_bhuman_getup", [(1.0, (0.0, 0.0, 0.0), "x")], quiet=True)
        self.assertTrue(r["stopped"])

        ctrl, seen = self.lying_getup("back"), set()
        start = ctrl.mj_data.qpos.copy()
        for _ in range(400):  # a robot that does not move
            ctrl.mj_data.qpos[:], ctrl.mj_data.qvel[:] = start, 0.0
            ctrl.update_state()
            ctrl.policy_step()
            seen.add(ctrl.policy.state)
            if not ctrl.is_running:
                break
        self.assertEqual(seen, {"prepare", "stand_up", "gave up"})
        self.assertFalse(ctrl.robot.joint_stiffness.numpy().any())

    def test_getup_ignores_a_stick_held_down(self):
        ctrl, moved = self.lying_getup("front"), 0.0
        for _ in range(400):
            ctrl.vel_command.lin_vel_x = 0.6
            ctrl.update_state()
            ctrl.ctrl_step(ctrl.policy_step())
            if ctrl.policy.state == "up":
                start = ctrl.mj_data.qpos[:2].copy() if not moved else start
                moved += 0.02
        self.assertGreater(moved, 2.0)
        self.assertLess(np.linalg.norm(ctrl.mj_data.qpos[:2] - start), 0.4)
        ctrl.vel_command.lin_vel_x = 0.0
        self.assertEqual(ctrl.policy._command()[0], 0.0)
        ctrl.vel_command.lin_vel_x = 0.6
        self.assertAlmostEqual(ctrl.policy._command()[0], 0.6)

    def test_booster_walk_task(self):
        import deploy_sim

        r = deploy_sim.run("k1_walk", SHORT, quiet=True)
        self.assertIsNone(r["fell"])


if __name__ == "__main__":
    unittest.main()
