"""booster_deploy tasks rehearsed in MuJoCo (deploy_sim.py), and the
B-Human walk port in booster_deploy checked against bhuman_k1.py.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_deploy_sim
"""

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

    def test_booster_walk_task(self):
        import deploy_sim

        r = deploy_sim.run("k1_walk", SHORT, quiet=True)
        self.assertIsNone(r["fell"])


    # --- k1_kick_blind --------------------------------------------------------

    def test_blind_kick_inputs_match_the_export(self):
        """The task's 129 kick inputs are k1_export.KickReference's (which the export
        checks against the training environment), at every clip frame, for a robot
        turned and tilted away from the clip's heading."""
        import math

        import torch

        import deploy_sim
        from k1_export import KickReference

        ctrl = deploy_sim.make_controller("k1_kick_blind")
        ctrl.update_state()
        ctrl.start()
        p = ctrl.policy
        ref = KickReference(str(DEPLOY / "tasks" / "k1_kick" / p.cfg.clip_path))
        yaw, roll = 0.7, 0.05
        quat = torch.tensor([math.cos(yaw / 2) * math.cos(roll / 2), math.cos(yaw / 2) * math.sin(roll / 2),
                             math.sin(yaw / 2) * math.sin(roll / 2), math.sin(yaw / 2) * math.cos(roll / 2)])
        ctrl.robot.data.root_quat_w = quat
        p._start_kick()
        ref.start(quat)
        for t in range(p.num_frames + 2):
            np.testing.assert_allclose(p.kick_observation(t).numpy(), ref.observation(t, quat).numpy(), atol=1e-5)

    def test_blind_kick_and_estop(self):
        """From Booster's standing walk: k kicks (no fall, the ball goes off near the
        clip's direction), then the operator's e-stop stops the policy for good."""
        import deploy_sim

        r = deploy_sim.run("k1_kick_blind", deploy_sim.parse_script("stand:1 kick:4 estop:0.5"),
                           handover=True, quiet=True, ball=True, ankle_linkage=True)
        self.assertIsNone(r["fell"])
        self.assertEqual(len(r["kicks"]), 1)
        kick = r["kicks"][0]
        self.assertGreater(kick["travel"], 3.0)
        self.assertLess(abs(kick["direction"] - kick["aimed"]), 15.0)
        self.assertEqual(r["estop"]["policy_state"], "walk")
        self.assertFalse(r["estop"]["policy_ran_after"])

    def test_blind_kick_waits_for_a_still_robot(self):
        """A k right after walking starts nothing for settle_s (the robot stands with a
        zero command); from a robot already standing that long it kicks at once."""
        import deploy_sim

        r = deploy_sim.run("k1_kick_blind", deploy_sim.parse_script("walk:0.5,0,0:1 kick:0.9"),
                           handover=True, quiet=True, ball=True, track=True)
        self.assertEqual(r["kicks"], [])
        self.assertEqual(r["policy"].state, "settle")
        r = deploy_sim.run("k1_kick_blind", deploy_sim.parse_script("stand:1.5 kick:0.2"),
                           handover=True, quiet=True, ball=True, track=True)
        self.assertEqual(len(r["kicks"]), 1)
        self.assertEqual(r["policy"].state, "kick")


if __name__ == "__main__":
    unittest.main()
