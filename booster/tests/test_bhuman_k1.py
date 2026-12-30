"""bhuman_k1.py: B-Human's K1 networks fed as their WalkingEngine feeds them.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_bhuman_k1
"""

import math
import unittest

import numpy as np

try:
    import onnxruntime  # noqa: F401
except ImportError:  # pragma: no cover
    onnxruntime = None

from k1_contract import JOINTS


class Recorder:
    """Stands in for an ONNX session: keeps every input, runs the real one."""

    def __init__(self, session):
        self.session, self.inputs = session, []

    def run(self, names, feeds):
        self.inputs.append(feeds["input"][0].copy())
        return self.session.run(names, feeds)


@unittest.skipIf(onnxruntime is None, "needs onnxruntime (see booster/README.md)")
class BHumanK1Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import bhuman_k1 as B

        cls.B = B
        cls.model, cls.data = B.make_bhuman_sim()
        cls.bh = B.BHumanK1()

    def setUp(self):
        self.B.reset_robot(self.model, self.data)
        self.bh.reset()
        self.walk = self.bh.walk_net = Recorder(getattr(self.bh.walk_net, "session", self.bh.walk_net))
        self.kick = self.bh.kick_net = Recorder(getattr(self.bh.kick_net, "session", self.bh.kick_net))

    def call(self, command=(0.0, 0.0, 0.0), ball=None):
        out = self.bh.step(self.model, self.data, command, ball)
        self.B.pd_step(self.model, self.data, *out)
        return out

    def test_sizes_match_the_networks(self):
        B = self.B
        for session, dim in ((self.walk.session, B.WALK_DIM), (self.kick.session, B.KICK_DIM)):
            self.assertEqual(session.get_inputs()[0].shape[1], dim)
            self.assertEqual(session.get_outputs()[0].shape[1], 13)
        self.assertEqual(B.WALK_DIM, 344)
        self.assertEqual(B.KICK_DIM, 59)

    def test_leg_order_and_pose(self):
        B = self.B
        self.assertEqual([JOINTS[i] for i in B.LEG][:3],
                         ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint"])
        self.assertEqual(JOINTS[B.LEG[6]], "right_hip_pitch_joint")
        lo, hi = self.model.jnt_range[1:1 + len(JOINTS)].T
        self.assertTrue(np.all((B.STAND_POSE >= lo) & (B.STAND_POSE <= hi)))
        self.assertAlmostEqual(B.STAND_POSE[JOINTS.index("left_knee_pitch_joint")], 0.4, places=6)

    def test_walk_input_layout(self):
        B = self.B
        target, _, _ = self.call((0.5, 0.0, 0.0))
        raw_freq = self.bh.raw_freq
        t_base = self.bh.t_base
        gyro = self.data.qvel[3:6].copy()
        q = self.data.qpos[7:B.NQ][B.LEG].copy()
        qd = self.data.qvel[6:B.NV][B.LEG].copy()
        self.call((0.5, 0.1, -0.2))
        x = self.walk.inputs[-1]
        self.assertEqual(len(x), 344)
        newest = x[9 * 32:10 * 32]  # oldest first: the newest frame is the last
        np.testing.assert_allclose(newest[3:6], gyro, atol=1e-6)
        np.testing.assert_allclose(newest[6:18], q - B.OFFSET, atol=1e-6)
        np.testing.assert_allclose(newest[18:30], target[B.LEG] - B.OFFSET, atol=1e-6)
        np.testing.assert_array_equal(newest[30:32], 0)
        np.testing.assert_allclose(x[320:323], [0.5, 0.1, -0.2], atol=1e-7)
        np.testing.assert_allclose(x[323:325], [math.cos(2 * math.pi * t_base), math.sin(2 * math.pi * t_base)],
                                   atol=1e-6)
        np.testing.assert_allclose(x[325:337], qd * 0.1, atol=1e-6)
        self.assertAlmostEqual(float(x[337]), raw_freq, places=6)
        np.testing.assert_array_equal(x[338:], 0)
        # The first call filled the history with its own frame, gyro 0.
        first = self.walk.inputs[0]
        for k in range(9):
            np.testing.assert_array_equal(first[k * 32 + 3:k * 32 + 6], 0)

    def test_phase_and_frequency(self):
        B = self.B
        self.call((0.5, 0.0, 0.0))
        self.assertAlmostEqual(float(self.walk.inputs[0][337]), B.FREQ_BASE)  # WalkPhase starts at the base
        t0 = self.bh.t_base
        self.call((0.5, 0.0, 0.0))
        self.assertAlmostEqual(self.bh.t_base, (t0 + 0.02 * self.bh.freq) % 1.0, places=6)
        self.assertLessEqual(abs(self.bh.raw_freq), B.FREQ_CLIP)

    def test_stand_after_one_slow_second(self):
        self.call()  # from rest a zero command stands
        np.testing.assert_array_equal(self.walk.inputs[-1][320:325], 0)
        for _ in range(25):
            self.call((0.5, 0.0, 0.0))
        steps_walking = 0
        while self.bh.walking:
            self.call()
            steps_walking += 1
        self.assertEqual(steps_walking, 50)  # tiny steps until 1 s after the last fast one, which stands
        np.testing.assert_array_equal(self.walk.inputs[-1][320:325], 0)

    def test_kick_input_layout_and_switch(self):
        B = self.B
        self.call((0.3, 0.0, 0.0))
        far = B.Ball(np.array([1.4, 0.0]), np.zeros(2), 0.0)
        self.call(ball=far)  # coming from afar the kick starts at 1.2 m
        self.assertFalse(self.bh.kicking)
        ball = B.Ball(np.array([0.9, -0.3]), np.array([0.5, 0.2]), 0.4)
        last = self.bh.last_target.copy()
        raw_freq = self.bh.raw_freq
        self.call(ball=ball)
        self.assertTrue(self.bh.kicking)
        x = self.kick.inputs[-1]
        self.assertEqual(len(x), 59)
        np.testing.assert_allclose(x[6:8], [0.09, -0.03], atol=1e-6)
        self.assertAlmostEqual(float(x[8]), 0.4 / math.pi, places=6)
        np.testing.assert_allclose(x[35:47], last[B.LEG] - B.OFFSET, atol=1e-6)
        self.assertAlmostEqual(float(x[47]), raw_freq, places=6)
        np.testing.assert_array_equal(x[48:51], [1, 0, 0])  # strong, -, precise
        np.testing.assert_allclose(x[51:54], [0.05, 0.02, 0.0], atol=1e-6)
        np.testing.assert_allclose(x[54:56], [math.sin(0.4), math.cos(0.4)], atol=1e-6)
        self.assertAlmostEqual(float(x[56]), 0.34, places=6)
        np.testing.assert_allclose(x[57:59], [0.09, -0.03], atol=1e-6)  # far ball jumped: reset to this one
        self.call(ball=B.Ball(np.array([1.0, -0.3]), np.zeros(2), 0.0))
        np.testing.assert_allclose(self.kick.inputs[-1][57:59], [0.09, -0.03], atol=1e-6)  # the previous ball
        self.call(ball=B.Ball(np.array([1.7, 0.0]), np.zeros(2), 0.0))  # kicking: on to 1.8 m
        self.assertTrue(self.bh.kicking)
        self.call(ball=B.Ball(np.array([1.9, 0.0]), np.zeros(2), 0.0))
        self.assertFalse(self.bh.kicking)

    def test_walk_tracks_its_command(self):
        B = self.B
        for _ in range(50):
            self.call()
        start = self.data.qpos[:2].copy()
        for _ in range(150):
            self.call((0.5, 0.0, 0.0))
            self.assertFalse(B.down(self.data))
        speed = np.linalg.norm(self.data.qpos[:2] - start) / 3.0
        self.assertGreater(speed, 0.4)
        self.assertLess(speed, 0.6)

    def test_kick_from_standing(self):
        B = self.B
        r = B.run_kick(self.model, self.data, self.bh, 0.0, 1.0, 0.0, (0.5, 0.0))
        self.assertFalse(r["fell"])
        self.assertTrue(r["hit"])
        self.assertGreater(r["ball_speed"], 2.0)
        self.assertLess(r["dir_error_deg"], 15.0)


@unittest.skipIf(onnxruntime is None, "needs onnxruntime (see booster/README.md)")
class KickTableMujocoTest(unittest.TestCase):
    """kick_table's plain-MuJoCo runs, one of each, with a ball."""

    def job(self, policy):
        from k1_contract import KICK_POLICY

        return {"policy": policy, "checkpoint": str(KICK_POLICY), "vx": 0.0, "walk_s": 1.0, "stop_s": 0.5,
                "after_s": 1.0, "stance_gate": False, "ball": True, "bhuman_kick": "inner",
                "ball_offset": (0.5, 0.0), "kick_s": 6.0}

    def test_runs(self):
        from k1_mjlab.scripts.kick_table import _mujoco_run

        for policy in ("ours", "bhuman"):
            with self.subTest(policy=policy):
                r = _mujoco_run(self.job(policy))
                self.assertFalse(r["fell"])
                self.assertTrue(r["hit"])
                self.assertGreater(r["ball_speed"], 1.0)
                self.assertFalse(math.isnan(r["dir_error_deg"]))


if __name__ == "__main__":
    unittest.main()
