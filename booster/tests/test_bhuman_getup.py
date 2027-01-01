"""bhuman_getup.py: B-Human's K1 get-up fed and sequenced as their GetUpEngine does.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_bhuman_getup
"""

import math
import unittest

import numpy as np

try:
    import onnxruntime  # noqa: F401
except ImportError:  # pragma: no cover
    onnxruntime = None

from k1_contract import JOINTS, POLICY_DT


class Net:
    """Stands in for an ONNX session: keeps every input, returns `out` or the real output."""

    def __init__(self, session, out=None):
        self.session, self.out, self.inputs = session, out, []

    def run(self, names, feeds):
        self.inputs.append(next(iter(feeds.values()))[0].copy())
        return self.session.run(names, feeds) if self.out is None else [np.full((1, 22), self.out, np.float32)]


@unittest.skipIf(onnxruntime is None, "needs onnxruntime (see booster/README.md)")
class BHumanGetUpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import bhuman_getup as G
        import bhuman_k1 as B

        cls.G, cls.B = G, B
        cls.sim, cls.walk = G.Physics(), B.BHumanK1()

    def lying(self, start="back"):
        self.sim.sample(None)
        self.G.lie_down(self.sim, start, np.random.default_rng(1), self.walk)

    def getup(self, fast=True, out=None):
        g = self.G.BHumanGetUp(fast)
        g.fast_net, g.slow_net = Net(g.fast_net, out), Net(g.slow_net, out)
        return g

    def test_tilt_signs(self):
        self.lying("front")
        self.assertAlmostEqual(math.degrees(self.G.tilt(self.sim.data)[1]), 90, delta=20)
        self.lying("back")
        self.assertAlmostEqual(math.degrees(self.G.tilt(self.sim.data)[1]), -90, delta=20)

    def test_standing_is_up(self):
        self.B.reset_robot(self.sim.model, self.sim.data)
        hip, neck = self.G.heights(self.sim.model, self.sim.data)
        self.assertGreater(hip, self.G.MIN_HIP)
        self.assertAlmostEqual(neck - hip, 0.3249, places=3)
        self.assertTrue(self.G.balanced(self.sim.model, self.sim.data))
        self.lying()
        self.assertFalse(self.G.balanced(self.sim.model, self.sim.data))

    def test_random_mass_keeps_the_centre_of_mass_right(self):
        """Away from the origin a stale total mass would move subtree_com."""
        import mujoco

        self.sim.sample(np.random.default_rng(3))
        m, d = self.sim.model, self.sim.data
        self.B.reset_robot(m, d)
        d.qpos[:2] = 9.0, -5.0
        mujoco.mj_forward(m, d)
        com = (m.body_mass[:, None] * d.xipos).sum(0) / m.body_mass.sum()
        np.testing.assert_allclose(d.subtree_com[m.jnt_bodyid[0]], com, atol=1e-6)
        self.assertTrue(self.G.balanced(m, d))
        self.sim.sample(None)

    def test_fast_input_and_request(self):
        self.lying()
        d, g = self.sim.data, self.getup(out=5.0)
        r = g.step(self.sim.model, d)
        x = g.fast_net.inputs[0]
        self.assertEqual(x.shape, (72,))
        np.testing.assert_allclose(x[:3], d.qvel[3:6], atol=1e-5)
        np.testing.assert_allclose(x[3:6], self.G.projected_gravity(d.qpos[3:7]), atol=1e-5)
        np.testing.assert_allclose(x[28:50], 0.1 * d.qvel[6:28], atol=1e-5)
        np.testing.assert_allclose(x[50:], 0)
        lo, hi = self.sim.model.jnt_range[1:23].T
        q = np.clip(d.qpos[7:29], lo, hi)
        np.testing.assert_allclose(x[6:28], q - self.G.FAST_OFFSET, atol=1e-5)
        np.testing.assert_allclose(r.target, q + 3.0, atol=1e-5)  # clipped to 3, on the measured angles
        self.assertEqual(r.torque_limit[JOINTS.index("left_knee_pitch_joint")], 56)
        g.step(self.sim.model, d)
        np.testing.assert_allclose(g.fast_net.inputs[1][50:], 3.0)

    def test_slow_input_and_request(self):
        self.lying()
        d, g = self.sim.data, self.getup(fast=False, out=0.0)
        while not g.slow_net.inputs:
            before = g.request
            r = g.step(self.sim.model, d)
        self.assertAlmostEqual(g.time - POLICY_DT, 1.0, places=6)  # the prepare pose first
        x = g.slow_net.inputs[0]
        self.assertEqual(x.shape, (73,))
        np.testing.assert_allclose(x[:3], self.G.projected_gravity(d.qpos[3:7]), atol=1e-5)
        self.assertEqual(x[6], 0)
        np.testing.assert_allclose(x[51:], before.target - self.G.OFFSET, atol=1e-5)
        np.testing.assert_allclose(r.target, self.G.OFFSET, atol=1e-6)
        self.assertIsNone(r.torque_limit)
        self.assertEqual(r.kp[JOINTS.index("left_ankle_pitch_joint")], 25)
        g.step(self.sim.model, d)
        self.assertAlmostEqual(g.slow_net.inputs[1][6], 1.5 * POLICY_DT / 6.0, places=5)

    def test_out_of_tries(self):
        """A robot that never moves: fast, slow, slow, then help, limp."""
        self.lying()
        g, seen = self.getup(out=0.0), []
        for _ in range(3000):
            r = g.step(self.sim.model, self.sim.data)
            if not seen or seen[-1] != g.state:
                seen.append(g.state)
            if g.state == "help":
                break
        attempt = ["limp", "prepare", "stand_up"]
        self.assertEqual(seen, ["stand_up", *attempt, *attempt, "help"])
        self.assertEqual((g.tries, len(g.fast_net.inputs) > 0), (3, True))
        self.assertFalse(r.kp.any())

    def test_walk_takes_over_from_the_request(self):
        self.B.reset_robot(self.sim.model, self.sim.data)
        request = self.B.STAND_POSE + 0.1
        self.walk.reset(request=request)
        target, _, _ = self.walk.step(self.sim.model, self.sim.data)
        self.assertTrue(self.walk.walking)  # it steps before it may stand
        np.testing.assert_allclose(target[self.B.ARMS], request[self.B.ARMS], atol=1e-5)
        for _ in range(round(1.0 / POLICY_DT)):
            self.walk.step(self.sim.model, self.sim.data)
        self.assertFalse(self.walk.walking)

    def test_gets_up_and_walks(self):
        for fast, limit in ((True, 2.0), (False, 5.1)):
            getup = self.G.BHumanGetUp(fast)
            for start in ("front", "back"):
                with self.subTest(fast=fast, start=start):
                    self.sim.sample(None)
                    r = self.G.run_getup(self.sim, getup, self.walk, start, np.random.default_rng(0))
                    self.assertTrue(r["up"] and r["walked"], r)
                    self.assertEqual(r["tries"], 1)
                    self.assertLess(r["time_s"], limit)


if __name__ == "__main__":
    unittest.main()
