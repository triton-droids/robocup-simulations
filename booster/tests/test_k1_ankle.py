"""The ankle linkage table and torque limit (booster/k1_ankle.py), checked against
Booster's parallel model it was built from.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_k1_ankle
"""

import unittest

import k1_ankle as A
import mujoco
import numpy as np


class AnkleTableTest(unittest.TestCase):
    def test_left_and_right_mirror(self):
        for p in (-0.6, -0.25, 0.0, 0.3):
            for r in (-0.3, 0.0, 0.3):
                np.testing.assert_allclose(A.max_torques("left", p, r),
                                           A.max_torques("right", p, -r), rtol=1e-6)

    def test_jacobian_predicts_the_drive_angles(self):
        """Interpolated J times a small joint motion = the drives' motion solved from the
        rods in Booster's parallel model, at poses between grid points."""
        m = mujoco.MjModel.from_xml_path(str(A.PARALLEL_MJCF))
        d = mujoco.MjData(m)
        rng = np.random.default_rng(0)
        for _ in range(6):
            side = A.SIDES[rng.integers(2)]
            p, r = rng.uniform(-0.7, 0.3), rng.uniform(-0.3, 0.3)
            x0 = A._solve_drives(m, d, side, p, r, np.zeros(2))
            dq = np.array([0.01, -0.008])
            x1 = A._solve_drives(m, d, side, p + dq[0], r + dq[1], x0)
            np.testing.assert_allclose(A.jacobian(side, p, r) @ dq, x1 - x0, atol=4e-4)

    def test_limit(self):
        # Small torques pass unchanged.
        tp, tr = A.limit_ankle("left", 5.0, -3.0, -0.25, 0.1)
        self.assertAlmostEqual(float(tp), 5.0, places=6)
        self.assertAlmostEqual(float(tr), -3.0, places=6)
        # A huge demand ends with at least one motor exactly at 80 % of 38.3 N m.
        tp, tr = A.limit_ankle("left", 200.0, 120.0, -0.25, 0.1)
        jt = A.jacobian("left", -0.25, 0.1).T
        tm = np.linalg.solve(jt, [float(tp), float(tr)])
        self.assertAlmostEqual(np.abs(tm).max(), A.MOTOR_LIMIT * A.MARGIN, places=4)
        # At the stand pose: more pitch and less roll than the serial model's 38.3 each.
        pitch, roll = A.max_torques("left", -0.25, 0.0, margin=1.0)
        self.assertGreater(pitch, 50.0)
        self.assertLess(roll, 32.0)

    def test_torch_matches_numpy(self):
        import torch

        rng = np.random.default_rng(1)
        n = 64
        tau = rng.uniform(-60, 60, (n, 2))
        q = np.column_stack([rng.uniform(*A.PITCH_RANGE, n), rng.uniform(*A.ROLL_RANGE, n)])
        for side in A.SIDES:
            want = np.column_stack(A.limit_ankle(side, tau[:, 0], tau[:, 1], q[:, 0], q[:, 1]))
            t = torch.tensor(tau, dtype=torch.float32)
            qq = torch.tensor(q, dtype=torch.float32)
            got = torch.stack(A.limit_ankle_torch(t[:, 0], t[:, 1], qq[:, 0], qq[:, 1], side), -1)
            np.testing.assert_allclose(got.numpy(), want, atol=2e-3)

    def test_poses_at_and_past_the_range_edges(self):
        """Joint angles at or beyond the table's edges (the simulator can overshoot a
        limit a little) use the edge values instead of failing."""
        import torch

        p = torch.tensor([A.PITCH_RANGE[1], A.PITCH_RANGE[1] + 0.05, A.PITCH_RANGE[0] - 0.05])
        r = torch.tensor([A.ROLL_RANGE[1], A.ROLL_RANGE[0] - 0.05, A.ROLL_RANGE[1] + 0.05])
        tau = torch.full((3,), 10.0)
        out = A.limit_ankle_torch(tau, tau, p, r, "left")
        self.assertTrue(all(torch.isfinite(o).all() for o in out))
        want = A.limit_ankle("left", 10.0, 10.0, p.numpy(), r.numpy())
        np.testing.assert_allclose(torch.stack(out).numpy(), np.stack(want), atol=1e-3)

    def test_limit_torques_touches_only_the_ankles(self):
        from k1_contract import DEFAULT_POS, JOINTS

        tau = np.full(len(JOINTS), 90.0)
        out = A.limit_torques(tau, DEFAULT_POS)
        ankles = [i for i, n in enumerate(JOINTS) if "ankle" in n]
        others = [i for i in range(len(JOINTS)) if i not in ankles]
        np.testing.assert_array_equal(out[others], tau[others])
        self.assertTrue(np.all(out[ankles] < 90.0))


if __name__ == "__main__":
    unittest.main()
