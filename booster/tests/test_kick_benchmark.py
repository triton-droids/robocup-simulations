"""kick_benchmark.py: the same trials for every policy, physics samples that
restore, and the torque path.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_kick_benchmark

What must hold, and why:
- The trial grid depends only on the seed: every policy gets the same
  placement errors, walk times and physics samples, so a difference
  between policies on a trial comes from the policies.
- A random physics sample is undone by the next trial: a nominal trial
  after a random one runs on the model as compiled.
- With no delay and gains x1 the benchmark's PD is bhuman_k1.pd_step with
  the ankle linkage, step for step.
- A ball that rolls in and is seen late and at the camera's rate is still
  kicked (perception delay only shows on a rolling ball).
- Each policy kind kicks a ball on its nominal spot from standing without
  falling (ball size 1: the suite's process has k1_mjlab.ball at its
  default). A ball placed touching the robot is flagged and left out of
  the scores.
"""

from __future__ import annotations

import argparse
import unittest

import numpy as np

try:
    import onnxruntime
except ImportError:  # pragma: no cover
    onnxruntime = None

import kick_benchmark as KB


def grid_args(**kw):
    a = {"ball_sizes": [3, 4], "starts": ["stand", "walk"], "aims": [0.0, 30.0], "physics": ["nominal", "random"],
             "runs": 2, "seed": 0, "placement": 0.1}
    a.update(kw)
    return argparse.Namespace(**a)


def job(policy, **kw):
    j = {"trial": 0, "ball_size": 1, "start": "stand", "aim_deg": 0.0, "physics": "nominal", "seed": [0, 0],
         "error": [0.0, 0.0], "walk_s": 2.0, "walk_vx": 0.5, "stand_s": 1.0, "stop_s": 1.0, "kick_s": 3.0,
         "touch_s": 0.3, "after_s": 1.0, "stance_gate": True, "policy": policy, "label": policy,
         "checkpoint": str(KB.HERE / "policies" / "k1_kick_aim.pt")}
    j.update(kw)
    return j


class GridTest(unittest.TestCase):
    def test_trials_depend_only_on_the_seed(self):
        a, b = KB.trials(grid_args()), KB.trials(grid_args())
        self.assertEqual(a, b)
        self.assertEqual(len(a), 2 * 2 * 2 * 2 * 2)
        self.assertTrue(all(abs(e) <= 0.1 for t in a for e in t["error"]))
        self.assertNotEqual(a[0]["error"], a[1]["error"])
        self.assertNotEqual(KB.trials(grid_args(seed=1))[0]["error"], a[0]["error"])


class PhysicsTest(unittest.TestCase):
    def test_random_sample_is_undone(self):
        model, _ = KB.sim(1)
        fields = {f: getattr(model, f).copy() for f in KB.Physics._FIELDS}
        KB.Physics(model, {"seed": [0, 3]}, random=False)
        for f, v in fields.items():
            np.testing.assert_array_equal(getattr(model, f), v, f)
        r = KB.Physics(model, {"seed": [0, 3]}, random=True)
        self.assertGreater(model.dof_frictionloss.max(), 0.0)
        self.assertEqual(sorted(int(model.geom_priority[g]) for g in KB.foot_geoms(model)), [1, 1])
        self.assertFalse(np.array_equal(model.body_mass, fields["body_mass"]))
        self.assertTrue(0 <= r.lag <= 10)
        KB.Physics(model, {"seed": [0, 4]}, random=False)
        for f, v in fields.items():
            np.testing.assert_array_equal(getattr(model, f), v, f)

    def test_nominal_pd_is_bhuman_pd_with_linkage(self):
        import bhuman_k1 as B

        model, data = KB.sim(1)
        KB.Physics(model, {"seed": [0, 0]}, random=False)
        lo, hi = model.actuator_forcerange[: len(B.JOINTS)].T
        target = B.STAND_POSE + 0.1
        runs = []
        for use_benchmark in (True, False):
            B.reset_robot(model, data)
            phys = KB.Physics(model, {"seed": [0, 0]}, random=False)
            for _ in range(5):
                if use_benchmark:
                    phys.pd_step(data, target, B.KP, B.KD, lo, hi)
                else:
                    B.pd_step(model, data, target, B.KP, B.KD, ankle_linkage=True)
            runs.append(data.qpos.copy())
        np.testing.assert_allclose(runs[0], runs[1], atol=1e-9)


@unittest.skipIf(onnxruntime is None, "needs onnxruntime (see booster/README.md)")
class TrialTest(unittest.TestCase):
    def test_each_policy_kicks_from_standing(self):
        for policy in ("bhuman", "bhuman_blind", "ours"):
            r = KB.run_trial(job(policy))
            self.assertFalse(r["ball_on_robot"], policy)
            self.assertFalse(r["fell"], policy)
            self.assertTrue(r["hit"], policy)
            self.assertGreater(r["ball_speed"], 2.0, policy)
            self.assertLess(r["aim_error_deg"], 25.0, policy)

    def test_rolling_ball_seen_late(self):
        # A ball rolling in at 0.5 m/s, seen 65 ms late at 25 Hz: still kicked.
        r = KB.run_trial(job("bhuman", ball_roll=0.5, roll_dir=3.14, ball_delay_s=0.065, ball_rate_hz=25.0))
        self.assertFalse(r["fell"])
        self.assertTrue(r["hit"])
        self.assertGreater(r["ball_speed"], 2.0)

    def test_ball_on_the_robot_is_left_out(self):
        r = KB.run_trial(job("bhuman", error=[-0.22, 0.05]))  # on the feet
        self.assertTrue(r["ball_on_robot"])
        s = KB.summarize([r, {**r, "ball_on_robot": False, "fell": False, "hit": True, "on_target": True,
                              "ball_speed": 3.0, "aim_error_deg": 1.0, "travel": 5.0, "time_to_hit": 0.5,
                              "fell_before": False}])
        self.assertEqual((s["n"], s["ball_on_robot"], s["hit"]), (1, 1, 1.0))


if __name__ == "__main__":
    unittest.main()
