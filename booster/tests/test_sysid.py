"""System identification: the robot-side recorder's message conversion and file format, and
the fitter recovering known joint parameters from a synthetic recording.

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_sysid
"""

import tempfile
import unittest
from types import SimpleNamespace as NS

import numpy as np
from sysid import record


def fake_state(k: float, n: int = 22):
    motors = [NS(mode=1, q=k + j, dq=0.1 * j, ddq=0.0, tau_est=-j, temperature=30, lost=0)
              for j in range(n)]
    return NS(imu_state=NS(rpy=[0.01, 0.02, 0.03], gyro=[0, 0, 0], acc=[0, 0, 9.8]),
              motor_state_serial=motors, motor_state_parallel=motors)


def fake_command(k: float, n: int = 22):
    return NS(cmd_type=1, motor_cmd=[NS(mode=1, q=k, dq=0.0, tau=0.0, kp=80.0, kd=4.0,
                                        weight=1.0) for _ in range(n)])


class RecorderTest(unittest.TestCase):
    def test_parts_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = record.Recorder(tmp, chunk_s=1e9)
            for k in range(5):
                rec.on_state(fake_state(k))
            rec.on_command(fake_command(0.5))
            rec.flush()
            for k in range(3):
                rec.on_state(fake_state(10 + k))
            rec.flush(wait=True)
            self.assertIsNone(rec.flush(wait=True))  # nothing new: no empty part
            data = record.load(tmp)
        self.assertEqual(data["state_serial_q"].shape, (8, 22))
        np.testing.assert_allclose(data["state_serial_q"][:, 3], [3, 4, 5, 6, 7, 13, 14, 15])
        self.assertEqual(data["cmd_q"].shape, (1, 22))
        self.assertEqual(data["cmd_kp"][0, 0], 80.0)
        self.assertEqual(data["cmd_cmd_type"][0], 1)
        self.assertTrue(np.all(np.diff(data["state_t"]) >= 0))


class FitTest(unittest.TestCase):
    def test_recovers_known_joint_parameters(self):
        from sysid import fit

        m = fit.hanging_model()
        true = fit.JointParams.of_model(m)
        j = fit.JOINTS.index("left_knee_pitch_joint")
        true.armature[j] *= 1.6
        true.damping[j] = 0.4
        true.frictionloss[j] = 0.3
        true.kp_scale[j] = 0.85
        log = fit.Log.from_recording(fit.synthetic_log(true, 0.008, [j], seconds=4.0))
        windows = log.windows(j, 1.0, 0.012)
        self.assertGreaterEqual(len(windows), 3)
        r = fit.fit_joint(m, log, windows, 0.008, fit.JointParams.of_model(m), j)
        for p in fit.PARAMS:
            self.assertAlmostEqual(r["x"][p], getattr(true, p)[j],
                                   delta=0.1 * getattr(true, p)[j], msg=p)
        self.assertLess(r["rms_after"], 0.1 * r["rms_before"])

    def test_wrong_latency_fits_worse(self):
        from sysid import fit

        m = fit.hanging_model()
        true = fit.JointParams.of_model(m)
        j = fit.JOINTS.index("left_hip_pitch_joint")
        log = fit.Log.from_recording(fit.synthetic_log(true, 0.006, [j], seconds=3.0))
        per_joint = {j: log.windows(j, 1.0, 0.02)}
        scores = fit.profile_delay(m, log, per_joint, [0.0, 0.006, 0.016])
        self.assertEqual(min(scores, key=scores.get), 0.006)


if __name__ == "__main__":
    unittest.main()
