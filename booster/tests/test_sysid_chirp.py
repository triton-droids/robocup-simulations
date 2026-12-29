"""k1_sysid_chirp (booster_deploy tasks/sysid/): the excitation schedule, and a
shortened schedule rehearsed hanging in MuJoCo (deploy_sim.py --hang).

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_sysid_chirp
"""

import contextlib
import io
import unittest
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1] / "booster_deploy"
# A short schedule: one head, one arm and some leg joints, 1 s chirps.
SHORT = {"chirp_s": 1.0, "ramp_s": 0.2, "hold_s": 0.2, "step_s": 0.2, "settle_s": 0.2,
         "joints": ("aahead_pitch_joint", "left_shoulder_roll_joint", "left_hip_pitch_joint",
                    "right_hip_pitch_joint", "left_knee_pitch_joint", "right_knee_pitch_joint",
                    "right_ankle_roll_joint")}


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


@unittest.skipIf(not (DEPLOY / "tasks" / "sysid").is_dir(), "needs the booster_deploy submodule")
class SysIdChirpTest(unittest.TestCase):
    def test_ranges_gains_and_limits(self):
        """Joint ranges and torque limits are K1_22dof.xml's; stand pose and
        gains are k1_bhuman_walk's; hanging-only start and exit modes."""
        import deploy_sim
        import mujoco
        from k1_contract import MJCF

        registry = deploy_sim.load_tasks()
        from tasks.sysid.sysid_chirp import JOINT_RANGES

        model = mujoco.MjModel.from_xml_path(str(MJCF))
        cfg, bh = registry["k1_sysid_chirp"], registry["k1_bhuman_walk"]
        names = cfg.robot.joint_names
        self.assertEqual(list(JOINT_RANGES), names)
        for i, name in enumerate(names):
            np.testing.assert_allclose(JOINT_RANGES[name], model.joint(name).range, atol=1e-9)
            self.assertEqual(model.actuator(i).trnid[0], model.joint(name).id)
            self.assertAlmostEqual(cfg.robot.effort_limit[i], model.actuator(i).forcerange[1])
        for field in ("default_joint_pos", "joint_stiffness", "joint_damping"):
            self.assertEqual(list(getattr(cfg.robot, field)), list(getattr(bh.robot, field)))
        self.assertEqual(list(cfg.robot.prepare_state.joint_pos), list(cfg.robot.default_joint_pos))
        self.assertEqual(cfg.robot.prepare_mode, "standing")
        self.assertEqual(cfg.booster.exit_mode, "damping")

    def test_schedule(self):
        """Order head, arms, legs; 290 s; starts and ends at the stand pose;
        inside the ranges minus the margin; slower than the rate limit."""
        import deploy_sim

        ctrl = quiet(deploy_sim.make_controller, "k1_sysid_chirp")
        p = ctrl.policy
        self.assertAlmostEqual(p.duration_s, 290.0, places=6)
        chirps = [s for s in p.segments if s["kind"] == "chirp"]
        groups = [s["group"] for s in chirps]
        self.assertEqual(groups, sorted(groups, key=["head", "arms", "legs"].index))
        self.assertEqual(sum(len(s["joints"]) for s in chirps), 22)
        targets, stand = p.targets.numpy(), p.stand.numpy()
        np.testing.assert_array_equal(targets[0], stand)
        np.testing.assert_array_equal(targets[-1], stand)
        self.assertTrue(np.all(targets >= p.q_lo.numpy()) and np.all(targets <= p.q_hi.numpy()))
        rate = np.abs(np.diff(targets, axis=0)).max() / ctrl.cfg.policy_dt
        self.assertLess(rate, p.cfg.max_rate)
        knee = chirps[[s["joints"][0] for s in chirps].index("left_knee_pitch_joint")]
        self.assertEqual(knee["amplitude"], [0.15, 0.15])

        gentle = quiet(deploy_sim.make_controller, "k1_sysid_chirp_legs_0p3x").policy
        self.assertAlmostEqual(gentle.duration_s, 154.0, places=6)
        moved = np.flatnonzero(np.abs(gentle.targets.numpy() - stand).max(axis=0) > 0)
        self.assertEqual(set(moved), set(range(10, 22)))  # legs only
        self.assertLessEqual(np.abs(gentle.targets.numpy() - stand).max(), 0.3 * 0.15 + 1e-6)

    def test_rate_limit_from_a_limp_pose(self):
        """Started away from the stand pose (hanging limp, all joints at 0),
        the target moves at approach_rate and stays inside the clipped ranges."""
        import deploy_sim
        import mujoco

        ctrl = quiet(deploy_sim.make_controller, "k1_sysid_chirp", hang=True,
                     policy_overrides=SHORT)
        ctrl.mj_data.qpos[7:] = 0.0
        mujoco.mj_forward(ctrl.mj_model, ctrl.mj_data)
        ctrl.update_state()
        ctrl.start()
        p, last = ctrl.policy, None
        for _ in range(50):
            ctrl.update_state()
            command = quiet(ctrl.policy_step)
            target = command.numpy().copy()
            self.assertTrue(np.all(target >= p.q_lo.numpy()) and np.all(target <= p.q_hi.numpy()))
            if last is not None:
                step = np.abs(target - last).max()
                self.assertLessEqual(step, p.cfg.approach_rate * ctrl.cfg.policy_dt + 1e-6)
            last = target
            ctrl.ctrl_step(command)
        self.assertEqual(p.step, -1)  # still approaching: 1 s at 0.5 rad/s

    def test_short_schedule_hanging(self):
        """The robot's start (X: 1 s to the stand pose, A: the task), hanging:
        the schedule plays, ends at the stand pose and holds it; no joint
        reaches its range, no torque reaches its limit."""
        import deploy_sim

        ctrl = quiet(deploy_sim.make_controller, "k1_sysid_chirp", policy_overrides=SHORT)
        seconds = ctrl.policy.duration_s + 1.0
        r = quiet(deploy_sim.run, "k1_sysid_chirp", [(seconds, (0.0, 0.0, 0.0), "run")],
                  handover=True, prepare_s=0.2, hang=True, policy_overrides=SHORT, track=True,
                  quiet=True)
        self.assertIsNone(r["fell"])
        p, tracker = r["policy"], r["tracker"]
        self.assertEqual(p.phase, "done")
        stand = p.stand.numpy()
        targets = np.array(tracker.targets)
        np.testing.assert_array_equal(targets[0], stand)
        np.testing.assert_array_equal(targets[-1], stand)
        track = tracker.summary()
        for name, t in track.items():
            self.assertGreater(t["range_margin"], 0.05, name)
            self.assertLess(t["tau_max"], t["tau_limit"], name)
            self.assertLess(t["max"], 0.3, name)
        self.assertGreater(track["left_knee_pitch_joint"]["rms"], 0.005)  # it moved
        self.assertLess(track["left_ankle_roll_joint"]["max"], 0.02)  # not in SHORT
        trunk = tracker.ctrl.mj_data.qpos[:3]
        np.testing.assert_allclose(trunk, [0.0, 0.0, 1.0], atol=0.01)  # still hanging


if __name__ == "__main__":
    unittest.main()
