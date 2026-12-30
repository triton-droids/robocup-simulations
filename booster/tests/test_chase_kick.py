"""The ball chase (booster_deploy's k1_kick_chase) in MuJoCo (chase_sim.py).

    PYTHONPATH=booster mjlab/.venv/bin/python -m unittest booster.tests.test_chase_kick
"""

import contextlib
import io
import math
import unittest
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1] / "booster_deploy"
ACTOR = DEPLOY / "tasks" / "k1_kick" / "models" / "k1_Kick_Blind_Stance_actor.pt"


@unittest.skipUnless(ACTOR.is_file(), "needs the exported k1_Kick_Blind_Stance actor")
class ChaseKickTest(unittest.TestCase):
    def controller(self, ball=(1.0, 0.0)):
        import deploy_sim

        with contextlib.redirect_stdout(io.StringIO()):
            ctrl = deploy_sim.make_controller("k1_kick_chase", ankle_linkage=True)
        ctrl.tracked_ball = lambda: None if ball is None else (*ball, 0.05, 0.0)
        ctrl.update_state()
        ctrl.start()
        return ctrl

    def run_for(self, ctrl, seconds):
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(round(seconds * 50)):
                ctrl.update_state()
                ctrl.ctrl_step(ctrl.policy_step())

    def test_walks_up_and_kicks_at_the_goal(self):
        import chase_sim

        (r,) = chase_sim.play([(1.2, 0.4)], "k1", seed=1)
        self.assertFalse(r["fell"])
        self.assertTrue(r["kicked"])
        self.assertLess(abs(r["error_deg"]), 20)

    def test_leg_odometry(self):
        """The legs' displacement is the simulator's, within 5 % of the way."""
        ctrl = self.controller()
        self.run_for(ctrl, 0.5)
        true, legs = ctrl.mj_data.qpos[:2].copy(), np.array(ctrl.policy.odom.xy)
        ctrl.vel_command.lin_vel_x = 0.5
        self.run_for(ctrl, 3.0)
        true, legs = ctrl.mj_data.qpos[:2] - true, np.array(ctrl.policy.odom.xy) - legs
        self.assertGreater(np.linalg.norm(true), 0.8)
        self.assertLess(np.linalg.norm(true - legs), 0.05 * np.linalg.norm(true))

    def test_off_until_asked_and_the_stick_takes_over(self):
        ctrl = self.controller()
        p = ctrl.policy
        self.run_for(ctrl, 0.5)
        self.assertEqual(p.phase, "off")
        ctrl.press_kick()
        self.run_for(ctrl, 0.5)
        self.assertEqual(p.phase, "approach")
        ctrl.vel_command.lin_vel_y = 0.3
        self.run_for(ctrl, 0.04)
        self.assertEqual(p.phase, "off")
        ctrl.vel_command.lin_vel_y = 0.0
        ctrl.press_kick()
        self.run_for(ctrl, 0.5)
        ctrl.press_kick()  # the same key stops it
        self.run_for(ctrl, 0.04)
        self.assertEqual(p.phase, "off")
        self.assertEqual(p.kicks, 0)

    def test_stack_stop_ends_it(self):
        ctrl = self.controller()
        ctrl.press_kick()
        self.run_for(ctrl, 0.5)
        ctrl.stack_stop = lambda: ("emergency stop", True)
        self.run_for(ctrl, 0.04)
        self.assertEqual(ctrl.policy.phase, "off")
        ctrl.press_kick()
        self.run_for(ctrl, 0.1)
        self.assertEqual(ctrl.policy.phase, "off")

    def test_no_ball_no_kick(self):
        """Without a ball it searches on the spot and never kicks."""
        ctrl = self.controller(ball=None)
        ctrl.press_kick()
        self.run_for(ctrl, 4.0)
        self.assertEqual((ctrl.policy.phase, ctrl.policy.kicks), ("search", 0))
        self.assertLess(np.linalg.norm(ctrl.mj_data.qpos[:2]), 0.4)

    def test_memory_takes_a_moved_ball_but_not_a_stray_detection(self):
        ctrl = self.controller()
        ball = ctrl.policy.ball
        ball.clear()
        for _ in range(5):
            ball.detect((1.0, 0.0), 1.0, 0.0)
        ball.detect((2.0, 0.5), 1.0, 0.1)
        self.assertLess(math.dist(ball.xy, (1.0, 0.0)), 0.01)
        ball.detect((2.0, 0.5), 1.0, 0.2)
        self.assertLess(math.dist(ball.xy, (2.0, 0.5)), 0.01)


if __name__ == "__main__":
    unittest.main()
