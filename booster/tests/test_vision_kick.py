"""The kick by a network that sees the ball (booster_deploy's k1_kick_vision)
gives the network what it was trained with (k1_mjlab/chase.py).

    K1_BALL_SIZE=3 PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest booster.tests.test_vision_kick
"""

import contextlib
import io
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

import k1_export as E
import torch

HERE = Path(__file__).resolve().parents[1]
POLICY = HERE / "policies" / "k1_Kick_Chase.pt"
ACTOR = HERE / "booster_deploy" / "tasks" / "k1_kick" / "models" / "k1_Kick_Chase_actor.pt"


def quat(yaw, tilt=0.0):
    a = torch.tensor([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])
    return E.quat_mul(a, torch.tensor([math.cos(tilt / 2), 0.0, math.sin(tilt / 2), 0.0]))


@unittest.skipUnless(ACTOR.is_file() and POLICY.is_file(), "needs k1_Kick_Chase and its exported actor")
class VisionKickTest(unittest.TestCase):
    def controller(self, ball=(1.0, 0.0)):
        import deploy_sim

        with contextlib.redirect_stdout(io.StringIO()):
            ctrl = deploy_sim.make_controller("k1_kick_vision", ankle_linkage=True)
        ctrl.tracked_ball = lambda: None if ball is None else (*ball, 0.05, 0.0)
        ctrl.update_state()
        ctrl.start()
        return ctrl

    def run_for(self, ctrl, seconds):
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(round(seconds * 50)):
                ctrl.update_state()
                ctrl.ctrl_step(ctrl.policy_step())

    def test_numbers_are_the_trainings(self):
        from k1_mjlab import chase

        c = self.controller().policy.cfg
        self.assertEqual(E.BALL_DIM, chase.BALL_DIM)
        self.assertEqual((c.ball_clip_m, c.age_max_s), (chase.BALL_CLIP, chase.AGE_MAX))
        self.assertEqual(c.strike_offset, chase.STRIKE_OFFSET)
        self.assertAlmostEqual(math.radians(c.kick_dir_deg), chase.KICK_DIR)
        self.assertEqual(c.window_x, chase.KICK_WINDOW["ahead"])
        self.assertEqual(c.window_y, chase.KICK_WINDOW["left"])
        self.assertAlmostEqual(math.radians(c.window_yaw_deg), chase.KICK_WINDOW["yaw"])
        self.assertEqual(c.near_m, chase.NEAR_M)
        self.assertEqual((c.detection_std, c.detection_std_per_m, c.odom_error, c.ball_moved_m),
                         (chase.MEMORY_STD, chase.MEMORY_STD_PER_M, chase.MEMORY_ODOM, chase.MOVED_M))
        self.assertLess(c.play_max_m, chase.BALL_CLIP)

    def test_ball_inputs_and_window_are_the_trainings(self):
        """The same ball, goal, age and heading: the same 6 inputs, the same
        spot for the ball and the same decision to kick."""
        from k1_contract import JOINTS
        from k1_mjlab import chase
        from k1_mjlab.ball import BALL_RADIUS
        from k1_mjlab.kick_clip import TRACKED_BODIES, KickClip

        p = self.controller().policy
        clip = KickClip(E.policy_clip(POLICY), JOINTS, [], TRACKED_BODIES, "cpu")
        if abs(BALL_RADIUS - E.ball_radius_of(POLICY)) > 1e-6:
            self.skipTest("the policy's ball is size 3: set K1_BALL_SIZE=3")
        nominal = clip.ball_offset_b + torch.tensor(chase.STRIKE_OFFSET)
        g = torch.Generator().manual_seed(0)
        kicks = 0
        for i in range(400):
            yaw, goal, age = (float(v) for v in torch.rand(3, generator=g) * torch.tensor([6.0, 6.0, 3.0]))
            robot = torch.rand(2, generator=g) * 4 - 2
            if i % 2:  # anywhere
                rel = torch.rand(2, generator=g) * 5 - 2.5
            else:  # about the strike pose
                rel = nominal + (torch.rand(2, generator=g) - 0.5) * 0.25
                goal = yaw + chase.KICK_DIR + float(torch.rand(1, generator=g) - 0.5) * 0.8
            q = quat(yaw)
            p.robot.data.root_quat_w = q
            p.time, p.phase, p.goal_yaw, p.goal_xy = 10.0, "play", goal, None
            p.odom.xy = robot.tolist()
            p.ball.xy = (robot + chase.turn(torch.tensor([yaw]), rel[None])[0]).tolist()
            p.ball.seen_t = 10.0 - age
            seen = (rel[None], chase.wrap(torch.tensor([goal - yaw])))
            fake = SimpleNamespace(believed_ball=lambda s=seen: s, belief=SimpleNamespace(age=torch.tensor([age])),
                                   active=torch.tensor([True]), nominal=nominal)
            torch.testing.assert_close(p.ball_inputs(), chase.ChaseCommand.ball_obs(fake)[0], atol=1e-5, rtol=0)
            theirs = bool(chase.ChaseCommand.in_window(fake)[0])
            self.assertEqual(p.in_window(), theirs, (i, rel - nominal, math.degrees(goal - yaw)))
            kicks += theirs
        self.assertTrue(10 < kicks < 190, kicks)

    def test_memory_is_the_trainings(self):
        """The same images at the same moments: the same remembered ball."""
        from k1_mjlab import chase

        p = self.controller().policy
        belief = chase.BallBelief(1, 0.02, "cpu")
        start = torch.tensor([[1.0, 0.2]])
        belief.reset(torch.tensor([0]), torch.zeros(1, 2), start, 0.0)
        belief.vision[:] = 1.0
        belief.next_image[:] = math.inf
        p.ball.clear()
        p.ball.detect((1.0, 0.2), float(start.norm()), 0.0)
        p.ball.var = float(belief.var[0])
        g = torch.Generator().manual_seed(1)
        last = torch.zeros(1, 2)
        for i in range(200):
            robot = last + torch.tensor([[0.002, 0.001]])
            if i % 12 == 5:
                z = start[0] + 0.03 * torch.randn(2, generator=g) + (0.6 if i > 120 else 0.0)
                d = float((z - robot[0]).norm())
                if d > chase.NEAR_M:
                    belief.img_xy[0, 0], belief.img_dist[0, 0] = z, d
                    belief.img_taken[0, 0] = belief.img_arrival[0, 0] = belief.t[0]
            p.ball.moved(float((robot - last).norm()))
            if i % 12 == 5 and d > chase.NEAR_M:
                p.ball.detect(tuple(z.tolist()), d, 0.02 * i)
            belief.step(robot, torch.zeros(1), start, torch.tensor([True]))
            last = robot
            self.assertLess(math.dist(p.ball.xy, belief.xy[0].tolist()), 1e-4)

    def test_exported_actor_is_the_trained_network(self):
        from k1_mjlab.gated import GatedMLPModel
        from tensordict import TensorDict

        n = 16
        g = torch.Generator().manual_seed(2)
        obs = TensorDict({"actor": torch.randn(n, 690, generator=g), "ball": torch.randn(n, 6, generator=g),
                          "actor_kick": torch.randn(n, 129, generator=g),
                          "mode": torch.tensor([[1.0, 0.0], [0.0, 1.0]]).repeat(n // 2, 1)}, batch_size=n)
        groups = {"actor": ["actor", "ball", "actor_kick", "mode"]}
        net = GatedMLPModel(obs, groups, "actor", 20, hidden_dims=[512, 256, 128], activation="elu")
        state = torch.load(POLICY, map_location="cpu", weights_only=False)["actor_state_dict"]
        net.load_state_dict({k: v for k, v in state.items() if k.startswith("mlp.")}, strict=True)
        actor = torch.jit.load(str(ACTOR), map_location="cpu").eval()
        with torch.no_grad():
            for i in range(n):
                kick = obs["actor_kick"][i] if obs["mode"][i, 1] else None
                x = E.actor_input(obs["actor"][i], kick, obs["ball"][i])
                self.assertEqual(len(x), 827)
                torch.testing.assert_close(actor(x), net(obs[i:i + 1])[0], atol=1e-5, rtol=1e-5)

    def test_kick_sees_the_clip_from_frame_0_and_the_ball_to_the_end(self):
        ctrl = self.controller()
        p, seen = ctrl.policy, []
        forward = p._kick_model
        p._kick_model = lambda x: (seen.append((p.state, p._clip_t, x.clone())), forward(x))[1]
        ball = ctrl.tracked_ball
        ctrl.tracked_ball = lambda: ball() if not p.kicks else None
        ctrl.press_kick()
        p.in_window = lambda: p.phase_t > 0.1  # no need to walk there
        self.run_for(ctrl, 4.5)
        kick = [(t, x) for s, t, x in seen if s == "kick"]
        self.assertEqual([t for t, _ in kick], list(range(p.num_frames)))
        self.assertTrue(all(float(x[695]) == 1.0 and float(x[-1]) == 1.0 for _, x in kick))
        after = seen[-1][2]
        self.assertEqual(float(after[690:].abs().sum()), 1.0)  # no ball, no kick, mode [1, 0]
        self.assertEqual(float(after[-2]), 1.0)

    def test_does_not_run_after_the_ball_it_kicked(self):
        ctrl = self.controller()
        ctrl.policy.cfg.kicks_per_press = 0
        ctrl.press_kick()
        ctrl.policy.in_window = lambda: ctrl.policy.kicks == 0
        self.run_for(ctrl, 2.78 + 0.5)
        self.assertEqual((ctrl.policy.kicks, ctrl.policy.state, ctrl.policy.phase), (1, "walk", "search"))
        self.run_for(ctrl, 1.0)
        self.assertEqual(ctrl.policy.phase, "play")

    def test_stops(self):
        """k, a stick and an emergency stop end it, also while the network walks."""
        for end in ("k", "stick", "stop"):
            ctrl = self.controller()
            ctrl.press_kick()
            self.run_for(ctrl, 0.3)
            self.assertEqual(ctrl.policy.phase, "play")
            if end == "k":
                ctrl.press_kick()
            elif end == "stick":
                ctrl.vel_command.lin_vel_y = 0.3
            else:
                ctrl.stack_stop = lambda: ("emergency stop", True)
            self.run_for(ctrl, 0.04)
            self.assertEqual(ctrl.policy.phase, "off", end)
            self.assertEqual(float(ctrl.policy.ball_inputs().abs().sum()), 0.0)

    def test_simulated_pull_and_push(self):
        """chase_sim's Disturbance: turned with the robot; a push once, of its size, in its phase."""
        import chase_sim

        ctrl = self.controller()
        force = lambda: ctrl.mj_data.xfrc_applied[ctrl.mj_model.body("trunk").id, :2]  # noqa: E731
        ctrl.mj_data.qpos[3:7] = quat(math.pi / 2).numpy()
        chase_sim.Disturbance(ctrl, 0, pull=8.0, direction=90.0).step(0.02)
        self.assertLess(math.dist(force(), (-8.0, 0.0)), 1e-6)
        push = chase_sim.Disturbance(ctrl, 0, push=6.0, when="kick", direction=0.0)
        total = 0.0
        for state in ["walk"] * 300 + ["kick"] * 139:
            ctrl.policy.state = state
            push.step(0.02)
            total += float(force()[1]) * 0.02
            self.assertTrue(state == "kick" or total == 0.0)
        self.assertAlmostEqual(total, 6.0, places=5)

    def test_no_ball_no_kick(self):
        ctrl = self.controller(ball=None)
        ctrl.press_kick()
        self.run_for(ctrl, 4.0)
        self.assertEqual((ctrl.policy.phase, ctrl.policy.kicks), ("search", 0))


if __name__ == "__main__":
    unittest.main()
