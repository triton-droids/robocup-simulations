"""The ball chase (booster_deploy's k1_kick_chase, or --task k1_kick_vision) in MuJoCo: walk to a ball
lying anywhere, line up, kick it toward a goal. Trials in numbers, or a video.

The robot runs the same code as on the hardware; only the camera is simulated.
Its detections go through the K1's own ball tracker (ball_chase/, copied from
embedded's humanoid_ball_chase, with the K1 profile's settings), and the
controller reads tracked_ball() as from /ball_chase/status:

  --perception perfect   the true ball at every step
               k1        5 images a second, 0.2-0.6 s late, 10 % missed (its
                         measurements of 2026-12-22 and later)
               k1-slow   an image every 0.9-2 s, 0.8-1.0 s late (2026-12-23,
                         before the smaller detector inputs)

k1 and k1-slow add noise per image, and per trial a range error up to 3 %, a
sideways error up to 1 cm and an odometry 3 % off; under 0.45 m the ball reads
up to 5 cm short. The head is taken to follow the ball: it is seen within
+-90 deg of the heading (this task does not move the head itself). --rough
also draws floor friction, trunk mass, motor gains and a 0-20 ms control delay
per trial. --pull and --push disturb the trunk (Disturbance).

Each trial: a ball 1-3 m away at any bearing, a goal direction (the heading at
the start), one kick. The direction error is measured on the ball itself, 1 m
from where it lay.

    PYTHONPATH=booster mjlab/.venv/bin/python booster/chase_sim.py --trials 60 --perception k1
    PYTHONPATH=booster mjlab/.venv/bin/python booster/chase_sim.py --video runs/chase/chase.mp4 \
        --balls "1.8,0.6 0.3,-1.2 -0.9,0.5"
"""

from __future__ import annotations

import argparse
import contextlib
import io
import math
from collections import deque
from pathlib import Path

import numpy as np

import deploy_sim
from ball_chase.tracker import COASTING, TRACKING, BallTracker, Measurement, TrackerConfig

TASK = "k1_kick_chase"  # --task k1_kick_vision: the network that sees the ball
GOAL_M = 5.0  # the video's goal, ahead of the start
GOAL_HALF_WIDTH = 1.3  # m (a 2.6 m goal)


def yaw_of(q) -> float:
    w, x, y, z = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def _turn(yaw: float, v) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


class Camera:
    """Detections of the simulated ball through the K1's tracker."""

    # (frame period s, latency s, missed frames)
    KINDS = {"perfect": None, "k1": ((0.2, 0.25), (0.2, 0.6), 0.1), "k1-slow": ((0.9, 2.0), (0.8, 1.0), 0.0)}
    HALF_FOV = math.radians(90)
    NEAR_M, NEAR_SHORT_M = 0.45, 0.05
    # vision_node.py's measurement sigmas: m, per m, and per m^2 along the ray.
    SIGMA, SIGMA_PER_M, SIGMA_PER_M2 = 0.03, 0.01, 0.008

    def __init__(self, ctrl, kind: str, rng) -> None:
        self.ctrl, self.kind, self.rng = ctrl, self.KINDS[kind], rng
        # The K1 profile (embedded config/launch_profiles.json, world_model.tracker_config).
        self.tracker = BallTracker(TrackerConfig(friction=0.4, confirm_hits=2, confirm_window=2.0,
                                                 tentative_timeout=1.5, coast_timeout=2.0, max_pos_std=1.5))
        self.t, self.next_frame = 0.0, 0.0
        self.in_flight = deque()  # (arrival, taken, measurement or None)
        self.range_error, self.side_error = rng.uniform(-0.03, 0.03), rng.uniform(-0.01, 0.01)
        self.odom_scale = 1 + rng.uniform(-0.03, 0.03)
        self.odom = np.zeros(2)
        self.last_xy = ctrl.mj_data.qpos[:2].copy()

    def _yaw(self) -> float:
        return yaw_of(self.ctrl.mj_data.qpos[3:7])

    def _relative(self) -> np.ndarray:
        q, n = self.ctrl.mj_data.qpos, self.ctrl._nq
        return _turn(-self._yaw(), q[n:n + 2] - q[:2])

    def step(self, dt: float) -> None:
        self.t += dt
        if self.kind is None:
            return
        xy = self.ctrl.mj_data.qpos[:2].copy()
        self.odom += self.odom_scale * (xy - self.last_xy)
        self.last_xy = xy
        period, latency, missed = self.kind
        if self.t >= self.next_frame:
            self.next_frame = self.t + self.rng.uniform(*period)
            arrival = self.t + self.rng.uniform(*latency)
            if self.in_flight:  # one image at a time, in order
                arrival = max(arrival, self.in_flight[-1][0])
            self.in_flight.append((arrival, self.t, None if self.rng.random() < missed else self._detect()))
        while self.in_flight and self.in_flight[0][0] <= self.t:
            _, taken, meas = self.in_flight.popleft()
            self.tracker.step(taken, [] if meas is None else [meas])

    def _detect(self) -> Measurement | None:
        b = self._relative()
        d = float(np.linalg.norm(b))
        if abs(math.atan2(b[1], b[0])) > self.HALF_FOV:
            return None
        ray = b / d
        side = np.array([-ray[1], ray[0]])
        s_side = self.SIGMA + self.SIGMA_PER_M * d
        s_ray = s_side + self.SIGMA_PER_M2 * d * d
        far = d * (1 + self.range_error) + self.rng.normal(0, 0.5 * s_ray)
        if d < self.NEAR_M:
            far -= self.rng.uniform(0, self.NEAR_SHORT_M)
        seen = far * ray + (self.side_error + self.rng.normal(0, 0.5 * s_side)) * side
        yaw = self._yaw()
        ray, side = _turn(yaw, ray), _turn(yaw, side)
        cov = s_ray ** 2 * np.outer(ray, ray) + s_side ** 2 * np.outer(side, side)
        return Measurement(self.odom + _turn(yaw, seen), cov, 0.9)

    def read(self):
        """tracked_ball(): (x ahead, y left, std, s since it was seen) or None."""
        if self.kind is None:
            return (*(float(v) for v in self._relative()), 0.02, 0.0)
        out = self.tracker.peek(self.t)
        if out is None or out.status not in (TRACKING, COASTING):
            return None
        x, y = _turn(-self._yaw(), out.x[:2] - self.odom)
        return float(x), float(y), math.sqrt(max(out.P[0, 0], out.P[1, 1])), self.t - out.last_seen


def roughen(ctrl, rng) -> None:
    """One draw of a robot and floor that differ from the model."""
    m = ctrl.mj_model
    m.geom_friction[:, 0] *= rng.uniform(0.6, 1.2)
    trunk = m.body("trunk").id
    scale = 1 + rng.uniform(-1.0, 1.0) / m.body_mass[trunk]
    m.body_mass[trunk] *= scale
    m.body_inertia[trunk] *= scale
    m.body_ipos[trunk] += rng.uniform(-0.02, 0.02, 3)
    ctrl.robot.joint_stiffness.mul_(float(rng.uniform(0.9, 1.1)))
    ctrl.robot.joint_damping.mul_(float(rng.uniform(0.9, 1.1)))
    late, step, n = int(rng.integers(0, 11)), ctrl.ctrl_step, ctrl.decimation  # physics steps of 2 ms
    before = {"target": None}

    def ctrl_step(targets) -> None:
        old, before["target"] = before["target"], targets.clone()
        for steps, t in ((min(late, n) if old is not None else 0, old),
                         (n - min(late, n) if old is not None else n, targets)):
            if steps:
                ctrl.decimation = steps
                step(t)
        ctrl.decimation = n

    ctrl.ctrl_step = ctrl_step


class Disturbance:
    """A horizontal force on the trunk, its direction from the robot's heading
    (deg, 0 ahead, 90 left; None: drawn per trial).

      pull  N, all the time: the hoist's rope, a cable
      push  N s, spread over 0.1 s, once, at a random moment ``when``: "walk"
            (on the way to the ball), "kick" or "after" (within 1 s of the end
            of the kick). On the 20 kg robot 8 N s are 0.4 m/s"""

    PUSH_S = 0.1

    def __init__(self, ctrl, seed: int, pull: float = 0.0, push: float = 0.0, when: str = "kick",
                 direction: float | None = None) -> None:
        rng = np.random.default_rng(50_000 + seed)  # its own: the scenes stay the same
        self.ctrl, self.pull, self.push, self.when = ctrl, pull, push, when
        drawn = rng.uniform(-180, 180)
        self.direction = drawn if direction is None else direction
        start = {"walk": (1.0, 4.0), "kick": (0.0, 2.7), "after": (0.0, 1.0)}[when]
        self.start, self.t, self.pushed = rng.uniform(*start), 0.0, 0.0
        self.trunk = ctrl.mj_model.body("trunk").id

    def step(self, dt: float) -> None:
        p, force = self.ctrl.policy, self.pull
        now = "kick" if p.state == "kick" else "after" if p.kicks else "walk"
        if self.push and self.pushed < self.PUSH_S - 1e-6:
            self.t += dt * (now == self.when)
            if self.t > self.start or self.pushed:
                force += self.push / self.PUSH_S
                self.pushed += dt
        a = yaw_of(self.ctrl.mj_data.qpos[3:7]) + math.radians(self.direction)
        self.ctrl.mj_data.xfrc_applied[self.trunk, :2] = force * math.cos(a), force * math.sin(a)


def play(balls, perception: str = "k1", rough: bool = False, seed: int = 0, seconds: float = 40.0,
         overrides: dict | None = None, on_step=None, quiet: bool = True, task: str = TASK,
         disturb: dict | None = None) -> list[dict]:
    """The robot at the origin facing +x, the goal ahead. balls: (x, y) from the
    robot's place at that time, +x toward the goal; the next one appears when a
    kick has ended. One dict per ball. A fall ends the run. disturb:
    Disturbance's arguments."""
    import mujoco

    rng = np.random.default_rng(seed)
    out: list[dict] = []
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink if quiet else __import__("sys").stdout):
        with contextlib.redirect_stdout(io.StringIO()):
            radius = deploy_sim.make_controller("k1_kick_blind_stance").policy.ball_radius
        ctrl = deploy_sim.make_controller(task, policy_overrides={"kicks_per_press": 0, **(overrides or {})},
                                          ball_radius=radius, ankle_linkage=True)
        if rough:
            roughen(ctrl, rng)
        camera = Camera(ctrl, perception, rng)
        ctrl.tracked_ball = camera.read
        disturbance = Disturbance(ctrl, seed, **disturb) if disturb else None
        stand_s = 3.0 if disturb else 1.5  # after the last kick
        d, m, q, v, p = ctrl.mj_data, ctrl.mj_model, ctrl._nq, ctrl._nv, ctrl.policy
        dt = ctrl.cfg.policy_dt

        def place(xy) -> dict:
            w = np.array([d.qpos[0] + xy[0], d.qpos[1] + xy[1]])
            d.qpos[q:q + 7] = [*w, radius, 1, 0, 0, 0]
            d.qvel[v:v + 6] = 0.0
            mujoco.mj_forward(m, d)
            return {"ball": w, "fell": False, "kicked": False, "time": 0.0, "speed": 0.0, "error_deg": math.nan,
                    "attempts": 0, "touched_early": False}

        ctrl.update_state()
        ctrl.start()
        for i, xy in enumerate(balls):
            r = place(xy)
            if i == 0:
                ctrl.press_kick()
            kicks, over = p.kicks, None
            t = 0.0
            while t < seconds:
                t += dt
                ctrl.update_state()
                targets = ctrl.policy_step()
                if not ctrl.is_running:
                    r.update(fell=True, fell_in="kick" if p.state == "kick" else p.phase, fell_at=t)
                    break
                if p.kick_started:
                    r.update(kicked=True, time=t, attempts=p.attempts)
                    c, s = math.cos(yaw_of(d.qpos[3:7])), math.sin(yaw_of(d.qpos[3:7]))
                    e = d.qpos[q:q + 2] - d.qpos[:2]
                    n = p.nominal_ball_b()
                    r["true_offset"] = (float(c * e[0] + s * e[1] - n[0]), float(-s * e[0] + c * e[1] - n[1]))
                    r["believed_offset"] = p.believed_offset
                    r["heading_deg"] = math.degrees(yaw_of(d.qpos[3:7]))
                    r["stance"] = p.stance_error() + p.clip_stance_dx
                if disturbance is not None:
                    disturbance.step(dt)
                ctrl.ctrl_step(targets)
                camera.step(dt)
                if on_step is not None:
                    on_step(m, d, p, r)
                moved = d.qpos[q:q + 2] - r["ball"]
                if not r["kicked"] and np.linalg.norm(moved) > 0.01:
                    r["touched_early"] = True
                if r["kicked"]:
                    r["speed"] = max(r["speed"], float(np.linalg.norm(d.qvel[v:v + 2])))
                    if math.isnan(r["error_deg"]) and np.linalg.norm(moved) > 1.0:
                        want = p.goal_yaw
                        if p.cfg.goal_m > 0:  # the true goal, not where the odometry has it
                            want = math.atan2(-r["ball"][1], p.cfg.goal_m - r["ball"][0])
                        r["error_deg"] = math.degrees(math.remainder(math.atan2(moved[1], moved[0]) - want, 2 * math.pi))
                    if "crossed_y" not in r and p.cfg.goal_m > 0 and d.qpos[q] > p.cfg.goal_m:
                        r["crossed_y"] = float(d.qpos[q + 1])
                if deploy_sim.fell(d):
                    r.update(fell=True, fell_in="kick" if p.state == "kick" else p.phase, fell_at=t)
                    break
                if p.kicks > kicks and p.state != "kick" and t > 1:
                    over = t if over is None else over
                    if t - over > (0.0 if len(out) + 1 < len(balls) else stand_s):
                        break
            r["ended"] = p.phase
            if disturbance is not None:
                r.update(direction=disturbance.direction, pushed=disturbance.pushed > 0)
            out.append(r)
            if r["fell"] or not r["kicked"]:
                break
    if out and not (out[-1]["kicked"]):
        out[-1]["log"] = sink.getvalue()[-1500:]
    return out


def _trial(args) -> dict:
    import torch

    torch.set_num_threads(1)
    seed, perception, rough, overrides, task, disturb = args
    rng = np.random.default_rng(10_000 + seed)
    dist, bearing = rng.uniform(1.0, 3.0), rng.uniform(-math.pi, math.pi)
    r = play([(dist * math.cos(bearing), dist * math.sin(bearing))], perception, rough, seed,
             overrides=overrides, task=task, disturb=disturb)[0]
    return {**r, "seed": seed, "dist": dist, "bearing": math.degrees(bearing)}


def trials(n: int, perception: str, rough: bool, overrides: dict | None = None, first: int = 0,
           workers: int = 9, task: str = TASK, disturb: dict | None = None) -> list[dict]:
    from multiprocessing import Pool

    with Pool(workers) as pool:
        jobs = [(s, perception, rough, overrides, task, disturb) for s in range(first, first + n)]
        return pool.map(_trial, jobs, chunksize=1)


def report(rs: list[dict]) -> str:
    n = len(rs)
    pct = lambda k: f"{100 * k / n:.0f}%"  # noqa: E731
    k = [r for r in rs if r["kicked"]]
    err = np.array([r["error_deg"] for r in k])
    good = np.abs(np.nan_to_num(err, nan=180.0))
    off = np.array([r["true_offset"] for r in k]) if k else np.zeros((1, 2))
    miss = np.array([np.subtract(r["true_offset"], r["believed_offset"]) for r in k]) if k else np.zeros((1, 2))
    lines = [
        f"{n} trials: fell {pct(sum(r['fell'] for r in rs))}, kicked {pct(len(k))}, "
        f"ball went over 1 m {pct(int(np.sum(~np.isnan(err))))}, bumped before the kick "
        f"{pct(sum(r['touched_early'] for r in rs))}",
        f"toward the goal: within 10 deg {pct(int(np.sum(good <= 10)))}, within 20 deg {pct(int(np.sum(good <= 20)))} "
        f"of all trials;  error {np.nanmean(err) if k else math.nan:+.1f} deg mean, "
        f"{np.nanmedian(np.abs(err)) if k else math.nan:.1f} median",
        f"ball speed {np.mean([r['speed'] for r in k]) if k else 0:.1f} m/s;  start to kick "
        f"{np.median([r['time'] for r in k]) if k else 0:.1f} s median;  retries {np.mean([r['attempts'] for r in rs]):.1f}",
        f"ball at the kick, from the nominal spot: ahead {off[:, 0].mean():+.3f} +- {off[:, 0].std():.3f}, "
        f"left {off[:, 1].mean():+.3f} +- {off[:, 1].std():.3f} m;  the robot's belief off by "
        f"{np.sqrt((miss ** 2).mean(0))[0]:.3f}, {np.sqrt((miss ** 2).mean(0))[1]:.3f} m rms",
    ]
    return "\n".join(lines)


def film(path: str, balls, perception: str, rough: bool, seed: int, overrides: dict | None,
         task: str = TASK) -> list[dict]:
    """A video: the robot's phase and what it believes, the goal ahead of the start."""
    import imageio.v2 as imageio
    import mujoco
    from PIL import Image, ImageDraw, ImageFont

    frames, state = [], {}
    font = ImageFont.load_default(20)

    def marker(scene, kind, size, pos, rgba) -> None:
        g = scene.geoms[scene.ngeom]
        mujoco.mjv_initGeom(g, kind, np.array(size, float), np.array(pos, float), np.eye(3).ravel(),
                            np.array(rgba, np.float32))
        scene.ngeom += 1

    def on_step(model, data, p, r) -> None:
        if "r" not in state:
            model.vis.global_.offwidth, model.vis.global_.offheight = 1280, 720
            state["r"] = mujoco.Renderer(model, 720, 1280)
            cam = state["cam"] = mujoco.MjvCamera()
            cam.distance, cam.elevation, cam.azimuth = 5.0, -24, 18  # from behind, the goal in view
            cam.lookat[:] = [1.0, 0, 0.3]
        state["n"] = state.get("n", 0) + 1
        if state["n"] % 2:
            return
        cam, ball = state["cam"], data.qpos[p.controller._nq:p.controller._nq + 3]
        near = np.linalg.norm(ball[:2] - data.qpos[:2]) < 4
        aim_at = (0.5 * (data.qpos[:2] + ball[:2]) if near else data.qpos[:2]) + (1.0, 0.0)
        cam.lookat[:2] += 0.04 * (aim_at - cam.lookat[:2])
        state["r"].update_scene(data, cam)
        scene = state["r"].scene
        x = GOAL_M
        for y in (-GOAL_HALF_WIDTH, GOAL_HALF_WIDTH):
            marker(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, (0.05, 0.6, 0), (x, y, 0.6), (1, 1, 1, 1))
        marker(scene, mujoco.mjtGeom.mjGEOM_BOX, (0.05, GOAL_HALF_WIDTH, 0.05), (x, 0, 1.2), (1, 1, 1, 1))
        if p.ball.xy is not None and p.state != "kick":  # where the robot thinks the ball is
            yaw = yaw_of(data.qpos[3:7])
            ox, oy = p.ball_offset()
            n = p.nominal_ball_b()
            bx, by = ox + float(n[0]), oy + float(n[1])
            pos = (data.qpos[0] + math.cos(yaw) * bx - math.sin(yaw) * by,
                   data.qpos[1] + math.sin(yaw) * bx + math.cos(yaw) * by, 0.005)
            marker(scene, mujoco.mjtGeom.mjGEOM_CYLINDER, (0.12, 0.004, 0), pos, (1, 0.2, 0.2, 0.6))
        img = Image.fromarray(state["r"].render())
        draw = ImageDraw.Draw(img)
        phase = "kick" if p.state == "kick" else p.phase
        vx, vy, wz = (0, 0, 0) if p.state == "kick" else p.auto_cmd
        draw.rectangle((0, 0, 560, 62), fill=(0, 0, 0))
        draw.text((12, 6), f"{phase.upper()}   kicks {p.kicks}   ball {ball_speed(data, p):.1f} m/s", (255, 255, 255), font)
        draw.text((12, 32), f"walk command {vx:+.2f} {vy:+.2f} m/s  {wz:+.2f} rad/s", (180, 220, 255), font)
        frames.append(np.asarray(img))

    rs = play(balls, perception, rough, seed, seconds=60.0, overrides={"goal_m": GOAL_M, **(overrides or {})},
              on_step=on_step, quiet=False, task=task)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(path, frames, fps=25)
    print(f"wrote {path}")
    return rs


def ball_speed(data, p) -> float:
    v = p.controller._nv
    return float(np.linalg.norm(data.qvel[v:v + 2]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", default=TASK, choices=("k1_kick_chase", "k1_kick_vision"))
    ap.add_argument("--perception", choices=list(Camera.KINDS), default="k1")
    ap.add_argument("--rough", action="store_true", help="another robot and floor in every trial")
    ap.add_argument("--pull", type=float, default=0.0, metavar="N", help="--trials: a steady pull on the trunk")
    ap.add_argument("--push", type=float, default=0.0, metavar="NS", help="--trials: one short push (N s)")
    ap.add_argument("--push-in", choices=("walk", "kick", "after"), default="kick", help="when --push comes")
    ap.add_argument("--direction", type=float, help="of --pull and --push, deg from the heading (default: random)")
    ap.add_argument("--trials", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0, help="of --video; the first of --trials")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="a policy cfg field")
    ap.add_argument("--video", help="film --balls instead of the trials")
    ap.add_argument("--balls", default="1.8,0.6 0.3,-1.2 -0.9,0.5",
                    help="--video: x,y of each ball from the robot when it appears (m; +x toward the goal)")
    args = ap.parse_args()
    overrides = deploy_sim._parse_set(args.set)
    if args.video:
        balls = [tuple(float(v) for v in b.split(",")) for b in args.balls.split()]
        for i, r in enumerate(film(args.video, balls, args.perception, args.rough, args.seed, overrides,
                              args.task)):
            print(f"ball {i + 1}: " + (f"kicked after {r['time']:.1f} s, {r['speed']:.1f} m/s, "
                                       f"{r['error_deg']:+.1f} deg from the middle of the goal, "
                                       + ("GOAL" if abs(r.get("crossed_y", 9)) < GOAL_HALF_WIDTH else "no goal")
                                       if r["kicked"] else "no kick")
                  + (", FELL" if r["fell"] else ""))
        return 0
    disturb = None
    if args.pull or args.push:
        disturb = {"pull": args.pull, "push": args.push, "when": args.push_in, "direction": args.direction}
    rs = trials(args.trials, args.perception, args.rough, overrides, args.seed, task=args.task,
                disturb=disturb)
    print(f"{args.task}, perception {args.perception}" + (", rough" if args.rough else "")
          + (f", {disturb}" if disturb else ""))
    print(report(rs))
    bad = [r for r in rs if r["fell"] or not r["kicked"] or not abs(r["error_deg"]) <= 20]
    for r in bad[:12]:
        print(f"  seed {r['seed']}: ball {r['dist']:.1f} m at {r['bearing']:+.0f} deg: "
              + (f"fell in {r['fell_in']} " if r["fell"] else "") + (f"error {r['error_deg']:+.0f} deg, offset "
              f"{r['true_offset'][0]:+.3f} {r['true_offset'][1]:+.3f}, believed {r['believed_offset'][0]:+.3f} "
              f"{r['believed_offset'][1]:+.3f}, stance {r['stance']:+.3f}" if r["kicked"] else f"no kick, in {r['ended']}"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
