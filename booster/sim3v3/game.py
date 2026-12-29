"""Scripted 3v3 K1 soccer in plain MuJoCo (draft prototype).

Six K1s (or fewer for 1v0/1v1 stages) share one scene: field 9x6 m,
goals at x=+-4.5, FIFA size-3 ball. Locomotion = k1_walk.pt, kicking =
gated aim checkpoint, perception = privileged state (swap in estimates
later), strategy = role state machines, different per team:

  aggressive: chaser attacks the ball, support pushes up, goalie plays high
  defensive:  chaser presses, support holds midfield, goalie stays home
  balanced:   in between

The chaser walks to the clip's line-up point behind the ball, faces the
goal, sets the aim input, and request_kick()s (settle + stance gate).
Fallen robots are reset to their home pose after 3 s (get-up is unknown
for the K1; resets are counted, not hidden).

Run headless (needs mjlab python for the kick clip):
  PYTHONPATH=booster $MJLAB_PYTHON -m sim3v3.game --duration 60 \
      --strategy-a aggressive --strategy-b defensive --out runs/sim3v3
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

from k1_contract import DECIMATION, DEFAULT_POS, EFFORT_LIMIT, JOINTS, KD, KP, MJCF, POLICY_DT
from sim3v3.policy_multi import NQ, NV, RobotPolicy

FIELD_X, FIELD_Y = 4.5, 3.0          # half-length / half-width (9x6 m)
GOAL_HALF = 0.8                      # goal mouth half-width
BALL_RADIUS, BALL_MASS = 0.095, 0.3  # FIFA size 3
INIT_Z = 0.6

STRATEGIES = {
    # support_x: support home toward attack; goalie_x: depth from own goal
    # line; pass_range: pass to support when farther than this from goal
    # (99 = always shoot); contain: goal-side jockeying when defending.
    "aggressive": {"support_x": 1.6, "goalie_x": 1.4, "chase_speed": 1.0,
                   "pass_range": 99.0, "contain": False},
    "balanced": {"support_x": 0.6, "goalie_x": 0.8, "chase_speed": 0.85,
                 "pass_range": 4.5, "contain": False},
    "defensive": {"support_x": -0.8, "goalie_x": 0.35, "chase_speed": 0.75,
                  "pass_range": 99.0, "contain": True},
    "passing": {"support_x": 1.2, "goalie_x": 0.8, "chase_speed": 0.8,
                "pass_range": 2.8, "contain": False},
    "pressing": {"support_x": 0.2, "goalie_x": 0.5, "chase_speed": 0.9,
                 "pass_range": 4.0, "contain": True},
}


def yaw_of(quat_wxyz: np.ndarray) -> float:
    w, x, y, z = quat_wxyz
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


@dataclass
class Robot:
    name: str
    team: int                 # 0 attacks +x, 1 attacks -x
    role: str                 # chaser | support | goalie
    policy: RobotPolicy
    home: np.ndarray          # kickoff pose (x, y, yaw)
    fallen_since: float | None = None
    upright_steps: int = 0
    last_fall_t: float = -1e9
    kicks: int = 0
    passes: int = 0
    falls: int = 0


@dataclass
class Game:
    model: mujoco.MjModel
    data: mujoco.MjData
    robots: list[Robot]
    ball_qpos_adr: int
    ball_qvel_adr: int
    strategies: tuple[str, str]
    score: list[int] = field(default_factory=lambda: [0, 0])
    possession: int = 0  # team allowed to kick at kickoff; flips each kick
    rng: np.random.Generator = field(default_factory=lambda: np.random.default_rng(0))
    events: list[dict] = field(default_factory=list)
    time: float = 0.0
    last_kick_t: float = 0.0   # anti-stall gate relaxation clock
    stall_logged: bool = False

    @property
    def ball_pos(self) -> np.ndarray:
        return self.data.qpos[self.ball_qpos_adr:self.ball_qpos_adr + 3].copy()

    @property
    def ball_vel(self) -> np.ndarray:
        return self.data.qvel[self.ball_qvel_adr:self.ball_qvel_adr + 3].copy()

    def goal_x(self, team: int) -> float:
        return FIELD_X if team == 0 else -FIELD_X


def build_game(kick_checkpoint: str, per_team: int = 3,
               strategies: tuple[str, str] = ("aggressive", "defensive"),
               seed: int = 0) -> Game:
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec()
    spec.option.timestep = POLICY_DT / DECIMATION
    # Physics fidelity: match the K1 MJCF solver settings (Newton, impratio
    # 10) and give contacts enough iterations for 6 robots + ball.
    spec.option.solver = mujoco.mjtSolver.mjSOL_NEWTON
    spec.option.impratio = 10
    spec.option.iterations = 100
    spec.option.tolerance = 1e-6
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720
    spec.visual.headlight.ambient[:] = (0.35, 0.35, 0.35)
    spec.visual.headlight.diffuse[:] = (0.7, 0.7, 0.7)
    world = spec.worldbody
    world.add_light(name="sun", pos=(6, -6, 10), dir=(-0.4, 0.4, -1),
                    diffuse=(0.9, 0.9, 0.85), castshadow=True)
    # Turf: bounded field slab on a dark surround. Sliding friction 1.0
    # matches the mjlab training floor (env_cfg: floor friction beats the
    # ball's 0.6, so ball rolling friction is what slows the ball).
    world.add_geom(name="surround", type=mujoco.mjtGeom.mjGEOM_PLANE,
                   size=(0, 0, 1), pos=(0, 0, -0.02), friction=(1.0, 0.005, 0.0001),
                   rgba=(0.08, 0.18, 0.10, 1), contype=0, conaffinity=0)
    world.add_geom(name="ground", type=mujoco.mjtGeom.mjGEOM_BOX,
                   size=(FIELD_X + 0.6, FIELD_Y + 0.6, 0.02), pos=(0, 0, -0.02),
                   friction=(1.0, 0.005, 0.0001), rgba=(0.13, 0.42, 0.18, 1))
    # Field markings (visual only, no collision)
    line = dict(type=mujoco.mjtGeom.mjGEOM_BOX, rgba=(0.95, 0.95, 0.95, 1),
                contype=0, conaffinity=0)
    for sx in (1, -1):  # goal lines + penalty boxes
        world.add_geom(name=f"line_goal_{sx}", size=(0.03, FIELD_Y, 0.002),
                       pos=(sx * FIELD_X, 0, 0.002), **line)
        world.add_geom(name=f"line_box_{sx}", size=(0.03, 1.5, 0.002),
                       pos=(sx * (FIELD_X - 1.2), 0, 0.002), **line)
        for sy in (1, -1):
            world.add_geom(name=f"line_boxside_{sx}_{sy}", size=(0.6, 0.03, 0.002),
                           pos=(sx * (FIELD_X - 0.6), sy * 1.5, 0.002), **line)
    for sy in (1, -1):  # touchlines
        world.add_geom(name=f"line_touch_{sy}", size=(FIELD_X, 0.03, 0.002),
                       pos=(0, sy * FIELD_Y, 0.002), **line)
    world.add_geom(name="line_halfway", size=(0.03, FIELD_Y, 0.002),
                   pos=(0, 0, 0.002), **line)
    for k in range(24):  # center circle, radius 1.0
        a = 2 * math.pi * k / 24
        world.add_geom(name=f"line_circle_{k}", size=(0.14, 0.03, 0.002),
                       pos=(math.cos(a), math.sin(a), 0.002),
                       quat=(math.cos(a / 2), 0, 0, math.sin(a / 2)), **line)
    # Goals: white posts + crossbar, translucent net box behind
    for sx in (1, -1):
        for sy in (1, -1):
            world.add_geom(name=f"post_{sx}_{sy}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                           size=(0.035, 0.5, 0), pos=(sx * FIELD_X, sy * GOAL_HALF, 0.5),
                           rgba=(0.95, 0.95, 0.95, 1))
        world.add_geom(name=f"crossbar_{sx}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                       size=(0.035, GOAL_HALF, 0), pos=(sx * FIELD_X, 0, 1.0),
                       quat=(0.7071, 0.7071, 0, 0), rgba=(0.95, 0.95, 0.95, 1))
        world.add_geom(name=f"net_{sx}", type=mujoco.mjtGeom.mjGEOM_BOX,
                       size=(0.02, GOAL_HALF, 0.5), pos=(sx * (FIELD_X + 0.5), 0, 0.5),
                       rgba=(0.85, 0.9, 0.95, 0.35))
    ball_body = world.add_body(name="ball", pos=(0, 0, BALL_RADIUS))
    ball_body.add_freejoint(name="ball_joint")
    ball_body.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                       size=(BALL_RADIUS, 0, 0), mass=BALL_MASS, condim=6,
                       friction=(0.6, 0.005, 0.003), rgba=(1, 0.55, 0.1, 1))

    roles = ["chaser", "support", "goalie"][:per_team]
    homes = {  # (x toward own goal, y) in team frame; team 1 mirrored
        "chaser": (-0.8, 0.0), "support": (-2.2, 1.4), "goalie": (-4.0, 0.0),
    }
    prefixes = []
    for team in (0, 1):
        for role in roles:
            prefix = f"t{team}_{role}_"
            child = mujoco.MjSpec.from_file(str(MJCF))
            # Strip the K1 MJCF's own ground/lights/skybox/checker (same as
            # k1_mjlab/robot.py get_spec) so the field scene is ours.
            for geom in list(child.geoms):
                if geom.name == "ground":
                    child.delete(geom)
            for light in list(child.lights):
                child.delete(light)
            for texture in list(child.textures):
                child.delete(texture)
            for material in list(child.materials):
                child.delete(material)
            frame = world.add_frame()
            spec.attach(child, prefix=prefix, frame=frame)
            prefixes.append((prefix, team, role))
    model = spec.compile()
    # Team colors: tint every robot geom blue (team 0) / red (team 1) so
    # sides are readable in video; physics untouched.
    for geom_id in range(model.ngeom):
        name = model.geom(geom_id).name or ""
        if not name.startswith(("t0_", "t1_")):  # mesh geoms are unnamed
            name = model.body(model.geom_bodyid[geom_id]).name or ""
        if name.startswith("t0_"):
            model.geom_matid[geom_id] = -1
            model.geom_rgba[geom_id][:3] = (0.25, 0.45, 1.0)
        elif name.startswith("t1_"):
            model.geom_matid[geom_id] = -1
            model.geom_rgba[geom_id][:3] = (1.0, 0.30, 0.25)
    data = mujoco.MjData(model)

    ball_qpos = model.joint("ball_joint").qposadr[0]
    ball_qvel = model.joint("ball_joint").dofadr[0]
    robots = []
    for prefix, team, role in prefixes:
        free = model.joint(prefix + "world_joint")
        qpos_adr, qvel_adr = free.qposadr[0], free.dofadr[0]
        ctrl_adr = model.actuator(prefix + JOINTS[0]).id
        policy = RobotPolicy(prefix, kick_checkpoint, qpos_adr, qvel_adr,
                             ctrl_adr, ball_qpos)
        hx, hy = homes[role]
        if team == 1:
            hx, hy = -hx, -hy
        yaw = 0.0 if team == 0 else math.pi
        home = np.array([hx + rng.normal(0, 0.15), hy + rng.normal(0, 0.15), yaw])
        robots.append(Robot(prefix.rstrip("_"), team, role, policy, home))
    game = Game(model, data, robots, ball_qpos, ball_qvel, strategies,
                rng=np.random.default_rng(seed + 1000))
    reset_kickoff(game)
    return game


def reset_robot(game: Game, robot: Robot) -> None:
    p = robot.policy
    x, y, yaw = robot.home
    qpos = game.data.qpos[p.qpos_adr:p.qpos_adr + NQ]
    qpos[:3] = [x, y, INIT_Z]
    qpos[3:7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
    qpos[7:] = DEFAULT_POS
    game.data.qvel[p.qvel_adr:p.qvel_adr + NV] = 0
    p.reset_history()
    p.phase, p.kicking = "walk", False
    robot.fallen_since = None
    robot.upright_steps = 0
    # last_fall_t intentionally survives reset: it is the recount cooldown


def reset_kickoff(game: Game) -> None:
    for robot in game.robots:
        reset_robot(game, robot)
    game.data.qpos[game.ball_qpos_adr:game.ball_qpos_adr + 7] = \
        [game.rng.normal(0, 0.2), game.rng.normal(0, 0.5), BALL_RADIUS, 1, 0, 0, 0]
    game.data.qvel[game.ball_qvel_adr:game.ball_qvel_adr + 6] = 0
    game.last_kick_t = game.time
    game.stall_logged = False
    mujoco.mj_forward(game.model, game.data)


def goto_command(robot: Robot, data, target_xy: np.ndarray,
                 face_yaw: float, speed: float,
                 avoid: list[np.ndarray] | None = None,
                 forward_only: bool = False) -> tuple[float, float, float]:
    """Body-frame velocity command toward target, turning to face_yaw.

    forward_only (ball approach): lateral repositioning is allowed, but
    ball contact must be head-on. Far from the target, sideways steps
    (vy) are fine for lining up; if the target is behind, turn in place
    toward it instead of walking backward into it. Near the target the
    approach narrows to a forward cone (vx >= 0, small vy) facing
    face_yaw, so dribble/kick contact happens front-on, and passes are
    struck facing the teammate.
    """
    root = robot.policy.root_qpos(data)
    pos, yaw = root[:2], yaw_of(root[3:7])
    delta = target_xy - pos
    for other in avoid or []:
        away = pos - other
        d = float(np.linalg.norm(away))
        if 1e-6 < d < 0.5:
            delta = delta + away / d * (0.5 - d) * 0.8
    dist = float(np.linalg.norm(delta))
    world_vel = delta / max(dist, 1e-6) * min(speed, 1.5 * dist)
    c, s = math.cos(-yaw), math.sin(-yaw)
    vx = c * world_vel[0] - s * world_vel[1]
    vy = s * world_vel[0] + c * world_vel[1]
    wz = float(np.clip(2.0 * wrap(face_yaw - yaw), -1.2, 1.2))
    if forward_only:
        move_yaw = math.atan2(delta[1], delta[0])
        if dist > 0.12 and abs(wrap(move_yaw - yaw)) > 1.2:
            return (0.0, 0.0, float(np.clip(2.0 * wrap(move_yaw - yaw), -1.2, 1.2)))
        vy_cap = 0.1 if dist < 0.6 else 0.3  # lateral ok far, head-on near
        return (float(np.clip(vx, 0.0, 1.0)), float(np.clip(vy, -vy_cap, vy_cap)), wz)
    return (float(np.clip(vx, -0.3, 1.0)), float(np.clip(vy, -0.3, 0.3)), wz)


def strategy_command(game: Game, robot: Robot) -> tuple[float, float, float]:
    strat = STRATEGIES[game.strategies[robot.team]]
    avoid = [r.policy.root_qpos(game.data)[:2] for r in game.robots if r is not robot]
    ball = game.ball_pos
    goal = np.array([game.goal_x(robot.team), 0.0])
    own_goal = np.array([-game.goal_x(robot.team), 0.0])
    root = robot.policy.root_qpos(game.data)
    pos, yaw = root[:2], yaw_of(root[3:7])
    attack = 1.0 if robot.team == 0 else -1.0

    # Dynamic roles: closest non-goalie to the ball attacks (so a support
    # who receives a pass becomes the shooter); the other supports/marks.
    field_players = [r for r in game.robots
                     if r.team == robot.team and r.role != "goalie"]
    attacker = min(field_players, key=lambda r: np.linalg.norm(
        r.policy.root_qpos(game.data)[:2] - ball[:2]))
    # Goalie clearance (2026-12-29 check, seeds 45-50: goalies 0 kicks
    # in all 6 matches, as in every prior rotation): a ball that reaches
    # the goalie is cleared upfield/infield at pass power instead of the
    # goalie tracking it on the goal line forever.
    goalie_clear = (robot.role == "goalie"
                    and np.linalg.norm(pos - ball[:2]) < 1.4)
    if (robot.role != "goalie" and robot is attacker) or goalie_clear:
        # Shoot, or pass to the support when far from goal (passing styles).
        support = [r for r in field_players if r is not robot]
        dist_goal = float(np.linalg.norm(goal - ball[:2]))
        # Shoot-bias (19:35 check, seeds 21-26: 141/229 kicks were passes,
        # 2 goals/3600 s, 75 OOB): only pass to a support who is actually
        # ahead of the ball toward goal; otherwise shoot.
        mate_ahead = bool(support) and attack * (
            support[0].policy.root_qpos(game.data)[0] - ball[0]) > 0.5
        passing = (mate_ahead and dist_goal > strat["pass_range"]
                   and not goalie_clear)
        if passing:
            mate = support[0].policy.root_qpos(game.data)[:2]
            target_point = mate + np.array([attack * 0.4, 0.0])  # lead pass
            # Full-power kick overshoots a wide receiver out the sideline
            # (13 OOB in 300 s passing/pressing 2026-12-28): aim passes
            # into a central lane the receiver can run onto.
            target_point[1] = np.clip(target_point[1], -1.8, 1.8)
        elif goalie_clear:
            target_point = np.array([attack * 1.0,
                                     float(np.clip(-ball[1], -1.0, 1.0))])
        else:
            target_point = goal
        # Defensive contain: jockey goal-side instead of diving in when the
        # opponent has possession and is on the ball.
        opp_on_ball = game.possession != robot.team and any(
            np.linalg.norm(r.policy.root_qpos(game.data)[:2] - ball[:2]) < 0.7
            for r in game.robots if r.team != robot.team and r.role != "goalie")
        if (strat["contain"] and opp_on_ball and not robot.policy.busy
                and not goalie_clear):
            contain_point = ball[:2] + (own_goal - ball[:2]) / max(
                np.linalg.norm(own_goal - ball[:2]), 1e-6) * 1.25
            face_ball = math.atan2(ball[1] - pos[1], ball[0] - pos[0])
            return goto_command(robot, game.data, contain_point, face_ball,
                                0.7, avoid)
        # Shepherd: ball near a sideline -> aim infield, never push it out.
        if abs(ball[1]) > FIELD_Y - 0.7:
            target_point = np.array([ball[0] + attack * 1.5, 0.0])
        face = math.atan2(target_point[1] - ball[1], target_point[0] - ball[0])
        offset = robot.policy.clip.ball_offset_b.numpy().astype(float)
        c, s = math.cos(face), math.sin(face)
        lineup = ball[:2] - np.array([c * offset[0] - s * offset[1],
                                      s * offset[0] + c * offset[1]])
        opp = [r for r in game.robots if r.team != robot.team and r.role == "chaser"]
        opp_dist = min((np.linalg.norm(r.policy.root_qpos(game.data)[:2] - ball[:2])
                        for r in opp), default=99.0)
        may_kick = game.possession == robot.team or (
            opp_dist > 0.8 and np.linalg.norm(pos - ball[:2]) < opp_dist - 0.25)
        # Anti-stall (2026-12-28 seeds 4-8: 3/8 matches never moved the
        # ball, rest froze after 20-150 s with the attacker standing at
        # the ball -- proportional servo + 0.12 m gate reach a static
        # equilibrium just outside the gate). If no kick for >12 s,
        # progressively relax the line-up/heading gate (0.12->0.30 m,
        # 0.20->0.40 rad over 18 s) so a near-miss approach still
        # strikes instead of freezing the match.
        relax = float(np.clip((game.time - game.last_kick_t - 12.0) / 18.0,
                              0.0, 1.0))
        if relax > 0.0 and not game.stall_logged:
            game.stall_logged = True
            game.events.append({"t": round(game.time, 2),
                                "event": "stall_relax", "robot": robot.name})
        # Base gate widened 2026-12-28 23:35 check (rotation seeds
        # 29/34-38: stall_relax fired 134x in 6x600 s, ~22/match, so
        # the 0.12 m / 0.20 rad base gate was rarely met and most
        # kicks waited for relaxation; P3 line-up tolerance knee is
        # 0.10-0.15 m noise, so 0.18 m is a test, not qualification).
        # Relaxed maxima unchanged (0.45 m / 0.50 rad).
        if (may_kick and not robot.policy.busy
                and np.linalg.norm(pos - lineup) < 0.18 + 0.27 * relax
                and abs(wrap(face - yaw)) < 0.28 + 0.22 * relax
                and np.linalg.norm(game.ball_vel[:2]) < 1.0):
            robot.policy.aim_rad = float(np.clip(wrap(face - yaw),
                                                 -math.radians(15), math.radians(15)))
            robot.policy.kick_power = 0.7 if (passing or goalie_clear) else 1.0
            robot.policy.request_kick(game.model, game.data, settle=0.8)
            game.last_kick_t = game.time
            game.stall_logged = False
            robot.kicks += 1
            if passing:
                robot.passes += 1
            else:
                game.possession = 1 - robot.team
            game.events.append({"t": round(game.time, 2),
                                "event": "pass" if passing else "kick",
                                "robot": robot.name})
            return (0.0, 0.0, 0.0)
        behind = ball[:2] - 0.7 * np.array([math.cos(face), math.sin(face)])
        along = float(np.dot(pos - ball[:2], [math.cos(face), math.sin(face)]))
        if (along > -0.1 or along > 0.15) \
                and np.linalg.norm(pos - lineup) > 0.35:
            return goto_command(robot, game.data, behind, face,
                                min(strat["chase_speed"], 0.7), avoid,
                                forward_only=True)
        dist_lineup = float(np.linalg.norm(pos - lineup))
        approach_speed = (min(0.35, max(0.12, 0.8 * dist_lineup))
                          if dist_lineup < 1.0
                          else min(strat["chase_speed"], 0.7))
        # Stall escalation (smoke ec7b540a/6915f711: gate relaxation
        # alone gave only 2-3 passes/180 s): raise the servo speed
        # floor out of the walk policy's deadband and drop avoidance
        # repulsion near the line-up point, whose equilibrium can sit
        # outside even the relaxed gate.
        if relax > 0.0:
            approach_speed = max(approach_speed, 0.12 + 0.28 * relax)
        return goto_command(robot, game.data, lineup, face, approach_speed,
                            [] if relax > 0.0 and dist_lineup < 1.0 else avoid,
                            forward_only=True)

    if robot.role != "goalie":  # support / marker
        if strat["contain"] and game.possession != robot.team:
            opp_support = [r for r in game.robots if r.team != robot.team
                           and r.role == "support"]
            if opp_support:
                mark = opp_support[0].policy.root_qpos(game.data)[:2]
                target = mark + (own_goal - mark) / max(
                    np.linalg.norm(own_goal - mark), 1e-6) * 0.8
                face = math.atan2(ball[1] - pos[1], ball[0] - pos[0])
                return goto_command(robot, game.data, target, face, 0.7, avoid)
        target = np.array([attack * strat["support_x"] + 0.4 * ball[0],
                           np.clip(ball[1] * 0.7 + (0.9 if robot.team == 0 else -0.9),
                                   -FIELD_Y + 1.0, FIELD_Y - 1.0)])
        face = math.atan2(ball[1] - pos[1], ball[0] - pos[0])
        return goto_command(robot, game.data, target, face, 0.7, avoid)

    # goalie: track ball y on a line in front of own goal
    target = np.array([own_goal[0] + attack * strat["goalie_x"],
                       np.clip(ball[1] * 0.8, -GOAL_HALF, GOAL_HALF)])
    face = math.atan2(ball[1] - pos[1], ball[0] - pos[0])
    return goto_command(robot, game.data, target, face, 0.8, avoid)


def step_game(game: Game) -> None:
    # NaN guard (2026-12-28 run 95a45964: QACC went NaN at t=64.7 s, after
    # which every robot toggled "fallen" each step, falls hit ~3000/robot,
    # the ball froze, and the run errored on the results budget). A
    # non-finite state is a physics explosion, not soccer: reset to
    # kickoff, count it, and keep playing.
    # cf292bc2 (pressing/passing s29): QACC NaN at t=277.4 s but qpos/qvel
    # stayed finite, so the old guard never fired and every robot fell
    # within a step of each reset for the remaining 323 s (631 falls).
    # Check qacc/ctrl and velocity magnitude too, and clear ctrl/qacc/
    # warmstart so NaN torque cannot re-enter through the actuators.
    if not (np.isfinite(game.data.qpos).all()
            and np.isfinite(game.data.qvel).all()
            and np.isfinite(game.data.qacc).all()
            and np.isfinite(game.data.ctrl).all()
            and float(np.abs(game.data.qvel).max()) < 50.0):
        game.events.append({"t": round(game.time, 2), "event": "nan_reset"})
        game.data.qvel[:] = 0
        game.data.qacc[:] = 0
        game.data.ctrl[:] = 0
        if hasattr(game.data, "qacc_warmstart"):
            game.data.qacc_warmstart[:] = 0
        reset_kickoff(game)
    targets = []
    for robot in game.robots:
        if robot.policy.fallen(game.data):
            robot.upright_steps = 0
            if robot.fallen_since is None:
                robot.fallen_since = game.time
                # Cooldown (c2e70286: 8,885 fall events in one 600 s match
                # from tilt oscillation across the thresholds): one counted
                # fall per episode, at most one per second per robot.
                if game.time - robot.last_fall_t > 1.0:
                    robot.last_fall_t = game.time
                    robot.falls += 1
                    game.events.append({"t": round(game.time, 2),
                                        "event": "fall", "robot": robot.name})
            elif game.time - robot.fallen_since > 3.0:
                reset_robot(game, robot)
                game.events.append({"t": round(game.time, 2), "event": "reset",
                                    "robot": robot.name})
            targets.append(robot.policy.step(game.data, (0.0, 0.0, 0.0)))
        else:
            # Hysteresis: only clear a fall once clearly upright again
            # (gravity_z < -0.85), so tilt toggling around the -0.5 fall
            # threshold counts one fall per episode, not one per crossing
            # (702dc6f5: 63 counted falls vs 10 resets).
            if robot.policy.gravity_z(game.data) < -0.85:
                robot.upright_steps += 1
                if robot.upright_steps >= 25:  # 0.5 s sustained upright
                    robot.fallen_since = None
            else:
                robot.upright_steps = 0
            targets.append(robot.policy.step(
                game.data, strategy_command(game, robot)))
    for _ in range(DECIMATION):
        for robot, target in zip(game.robots, targets):
            p = robot.policy
            q = p.joints_qpos(game.data).astype(np.float32)
            qd = p.joints_qvel(game.data).astype(np.float32)
            game.data.ctrl[p.ctrl_adr:p.ctrl_adr + len(JOINTS)] = np.clip(
                KP * (target - q) - KD * qd, -EFFORT_LIMIT, EFFORT_LIMIT)
        mujoco.mj_step(game.model, game.data)
    game.time += POLICY_DT

    ball = game.ball_pos
    for team in (0, 1):
        gx = game.goal_x(team)
        if abs(ball[0]) > FIELD_X and abs(ball[1]) < GOAL_HALF \
                and (ball[0] > 0) == (gx > 0):
            game.score[team] += 1
            game.events.append({"t": round(game.time, 2), "event": "goal",
                                "team": team, "score": list(game.score)})
            reset_kickoff(game)
            return
    if abs(ball[0]) > FIELD_X + 1.0 or abs(ball[1]) > FIELD_Y + 1.0:
        game.events.append({"t": round(game.time, 2), "event": "out_of_bounds",
                            "ball": [round(float(v), 2) for v in ball[:2]]})
        reset_kickoff(game)


def run(duration: float, per_team: int, strategies: tuple[str, str],
        kick_checkpoint: str, seed: int, video_path: str | None = None,
        rrd_path: str | None = None) -> dict:
    game = build_game(kick_checkpoint, per_team, strategies, seed)
    steps = round(duration / POLICY_DT)
    trajectory = []
    ball_travel = 0.0
    prev = game.ball_pos[:2]
    renderer = writer = None
    rr = None
    if rrd_path:
        try:
            import rerun as rr_module

            rr = rr_module
            rr.init("sim3v3", spawn=False)
            rr.save(rrd_path)
            rr.log("field", rr.Boxes3D(
                centers=[[0, 0, 0]], half_sizes=[[FIELD_X, FIELD_Y, 0.01]]),
                static=True)
        except Exception as exc:  # rerun is viewability, never fatal
            print(f"rerun logging unavailable: {exc}")
            rr = None
    if video_path:
        try:
            import imageio.v2 as imageio

            renderer = mujoco.Renderer(game.model, height=720, width=1280)
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [0, 0, 0.2]
            camera.distance, camera.azimuth, camera.elevation = 10.5, 90.0, -42.0
            writer = imageio.get_writer(video_path, fps=25)
        except Exception as exc:  # video is viewability, never fatal
            print(f"video rendering unavailable: {exc}")
            renderer = writer = None
    for i in range(steps):
        step_game(game)
        ball_travel += float(np.linalg.norm(game.ball_pos[:2] - prev))
        prev = game.ball_pos[:2]
        if i % 5 == 0:  # 10 Hz trajectory for Rerun replay in the wrapper
            trajectory.append({
                "t": round(game.time, 2),
                "ball": [round(float(v), 3) for v in game.ball_pos],
                "robots": {r.name: [round(float(v), 3) for v in
                                    r.policy.root_qpos(game.data)[:3]]
                           for r in game.robots},
            })
        if rr is not None and i % 5 == 0:  # 10 Hz replay
            rr.set_time("sim_time", duration=game.time)
            for robot in game.robots:
                pos = robot.policy.root_qpos(game.data)[:3]
                rr.log(f"robots/{robot.name}", rr.Boxes3D(
                    centers=[pos], half_sizes=[[0.18, 0.18, 0.45]],
                    colors=[[40, 90, 255]] if robot.team == 0 else [[255, 70, 60]]))
            rr.log("ball", rr.Points3D([game.ball_pos], radii=[BALL_RADIUS],
                                       colors=[[255, 140, 0]]))
        if writer is not None and i % 2 == 0:  # 50 Hz policy -> 25 fps
            renderer.update_scene(game.data, camera=camera)
            writer.append_data(renderer.render())
    if writer is not None:
        writer.close()
        renderer.close()
    return {
        "duration_s": duration, "per_team": per_team,
        "strategies": list(strategies), "score": game.score,
        "ball_travel_m": round(ball_travel, 2),
        "robots": {r.name: {"kicks": r.kicks, "passes": r.passes, "falls": r.falls}
                   for r in game.robots},
        "events": game.events,
        "trajectory": trajectory,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--duration", type=float, default=60.0)
    parser.add_argument("--per-team", type=int, default=3, choices=[1, 2, 3])
    parser.add_argument("--strategy-a", default="aggressive", choices=list(STRATEGIES))
    parser.add_argument("--strategy-b", default="defensive", choices=list(STRATEGIES))
    parser.add_argument("--kick-checkpoint", default="booster/policies/k1_kick_aim.pt")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default=None, help="directory for sim3v3.json")
    parser.add_argument("--video", action="store_true",
                        help="render sim3v3.mp4 into --out (viewable artifact)")
    args = parser.parse_args()
    video_path = None
    rrd_path = str(Path(args.out or ".") / "sim3v3.rrd") if args.out else None
    if args.video:
        out_dir = Path(args.out or ".")
        out_dir.mkdir(parents=True, exist_ok=True)
        video_path = str(out_dir / "sim3v3.mp4")
    result = run(args.duration, args.per_team,
                 (args.strategy_a, args.strategy_b), args.kick_checkpoint,
                 args.seed, video_path=video_path, rrd_path=rrd_path)
    print(json.dumps(result, indent=2))
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "sim3v3.json").write_text(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
