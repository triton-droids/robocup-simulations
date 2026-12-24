"""The B-Human kick environment (bkick.py) as mjlab configs: robot, scene,
rewards, randomization, PPO.

Robot and physics, where this differs from B-Human's IsaacGym training:
  - Our K1 MJCF with all 22 joints. The arms and head are held at B-Human's
    stand pose by their robot gains (theirs were welded, without collision).
  - Leg gains are their real robot's (motorParameters.cfg: hips and knees
    80/4, ankle pitch 50/2, ankle roll 25/2), not the simulation values of
    their training (ankle roll 60), and the torque limits are the MJCF's
    with our ankle linkage model (robot.py). This is the setup of
    bhuman_k1.py and kick_benchmark.py, so the three agree.
  - Flat ground. Theirs: 60 % flat, the rest +-3.75 cm noise and 2 cm steps.
  - One foot shape. Theirs: three, two with a 1 cm bump at the toe.
  - The ball rolls with MuJoCo rolling friction (ball.py), theirs with
    velocity damping.
With ``dr``: their randomization ranges on mjlab's events. Pushes are
velocity changes every 3 s; their 2 s force pushes are left out.

With ``plus`` (task Booster-K1-BKick-Plus), their training made ours:
  - joint friction per joint from our gantry fit (env_cfg.JOINT_FRICTION)
    instead of 0-2 N m on every joint;
  - our perception: the ball sampled at 20-30 Hz and 0-100 ms late
    (PERCEPTION_DELAY_MS; the perception team's target is 65 ms at most)
    instead of 20-60 ms late at 50 Hz;
  - rolling balls in any direction and pushes to both sides (their code has
    one direction each, bkick.BKickCommandCfg.fix_ball_motion).
With ``rolling`` (task Booster-K1-BKick-Rolling), plus and:
  - ROLLING_BALL_PROBABILITY of the balls roll in toward the robot slowly
    enough to be kicked while they move (passes, a ball in play); their
    moving balls are mostly at rest by the time they are kicked. A ball that
    rolls ESCAPE_DISTANCE away unkicked is replaced.
With ``receive`` (task Booster-K1-BKick-Receive), rolling and:
  - a touch that only slows or deflects a moving ball is a control touch, not
    the kick: the ball stays and is kicked next (bkick.py, "Control touch").
With ``dribble`` (task Booster-K1-BKick-Dribble), receive and:
  - DRIBBLE_PROBABILITY of the requests are a dribble: keep the ball rolling
    in a direction at 0.3-1.0 m/s and stay with it (bkick.py, "Dribble");
    the others are kicks as before, often of the ball just dribbled.
Not in yet: turf, the motors' torque-speed curve.
"""

from __future__ import annotations

import math
import os
from functools import partial

import mujoco
import numpy as np
from bhuman_k1 import KD, KP, STAND_POSE
from k1_contract import DECIMATION, JOINTS, MJCF, POLICY_DT
from mjlab.entity import EntityCfg
from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from k1_mjlab.ball import BALL, BALL_SIZES, ball_spec
from k1_mjlab.bkick import (
    DONES,
    FINAL_STAGE,
    BKickActionCfg,
    BKickCommandCfg,
    BKickStage,
    bkick_actor_obs,
    bkick_critic_obs,
    bkick_done,
    bkick_reward,
    collision_count,
)
from k1_mjlab.env_cfg import body_ground_contact_sensor
from k1_mjlab.robot import FOOT_BODIES, FOOT_GEOMS, TRUNK, k1_robot_cfg

# Their K1 ball is size 3; K1_BALL_SIZE picks another (ball.BALL_SIZES).
BALL_SIZE = int(os.environ.get("K1_BALL_SIZE", "3"))
BALL_RADIUS, BALL_MASS = BALL_SIZES[BALL_SIZE]

# Trunk height in B-Human's stand pose with the soles on the ground (measured
# with mj_forward), plus 1 cm.
INIT_HEIGHT = 0.535 + 0.01

# K1_Ball.yaml rewards.scales (both frameworks multiply by the step time).
# ball_sole_yaw is 0 in the first stage and again in the last.
REWARD_WEIGHTS = {
    "terminate": -100.0, "base_height": -40.0, "orientation": -5.0, "torques": -2e-4,
    "torque_tiredness": -1e-2, "power": -2e-3, "lin_vel_z": -2.0, "ang_vel_xy": -0.2, "dof_vel": -1e-4,
    "dof_acc": -1e-7, "root_acc": -1e-4, "action_rate": -1.0, "dof_pos_limits": -1.0,
    "actions_in_range": -1.0, "action_pos_limits": -1.0, "torque_limits": -0.01, "feet_slip": -0.1,
    "feet_yaw_diff": -0.25, "feet_yaw_mean": -0.25, "feet_roll": -0.1, "feet_swing": 3.0,
    "feet_distance": -0.25, "ground_pressure": -0.1, "gait_phase_factor": -0.1, "feet_height": -0.25,
    "ball_kick_velocity": 4.0, "ball_kick_velocity_strong": 5.0, "ball_kick_direction": 10.0,
    "ball_walk_speed": 2.0, "ball_walk_target_overshoot": -100.0,
}
# What their staged training ends with (envs/readme.md).
FINAL_REWARD_WEIGHTS = {**REWARD_WEIGHTS, "feet_swing": 0.75, "ball_kick_direction": 5.0,
                        "ball_walk_speed": 0.75, "ball_walk_target_overshoot": -10.0}
COLLISION_WEIGHT = -1.0

# Their randomization (K1_Ball.yaml "randomization"), as mjlab ranges. A
# Gaussian of theirs becomes a uniform range of the same standard deviation.
JOINT_FRICTION = (0.0, 2.0)  # N m
FOOT_FRICTION = (0.3, 1.0)
TRUNK_MASS_SCALE = (0.8, 1.2)
TRUNK_COM = {0: (-0.1, 0.1), 1: (-0.1, 0.1), 2: (-0.1, 0.1)}  # m
GAIN_SCALE = (0.9, 1.1)
ENCODER_BIAS = (-0.02, 0.02)  # rad; theirs N(0, 0.02) pitch, 0.01 roll, 0.005 yaw
DELAY_STEPS = (0, 9)  # physics steps of 2 ms
BALL_MASS_SCALE = (0.97, 1.03)  # +-10 g
BALL_ROLLING_FRICTION_SCALE = (0.7, 1.3)
ROLLING_BALL_PROBABILITY = 0.35
ESCAPE_DISTANCE = 3.0  # m
DRIBBLE_PROBABILITY = 0.6  # of the requests; the rest are kicks, so the kick stays
DRIBBLE_REWARD_WEIGHTS = {"dribble_velocity": 1.5, "dribble_near": 0.25, "dribble_progress": 1.5}  # per step
PERCEPTION_DELAY_MS = (0.0, 100.0)
PERCEPTION_RATE_HZ = (20.0, 30.0)
PUSH_INTERVAL_S = (3.0, 3.0)
PUSH_VELOCITY = {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "z": (-0.17, 0.17),
                 "roll": (-0.17, 0.17), "pitch": (-0.17, 0.17), "yaw": (-0.17, 0.17)}
RESET_VELOCITY = {"x": (-0.09, 0.09), "y": (-0.09, 0.09), "z": (-0.09, 0.09),
                  "roll": (-0.17, 0.17), "pitch": (-0.17, 0.17), "yaw": (-0.17, 0.17)}


def bhuman_gains() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(kp, kd, torque limit) per joint, JOINTS order: B-Human's robot gains
    and the MJCF's motor limits."""
    model = mujoco.MjModel.from_xml_path(str(MJCF))
    return KP, KD, model.actuator_forcerange[:len(JOINTS), 1].astype(np.float32)


def bkick_robot_cfg(dr: bool = False) -> EntityCfg:
    init = EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, INIT_HEIGHT),
        joint_pos={name: float(q) for name, q in zip(JOINTS, STAND_POSE)},
        joint_vel={".*": 0.0},
    )
    return k1_robot_cfg(delay_steps=DELAY_STEPS if dr else (0, 0), foot_priority=dr,
                        gains=bhuman_gains(), init_state=init)


def bkick_ball_cfg() -> EntityCfg:
    return EntityCfg(spec_fn=partial(ball_spec, BALL_RADIUS, BALL_MASS),
                     init_state=EntityCfg.InitialStateCfg(pos=(1.0, 0.0, BALL_RADIUS)))


def body_ball_contact_sensor() -> ContactSensorCfg:
    """The ball on any robot body except the feet."""
    return ContactSensorCfg(
        name="body_ball_contact",
        primary=ContactMatch(mode="body", pattern=".*", entity="robot", exclude=FOOT_BODIES),
        secondary=ContactMatch(mode="body", pattern=BALL, entity=BALL),
        fields=("found",),
        reduce="netforce",
        num_slots=1,
    )


def add_bkick_dr(cfg: ManagerBasedRlEnvCfg, measured_friction: bool = False) -> None:
    """measured_friction: per-joint ranges around our gantry fit
    (env_cfg.JOINT_FRICTION) instead of their 0-2 N m on every leg joint."""
    from k1_mjlab.env_cfg import JOINT_FRICTION as MEASURED

    def robot(**kw):
        return SceneEntityCfg("robot", **kw)

    legs = (r".*_(hip|knee|ankle)_.*",)
    friction = MEASURED if measured_friction else {legs[0]: JOINT_FRICTION}
    for i, (pattern, ranges) in enumerate(friction.items()):
        cfg.events[f"joint_friction_{i}"] = EventTermCfg(mode="startup", func=dr.joint_friction, params={
            "asset_cfg": robot(joint_names=(pattern,)), "operation": "abs", "ranges": ranges})
    cfg.events.update({
        "pd_gains": EventTermCfg(mode="reset", func=dr.pd_gains, params={
            "asset_cfg": robot(), "kp_range": GAIN_SCALE, "kd_range": GAIN_SCALE, "operation": "scale"}),
        "foot_friction": EventTermCfg(mode="reset", func=dr.geom_friction, params={
            "asset_cfg": robot(geom_names=FOOT_GEOMS), "operation": "abs", "ranges": FOOT_FRICTION,
            "axes": [0], "shared_random": True}),
        "trunk_mass": EventTermCfg(mode="startup", func=dr.pseudo_inertia, params={
            "asset_cfg": robot(body_names=(TRUNK,)),
            "alpha_range": tuple(0.5 * math.log(x) for x in TRUNK_MASS_SCALE)}),
        "trunk_com": EventTermCfg(mode="startup", func=dr.body_com_offset, params={
            "asset_cfg": robot(body_names=(TRUNK,)), "operation": "add", "ranges": TRUNK_COM}),
        "encoder_bias": EventTermCfg(mode="reset", func=dr.encoder_bias, params={
            "asset_cfg": robot(joint_names=legs), "bias_range": ENCODER_BIAS}),
        "push_robot": EventTermCfg(mode="interval", interval_range_s=PUSH_INTERVAL_S, is_global_time=True,
                                   func=envs_mdp.push_by_setting_velocity,
                                   params={"velocity_range": PUSH_VELOCITY}),
        "ball_mass": EventTermCfg(mode="startup", func=dr.pseudo_inertia, params={
            "asset_cfg": SceneEntityCfg(BALL, body_names=(BALL,)),
            "alpha_range": tuple(0.5 * math.log(x) for x in BALL_MASS_SCALE)}),
        "ball_rolling_friction": EventTermCfg(mode="startup", func=dr.geom_friction, params={
            "asset_cfg": SceneEntityCfg(BALL, geom_names=(f"{BALL}_geom",)), "operation": "scale",
            "ranges": BALL_ROLLING_FRICTION_SCALE, "axes": [2]}),
    })


def make_bkick_env_cfg(play: bool = False, final: bool = True, dr: bool = True, noise: bool = True,
                       record: bool = False, plus: bool = False, rolling: bool = False,
                       dribble: float | bool = False, receive: bool = False) -> ManagerBasedRlEnvCfg:
    """final: the last stage of their staged training (tight direction reward,
    frequent ball resets and re-requests, inside-foot kicks), for training on
    from their trained kick; False: the first stage (K1_Ball.yaml as
    published), for training from their walk. play: one env, no randomization,
    no noise. plus: our friction, perception and ball motion; rolling: plus,
    and balls that roll in (module docstring). dribble: receive, and this
    share of the requests (True: DRIBBLE_PROBABILITY) are a dribble (bkick.py).
    receive: rolling, and a moving ball may be stopped before it is kicked."""
    dribble = DRIBBLE_PROBABILITY if dribble is True else float(dribble)
    receive = receive or dribble > 0  # the kicks next to the dribbles follow the Receive rule
    rolling = rolling or receive
    plus = plus or rolling
    if play:
        dr = noise = False
    cfg = make_velocity_env_cfg()
    cfg.scene.num_envs = 1 if play else 4096
    cfg.scene.env_spacing = 6.0
    cfg.scene.entities = {"robot": bkick_robot_cfg(dr), BALL: bkick_ball_cfg()}
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.scene.sensors = (body_ground_contact_sensor(), body_ball_contact_sensor())
    cfg.sim.mujoco.timestep = POLICY_DT / DECIMATION
    cfg.decimation = DECIMATION
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None
    cfg.episode_length_s = 150.0  # the ball's own limits end episodes first (bkick.py)

    cfg.actions = {"joint_pos": BKickActionCfg(entity_name="robot")}
    cfg.commands = {"kick": BKickCommandCfg(
        ball_radius=BALL_RADIUS, stage=FINAL_STAGE if final else BKickStage(), noise=noise, record=record,
        perception_delay_ms=PERCEPTION_DELAY_MS if plus else None, perception_rate_hz=PERCEPTION_RATE_HZ,
        fix_ball_motion=plus, rolling_ball_probability=ROLLING_BALL_PROBABILITY if rolling else 0.0,
        escape_distance=ESCAPE_DISTANCE if rolling else None, dribble_probability=dribble,
        control_touch=receive)}
    cfg.observations = {
        "actor": ObservationGroupCfg(terms={"bhuman": ObservationTermCfg(func=bkick_actor_obs)},
                                     concatenate_terms=True, enable_corruption=False),
        "critic": ObservationGroupCfg(terms={"bhuman": ObservationTermCfg(func=bkick_actor_obs),
                                             "privileged": ObservationTermCfg(func=bkick_critic_obs)},
                                      concatenate_terms=True, enable_corruption=False),
    }
    weights = FINAL_REWARD_WEIGHTS if final else REWARD_WEIGHTS
    if dribble > 0:
        weights = {**weights, **DRIBBLE_REWARD_WEIGHTS}
    cfg.rewards = {name: RewardTermCfg(func=bkick_reward, weight=w, params={"name": name})
                   for name, w in weights.items()}
    cfg.rewards["collision"] = RewardTermCfg(
        func=collision_count, weight=COLLISION_WEIGHT,
        params={"sensor_names": ("body_ground_contact", "body_ball_contact")})
    cfg.terminations = {name: TerminationTermCfg(func=bkick_done, params={"name": name},
                                                 time_out=name in ("kicks_done", "ball_time_out"))
                        for name in DONES}
    cfg.terminations["time_out"] = TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
    cfg.curriculum = {}
    cfg.metrics = {}

    cfg.events = {
        "reset_base": EventTermCfg(func=envs_mdp.reset_root_state_uniform, mode="reset", params={
            "pose_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "yaw": (-math.pi, math.pi)},
            "velocity_range": RESET_VELOCITY if noise else {}}),
        "reset_robot_joints": EventTermCfg(func=envs_mdp.reset_joints_by_offset, mode="reset", params={
            "position_range": (-0.09, 0.09) if noise else (0.0, 0.0), "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*_(hip|knee|ankle)_.*",))}),
    }
    if dr:
        add_bkick_dr(cfg, measured_friction=plus)
    cfg.viewer.body_name = TRUNK
    if play:
        cfg.episode_length_s = int(1e9)
    return cfg


def make_bkick_rl_cfg(start: str = "kick", experiment: str | None = None) -> RslRlOnPolicyRunnerCfg:
    """Their PPO (utils/runner.py) on rsl_rl: 24 steps, gamma 0.98, lambda
    0.95, 20 gradient steps per iteration (theirs: 20 full-batch epochs; here
    5 epochs of 4 minibatches), KL-adaptive learning rate, plain value loss,
    their networks and their entropy band (bkick_train.BKickPPO).
    start: "kick" (their trained kick, final entropy band and KL target) or
    "walk" (their walk for kick training, first-stage values)."""
    kick = start == "kick"
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(256, 128, 128), activation="elu", obs_normalization=False,
                            distribution_cfg={"class_name": "GaussianDistribution",
                                              "init_std": math.exp(-2.0), "std_type": "log"}),
        critic=RslRlModelCfg(hidden_dims=(256, 256, 128), activation="elu", obs_normalization=False),
        algorithm=RslRlPpoAlgorithmCfg(
            class_name=f"k1_mjlab.bkick_train:{'BKickPPO' if kick else 'BKickFromWalkPPO'}",
            learning_rate=1.0e-4,
            schedule="adaptive",
            desired_kl=0.003 if kick else 0.01,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            gamma=0.98,
            lam=0.95,
            value_loss_coef=1.0,
            use_clipped_value_loss=False,
            clip_param=0.2,
            max_grad_norm=1.0,
        ),
        experiment_name=experiment or ("k1_bkick" if kick else "k1_bkick_from_walk"),
        logger="tensorboard",
        num_steps_per_env=24,
        max_iterations=3000,
        save_interval=100,
    )
