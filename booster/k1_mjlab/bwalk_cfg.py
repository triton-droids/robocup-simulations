"""The B-Human walk environment (bwalk.py) as mjlab configs: robot, scene,
rewards, randomization, PPO.

Robot and physics: those of the kick environment (bkick_cfg.py): our K1 MJCF
with B-Human's real-robot gains, the arms and head held at their stand pose,
our ankle linkage model, flat ground.

With ``dr``, their randomization (K1.yaml) on mjlab's events; a Gaussian of
theirs becomes a uniform range of the same standard deviation. What differs:
  - PD gains: one range for all joints (GAIN_SCALE). Theirs: +-5 %, the
    ankles' stiffness +-30 % and damping +-20 %, the hip rolls +-20 %.
  - Only the trunk's mass and centre of mass vary (theirs: every body's, the
    others by 2 % and 5 mm).
  - Foot friction 0.3-1.5 (theirs adds a 0.3-1.0 map of the ground).
With ``plus`` (task Booster-K1-BWalk-Plus):
  - joint friction per joint from our gantry fit (env_cfg.JOINT_FRICTION)
    instead of 0-2 N m on every leg joint.
Not in yet: rough ground, turf, the motors' torque-speed curve.
"""

from __future__ import annotations

import math

import torch
from bhuman_k1 import STAND_POSE
from k1_contract import DECIMATION, JOINTS, POLICY_DT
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
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from k1_mjlab.bkick import collision_count
from k1_mjlab.bkick_cfg import INIT_HEIGHT, bhuman_gains
from k1_mjlab.bwalk import (
    DONES,
    TRUNK_COM,
    TRUNK_MASS_SCALE,
    BWalkActionCfg,
    BWalkCommandCfg,
    bwalk_actor_obs,
    bwalk_critic_obs,
    bwalk_done,
    bwalk_reward,
)
from k1_mjlab.env_cfg import body_ground_contact_sensor
from k1_mjlab.robot import FOOT_GEOMS, TRUNK, k1_robot_cfg
from k1_mjlab.rough import rough_terrain_cfg

# K1.yaml rewards.scales (both frameworks multiply by the step time).
REWARD_WEIGHTS = {
    "terminate": -100.0, "tracking_lin_vel_x": 0.75, "tracking_lin_vel_y": 0.75, "tracking_ang_vel": 0.375,
    "base_height": -40.0, "orientation": -5.0, "torques": -2e-4, "torque_tiredness": -1e-2, "power": -2e-3,
    "lin_vel_z": -2.0, "ang_vel_xy": -0.2, "dof_vel": -1e-4, "dof_acc": -1e-7, "root_acc": -1e-4,
    "action_rate": -1.0, "dof_pos_limits": -1.0, "actions_in_range": -1.0, "action_pos_limits": -1.0,
    "torque_limits": -0.01, "feet_slip": -0.1, "feet_yaw_diff": -1.0, "feet_yaw_mean": -1.0,
    "feet_roll": -0.1, "feet_distance": -1.0, "feet_swing": 3.0, "ground_pressure": -0.1,
    "gait_phase_factor": -0.1, "hip_roll": -1.0, "feet_height": -0.25,
}
COLLISION_WEIGHT = -2.0

JOINT_FRICTION = (0.0, 2.0)  # N m
FOOT_FRICTION = (0.3, 1.5)
GAIN_SCALE = (0.8, 1.2)
ENCODER_BIAS_PITCH = (-0.087, 0.087)  # rad; theirs N(0, 0.05)
ENCODER_BIAS_OTHER = (-0.043, 0.043)  # theirs N(0, 0.025)
DELAY_STEPS = (4, 6)  # physics steps of 2 ms
# Uniform ranges with the standard deviations of their Gaussians: 0.3 and 0.1
# m/s, 1 rad/s; joints 0.1 rad.
RESET_VELOCITY = {"x": (-0.52, 0.52), "y": (-0.52, 0.52), "z": (-0.17, 0.17),
                  "roll": (-1.73, 1.73), "pitch": (-1.73, 1.73), "yaw": (-1.73, 1.73)}
RESET_JOINTS = (-0.17, 0.17)
# The foot contacts' time constant on rough ground when the foot has contact
# priority (dr): the mean of the foot's 0.001 and the ground's 0.02, which is
# what a contact without priority gets. With the foot's own 0.001 a robot
# standing on the height field is thrown up (trunk to 0.7-0.9 m within 0.1 s).
ROUGH_FOOT_SOLREF = 0.0105
FOOTPRINT = 0.2  # m around the trunk: the feet at any yaw
FOOTPRINT_POINTS = [(FOOTPRINT * i / 2, FOOTPRINT * j / 2) for i in range(-2, 3) for j in range(-2, 3)]
LEGS = r".*_(hip|knee|ankle)_.*"
PITCH = r".*_(hip_pitch|knee_pitch|ankle_pitch)_joint"
NOT_PITCH = r".*_(hip_roll|hip_yaw|ankle_roll)_joint"


def bwalk_robot_cfg(dr: bool = False, rough: bool = False) -> EntityCfg:
    """rough with dr: the foot contacts get ROUGH_FOOT_SOLREF."""
    init = EntityCfg.InitialStateCfg(
        pos=(0.0, 0.0, INIT_HEIGHT),
        joint_pos={name: float(q) for name, q in zip(JOINTS, STAND_POSE)},
        joint_vel={".*": 0.0},
    )
    return k1_robot_cfg(delay_steps=DELAY_STEPS if dr else (0, 0), foot_priority=dr,
                        gains=bhuman_gains(), init_state=init,
                        foot_solref=ROUGH_FOOT_SOLREF if dr and rough else None)


def add_bwalk_dr(cfg: ManagerBasedRlEnvCfg, measured_friction: bool = False) -> None:
    """measured_friction: per-joint ranges around our gantry fit
    (env_cfg.JOINT_FRICTION) instead of their 0-2 N m on every leg joint."""
    from k1_mjlab.env_cfg import JOINT_FRICTION as MEASURED

    def robot(**kw):
        return SceneEntityCfg("robot", **kw)

    friction = MEASURED if measured_friction else {LEGS: JOINT_FRICTION}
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
            "asset_cfg": robot(body_names=(TRUNK,)), "operation": "add",
            "ranges": dict(enumerate(TRUNK_COM))}),
        "encoder_bias_pitch": EventTermCfg(mode="reset", func=dr.encoder_bias, params={
            "asset_cfg": robot(joint_names=(PITCH,)), "bias_range": ENCODER_BIAS_PITCH}),
        "encoder_bias_other": EventTermCfg(mode="reset", func=dr.encoder_bias, params={
            "asset_cfg": robot(joint_names=(NOT_PITCH,)), "bias_range": ENCODER_BIAS_OTHER}),
    })


def reset_base(env, env_ids, pose_range: dict, velocity_range: dict) -> None:
    """mjlab's reset_root_state_uniform, then up or down by the highest ground
    within FOOTPRINT of the trunk (rough ground; nothing on the plane), so
    that no foot starts inside a bump: the simulator throws such a robot up.
    (Theirs uses the height under the trunk.)"""
    envs_mdp.reset_root_state_uniform(env, env_ids, pose_range=pose_range, velocity_range=velocity_range)
    term = env.command_manager.get_term("walk")
    if term.ground.flat:
        return
    robot = env.scene["robot"]
    adr = robot.data.indexing.free_joint_q_adr
    xy = robot.data.data.qpos[env_ids][:, adr[:2]]
    around = xy.unsqueeze(1) + torch.tensor(FOOTPRINT_POINTS, device=xy.device)
    robot.data.data.qpos[env_ids, adr[2]] += term.ground(around).amax(dim=1) - env.scene.env_origins[env_ids, 2]


def make_bwalk_env_cfg(play: bool = False, dr: bool = True, noise: bool = True, plus: bool = False,
                       swing_scaling: bool = True, rough: bool = False) -> ManagerBasedRlEnvCfg:
    """play: one env, no randomization, noise or pushes. plus: our measured
    joint friction (module docstring). rough: their rough ground (rough.py). swing_scaling: the second phase of
    their training (bwalk.BWalkCommandCfg), for training on from their walk;
    False: the first phase, for a walk from scratch."""
    if play:
        dr = noise = False
    cfg = make_velocity_env_cfg()
    cfg.scene.num_envs = 1 if play else 4096
    cfg.scene.env_spacing = 6.0
    cfg.scene.entities = {"robot": bwalk_robot_cfg(dr, rough)}
    cfg.scene.terrain.terrain_type = "generator" if rough else "plane"
    cfg.scene.terrain.terrain_generator = rough_terrain_cfg() if rough else None
    cfg.scene.terrain.max_init_terrain_level = None
    cfg.scene.sensors = (body_ground_contact_sensor(),)
    cfg.sim.mujoco.timestep = POLICY_DT / DECIMATION
    cfg.decimation = DECIMATION
    cfg.sim.njmax = 300
    cfg.sim.nconmax = None
    cfg.episode_length_s = 30.0

    cfg.actions = {"joint_pos": BWalkActionCfg(entity_name="robot")}
    cfg.commands = {"walk": BWalkCommandCfg(noise=noise, pushes=dr, swing_scaling=swing_scaling, rough=rough)}
    cfg.observations = {
        "actor": ObservationGroupCfg(terms={"bhuman": ObservationTermCfg(func=bwalk_actor_obs)},
                                     concatenate_terms=True, enable_corruption=False),
        "critic": ObservationGroupCfg(terms={"bhuman": ObservationTermCfg(func=bwalk_actor_obs),
                                             "privileged": ObservationTermCfg(func=bwalk_critic_obs)},
                                      concatenate_terms=True, enable_corruption=False),
    }
    cfg.rewards = {name: RewardTermCfg(func=bwalk_reward, weight=w, params={"name": name})
                   for name, w in REWARD_WEIGHTS.items()}
    cfg.rewards["collision"] = RewardTermCfg(func=collision_count, weight=COLLISION_WEIGHT,
                                             params={"sensor_names": ("body_ground_contact",)})
    cfg.terminations = {name: TerminationTermCfg(func=bwalk_done, params={"name": name}) for name in DONES}
    cfg.terminations["time_out"] = TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
    cfg.curriculum = {}
    cfg.metrics = {}

    cfg.events = {
        "reset_base": EventTermCfg(func=reset_base, mode="reset", params={
            "pose_range": {"x": (-1.0, 1.0), "y": (-1.0, 1.0), "yaw": (-math.pi, math.pi)},
            "velocity_range": RESET_VELOCITY if noise else {}}),
        "reset_robot_joints": EventTermCfg(func=envs_mdp.reset_joints_by_offset, mode="reset", params={
            "position_range": RESET_JOINTS if noise else (0.0, 0.0), "velocity_range": (0.0, 0.0),
            "asset_cfg": SceneEntityCfg("robot", joint_names=(LEGS,))}),
    }
    if dr:
        add_bwalk_dr(cfg, measured_friction=plus)
    cfg.viewer.body_name = TRUNK
    if play:
        cfg.episode_length_s = int(1e9)
    return cfg


def make_bwalk_rl_cfg(experiment: str = "k1_bwalk") -> RslRlOnPolicyRunnerCfg:
    """Their PPO on rsl_rl as for the kick (bkick_cfg.make_bkick_rl_cfg), with
    their walk networks, the walk's entropy band and their symmetry
    (bwalk_train.BWalkPPO). The KL target is the one they end training with
    (0.003): the run starts from a trained walk."""
    return RslRlOnPolicyRunnerCfg(
        actor=RslRlModelCfg(hidden_dims=(256, 128, 128), activation="elu", obs_normalization=False,
                            distribution_cfg={"class_name": "GaussianDistribution",
                                              "init_std": math.exp(-2.0), "std_type": "log"}),
        critic=RslRlModelCfg(hidden_dims=(256, 256, 128), activation="elu", obs_normalization=False),
        algorithm=RslRlPpoAlgorithmCfg(
            class_name="k1_mjlab.bwalk_train:BWalkPPO",
            learning_rate=1.0e-4,
            schedule="adaptive",
            desired_kl=0.003,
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
        experiment_name=experiment,
        logger="tensorboard",
        num_steps_per_env=24,
        max_iterations=3000,
        save_interval=100,
    )
