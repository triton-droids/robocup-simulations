"""The Booster K1 as an mjlab entity, set up exactly as k1_walk.pt expects.

What changes from Booster's XML (assets/K1/K1_22dof.xml), and why:

- The ground plane and the two lights are deleted: mjlab's scene brings its own
  terrain and lights, and a second floor would double every foot contact.
- The 22 ``<motor>`` actuators are deleted and replaced by mjlab IdealPd
  actuators. These compute ``clip(kp * (target - q) - kd * qd, limit)`` in torch
  every 2 ms physics step, the same law and the same numbers Booster's MuJoCo
  runner uses (k1_contract.py). A MuJoCo position actuator would not match: its
  damping is integrated implicitly, a slightly different controller.
- The four ankle joints get their own actuator (``ankle_actuator.py``): the same PD,
  then the torque the real ankle's two drive motors can give through their rods, at
  80 % of their peak (``k1_ankle.py``). The serial model alone would let each ankle axis
  use 38.3 N·m whatever the other does; the real linkage shares two motors.
- Two sites, ``left_foot`` and ``right_foot``, are added at the centre of each
  sole. mjlab's foot clearance and foot slip rewards measure them.
- The two foot collision boxes are named ``left_foot_box`` and ``right_foot_box``.
  With ``foot_priority`` (env_cfg ``robot_dr``, which randomizes their friction)
  they also get contact priority 1, so a foot contact takes the foot's friction
  instead of the larger of the two geoms' (MuJoCo's rule for equal priority, under
  which the floor's 1.0 would always win). Priority also hands the foot the
  contact's condim and solver parameters, a foot-ball contact included, so it is
  off by default and every other task's physics is unchanged.

The inertias, joint limits, armature and collision geoms are untouched.
"""

from __future__ import annotations

import functools

import mujoco
from k1_contract import DEFAULT_POS, EFFORT_LIMIT, JOINTS, KD, KP, MJCF
from mjlab.actuator import IdealPdActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

from k1_mjlab.ankle_actuator import ANKLE_JOINTS, AnkleLinkageActuatorCfg

FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_SITES = ("left_foot", "right_foot")
FOOT_GEOMS = ("left_foot_box", "right_foot_box")
# Sole centre in the ankle-roll link frame: the foot box is centred at
# (0.026, 0, -0.02) with half height 0.018.
SOLE_POS = (0.026, 0.0, -0.038)
TRUNK = "trunk"

# Trunk height with the default pose and both soles on the ground (measured
# with mj_forward), plus 1 cm so the robot starts just above the floor.
STANDING_HEIGHT = 0.547
INIT_HEIGHT = STANDING_HEIGHT + 0.01


def get_spec(foot_priority: bool = False, foot_solref: float | None = None) -> mujoco.MjSpec:
    """foot_solref: the time constant (s) of the foot boxes' contacts instead of
    the XML's 0.001. With foot_priority the foot's value is the contact's, and
    on a height field that stiff contact throws the robot up (rough.py)."""
    spec = mujoco.MjSpec.from_file(str(MJCF))
    for geom in list(spec.geoms):
        if geom.name == "ground":
            spec.delete(geom)
    for light in list(spec.lights):
        spec.delete(light)
    for texture in list(spec.textures):  # skybox and floor checker
        spec.delete(texture)
    for material in list(spec.materials):  # floor material
        spec.delete(material)
    for actuator in list(spec.actuators):
        spec.delete(actuator)
    for body_name, site_name, geom_name in zip(FOOT_BODIES, FOOT_SITES, FOOT_GEOMS):
        body = spec.body(body_name)
        body.add_site(name=site_name, pos=SOLE_POS, size=[0.01] * 3)
        boxes = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX and g.contype]
        assert len(boxes) == 1, f"{body_name}: expected one collision box, found {len(boxes)}"
        boxes[0].name = geom_name
        if foot_priority:
            boxes[0].priority = 1
        if foot_solref is not None:
            boxes[0].solref[0] = foot_solref
    return spec


def _actuator_groups(ankle_linkage: bool = True, delay_steps: tuple[int, int] = (0, 0),
                     gains: tuple | None = None) -> tuple:
    """One IdealPd group per distinct (kp, kd, limit), naming its joints exactly, and
    the ankles' linkage actuator.

    delay_steps: (min, max) physics steps (2 ms each) every motor command waits,
    drawn per env (mjlab's actuator delay): the latency between the policy and the
    motors. (0, 0) is none.

    gains: (kp, kd, torque limit), each per joint in JOINTS order; default
    Booster's walk (k1_contract).

    mjlab gives each actuator group a single gain set, so joints that share
    gains are grouped. Names are matched as full regexes; K1 joint names contain
    no regex characters, so each name matches only itself. With ``ankle_linkage``
    False the ankles are plain IdealPd joints (the serial model).
    """
    groups: dict[tuple[float, float, float], list[str]] = {}
    ankles = {}
    for name, kp, kd, limit in zip(JOINTS, *(gains or (KP, KD, EFFORT_LIMIT))):
        if ankle_linkage and name in ANKLE_JOINTS:
            ankles[name] = (float(kp), float(kd), float(limit))
            continue
        groups.setdefault((float(kp), float(kd), float(limit)), []).append(name)
    pd = tuple(
        IdealPdActuatorCfg(
            target_names_expr=tuple(names),
            stiffness=kp,
            damping=kd,
            effort_limit=limit,
            delay_min_lag=delay_steps[0],
            delay_max_lag=delay_steps[1],
        )
        for (kp, kd, limit), names in groups.items()
    )
    if not ankles:
        return pd
    return pd + (AnkleLinkageActuatorCfg(target_names_expr=ANKLE_JOINTS, gains=ankles,
                                         delay_min_lag=delay_steps[0],
                                         delay_max_lag=delay_steps[1]),)


ACTUATORS = _actuator_groups()

INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, INIT_HEIGHT),
    joint_pos={name: float(q) for name, q in zip(JOINTS, DEFAULT_POS)},
    joint_vel={".*": 0.0},
)


def k1_robot_cfg(ankle_linkage: bool = True, delay_steps: tuple[int, int] = (0, 0),
                 foot_priority: bool = False, gains: tuple | None = None,
                 init_state: EntityCfg.InitialStateCfg | None = None,
                 foot_solref: float | None = None) -> EntityCfg:
    """delay_steps, gains: _actuator_groups'. foot_priority, foot_solref: get_spec's.
    init_state: default Booster's walk pose (INIT_STATE)."""
    actuators = (ACTUATORS if ankle_linkage and delay_steps == (0, 0) and gains is None
                 else _actuator_groups(ankle_linkage, delay_steps, gains))
    return EntityCfg(
        spec_fn=(functools.partial(get_spec, foot_priority, foot_solref)
                 if foot_priority or foot_solref is not None else get_spec),
        init_state=init_state or INIT_STATE,
        articulation=EntityArticulationInfoCfg(actuators=actuators),
    )
