"""Isaac Sim 3v3 K1 soccer (overnight sprint 2026-12-29, priority 2).

Port of booster/sim3v3 (MuJoCo) to Isaac Lab: 6 K1 articulations in one
env on the fidelity field (k1_scene._add_field), team tint (blue/red),
same strategies/roles/referee/metrics as game.py, privileged perception.
Kick = gated aim policy with early walk handoff (batch5 2026-12-29:
kp=1.0 + handoff 65-70 upright at aim -15/0, ball 3.15-3.36 m/s;
aim +15 still falls). Measured aim bias in Isaac is ~+21 deg (actual
ball direction = aim + 21 at aim -15/0/+15), so the strategy faces
aim_bias_deg left of the desired kick direction and feeds aim ~0;
aim_bias_deg=0 disables the compensation for A/B.

Optional ego RGB/depth + lidar raycasters on t0_chaser (priorities
3/4 integration): artifacts ego_rgb.mp4 / ego_depth.mp4 /
lidar_clouds.npz + stats, same conventions as k1_camera/k1_lidar.

2026-12-29 17:35 check: support_meet_ball A/B (lateral
0.10 + along window + scaled bias kept): seed5 63572ff7
FAILED check (8 kicks < 9) but 1-0, 8k/6p/10f/6 OOB
(4 sideline)/4 stall, ball 76.1 m, support kicks 2+0,
goal at t=115 by contact push (no kick near); seed7
ego+lidar 5f496b5d PASSED 0-0, 11k/5p/12f/10 OOB
(9 sideline)/3 stall, ball 102.0 m, support 0+0, ego
max orange 588 px, lidar hit_frac 0.375 max ball hits
115. Vs lateral-0.10 controls 923f7a1f/e198a3c5: seed5
OOB 8->6 + goal but volume 11->8k; seed7 OOB 6->10,
falls 6->12 (t0_goalie 0->5), support still 0. Meet-ball
as-is NOT adopted: roaming intercept likely pulls support
into traffic / out of lane. Next single-var: constrained
meet-ball, intercept only within support_meet_radius_m
1.2 m of support (default 99 = old meet behavior), same
seeds/config.

2026-12-29 16:35 check: lateral gate 0.08->0.10 (along
window + scaled bias kept): seed5 923f7a1f PASSED 0-0,
11k/5p/9f/8 OOB (7 sideline)/5 stall, ball 87.5 m,
pass strike err median -6.6 deg struck, support 1+1;
seed7 ego+lidar e198a3c5 PASSED 0-0, 11k/5p/6f/6 OOB
(5 sideline)/5 stall, ball 72.7 m, clean pass strike
err -3.8/-13.7/-8.6 deg (2 contaminated deflections),
support 1+1, ego max orange 681 px, lidar hit_frac
0.375 max ball hits 42. Kicks recovered seed5 7->11,
seed7 ball 51.6->72.7 m, pass direction stays centered,
but OOB did not fall (8 / 3->6) and support collection
collapsed vs fe01ed7f: pass disp ~1.0 m vs support_dist
1.4-1.7 m, ball rolls to sideline. Adopt lateral 0.10
as candidate; next single-var support_meet_ball
(default False): non-attacker intercepts predicted ball
pos when in possession and ball at pass speed
0.4-2.5 m/s, same seeds/config.

2026-12-29 15:35 check: anisotropic gate A/B (along
[-0.10,+0.02], |lateral|<0.08, scaled bias kept): seed5
b0df830a FAILED check (7 kicks < 9) 0-0, 7k/4p/6f/8 OOB/
6 stall, ball 91.9 m, 0 whiffs, pass strike err median
-4.0 deg (vs -14.8 control 6542f872), support 0 kicks;
seed7 ego+lidar fe01ed7f PASSED 0-0, 11k/6p/5f/3 OOB/
8 stall, ball 51.6 m, 5/11 whiffs, pass strike err
median -4.4 deg of struck (vs -25.8 control 15f9e606),
support kicks 1+3, ego max orange 569 px, lidar
hit_frac 0.375 max ball hits 37. Direction fix is real
(lateral error was driving pass direction) and falls
dropped both seeds, but lateral 0.08 costs volume:
seed5 long lineup waits push ball OOB without a kick
(OOB t=65/100/113), seed7 whiffs are mostly contested
ball, not gate geometry. Next single-var: lateral
0.08 -> 0.10, along window kept, same seeds/config
(923f7a1f seed5 sensors off, e198a3c5 seed7 ego+lidar).

2026-12-29 14:35 check: aim_bias_scale_power A/B (intermediate
gate 0.14/0.20, pass0.45, lockout2.5): seed5 6542f872 0-0
10k/3p/14f/9 OOB ball103.1 m, 0 whiffs, max-speed median
1.89 m/s; seed7 ego+lidar 15f9e606 0-0 10k/5p/8f/6 OOB
ball64.8 m, ego max orange 1423 px, lidar hit_frac 0.375
max ball hits 139. Scaled bias did NOT center pass strike
err (median -14.8 / -25.8 deg vs controls -22.5 / -1.0 with
outliers) and kick volume fell 14->10 / 17->10, support
still 0 kicks. Lineup-vector analysis: almost all kicks
trigger at the 0.14 gate boundary on entry; strong strikes
have along-face error -0.09..-0.05 m, whiffs along < -0.10
(ball_rel x > 0.36) or along > +0.04 (ball too close, weak
0.5-0.9 m/s). Lateral error drives direction: passes at
lateral +0.12 m strike -15..-29 deg, shots at lateral
-0.11 m strike +6..+9 deg. Added anisotropic gate params
(lineup_along_lo/hi_m, lineup_lateral_gate_m; wide defaults
= old behavior, stall relax expands all bounds) to require
along in [-0.10, +0.02] and |lateral| < 0.08 in the A/B vs
6542f872/15f9e606 same seeds, scaled bias kept.

2026-12-29 13:35 check: intermediate gate (0.14/0.20) + pass0.45:
seed5 42035aa5 0-1 14k/7p/9f/6 OOB ball88.7 m; seed7 ego+lidar
a69cec28 0-0 17k/9p/12f/7 OOB ball78.0 m, ego max orange 607 px,
lidar hit_frac 0.375 max ball hits 69. Volume recovered vs tight
gate (8-9k) but ~1/3 of kicks whiff/weak (max_speed median
0.88 m/s both; whiffs cluster at lineup_err 0.11-0.15 gate
boundary). Signed strike err is power-dependent across recent
runs: median -15.7 deg at pass power 0.45, -9.5 at 0.6, -5.3 at
shot 0.85 (aim_bias 21 fixed) -- actual bias ~21*power, i.e.
scaling the action down also scales the leftward bias down.
Added aim_bias_scale_power (default False = old behavior):
effective bias = aim_bias_deg * kick_power. Plus lineup vector
(along/lateral in face frame), ball-in-robot-frame, support
distance instrumentation. A/B vs 42035aa5/a69cec28 same seeds.

2026-12-29 10:35 check: lockout A/B seed5 softer power:
lockout1.0 8e172fe0 0-0 19k/4p/13f/7 OOB, 9/19 contaminated,
strike-err median 28.6 deg; lockout2.5 fcb7ebff 0-0 14k/3p/
12f/8 OOB, 4/14 contaminated, strike-err median 16.7 deg.
Lockout cleans contamination/strike direction but costs kick
volume and does not cut OOB. Strike instrumentation flaw:
strike_deg was direction at max ball speed in the 2.8 s window
(rebounds off opponents counted); now first speed>1 m/s
direction, max kept separately. Kick gate parameterized
(lineup_gate_m/heading_gate_rad) for tight-gate A/B; signed
heading err + aim recorded.

2026-12-29 09:35 check: power A/B seed5 aim21 ego/lidar off,
goalie1.4/boost0/lockout1.0: shot/pass 1.0/0.7 cace8241 0-0
18k/4p/14f/12 OOB ball130.6 m vs 0.85/0.6 19da861c 0-0 19k/4p/
13f/7 OOB ball98.5 m -- softer power cuts OOB, kicks/falls
unchanged, adopt 0.85/0.6 as candidate. Kick dir err median
~66 deg both, but +2.8 s displacement window is contaminated:
kick strike is ~2.0 s after request (0.8 settle + 61 frames)
while lockout is only 1.0 s, so opponents request/settle into
the ball mid-kick. Added strike instrumentation (max ball
speed + direction in window, lineup/heading err at request,
contamination flag) and A/B kick_lockout_s 1.0 vs 2.5 at
softer power.

2026-12-29 07:35 check: aim_bias A/B seed5 (ego+lidar) aim21
1f54da77 0-0 15k/4p/25f/8 OOB vs aim0 b8433a36 1-0 21k/6p/22f/
10 OOB -- aim0 did not cut OOB, falls spiked vs pre-lockout runs
(8-13/180 s). Defaults reverted to MuJoCo parity goalie_clear_r
1.4 / kickoff_boost_s 0 (lockout 1.0 kept); shot_power/pass_power
params + per-kick outcome instrumentation (want vs actual ball
displacement direction at request+2.8 s) added for the power A/B.

    antioch scenario run k1_3v3 --set duration=180 --set seed=0
"""
from __future__ import annotations
import math, os, sys
import antioch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

FIELD_X, FIELD_Y, GOAL_HALF = 4.5, 3.0, 0.8
BALL_R, BALL_M = 0.095, 0.3
STRATEGIES = {  # identical to sim3v3/game.py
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
ROLES = ["chaser", "support", "goalie"]
HOMES = {"chaser": (-0.8, 0.0), "support": (-2.2, 1.4), "goalie": (-4.0, 0.0)}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def build_3v3(homes, ego=False, lidar=False, physics_dt=0.002):
    """homes: list of (name, x, y, yaw). Returns sim, scene, [robots]."""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg as ActuatorCfg
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import configclass
    from isaacsim.core.utils.viewports import set_camera_view
    from k1_contract import JOINTS, DEFAULT_POS, KP, KD, EFFORT_LIMIT
    from k1_scene import _add_field, _add_ball_mesh

    ARMATURE = [0.002, 0.002] + [0.001] * 8 + \
        [0.0478125, 0.0339552, 0.0282528, 0.095625, 0.0565, 0.0565] * 2

    def robot_cfg(name, x, y, yaw):
        actuators = {
            n: ActuatorCfg(joint_names_expr=[n], stiffness=float(kp),
                           damping=float(kd), effort_limit_sim=float(eff),
                           armature=float(arm))
            for n, kp, kd, eff, arm in zip(JOINTS, KP, KD, EFFORT_LIMIT,
                                           ARMATURE)}
        return ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/" + name,
            spawn=sim_utils.MjcfFileCfg(
                asset_path=os.path.join(ROOT, "assets/K1/K1_22dof.xml"),
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, max_depenetration_velocity=1.0),
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(float(x), float(y), -0.38),  # trunk z ~0.62 (MJCF +1.0)
                rot=(0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)),  # xyzw in this build (smoke b0358aff: wxyz flipped team 0 upside down)
                joint_pos={n: float(p)
                           for n, p in zip(JOINTS, DEFAULT_POS)}),
            actuators=actuators)

    cfgs = {name: robot_cfg(name, x, y, yaw) for name, x, y, yaw in homes}
    ground_cfg = AssetBaseCfg(
        prim_path="/World/Ground",
        spawn=sim_utils.GroundPlaneCfg(
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=1.0, dynamic_friction=1.0)))
    dome_cfg = AssetBaseCfg(prim_path="/World/Dome",
                            spawn=sim_utils.DomeLightCfg(intensity=300.0))
    ball_cfg = RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/Ball",
        spawn=sim_utils.SphereCfg(
            radius=BALL_R,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=5.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=BALL_M),
            collision_props=sim_utils.CollisionPropertiesCfg(
                collision_enabled=True),  # omitted in smoke b0358aff: ball fell through ground
            physics_material=sim_utils.RigidBodyMaterialCfg(
                static_friction=0.8, dynamic_friction=0.8, restitution=0.4),
            visual_material=sim_utils.PreviewSurfaceCfg(
                diffuse_color=(1.0, 0.55, 0.1))),
        init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, BALL_R)))
    ego_cfg = lidar_cfg = lidar_ball_cfg = None
    if ego:
        from isaaclab.sensors import TiledCameraCfg
        ego_cfg = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/t0_chaser/Geometry/trunk/"
                      "aahead_yaw_link/aahead_pitch_link/"
                      "head_realsense_rgb_link/ego_camera",
            offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.12),
                                            rot=(0.0, 0.0, 1.0, 0.0),
                                            convention="ros"),
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955, clipping_range=(0.05, 30.0)),
            width=320, height=240, update_period=0.0)
    if lidar:
        from isaaclab.sensors import RayCasterCfg, patterns
        pat = patterns.LidarPatternCfg(
            channels=32, vertical_fov_range=[-30.0, 10.0],
            horizontal_fov_range=[-180.0, 180.0], horizontal_res=2.0)
        lidar_cfg = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/t0_chaser/Geometry/trunk",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.35)),
            ray_alignment="yaw", pattern_cfg=pat,
            mesh_prim_paths=["/World/Ground"],
            debug_vis=False, update_period=0.0)
        lidar_ball_cfg = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/t0_chaser/Geometry/trunk",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.35)),
            ray_alignment="yaw", pattern_cfg=pat,
            mesh_prim_paths=["/World/BallMesh"],
            debug_vis=False, update_period=0.0)

    base = {"ground": ground_cfg, "dome": dome_cfg, "ball_obj": ball_cfg}
    base.update(cfgs)
    if ego:
        base["ego_camera"] = ego_cfg
    if lidar:
        base["lidar"] = lidar_cfg
        base["lidar_ball"] = lidar_ball_cfg
    SceneCfg = configclass(type("SceneCfg", (InteractiveSceneCfg,), base))

    if lidar:
        _add_ball_mesh((0.0, 0.0, BALL_R, BALL_M))
    sim = SimulationContext(SimulationCfg(dt=physics_dt, render_interval=10))
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=12.0))
    _add_field()
    _tint_teams()
    sim.reset()
    set_camera_view(eye=[0.0, -10.5, 7.5], target=[0.0, 0.0, 0.2],
                    camera_prim_path="/OmniverseKit_Persp")
    return sim, scene, [scene[name] for name, *_ in homes]


def _tint_teams():
    """Blue team 0 / red team 1 (MuJoCo sim3v3 tint): bind a flat
    PreviewSurface material to every mesh under each robot."""
    import omni.usd
    from pxr import Gf, Sdf, UsdShade
    stage = omni.usd.get_context().get_stage()
    mats = {}
    for team, color in ((0, (0.10, 0.30, 1.0)), (1, (1.0, 0.15, 0.10))):
        mat = UsdShade.Material.Define(stage, f"/World/Team{team}Mat")
        shader = UsdShade.Shader.Define(stage, f"/World/Team{team}Mat/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor",
                           Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness",
                           Sdf.ValueTypeNames.Float).Set(0.6)
        mat.CreateSurfaceOutput().ConnectToSource(
            shader.ConnectableAPI(), "surface")
        mats[team] = mat
    # Smoke b0358aff bound 0 meshes (MJCF import prim types/paths are
    # not plain Mesh under the robot name): bind at each robot root
    # (material binding inherits to descendants) and log what is there.
    counts = {0: 0, 1: 0}
    sample = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        if "t0_chaser" in path and len(sample) < 15:
            sample.append(f"{path} [{prim.GetTypeName()}]")
        for team in (0, 1):
            for role in ROLES:
                if path.endswith(f"/t{team}_{role}"):
                    try:
                        UsdShade.MaterialBindingAPI(prim).Bind(mats[team])
                        counts[team] += 1
                    except Exception as e:
                        print("tint bind failed", path, e, flush=True)
    print("team tint roots bound:", counts, "sample:", sample, flush=True)


class Player:
    """One K1: walk policy + gated kick (handoff) + strategy state."""

    def __init__(self, name, team, role, home, art, shared):
        import numpy as np
        from k1_contract import JOINTS, DEFAULT_POS
        self.name, self.team, self.role, self.home = name, team, role, home
        self.art = art
        self.shared = shared
        self.idx = [art.joint_names.index(n) for n in JOINTS]
        self.trunk_i = art.body_names.index("trunk")
        self.feet_i = [art.body_names.index(b) for b in
                       ("left_ankle_roll_link", "right_ankle_roll_link")]
        self.history = None
        self.last_action = np.zeros(20, dtype=np.float32)
        self.filtered = DEFAULT_POS.copy()
        self.phase, self.phase_steps, self.resteps = "walk", 0, 0
        self.clip_t, self.align_quat = 0, None
        self.aim_rad, self.kick_power = 0.0, 1.0
        self.kicks = self.passes = self.falls = self.resets = 0
        self.fallen_since, self.upright_steps = None, 0
        self.last_fall_t = -1e9
        self.pos = np.array(home[:2], dtype=float)
        self.yaw, self.gz = home[2], -1.0
        # B-Human get-up / BKick dribble skills (k1_skills.py), off
        # unless use_getup/use_dribble; skill None = walk/gated kick.
        self.skill = None            # None | "getup" | "ball"
        self.ball_skill = None       # "dribble" | "kick" (BKick)
        self.ball_want, self.ball_kind = 0.0, "shot"
        self.bkick_want_latch = None  # redirected timeout pass dir
        self.ball_since, self.bkick_at = 0.0, None
        self.blend_left, self.blend_in = 0, True
        self.getup = None
        self.ball_skills = None
        self.getup_attempts = self.getup_success = 0
        self.getup_time_total = 0.0
        self.dribble_touches = self.bkicks = 0
        self._gains_key = None

    @property
    def busy(self):
        return self.phase != "walk"

    def refresh(self):
        import numpy as np
        q = self.art.data.root_quat_w[0].cpu().numpy().astype(np.float32)
        quat = np.array([q[3], q[0], q[1], q[2]], dtype=np.float32)  # xyzw->wxyz
        self.quat = quat
        w, x, y, z = quat
        self.gravity = np.array([2 * (x * z - w * y), 2 * (y * z + w * x),
                                 1 - 2 * (x * x + y * y)],
                                dtype=np.float32) * -1.0
        self.gz = float(self.gravity[2])
        self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        self.trunk = self.art.data.body_pos_w[0, self.trunk_i].cpu().numpy()
        self.pos = self.trunk[:2].astype(float)
        return quat

    def request_kick(self):
        if not self.busy:
            self.phase, self.phase_steps, self.resteps = "settle", 40, 0

    # --- skill switching (get-up / BKick dribble) ---
    def _feet(self):
        lp = self.art.data.body_pos_w[0, self.feet_i[0]].cpu().numpy()
        rp = self.art.data.body_pos_w[0, self.feet_i[1]].cpu().numpy()
        return lp, rp

    def start_getup(self):
        from k1_skills import SlowGetUp
        if self.getup is None:
            self.getup = SlowGetUp(net=self.shared.get("getup_net"))
        self.getup.reset()
        self.skill, self.phase, self.clip_t = "getup", "walk", 0
        self.getup_attempts += 1

    def start_ball(self, skill, time_s):
        from k1_skills import BallSkills, BLEND_S
        if self.ball_skills is None:
            self.ball_skills = BallSkills(
                nets=self.shared.get("bkick_nets"),
                kick_range_m=self.shared.get("bkick_range_m", 20.0))
        q = self.art.data.joint_pos[0, self.idx].cpu().numpy()
        lp, rp = self._feet()
        self.ball_skills.start(q, float(lp[2]), float(rp[2]))
        self.skill, self.ball_skill = "ball", skill
        self.ball_since, self.bkick_at = time_s, None
        self.bkick_want_latch = None
        self.blend_left = round(BLEND_S / 0.02)
        self.blend_in = True

    def stop_ball(self):
        from k1_skills import BLEND_S
        if self.skill == "ball":
            self.blend_left = round(BLEND_S / 0.02)
            self.blend_in = False
            self.skill = None  # blend-out handled in step_policy
            self.bkick_want_latch = None

    def _write_gains(self, kp, kd):
        """Switch implicit-actuator PD gains (B-Human vs Booster).
        Cached; logs once if the Isaac Lab build lacks the API."""
        import numpy as np
        import torch
        key = (tuple(np.round(kp, 2)), tuple(np.round(kd, 2)))
        if key == self._gains_key:
            return
        self._gains_key = key
        n = self.art.data.joint_pos.shape[1]
        kp_full = torch.zeros(1, n, dtype=torch.float32, device="cuda")
        kd_full = torch.zeros(1, n, dtype=torch.float32, device="cuda")
        kp_full[0, self.idx] = torch.from_numpy(
            np.asarray(kp, np.float32)).cuda()
        kd_full[0, self.idx] = torch.from_numpy(
            np.asarray(kd, np.float32)).cuda()
        try:
            self.art.write_joint_stiffness_to_sim(kp_full)
            self.art.write_joint_damping_to_sim(kd_full)
            if not self.shared.get("_gains_logged"):
                self.shared["_gains_logged"] = True
                got = self.art.data.joint_stiffness[0, self.idx] \
                    .cpu().numpy()
                print("gain switch ok, stiffness readback legs:",
                      np.round(got[10:16], 1).tolist(), flush=True)
        except Exception as e:
            if not self.shared.get("_gains_logged"):
                self.shared["_gains_logged"] = True
                print("GAIN SWITCH UNAVAILABLE", type(e).__name__, e,
                      flush=True)

    def _stance_err(self):
        import numpy as np
        lp = self.art.data.body_pos_w[0, self.feet_i[0]].cpu().numpy()
        rp = self.art.data.body_pos_w[0, self.feet_i[1]].cpu().numpy()
        dx = float(math.cos(self.yaw) * (lp[0] - rp[0])
                   + math.sin(self.yaw) * (lp[1] - rp[1]))
        return dx - self.shared["clip_dx"]

    def step_policy(self, command, ball_pos, ball_vel=None):
        """One 50 Hz policy step; sets joint position targets."""
        import numpy as np
        import torch
        from k1_contract import (JOINTS, DEFAULT_POS, POLICY_TO_MJ, HISTORY,
                                 ACTION_SCALE, DOF_VEL_SCALE, ACTION_FILTER,
                                 ARM_FIX_JOINT, ARM_FIX_OFFSET, CLIP)
        from k1_kick import _qmul, _qinv, _yaw_quat, _mat_cols, FUTURE, AIM_REF
        sh = self.shared
        # Fall damping (MuJoCo policy_multi placeholder recovery);
        # get-up / ball skills own the robot while active.
        if self.skill == "getup":
            lp, rp = self._feet()
            target, kp, kd = self.getup.step(
                self.gravity,
                self.art.data.root_ang_vel_b[0].cpu().numpy(),
                self.art.data.joint_pos[0, self.idx].cpu().numpy(),
                self.art.data.joint_vel[0, self.idx].cpu().numpy(),
                float(self.trunk[2]), 0.5 * (lp[:2] + rp[:2]),
                self.trunk[:2])
            self.filtered = target.copy()
            self._write_gains(kp, kd)
            self._write_target()
            return
        if self.gz > -0.85 and self.skill != "ball":
            self.phase, self.clip_t = "walk", 0
            self.last_action *= 0.8
            self.filtered += 0.2 * (DEFAULT_POS - self.filtered)
            self._write_target()
            return
        # Kick sequence state machine (settle -> gate -> restep/kick).
        cmd = command
        if self.phase == "settle":
            cmd = (0.0, 0.0, 0.0)
            if self.phase_steps > 0:
                self.phase_steps -= 1
            elif abs(self._stance_err()) > 0.07 and self.resteps < 4:
                self.resteps += 1
                self.phase, self.phase_steps = "restep", 0
            else:
                clip_yaw = _yaw_quat(sh["clip"]["body_quat_w"][0, sh["clip_root"]])
                self.align_quat = _qmul(_yaw_quat(self.quat), _qinv(clip_yaw))
                self.clip_t, self.phase = 0, "kick"
        elif self.phase == "restep":
            t = self.phase_steps * 0.02
            self.phase_steps += 1
            if t >= 2.6:
                self.phase, self.phase_steps = "settle", 0
                cmd = (0.0, 0.0, 0.0)
            else:
                cmd = (0.4 if t < 0.6 else max(0.4 * (1 - (t - 0.6)), 0.0),
                       0.0, 0.0)
        elif self.phase == "kick":
            cmd = (0.0, 0.0, 0.0)
            if self.clip_t >= sh["handoff_frame"]:
                self.phase = "walk"  # early walk handoff (batch5 winner)
        q = self.art.data.joint_pos[0, self.idx].cpu().numpy().astype(np.float32)
        qd = self.art.data.joint_vel[0, self.idx].cpu().numpy().astype(np.float32)
        ang_vel = self.art.data.root_ang_vel_b[0].cpu().numpy().astype(np.float32)
        obs = np.concatenate([ang_vel, self.gravity, list(cmd),
                              (q - DEFAULT_POS)[POLICY_TO_MJ],
                              qd[POLICY_TO_MJ] * DOF_VEL_SCALE,
                              self.last_action])
        obs = np.clip(obs, -CLIP, CLIP).astype(np.float32)
        self.history = (np.repeat(obs[None], HISTORY, axis=0)
                        if self.history is None
                        else np.vstack([self.history[1:], obs[None]]))
        hist_t = torch.from_numpy(
            self.history.reshape(-1).astype(np.float32)).cuda()
        with torch.inference_mode():
            if self.phase == "kick":
                clip, nf = sh["clip"], sh["clip_frames"]
                frames = [min(self.clip_t + k, nf - 1) for k in FUTURE]
                ref_jp = np.concatenate([
                    clip["joint_pos"][f][POLICY_TO_MJ]
                    - DEFAULT_POS[POLICY_TO_MJ] for f in frames])
                inv = _qinv(self.quat)
                ref_ori = np.concatenate([
                    _mat_cols(_qmul(inv, _qmul(
                        self.align_quat,
                        clip["body_quat_w"][f, sh["clip_root"]])))
                    for f in frames])
                ref_jv = clip["joint_vel"][frames[0]][POLICY_TO_MJ] \
                    * DOF_VEL_SCALE
                from k1_kick import _qapply
                ball_b = _qapply(inv, ball_pos - self.trunk.astype(np.float32))
                aim = np.array([self.aim_rad / AIM_REF, 0.0], dtype=np.float32)
                kick_obs = torch.from_numpy(np.concatenate(
                    [ref_jp, ref_ori, ref_jv, ball_b, aim]
                ).astype(np.float32)).cuda()
                w = sh["kick_w"]
                h = hist_t @ w["mlp.0.loco.weight"].T + w["mlp.0.loco.bias"]
                h = h + kick_obs @ w["mlp.0.kick.weight"].T \
                    + w["mlp.0.kick_bias"]
                for i in (2, 4, 6):
                    h = torch.nn.functional.elu(h) @ w[f"mlp.{i}.weight"].T \
                        + w[f"mlp.{i}.bias"]
                action = h.cpu().numpy()
                self.clip_t += 1
            else:
                action = sh["actor"](hist_t).cpu().numpy()
        action = np.clip(action, -CLIP, CLIP).astype(np.float32)
        self.last_action = action.copy()
        if self.phase == "kick" and self.kick_power < 1.0:
            action = action * self.kick_power
        action_mj = np.zeros(len(JOINTS), dtype=np.float32)
        action_mj[POLICY_TO_MJ] = action
        action_mj[ARM_FIX_JOINT] -= ARM_FIX_OFFSET
        scale = np.zeros(len(JOINTS), dtype=np.float32)
        scale[POLICY_TO_MJ] = ACTION_SCALE
        self.filtered += ACTION_FILTER * (
            DEFAULT_POS + action_mj * scale - self.filtered)
        if self.skill == "ball" or self.blend_left > 0:
            # BKick dribble/kick with Clayton's 0.2 s target/gain blend
            # against the walk controller (skill_chain.py).
            from k1_contract import KP as BOOST_KP, KD as BOOST_KD
            lp, rp = self._feet()
            feet_mid = 0.5 * (lp[:2] + rp[:2])
            c, s_ = math.cos(-self.yaw), math.sin(-self.yaw)
            rel = np.asarray(ball_pos[:2], float) - feet_mid
            ball_r = np.array([c * rel[0] - s_ * rel[1],
                               s_ * rel[0] + c * rel[1]], np.float32)
            vel = np.zeros(2) if ball_vel is None else ball_vel[:2]
            vel_r = np.array([c * vel[0] - s_ * vel[1],
                              s_ * vel[0] + c * vel[1]], np.float32)
            btarget, bkp, bkd = self.ball_skills.step(
                self.ball_skill or "dribble", self.gravity, ang_vel,
                q, qd, ball_r, vel_r, wrap(self.ball_want - self.yaw))
            if self.blend_left > 0:
                total = max(1, round(0.20 / 0.02))
                a = 1.0 - self.blend_left / (total + 1)
                if not self.blend_in:
                    a = 1.0 - a
                self.blend_left -= 1
            else:
                a = 1.0
            self.filtered = (a * btarget
                             + (1 - a) * self.filtered).astype(np.float32)
            self._write_gains(a * bkp + (1 - a) * BOOST_KP,
                              a * bkd + (1 - a) * BOOST_KD)
            if self.blend_left == 0 and not self.blend_in:
                self._write_gains(BOOST_KP, BOOST_KD)
        self._write_target()

    def _write_target(self):
        import torch
        target = torch.zeros_like(self.art.data.joint_pos)
        target[0, self.idx] = torch.from_numpy(self.filtered).cuda()
        self.art.set_joint_position_target(target)

    def reset_home(self):
        import numpy as np
        import torch
        from k1_contract import DEFAULT_POS, JOINTS
        x, y, yaw = self.home
        pose = torch.tensor([[x, y, -0.38, 0.0, 0.0,
                              math.sin(yaw / 2), math.cos(yaw / 2)]],  # xyzw
                            dtype=torch.float32, device="cuda")
        self.art.write_root_pose_to_sim(pose)
        self.art.write_root_velocity_to_sim(
            torch.zeros(1, 6, dtype=torch.float32, device="cuda"))
        try:
            jp = torch.zeros_like(self.art.data.joint_pos)
            jp[0, self.idx] = torch.from_numpy(DEFAULT_POS).cuda()
            self.art.write_joint_state_to_sim(
                jp, torch.zeros_like(self.art.data.joint_vel))
        except Exception as e:
            print("joint reset unavailable", self.name, type(e).__name__, e,
                  flush=True)
        self.history, self.phase, self.clip_t = None, "walk", 0
        self.skill, self.ball_skill, self.blend_left = None, None, 0
        from k1_contract import KP as _KP, KD as _KD
        self._write_gains(_KP, _KD)
        self.last_action = np.zeros(20, dtype=np.float32)
        self.filtered = DEFAULT_POS.copy()
        self.fallen_since, self.upright_steps = None, 0
        self.resets += 1


def goto(player, target, face_yaw, speed, avoid, forward_only=False):
    """MuJoCo game.py goto_command, on Player pos/yaw."""
    import numpy as np
    pos, yaw = player.pos, player.yaw
    delta = np.asarray(target, dtype=float) - pos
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
            return (0.0, 0.0, float(np.clip(2.0 * wrap(move_yaw - yaw),
                                            -1.2, 1.2)))
        vy_cap = 0.1 if dist < 0.6 else 0.3
        return (float(np.clip(vx, 0.0, 1.0)),
                float(np.clip(vy, -vy_cap, vy_cap)), wz)
    return (float(np.clip(vx, -0.3, 1.0)),
            float(np.clip(vy, -0.3, 0.3)), wz)


@antioch.scenario(tags=["smoke"])
def k1_3v3(run: antioch.ScenarioRun,
           duration: float = antioch.param(180.0, ge=10.0, le=900.0),
           strategy_a: str = antioch.param("passing"),
           strategy_b: str = antioch.param("pressing"),
           seed: int = antioch.param(0),
           handoff_frame: int = antioch.param(68, ge=62, le=100),
           aim_bias_deg: float = antioch.param(21.0, ge=0.0, le=40.0),
           ego: bool = antioch.param(False),
           lidar: bool = antioch.param(False),
           video: bool = antioch.param(True),
           video_every: int = antioch.param(4, ge=1, le=25),
           physics_dt: float = antioch.param(0.002, ge=0.001, le=0.01),
           goalie_clear_r: float = antioch.param(1.4, ge=0.5, le=3.0),
           kick_lockout_s: float = antioch.param(1.0, ge=0.0, le=3.0),
           kickoff_boost_s: float = antioch.param(0.0, ge=0.0, le=20.0),
           shot_power: float = antioch.param(1.0, ge=0.3, le=1.0),
           pass_power: float = antioch.param(0.7, ge=0.3, le=1.0),
           lineup_gate_m: float = antioch.param(0.18, ge=0.05, le=0.4),
           heading_gate_rad: float = antioch.param(0.28, ge=0.05,
                                                   le=0.6),
           aim_bias_scale_power: bool = antioch.param(False),
           lineup_along_lo_m: float = antioch.param(-1.0, ge=-1.0,
                                                    le=0.0),
           lineup_along_hi_m: float = antioch.param(1.0, ge=0.0,
                                                    le=1.0),
           lineup_lateral_gate_m: float = antioch.param(1.0, ge=0.03,
                                                        le=1.0),
           support_meet_ball: bool = antioch.param(False),
           support_meet_radius_m: float = antioch.param(99.0, ge=0.3,
                                                        le=99.0),
           use_getup: bool = antioch.param(False),
           use_dribble: bool = antioch.param(False),
           bkick_range_m: float = antioch.param(20.0, ge=2.0,
                                                le=30.0),
           bkick_shot_heading_max_deg: float = antioch.param(
               180.0, ge=5.0, le=180.0),
           bkick_timeout_s: float = antioch.param(
               5.0, ge=1.0, le=7.9),
           bkick_ball_dist_lo_m: float = antioch.param(
               0.0, ge=0.0, le=1.5),
           bkick_ball_dist_hi_m: float = antioch.param(
               99.0, ge=0.2, le=99.0),
           bkick_timeout_pass_dist_m: float = antioch.param(
               99.0, ge=1.0, le=99.0),
           shepherd_y_m: float = antioch.param(
               2.3, ge=0.5, le=2.9)) -> None:
    """6 K1s, scripted 3v3, referee/metrics parity with MuJoCo sim3v3."""
    import json
    import numpy as np
    import torch
    from k1_kick import load_clip

    rng = np.random.default_rng(seed)
    homes = []
    for team in (0, 1):
        for role in ROLES:
            hx, hy = HOMES[role]
            if team == 1:
                hx, hy = -hx, -hy
            yaw = 0.0 if team == 0 else math.pi
            homes.append((f"t{team}_{role}",
                          hx + rng.normal(0, 0.15), hy + rng.normal(0, 0.15),
                          yaw))
    sim, scene, arts = build_3v3(homes, ego=ego, lidar=lidar,
                                 physics_dt=physics_dt)
    ball = scene["ball_obj"]
    antioch.capture_viewport()

    clip, clip_root, offset, strike = load_clip(BALL_R)
    import torch as _t
    bn = list(_t.load(os.path.join(
        ROOT, "motions/kick_R_p000_t01_swing15.pt"),
        map_location="cpu", weights_only=True)["body_names"])
    lp = clip["body_pos_w"][0, bn.index("left_ankle_roll_link")]
    rp = clip["body_pos_w"][0, bn.index("right_ankle_roll_link")]
    cq = clip["body_quat_w"][0, clip_root]
    cyaw = math.atan2(2 * (cq[0] * cq[3] + cq[1] * cq[2]),
                      1 - 2 * (cq[2] ** 2 + cq[3] ** 2))
    clip_dx = float(math.cos(cyaw) * (lp[0] - rp[0])
                    + math.sin(cyaw) * (lp[1] - rp[1]))
    weights = torch.load(os.path.join(ROOT, "policies/k1_kick_aim.pt"),
                         map_location="cpu", weights_only=False)
    shared = {
        "use_getup": bool(use_getup), "use_dribble": bool(use_dribble),
        "bkick_range_m": float(bkick_range_m),
        "clip": clip, "clip_root": clip_root,
        "clip_frames": int(clip["joint_pos"].shape[0]),
        "clip_dx": clip_dx, "handoff_frame": int(handoff_frame),
        "actor": torch.jit.load(os.path.join(ROOT, "policies/k1_walk.pt"),
                                map_location="cuda").eval().actor,
        "kick_w": {k: v.float().cuda()
                   for k, v in weights["actor_state_dict"].items()},
    }
    if use_getup:
        from k1_skills import MlpNumpy
        shared["getup_net"] = MlpNumpy.from_npz(os.path.join(
            ROOT, "policies/bhuman/K1_getup_weights.npz"))
    if use_dribble:
        from k1_skills import MlpNumpy
        shared["bkick_nets"] = {
            "dribble": MlpNumpy.from_checkpoint(os.path.join(
                ROOT, "policies/k1_bkick_dribble_v0.pt")),
            "kick": MlpNumpy.from_checkpoint(os.path.join(
                ROOT, "policies/k1_bkick_plus_v1.pt"))}
    print(f"clip strike={strike} offset={offset.tolist()} dx={clip_dx:.3f} "
          f"handoff={handoff_frame} aim_bias={aim_bias_deg} "
          f"use_getup={use_getup} use_dribble={use_dribble}", flush=True)
    players = []
    for (name, x, y, yaw), art in zip(homes, arts):
        team = int(name[1])
        players.append(Player(name, team, name[3:], (x, y, yaw), art, shared))

    strategies = (strategy_a, strategy_b)
    score, possession, events = [0, 0], 0, []
    kick_outcomes, pending_kicks = [], []
    time_s, last_kick_t, stall_logged = 0.0, 0.0, False
    kick_lock_until, kickoff_t = 0.0, 0.0
    ball_travel, prev_ball = 0.0, np.zeros(2)
    game_rng = np.random.default_rng(seed + 1000)

    def reset_ball():
        bx, by = game_rng.normal(0, 0.2), game_rng.normal(0, 0.5)
        ball.write_root_pose_to_sim(torch.tensor(
            [[bx, by, BALL_R, 1.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32, device="cuda"))
        ball.write_root_velocity_to_sim(
            torch.zeros(1, 6, dtype=torch.float32, device="cuda"))

    def reset_kickoff():
        nonlocal last_kick_t, stall_logged, kickoff_t
        for p in players:
            if p.skill == "getup":
                # Referee reset teleports the robot home upright, so an
                # unfinished get-up here is interrupted, not failed.
                # Logging only; behavior unchanged.
                events.append({"t": round(time_s, 2),
                               "event": "getup_interrupted",
                               "robot": p.name,
                               "tries": p.getup.tries,
                               "time_s": round(p.getup.time, 2)})
            p.reset_home()
        reset_ball()
        last_kick_t, stall_logged, kickoff_t = time_s, False, time_s

    def strategy_command(p, ball_pos, ball_vel):
        nonlocal last_kick_t, stall_logged, possession, kick_lock_until
        strat = STRATEGIES[strategies[p.team]]
        avoid = [r.pos for r in players if r is not p]
        goal = np.array([FIELD_X if p.team == 0 else -FIELD_X, 0.0])
        own_goal = -goal
        attack = 1.0 if p.team == 0 else -1.0
        field_players = [r for r in players
                         if r.team == p.team and r.role != "goalie"]
        attacker = min(field_players,
                       key=lambda r: np.linalg.norm(r.pos - ball_pos[:2]))
        goalie_clear = (p.role == "goalie"
                        and np.linalg.norm(p.pos - ball_pos[:2]) < goalie_clear_r)
        if (p.role != "goalie" and p is attacker) or goalie_clear:
            support = [r for r in field_players if r is not p]
            dist_goal = float(np.linalg.norm(goal - ball_pos[:2]))
            mate_ahead = bool(support) and attack * (
                support[0].pos[0] - ball_pos[0]) > 0.5
            passing = (mate_ahead and dist_goal > strat["pass_range"]
                       and not goalie_clear)
            if passing:
                target_point = support[0].pos + np.array([attack * 0.4, 0.0])
                target_point[1] = np.clip(target_point[1], -1.8, 1.8)
            elif goalie_clear:
                target_point = np.array(
                    [attack * 1.0, float(np.clip(-ball_pos[1], -1.0, 1.0))])
            else:
                target_point = goal
            opp_on_ball = possession != p.team and any(
                np.linalg.norm(r.pos - ball_pos[:2]) < 0.7
                for r in players if r.team != p.team and r.role != "goalie")
            if strat["contain"] and opp_on_ball and not p.busy \
                    and not goalie_clear:
                contain_point = ball_pos[:2] + (own_goal - ball_pos[:2]) \
                    / max(np.linalg.norm(own_goal - ball_pos[:2]), 1e-6) * 1.25
                face_ball = math.atan2(ball_pos[1] - p.pos[1],
                                       ball_pos[0] - p.pos[0])
                return goto(p, contain_point, face_ball, 0.7, avoid)
            # Infield shepherd (06:35 check): redirect the dribble/
            # kick target infield once |ball_y| exceeds shepherd_y_m.
            # Default 2.3 = FIELD_Y - 0.7, the old behavior; earlier
            # trigger (1.5) tests whether wide starting positions
            # drive sideline OOB (timeout3.5: 22/30 OOB sideline).
            if abs(ball_pos[1]) > shepherd_y_m:
                target_point = np.array([ball_pos[0] + attack * 1.5, 0.0])
            # Desired ball direction vs robot heading: Isaac kick sends
            # the ball ~aim_bias_deg left of heading at aim 0 (batch5,
            # full power). At reduced kick_power the measured bias
            # shrinks ~proportionally (13:35 check), so optionally
            # scale the compensation by the power this kick will use.
            kick_power = pass_power if (passing or goalie_clear) \
                else shot_power
            eff_bias_deg = aim_bias_deg * kick_power \
                if aim_bias_scale_power else aim_bias_deg
            want = math.atan2(target_point[1] - ball_pos[1],
                              target_point[0] - ball_pos[0])
            face = want - math.radians(eff_bias_deg)
            c, s = math.cos(face), math.sin(face)
            lineup = ball_pos[:2] - np.array(
                [c * offset[0] - s * offset[1],
                 s * offset[0] + c * offset[1]])
            opp = [r for r in players
                   if r.team != p.team and r.role == "chaser"]
            opp_dist = min((np.linalg.norm(r.pos - ball_pos[:2])
                            for r in opp), default=99.0)
            may_kick = possession == p.team or (
                opp_dist > 0.8
                and np.linalg.norm(p.pos - ball_pos[:2]) < opp_dist - 0.25)
            if use_dribble and not goalie_clear:
                # BKick dribble/kick replaces the gated aim-kick
                # approach for the attacker (Clayton skill_chain):
                # walk to 1.25 m, dribble toward the target point,
                # BKick when in range; exit on lost/kicked ball.
                ball_dist = float(np.linalg.norm(p.pos - ball_pos[:2]))
                ball_speed = float(np.linalg.norm(ball_vel[:2]))
                p.ball_want = want
                p.ball_kind = "pass" if passing else "shot"
                if p.bkick_want_latch is not None:
                    # Latched redirected timeout pass: keep the
                    # pass direction through the kick swing instead
                    # of reverting to the goal want next tick.
                    p.ball_want = p.bkick_want_latch
                    p.ball_kind = "pass"
                if p.skill == "ball":
                    dribble_t = time_s - p.ball_since
                    if ball_dist > 1.9 or dribble_t > 8.0:
                        p.stop_ball()
                        events.append({"t": round(time_s, 2),
                                       "event": "dribble_lost",
                                       "robot": p.name})
                    elif p.ball_skill == "dribble":
                        in_range = (float(np.linalg.norm(
                            target_point - ball_pos[:2])) < 1.3
                            if passing else dist_goal < 2.3)
                        # Shot-only heading gate (00:35 check):
                        # both360 clean shots heading>40 deg had
                        # median |err| 91 deg (16/18 >45), while
                        # passes at ~141 deg heading still err
                        # ~23 deg (BKick is omni/backward), so
                        # passes are exempt. Forced at 7.5 s
                        # (before 8 s dribble-lost) to avoid
                        # deadlock. Default 180 = old behavior.
                        shot_heading_ok = (
                            passing or dribble_t > 7.5 or
                            abs(wrap(want - p.yaw)) <= math.radians(
                                bkick_shot_heading_max_deg))
                        # Timeout-kick policy (01:35 check):
                        # most bkicks fire on this timeout, not
                        # in-range (both360 shot dist_goal median
                        # 3.17 m vs 2.3 in-range), and gate40
                        # heading gate was rejected (OOB 24->23,
                        # goals 6->3, falls 26->34). Extending
                        # the window lets the dribble carry closer
                        # before the forced kick. Default 5.0 =
                        # old behavior; dribble-lost at 8 s.
                        # Ball-distance window gate (02:35 check):
                        # pooled clean shots ball_dist 0.35-0.8 m
                        # |err| median 38.6 deg vs 70.5 outside.
                        # Timeout7 was rejected (OOB 24->23, kicks
                        # 60->39), so hold at most +1 s past the
                        # timeout for the ball to enter the window,
                        # then force. Default lo=0/hi=99 = old.
                        ball_window_ok = (
                            bkick_ball_dist_lo_m <= ball_dist
                            <= bkick_ball_dist_hi_m
                            or dribble_t > bkick_timeout_s + 1.0)
                        # In-range kicks fire immediately; the
                        # window only gates timeout-forced kicks.
                        if ((in_range or (dribble_t > bkick_timeout_s
                                          and ball_window_ok))
                                and shot_heading_ok
                                and time_s >= kick_lock_until
                                and ball_speed < 1.5):
                            # Pass-instead-of-forced-shot (03:35
                            # check): window gate was rejected
                            # (OOB 24->26), and timeout far shots
                            # are the majority of shots with large
                            # |err|. Redirect a timeout shot from
                            # beyond bkick_timeout_pass_dist_m to
                            # the support mate instead of holding
                            # the ball longer. Direction only (same
                            # BKick speed); latched through the
                            # swing. Default 99 = old behavior.
                            redirected = (
                                not passing and not in_range
                                and dribble_t > bkick_timeout_s
                                and dist_goal
                                > bkick_timeout_pass_dist_m
                                and bool(support))
                            eff_want, eff_target = want, target_point
                            eff_passing = passing
                            if redirected:
                                eff_target = support[0].pos + np.array(
                                    [attack * 0.4, 0.0])
                                eff_target[1] = np.clip(
                                    eff_target[1], -1.8, 1.8)
                                eff_want = math.atan2(
                                    eff_target[1] - ball_pos[1],
                                    eff_target[0] - ball_pos[0])
                                p.bkick_want_latch = eff_want
                                p.ball_want = eff_want
                                p.ball_kind = "pass"
                                eff_passing = True
                            p.ball_skill = "kick"
                            p.bkick_at = time_s
                            p.bkicks += 1
                            p.kicks += 1
                            if eff_passing:
                                p.passes += 1
                            else:
                                possession = 1 - p.team
                            kick_lock_until = time_s + kick_lockout_s
                            last_kick_t, stall_logged = time_s, False
                            for pk in pending_kicks:
                                pk["contaminated"] = True
                            pending_kicks.append({
                                "t": round(time_s, 2), "robot": p.name,
                                "kind": "bkick_" + p.ball_kind,
                                "power": 1.0,
                                "ball": [round(float(v), 3)
                                         for v in ball_pos[:2]],
                                "want_deg": round(
                                    math.degrees(eff_want), 1),
                                "redirected": bool(redirected),
                                # Heading/ball-position logging only
                                # (23:35 check): test whether a bkick
                                # heading gate would cut OOB next.
                                "yaw_deg": round(math.degrees(p.yaw), 1),
                                "heading_err_deg": round(math.degrees(
                                    abs(wrap(eff_want - p.yaw))), 1),
                                "heading_signed_deg": round(math.degrees(
                                    wrap(eff_want - p.yaw)), 1),
                                "ball_rel_robot": [round(float(v), 3)
                                    for v in (
                                        np.dot(ball_pos[:2] - p.pos,
                                               [math.cos(p.yaw),
                                                math.sin(p.yaw)]),
                                        np.dot(ball_pos[:2] - p.pos,
                                               [-math.sin(p.yaw),
                                                math.cos(p.yaw)]))],
                                "ball_dist_m": round(float(ball_dist), 3),
                                "ball_speed_req": round(float(ball_speed), 3),
                                "dribble_t_s": round(float(dribble_t), 2),
                                "dist_goal_m": round(float(dist_goal), 3),
                                "target_dist_m": round(float(
                                    np.linalg.norm(
                                        eff_target - ball_pos[:2])), 3),
                                "contaminated": False, "max_speed": 0.0,
                                "strike_deg": None, "due": time_s + 2.8})
                            events.append({"t": round(time_s, 2),
                                           "event": "bkick",
                                           "robot": p.name,
                                           "kind": p.ball_kind})
                    elif (p.bkick_at is not None
                          and ball_speed > 1.5
                          and time_s - p.bkick_at > 0.4):
                        p.stop_ball()
                    elif (p.bkick_at is not None
                          and time_s - p.bkick_at > 2.5):
                        p.stop_ball()
                elif (may_kick and ball_dist < 1.25 and ball_speed < 1.5
                        and not p.busy):
                    p.start_ball("dribble", time_s)
                    events.append({"t": round(time_s, 2),
                                   "event": "dribble_start",
                                   "robot": p.name})
                if p.skill == "ball":
                    return goto(p, target_point, want, 0.65, avoid)
            relax = float(np.clip((time_s - last_kick_t - 12.0) / 18.0,
                                  0.0, 1.0))
            if relax > 0.0 and not stall_logged:
                stall_logged = True
                events.append({"t": round(time_s, 2), "event": "stall_relax",
                               "robot": p.name})
            # Anisotropic gate (14:35 check): strong strikes need
            # along-face error in a narrow window and small lateral
            # error; wide defaults reproduce the isotropic gate.
            # Stall relax expands every bound so play cannot deadlock.
            vec_along = float(np.dot(p.pos - lineup, [c, s]))
            vec_lateral = float(np.dot(p.pos - lineup, [-s, c]))
            if (may_kick and time_s >= kick_lock_until and not p.busy
                    and np.linalg.norm(p.pos - lineup)
                    < lineup_gate_m + 0.27 * relax
                    and lineup_along_lo_m - 0.27 * relax
                    <= vec_along
                    <= lineup_along_hi_m + 0.27 * relax
                    and abs(vec_lateral)
                    < lineup_lateral_gate_m + 0.27 * relax
                    and abs(wrap(face - p.yaw))
                    < heading_gate_rad + 0.22 * relax
                    and np.linalg.norm(ball_vel[:2]) < 1.0):
                p.aim_rad = float(np.clip(wrap(want - p.yaw)
                                          - math.radians(eff_bias_deg),
                                          -math.radians(15),
                                          math.radians(15)))
                p.kick_power = kick_power
                for pk in pending_kicks:
                    pk["contaminated"] = True
                pending_kicks.append({
                    "t": round(time_s, 2), "robot": p.name,
                    "kind": "pass" if passing else
                    ("goalie_clear" if goalie_clear else "shot"),
                    "power": float(p.kick_power),
                    "ball": [round(float(v), 3) for v in ball_pos[:2]],
                    "want_deg": round(math.degrees(want), 1),
                    "face_deg": round(math.degrees(face), 1),
                    "yaw_deg": round(math.degrees(p.yaw), 1),
                    "lineup_err_m": round(float(
                        np.linalg.norm(p.pos - lineup)), 3),
                    "heading_err_deg": round(math.degrees(
                        abs(wrap(face - p.yaw))), 1),
                    "heading_signed_deg": round(math.degrees(
                        wrap(face - p.yaw)), 1),
                    "aim_deg": round(math.degrees(p.aim_rad), 1),
                    "ball_speed_req": round(float(
                        np.linalg.norm(ball_vel[:2])), 3),
                    "eff_bias_deg": round(float(eff_bias_deg), 1),
                    # Lineup error vector in face frame (along, lateral)
                    # and ball position in robot frame: which direction
                    # of lineup error whiffs (13:35 check).
                    "lineup_vec_face": [round(float(v), 3) for v in (
                        np.dot(p.pos - lineup, [c, s]),
                        np.dot(p.pos - lineup, [-s, c]))],
                    "ball_rel_robot": [round(float(v), 3) for v in (
                        np.dot(ball_pos[:2] - p.pos,
                               [math.cos(p.yaw), math.sin(p.yaw)]),
                        np.dot(ball_pos[:2] - p.pos,
                               [-math.sin(p.yaw), math.cos(p.yaw)]))],
                    "support_dist_m": round(float(np.linalg.norm(
                        support[0].pos - ball_pos[:2])), 3)
                    if support else None,
                    "relax": round(float(relax), 2),
                    "contaminated": False,
                    "max_speed": 0.0, "strike_deg": None,
                    "due": time_s + 2.8})
                p.request_kick()
                kick_lock_until = time_s + kick_lockout_s
                last_kick_t, stall_logged = time_s, False
                p.kicks += 1
                if passing:
                    p.passes += 1
                else:
                    possession = 1 - p.team
                events.append({"t": round(time_s, 2),
                               "event": "pass" if passing else "kick",
                               "robot": p.name})
                return (0.0, 0.0, 0.0)
            behind = ball_pos[:2] - 0.7 * np.array([math.cos(face),
                                                    math.sin(face)])
            along = float(np.dot(p.pos - ball_pos[:2],
                                 [math.cos(face), math.sin(face)]))
            if along > -0.1 and np.linalg.norm(p.pos - lineup) > 0.35:
                return goto(p, behind, face,
                            min(strat["chase_speed"], 0.7), avoid,
                            forward_only=True)
            dist_lineup = float(np.linalg.norm(p.pos - lineup))
            speed_cap = (strat["chase_speed"]
                         if time_s - kickoff_t < kickoff_boost_s else 0.7)
            approach_speed = (min(0.35, max(0.12, 0.8 * dist_lineup))
                              if dist_lineup < 1.0
                              else min(strat["chase_speed"], speed_cap))
            if relax > 0.0:
                approach_speed = max(approach_speed, 0.12 + 0.28 * relax)
            return goto(p, lineup, face, approach_speed,
                        [] if relax > 0.0 and dist_lineup < 1.0 else avoid,
                        forward_only=True)
        if p.role != "goalie":
            # Support meet-ball (16:35 check): passes now strike
            # toward support (median -7..-9 deg) but disp ~1.0 m
            # vs support_dist 1.4-1.7 m, so the ball rolls past/
            # short and out the sideline while support holds its
            # static home. When our team has possession and the
            # ball is rolling at pass speed, intercept its
            # predicted position instead; becoming closest flips
            # this robot to attacker, which collects the pass.
            ball_speed = float(np.linalg.norm(ball_vel[:2]))
            if (support_meet_ball and possession == p.team
                    and 0.4 < ball_speed < 2.5):
                intercept = ball_pos[:2] + ball_vel[:2] * 0.6
                # Constrained meet-ball (17:35 check): only leave
                # home for a nearby intercept; roaming to far
                # balls regressed seed7 OOB/falls. Radius 99
                # reproduces the original meet-ball behavior.
                if (abs(intercept[0]) < FIELD_X - 0.3
                        and abs(intercept[1]) < FIELD_Y - 0.3
                        and np.linalg.norm(intercept - p.pos)
                        <= support_meet_radius_m):
                    face = math.atan2(ball_pos[1] - p.pos[1],
                                      ball_pos[0] - p.pos[0])
                    return goto(p, intercept, face, 0.8, avoid)
            if strat["contain"] and possession != p.team:
                opp_support = [r for r in players
                               if r.team != p.team and r.role == "support"]
                if opp_support:
                    mark = opp_support[0].pos
                    target = mark + (own_goal - mark) / max(
                        np.linalg.norm(own_goal - mark), 1e-6) * 0.8
                    face = math.atan2(ball_pos[1] - p.pos[1],
                                      ball_pos[0] - p.pos[0])
                    return goto(p, target, face, 0.7, avoid)
            target = np.array(
                [attack * strat["support_x"] + 0.4 * ball_pos[0],
                 np.clip(ball_pos[1] * 0.7
                         + (0.9 if p.team == 0 else -0.9),
                         -FIELD_Y + 1.0, FIELD_Y - 1.0)])
            face = math.atan2(ball_pos[1] - p.pos[1],
                              ball_pos[0] - p.pos[0])
            return goto(p, target, face, 0.7, avoid)
        target = np.array([own_goal[0] + attack * strat["goalie_x"],
                           np.clip(ball_pos[1] * 0.8, -GOAL_HALF, GOAL_HALF)])
        face = math.atan2(ball_pos[1] - p.pos[1], ball_pos[0] - p.pos[0])
        return goto(p, target, face, 0.8, avoid)

    # Video writers (streamed; 180 s at 25 fps 720p frames do not fit RAM)
    writers, paths = {}, {}
    if video:
        import imageio.v2 as imageio
        for name in ("isaac3v3.mp4",) + (("ego_rgb.mp4", "ego_depth.mp4")
                                         if ego else ()):
            paths[name] = os.path.join(ROOT, name)
            writers[name] = imageio.get_writer(paths[name], fps=max(1, round(50 / video_every)))
    ego_stats, lidar_stats, clouds = [], [], []
    import time as _time
    _wall0 = _time.time()
    _tim = {"policy": 0.0, "phys": 0.0, "other": 0.0}
    steps = int(duration / 0.02)
    for s in range(steps):
        _t0 = _time.time()
        for p in players:
            p.refresh()
        ball_pos = ball.data.root_pos_w[0].cpu().numpy().astype(np.float32)
        ball_vel = ball.data.root_lin_vel_w[0].cpu().numpy().astype(np.float32)
        if not (np.isfinite(ball_pos).all()
                and all(np.isfinite(p.trunk).all() for p in players)):
            events.append({"t": round(time_s, 2), "event": "nan_reset"})
            reset_kickoff()
            continue
        for p in players:
            if p.skill == "getup":
                # B-Human slow get-up owns the robot until done/help.
                p.step_policy((0.0, 0.0, 0.0), ball_pos, ball_vel)
                if p.getup.state == "done":
                    p.getup_success += 1
                    p.getup_time_total += p.getup.time
                    events.append({"t": round(time_s, 2),
                                   "event": "getup_done",
                                   "robot": p.name,
                                   "tries": p.getup.tries,
                                   "time_s": round(p.getup.time, 2)})
                    p.skill = None
                    p.history = None
                    p.fallen_since, p.upright_steps = None, 0
                    from k1_contract import KP as _KP, KD as _KD
                    p._write_gains(_KP, _KD)
                elif p.getup.state == "help" or p.getup.time > 25.0:
                    events.append({"t": round(time_s, 2),
                                   "event": "getup_help",
                                   "robot": p.name,
                                   "gave_up": list(p.getup.gave_up)})
                    p.reset_home()
                    events.append({"t": round(time_s, 2), "event": "reset",
                                   "robot": p.name})
                continue
            if p.gz > -0.5:
                p.upright_steps = 0
                if p.skill == "ball":
                    p.stop_ball()
                if p.fallen_since is None:
                    p.fallen_since = time_s
                    if time_s - p.last_fall_t > 1.0:
                        p.last_fall_t = time_s
                        p.falls += 1
                        events.append({"t": round(time_s, 2),
                                       "event": "fall", "robot": p.name})
                elif use_getup and time_s - p.fallen_since > 0.5:
                    p.start_getup()
                    events.append({"t": round(time_s, 2),
                                   "event": "getup_start",
                                   "robot": p.name})
                    p.step_policy((0.0, 0.0, 0.0), ball_pos, ball_vel)
                    continue
                elif not use_getup and time_s - p.fallen_since > 3.0:
                    p.reset_home()
                    events.append({"t": round(time_s, 2), "event": "reset",
                                   "robot": p.name})
                p.step_policy((0.0, 0.0, 0.0), ball_pos, ball_vel)
            else:
                if p.gz < -0.85:
                    p.upright_steps += 1
                    if p.upright_steps >= 25:
                        p.fallen_since = None
                else:
                    p.upright_steps = 0
                cmd = (0.0, 0.0, 0.0) if time_s < 2.0 else \
                    strategy_command(p, ball_pos, ball_vel)
                p.step_policy(cmd, ball_pos, ball_vel)
        _tim["policy"] += _time.time() - _t0
        _t0 = _time.time()
        scene.write_data_to_sim()
        for sub in range(max(1, round(0.02 / physics_dt))):
            sim.step(render=(ego and sub == 9 and s % video_every == 0))
        scene.update(0.02)
        _tim["phys"] += _time.time() - _t0
        _t0 = _time.time()
        time_s += 0.02
        ball_travel += float(np.linalg.norm(ball_pos[:2] - prev_ball))
        prev_ball = ball_pos[:2].copy()
        # Referee (MuJoCo parity)
        bp = ball.data.root_pos_w[0].cpu().numpy()
        scored = False
        for team in (0, 1):
            gx = FIELD_X if team == 0 else -FIELD_X
            if abs(bp[0]) > FIELD_X and abs(bp[1]) < GOAL_HALF \
                    and (bp[0] > 0) == (gx > 0):
                score[team] += 1
                events.append({"t": round(time_s, 2), "event": "goal",
                               "team": team, "score": list(score)})
                reset_kickoff()
                scored = True
                break
        if not scored and (abs(bp[0]) > FIELD_X + 1.0
                           or abs(bp[1]) > FIELD_Y + 1.0):
            events.append({"t": round(time_s, 2), "event": "out_of_bounds",
                           "ball": [round(float(v), 2) for v in bp[:2]]})
            reset_kickoff()
        bv_now = ball.data.root_lin_vel_w[0].cpu().numpy()
        for p in players:
            if (p.skill == "ball" and p.ball_skill == "dribble"
                    and float(np.linalg.norm(
                        bv_now[:2] - ball_vel[:2])) > 0.35
                    and float(np.linalg.norm(p.pos - bp[:2])) < 0.7
                    and time_s - getattr(p, "_touch_t", -9) > 0.25):
                p._touch_t = time_s
                p.dribble_touches += 1
        spd_now = float(np.linalg.norm(bv_now[:2]))
        for pk in pending_kicks:
            # Strike = first fast ball motion (the actual contact);
            # direction at max speed can be a rebound off an opponent.
            if pk.get("strike_deg") is None and spd_now > 1.0:
                pk["strike_deg"] = round(math.degrees(
                    math.atan2(float(bv_now[1]), float(bv_now[0]))), 1)
                pk["strike_t"] = round(time_s, 2)
                pk["strike_speed"] = round(spd_now, 3)
            if spd_now > pk["max_speed"]:
                pk["max_speed"] = round(spd_now, 3)
                pk["max_deg"] = round(math.degrees(
                    math.atan2(float(bv_now[1]), float(bv_now[0]))), 1)
        while pending_kicks and pending_kicks[0]["due"] <= time_s:
            pk = pending_kicks.pop(0)
            bv = bv_now
            disp = bp[:2] - np.array(pk["ball"])
            pk["ball_after"] = [round(float(v), 3) for v in bp[:2]]
            pk["disp_m"] = round(float(np.linalg.norm(disp)), 3)
            pk["speed_after"] = round(float(np.linalg.norm(bv[:2])), 3)
            if pk["disp_m"] > 0.2:
                got = math.degrees(math.atan2(disp[1], disp[0]))
                pk["got_deg"] = round(got, 1)
                pk["err_deg"] = round(math.degrees(wrap(
                    math.radians(got - pk["want_deg"]))), 1)
            if pk.get("strike_deg") is not None and pk["max_speed"] > 0.5:
                pk["strike_err_deg"] = round(math.degrees(wrap(
                    math.radians(pk["strike_deg"] - pk["want_deg"]))), 1)
            kick_outcomes.append(pk)
        if lidar:
            import omni.usd
            from pxr import Gf, UsdGeom
            prim = omni.usd.get_context().get_stage().GetPrimAtPath(
                "/World/BallMesh")
            UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(
                Gf.Vec3d(float(bp[0]), float(bp[1]), float(bp[2])))
            if s % 25 == 0:
                hits = np.vstack([
                    scene["lidar"].data.ray_hits_w[0].cpu().numpy(),
                    scene["lidar_ball"].data.ray_hits_w[0].cpu().numpy()
                ]).astype(np.float32)
                finite = np.isfinite(hits).all(axis=1)
                pts = hits[finite]
                d_ball = np.linalg.norm(pts - bp, axis=1) if len(pts) \
                    else np.array([])
                row = {"t": round(time_s, 2), "rays": int(len(hits)),
                       "hits": int(finite.sum()),
                       "hit_frac": round(float(finite.mean()), 3),
                       "ball_hits_0.2m": int((d_ball < 0.2).sum())
                       if len(pts) else 0}
                lidar_stats.append(row)
                clouds.append(pts.copy())
        if video and s % video_every == 0:
            frame = antioch.capture_viewport()
            if frame is not None:
                rgb = np.asarray(frame)[:, :, :3]
                if 10.0 <= float(rgb.mean()) <= 220.0:
                    writers["isaac3v3.mp4"].append_data(rgb.copy())
            if ego:
                out = scene["ego_camera"].data.output
                rgb = out["rgb"][0].cpu().numpy()
                depth = out["distance_to_image_plane"][0].cpu().numpy()
                if rgb.dtype != np.uint8:
                    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
                rgb = rgb[:, :, :3][::-1, ::-1].copy()  # 180 roll, k1_camera
                depth = np.asarray(depth, dtype=np.float32)
                if depth.ndim == 3:
                    depth = depth[:, :, 0]
                depth = depth[::-1, ::-1].copy()
                finite = np.isfinite(depth) & (depth > 0) & (depth < 30)
                r = rgb[:, :, 0].astype(int)
                g = rgb[:, :, 1].astype(int)
                b = rgb[:, :, 2].astype(int)
                orange = (r > 170) & (g > 100) & (r >= g) & (g > b + 50)
                ego_stats.append({
                    "t": round(time_s, 2), "orange_px": int(orange.sum()),
                    "depth_finite_frac": round(float(finite.mean()), 3)})
                writers["ego_rgb.mp4"].append_data(rgb)
                dvis = np.where(finite, np.clip(depth / 6.0, 0, 1), 1.0)
                writers["ego_depth.mp4"].append_data(
                    (np.repeat((255 * (1 - dvis))[:, :, None], 3, axis=2)
                     .astype(np.uint8)))
        if s % 250 == 0:
            print(f"t={time_s:.0f} score={score} ball={bp.round(2).tolist()} "
                  f"kicks={[p.kicks for p in players]} "
                  f"falls={[p.falls for p in players]}", flush=True)
            print("timing wall", round(_time.time() - _wall0, 1),
                  {k: round(v, 1) for k, v in _tim.items()}, flush=True)
            if s == 0:
                for p in players:
                    print("spawn", p.name, "trunk",
                          p.trunk.round(3).tolist(),
                          "gz", round(p.gz, 3), "yaw", round(p.yaw, 3),
                          flush=True)
    for w in writers.values():
        w.close()
    for name, path in paths.items():
        if os.path.exists(path) and os.path.getsize(path) > 0:
            run.add_artifact(path)
    if clouds:
        path = os.path.join(ROOT, "lidar_clouds.npz")
        np.savez_compressed(path, **{f"scan_{i}": c
                                     for i, c in enumerate(clouds)})
        run.add_artifact(path)
    result = {
        "duration_s": duration, "per_team": 3,
        "strategies": list(strategies), "score": score,
        "ball_travel_m": round(ball_travel, 2),
        "use_getup": bool(use_getup), "use_dribble": bool(use_dribble),
        "bkick_range_m": float(bkick_range_m),
        "bkick_shot_heading_max_deg": float(
            bkick_shot_heading_max_deg),
        "bkick_timeout_s": float(bkick_timeout_s),
        "bkick_ball_dist_lo_m": float(bkick_ball_dist_lo_m),
        "bkick_ball_dist_hi_m": float(bkick_ball_dist_hi_m),
        "bkick_timeout_pass_dist_m": float(
            bkick_timeout_pass_dist_m),
        "shepherd_y_m": float(shepherd_y_m),
        "robots": {p.name: {"kicks": p.kicks, "passes": p.passes,
                            "falls": p.falls, "resets": p.resets,
                            "getup_attempts": p.getup_attempts,
                            "getup_success": p.getup_success,
                            "getup_time_s": round(p.getup_time_total, 1),
                            "dribble_touches": p.dribble_touches,
                            "bkicks": p.bkicks}
                   for p in players},
        "events_total": len(events), "events": events[:1000],
        "handoff_frame": int(handoff_frame),
        "aim_bias_deg": float(aim_bias_deg),
        "goalie_clear_r": float(goalie_clear_r),
        "kick_lockout_s": float(kick_lockout_s),
        "kickoff_boost_s": float(kickoff_boost_s),
        "shot_power": float(shot_power), "pass_power": float(pass_power),
        "lineup_gate_m": float(lineup_gate_m),
        "heading_gate_rad": float(heading_gate_rad),
        "aim_bias_scale_power": bool(aim_bias_scale_power),
        "lineup_along_lo_m": float(lineup_along_lo_m),
        "lineup_along_hi_m": float(lineup_along_hi_m),
        "lineup_lateral_gate_m": float(lineup_lateral_gate_m),
        "support_meet_ball": bool(support_meet_ball),
        "support_meet_radius_m": float(support_meet_radius_m),
        "kick_outcomes": kick_outcomes,
    }
    _errs = [abs(k["err_deg"]) for k in kick_outcomes if "err_deg" in k]
    if _errs:
        result["kick_dir_err_mean_deg"] = round(float(np.mean(_errs)), 1)
        result["kick_dir_err_median_deg"] = round(
            float(np.median(_errs)), 1)
    _serrs = [abs(k["strike_err_deg"]) for k in kick_outcomes
              if "strike_err_deg" in k]
    if _serrs:
        result["kick_strike_err_median_deg"] = round(
            float(np.median(_serrs)), 1)
        result["kick_max_speed_median"] = round(float(np.median(
            [k["max_speed"] for k in kick_outcomes])), 2)
        result["kicks_contaminated"] = int(sum(
            1 for k in kick_outcomes if k.get("contaminated")))
    if ego_stats:
        result["ego_max_orange_px"] = max(r["orange_px"] for r in ego_stats)
        result["ego_frames"] = len(ego_stats)
    if lidar_stats:
        result["lidar_scans"] = len(lidar_stats)
        result["lidar_mean_hit_frac"] = round(
            float(np.mean([r["hit_frac"] for r in lidar_stats])), 3)
        result["lidar_max_ball_hits"] = max(
            r["ball_hits_0.2m"] for r in lidar_stats)
    path = os.path.join(ROOT, "isaac3v3.json")
    with open(path, "w") as f:
        json.dump({**result, "events": events}, f, indent=2)
    run.add_artifact(path)
    # Full events/kick_outcomes live in the isaac3v3.json artifact; sending
    # them as results blew Antioch's 64 KB result budget at 540 s (both
    # balanced540 runs errored after completing). Send counts instead.
    run.add_result("kick_outcomes_total", len(kick_outcomes))
    for k, v in result.items():
        if k in ("events", "kick_outcomes"):
            continue
        run.add_result(k, v)
    total_kicks = sum(p.kicks for p in players)
    run.check("match played (kicks happened)",
              total_kicks >= max(1, int(duration / 20)),
              detail=f"score={score} kicks={total_kicks} "
                     f"falls={sum(p.falls for p in players)} "
                     f"ball_travel={ball_travel:.1f} m events={len(events)}")
    run.check("ball moved", ball_travel > 5.0,
              detail=f"ball travel {ball_travel:.1f} m in {duration} s")
