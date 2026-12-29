"""K1 in Isaac Lab: MJCF->USD spawn, field scene, walk-policy port.

Scenario: antioch scenario run k1_walk --set vx=0.5 --set seconds=10
"""
from __future__ import annotations
import math, os
import antioch

logger = antioch.Logger("k1")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _add_field():
    """MuJoCo sim3v3 field fidelity (Rylen 2026-12-29): visual-only USD
    prims matching game.py -- 9x6 m turf slab (0.13,0.42,0.18) on dark
    surround (0.08,0.18,0.10), white lines (goal/touch/halfway, penalty
    boxes, center circle r=1.0), goals at x=+-4.5 (posts y=+-0.8 r=0.035
    h=1.0, crossbar z=1.0, translucent net behind), sun light.
    Visual only: physics ground plane (friction 1.0) unchanged, so
    walk/kick parity numbers stay comparable. Turf top at z=0.001,
    lines z=0.004, above the physics plane to avoid z-fighting."""
    import omni.usd
    from pxr import Gf, UsdGeom, UsdLux
    stage = omni.usd.get_context().get_stage()
    def box(name, center, size, color, opacity=1.0, yaw_deg=0.0):
        cube = UsdGeom.Cube.Define(stage, f"/World/Field/{name}")
        cube.CreateSizeAttr(1.0)
        xform = UsdGeom.Xformable(cube.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*center))
        if yaw_deg:
            xform.AddRotateZOp().Set(float(yaw_deg))
        xform.AddScaleOp().Set(Gf.Vec3f(*size))
        cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        if opacity < 1.0:
            from pxr import Sdf, UsdShade
            mat = UsdShade.Material.Define(stage, f"/World/Field/{name}Mat")
            shader = UsdShade.Shader.Define(
                stage, f"/World/Field/{name}Mat/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor",
                               Sdf.ValueTypeNames.Color3f).Set(
                                   Gf.Vec3f(*color))
            shader.CreateInput("opacity",
                               Sdf.ValueTypeNames.Float).Set(float(opacity))
            mat.CreateSurfaceOutput().ConnectToSource(
                shader.ConnectableAPI(), "surface")
            UsdShade.MaterialBindingAPI(cube.GetPrim()).Bind(mat)
    def cyl(name, center, radius, height, color, axis="Z"):
        c = UsdGeom.Cylinder.Define(stage, f"/World/Field/{name}")
        c.CreateRadiusAttr(float(radius))
        c.CreateHeightAttr(float(height))
        c.CreateAxisAttr(axis)
        UsdGeom.Xformable(c.GetPrim()).AddTranslateOp().Set(
            Gf.Vec3d(*center))
        c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    FX, FY, GH = 4.5, 3.0, 0.8
    box("surround", (0, 0, -0.0045), (30.0, 30.0, 0.01), (0.01, 0.04, 0.015))
    # displayColor is linear: MuJoCo sRGB (0.13,0.42,0.18) rendered mint
    # in 9465794c; these linear values land near the MuJoCo turf tone.
    box("turf", (0, 0, -0.0185), (2 * (FX + 0.6), 2 * (FY + 0.6), 0.04),
        (0.02, 0.16, 0.035))
    white = (0.95, 0.95, 0.95)
    for sx in (1, -1):
        tag = "p" if sx > 0 else "m"
        box(f"line_goal_{tag}", (sx * FX, 0, 0.004), (0.06, 2 * FY, 0.004), white)
        box(f"line_box_{tag}", (sx * (FX - 1.2), 0, 0.004), (0.06, 3.0, 0.004), white)
        for sy in (1, -1):
            stag = "p" if sy > 0 else "m"
            box(f"line_boxside_{tag}_{stag}",
                (sx * (FX - 0.6), sy * 1.5, 0.004), (1.2, 0.06, 0.004), white)
            cyl(f"post_{tag}_{stag}", (sx * FX, sy * GH, 0.5), 0.035, 1.0, white)
        cyl(f"crossbar_{tag}", (sx * FX, 0, 1.0), 0.035, 2 * GH, white, axis="Y")
        box(f"net_{tag}", (sx * (FX + 0.5), 0, 0.5), (0.04, 2 * GH, 1.0),
            (0.85, 0.90, 0.95), opacity=0.35)
    for sy in (1, -1):
        box(f"line_touch_{'p' if sy > 0 else 'm'}", (0, sy * FY, 0.004),
            (2 * FX, 0.06, 0.004), white)
    box("line_halfway", (0, 0, 0.004), (0.06, 2 * FY, 0.004), white)
    for k in range(24):
        a = 2 * math.pi * k / 24
        box(f"line_circle_{k}", (math.cos(a), math.sin(a), 0.004),
            (0.28, 0.06, 0.004), white, yaw_deg=math.degrees(a) + 90.0)
    box("center_spot", (0, 0, 0.004), (0.12, 0.12, 0.004), white)
    sun = UsdLux.DistantLight.Define(stage, "/World/FieldSun")
    sun.CreateIntensityAttr(700.0)
    sun.CreateAngleAttr(0.53)
    sun.CreateColorAttr(Gf.Vec3f(0.9, 0.9, 0.85))
    xform = UsdGeom.Xformable(sun.GetPrim())
    xform.AddRotateXYZOp().Set(Gf.Vec3f(50.0, 0.0, -35.0))


def _add_ball_mesh(ball):
    """Visual-only UV-sphere mesh at the ball: RayCaster warp meshes
    reject Sphere prims (1a6a8431), so the ball needs a real Mesh prim
    for lidar returns. Scenario moves it with the ball each step."""
    import omni.usd
    from pxr import Gf, UsdGeom
    bx, by, br, _bm = [float(v) for v in ball]
    stage = omni.usd.get_context().get_stage()
    mesh = UsdGeom.Mesh.Define(stage, "/World/BallMesh")
    pts, counts, idx = [], [], []
    NLAT, NLON = 12, 16
    for i in range(NLAT + 1):
        th = math.pi * i / NLAT
        for j in range(NLON):
            ph = 2 * math.pi * j / NLON
            pts.append(Gf.Vec3f(br * math.sin(th) * math.cos(ph),
                                br * math.sin(th) * math.sin(ph),
                                br * math.cos(th)))
    for i in range(NLAT):
        for j in range(NLON):
            a, b = i * NLON + j, i * NLON + (j + 1) % NLON
            c, d = (i + 1) * NLON + j, (i + 1) * NLON + (j + 1) % NLON
            counts += [3, 3]; idx += [a, c, b, b, c, d]
    mesh.CreatePointsAttr(pts)
    mesh.CreateFaceVertexCountsAttr(counts)
    mesh.CreateFaceVertexIndicesAttr(idx)
    UsdGeom.Xformable(mesh.GetPrim()).AddTranslateOp().Set(
        Gf.Vec3d(bx, by, br))


def build(vx, spawn_z=-0.38, ball=None, camera=False, lidar=False, kp_scale=1.0,
          ball_ghost=False, ball_friction=0.8, ball_restitution=0.4,
          contact_offset=None, rest_offset=None):  # +1.0 MJCF trunk offset => trunk z~0.62
    # ball: (x, y, radius, mass) adds a physical sphere + goal posts at x=4.5
    # camera: egocentric RGB+depth at head_realsense_rgb_link (ROS optical
    # frame in the MJCF: z forward pitched down ~15 deg, x right, y down;
    # prim path verified by k1_prim_probe 158107e0)
    import isaaclab.sim as sim_utils
    import torch
    from isaaclab.actuators import ImplicitActuatorCfg as ActuatorCfg  # IdealPD tested b2911f68: worse
    from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaaclab.utils import configclass
    from isaacsim.core.utils.viewports import set_camera_view
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from k1_contract import JOINTS, DEFAULT_POS, KP, KD, EFFORT_LIMIT

    # MJCF armature (rotor inertia) per joint, JOINTS order; importer may
    # drop it, and leg armature is large (knee 0.096).
    ARMATURE = [0.002, 0.002] + [0.001]*8 + \
        [0.0478125, 0.0339552, 0.0282528, 0.095625, 0.0565, 0.0565]*2
    actuators = {}
    for name, kp, kd, eff, arm in zip(JOINTS, KP, KD, EFFORT_LIMIT, ARMATURE):
        # kp_scale>1 is a diagnostic for post-kick tracking error, not parity.
        leg = "_hip_" in name or "_knee_" in name or "_ankle_" in name
        actuators[name] = ActuatorCfg(
            joint_names_expr=[name],
            stiffness=float(kp) * (kp_scale if leg else 1.0),
            damping=float(kd),
            effort_limit_sim=float(eff), armature=float(arm))

    k1 = ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/K1",
        spawn=sim_utils.MjcfFileCfg(
            asset_path=os.path.join(ROOT, "assets/K1/K1_22dof.xml"),
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False)),  # solver iters tested c3f51e25: no fix
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, float(spawn_z)),
            joint_pos={n: float(p) for n, p in zip(JOINTS, DEFAULT_POS)}),
        actuators=actuators)

    ground_cfg = AssetBaseCfg(prim_path="/World/Ground",
                              spawn=sim_utils.GroundPlaneCfg(
                                  physics_material=sim_utils.RigidBodyMaterialCfg(
                                      static_friction=1.0, dynamic_friction=1.0)))  # friction 2.0 tested 5b9f56b7: worse
    dome_cfg = AssetBaseCfg(prim_path="/World/Dome",
                            spawn=sim_utils.DomeLightCfg(intensity=300.0))
    ego_cfg = None
    if camera:
        from isaaclab.sensors import TiledCameraCfg
        ego_cfg = TiledCameraCfg(
            prim_path="{ENV_REGEX_NS}/K1/Geometry/trunk/aahead_yaw_link/"
                      "aahead_pitch_link/head_realsense_rgb_link/ego_camera",
            # 0.12 m along optical z: at link origin the camera is
            # inside the Head_2 mesh (run 1c9efd33: rgb black, depth
            # pinned 0.106 m). Frame origin stays head_realsense.
            # Orientation traps measured: identity/ros looked backward
            # at the head shell (c3c96d20 face closeup, depth 0.11 m);
            # 180/Y ros (8ad028b8) faced forward but upside down (ball
            # at top, posts hanging); 180/X ros (fade2e01) backward
            # again. World convention: forward +X, up +Z, identity
            # should be upright/forward in the parent link frame.
            offset=TiledCameraCfg.OffsetCfg(pos=(0.0, 0.0, 0.12),
                                            rot=(0.0, 0.0, 1.0, 0.0),
                                            convention="ros"),
            data_types=["rgb", "distance_to_image_plane"],
            spawn=sim_utils.PinholeCameraCfg(
                focal_length=24.0, focus_distance=400.0,
                horizontal_aperture=20.955, clipping_range=(0.05, 30.0)),
            width=320, height=240, update_period=0.0)
    lidar_cfg = None
    if lidar:
        from isaaclab.sensors import RayCasterCfg, patterns
        lidar_cfg = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/K1/Geometry/trunk",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.35)),
            ray_alignment="yaw",
            pattern_cfg=patterns.LidarPatternCfg(
                channels=32, vertical_fov_range=[-30.0, 10.0],
                horizontal_fov_range=[-180.0, 180.0], horizontal_res=2.0),
            mesh_prim_paths=["/World/Ground"],  # one mesh/sensor in this build
            debug_vis=False, update_period=0.0)
        lidar_ball_cfg = RayCasterCfg(
            prim_path="{ENV_REGEX_NS}/K1/Geometry/trunk",
            offset=RayCasterCfg.OffsetCfg(pos=(0.0, 0.0, 0.35)),
            ray_alignment="yaw",
            pattern_cfg=patterns.LidarPatternCfg(
                channels=32, vertical_fov_range=[-30.0, 10.0],
                horizontal_fov_range=[-180.0, 180.0], horizontal_res=2.0),
            mesh_prim_paths=["/World/BallMesh"],  # visual mesh sphere tracking ball
            debug_vis=False, update_period=0.0)
    if ball is None and not camera and not lidar:
        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = ground_cfg
            dome = dome_cfg
            robot: ArticulationCfg = k1
    elif ball is None:
        @configclass
        class SceneCfg(InteractiveSceneCfg):
            ground = ground_cfg
            dome = dome_cfg
            robot: ArticulationCfg = k1
            ego_camera = ego_cfg
    else:
        bx, by, br, bm = [float(v) for v in ball]
        ball_cfg = RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/Ball",
            spawn=sim_utils.SphereCfg(
                radius=br,
                rigid_props=sim_utils.RigidBodyPropertiesCfg(
                    disable_gravity=False, max_depenetration_velocity=5.0),
                mass_props=sim_utils.MassPropertiesCfg(mass=bm),
                collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=not ball_ghost),
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=ball_friction, dynamic_friction=ball_friction,
                    restitution=ball_restitution),
                visual_material=sim_utils.PreviewSurfaceCfg(
                    diffuse_color=(1.0, 0.55, 0.1))),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(bx, by, br)))
        if camera and lidar:
            @configclass
            class SceneCfg(InteractiveSceneCfg):
                ground = ground_cfg
                dome = dome_cfg
                robot: ArticulationCfg = k1
                ball_obj: RigidObjectCfg = ball_cfg
                ego_camera = ego_cfg
                lidar = lidar_cfg
                lidar_ball = lidar_ball_cfg
        elif lidar:
            @configclass
            class SceneCfg(InteractiveSceneCfg):
                ground = ground_cfg
                dome = dome_cfg
                robot: ArticulationCfg = k1
                ball_obj: RigidObjectCfg = ball_cfg
                lidar = lidar_cfg
                lidar_ball = lidar_ball_cfg
        elif camera:
            @configclass
            class SceneCfg(InteractiveSceneCfg):
                ground = ground_cfg
                dome = dome_cfg
                robot: ArticulationCfg = k1
                ball_obj: RigidObjectCfg = ball_cfg
                ego_camera = ego_cfg
        else:
            @configclass
            class SceneCfg(InteractiveSceneCfg):
                ground = ground_cfg
                dome = dome_cfg
                robot: ArticulationCfg = k1
                ball_obj: RigidObjectCfg = ball_cfg

    if lidar and ball is not None:
        _add_ball_mesh(ball)
    sim = SimulationContext(SimulationCfg(dt=0.002, render_interval=10))
    scene = InteractiveScene(SceneCfg(num_envs=1, env_spacing=4.0))
    if contact_offset is not None or rest_offset is not None:
        # PhysX contact generation distance / resting separation on every
        # collision prim (feet included): MuJoCo solref-ish diagnostic for
        # support-foot sink/slip during the kick swing.
        import omni.usd
        from pxr import PhysxSchema, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        n = 0
        for prim in stage.Traverse():
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                api = PhysxSchema.PhysxCollisionAPI.Apply(prim)
                if contact_offset is not None:
                    api.CreateContactOffsetAttr(float(contact_offset))
                if rest_offset is not None:
                    api.CreateRestOffsetAttr(float(rest_offset))
                n += 1
        print(f"contact offsets set on {n} prims: "
              f"contact={contact_offset} rest={rest_offset}", flush=True)
    _add_field()
    sim.reset()
    if ball is not None:
        set_camera_view(eye=[6.8, 6.8, 5.2], target=[0.6, 0.0, 0.2],
                        camera_prim_path="/OmniverseKit_Persp")
    else:
        set_camera_view(eye=[2.5, 2.5, 1.6], target=[0.0, 0.0, 0.6],
                        camera_prim_path="/OmniverseKit_Persp")
    return sim, scene, scene["robot"]


@antioch.scenario(tags=["smoke"])
def k1_walk(run: antioch.ScenarioRun,
            vx: float = antioch.param(0.5, ge=-0.3, le=1.6),
            seconds: float = antioch.param(10.0, ge=1.0, le=120.0),
            spawn_z: float = antioch.param(-0.38, ge=-0.6, le=1.2)) -> None:
    """Spawn K1 from MJCF (USD conversion), run Booster walk policy."""
    import numpy as np
    import torch
    import sys
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from k1_contract import (JOINTS, DEFAULT_POS, POLICY_TO_MJ, HISTORY,
                             ACTION_SCALE, DOF_VEL_SCALE, ACTION_FILTER,
                             ARM_FIX_JOINT, ARM_FIX_OFFSET, CLIP)

    sim, scene, robot = build(vx, spawn_z)
    antioch.capture_viewport()
    print("joint_names:", robot.joint_names, flush=True)
    print("body_names:", robot.body_names, flush=True)
    for attr in ("body_mass", "joint_stiffness", "joint_damping", "joint_effort_limits"):
        try:
            v = getattr(robot.data, attr)
            print(attr + ":", v[0].cpu().numpy().round(4).tolist(), flush=True)
        except Exception as e:
            print(attr + ": unavailable", type(e).__name__, e, flush=True)
    trunk_i = robot.body_names.index("trunk") if "trunk" in robot.body_names else 0
    idx = [robot.joint_names.index(n) for n in JOINTS]
    walk = torch.jit.load(os.path.join(ROOT, "policies/k1_walk.pt"),
                          map_location="cuda").eval()
    actor = walk.actor
    history = None
    last_action = np.zeros(len(POLICY_TO_MJ), dtype=np.float32)
    filtered = DEFAULT_POS.copy()
    frames = 0
    video = []
    steps = int(seconds / 0.02)
    fall_time = None
    upright_steps = 0
    diag = []
    for s in range(steps):
        q = robot.data.joint_pos[0, idx].cpu().numpy().astype(np.float32)
        qd = robot.data.joint_vel[0, idx].cpu().numpy().astype(np.float32)
        q_xyzw = robot.data.root_quat_w[0].cpu().numpy().astype(np.float32)
        # Measured 6142ed18: identity spawn quat is [0,0,0,1], i.e. xyzw
        # in this Isaac Lab build, not wxyz. Convert before gravity obs.
        quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]],
                        dtype=np.float32)
        w, x, y, z = quat
        gravity = np.array([2*(x*z - w*y), 2*(y*z + w*x),
                            1 - 2*(x*x + y*y)], dtype=np.float32) * -1.0
        ang_vel = robot.data.root_ang_vel_b[0].cpu().numpy().astype(np.float32)
        cmd_vx = vx if s >= 100 else 0.0  # 2s settle after spawn
        obs = np.concatenate([ang_vel, gravity, [cmd_vx, 0.0, 0.0],
                              (q - DEFAULT_POS)[POLICY_TO_MJ],
                              qd[POLICY_TO_MJ] * DOF_VEL_SCALE, last_action])
        obs = np.clip(obs, -CLIP, CLIP).astype(np.float32)
        history = (np.repeat(obs[None], HISTORY, axis=0) if history is None
                   else np.vstack([history[1:], obs[None]]))
        with torch.inference_mode():
            action = actor(torch.from_numpy(
                history.reshape(-1).astype(np.float32)).cuda()).cpu().numpy()
        action = np.clip(action, -CLIP, CLIP).astype(np.float32)
        last_action = action.copy()
        action_mj = np.zeros(len(JOINTS), dtype=np.float32)
        action_mj[POLICY_TO_MJ] = action
        action_mj[ARM_FIX_JOINT] -= ARM_FIX_OFFSET
        scale = np.zeros(len(JOINTS), dtype=np.float32)
        scale[POLICY_TO_MJ] = ACTION_SCALE
        filtered += ACTION_FILTER * (DEFAULT_POS + action_mj * scale - filtered)
        target = torch.zeros_like(robot.data.joint_pos)
        target[0, idx] = torch.from_numpy(filtered).cuda()
        robot.set_joint_position_target(target)
        for _ in range(10):
            scene.write_data_to_sim()
            sim.step(render=False)
        scene.update(0.02)
        gz = float(gravity[2])
        if gz < -0.85:
            upright_steps += 1
        elif gz > -0.5 and fall_time is None:
            fall_time = round(s * 0.02, 2)
        if s % 50 == 0 or s == steps - 1:
            rp = robot.data.root_pos_w[0].cpu().numpy()
            bp = robot.data.body_pos_w[0, trunk_i].cpu().numpy()
            row = {"t": round(s * 0.02, 2), "root": [round(float(v), 3) for v in rp],
                   "trunk": [round(float(v), 3) for v in bp],
                   "gravity_z": round(gz, 3),
                   "quat_wxyz": [round(float(v), 3) for v in quat]}
            diag.append(row)
            print("diag:", row, flush=True)
        if s % 2 == 0:
            frame = antioch.capture_viewport()
            if frame is not None:
                rgb = np.asarray(frame)[:, :, :3]
                if 10.0 <= float(rgb.mean()) <= 220.0:
                    video.append(rgb.copy())
                    frames += 1
            logger.scalar("root_z", float(robot.data.root_pos_w[0, 2]))
    if video:
        import imageio.v2 as imageio
        path = os.path.join(ROOT, "k1_walk.mp4")
        imageio.mimsave(path, video, fps=25)
        run.add_artifact(path)
    pos = robot.data.root_pos_w[0].cpu().numpy()
    trunk = robot.data.body_pos_w[0, trunk_i].cpu().numpy()
    run.add_result("final_pos", [round(float(v), 3) for v in pos])
    run.add_result("final_trunk_pos", [round(float(v), 3) for v in trunk])
    run.add_result("fall_time_s", fall_time)
    run.add_result("upright_frac", round(upright_steps / max(steps, 1), 3))
    run.add_result("diag", diag)
    run.add_result("review_frames", frames)
    # root_pos_w z proved unreliable (cd611c46: z=1.022 while video shows
    # the robot lying on the ground), so upright is gravity-based.
    run.check("robot stayed upright", fall_time is None,
              detail=f"fall_time={fall_time} upright_frac={upright_steps/max(steps,1):.3f} trunk={trunk.round(3).tolist()}")
    disp = float((trunk[0] ** 2 + trunk[1] ** 2) ** 0.5)
    run.check("robot moved", disp > 0.2 or vx == 0,
              detail=f"trunk xy displacement={disp:.3f} trunk={trunk.round(3).tolist()}")
