"""K1 LiDAR raycaster in Isaac Lab (priority 3, 2026-12-29).

RayCasterCfg lidar pattern on the trunk (head height), mesh targets =
ground plane + ball. Walk policy drives toward a size-3 ball; point
clouds saved as .npz/.ply + top-down PNG. Ball-hit check: returns
within 0.2 m of the true ball center (privileged check only).
"""
from __future__ import annotations
import os, sys
import antioch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


@antioch.scenario(tags=["smoke"])
def k1_lidar(run: antioch.ScenarioRun,
             vx: float = antioch.param(0.5, ge=0.0, le=1.0),
             seconds: float = antioch.param(8.0, ge=2.0, le=30.0),
             ball_x: float = antioch.param(2.0, ge=0.5, le=4.0),
             ball_y: float = antioch.param(0.5, ge=-1.5, le=1.5)) -> None:
    import numpy as np
    import torch
    from k1_contract import (JOINTS, DEFAULT_POS, POLICY_TO_MJ, HISTORY,
                             ACTION_SCALE, DOF_VEL_SCALE, ACTION_FILTER,
                             ARM_FIX_JOINT, ARM_FIX_OFFSET, CLIP)
    from k1_scene import build

    sim, scene, robot = build(vx, ball=(ball_x, ball_y, 0.095, 0.3),
                              lidar=True)
    lidar = scene["lidar"]
    lidar_ball = scene["lidar_ball"]
    ball = scene["ball_obj"]
    antioch.capture_viewport()
    idx = [robot.joint_names.index(n) for n in JOINTS]
    trunk_i = robot.body_names.index("trunk")
    actor = torch.jit.load(os.path.join(ROOT, "policies/k1_walk.pt"),
                           map_location="cuda").eval().actor
    history = None
    last_action = np.zeros(len(POLICY_TO_MJ), dtype=np.float32)
    filtered = DEFAULT_POS.copy()
    clouds, stats, ext_frames = [], [], []
    fall_time = None
    steps = int(seconds / 0.02)
    for s in range(steps):
        q = robot.data.joint_pos[0, idx].cpu().numpy().astype(np.float32)
        qd = robot.data.joint_vel[0, idx].cpu().numpy().astype(np.float32)
        q_xyzw = robot.data.root_quat_w[0].cpu().numpy().astype(np.float32)
        quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]],
                        dtype=np.float32)
        w, x, y, z = quat
        gravity = np.array([2*(x*z-w*y), 2*(y*z+w*x),
                            1-2*(x*x+y*y)], dtype=np.float32) * -1.0
        ang_vel = robot.data.root_ang_vel_b[0].cpu().numpy().astype(np.float32)
        cmd_vx = vx if s >= 100 else 0.0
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
        # keep the lidar ball-mesh on the physical ball
        import omni.usd
        from pxr import Gf, UsdGeom
        bp = ball.data.root_pos_w[0].cpu().numpy()
        prim = omni.usd.get_context().get_stage().GetPrimAtPath(
            "/World/BallMesh")
        UsdGeom.Xformable(prim).GetOrderedXformOps()[0].Set(
            Gf.Vec3d(float(bp[0]), float(bp[1]), float(bp[2])))
        if gravity[2] > -0.5 and fall_time is None:
            fall_time = round(s * 0.02, 2)
        if s % 25 == 0:  # 2 Hz scans
            hits = np.vstack([lidar.data.ray_hits_w[0].cpu().numpy(),
                              lidar_ball.data.ray_hits_w[0].cpu().numpy()]).astype(np.float32)
            finite = np.isfinite(hits).all(axis=1)
            pts = hits[finite]
            ball_pos = ball.data.root_pos_w[0].cpu().numpy()
            trunk = robot.data.body_pos_w[0, trunk_i].cpu().numpy()
            d_ball = (np.linalg.norm(pts - ball_pos, axis=1)
                      if len(pts) else np.array([]))
            row = {"t": round(s * 0.02, 2),
                   "trunk": [round(float(v), 3) for v in trunk],
                   "rays": int(len(hits)), "hits": int(finite.sum()),
                   "hit_frac": round(float(finite.mean()), 3),
                   "ball_hits_0.2m": int((d_ball < 0.2).sum()) if len(pts) else 0,
                   "nearest_m": round(float(np.min(
                       np.linalg.norm(pts - trunk, axis=1))), 3) if len(pts) else None,
                   "z_min": round(float(pts[:, 2].min()), 3) if len(pts) else None,
                   "z_max": round(float(pts[:, 2].max()), 3) if len(pts) else None}
            stats.append(row)
            clouds.append(pts.copy())
            print("lidar", row, flush=True)
        if s % 2 == 0:
            frame = antioch.capture_viewport()
            if frame is not None:
                rgb = np.asarray(frame)[:, :, :3]
                if 10.0 <= float(rgb.mean()) <= 220.0:
                    ext_frames.append(rgb.copy())
    import imageio.v2 as imageio
    if ext_frames:
        path = os.path.join(ROOT, "lidar_external.mp4")
        imageio.mimsave(path, ext_frames, fps=25)
        run.add_artifact(path)
    if clouds:
        path = os.path.join(ROOT, "lidar_clouds.npz")
        np.savez_compressed(path, **{f"scan_{i}": c
                                     for i, c in enumerate(clouds)},
                            stats=np.array([str(r) for r in stats]))
        run.add_artifact(path)
        # PLY + top-down PNG of the scan with most ball hits
        best = max(range(len(clouds)),
                   key=lambda i: stats[i]["ball_hits_0.2m"])
        pts = clouds[best]
        path = os.path.join(ROOT, "lidar_best_scan.ply")
        with open(path, "w") as f:
            f.write("ply\nformat ascii 1.0\n"
                    f"element vertex {len(pts)}\n"
                    "property float x\nproperty float y\nproperty float z\n"
                    "end_header\n")
            for p in pts:
                f.write(f"{p[0]:.3f} {p[1]:.3f} {p[2]:.3f}\n")
        run.add_artifact(path)
        img = np.full((480, 720, 3), 20, dtype=np.uint8)
        def px(x, y):
            return int((x + 5.4) / 10.8 * 719), int((3.6 - y) / 7.2 * 479)
        for p in pts:
            cx, cy = px(p[0], p[1])
            if 0 <= cx < 720 and 0 <= cy < 480:
                img[max(cy-1, 0):cy+2, max(cx-1, 0):cx+2] = (0, 255, 180)
        cx, cy = px(ball_x, ball_y)
        img[max(cy-4, 0):cy+5, max(cx-4, 0):cx+5] = (255, 140, 0)
        path = os.path.join(ROOT, "lidar_topdown.png")
        imageio.imwrite(path, img)
        run.add_artifact(path)
    max_ball = max((r["ball_hits_0.2m"] for r in stats), default=0)
    mean_hit = float(np.mean([r["hit_frac"] for r in stats])) if stats else 0
    run.add_result("scans", len(clouds))
    run.add_result("fall_time_s", fall_time)
    run.add_result("max_ball_hits", int(max_ball))
    run.add_result("mean_hit_frac", round(mean_hit, 3))
    run.add_result("stats", stats)
    run.check("lidar returns", mean_hit > 0.15,
              detail=f"mean hit frac {mean_hit:.3f} over {len(clouds)} scans")
    run.check("ball in point cloud", max_ball > 0,
              detail=f"max ball hits within 0.2 m: {max_ball}")
    run.check("robot stayed upright", fall_time is None,
              detail=f"fall_time={fall_time}")
