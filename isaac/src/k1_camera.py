"""K1 egocentric camera in Isaac Lab (step 5, 2026-12-28).

Camera at the MJCF head_realsense_rgb_link frame, RGB + depth while the
walk policy drives toward a size-3 ball. Probe scenario first: MJCF->USD
prim hierarchy is importer-defined, so list the real prim paths before
attaching a sensor to a guessed one.
"""
from __future__ import annotations
import math, os, sys
import antioch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


@antioch.scenario(tags=["smoke"])
def k1_prim_probe(run: antioch.ScenarioRun) -> None:
    """List USD prim paths for head/camera links after MJCF import."""
    from k1_scene import build
    sim, scene, robot = build(0.0, ball=(2.0, 0.0, 0.095, 0.3))
    import omni.usd
    stage = omni.usd.get_context().get_stage()
    paths = [str(p.GetPath()) for p in stage.Traverse()]
    hits = [p for p in paths if "head" in p or "realsense" in p
            or "trunk" in p or "K1" in p or "Ball" in p or "Ground" in p]
    for p in hits:
        print("prim", p, flush=True)
    print("body_names", robot.body_names, flush=True)
    run.add_result("prim_paths_head_trunk_k1", hits[:200])
    run.add_result("body_names", list(robot.body_names))
    run.check("head_realsense prim found",
              any("head_realsense" in p for p in paths),
              detail=f"{len(paths)} prims total")


@antioch.scenario(tags=["smoke"])
def k1_ego_camera(run: antioch.ScenarioRun,
                  vx: float = antioch.param(0.5, ge=0.0, le=1.0),
                  seconds: float = antioch.param(8.0, ge=2.0, le=30.0),
                  ball_x: float = antioch.param(2.0, ge=0.5, le=4.0),
                  ball_y: float = antioch.param(0.0, ge=-1.5, le=1.5)) -> None:
    """Walk toward a size-3 ball, egocentric RGB+depth at RealSense frame.

    Ball is orange (1.0, 0.45, 0.0): orange-pixel count/centroid is the
    ball-visibility check; depth finite fraction + median is the depth
    check. Artifacts: ego_rgb.mp4, ego_depth.mp4, external mp4, PNGs.
    """
    import numpy as np
    import torch
    from k1_contract import (JOINTS, DEFAULT_POS, POLICY_TO_MJ, HISTORY,
                             ACTION_SCALE, DOF_VEL_SCALE, ACTION_FILTER,
                             ARM_FIX_JOINT, ARM_FIX_OFFSET, CLIP)
    from k1_scene import build

    sim, scene, robot = build(vx, ball=(ball_x, ball_y, 0.095, 0.3),
                              camera=True)
    cam = scene["ego_camera"]
    antioch.capture_viewport()
    idx = [robot.joint_names.index(n) for n in JOINTS]
    trunk_i = robot.body_names.index("trunk")
    head_i = robot.body_names.index("head_realsense_rgb_link")
    actor = torch.jit.load(os.path.join(ROOT, "policies/k1_walk.pt"),
                           map_location="cuda").eval().actor
    history = None
    last_action = np.zeros(len(POLICY_TO_MJ), dtype=np.float32)
    filtered = DEFAULT_POS.copy()
    rgb_frames, depth_frames, ext_frames, stats = [], [], [], []
    fall_time = None
    steps = int(seconds / 0.02)
    for s in range(steps):
        q = robot.data.joint_pos[0, idx].cpu().numpy().astype(np.float32)
        qd = robot.data.joint_vel[0, idx].cpu().numpy().astype(np.float32)
        q_xyzw = robot.data.root_quat_w[0].cpu().numpy().astype(np.float32)
        quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]],
                        dtype=np.float32)
        w, x, y, z = quat
        gravity = np.array([2*(x*z - w*y), 2*(y*z + w*x),
                            1 - 2*(x*x + y*y)], dtype=np.float32) * -1.0
        ang_vel = robot.data.root_ang_vel_b[0].cpu().numpy().astype(np.float32)
        cmd_vx = vx if s >= 100 else 0.0  # 2 s settle, as k1_walk 53c6dafb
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
        for sub in range(10):
            scene.write_data_to_sim()
            sim.step(render=(sub == 9))
        scene.update(0.02)
        if gravity[2] > -0.5 and fall_time is None:
            fall_time = round(s * 0.02, 2)
        if s % 2 == 0:
            out = cam.data.output
            rgb = out["rgb"][0].cpu().numpy()
            depth = out["distance_to_image_plane"][0].cpu().numpy()
            if rgb.dtype != np.uint8:
                rgb = np.clip(rgb, 0, 255).astype(np.uint8)
            rgb = rgb[:, :, :3]
            # Measured inversion (8ad028b8): forward-facing config
            # returns the image rotated 180 deg (ball at top, posts
            # hanging). Roll both axes back; depth gets the same roll
            # below so rgb/depth stay registered.
            rgb = rgb[::-1, ::-1].copy()
            depth = np.asarray(depth)[::-1, ::-1].copy()
            depth2 = np.asarray(depth, dtype=np.float32)
            if depth2.ndim == 3:
                depth2 = depth2[:, :, 0]
            finite = np.isfinite(depth2) & (depth2 > 0) & (depth2 < 30)
            # Orange ball (diffuse 1.0/0.55/0.1, MuJoCo): under Isaac
            # sun+dome it renders yellow-orange (9465794c: 0 px with
            # the old r>g+40 gate). Turf has g>r, lines g~b, so
            # r>=g and g>b+50 separates the ball from both.
            r = rgb[:, :, 0].astype(int)
            g = rgb[:, :, 1].astype(int)
            b = rgb[:, :, 2].astype(int)
            orange = (r > 170) & (g > 100) & (r >= g) & (g > b + 50)
            ys, xs = np.where(orange)
            trunk = robot.data.body_pos_w[0, trunk_i].cpu().numpy()
            head = robot.data.body_pos_w[0, head_i].cpu().numpy()
            row = {"t": round(s * 0.02, 2),
                   "trunk": [round(float(v), 3) for v in trunk],
                   "head": [round(float(v), 3) for v in head],
                   "rgb_mean": round(float(rgb.mean()), 1),
                   "depth_finite_frac": round(float(finite.mean()), 3),
                   "depth_median_m": round(float(np.median(depth2[finite])), 3)
                   if finite.any() else None,
                   "orange_px": int(orange.sum()),
                   "orange_centroid": [round(float(xs.mean()), 1),
                                       round(float(ys.mean()), 1)]
                   if len(xs) else None}
            stats.append(row)
            rgb_frames.append(rgb.copy())
            dvis = np.clip(depth2 / 6.0, 0, 1)
            dvis = np.where(finite, dvis, 1.0)
            depth_frames.append(
                (np.repeat((255 * (1 - dvis))[:, :, None], 3, axis=2)
                 .astype(np.uint8)))
            frame = antioch.capture_viewport()
            if frame is not None:
                frgb = np.asarray(frame)[:, :, :3]
                if 10.0 <= float(frgb.mean()) <= 220.0:
                    ext_frames.append(frgb.copy())
            if s % 50 == 0:
                print("ego", row, flush=True)
                try:
                    print("cam_pos_w", cam.data.pos_w[0].cpu().numpy()
                          .round(3).tolist(), "cam_quat_w",
                          cam.data.quat_w_world[0].cpu().numpy()
                          .round(3).tolist(), flush=True)
                except Exception as e:
                    print("cam pose unavailable", type(e).__name__, e,
                          flush=True)
    import imageio.v2 as imageio
    for name, frames in (("ego_rgb.mp4", rgb_frames),
                         ("ego_depth.mp4", depth_frames),
                         ("external.mp4", ext_frames)):
        if frames:
            path = os.path.join(ROOT, name)
            imageio.mimsave(path, frames, fps=25)
            run.add_artifact(path)
    for label, i in (("first", 0), ("mid", len(rgb_frames) // 2),
                     ("last", len(rgb_frames) - 1)):
        if rgb_frames:
            path = os.path.join(ROOT, f"ego_rgb_{label}.png")
            imageio.imwrite(path, rgb_frames[i])
            run.add_artifact(path)
    trunk = robot.data.body_pos_w[0, trunk_i].cpu().numpy()
    max_orange = max((r["orange_px"] for r in stats), default=0)
    run.add_result("frames", len(rgb_frames))
    run.add_result("fall_time_s", fall_time)
    run.add_result("final_trunk_pos", [round(float(v), 3) for v in trunk])
    run.add_result("max_orange_px", int(max_orange))
    run.add_result("stats_every_1s", stats[::25])
    run.check("ego frames captured", len(rgb_frames) > 50,
              detail=f"{len(rgb_frames)} rgb/depth frames 320x240")
    run.check("depth finite", bool(stats) and
              stats[-1]["depth_finite_frac"] > 0.8 and
              (stats[-1]["depth_median_m"] or 0) > 0.3,
              detail=f"last finite frac {stats[-1]['depth_finite_frac'] if stats else None} "
                     f"median {stats[-1]['depth_median_m'] if stats else None} m "
                     "(sky/inf pixels are the non-finite remainder)")
    run.check("ball visible in ego rgb", max_orange > 20,
              detail=f"max orange px {max_orange}")
    run.check("robot stayed upright", fall_time is None,
              detail=f"fall_time={fall_time} trunk={trunk.round(3).tolist()}")
