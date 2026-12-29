"""K1 gated kick in Isaac Lab: ball + goal posts, aim policy port.

Ports booster/sim3v3/policy_multi.py kick path (clip reference obs,
gated MLP) to Isaac state. Clip: kick_R_p000_t01_swing15 (the clip
k1_kick_aim.pt was trained on, per booster/README.md).
P1-equivalent default: size-1 ball r=0.077 m=0.2, aim 0, standing.
"""
from __future__ import annotations
import math, os, sys
import antioch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
FUTURE = (0, 5, 10, 15)
AIM_REF = math.radians(45.0)


def _qmul(a, b):  # wxyz
    import numpy as np
    aw, ax, ay, az = a; bw, bx, by, bz = b
    return np.array([aw*bw-ax*bx-ay*by-az*bz, aw*bx+ax*bw+ay*bz-az*by,
                     aw*by-ax*bz+ay*bw+az*bx, aw*bz+ax*by-ay*bx+az*bw],
                    dtype=np.float32)


def _qinv(q):
    import numpy as np
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float32) / float(q @ q)


def _qapply(q, v):
    import numpy as np
    return _qmul(_qmul(q, np.array([0, *v], dtype=np.float32)), _qinv(q))[1:]


def _yaw_quat(q):  # wxyz -> yaw-only wxyz
    import numpy as np
    w, x, y, z = q
    yaw = math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    return np.array([math.cos(yaw/2), 0, 0, math.sin(yaw/2)], dtype=np.float32)


def _mat_cols(q):  # rotation matrix first two columns flattened (6,)
    import numpy as np
    w, x, y, z = [float(v) for v in q]
    m = np.array([
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]], dtype=np.float32)
    return m[:, :2].reshape(-1)


def load_clip(ball_radius):
    """Clip arrays + ball offset, mirroring k1_mjlab/kick_clip.py."""
    import numpy as np
    import torch
    data = torch.load(os.path.join(ROOT, "motions/kick_R_p000_t01_swing15.pt"),
                      map_location="cpu", weights_only=True)
    clip = {k: (v.numpy().astype(np.float32) if hasattr(v, "numpy") else v)
            for k, v in data.items()}
    foot = list(data["body_names"]).index("right_ankle_roll_link")
    root = list(data["body_names"]).index("trunk")
    speed = np.linalg.norm(clip["body_lin_vel_w"][:, foot, :2], axis=-1)
    t = int(speed.argmax())
    toe = clip["body_pos_w"][t, foot] + _qapply(
        clip["body_quat_w"][t, foot], np.array([0.116, 0, 0], dtype=np.float32))
    direction = clip["body_lin_vel_w"][t, foot].copy(); direction[2] = 0
    direction = direction / np.linalg.norm(direction)
    ball_w = toe + direction * (0.5 * ball_radius)
    yaw0 = _yaw_quat(clip["body_quat_w"][0, root])
    offset = _qapply(_qinv(yaw0), ball_w - clip["body_pos_w"][0, root])[:2]
    return clip, root, offset, t


@antioch.scenario(tags=["smoke"])
def k1_kick(run: antioch.ScenarioRun,
            aim_deg: float = antioch.param(0.0, ge=-15.0, le=15.0),
            ball_radius: float = antioch.param(0.077, ge=0.05, le=0.12),
            ball_mass: float = antioch.param(0.2, ge=0.05, le=1.0),
            settle_s: float = antioch.param(2.0, ge=0.5, le=5.0),
            recover_s: float = antioch.param(3.0, ge=1.0, le=10.0),
            handoff_frame: int = antioch.param(0, ge=0, le=139),
            no_ball: bool = antioch.param(False),
            kp_scale: float = antioch.param(1.0, ge=0.5, le=3.0),
            action_filter: float = antioch.param(0.8, ge=0.1, le=1.0),
            contact_offset: float = antioch.param(-1.0, ge=-1.0, le=0.1),
            rest_offset: float = antioch.param(-1.0, ge=-1.0, le=0.1),
            ball_ghost: bool = antioch.param(False),
            ball_friction: float = antioch.param(0.8, ge=0.0, le=2.0),
            ball_restitution: float = antioch.param(0.4, ge=0.0, le=1.0)) -> None:
    """Stand, gated aim kick at a physical ball, recover. Video artifact."""
    import numpy as np
    import torch
    from k1_contract import (JOINTS, DEFAULT_POS, POLICY_TO_MJ, HISTORY,
                             ACTION_SCALE, DOF_VEL_SCALE, ACTION_FILTER,
                             ARM_FIX_JOINT, ARM_FIX_OFFSET, CLIP,
                             KP, KD, EFFORT_LIMIT)
    from k1_scene import build

    clip, trunk_clip_i, offset, strike_frame = load_clip(ball_radius)
    num_frames = clip["joint_pos"].shape[0]
    print(f"clip frames={num_frames} strike={strike_frame} "
          f"ball_offset_b={offset.tolist()}", flush=True)
    # handoff_frame>0: hand back to the walk policy at that clip frame
    # (strike=61) instead of riding the clip to 139. no_ball parks the
    # ball 3 m away: isolates balance/tracking from ball-contact reaction.
    sim, scene, robot = build(
        0.0, ball=(float(offset[0]) + (3.0 if no_ball else 0.0),
                   float(offset[1]), ball_radius, ball_mass),
        kp_scale=kp_scale,
        ball_ghost=ball_ghost, ball_friction=ball_friction,
        ball_restitution=ball_restitution,
        contact_offset=None if contact_offset < 0 else contact_offset,
        rest_offset=None if rest_offset < 0 else rest_offset)
    ball = scene["ball_obj"]
    antioch.capture_viewport()
    idx = [robot.joint_names.index(n) for n in JOINTS]
    trunk_i = robot.body_names.index("trunk")
    weights = torch.load(os.path.join(ROOT, "policies/k1_kick_aim.pt"),
                         map_location="cpu", weights_only=False)["actor_state_dict"]
    w = {k: v.float().cuda() for k, v in weights.items()}

    history = None
    last_action = np.zeros(len(POLICY_TO_MJ), dtype=np.float32)
    filtered = DEFAULT_POS.copy()
    align_quat = None
    ball_start = None
    ball_max_speed = 0.0
    ball_max_vel = None
    fall_time = None
    video = []
    settle_steps = int(settle_s / 0.02)
    # Stance gate (k1_mjlab/stance_gate.py): kick only from clip-like feet
    # stagger (tol 0.07 m); else restep vx 0.4 for 0.6 s, ramp 1 s, settle
    # 1 s, recheck, max 4 resteps. Swing15 falls from staggered stances.
    feet_i = [robot.body_names.index(b) for b in
              ("left_ankle_roll_link", "right_ankle_roll_link")]
    names = list(load_clip.__globals__.get("_names", []))
    import torch as _t
    _d = _t.load(os.path.join(ROOT, "motions/kick_R_p000_t01_swing15.pt"),
                 map_location="cpu", weights_only=True)
    _bn = list(_d["body_names"])
    _lp = clip["body_pos_w"][0, _bn.index("left_ankle_roll_link")]
    _rp = clip["body_pos_w"][0, _bn.index("right_ankle_roll_link")]
    _q = clip["body_quat_w"][0, trunk_clip_i]
    _yaw = math.atan2(2*(_q[0]*_q[3]+_q[1]*_q[2]), 1-2*(_q[2]**2+_q[3]**2))
    clip_dx = float(math.cos(_yaw)*(_lp[0]-_rp[0]) + math.sin(_yaw)*(_lp[1]-_rp[1]))
    print(f"clip stance_dx={clip_dx:.3f}", flush=True)
    phase, phase_step, resteps, clip_t = "settle", 0, 0, 0
    stance_err = None
    diag = []  # foot-contact / effort-saturation trace (21:35 check)
    sat_steps = 0
    diag_steps = 0
    total = settle_steps + 4 * 130 + num_frames + int(recover_s / 0.02) + 50
    s = -1
    while True:
        s += 1
        if s >= total or phase == "done":
            break
        if phase == "settle" and phase_step >= settle_steps:
            phase, phase_step = "gate", 0
        if phase == "gate":
            lp = robot.data.body_pos_w[0, feet_i[0]].cpu().numpy()
            rp = robot.data.body_pos_w[0, feet_i[1]].cpu().numpy()
            q_xyzw0 = robot.data.root_quat_w[0].cpu().numpy()
            yaw = math.atan2(2*(q_xyzw0[3]*q_xyzw0[2]+q_xyzw0[0]*q_xyzw0[1]),
                             1-2*(q_xyzw0[1]**2+q_xyzw0[2]**2))
            dx = float(math.cos(yaw)*(lp[0]-rp[0]) + math.sin(yaw)*(lp[1]-rp[1]))
            stance_err = dx - clip_dx
            print(f"stance check dx={dx:.3f} err={stance_err:.3f} resteps={resteps}",
                  flush=True)
            if abs(stance_err) <= 0.07 or resteps >= 4:
                phase, phase_step, clip_t = "kick", 0, 0
            else:
                resteps += 1
                phase, phase_step = "restep", 0
        cmd_vx = 0.0
        if phase == "restep":
            t = phase_step * 0.02
            cmd_vx = 0.4 if t < 0.6 else max(0.4 * (1 - (t - 0.6) / 1.0), 0.0)
            if t >= 2.6:
                phase, phase_step = "gate", 0
                continue
        if phase == "kick" and (clip_t >= num_frames
                                or (handoff_frame and clip_t >= handoff_frame)):
            phase, phase_step = "recover", 0
        if phase == "recover" and phase_step >= int(recover_s / 0.02):
            break
        phase_step += 1
        q = robot.data.joint_pos[0, idx].cpu().numpy().astype(np.float32)
        qd = robot.data.joint_vel[0, idx].cpu().numpy().astype(np.float32)
        q_xyzw = robot.data.root_quat_w[0].cpu().numpy().astype(np.float32)
        quat = np.array([q_xyzw[3], q_xyzw[0], q_xyzw[1], q_xyzw[2]],
                        dtype=np.float32)  # xyzw -> wxyz (measured 6142ed18)
        wq, x, y, z = quat
        gravity = np.array([2*(x*z-wq*y), 2*(y*z+wq*x),
                            1-2*(x*x+y*y)], dtype=np.float32) * -1.0
        ang_vel = robot.data.root_ang_vel_b[0].cpu().numpy().astype(np.float32)
        trunk = robot.data.body_pos_w[0, trunk_i].cpu().numpy().astype(np.float32)
        ball_pos = ball.data.root_pos_w[0].cpu().numpy().astype(np.float32)
        ball_vel = ball.data.root_lin_vel_w[0].cpu().numpy().astype(np.float32)

        if phase == "kick" and clip_t == 0:
            clip_yaw = _yaw_quat(clip["body_quat_w"][0, trunk_clip_i])
            align_quat = _qmul(_yaw_quat(quat), _qinv(clip_yaw))
            # Place ball at exact clip strike offset from trunk heading.
            target = trunk.copy()
            target[:2] += _qapply(_yaw_quat(quat),
                                  np.array([offset[0], offset[1], 0],
                                           dtype=np.float32))[:2]
            if no_ball:
                target[0] += 3.0
            target[2] = ball_radius
            pose = torch.tensor([[*target, 1.0, 0.0, 0.0, 0.0]],
                                dtype=torch.float32, device="cuda")
            ball.write_root_pose_to_sim(pose)
            ball.write_root_velocity_to_sim(
                torch.zeros(1, 6, dtype=torch.float32, device="cuda"))
            ball_start = target.copy()
            print(f"kick start trunk={trunk.tolist()} ball={target.tolist()}",
                  flush=True)

        obs = np.concatenate([ang_vel, gravity, [cmd_vx, 0.0, 0.0],
                              (q - DEFAULT_POS)[POLICY_TO_MJ],
                              qd[POLICY_TO_MJ] * DOF_VEL_SCALE, last_action])
        obs = np.clip(obs, -CLIP, CLIP).astype(np.float32)
        history = (np.repeat(obs[None], HISTORY, axis=0) if history is None
                   else np.vstack([history[1:], obs[None]]))
        hist_t = torch.from_numpy(history.reshape(-1).astype(np.float32)).cuda()
        with torch.inference_mode():
            if phase == "kick":
                frames = [min(clip_t + k, num_frames - 1) for k in FUTURE]
                ref_jp = np.concatenate([
                    clip["joint_pos"][f][POLICY_TO_MJ] - DEFAULT_POS[POLICY_TO_MJ]
                    for f in frames])
                inv = _qinv(quat)
                ref_ori = np.concatenate([
                    _mat_cols(_qmul(inv, _qmul(
                        align_quat, clip["body_quat_w"][f, trunk_clip_i])))
                    for f in frames])
                ref_jv = clip["joint_vel"][frames[0]][POLICY_TO_MJ] * DOF_VEL_SCALE
                ball_b = _qapply(inv, ball_pos - trunk)
                aim = np.array([math.radians(aim_deg) / AIM_REF, 0.0],
                               dtype=np.float32)
                kick_obs = torch.from_numpy(np.concatenate(
                    [ref_jp, ref_ori, ref_jv, ball_b, aim]).astype(np.float32)).cuda()
                h = hist_t @ w["mlp.0.loco.weight"].T + w["mlp.0.loco.bias"]
                h = h + kick_obs @ w["mlp.0.kick.weight"].T + w["mlp.0.kick_bias"]
                for i in (2, 4, 6):
                    h = torch.nn.functional.elu(h) @ w[f"mlp.{i}.weight"].T + w[f"mlp.{i}.bias"]
                action = h.cpu().numpy()
            else:
                action = None  # walk actor loaded lazily below
        if action is None:
            if not hasattr(k1_kick, "_actor"):
                k1_kick._actor = torch.jit.load(
                    os.path.join(ROOT, "policies/k1_walk.pt"),
                    map_location="cuda").eval().actor
            with torch.inference_mode():
                action = k1_kick._actor(hist_t).cpu().numpy()
        action = np.clip(action, -CLIP, CLIP).astype(np.float32)
        last_action = action.copy()
        action_mj = np.zeros(len(JOINTS), dtype=np.float32)
        action_mj[POLICY_TO_MJ] = action
        action_mj[ARM_FIX_JOINT] -= ARM_FIX_OFFSET
        scale = np.zeros(len(JOINTS), dtype=np.float32)
        scale[POLICY_TO_MJ] = ACTION_SCALE
        filtered += action_filter * (DEFAULT_POS + action_mj * scale - filtered)
        target_q = torch.zeros_like(robot.data.joint_pos)
        target_q[0, idx] = torch.from_numpy(filtered).cuda()
        robot.set_joint_position_target(target_q)
        for _ in range(10):
            scene.write_data_to_sim()
            sim.step(render=False)
        scene.update(0.02)
        if phase == "kick":
            clip_t += 1

        speed = float(np.linalg.norm(ball_vel[:2]))
        if phase != "settle" and speed > ball_max_speed:
            ball_max_speed, ball_max_vel = speed, ball_vel.copy()
        if gravity[2] > -0.5 and fall_time is None:
            fall_time = round(s * 0.02, 2)
        if phase == "kick" and clip_t in (1, 31, 62, 91, 121):
            f = clip_t - 1
            err = q[POLICY_TO_MJ] - clip["joint_pos"][f][POLICY_TO_MJ]
            print(f"track frame={f} joint_err_rms={float((err**2).mean()**0.5):.3f} "
                  f"max={float(abs(err).max()):.3f} trunk={trunk.round(3).tolist()} "
                  f"clip_trunk={clip['body_pos_w'][f, trunk_clip_i].round(3).tolist()}",
                  flush=True)
        if phase in ("kick", "recover"):
            # PD torque the implicit actuators are asked for, vs effort
            # limits: saturation here = policy asks more than Isaac gives.
            tau = KP * (filtered - q) - KD * qd
            sat = np.abs(tau) >= EFFORT_LIMIT
            diag_steps += 1
            sat_steps += int(sat.any())
            if s % 5 == 0:
                feet = robot.data.body_pos_w[0, feet_i].cpu().numpy()
                row = {"t": round(s * 0.02, 2), "phase": phase,
                       "clip_t": int(clip_t) if phase == "kick" else None,
                       "gz": round(float(gravity[2]), 3),
                       "trunk": [round(float(v), 3) for v in trunk],
                       "foot_z": [round(float(v), 3) for v in feet[:, 2]],
                       "foot_xy": [[round(float(a), 3) for a in f[:2]]
                                   for f in feet],
                       "max_qd": round(float(np.abs(qd).max()), 2),
                       "sat_joints": [JOINTS[i] for i in np.where(sat)[0]],
                       "tau_max_ratio": round(float(
                           (np.abs(tau) / EFFORT_LIMIT).max()), 2)}
                diag.append(row)
                print("fdiag", row, flush=True)
        if s % 25 == 0:
            print(f"diag t={s*0.02:.2f} phase={phase} trunk={trunk.round(3).tolist()} "
                  f"gz={gravity[2]:.3f} ball={ball_pos.round(3).tolist()} "
                  f"ball_v={ball_vel.round(2).tolist()}", flush=True)
        if s % 2 == 0:
            frame = antioch.capture_viewport()
            if frame is not None:
                rgb = np.asarray(frame)[:, :, :3]
                if 10.0 <= float(rgb.mean()) <= 220.0:
                    video.append(rgb.copy())

    ball_end = ball.data.root_pos_w[0].cpu().numpy()
    trunk_end = robot.data.body_pos_w[0, trunk_i].cpu().numpy()
    if video:
        import imageio.v2 as imageio
        path = os.path.join(ROOT, "k1_kick.mp4")
        imageio.mimsave(path, video, fps=25)
        run.add_artifact(path)
    disp = ball_end[:2] - (ball_start[:2] if ball_start is not None else ball_end[:2])
    dir_err = None
    if ball_max_vel is not None and ball_max_speed > 0.1:
        dir_err = round(math.degrees(math.atan2(float(ball_max_vel[1]),
                                                float(ball_max_vel[0])))
                        - aim_deg, 2)
    run.add_result("clip_frames", int(num_frames))
    run.add_result("strike_frame", int(strike_frame))
    run.add_result("ball_offset_b", [round(float(v), 3) for v in offset])
    run.add_result("ball_start", None if ball_start is None
                   else [round(float(v), 3) for v in ball_start])
    run.add_result("ball_end", [round(float(v), 3) for v in ball_end])
    run.add_result("ball_displacement_m", round(float(np.linalg.norm(disp)), 3))
    run.add_result("ball_max_speed_ms", round(ball_max_speed, 3))
    run.add_result("ball_dir_error_deg", dir_err)
    run.add_result("fall_time_s", fall_time)
    run.add_result("stance_err_m", None if stance_err is None else round(float(stance_err), 3))
    run.add_result("resteps", int(resteps))
    run.add_result("diag_sat_frac", round(sat_steps / max(diag_steps, 1), 3))
    run.add_result("diag", diag)
    run.add_result("final_trunk_pos", [round(float(v), 3) for v in trunk_end])
    run.add_result("handoff_frame", int(handoff_frame))
    run.add_result("no_ball", bool(no_ball))
    run.add_result("kp_scale", float(kp_scale))
    run.add_result("action_filter", float(action_filter))
    run.check("ball was struck", no_ball or ball_ghost or ball_max_speed > 1.0,
              detail=f"max ball speed {ball_max_speed:.2f} m/s, disp {np.linalg.norm(disp):.2f} m")
    run.check("robot stayed upright", fall_time is None,
              detail=f"fall_time={fall_time} trunk={trunk_end.round(3).tolist()}")
