"""Single-robot smokes for B-Human slow get-up and BKick dribble in
Isaac (2026-12-29, Rylen: implement each alone and together in the
validation sim). Provenance/license: see k1_skills.py header.

    antioch scenario run k1_getup_smoke --timeout 30m
    antioch scenario run k1_dribble_smoke --timeout 30m
"""
from __future__ import annotations
import json, math, os, sys
import antioch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))


def _shared(use_getup=False, use_dribble=False):
    import torch
    from k1_kick import load_clip
    from k1_3v3 import BALL_R
    clip, clip_root, offset, strike = load_clip(BALL_R)
    shared = {"clip": clip, "clip_root": clip_root,
              "clip_frames": int(clip["joint_pos"].shape[0]),
              "clip_dx": 0.0, "handoff_frame": 68,
              "actor": torch.jit.load(os.path.join(
                  ROOT, "policies/k1_walk.pt"),
                  map_location="cuda").eval().actor,
              "kick_w": {}}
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
    return shared


def _writer(name, fps=12):
    import imageio.v2 as imageio
    path = os.path.join(ROOT, name)
    return imageio.get_writer(path, fps=fps), path


def _step(sim, scene, player, cmd, ball_pos, ball_vel, writer=None,
          frame_i=[0]):
    player.refresh()
    player.step_policy(cmd, ball_pos, ball_vel)
    scene.write_data_to_sim()
    for sub in range(10):
        sim.step(render=False)
    scene.update(0.02)
    frame_i[0] += 1
    if writer is not None and frame_i[0] % 4 == 0:
        import numpy as np
        frame = antioch.capture_viewport()
        if frame is not None:
            rgb = np.asarray(frame)[:, :, :3]
            if 10.0 <= float(rgb.mean()) <= 220.0:
                writer.append_data(rgb.copy())


@antioch.scenario(tags=["smoke"])
def k1_getup_smoke(run: antioch.ScenarioRun,
                   seeds: int = antioch.param(3, ge=1, le=5)) -> None:
    """4 orientations x seeds: lie down limp, slow get-up, walk 0.5."""
    import numpy as np
    import torch
    from k1_3v3 import build_3v3, Player
    from k1_skills import STAND_POSE, LIMP_KD

    sim, scene, arts = build_3v3([("t0_chaser", 0.0, 0.0, 0.0)])
    ball = scene["ball_obj"]
    ball.write_root_pose_to_sim(torch.tensor(
        [[3.5, 2.5, 0.095, 1, 0, 0, 0]], dtype=torch.float32, device="cuda"))
    antioch.capture_viewport()
    shared = _shared(use_getup=True)
    player = Player("t0_chaser", 0, "chaser", (0.0, 0.0, 0.0),
                    arts[0], shared)
    writer, vpath = _writer("getup_smoke.mp4")
    ball_pos = np.array([3.5, 2.5, 0.095], np.float32)
    ball_vel = np.zeros(3, np.float32)
    results = []
    # (axis, angle deg) like bhuman_getup.lie_down starts
    starts = {"front": ((0, 1, 0), 90), "back": ((0, 1, 0), -90),
              "left": ((1, 0, 0), -90), "right": ((1, 0, 0), 90)}

    def quat_mul(a, b):  # xyzw
        ax, ay, az, aw = a; bx, by, bz, bw = b
        return (aw*bx + ax*bw + ay*bz - az*by,
                aw*by - ax*bz + ay*bw + az*bx,
                aw*bz + ax*by - ay*bx + az*bw,
                aw*bw - ax*bx - ay*by - az*bz)

    for seed in range(seeds):
        rng = np.random.default_rng(100 + seed)
        for name, (axis, deg) in starts.items():
            yaw = rng.uniform(-math.pi, math.pi)
            q_yaw = (0, 0, math.sin(yaw/2), math.cos(yaw/2))
            a = math.radians(deg)
            q_tilt = (axis[0]*math.sin(a/2), axis[1]*math.sin(a/2),
                      axis[2]*math.sin(a/2), math.cos(a/2))
            q = quat_mul(q_yaw, q_tilt)
            # root z: trunk offset +1.0 along body z is horizontal when
            # lying, so root z ~ trunk height above floor.
            pose = torch.tensor([[0.0, 0.0, 0.35, *q]],
                                dtype=torch.float32, device="cuda")
            player.art.write_root_pose_to_sim(pose)
            player.art.write_root_velocity_to_sim(
                torch.zeros(1, 6, dtype=torch.float32, device="cuda"))
            jp = torch.zeros_like(player.art.data.joint_pos)
            q0 = np.clip(STAND_POSE + rng.uniform(-0.4, 0.4, 22),
                         -1.5, 1.5).astype(np.float32)
            jp[0, player.idx] = torch.from_numpy(q0).cuda()
            player.art.write_joint_state_to_sim(
                jp, torch.zeros_like(player.art.data.joint_vel))
            player.skill, player.history = None, None
            player.filtered = q0.copy()
            # limp settle 1.5 s (kp=0, limp kd)
            player._write_gains(np.zeros(22, np.float32), LIMP_KD)
            for _ in range(75):
                player.refresh()
                player.filtered = player.art.data.joint_pos[
                    0, player.idx].cpu().numpy().astype(np.float32)
                player._write_target()
                scene.write_data_to_sim()
                for sub in range(10):
                    sim.step(render=False)
                scene.update(0.02)
            player.refresh()
            side_gz = round(player.gz, 2)
            player.start_getup()
            t = 0.0
            while player.getup.state not in ("done", "help") and t < 25:
                _step(sim, scene, player, (0, 0, 0), ball_pos, ball_vel,
                      writer)
                t += 0.02
            up = player.getup.state == "done"
            walked, disp = False, 0.0
            if up:
                player.skill = None
                player.history = None
                from k1_contract import KP, KD
                player._write_gains(KP, KD)
                player.refresh()
                start_xy = player.pos.copy()
                fell = False
                for i in range(50 + 150):  # stand 1 s, walk 0.5 3 s
                    cmd = (0, 0, 0) if i < 50 else (0.5, 0, 0)
                    _step(sim, scene, player, cmd, ball_pos, ball_vel,
                          writer)
                    if player.gz > -0.5:
                        fell = True
                        break
                player.refresh()
                disp = float(np.linalg.norm(player.pos - start_xy))
                walked = (not fell) and disp > 0.8
            row = {"seed": seed, "start": name, "gz_down": side_gz,
                   "up": bool(up), "tries": player.getup.tries,
                   "time_s": round(player.getup.time, 2),
                   "gave_up": list(player.getup.gave_up),
                   "walked": bool(walked), "walk_disp_m": round(disp, 2)}
            results.append(row)
            print("GETUP", row, flush=True)
    writer.close()
    run.add_artifact(vpath)
    path = os.path.join(ROOT, "getup_smoke.json")
    json.dump(results, open(path, "w"), indent=2)
    run.add_artifact(path)
    n_up = sum(r["up"] and r["walked"] for r in results)
    run.add_result("getup_up_walked", f"{n_up}/{len(results)}")
    run.add_result("trials", results)
    run.check("getup majority up+walked", n_up >= len(results) * 2 // 3,
              detail=f"{n_up}/{len(results)} up and walked")


@antioch.scenario(tags=["smoke"])
def k1_dribble_smoke(run: antioch.ScenarioRun,
                     seeds: int = antioch.param(3, ge=1, le=5)) -> None:
    """Walk to ball, BKick dribble toward +x goal, BKick kick.
    Size-3 ball (trained size-4)."""
    import numpy as np
    import torch
    from k1_3v3 import build_3v3, Player, goto, BALL_R

    sim, scene, arts = build_3v3([("t0_chaser", -2.0, 0.0, 0.0)])
    ball = scene["ball_obj"]
    antioch.capture_viewport()
    shared = _shared(use_dribble=True)
    player = Player("t0_chaser", 0, "chaser", (-2.0, 0.0, 0.0),
                    arts[0], shared)
    writer, vpath = _writer("dribble_smoke.mp4")
    results = []
    for seed in range(seeds):
        rng = np.random.default_rng(200 + seed)
        ball0 = np.array([-0.8 + rng.uniform(-0.2, 0.2),
                          rng.uniform(-0.4, 0.4)])
        player.reset_home()
        ball.write_root_pose_to_sim(torch.tensor(
            [[ball0[0], ball0[1], BALL_R, 1, 0, 0, 0]],
            dtype=torch.float32, device="cuda"))
        ball.write_root_velocity_to_sim(
            torch.zeros(1, 6, dtype=torch.float32, device="cuda"))
        goal = np.array([4.5, 0.0])
        touches, last_touch, prox, steps_drib = 0, -9.0, [], 0
        prev_vel = np.zeros(2)
        fell = False
        t = 0.0
        kick_speed = kick_dir_err = None
        for i in range(int(25 / 0.02)):
            player.refresh()
            bp = ball.data.root_pos_w[0].cpu().numpy().astype(np.float32)
            bv = ball.data.root_lin_vel_w[0].cpu().numpy().astype(np.float32)
            want = math.atan2(goal[1] - bp[1], goal[0] - bp[0])
            player.ball_want = want
            dist = float(np.linalg.norm(player.pos - bp[:2]))
            speed = float(np.linalg.norm(bv[:2]))
            if player.gz > -0.5:
                fell = True
                break
            if player.skill != "ball" and dist < 1.25 and speed < 1.5 \
                    and t > 1.0:
                player.start_ball("dribble", t)
                print(f"seed{seed} dribble start t={t:.1f} dist={dist:.2f}",
                      flush=True)
            if player.skill == "ball":
                steps_drib += 1
                prox.append(dist)
                if (float(np.linalg.norm(bv[:2] - prev_vel)) > 0.35
                        and dist < 0.7 and t - last_touch > 0.25):
                    touches += 1
                    last_touch = t
                if player.ball_skill == "dribble" and (
                        bp[0] > 1.5 or t - player.ball_since > 6.0):
                    player.ball_skill = "kick"
                    player.bkick_at = t
                    print(f"seed{seed} bkick t={t:.1f} ball={bp[:2]}",
                          flush=True)
                elif player.ball_skill == "kick" and speed > 1.5:
                    kick_speed = round(speed, 2)
                    kick_dir_err = round(math.degrees(
                        math.atan2(bv[1], bv[0]) - want), 1)
                    # follow through 1 s then stop
                    for _ in range(50):
                        _step(sim, scene, player, (0, 0, 0), bp, bv, writer)
                    break
                elif dist > 1.9:
                    player.stop_ball()
            cmd = goto(player, bp[:2] - 0.45 * np.array(
                [math.cos(want), math.sin(want)]), want, 0.8, [])
            if t < 1.0:
                cmd = (0.0, 0.0, 0.0)
            _step(sim, scene, player, cmd, bp, bv, writer)
            prev_vel = bv[:2].copy()
            t += 0.02
        bp = ball.data.root_pos_w[0].cpu().numpy()
        row = {"seed": seed, "ball_start": ball0.round(2).tolist(),
               "ball_end": bp[:2].round(2).tolist(),
               "ball_progress_m": round(float(bp[0] - ball0[0]), 2),
               "touches": touches, "fell": bool(fell),
               "dribble_prox_mean_m": round(float(np.mean(prox)), 2)
               if prox else None,
               "dribble_prox_frac_1p2": round(float(np.mean(
                   np.array(prox) < 1.2)), 2) if prox else None,
               "kick_speed": kick_speed, "kick_dir_err_deg": kick_dir_err,
               "time_s": round(t, 1)}
        results.append(row)
        print("DRIBBLE", row, flush=True)
    writer.close()
    run.add_artifact(vpath)
    path = os.path.join(ROOT, "dribble_smoke.json")
    json.dump(results, open(path, "w"), indent=2)
    run.add_artifact(path)
    ok = sum(1 for r in results if not r["fell"]
             and r["ball_progress_m"] > 1.5) 
    run.add_result("dribble_ok", f"{ok}/{len(results)}")
    run.add_result("trials", results)
    run.check("dribble progresses without fall", ok >= 1,
              detail=f"{ok}/{len(results)} progressed >1.5 m, no fall")
