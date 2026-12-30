# Isaac Sim K1 soccer (`isaac/`)

Isaac Sim / Isaac Lab port of the MuJoCo `booster/sim3v3` prototype:
six Booster K1 humanoids playing scripted 3v3 soccer on a 9×6 m field,
with egocentric RGB/depth camera and LiDAR raycasting on one robot.
Built 2026-12-28/29 so we can develop perception (camera/LiDAR) in the
same simulator the policies run in, instead of privileged state only.

This is a draft branch for review. Strategy and perception are still
scripted/privileged (see Known gaps); the learned parts are the
locomotion and kick policies below.

## What plugs in

| Layer | Now | Later |
|---|---|---|
| Locomotion | Booster `k1_walk.pt` (TorchScript, loads directly) | fine-tuned walk |
| Kicking | gated aim kick `k1_kick_aim.pt` (Yanhao's PR #10 checkpoint, aim ±15°), early handoff back to the walk policy at clip frame 68; optional BKick dribble/kick (`use_dribble`) | size-3/4 retrain |
| Recovery | optional B-Human slow get-up (`use_getup`): fallen robots get up instead of resetting | fast get-up / real-robot validation |
| Perception | privileged simulator state for strategy; ego camera + LiDAR recorded as artifacts | ball detection / localization from ego RGB/depth + LiDAR |
| Strategy | role state machines (chaser / support / goalie) calling drop-in skills, ported from `booster/sim3v3` | learned / tuned plays |
| Referee | goal + out-of-bounds detection, kickoff resets, same metrics JSON as MuJoCo | GameController client |

Strategies (per team): `aggressive`, `balanced`, `defensive`,
`passing`, `pressing` — same parameters as the MuJoCo version.

## Layout

- `src/k1_3v3.py` — the 3v3 match scenario: 6 K1 articulations in one
  env, blue/red team tint, fidelity field (turf, lines, goals/nets),
  strategy/referee/metrics port, gated kick with walk handoff,
  optional ego camera + LiDAR on `t0_chaser`.
- `src/k1_scene.py` — single-K1 walk scene + the fidelity field builder.
- `src/k1_kick.py` — single-K1 kick scenario (walk-up, settle, gated
  kick, recover) used for kick-table parity checks.
- `src/k1_camera.py` — egocentric camera scenario (head RealSense link).
- `src/k1_lidar.py` — LiDAR raycaster scenario.
- `src/k1_skills.py` — B-Human slow get-up sequencer + BKick
  dribble/kick controllers (see provenance below), pure numpy over
  measured state, returning (target, kp, kd) in MJCF order.
- `src/k1_skills_smoke.py` — single-robot get-up smoke (4 orientations
  × seeds: lie down, get up, walk) and dribble smoke (walk to ball,
  dribble, BKick).
- `compose_sidebyside.py` — field | ego RGB | ego depth | LiDAR
  top-down composite video from a match's artifacts.
- `src/k1_contract.py` — joint order, default pose, KP/KD/effort limits
  the walk policy was trained with (single source; do not drift).
- `antioch.yaml` / `Dockerfile` — Antioch project (`isaac-lab-3.0`
  engine image, RTX PRO 6000).
- `policies/k1_kick_aim.pt` — aim-kick checkpoint, committed here
  because it is not on `main` yet (it lives on PR #10). The walk
  policy, kick motions, and K1 meshes already exist under `booster/`
  and are copied in by `setup_assets.sh` rather than duplicated.
- `assets/K1/K1_22dof.xml` — MJCF used for the Isaac articulation
  import (matches the geometry the policies trained with; the URDF
  foot is a full mesh and breaks parity).

## Run

```sh
cd isaac
./setup_assets.sh        # copies walk policy, motions, meshes from ../booster

# 3v3 match with ego camera + LiDAR (180 s sim ≈ 27 min wall on Antioch;
# the 45m timeout matters — the 15m default kills 180 s matches)
antioch scenario run k1_3v3 --timeout 45m \
  --set duration=180 --set seed=5 \
  --set strategy_a=passing --set strategy_b=pressing \
  --set ego=true --set lidar=true --detach

# Get-up + dribble in the match (each alone, or both)
antioch scenario run k1_3v3 --timeout 45m --set duration=180 \
  --set seed=5 --set use_getup=true --set use_dribble=true --detach

# Single-robot checks
antioch scenario run k1_getup_smoke --timeout 30m
antioch scenario run k1_dribble_smoke --timeout 30m
antioch scenario run k1_walk --set vx=0.5 --set seconds=20
antioch scenario run k1_kick --set aim_deg=0 --set ball_radius=0.095
antioch scenario run k1_ego_camera
antioch scenario run k1_lidar
```

Locally this needs an Isaac Lab 3.0 install with a CUDA GPU; the
scenario files are Antioch scenarios, so Antioch is the supported
route for now.

Useful `k1_3v3` parameters: `duration`, `seed`, `strategy_a/b`,
`ego`, `lidar`, `handoff_frame` (default 68), `aim_bias_deg`
(default 21, see below), `kick_lockout_s`, `shot_power` / `pass_power`,
`lineup_gate_m` / `heading_gate_rad`, `goalie_clear_r`,
`use_getup` / `use_dribble` (default off = reset + gated aim kick).

Artifacts per match: `isaac3v3.mp4` (field view), `isaac3v3.json`
(score, per-robot kicks/passes/falls, event log, per-kick strike
instrumentation), and with sensors on: `ego_rgb.mp4`, `ego_depth.mp4`,
`lidar_clouds.npz`.

## Get-up and dribble skills (2026-12-29)

Two teammate skills integrated behind flags, each alone and together:

- **Get-up** (`use_getup`): B-Human's RoboCup 2026 slow get-up network
  with Yanhao's sequencer from `k1-getup` (prepare pose → slow net,
  limp 2 s between tries, 3 tries then reset; the fast net is excluded
  because it pushes off the head). B-Human PD gains during get-up
  (ankle pitch at 50% stiffness), Booster gains restored after.
  Weights converted ONNX → `policies/bhuman/K1_getup_weights.npz`
  (plain ELU MLP; no onnxruntime in the Isaac container). Original
  ONNX, `License.md`, and `UPSTREAM.txt` are in `policies/bhuman/` —
  B-Human's BSD-style license with acknowledgment; declare it in the
  TDP. Smoke (Antioch, 4 orientations × 3 seeds): **12/12 up in one
  try (4.5–5.0 s) and walked 0.5 m/s for 3 s**.
- **Dribble/kick** (`use_dribble`): `k1_bkick_dribble_v0.pt` (Yanhao)
  and `k1_bkick_plus_v1.pt` (Gustavo) chained per Clayton's
  `skill_chain.py` on `k1-walk-dribble-kick`: walk to 1.25 m of the
  ball, dribble toward the pass/shot target, BKick when in range,
  0.2 s target/gain blending at walk↔ball-skill switches, gait phase
  seeded from the airborne leg. 59-in/13-out, 12 leg joints + gait
  frequency, B-Human gains. Trained on a size-4 ball; the match uses
  size-3, so transfer is part of what the A/B measures. Smoke
  (3 seeds, size-3): **3/3 dribbled >2 m with the ball ~0.5 m away,
  no falls, BKick 5.8–6.3 m/s within ~4° of target**.

Match metrics gain `getup_attempts/success/time`, `dribble_touches`,
and `bkicks` per robot, plus `getup_start/done/help`, `dribble_start`,
and `bkick` events. A/B matrix (baseline / +getup / +dribble / +both,
seeds 5 and 7, ego+LiDAR on seed 7) is the adoption test; results
land in the experiment ledger, not here, until they settle.

## Sensors

- **Ego camera**: `TiledCamera` 320×240 RGB + depth at the
  `head_realsense_rgb_link` (+0.12 m forward), on `t0_chaser`.
  Verified: ball correctly placed in frame, depth finite.
- **LiDAR**: `RayCaster`, 32 channels, vertical −30°…+10°, ±180°
  azimuth at 2°, trunk-mounted. Two sensors (ground/field mesh and a
  visual ball mesh — the warp raycaster rejects sphere prims, and
  takes one mesh per sensor). Verified: ball returns within 0.2 m,
  point clouds saved as `lidar_clouds.npz` (360 scans per 180 s match).

## Current metrics (2026-12-29, Antioch)

Single-seed 180 s matches, passing vs pressing unless noted. MuJoCo
reference: 600 s rotations run ~13 kicks+passes, ~9 falls, ~52–62 m
ball travel per 180 s, ~12 out-of-bounds per 600 s.

- First 3v3 (60 s): 0–1, 8 kicks, 2 falls. With ego+LiDAR (60 s):
  0–0, 8 kicks, 1 fall, 750 ego frames, 120 LiDAR scans.
- 180 s, ego+LiDAR: **1–0, 8 kicks / 7 passes / 6 falls / 4 OOB,
  ball 63.2 m** — at/above MuJoCo parity per minute.
- Kick: size-3 ball strike 3.36 m/s (MuJoCo 3.5–3.7), upright after
  the frame-68 walk handoff; aim −15°/0° pass, +15° still falls.
  There is a systematic ~+21° aim bias in Isaac, compensated in the
  strategy (`aim_bias_deg`); an A/B showed the bias is not the main
  out-of-bounds driver.
- Remaining parity gaps: out-of-bounds (8–11 per 180 s vs MuJoCo's
  ~12 per 600 s) and falls. Softer shot/pass power (0.85/0.6) cut
  OOB 12 → 7 in one seed; a 2.5 s kick lockout halves mid-kick
  contamination (opponents settling into the ball) and cleans strike
  direction (median error 28.6° → 16.7°) at some kick-volume cost.
  Both are candidates, not yet defaults — single-seed results.

## Known gaps

- Strategy still reads privileged state; ego/LiDAR are recorded, not
  yet in the loop. Next step is ball detection from ego RGB/depth.
- Get-up is B-Human's network via Yanhao's sequencer, validated in
  Isaac smoke (12/12) and MuJoCo (385/400), not yet on the real robot.
  With `use_getup` off, fallen robots still reset to home.
- Aim kick is limited to the trained ±15° and was trained on a size-1
  ball; size-3/4 retrain is future work.
- Physics is the bottleneck: `physics_dt=0.002`, ~8.5× slower than
  real time for a 6-robot match on an RTX PRO 6000.
- LiDAR raycast targets are ground + ball only; field posts and other
  robots are not yet raycast meshes.

## Next steps

1. Tight kick-gate A/B (lineup 0.10 m / heading 0.15 rad) and adopt
   lockout/power defaults from multi-seed results.
2. Ball detection from ego RGB/depth replacing privileged ball state
   for `t0_chaser`, then all robots.
3. LiDAR targets for posts/robots; localization from LiDAR + field lines.
4. Adopt get-up/dribble defaults from the A/B matrix; GameController
   referee.
