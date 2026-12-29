# sim3v3 — scripted K1 3v3 soccer in MuJoCo

Six Booster K1 humanoids playing 3v3 against each other in plain
MuJoCo, plugging in existing policies for locomotion and kicking,
with a different scripted strategy per team. Built 2026-12-27/29
(Gus's suggestion) as the fast strategy/skills sandbox; the Isaac Sim
port with egocentric camera + LiDAR lives on the `rylen/isaac-3v3`
branch under `isaac/`.

Draft for review. Based on PR #10's head for the aim-kick checkpoint
(`k1_kick_aim.pt` is not on `main` yet).

## What plugs in

| Layer | Now | Later |
|---|---|---|
| Locomotion | Booster `k1_walk.pt` via `policy_multi.RobotPolicy` | fine-tuned walk |
| Kicking | gated `k1_kick_aim.pt` (Yanhao, PR #10), aim set by strategy (±15°) | size-3/4 retrain |
| Perception | privileged MuJoCo state | ball detection + localization (Isaac branch) |
| Strategy | role state machines: chaser / support / goalie | learned / tuned plays |
| Referee | goal + out-of-bounds detection, kickoff resets | GameController client |

## Architecture

- `game.py` — scene, referee, strategy. One shared `MjData`, 2×3 K1s
  attached with name prefixes on a 9×6 m turf field (lines, goals at
  x=±4.5 with 1.6 m mouth, nets, blue/red team tint), FIFA size-3
  ball (r=0.095 m, 0.3 kg). Role state machines pick targets;
  possession, contain/marking, sideline shepherding (aim infield near
  the touchline), shoot-bias (pass only if support is ahead), goalie
  clearance (ball within 1.4 m of the goalie is cleared upfield at
  pass power), and an anti-stall gate relaxation (if nobody can line
  up a kick, the lineup gate widens after 12 s) all live here.
- `policy_multi.py` — `k1_walk.py` generalized to per-robot
  qpos/qvel/ctrl offsets. Runs the walk actor, the gated kick
  sequence (settle → stance check → kick clip → recover), kick power
  scaling (1.0 shot / 0.7 pass), and a recovery damper: past ~30°
  tilt it cancels any kick and damps toward the default pose instead
  of flailing (placeholder until a trained get-up lands). Unlike the
  single-robot runner it never teleports the ball — the kick actor
  sees the ball where play put it.
- `skills.py` — the drop-in skill interface. Strategy code calls
  skills, never policies directly:
  - `walk_to(x, y, face_yaw, speed, forward_only)` → velocity command
    (head-on ball approach: lateral movement far from the ball,
    head-on contact near it)
  - `kick(aim_rad)` / `pass_to(teammate_xy)` → gated kick policy,
    aim clamped to the trained ±15°
  - `get_up()` → not yet available for K1 (Yanhao's `k1-getup`)
- `../scenarios/sim3v3.py` — Antioch scenario wrapper: renders
  `sim3v3.mp4` + Rerun telemetry, writes `sim3v3.json` metrics.

Fallen robots reset to home after 3 s (get-up unknown; resets are
counted in the metrics). A NaN guard resets any robot whose
qacc/ctrl goes non-finite so one bad contact cannot kill a match.

## Strategies

Assign per team to compare (`--strategy-a passing --strategy-b pressing`):

- `aggressive` — support pushes up, goalie high, fast chase
- `balanced` — support mid, goalie home-ish
- `defensive` — support holds, goalie home, slower chase, contain
- `passing` — support offers a pass lane, chaser passes within range
- `pressing` — contain/marking, goalie mid

## Run

Antioch scenario (the mjlab image has the kick-clip deps):

```sh
antioch scenario run sim3v3 --set per_team=3 --set duration=600 \
  --set strategy_a=passing --set strategy_b=pressing --set seed=0 --detach
```

Or directly with the mjlab python:

```sh
PYTHONPATH=booster $MJLAB_PYTHON -m sim3v3.game \
  --duration 600 --strategy-a passing --strategy-b pressing \
  --seed 0 --out runs/sim3v3
```

Output `sim3v3.json`: score, ball travel, per-robot
kicks/passes/falls/resets, event log (kick/pass/fall/goal/
out-of-bounds/stall_relax/nan_reset). `sim3v3.mp4` is the field view.

## Current metrics (2026-12-28/29, Antioch)

600 s matches, mixed strategy pairings, 6-match rotations:

- Typical rotation: 3–7 goals, ~270–300 kicks (incl. ~105–110
  passes), ~165–185 falls, ~60–85 out-of-bounds, ball travel
  ~52–62 m per 180 s.
- Passing teams score and fall least; aggressive falls roughly once
  per kick. Goalie clearance took goalie kicks from 0 in every early
  rotation to 12 in the first rotation with it.
- Kick-table context (single robot): standing aim-kick success
  98.8% at aim ±15° (ball 4.41 m/s), size-3/4 ball hit rate 100%,
  approach speed dominates walk-stop-kick (keep final approach
  ≤0.5 m/s, ideally 0.25). 40 ms action delay is catastrophic —
  relevant for sim-to-real, not for this sim.
- One fix worth knowing: the kick aim observation is `aim / 45°` in
  training; feeding raw radians gave the policy a 3×-too-large aim.
  Fixed in `policy_multi.py`.

## Known gaps

- Privileged perception: no ball detection/localization yet (that is
  the Isaac branch's job, with ego camera + LiDAR).
- No trained get-up: falls reset to home. No robot-robot avoidance
  beyond physics collisions and contain positioning.
- Kick aim limited to the trained ±15°; larger direction changes
  need turning before the kick. Soft passes are power-scaled shots,
  not a trained pass.
- The anti-stall gate relaxation fires ~20×/match, so it is
  effectively part of the lineup gate; a cleaner gate/servo is
  future work.
- No GameController integration yet.
