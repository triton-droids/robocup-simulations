# K1 kick: the gap between simulation and the real robot

State on 2027-01-01. It compares the kick's training environment (`booster/k1_mjlab/`) with recordings
of the Booster K1 from about 2026-12-31. The soccer code named here is on the branch `k1-platform-adapter`
(#11), not yet on `main`.

**The biggest gap is in ball perception, not the motors.** Next come the ground, ankle tracking and motor
heating. The other leg joints that were compared match the simulation fairly well.

## Overview

| Area | Training simulation | Real robot | Gap | Status |
|---|---|---|---|---|
| Ball position | No jumps of this kind | Occasional single detections about 0.5 m off, mostly too near | **Largest** | The tracker waits for a second detection to confirm; the source is not fixed |
| Ball speed | True value plus random noise | Lags, starts too low, spikes to about ±4 m/s on wrong detections | **Largest** | Spikes reduced; the lag remains |
| Ball range | Accurate value plus noise | Booster's depth image is wrong, by a factor that changes | Large | Needs a test with a tape measure |
| Detection rate | 20–30 Hz | 4–5 Hz (CPU) | Large | Faster on the NPU, which is not in use yet: see below |
| Detection delay | 0–0.15 s | Median about 0.37 s (CPU) | Looks large, little effect | Image timestamps are right; in MuJoCo up to 0.4 s did no measurable harm |
| Losing sight of the ball | Does not match the robot | Often lost near the feet | Large | Ball search and the rules that end a kick were changed |
| Ground | Kick trained only on a flat floor | Polished floor; competition uses 20–30 mm turf | **Unknown, high risk** | Friction and turf not measured |
| Ankle pitch tracking error | 0.05–0.06 rad | About 0.10 rad | Medium to large | Cause unknown; the robot data includes kicks, so it needs a walking-only recording |
| Gait phase at kick start | Hits from any phase | Tends to miss when started in one short phase | Medium | That phase is avoided (`still_avoid_phase`); based on 14 kicks, effect not confirmed |
| Motor heating | Not modeled | A hip roll motor overheated while standing, and the robot fell | Medium | Protection added on the robot side; not in training |
| Knee tracking error | 0.17–0.20 rad | 0.17 rad | Small | None needed |
| Command-to-motor delay | 0–18 ms | About 8 ms | Small | None needed |

The fixes of 2027-01-01 were checked in simulation, on recordings or with injected faults, **not on the robot**.

## The NPU is not in use yet

The soccer stack starts with the CPU settings (`k1_vision_lab_int8.yaml`), and the logs of the robot sessions
say `Football detector on cpu`. On the NPU the detector reached 10–14 Hz, with a ball age of about 0.2 s.
With the NPU held at TURBO clocks the robot hung in 3 of about 11 runs. With moderate clocks 12 of 12 starts of
60 s passed, but without walking, kicking or recording. The cause of the hangs is not proven.

## Simulated success needs perception errors

Without perception errors the simulated K1 hits nearly every still ball, while the real one sometimes misses.
Similar failures appeared in MuJoCo only after realistic wrong detections were added:

| Good kicks with 15 % wrong detections | Before the fixes | After the fixes |
|---|---|---|
| Still ball | 47 % | 70 % |
| Rolling ball | 34 % | 54 % |

"The fixes" are the second detection that the tracker, the behavior tree and the end of a kick now wait for.
15 % is deliberately harsh: most recordings have 0–6 %. **A success rate without perception errors is no evidence
that a kick is ready for the robot.**

## How to close the gap

1. **Collect robot data:** the ball at tape-measured distances (0.5, 1.0, 1.5, 2.0 m), a walking-only recording,
   and foot friction. Check the new changes in the same session.
2. **Fix the ball range:** use the ball's size or the ground geometry instead of the depth image.
3. **Prove the NPU** with walking, kicking and recording, one added at a time, before relying on its rate.
4. **Then retrain the kick** with wrong detections, speed lag, the real detection rate and ball loss. Train on
   turf separately.

Retraining before step 2 would only teach the policy to adapt to a faulty sensor.
