# Booster K1

Work on the Booster K1 for RoboCup: start from Booster's own walking policy and
train a kick from it.

The aim is RoboCup 2027 (Humanoid Soccer League, Middle division); see
[../docs/robocup-2027-qualification.md](../docs/robocup-2027-qualification.md). The Middle
division plays with a FIFA size 3 or 4 ball on 20–30 mm artificial turf. The kick below
was trained with a size 1 ball on a flat floor.

## Contents

| Path | What it is | Source |
|---|---|---|
| `assets/K1/K1_22dof.xml` + `meshes/` | K1 MuJoCo model, 22 joints | `booster_assets` (BSD-3), see `UPSTREAM.txt` |
| `policies/k1_walk.pt` | Booster's pre-trained K1 walking policy (TorchScript) | `booster_deploy` (Apache-2.0), see `UPSTREAM.txt` |
| `policies/k1_kick.pt` | The current kick policy (gated: walk part = `k1_walk.pt`), on clip `kick_R_p000_t01_swing15` | ours, see `policies/UPSTREAM.txt` |
| `policies/k1_kick_aim.pt` | The aimed kick: same clip, follows the aim input (±15°); needs the ball seen through the kick, so not the default | ours, see `policies/UPSTREAM.txt` |
| `policies/k1_kick_v1.pt`, `*_critic*.pt` | The first kick (clip `kick_R_p000_t01`) and the critics training starts from | ours |
| `policies/bhuman/*.onnx` | B-Human's K1 walk, kicks and get-up (RoboCup 2026), to compare with ours | B-Human (their license), see `policies/bhuman/UPSTREAM.txt` |
| `bhuman_k1.py` | Runs B-Human's networks in MuJoCo, fed as their robot code feeds them | ours, from B-Human's `WalkingEngine.cpp` |
| `bhuman_getup.py` | Runs B-Human's get-up (fast, then slow) in MuJoCo and hands over to their walk; success table or video | ours, from B-Human's `GetUpEngine.cpp` |
| `deploy_sim.py` | Rehearses a `booster_deploy` task in MuJoCo, headless, with the robot's code path; `--hang` welds the trunk (gantry), `--lying` starts on the floor, `--track` prints per-joint tracking and torque | ours |
| `walk_robustness.py` | Booster's walk against B-Human's under latency, friction, mass, gain, push and sensor errors | ours |
| `k1_ankle.py` | The real ankle's two-motor linkage as torque limits (80 % of peak): table from Booster's parallel model, numpy and torch; `--report` | ours |
| `sysid/record.py` | Runs on the robot: records `/low_state` and `/joint_ctrl` (subscribes only) for system identification | ours |
| `sysid/fit.py` | Fits armature, damping, friction, kp scale per joint and the latency to a recording; `--write-mjcf` | ours |
| `k1_contract.py` | The policy contract: joint order, default pose, gains, scales | ours, from `booster_deploy` |
| `k1_walk.py` | Runs `k1_walk.pt` in MuJoCo with no dependency on `booster_deploy` | ours |
| `k1_export.py` | Exports a kick policy and its clip for the robot (TorchScript + npz, no mjlab needed) | ours |
| `k1_mjlab/` | The K1 as an mjlab training environment, and critic training for `k1_walk.pt` | ours |
| `motions/*.pt` | Retargeted K1 kick clips (50 Hz), made from our own videos | ours, `~/UCSD/droid/models` (`kick.sh`) |
| `tests/` | Checks that `k1_mjlab` matches the contract and `k1_walk.py`, and the `booster_deploy` tasks in MuJoCo | ours |
| `booster_deploy/` | Submodule: our fork of Booster's deployment code, runs policies on the robot | `triton-droids/booster_deploy` (Apache-2.0), forked at `7bb1462`, our work on branch `k1-kick` |
| `ros/` | ROS 2 platform packages (`booster_sdk_client`, `booster_platform_adapter`) bridging `triton-droids/embedded` to Booster's high-level API, plus `sdk_backend:=mujoco` simulated K1 — see [ros/booster_platform_adapter/README.md](ros/booster_platform_adapter/README.md) | ours (moved from `triton-droids/embedded`) |

After cloning, fetch the submodule with `git submodule update --init booster/booster_deploy`.
`git submodule update --remote booster/booster_deploy` moves it to the latest `k1-kick`.

The files copied from Booster are unchanged. Each folder's `UPSTREAM.txt` names
the upstream commit, so later changes upstream can be compared with `git diff`.

## Unified K1 workspace (`booster/scripts/k1_workspace.sh`)

This repository is completely self-contained for Booster K1 via two git submodules:
- `booster/humanoid_universal/` (`triton-droids/humanoid_universal` — 12 cross-platform universal ROS 2 packages)
- `booster/booster_deploy/` (`triton-droids/booster_deploy` — `K1_walk_rough_v1.onnx`, `K1_kick_rolling_v1.onnx`, `K1_getup.onnx`)
- `booster/ros/` (plug-and-play K1 packages: `booster_sdk_client`, `booster_platform_adapter`, `booster_k1_vision`)

```bash
git clone --recursive -b k1-platform-adapter https://github.com/triton-droids/robocup-simulations.git
cd robocup-simulations
booster/scripts/k1_workspace.sh build --sequential           # Universal + all 3 K1 ROS pkgs -> booster/ws/
booster/scripts/k1_workspace.sh launch rl_soccer             # Auto-routes platform=booster_k1 (uses booster_k1_vision R3 INT8)
booster/scripts/k1_workspace.sh deploy k1_soccer_bt_kick_v1  # Or k1_soccer_bt_ours_v1 / k1_bhuman_getup
```

## Run the walking policy

```bash
uv venv booster/.venv --python 3.11
uv pip install --python booster/.venv/bin/python torch mujoco numpy imageio imageio-ffmpeg
```

```bash
booster/.venv/bin/python booster/k1_walk.py                                # headless, prints tracking
booster/.venv/bin/python booster/k1_walk.py --video runs/videos/k1_walk.mp4
booster/.venv/bin/python booster/k1_walk.py --viewer                       # type "vx vy wz" + Enter
```

## Watch the kick in MuJoCo

```bash
booster/view_kick.sh                    # policies/k1_kick.pt
booster/view_kick.sh <checkpoint.pt>    # another kick policy
```

A MuJoCo window opens; type in the terminal: `1 0 0` + Enter walks at
1 m/s (`vx vy wz`), `k` stops, checks the stance (re-steps if the feet are
staggered, `k1_mjlab/stance_gate.py`), puts a ball in front and kicks, `s`
stops, `q` quits. The script runs `k1_walk.py --viewer --stance-gate --kick`
with mjlab's Python (`mjpython` and its `DYLD_LIBRARY_PATH` on macOS).

A kick policy names the clip it was trained on (key `clip` in the file), and
every tool reads it from there. A training checkpoint (`model_*.pt`) has no
such key: it gets `DEFAULT_KICK_CLIP` (`k1_mjlab/kick.py`), which
`K1_KICK_CLIP=<name in motions/>` overrides. With `--kick` (default
`policies/k1_kick.pt`) `k1_walk.py` also runs headless, e.g. walk 1 m/s for
2.25 s, stop 1 s, gate, kick, as a video:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_walk.py --kick --walk-vx 1.0 --walk-s 2.25 \
    --stance-gate --no-ball --video runs/videos/kick.mp4
```

The headless run walks through standing, 0.5 and 1.0 m/s forward, 0.3 m/s
sideways and a 1.0 rad/s turn. On 2026-12-12 it measured 0.40, 0.93 and 0.27 m/s
and 1.07 rad/s, with no falls.

## Export a kick for the robot

`booster_deploy` runs a TorchScript or ONNX model with one input and one output,
and has no mjlab. `k1_export.py` turns a kick policy and its clip into files
that need only torch and numpy:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_export.py      # policies/k1_kick.pt -> runs/export/
```

- `<policy>_actor.pt`, TorchScript: input 821 values = walk history (690, as
  below) + the kick inputs (129, `k1_mjlab/kick.py`) + the mode one-hot
  (`[1, 0]` walk, `[0, 1]` kick); output 20 actions. In walk mode it is
  `k1_walk.pt` exactly, whatever the kick inputs hold. Its extra file
  `meta.json` names the clip, the layout and the source's sha256.
- `<clip>.npz`: the clip in `booster_deploy`'s `MotionLoader` format, plus
  the ball where the striking foot meets it, the strike frame, the clip's
  starting stance (for the stance gate) and the future frames.

`KickReference` in `k1_export.py` computes the 129 kick inputs from the npz
with torch alone: the reference for the robot-side policy. The tests
(`tests/test_k1_export.py`) check the exported actor against `k1_walk.pt` and
against `k1_walk.py`'s kick network, the npz against `KickClip`, the inputs
against `K1KickPolicy`, and a whole kick run in MuJoCo from the exported files
alone against `K1KickPolicy`.

Open for the robot: the kick reads the ball in the robot's root frame
(`ball_pos_b`). In simulation that comes from the true robot and ball
positions; the robot has neither. It needs a ball position from the camera,
or an estimate from the clip's reference root while the kick plays.

## Policy contract

These are the inputs and outputs any policy must match to run on the K1 through
`booster_deploy`. A kick policy fine-tuned from `k1_walk.pt` has to keep them.

- 50 Hz policy, joint PD at 500 Hz.
- Input: 10 stacked frames of 69 values, oldest first. Each frame holds:
  - base angular velocity (body frame), 3 values;
  - projected gravity, 3;
  - command vx, vy and yaw rate, 3;
  - joint position minus default, 20;
  - joint velocity × 0.1, 20;
  - previous action, 20.
- Output: 20 actions; the head is not driven.
- Target = default + 0.25 × action, with −0.2 on the right elbow pitch action.
  The target is then low-pass filtered with factor 0.8.
- `k1_walk.py` holds the exact joint order, default pose, gains and effort limits.

`k1_walk.py` was checked against Booster's own controller. Fed the same MuJoCo
state at every step, the two gave actions within 3e-6 of each other over 900
steps.

## K1 in mjlab: training a critic for `k1_walk.pt`

`k1_mjlab/` turns the K1 into an mjlab environment that feeds `k1_walk.pt`
exactly what Booster's robot code does. The observation frame matches
`k1_walk.py` within 1e-5. In the environment the policy walks as it does in
plain MuJoCo: 0.95 m/s at a 1.0 m/s command, 0.98 rad/s at a 1.0 rad/s turn,
and no falls.

The first task, `Booster-K1-Walk-Critic`, keeps Booster's actor frozen and
trains only a critic, a value network for our velocity rewards. A later
fine-tune, such as the kick, then starts with an actor that walks and a critic
that already understands walking. Starting it with a random critic would send
the first updates in random directions.

Use mjlab's Python environment from the repository root. Run every command from
the repository root. mjlab is a separate, unmodified checkout at the root (`mjlab/`,
ignored by git) at the revision the Antioch runs used; `k1_mjlab` installs nothing
of its own and runs from source with `PYTHONPATH=booster`. Once, with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/mujocolab/mjlab.git mjlab
git -C mjlab checkout a982b2105607524dd5f3567e12ae6cbc325113de
(cd mjlab && uv sync)                  # mjlab/.venv: torch, mujoco-warp, rsl-rl, ...
```

`bhuman_k1.py` (B-Human's policies) also needs ONNX Runtime; its tests are skipped without it:

```bash
uv pip install --python mjlab/.venv/bin/python onnxruntime
```

This is not one of the ProtoMotions environments (`.venv-mujoco`, `.venv-newton`,
`.venv-isaaclab`) in the top-level README: the two stacks pin different packages.

```bash
export PYTHONPATH=booster MUJOCO_GL=disable
```
```bash
mjlab/.venv/bin/python -m unittest discover -s booster/tests
```
```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.check_walk                 # does k1_walk.pt walk here?
```
```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.train Booster-K1-Walk-Critic \
    --env.scene.num-envs 64 --agent.max-iterations 15 --gpu-ids None  # CPU smoke run, ~25 s
```

The full run uses `--env.scene.num-envs 4096` on a GPU (Antioch), for 500
iterations by default. The result is good when:
- `Mean value loss` falls and levels off;
- `Mean surrogate loss` stays 0 and `Mean action std` stays 0.10, which shows
  the actor is frozen;
- `Episode_Termination/fell_over` stays near 0.

Before training, check what the reward asks for:

```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.reward_audit
```

It runs `k1_walk.pt` and prints each reward term's score per step. A term the
walk already does well on is fine. A term it scores badly on would pull a
fine-tuned policy away from Booster's gait. The posture std was calibrated this
way: first guesses scored 0.40, std set to about 2× Booster's own joint motion
scores 0.80.

To check a trained critic against the real returns (results are not kept in
this README):

```bash
mjlab/.venv/bin/python -m k1_mjlab.scripts.check_critic --checkpoint <run>/model_499.pt
```

A plain-PPO fine-tune of the whole walk (the drift test, removed on 2026-12-18;
see git history) showed that our walk reward does not pin Booster's gait. That
is why the kick trains only its own parameters.

### Kick, phase 1: gated observations and networks

The kick follows the task-gated design of arXiv 2609.38852. Each env is in one
mode, walk or kick:

- The kick observations are multiplied by the kick bit, so they are exactly 0
  in walk mode.
- The network's first layer applies the same gate (`k1_mjlab/gated.py`).
- Booster's 690 walk inputs stay on in both modes.

`make_k1_kick_env_cfg` and `make_k1_kick_rl_cfg` build the environment and the
networks. `tests/test_k1_gated.py` checks that in walk mode the gated actor
equals `k1_walk.pt` and the gated critic equals critic_v1. Rewards are hard-gated the same way (`k1_mjlab/gating.py`): the walk terms
count only in walk mode, unchanged, and the `kick_*` terms only in kick mode.
The ball (`k1_mjlab/ball.py`) is a FIFA size 1 ball, the RoboCup KidSize ball.
In kick mode it is placed where the clip's striking foot hits it; in walk mode
it is parked 100 m away.

### Kick, Stage 2: tracking the clip

As the paper's Stage 2, kick mode is trained on motion tracking only
(`k1_mjlab/kick_rewards.py`: its nine tracking terms, alive, regularization;
no shooting terms). A kick episode lays the clip onto the standing robot,
plays it one frame per step, then hands off to walk mode
(`k1_mjlab/kick.py`). Only the actor's kick parameters are trained, so walk
mode stays Booster's policy (`k1_mjlab/kick_train.py`). Two runs, critic
first:

```bash
# 1. warm the critic, actor frozen
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Critic --env.scene.num-envs 4096
# 2. train the kick; K1_KICK_CRITIC points at step 1's checkpoint
#    (default: booster/policies/k1_kick_critic_warm.pt)
K1_KICK_CRITIC=<model_499.pt> PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick --env.scene.num-envs 4096
```

These two train on `DEFAULT_KICK_CLIP` (`motions/kick_R_p000_t01.pt`);
`K1_KICK_CLIP=<name in motions/>` picks another, e.g.
`kick_R_p000_t01_swing15` (the same kick, its swing 1.5x faster, made with
the retargeting repo's `make_pt.py --swing`; `policies/k1_kick.pt` was
trained on it). To keep a run's result as a policy, copy its checkpoint into
`policies/` with the clip's name under the key `clip`.

### Kick, aimed (paper Stage 3)

Each kick draws an aim in ±15° and puts its target 5 m from the ball, along
the clip's kick direction turned by the aim; the actor sees the aim. Stage 3
adds shooting rewards in kick mode (`SHOOTING_TERMS` in
`k1_mjlab/kick_rewards.py`: ball to target, ball velocity towards it,
predicted miss, foot direction at contact, foot near the ball before it),
their weights ramped from 0 over 2000 iterations. One run, from a Stage 2
policy's actor and critic (`K1_KICK_INIT`; default `policies/k1_kick.pt`),
on that policy's clip:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Aim --env.scene.num-envs 4096
```

`check_kick` reports the aim: shot error, success within 0.5 m / 1.0 m (the
paper's suc@0.5 / suc@1.0) and how closely the ball's direction follows the
aim (aim slope). Give the ball time to roll, e.g. `--walk-seconds 5`.

### Kick for matches: randomized robot, league ball (`Booster-K1-Kick-Match`)

The aimed kick, trained further for the real robot and the real ball. It starts from
`policies/k1_kick_aim.pt`, whose actor and critic it loads, on that policy's clip.
`K1_KICK_INIT` overrides the start. On top of the aimed kick it changes:

- The aim range: ±30° (the aimed kick used ±15°).
- The shooting rewards: at full weight from the start, with no ramp.
- The ball: randomized as in walk, stop, kick (`ball_dr`).
- Blind kicks: half of all kicks (`blind_probability` in `k1_mjlab/kick.py`).
  - The actor is told the ball lies at the clip's nominal spot, relative to the clip's
    reference root: no placement error, and it never moves.
  - That is what the robot can compute with no perception and no state estimate.
  - The critic sees the real ball.
  - Our kick without this training falls after nearly every blind kick (`kick_benchmark.py`).
- The robot: randomized by `add_robot_dr` in `k1_mjlab/env_cfg.py`; the constants are there.
  - Actuator delay of 0–20 ms.
  - Joint friction that brackets the per-joint values fitted on the gantry chirp (the MJCF has none).
  - PD gains ×0.9–1.1.
  - Foot-floor friction of 0.5–1.2. The feet get contact priority so that this value is used.
  - Trunk mass ×0.9–1.15, and the trunk's centre of mass moved by up to 2–3 cm.
  - Encoder bias of ±0.01 rad.
  - Small pushes every 2–4 s.

The ball size is set by `K1_BALL_SIZE`: 1 (default), 3 or 4. The league plays with size 3,
so train this task with `K1_BALL_SIZE=3`. Set it again for every later command that touches
the ball, such as `check_kick` and `kick_table`.

A run is 3000 iterations. To run it on Antioch, follow the setup in the Antioch section below:

```bash
antioch session new --idle-timeout 2h
antioch service exec --no-tty -- bash -c 'cd /workspace/project && export PYTHONPATH=/workspace/project/booster \
    && export K1_BALL_SIZE=3 && mkdir -p runs && $MJLAB_PYTHON -u -m k1_mjlab.scripts.train Booster-K1-Kick-Match \
    --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name match_v1 2>&1 | tee runs/train_match_v1.log'
antioch service cp sim:/workspace/project/logs/rsl_rl/k1_kick_match/<run> runs/antioch/k1_kick_match/<run>
```

Compare it with B-Human's kick in `kick_benchmark.py` (below), seen and blind. For a quick look
on the size 3 ball, use `check_kick` with the run's last `model_*.pt`. A training
checkpoint doesn't name its clip, so pass the clip with `K1_KICK_CLIP`. Without it,
`check_kick` plays the wrong reference motion.

```bash
K1_BALL_SIZE=3 K1_KICK_CLIP=kick_R_p000_t01_swing15 PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_kick \
    --checkpoint runs/antioch/k1_kick_match/<run>/model_<last>.pt --walk-seconds 5
```

### Kick, from walking: walk, stop, kick

Each episode walks 1-4 s at one velocity command (vx, vy, wz), stops
(command 0) for 0-1 s, then kicks where it stands (`walk_before_kick_s` in
`k1_mjlab/kick.py`). The command always spans the walk's full ranges; what
the curriculum changes is its distribution (`k1_mjlab/kick_curriculum.py`):
five levels from slow and straight (no turning) to fast and turning, the
next one each time at most 5% of 4000 kicks failed, and 30% of each level's
commands drawn at an earlier level so earlier speeds are not forgotten.
At every level 20% of the episodes stand still until the kick, so the kick
from standing (the first stage) is kept too.

There is no ball to kick (`physical_ball=False`): this stage learns the
kick's motion alone. The kick observations see a virtual ball where the real
one would be, and count it touched at the clip's strike frame; the ball and
the aim come back in a later stage. Both runs start from the standing kick,
`policies/k1_kick_v1.pt`, and again train only the kick part:

```bash
# 1. re-warm the critic, actor frozen
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Walk-Critic --env.scene.num-envs 4096
# 2. train; K1_KICK_CRITIC points at step 1's checkpoint
K1_KICK_CRITIC=<model_299.pt> PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.train \
    Booster-K1-Kick-Walk --env.scene.num-envs 4096
```

The kick success table (rows: walk speed before the kick, 0 / 25% / 50% /
full; the walk is stopped for `--stop-s` seconds, then the kick; columns:
no fall, and with `--ball` hit, ball speed, direction error) runs locally or
as the Antioch scenario `kick_table` (`booster/scenarios/kick_table.py`).
Each kick walks a random 2–3 s (`--walk-jitter`), so the stop lands at
different gait phases; `--sim mujoco` runs the same rows in plain MuJoCo,
`--video` films one env per row. `--stance-gate` checks the feet before each
kick (`k1_mjlab/stance_gate.py`): if they stand more than 7 cm front/back
off the clip's first frame, the robot re-steps (0.4 m/s for 0.6 s, slows to
0 over 1 s, stands 1 s) and is checked again, up to 4 times. Booster's walk
does not step below about 0.35 m/s, hence 0.4. `k1_walk.py --kick ...
--walk-vx 1.0 --walk-s 2.25 --stance-gate --video out.mp4` shows one such
kick in plain MuJoCo:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.kick_table \
    --stance-gate --out runs/kick_table/k1_kick     # --checkpoint: default policies/k1_kick.pt
antioch scenario run kick_table --session <session> --set checkpoint=<project path> --set stop_s=1.0
antioch scenario download <run id> -o runs/kick_table/<name>
```

To measure a policy (one kick per env; `--baseline` for Booster standing
still; `--checkpoint` defaults to `policies/k1_kick.pt`), or to drive it by
hand in a MuJoCo window running mjlab's physics (`teleop`; the plain-MuJoCo
window is `view_kick.sh` above):

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_kick --num-envs 32
```
```bash
DYLD_LIBRARY_PATH=$(mjlab/.venv/bin/python -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))") \
PYTHONPATH=booster mjlab/.venv/bin/mjpython -m k1_mjlab.scripts.teleop --checkpoint <model.pt>
```

## B-Human's K1 walk and kick

B-Human played RoboCup 2026's Middle division with the K1 and released their networks
(`policies/bhuman/`). `bhuman_k1.py` runs them on our K1 model in plain
MuJoCo, fed as their `WalkingEngine.cpp` feeds them: 12 leg joints, their
offsets and gains, a gait phase whose frequency the network sets, and a kick
network that takes over within 1.2 m of the ball, walks up to it and kicks
it toward a given direction (no clip, no stance gate). What is assumed
rather than copied is listed at the top of the file. Their ball is a size 3
(0.095 m, 0.3 kg); ours (`k1_mjlab/ball.py`) is a size 1.

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_k1.py              # walk schedule
PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_k1.py --kick --vx 1.0 --video runs/bhuman/kick.mp4
```

The same kick table for theirs and ours, both in plain MuJoCo with a real ball
(theirs: `--bhuman-kick soft` for their older kick, `--ball-offset` for where
the ball appears):

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.kick_table --policy bhuman \
    --out runs/kick_table/bhuman_inner
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.kick_table --sim mujoco --ball \
    --stance-gate --out runs/kick_table/k1_kick_mujoco_ball
```

### B-Human's get-up

`bhuman_getup.py` runs their two get-up networks in plain MuJoCo, sequenced as
their `GetUpEngine.cpp` does: the fast one at once, and if it fails the slow one
after 2 s limp and a prepare pose, three tries in all. Then `bhuman_k1.py`'s
walk takes over. The robot starts face down, face up, on either side, or pushed
over while walking. `--physics random` draws friction, delay, gains and trunk
mass from the walk training's ranges. For the robot, the slow one is the
`booster_deploy` task `k1_bhuman_getup`
([below](#get-up-on-the-robot-k1_bhuman_getup)).

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_getup.py                     # success table (1 min)
PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_getup.py --physics nominal \
    --video runs/bhuman/getup.mp4                                                     # one of each start
PYTHONPATH=booster mjlab/.venv/bin/python booster/bhuman_getup.py --policies slow     # without the fast one
```

The fast one pushes off the floor with the head for a moment. Check what the
head and its cameras take before running it on the robot.

### B-Human's kick training, ported (`Booster-K1-BKick`)

B-Human published the training code of their K1 kick
([bhuman/IsaacGymRL](https://github.com/bhuman/IsaacGymRL), Apache-2.0, IsaacGym). `k1_mjlab/bkick.py`
is that environment in mjlab: one policy, no reference motion; the ball appears 0.4-1.5 m away at
any bearing, still or rolling, and the robot walks to it and kicks it in a requested direction
(the full circle) at a requested speed (0.55-3.46 m/s, or "strong"), three or four balls per
episode. Same 59 inputs and 13 outputs as their robot code, so a policy trained here deploys
through the `bhuman` task of `booster_deploy`. `docs/bhuman-kick-spec.md` describes their
environment; the file's header lists what differs here.

| Task | Starts from | Settings |
|---|---|---|
| `Booster-K1-BKick` | `policies/bhuman/K1_kick_inner.pth`, their trained kick | the last stage of their staged training |
| `Booster-K1-BKick-Plus` | the same | the same, with our measured joint friction, our perception (ball sampled at 20-30 Hz, 0-100 ms late) and rolling balls from any side |
| `Booster-K1-BKick-Rolling` | the same | Plus, and a third of the balls roll in toward the robot at 0.8-1.8 m/s from 1-2 m, to be kicked while moving |
| `Booster-K1-BKick-Receive` | the same; meant to start from a run of ours | Rolling, and a touch that does not make a moving ball faster is a control touch, not the kick: the ball stays and is kicked next. In their environment any touch is the kick, so a pass that reaches the feet before the robot is ready counts as a kick in a random direction |
| `Booster-K1-BKick-Dribble` | the same; meant to start from a run of ours (`K1_BKICK_INIT`) | Receive, and 60 % of the requests are a dribble: keep the ball rolling in a direction at 0.3-1.0 m/s and stay with it. The rest are kicks, often of the ball just dribbled |
| `Booster-K1-BKick-From-Walk` | `policies/bhuman/K1_walk_start_for_kick.pth`, their walk | their first stage; the stages between are not automated |

Check a policy (default: B-Human's own, the parity check of the port):

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bkick --num-envs 64 --steps 1500
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bkick --noise --dr \
    --checkpoint logs/rsl_rl/k1_bkick/<run>/model_3000.pt
```

It prints falls and kicks per minute, the direction error of the kicks, the speed of strong kicks,
the speed error of the others and the share of right-foot kicks; kicks of a ball that was rolling
(over 0.3 m/s before the kick) are also scored on their own. `--plus` and `--rolling` score under
those tasks' conditions; `--receive` also prints the control touches per minute and the kicks that
followed one.

A dribble request uses the kick's inputs: the direction, the target speed input (now the ball speed
to hold) and input 49 set to 1, which their kick never uses. So one network kicks and dribbles, and
a run of the kick tasks is a valid start. The ball is not replaced after a touch, the direction and
speed change every 3-8 s, and after 8-16 s the ball gets a new request. `check_bkick --dribble`
makes every request a dribble and prints, from each ball's first touch on: the share of time the
ball is within 1.2 m of the feet, the ball's mean speed along the requested direction next to the
requested speed, the mean velocity error, touches per second and balls lost per minute.
`--dribble 0.6` scores the task's own mix, kicks included. On the robot, input 49 and a held
direction and speed still have to be sent by the deployment code.

Train (Antioch, as for the match kick; `K1_BALL_SIZE` picks the ball, default size 3; we simulate
size 4):

```bash
antioch session new --idle-timeout 2h
antioch service exec --no-tty -- bash -c 'cd /workspace/project && export PYTHONPATH=/workspace/project/booster \
    && export K1_BALL_SIZE=4 && mkdir -p runs && $MJLAB_PYTHON -u -m k1_mjlab.scripts.train Booster-K1-BKick-Plus \
    --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name plus_v1 2>&1 | tee runs/train_plus_v1.log'
antioch service cp sim:/workspace/project/logs/rsl_rl/k1_bkick_plus/<run> runs/antioch/k1_bkick_plus/<run>
antioch session release
```

A run starts from B-Human's kick unless `K1_BKICK_INIT` names another checkpoint: theirs or a
`model_*.pt` of one of our runs, so runs chain (Plus, then Rolling from the Plus result). Antioch
copies only `booster/` to the session, so put the checkpoint there first:

```bash
cp runs/antioch/k1_bkick_plus/<run>/model_2999.pt booster/policies/k1_bkick_plus_v1.pt
antioch service exec --no-tty -- bash -c 'cd /workspace/project && export PYTHONPATH=/workspace/project/booster \
    && export K1_BALL_SIZE=4 K1_BKICK_INIT=/workspace/project/booster/policies/k1_bkick_plus_v1.pt \
    && mkdir -p runs && $MJLAB_PYTHON -u -m k1_mjlab.scripts.train Booster-K1-BKick-Rolling \
    --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name rolling_v1 2>&1 | tee runs/train_rolling_v1.log'
```

The log's line `[bkick] training starts from ...` names the checkpoint that was used.

The dribble run is the same command with `Booster-K1-BKick-Dribble`, the Rolling result as
`K1_BKICK_INIT` and its own run name; its logs go to `logs/rsl_rl/k1_bkick_dribble/`.

Score the result under the same conditions, next to B-Human's own kick (the default checkpoint):

```bash
K1_BALL_SIZE=4 PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bkick --plus
K1_BALL_SIZE=4 PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bkick --plus \
    --checkpoint runs/antioch/k1_bkick_plus/<run>/model_2999.pt
```

Everything trained from B-Human's checkpoints or with this environment is declared in the TDP.

### B-Human's walk training, ported (`Booster-K1-BWalk`)

`k1_mjlab/bwalk.py` is their walk training environment (IsaacGymRL task `K1`: `envs/t1.py`,
`envs/K1.yaml`) in mjlab, as `bkick.py` is for the kick: the same 344 inputs (10-step history),
13 outputs, velocity commands (forward -1 to 2 m/s, sideways +-1 m/s, turn +-1.5 rad/s, a tenth
of them "stand"), rewards, noise, pushes and randomization, on our robot model with their
real-robot gains. Training starts from their trained walk (`policies/bhuman/K1_walk.pth`, the
network of `K1_walk.onnx` with its critic) and uses their left-right symmetry (mirrored samples
and a symmetry loss, through rsl_rl's symmetry extension). The module docstrings of `bwalk.py`
and `bwalk_cfg.py` list what differs from their training. The ground is flat unless the task is
`-Rough`: `k1_mjlab/rough.py` builds their rough ground (half of the patches random heights of
+-5 cm, half 1-2 cm steps).

| Task | Starts from | Conditions |
|---|---|---|
| `Booster-K1-BWalk` | their walk (`K1_walk.pth`) | Their environment: joint friction 0-2 N m on every leg joint |
| `Booster-K1-BWalk-Plus` | the same | Joint friction per joint from our gantry fit |
| `Booster-K1-BWalk-Rough` | the same | Plus, on rough ground as in their training |

Train (Antioch, as for the kick). `K1_BWALK_INIT` names another checkpoint to start from: theirs
or a `model_*.pt` of one of our runs, copied under `booster/` as for the kick.

```bash
antioch session new --idle-timeout 2h
antioch service exec --no-tty -- bash -c 'cd /workspace/project && export PYTHONPATH=/workspace/project/booster \
    && mkdir -p runs && $MJLAB_PYTHON -u -m k1_mjlab.scripts.train Booster-K1-BWalk-Plus \
    --env.scene.num-envs 4096 --agent.logger tensorboard --agent.run-name walk_plus_v1 2>&1 | tee runs/train_walk_plus_v1.log'
antioch service cp sim:/workspace/project/logs/rsl_rl/k1_bwalk_plus/<run> runs/antioch/k1_bwalk_plus/<run>
antioch session release
```

Score a walk at fixed commands (stand, forward 0.5-2.0 m/s, back, sideways, turn, a curve), next
to B-Human's own (the default checkpoint):

```bash
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bwalk            # no noise, no randomization
PYTHONPATH=booster mjlab/.venv/bin/python -m k1_mjlab.scripts.check_bwalk --plus \
    --checkpoint runs/antioch/k1_bwalk_plus/<run>/model_2999.pt
```

It prints falls per robot-minute, the mean velocity error per axis and, per command, the velocity
reached and the falls. `--plus` scores under the Plus task's conditions (noise, randomization,
pushes); `--rough` puts the robots on the rough ground.

## Kick benchmark: theirs against ours under the same conditions

`kick_table` gives each kick its own setup, so its rows don't compare the two kicks:
- B-Human's ball appears 0.5 m away and their network walks up to it.
- Ours gets the ball placed exactly at its strike point, aims straight, on nominal physics.

`kick_benchmark.py` runs every policy on the same trials. Each trial is drawn from the
seed: the same placement error, walk time and physics sample for every policy. The grid:

| Condition | Values |
|---|---|
| Ball | size 3, size 4 |
| Start | standing; walking 0.5 m/s, then stopped for 1 s |
| Aim | 0, ±15°, ±30° |
| Placement error | ±10 cm in x and y, from each kick's own spot |
| Physics | nominal; randomized as `Booster-K1-Kick-Match` trains (sysid joint friction, 0–20 ms delay, gains, foot friction, trunk mass and COM, ball) |

Both kicks get the same model and the ankle linkage. Each kick runs in two modes:

| Mode | What the kick is told about the ball |
|---|---|
| seen | the true ball, every step: perfect perception |
| blind | the nominal spot, whatever the real ball does |

Blind is B-Human's kick as deployed today: `k1_bhuman_kick` tells it the ball lies at
(0.25, −0.05) m for 1 s. For ours, blind is the clip's nominal spot seen from the clip's
reference root, which `Booster-K1-Kick-Match` trains on half the time.

The scores:
- no fall
- hit
- on target: aim error ≤ 10° and ball travel ≥ 1 m
- ball speed
- aim error
- ball travel
- time to hit

A trial whose ball is placed touching the robot is left out of the scores.
The file's docstring has the details.

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/kick_benchmark.py --out runs/kick_benchmark/v1
PYTHONPATH=booster mjlab/.venv/bin/python booster/kick_benchmark.py --policies bhuman ours \
    --checkpoint booster/policies/k1_kick_aim.pt runs/antioch/k1_kick_match/<run>/model_<last>.pt \
    --out runs/kick_benchmark/match_v1
```

Perception and a moving ball, for seen kicks:
- `--ball-delay-ms` and `--ball-rate-hz`: the ball estimate arrives that late and updates at that rate.
- `--ball-roll <m/s>`: the ball rolls in toward the kick spot from a random direction in front.

A still ball looks the same when seen late, so delay only shows together with `--ball-roll`.

It writes `trials.jsonl`, `summary.json` and `summary.md` (overall, then by ball size, start,
aim and physics). The default grid is 400 trials for each policy, about 25 min on 8 workers;
`--runs` sets the trials per cell.

A training checkpoint (`model_*.pt`) doesn't name its clip. Set
`K1_KICK_CLIP=kick_R_p000_t01_swing15` for one from `Booster-K1-Kick-Match`.

## Rehearse a deployment in MuJoCo

`deploy_sim.py` runs a `booster_deploy` task headless, through the same
controller and policy code the robot runs, from a command schedule.
`--handover` is the robot's start: Booster's `k1_walk` stands the robot with a
zero command, then the task takes over (the A button). Run it on every task
before it goes on the robot:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --list
PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_bhuman_walk --handover \
    --video runs/deploy/k1_bhuman_walk.mp4
```

`k1_bhuman_walk` is B-Human's walk ported to our fork
(`booster_deploy/tasks/bhuman/`): their gains, stand pose and command limits
(1.0 m/s forward, 0.5 back and sideways, 120 deg/s), arms held still. On the
robot: `python scripts/deploy.py --task k1_bhuman_walk` from `booster_deploy`.

`k1_bhuman_kick` is the same walk plus B-Human's kick (`K1_kick_inner.onnx`)
at a ball placed by hand, with no perception. While the robot stands still,
keyboard `k` in deploy.py's terminal (or Y on the remote) runs the kick network
for 1 s. The network is told the ball lies still 0.25 m ahead and 0.05 m right
(in front of the right foot) and is to go straight ahead. Then the robot steps
in place for 1 s and stands again; place the ball again for the next kick. A
request while walking is ignored. The ball position, direction and window
are `BHumanKickPolicyCfg` fields (`ball_xy`, `kick_direction`, `kick_s`).

```bash
python scripts/deploy.py --task k1_bhuman_kick --exit-mode walking --max-speed 0.3 --max-yaw 0.5
# X, then A, let it stand still, then k
```

### Get-up on the robot (`k1_bhuman_getup`)

B-Human's slow get-up, then `k1_bhuman_walk`, for a robot lying on the floor
(`booster_deploy/tasks/bhuman/bhuman_getup.py`). X takes 1 s to move the limp
robot to the start pose and holds it (the walk tasks refuse X unless the robot
is upright). A starts the get-up: up after 4.5 s from face down, 5 s from face
up. Then it steps in place for 1 s, stands, and the sticks drive the walk (they
count only once they were released). One try: when the trunk leaves the range
expected at that moment, or the robot is not up in time, or it falls later, the
run ends in damping mode and the robot goes limp. It does not get up again by
itself.

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_bhuman_getup --handover \
    --lying back --video runs/deploy/getup_back.mp4     # also front, left, right; --seed for another pose
```

**Not yet run on the robot.** Copy it into a folder of its own, so that the
`~/triton/booster_deploy` others use stays as it is:

```bash
rsync -av --delete --exclude .git booster/booster_deploy/ booster@192.168.10.102:~/triton/booster_deploy_getup/
```

First runs: a mat of at least 2 x 2 m, one person at the emergency stop (LT +
Back), one holding the gantry rope. The rope stays slack during the get-up and
only catches a fall; it must not pass the arms. Hands and cables clear of the
robot. Go on to the next step only when the last one looked right.

1. DAMP (LT + Back), the robot laid face up, legs straight, arms beside it. A
   fall leaves it in PROTECT, where Custom mode is refused: DAMP clears it.
2. Read only: `ros2 topic echo /low_state --field imu_state --once`. Pitch
   (`rpy[1]`) must be about -1.57 face up and +1.57 face down. If not, stop:
   the get-up would see the wrong side.
3. In a second shell start the recorder (`sysid/record.py`, below).
4. `source ~/triton/env.sh && cd ~/triton/booster_deploy_getup`, then
   `python scripts/deploy.py --task k1_bhuman_getup --max-speed 0.3 --max-yaw 0.5`.
5. **X only.** The legs straighten and the arms move to the robot's sides in 1 s,
   and stay stiff. Wait 10 s, then Ctrl+C: limp. This shows whether the
   firmware leaves a lying robot in Custom mode. It may enter PROTECT by itself
   on a fall; Booster's manual does not say what it does in Custom. If the
   robot goes limp before Ctrl+C, stop here.
6. **X, then A, face up.** It should print `up` after about 5 s and stand. Leave
   the sticks alone for 5 s, then walk slowly. Ctrl+C with the rope taut: it
   goes limp. Three good runs before the next step.
7. The same face down (the arms push harder), then lying on a side.

If it prints `gave up`, note the line: it names the trunk angle and the time.
Look at the recording before trying again, not at the thresholds.

`k1_sysid_chirp` (`booster_deploy/tasks/sysid/`) is for system identification
and **only for a robot hanging on a gantry**, feet off the ground, someone at
the emergency stop. No network: it holds `k1_bhuman_walk`'s stand pose and
gains and moves one joint at a time (both sides of a pitch joint together),
head, then arms, then legs: a chirp from 0.3 to 6 Hz and position steps,
then holds the stand pose until Ctrl+C. It prints its schedule and length
when it starts. `k1_sysid_chirp_legs_0p3x` is the same with the legs only at
0.3x amplitude, for the first run on the robot. X moves the robot to the
stand pose (`prepare_mode` "standing"), A starts the schedule, Ctrl+C drops
it into damping mode. `--set` changes the policy's fields in the rehearsal
(`amplitude_scale`, `joints`, `max_freq`, ...); on the robot, register a task
with the fields changed.

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_sysid_chirp --handover --hang --track
PYTHONPATH=booster mjlab/.venv/bin/python booster/deploy_sim.py --task k1_sysid_chirp --handover --hang --track \
    --set amplitude_scale=0.3 --set joints=legs --set max_freq=4.0
```

### Ankle torque: the real two-motor linkage

Each real ankle is two 38.3 N·m motors pushing the foot through rods, so pitch
and roll share them; Booster's serial model (ours) lets each axis use 38.3 N·m
on its own. `k1_ankle.py` keeps the serial joints and limits their torques as
the linkage does: J = d(motor angles)/d(pitch, roll) from a table built from
Booster's `assets/K1/K1_22dof_parallel.xml` (copied from the robot's firmware),
the motor torques J^-T tau clipped at 80 % of 38.3 N·m, back to J^T tau_motor.
Training (mjlab, `k1_mjlab/ankle_actuator.py`) always applies it after each
joint's own cap; `bhuman_k1.pd_step(..., ankle_linkage=True)` and
`kick_table.py --policy bhuman --ankle-linkage` apply it in plain MuJoCo.

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_ankle.py --report   # limits by pose
PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_ankle.py --build    # rebuild the table
```

### Fitting the simulation to our robot

`sysid/record.py` runs on the robot beside any task and only subscribes: joint
states (serial and the ankles' drive motors), IMU and motor temperatures from
`/low_state` (~485 Hz), and every command on `/joint_ctrl`. It writes a part
file every 30 s under `~/triton/logs/sysid/<time>/`. `sysid/fit.py` replays a
recording's commands on a hanging copy of `assets/K1/K1_22dof.xml` with the
motors' PD law and fits each excited joint's armature, damping, frictionloss
and kp scale, and one latency (profiled: at a wrong latency the joint
parameters compensate). `--selftest` recovers known parameters from a synthetic
recording (within 3 %). The data to fit comes from `k1_sysid_chirp` on the
gantry; walking logs are for checking the fitted model.

```bash
# on the robot, in a second shell, while the task runs
source ~/triton/env.sh && taskset -c 3 python ~/triton/sysid/record.py --note "chirp legs 0.3x, hanging"
# back here
rsync -av booster@192.168.10.102:~/triton/logs/sysid/ logs/sysid/
PYTHONPATH=booster mjlab/.venv/bin/python booster/sysid/fit.py logs/sysid/<time> --write-mjcf
```

The fit uses the serial ankle joints our training uses; on the robot the ankles
are a parallel linkage, see `docs/k1-robot-reference.md`.

## Kick clips

The kick clips in `motions/` are made outside this repo, from videos of a
person kicking: GVHMR (video to human motion) and GMR (human to K1) in
`~/UCSD/droid/models` (see its README). `./kick.sh all <name> --mirror` writes
`models/motions/<name>.pt` and its left/right mirror. Copy both into
`booster/motions/`. `k1_mjlab/kick_clip.py` describes the format and loads a
clip. `DEFAULT_KICK_CLIP` in `k1_mjlab/kick.py` picks the clip the kick tasks
use.

```bash
mjlab/.venv/bin/python -m unittest booster/tests/test_k1_clips.py   # format, poses vs the K1 model
```

## Antioch (cloud GPU)

The repository is an Antioch project (`antioch.yaml` at the root): an RTX PRO 6000
session whose image (`antioch/Dockerfile`) is Antioch's base engine plus mjlab at the
pinned revision in `/opt/mjlab` (`$MJLAB_PYTHON`, `MUJOCO_GL=egl`). Before every
command your local `booster/` is copied to `/workspace/project/booster` and kept in
sync while a command is attached. Nothing comes back by itself: copy results out with
`antioch service cp` before releasing the session, which deletes its files.

Run these on your computer from the repository root, signed in (`antioch auth login`).
The session sets its own `PYTHONPATH` for every command, so each command exports it
first. A run lives as long as the `antioch service exec` that started it: keep that
terminal open.

```bash
antioch session new --idle-timeout 2h       # first time or after a Dockerfile change: builds the image
antioch service exec --no-tty -- bash -c 'cd /workspace/project && export PYTHONPATH=/workspace/project/booster \
    && mkdir -p runs && $MJLAB_PYTHON -u -m k1_mjlab.scripts.train Booster-K1-Kick --env.scene.num-envs 4096 \
    --agent.logger tensorboard --agent.run-name my_run 2>&1 | tee runs/train_my_run.log'
antioch service cp sim:/workspace/project/logs/rsl_rl/<experiment>/<run> runs/antioch/<experiment>/<run>
antioch session release                     # stops billing, deletes the session's files
```

TensorBoard: run `$MJLAB_PYTHON -m tensorboard.main --logdir logs/rsl_rl --host 0.0.0.0
--port 6006` in the session, then `antioch service ports --bind sim.tensorboard=127.0.0.1:6006 --serve`
locally and open http://127.0.0.1:6006.
