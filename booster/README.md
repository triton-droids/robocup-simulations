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
| `k1_contract.py` | The policy contract: joint order, default pose, gains, scales | ours, from `booster_deploy` |
| `k1_walk.py` | Runs `k1_walk.pt` in MuJoCo with no dependency on `booster_deploy` | ours |
| `k1_mjlab/` | The K1 as an mjlab environment (walk and kick) | ours |
| `motions/*.pt` | Retargeted K1 kick clips (50 Hz), made from our own videos | ours, `~/UCSD/droid/models` (`kick.sh`) |
| `tests/` | Checks that `k1_mjlab` matches the contract and `k1_walk.py` | ours |
| `booster_deploy/` | Submodule: our fork of Booster's deployment code, runs policies on the robot | `triton-droids/booster_deploy` (Apache-2.0), forked at `7bb1462`, our work on branch `k1-kick` |

After cloning, fetch the submodule with `git submodule update --init booster/booster_deploy`.
`git submodule update --remote booster/booster_deploy` moves it to the latest `k1-kick`.

The files copied from Booster are unchanged. Each folder's `UPSTREAM.txt` names
the upstream commit, so later changes upstream can be compared with `git diff`.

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

The headless run walks through standing, 0.5 and 1.0 m/s forward, 0.3 m/s
sideways and a 1.0 rad/s turn.

## Watch the kick in MuJoCo

```bash
booster/view_kick.sh                    # policies/k1_kick.pt
booster/view_kick.sh <checkpoint.pt>    # another kick policy
```

A MuJoCo window opens; type in the terminal: `1 0 0` + Enter walks at
1 m/s (`vx vy wz`), `k` asks for a kick, `s` stops, `q` quits. The script
runs `k1_walk.py --viewer --kick` with mjlab's Python (`mjpython` and its
`DYLD_LIBRARY_PATH` on macOS).

The kick sequence is part of the policy (`K1KickPolicy` in `k1_walk.py`): a
caller asks once with `request_kick()`, and `step()` then stops the robot,
lets it settle, checks the stance gate (`k1_mjlab/stance_gate.py`: feet
more than 7 cm front/back off the clip's first frame → re-step and check
again), kicks, and walks again; `busy` is True until then. A controller
(the viewer, the headless run, kick_table, later the robot) only calls
`request_kick()` and `step()`. `--no-stance-gate` turns the gate off.

A kick policy names the clip it was trained on (key `clip` in the file), and
every tool reads it from there. A training checkpoint (`model_*.pt`) has no
such key: it gets `DEFAULT_KICK_CLIP` (`k1_mjlab/kick.py`), which
`K1_KICK_CLIP=<name in motions/>` overrides. With `--kick` (default
`policies/k1_kick.pt`) `k1_walk.py` also runs headless, e.g. walk 1 m/s for
2.25 s, stop 1 s, gate, kick, as a video:

```bash
PYTHONPATH=booster mjlab/.venv/bin/python booster/k1_walk.py --kick --walk-vx 1.0 --walk-s 2.25 \
    --no-ball --video runs/videos/kick.mp4
```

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

## Set up mjlab

The kick tools use mjlab's Python environment. Run every command from the
repository root. mjlab is a separate, unmodified checkout at the root (`mjlab/`,
ignored by git) at the revision the Antioch runs used; `k1_mjlab` installs nothing
of its own and runs from source with `PYTHONPATH=booster`. Once, with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/mujocolab/mjlab.git mjlab
git -C mjlab checkout a982b2105607524dd5f3567e12ae6cbc325113de
(cd mjlab && uv sync)                  # mjlab/.venv: torch, mujoco-warp, rsl-rl, ...
```

This is not one of the ProtoMotions environments (`.venv-mujoco`, `.venv-newton`,
`.venv-isaaclab`) in the top-level README: the two stacks pin different packages.

```bash
PYTHONPATH=booster MUJOCO_GL=disable mjlab/.venv/bin/python -m unittest discover -s booster/tests
```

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
