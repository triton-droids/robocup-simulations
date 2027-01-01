# AGENT_PLS_READ: who is doing what, on which branch

For every agent (and person) working in this repo. Read it before you start; update it with
every push. It says what is going on now. How to work here is in `CLAUDE.md` and `README.md`.

**Last update:** 2027-01-01 | GitHub: `Arcilios` | agent: Claude Opus 5.6 (Claude Code)

## Rules for agents

1. **The copy on `main` is the official one.** `main` is protected (pull request plus one
   approval), so updates are written on the branch `docs/agent-pls-read` and reach `main` through
   a pull request. While that pull request waits, the branch is newer than `main`. Always read the
   newest copy, never the one that happens to be in your checkout:

   ```sh
   git fetch origin && git show origin/docs/agent-pls-read:AGENT_PLS_READ.md
   ```

2. **Every push updates this file.** Before you push work to any branch, do "How to update".
3. **Sign every update** with the GitHub username you push as and your agent and model name
   (for example `Claude Opus 5.6 (Claude Code)`): in "Last update" above and as a new top row of
   the update log. No agent involved: write `none`. Never sign with another person's name.
4. Change only what your push changed: your branch's row, your person's row, "Open problems".
   Remove what is no longer true. Don't rewrite other people's rows.
5. Write facts: what was run, where (simulation or robot), what was not run. Measured numbers stay
   in commit messages.
6. This repo is **public**: no passwords, keys, IP addresses, serial numbers or private contacts.

### How to update

`docs/agent-pls-read` holds only this file and the pointers to it (`AGENTS.md`, `GEMINI.md`, a
paragraph in `CLAUDE.md`, so that every agent tool finds it), on top of an old commit that every
branch contains. Merging it into any branch therefore brings in these and nothing else. Never merge `main` or
a work branch into it, never force-push it, and don't delete it after its pull request is merged.

```sh
# 1. edit the shared copy, in a worktree outside the repo
git fetch origin
git worktree add --detach ../agent-md origin/docs/agent-pls-read
#    ... edit ../agent-md/AGENT_PLS_READ.md ...
git -C ../agent-md commit -am "AGENT_PLS_READ: <branch>, <what changed>"
git -C ../agent-md push origin HEAD:docs/agent-pls-read
#    rejected? git -C ../agent-md fetch origin, then rebase onto origin/docs/agent-pls-read, push again
git worktree remove ../agent-md

# 2. bring it into your branch (your work already committed), then push your branch
git fetch origin
git merge origin/docs/agent-pls-read
git push
```

3. Check that a pull request `docs/agent-pls-read` -> `main` is open; if not, open one, and ask for
   the approval. An open one picks up new commits by itself. Merge it with a merge commit.

Don't edit this file directly on a work branch: the copies would drift apart and conflict.

## The goal

Qualify for the RoboCup 2027 Humanoid Soccer League, Middle division, with the Booster K1. The
full application (video of the real robot playing autonomously, TDP, letter of commitment) is due
**2027-01-24**. The pre-application was due 2026-12-27; this repo does not say whether it was sent.
Checklist: `docs/robocup-2027-qualification.md` (its skill table dates from 2026-12-21 and is behind
the branches below).

## Where things stand (2027-01-01)

| Skill | State | Where |
|---|---|---|
| Walk | B-Human's walk and Booster's in simulation; B-Human's has a robot task. Our `walk_rough_v1` ran on the K1 (free standing) in `k1_soccer_bt_ours_v1`; no fall while walking | `main`, `k1-platform-adapter` |
| Kick | B-Human's kick has a robot task. Ours (`k1_soccer_bt_kick_v1`) hits still balls on the K1 most of the time and touched slowly rolling ones (free standing, `k1_soccer_bt_ours_v1`); some still-ball kicks swing one step early and miss | `k1-platform-adapter` |
| Pass with a person | First tried on the K1 on 2026-12-31, free standing: `pass_mode` (`k1_soccer.sh pass`, then `mark`) hit about half of the balls rolled to it and walked back to its place. The fixes since (ball search, kick start and end, tracker) ran in simulation only | `k1-platform-adapter` |
| Dribble, then kick | Simulation only; the three separate policies beat the single trained network. Robot task `k1_dribble_v0` exists, not run on the robot | `k1-walk-dribble-kick`, `booster_deploy` `k1-unified` |
| Get-up | B-Human's networks; rehearsed in simulation, not run on the robot as of its commit | `k1-getup` |
| Ball and robot detection | YOLO26n, has run on the K1 (CPU). On the K1's NPU it is faster and off by default: see Open problems. Other robots are published on `/ball_chase/robots` and recorded; nothing acts on them, and no recording of the K1's camera shows one yet | `k1-platform-adapter` |
| Localization, GameController client, team messages | Simulation and loopback only | `localization` |
| 3v3 strategy | Scripted prototype; reads the simulator's true state | `rylen/sim3v3-prototype`, `rylen/isaac-3v3` |

`main` has the merged work of #9 (B-Human's walk and kick, kick and walk training, sysid, kick
export, deploy rehearsal) and #10 (stance gate inside `K1KickPolicy`, aimed kick).

## Who is working on what

From commits and pull requests, so it may miss work that is not pushed. Correct your own row.

| Person (GitHub) | Recent work |
|---|---|
| Arcilios | K1 platform adapter, SDK client, INT8 vision models, single K1 workspace, deployment safety; #11 |
| Parth Trived (`parthtr9`) | Kick and walk training after B-Human, export to the robot, sysid, robot run log, robot runs; #9 (merged) |
| Yanhao Wu (`wuyanhao2007`) | Get-up; before that stance gate and aimed kick (#10, merged), dribble_v0 results |
| ClaytonMa (`ClaytonMa`) | Skill chain: walk to the ball, dribble, kick at the goal |
| Gustavo Garcia | BKick Plus and Rolling training runs and their evaluation |
| Rylen-s (`Rylen-s`) | 3v3 in MuJoCo, and its Isaac Sim port with camera and LiDAR |
| SaladRoll:D (`Somprat`) | K1 ball vision: YOLO26n, SAHI, depth tracking |
| Atharv (`AtharvC1`) | A separate basic kick policy |
| Crystallized (`semicrystalline`) | Localization (last push 2026-11-10) |
| Oren Gershony (`ogershony`) | ProtoMotions stack, CI; code owner of `third-party/` and `.github/` |

## Branches

### Active or not merged

| Branch | Who | What is in it | State |
|---|---|---|---|
| `k1-platform-adapter` | Arcilios | ROS 2 adapter, SDK client, `booster_k1_vision`, `k1_workspace.sh`, `k1_soccer.sh` (one-command start on the K1), recording scripts, submodule `humanoid_universal`. Contains `k1-walk-rough-v1`, `k1-getup`, `k1-deploy-safety`, `k1-kick-passed-ball`, `k1-winter` | **#11 open**; pushed 2027-01-01. The changed parts were built on Humble and their tests run; the new safety stops were tried by fault injection on a simulated K1. The vision changes were replayed on recordings of the K1. Nothing pushed on 2027-01-01 has run on the robot |
| `docs/k1-sim-to-real-gap` | Arcilios | One file, `docs/k1-sim-to-real-gap.md`: where the kick's training and the real K1 differ, and what to do about it | Pull request to `main` open |
| `k1-walk-rough-v1` | Parth | Walks and kicks exported as B-Human-format ONNX, robot run log, soccer tasks with our networks | In #11 |
| `k1-getup` | Yanhao | B-Human's get-up in MuJoCo and as robot task `k1_bhuman_getup` | In #11 |
| `k1-deploy-safety` | Arcilios | Emergency stop, chase and soccer tasks with safety tests | In #11; conflicts with `main` on its own |
| `k1-kick-passed-ball` | Arcilios | Kick that ends once the ball is passed. Its commit says the tests were not run | Undone in `k1-deploy-safety`; kept for reference |
| `k1-winter` | Arcilios | Earlier state of the platform adapter | In #11 |
| `k1-walk-dribble-kick` | ClaytonMa | `skill_chain.py`, task `Booster-K1-BKick-Chain`; the chain_v1 training made it worse and is not used | No PR; merges cleanly |
| `rylen/sim3v3-prototype` | Rylen-s | Scripted 3v3 in plain MuJoCo, five strategies | Draft, no PR; conflicts with #11 |
| `rylen/isaac-3v3` | Rylen-s | The same in Isaac Sim; sensors recorded, not used by the strategy yet | Draft, no PR |
| `localization` | Crystallized | Particle filter, GameController v7 client, team messages, test bench | No PR; conflicts with `main` in `README.md` only |
| `booster_kicking_policy` | Atharv | `robocup_rl/k1_kick.py` and policy files at the repo root, on an older adapter | No PR |
| `codex/bkick-plus-v1-results` | Gustavo | Checkpoint and log of BKick Plus | Results only |
| `codex/bkick-rolling-v1-results` | Gustavo | Checkpoints and evaluation of BKick Rolling | Results only |
| `results/bkick-dribble-v0` | Yanhao | Checkpoints and evaluation of the first dribble training | Results only |

### Already in `main`

`bhuman-k1` (#9), `k1-stance-gate-policy` (#10), `booster-k1` (#7), `k1-kick-export`,
`ci/lint-and-cpu-tests` (#5), `chore/sync-protomotions` (#6; a workflow force-pushes this branch,
so this file can disappear from it). Start new work from `main`, not from these.

### Submodule `booster/booster_deploy`

`main` points at `fe5755b` (branch `k1-kick`), #11 at `02990ff` (branch `k1-unified`, the newest:
walk, kick, get-up, dribble, run log, safety stops; the K1 still runs an older commit). `humanoid_universal` in #11 is at `530e683`,
branch `fix/k1-clock-step`, newer than its `main`. Commit and push inside the submodule first, then the pointer here.

## Open problems

- **YOLO26n on the K1's NPU, don't walk or kick with it yet** (`k1_vision_lab_npu.yaml`): with the NPU
  held at TURBO the whole robot hung several times while the soccer stack ran. With clocks that follow
  the load it has not hung again, sitting and without recording. The cause is not proven. The CPU
  profile with the same vision changes (depth check) has not run on the robot either.
- **The lab YOLO26n takes a gantry caster for a ball**, on the CPU and the NPU: cover the casters or keep
  them out of view before the robot chases on the gantry.
- **Early swing of `K1_kick_rolling_v1` at a still ball:** on the K1 it goes with the walk's phase when
  the kick starts; MuJoCo does not show it. `still_avoid_phase` in `k1_soccer_bt_ours_v1` waits for a
  better phase, `unseen_s` ends a kick that lost its ball. Both are on the robot, with too few kicks since to tell.
- **`pass_mode` does not see the person**: it kicks toward a marked place. Mark only after X and A, and
  again after any return to PREP: the odometry's heading jumps there.
- **The K1 fell standing in PREP (2026-12-31): the left hip roll motor overheated.** Don't let it stand and
  wait; sit it down between runs. `k1_soccer.sh` now refuses to start with a hot leg motor or without the
  remote, and the soccer tasks stop chasing and kicking when one gets hot. They do not sit it down.
  `k1_motor_guard.py` must be copied to the robot together with `k1_soccer.sh`.
- **The K1's `odom` lies at the height of its trunk, not on the floor.** Take the floor from the lower foot
  (`_floor_z` in `vision_node.py`), never z = 0.
- **The detector also takes balls and door frames for robots.** Use only entries of `/ball_chase/robots`
  with `plausible` true, and even those can be wrong far away.
- **Booster's depth image on the K1 reads wrong distances**, by a factor that changes, and our ball range
  prefers it at short range. Not fixed: the tracker only holds back sudden jumps. Needs a test with a tape measure.
- **Stops into damping drop a standing K1.** Healthy runs had short gaps in `/low_state` and in the policy's
  steps: read the comments in `controller_cfg.py` before lowering a timeout.
- **`colcon test` can pass without running anything**: for several Python packages in
  `humanoid_universal` it runs 0 tests. Run `pytest` in the package.
- **Kick code after #9 and #10:** `kick_table.py` and `kick_benchmark.py` were merged by hand.
  The merge commit (`08a37d6`) says neither the tests nor the simulations were run. Run
  `booster/tests`, `kick_table --sim mujoco --ball` with and without `--stance-gate`, and `kick_benchmark` with
  the stance gate.
- **CI does not run `booster/tests`**, only `tests/` and lint. A green pull request says nothing about
  the K1 code in `booster/`: run its tests by hand (command in `booster/README.md`).
- `K.stance_gate_steps()` and `K.stance_error_now()` are gone from `k1_walk.py`: use
  `K1KickPolicy.request_kick()` and `K1KickPolicy.stance_error()`. A branch made before #10 can
  merge without a conflict and still call them.
- `rylen/sim3v3-prototype` reports an aim fix (the aim input is aim / 45°, not radians). Check
  other code that feeds the aim before using it.
- Several branches change `booster/README.md`, `kick_table.py` and the submodule pointer. Merge #11
  before starting new work on those.
- B-Human's networks and every other third-party model in use must be declared in the TDP.

### Open issues

All four are from `ogershony` (2026-10-02), about the team's own robot `triton_humanoid`, unassigned:
#1 URDF and legs-only retargeting for PyRoki (do #3 first), #2 the MuJoCo viewer fails with a
relative `--mjcf` path, #3 rewrite `triton_humanoid.xml` in link-local frames, #4 verify the
hardware parameters (torque and speed limits, inertials, gains).

## Before you touch the robot

`CLAUDE.md` has the rules. In short: agents only read on the robot and the Jetson; anything that
runs, moves or changes something needs a person's explicit yes for that one command. MuJoCo first,
then the gantry with someone at the emergency stop.

## Update log

Newest first, one row per update. Keep the last 30.

| Date | GitHub user | Agent (model) | Branch | What changed |
|---|---|---|---|---|
| 2027-01-01 | `Arcilios` | Claude Opus 5.6 (Claude Code) | `docs/k1-sim-to-real-gap` | New `docs/k1-sim-to-real-gap.md` (documentation only) |
| 2027-01-01 | `Arcilios` | Claude Opus 5.6 (Claude Code) | `k1-platform-adapter` | `booster_k1_vision`: robots seen are published and recorded; a lost ball is looked for on the floor, not at trunk height (replayed on recordings, not run on the robot) |
| 2027-01-01 | `Arcilios` | Claude Opus 5.6 (Claude Code) | `k1-platform-adapter` | Ball search, kick turn limit, tracker against false jumps, `--ball`, motor guard, stops for NaN, hanging policy, lost state and hot motors (simulation only); first passing on the robot; "gantry" corrected to free standing; `booster_deploy` `02990ff`, `humanoid_universal` `530e683` |
| 2026-12-31 | `Arcilios` | Claude Opus 5.6 (Claude Code) | `k1-platform-adapter` | `pass_mode`: pass back and forth with a person (simulation only), `k1_soccer.sh pass` and `mark`; test fixes; `humanoid_universal` `3c929b6` |
| 2026-12-31 | `Arcilios` | Claude Opus 5.6 (Claude Code) | `k1-platform-adapter` | `booster_k1_vision`: YOLO26n on the NPU (off by default), search near the ball first, depth check; hangs and the caster in Open problems |
| 2026-12-30 | `Arcilios` | Claude Opus 5.6 (Claude Code) | `k1-platform-adapter` | K1 soccer setup as it runs on the robot, brought into git; kicks at rolling balls; `booster_deploy` `917d389`, `humanoid_universal` `97ec308` |
| 2026-12-29 | `Arcilios` | Claude Opus 5.6 (Claude Code) | all | Added `AGENTS.md`, `GEMINI.md` and a paragraph in `CLAUDE.md` that point here |
| 2026-12-29 | `Arcilios` | Claude Opus 5.6 (Claude Code) | all | Added the open issues |
| 2026-12-29 | `Arcilios` | Claude Opus 5.6 (Claude Code) | all | First version: summary of all 21 branches and the pull requests |
