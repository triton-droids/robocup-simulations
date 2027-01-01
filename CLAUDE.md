# robocup-simulations

**Before you start**, read the newest `AGENT_PLS_READ.md` (who is doing what, on which branch):
`git fetch origin && git show origin/docs/agent-pls-read:AGENT_PLS_READ.md`. **Every push updates
it**, signed with your GitHub username, agent and model; the file says how.

Read `README.md` for setup and `docs/protomotions.md` before touching `third-party/`.

On a new computer, or before working on the Booster K1: follow `docs/new-machine-setup.md`
(clone, mjlab environment, checks, connecting to the robot, deploying). What the robot has
(body, cameras, compute, topics, Booster's built-in features): `docs/k1-robot-reference.md`.

## Keep the repo root clean

- `results/` and `output/` directories belong **directly under the experiment that produced
  them**: `robocup_rl/experiments/<name>/results/<run>/` and
  `robocup_rl/experiments/<name>/output/`. They must never appear at the repo root or anywhere
  else in the tree.
- ProtoMotions writes both relative to the current working directory (`results/<experiment>`
  from the trainer, `output/renderings/` from the recorder as soon as any simulator starts), so
  always launch training and inference from inside `robocup_rl/experiments/<name>/`.
- `pytest` runs from the repo root; `tests/conftest.py` moves each test into a temporary
  directory so simulator start-up cannot drop `output/` here.
- Job-scheduler logs (SLURM `-o`) go under `~/.cache/`, never into the repo.
- If a stray `results/` or `output/` shows up at the root, delete it and fix whatever launched
  from the wrong directory; do not add it to `.gitignore`.

## Environments

One named env per simulator at the root (`.venv-mujoco`, `.venv-newton`, `.venv-isaaclab`).
MuJoCo is for inspecting and evaluating on CPU only; training runs on Newton or IsaacLab on
the GPU node.

## Markdown

- When prose names a class whose definition is in this tree (ours or a vendored subtree), link
  the first mention in the file to the defining file with a relative path:
  [`MdpComponent`](third-party/protomotions/protomotions/envs/mdp_component.py). Link the file
  only, never a `#L<n>` line anchor; anchors go stale on the next edit. Later mentions in the
  same file and names inside code blocks stay plain, as do classes from pip packages (Newton's
  `SolverMuJoCo`), which have no file here.

## The goal: RoboCup 2027

The team's main goal is to qualify for the RoboCup 2027 Humanoid Soccer League with the
Booster K1. Read `docs/robocup-2027-qualification.md` before planning work. Rules that shape
the code:

- The K1 plays in the Middle division: FIFA size 3 or 4 ball, artificial turf 20–30 mm, field
  6 × 9 to 9 × 14 m. The kick currently trains on a size 1 ball on a flat floor; don't assume
  that is the competition ball.
- The K1 is a pre-approved standard platform. Hardware changes may cost that status: ask first.
- Every third-party component used to play soccer is declared in the Team Description Paper.
  When you add a dependency, model or policy from elsewhere, say so in the PR.
- On the robot: all sensing and processing on board, a GameController client (UDP 3838/3939),
  team messages as UDP broadcast on port 10000 + team number, ≤ 512 bytes, ≤ 12,000 per game.
- The application video must show the physical robot playing autonomously; prefer work that
  gets skills onto the real robot over simulation-only results.

## booster/ (Booster K1, mjlab)

- A separate stack from ProtoMotions: mjlab's own environment (`mjlab/.venv`, a checkout at
  the root), `PYTHONPATH=booster`, commands run from the repo root. See `booster/README.md`.
- Exception to "Keep the repo root clean": mjlab's tools write `logs/` (training) and `runs/`
  (evaluations, videos, copies of Antioch runs) under the directory they run from, the root.
  Both are git-ignored at the root. Don't move them elsewhere without updating the scripts'
  defaults and the README commands together.
- Two K1 setups exist and must not be mixed: `robots/booster_k1/` with the gains in
  `robocup_rl/robots/booster_k1.py` (ProtoMotions, Booster's training-time gains), and
  `booster/assets/K1/` with `booster/k1_contract.py` (`booster_deploy`'s walk gains, default
  pose and observation layout). A policy runs on the robot with the setup it was trained on;
  say which in its file or README entry.
- `booster/k1_contract.py` is the contract with `booster_deploy`; a policy fine-tuned from
  `k1_walk.pt` must keep it.
- `booster/booster_deploy` is a submodule (branch `k1-kick` of our fork). Commit and push inside
  it first, then commit the new pointer here.
- Results (measured numbers, dates) go in commit messages, not READMEs. Policy files in
  `booster/policies/` name their provenance in `booster/policies/UPSTREAM.txt`.
- Anything that runs on the real robot is tested in MuJoCo first; first runs on hardware are on
  a gantry with someone at the emergency stop.

- **Every run on the robot is logged.** `deploy.py` does it by itself
  (`booster_deploy/utils/run_log.py`): each run leaves `~/triton/logs/runs/<time>_<task>/` with
  `run.json` (task, command line, deployed version, start, end, how it ended) and `console.log`
  (all it printed, the kicks and stops included). Pass `--note "<where and how>"` (gantry or
  floor, ball, battery, who was at the stop). Don't start a policy on the robot any other way,
  don't add a switch that turns the log off, and a new task prints one line for each thing it
  decides (a kick started, why it ended, why chasing stopped) so the log says what it did. After
  a session, copy the new run folders to `runs/robot/` here and name them in the commit message
  that reports the result.

- **Robot and Jetson:** agents run only read-only commands there on their own (listing, reading
  files, `ros2 topic echo/info/hz`, status checks). Anything that runs a program, moves the robot
  or changes the robot (`deploy.py`, publishing topics, mode changes, copying files, starting
  processes, sudo/systemctl) is described first, what it runs and what it does, and waits for the
  user's explicit yes; one yes covers one command.
