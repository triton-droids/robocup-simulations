# robocup-simulations

Simulation, policy training and robot deployment for Triton Droids' RoboCup humanoids (the
team's own robot and the Booster K1). The goal is to qualify for the RoboCup 2027 Humanoid
Soccer League with the K1: see [docs/robocup-2027-qualification.md](docs/robocup-2027-qualification.md)
for the deadlines, the application and where the K1 stands.

Two training stacks and the Booster ROS 2 platform adapter live here side by side:

- [NVIDIA ProtoMotions](https://github.com/NVlabs/ProtoMotions) (`robocup_rl/`, Newton and
  IsaacLab on the GPU). ProtoMotions and the IsaacLab revision it is tested against are
  vendored as git subtrees under `third-party/`.
- mjlab (`booster/`): the K1 kick, trained on top of Booster's own walking policy, and the
  code that runs it on the robot. Its setup and commands are in
  [booster/README.md](booster/README.md).
- Booster ROS 2 platform adapter (`booster/ros/`): bridges
  [triton-droids/embedded](https://github.com/triton-droids/embedded)'s generic
  `platform_interfaces` to Booster's high-level locomotion API (`python_sdk`, `ros2_rpc`,
  `stub`, and a MuJoCo simulated K1 backend `sdk_backend:=mujoco`). See
  [booster/ros/booster_platform_adapter/README.md](booster/ros/booster_platform_adapter/README.md).

Clone with the submodule: `git clone --recurse-submodules`, or in an existing clone
`git submodule update --init`.

Before touching anything under `third-party/`, read [docs/protomotions.md](docs/protomotions.md).

New computer, or working on the Booster K1: start with
[docs/new-machine-setup.md](docs/new-machine-setup.md). The robot's measured specs:
[docs/k1-robot-reference.md](docs/k1-robot-reference.md).

## Layout

| Path                      | What                                                                                              |
| ------------------------- | ------------------------------------------------------------------------------------------------- |
| `robots/<robot>/`         | Robot descriptions (MJCF, meshes). See `robots/triton_humanoid/README.md` and `robots/booster_k1/README.md`. |
| `robocup_rl/`             | Our package: robot configs and one directory per experiment, each holding its own `results/`. Installed editable by `uv sync`; registers robots with ProtoMotions via entry points. |
| `tests/`                  | `pytest` smoke tests (needs the `dev` extra).                                                     |
| `third-party/`            | Vendored ProtoMotions and IsaacLab subtrees. Owner approval needed for edits.                      |
| `booster/`                | Booster K1 with mjlab: Booster's walk policy, our kick (training, policies, clips) and the policy contract for the robot. See `booster/README.md`. |
| `booster/booster_deploy/` | Submodule: our fork of Booster's deployment code (`triton-droids/booster_deploy`, branch `k1-kick`). Runs policies on the robot and in MuJoCo. |
| `booster/ros/`            | ROS 2 platform packages (`booster_sdk_client`, `booster_platform_adapter`) bridging `triton-droids/embedded` to Booster K1/T1 (real SDK, ROS 2 RPC, dry-run stub, and MuJoCo K1 sim). See [booster/ros/booster_platform_adapter/README.md](booster/ros/booster_platform_adapter/README.md). |
| `antioch.yaml`, `antioch/` | Antioch cloud GPU project for `booster/` (mjlab image). |
| `docs/`                   | ProtoMotions notes, tutorials, and the RoboCup 2027 qualification checklist.                       |

## Usage

With an environment active (see below).

### Tests

```sh
pytest                                                   # whole suite; Newton cases skip without a GPU
pytest tests/test_triton_humanoid.py::test_kinematics    # one test
pytest -k newton -v                                      # by keyword, here the Newton cases (GPU)
pytest tests/test_isaaclab.py --robot booster_k1         # IsaacLab (GPU); runs alone, one robot per process
```

Tests need the `dev` extra. The IsaacLab file stays separate because Isaac Sim must start
before torch is imported.
CI (`.github/workflows/ci.yml`) runs ruff and this suite in the MuJoCo env on every PR; the
GPU cases stay manual.

### Training

Every experiment is one directory, `robocup_rl/experiments/<experiment>/`, holding a
`config.py`; [docs/tutorials/adding-an-experiment.md](docs/tutorials/adding-an-experiment.md)
walks through adding one. The command is the same for all of them; only `<experiment>` and
`<run>` change:

```sh
cd robocup_rl/experiments/<experiment>              # outputs go to this directory's results/<run>/
protomotions-train-agent --robot-name triton_humanoid --simulator newton \
  --num-envs 1024 --batch-size 4096 --motion-file none \
  --experiment-path config.py --experiment-name <run> --headless \
  --training-max-iterations 1000 --use-wandb --wandb-project robocup-triton-humanoid
```

- `--robot-name` is any registered robot: `triton_humanoid` or `booster_k1`.
- Train on Newton or IsaacLab (GPU). The MuJoCo env is for inspecting and evaluating only.
- Re-running with the same `--experiment-name` resumes from `results/<run>/last.ckpt`.
- `--batch-size` must divide `--num-envs` × 32. `--motion-file none` is required by the CLI for
  motion-free experiments. Drop `--use-wandb ...` for TensorBoard only; W&B reads its key from
  `~/.netrc` (`wandb login` writes it, `wandb login --verify` checks it).

## Environments

ProtoMotions supports several physics backends, and their dependencies conflict
(different torch, wandb, and tensordict pins), so **each simulator gets its own named
environment at the repo root**. Create the ones you need; activate one at a time.

| Environment      | Simulator | Python | Needs                      | Use it for                                |
| ---------------- | --------- | ------ | -------------------------- | ----------------------------------------- |
| `.venv-mujoco`   | MuJoCo    | 3.11   | nothing (CPU, any OS*)     | local debugging, single-env inference     |
| `.venv-newton`   | Newton    | 3.11   | NVIDIA GPU                 | GPU training without Isaac Sim            |
| `.venv-isaaclab` | IsaacLab  | 3.12   | NVIDIA GPU, Linux x86_64   | large-scale training, Isaac Sim rendering |

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) once; it downloads
the right Python for each environment.

The pattern is the same for every environment:

```sh
uv venv .venv-<sim> --python <version>   # create, once
source .venv-<sim>/bin/activate          # select
uv sync --active ...                     # install or update into the active env
```

Once an environment is active, run `python`, `protomotions`, `protomotions-train-agent`,
and so on directly. Do **not** use `uv run` without `--active`: it targets `.venv`, which
does not exist here, and would quietly create a fourth environment.

### MuJoCo

```sh
uv venv .venv-mujoco --python 3.11
source .venv-mujoco/bin/activate
uv sync --active --extra mujoco          # installs third-party/protomotions and robocup_rl in place
protomotions info --json                 # smoke test: prints the asset root and which simulators import
```

If `uv sync` cannot resolve on your platform (older macOS, see above) but you have a working
env anyway, `uv pip install --no-deps -e .` still installs `robocup_rl` and its entry points.

### Newton

Same project, different extra and name:

```sh
uv venv .venv-newton --python 3.11
source .venv-newton/bin/activate
uv sync --active --extra newton
protomotions info --json
```

Maintenance is identical to MuJoCo with `--extra newton`.

### IsaacLab

IsaacLab is not on PyPI, so `third-party/IsaacLab` is vendored at the commit ProtoMotions is
pinned to, with its own `uv.lock`. Sync it first, then add ProtoMotions on top (`uv sync`
removes anything not in that lock, so ProtoMotions goes last). Needs Linux x86_64, glibc 2.35+,
and an NVIDIA driver.

```sh
uv venv .venv-isaaclab --python 3.12 --seed
source .venv-isaaclab/bin/activate

# 1. IsaacLab (editable) + Isaac Sim 6.0 + torch cu128, from the committed lock (several GB)
uv sync --active --project third-party/IsaacLab --extra isaacsim

# 2. ProtoMotions (editable) and robocup_rl. The pillow override settles an Isaac Sim / moviepy pin conflict.
UV_EXTRA_INDEX_URL=https://pypi.nvidia.com UV_INDEX_STRATEGY=unsafe-best-match UV_PRERELEASE=allow \
  uv pip install --override <(echo pillow==12.1.1) -e "third-party/protomotions[isaaclab,dev]"
uv pip install --no-deps -e .

# 3. Accept the Isaac Sim EULA for headless runs
export OMNI_KIT_ACCEPT_EULA=yes
protomotions info --json
```

Do not add upstream's `requirements_isaaclab.txt` on top; its floors override the pins.

- **After a ProtoMotions sync merge:** re-run step 2.
- **Re-sync IsaacLab's own packages** (rare): `uv sync --active --inexact --project third-party/IsaacLab --extra isaacsim`.
- **Do not move or delete `third-party/IsaacLab`** while the env exists; it is installed editable.

### Which one am I in?

```sh
python -c "import protomotions, sys; print(sys.prefix, protomotions.__file__)"
```

The prefix names the environment; the module path should always be inside this repo's
`third-party/protomotions`.
