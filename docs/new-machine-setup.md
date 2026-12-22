# New computer setup (K1 / RoboCup 2027)

Everything a person or a coding agent needs to go from an empty machine to: the K1 tools
running in simulation, the tests passing, and a connection to the robot. Follow it top to
bottom. Commands run from the repository root unless a step says otherwise.

For an agent: read [`../CLAUDE.md`](../CLAUDE.md) (repo rules) and
[`robocup-2027-qualification.md`](robocup-2027-qualification.md) (goal, deadlines, where the K1
stands) first. Never merge a pull request yourself; a person merges.

## 1. Clone

```bash
git clone --recurse-submodules https://github.com/triton-droids/robocup-simulations
cd robocup-simulations
git submodule update --init booster/booster_deploy
```

Branches:

- **K1 work in progress:** branch `bhuman-k1` (PR #9). It holds the kick exporter, B-Human's
  policies, `deploy_sim.py` and `walk_robustness.py`. Until PR #9 is merged:
  `git checkout bhuman-k1 && git submodule update --init`.
- **The submodule `booster/booster_deploy`** is our fork
  ([triton-droids/booster_deploy](https://github.com/triton-droids/booster_deploy)), branch
  `k1-kick`. It is the code that runs on the robot. Commit and push inside it first, then commit
  the new pointer here.
- **Perception:** a teammate works on branch `k1-perception` (`booster/perception/`).

Third-party ONNX/TorchScript policies are committed as files (no Git LFS needed for `booster/`).

## 2. The K1 simulation environment (mjlab)

The K1 tools (`booster/`) use their own environment: an mjlab checkout at the repo root
(git-ignored), pinned, with its venv. Install [uv](https://docs.astral.sh/uv/) first. Then:

```bash
git clone https://github.com/mujocolab/mjlab.git mjlab
git -C mjlab checkout a982b2105607524dd5f3567e12ae6cbc325113de
(cd mjlab && uv sync)
uv pip install --python mjlab/.venv/bin/python onnxruntime   # B-Human's policies
```

Every shell:

```bash
export PYTHONPATH=booster MUJOCO_GL=disable   # MUJOCO_GL=disable only for headless runs
```

`MUJOCO_GL=disable` turns rendering off; leave it unset for `--video` and viewer commands.
The ProtoMotions environments (`.venv-mujoco`, `.venv-newton`, `.venv-isaaclab`) are a
separate stack; see the top-level [`README.md`](../README.md). Don't mix the two.

## 3. Check that it works

```bash
mjlab/.venv/bin/python -m unittest discover -s booster/tests        # all OK (73 on bhuman-k1)
mjlab/.venv/bin/python booster/deploy_sim.py --task k1_walk --handover
mjlab/.venv/bin/python booster/deploy_sim.py --task k1_bhuman_walk --handover
```

Each `deploy_sim.py` run prints six phases (stand, vx 0.5, vx 1.0, vy 0.3, turn, stand) and no
`FELL` line. B-Human's walk should make about 0.47 m/s at vx 0.5 and 0.95 m/s at vx 1.0.

What each tool is for is in [`../booster/README.md`](../booster/README.md):

| Tool | Does |
|---|---|
| `booster/deploy_sim.py` | Runs a `booster_deploy` task headless through the robot's own code, with Booster's handover |
| `booster/bhuman_k1.py` | B-Human's walk and kick in plain MuJoCo |
| `booster/walk_robustness.py` | Booster's walk vs B-Human's under latency, friction, mass, gains, pushes, sensor errors |
| `booster/k1_mjlab/scripts/kick_table.py` | Kick success table; `--policy bhuman` for theirs |
| `booster/k1_export.py` | Exports our gated kick for the robot |
| `booster/k1_walk.py` | Booster's walk and our kick in plain MuJoCo, with a viewer |

## 4. Connect to the K1

Source: Booster's
[Connect Robot page](https://docs.booster.tech/docs/product-manual/k1/basic-operations/connect-robot/).

**Wired (Ethernet cable to the robot):** the robot is at `192.168.10.102`. Give the computer's
Ethernet adapter a fixed address: `192.168.10.10`, netmask `255.255.255.0`, gateway
`192.168.10.1`. The robot does not hand out addresses: an adapter showing `169.254.x.x` has not
been set yet.

- macOS (needs an admin password; find the adapter's name with
  `networksetup -listallhardwareports`, e.g. `AX88179A` for a USB adapter). Give it the
  address with no router, and keep Wi-Fi first in the service order; otherwise macOS sends
  internet traffic down the robot cable and the internet drops whenever the robot is plugged in
  (list your services with `networksetup -listallnetworkservices` and name them all):

  ```bash
  sudo networksetup -setmanual "<adapter name>" 192.168.10.10 255.255.255.0
  sudo networksetup -ordernetworkservices "Wi-Fi" "<adapter name>" <the other services...>
  ```

  Check: `route -n get default` names the Wi-Fi interface (`en0`), and the robot answers
  `ping`. To undo: `sudo networksetup -setdhcp "<adapter name>"`. In zsh, don't paste
  commands with `# comments` on the same line: zsh treats them as arguments.
- Linux: `sudo ip addr add 192.168.10.10/24 dev <interface>` (find it with `ip link`).

Then:

```bash
ping -c 3 192.168.10.102
ssh booster@192.168.10.102     # initial password: see Booster's Connect Robot page
```

Set up an SSH key once (`ssh-copy-id booster@192.168.10.102`) so tools and agents can log in
without the password. Never commit a password or key to this repository.

**Wi-Fi:** the Booster app puts the robot on a Wi-Fi network and shows its IP; then
`ssh booster@<that IP>`.

On the robot, `booster-cli` (firmware 1.9) has `info`, `robot_info`, `upgrade`, `log` and
`upload_log`; the firmware history is in `/opt/booster/version.txt` (latest entry last).
Booster's services run under systemd (`booster-daemon`, `booster-update-engine`,
`joystick_ros2`).

Our K1 (checked 2026-12-22): "Booster K1_346", K1 Geek; firmware 1.9.0.6; Ubuntu 22.04
aarch64 on a Qualcomm QCS8550 (6 cores, 10 GB RAM). No NVIDIA GPU: no CUDA or TensorRT,
ONNX Runtime has the CPU provider only, so perception must run on the CPU or Qualcomm's
NPU tools. Python 3.10 with torch 2.9 (CPU) and onnxruntime 1.23 preinstalled; ROS 2 Humble.
Cameras: `/dev/video32`, `/dev/video33`. Its clock has no time sync (an hour off).
`~/Workspace` holds other people's repos (another `booster_deploy` fork among them): leave
them; ours goes to `~/booster_deploy`.

## 5. Deploy to the robot

Firmware first: `booster_deploy` needs **1.7.2 or newer** (ours has 1.9.0.6). (B-Human's own robot code needs
exactly 1.7.1; we run their networks through our fork instead.)

From this repository, copy the fork to the robot, then set it up there once:

```bash
rsync -av --exclude .git booster/booster_deploy/ booster@192.168.10.102:~/booster_deploy/
ssh booster@192.168.10.102
cd ~/booster_deploy
python3 -m venv .venv && source .venv/bin/activate && python -m pip install -r requirements.txt
```

Every new shell on the robot: `source .venv/bin/activate`, then
`source /opt/booster/BoosterRos2Interface/install/setup.bash`. Then:

```bash
python scripts/deploy.py --list
python scripts/deploy.py --task k1_walk --exit-mode damping          # Booster's walk
python scripts/deploy.py --task k1_bhuman_walk --exit-mode damping   # B-Human's walk
```

On the remote: **X** enters custom mode (Booster's walk holds the robot standing), **A** hands
over to the task; left stick moves, right stick turns. Keyboard in the terminal: `x`, `r`,
`w`/`s`, `a`/`d`, `q`/`e`, space to stop. Ctrl-C ends the run into the exit mode.

Rules for every robot run:

- Rehearse the exact task with `booster/deploy_sim.py --task <task> --handover` first.
- First runs of any policy on the gantry, with someone at the e-stop.
- Write what happened (speeds, falls, policy rate from the `METRICS policy_step` line, the
  firmware version) in the commit message of the change that was tested, not in a README.

## 6. Where things stand (update when it changes)

- Walks: Booster's `k1_walk` and B-Human's `k1_bhuman_walk` both pass every simulation check.
  B-Human's tracks speed better and survives harder pushes. First robot runs: 2026-12-22.
- Kicks: B-Human's kick beats ours in simulation (ball 4.4-4.7 m/s vs 1.8-2.6, no falls). Both
  need the ball's position relative to the robot from perception, which isn't ready.
- Known fix in our fork: Booster's `CpuOnnxRunner` returned stale outputs for ONNX models with
  a dynamic batch axis (fixed in `k1-kick`, commit `d07d3b4`). Keep it if you rebase on Booster.
