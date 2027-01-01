# Booster Platform Adapter (K1 / T1)

ROS 2 packages that drive a Booster K1 or T1 through Booster's **high-level** locomotion API
(`B1LocoClient`: `Move`, `RotateHead`, `VisualKick`, `GetUp`, `ChangeMode`). They implement
the cross-platform contract of
[triton-droids/embedded](https://github.com/triton-droids/embedded) (`platform_interfaces`:
`HighLevelAction`, `GazeTarget`, `PlatformStatus`), allowing embedded's perception, safety,
localization, and behavior-tree stack to run unchanged on Booster hardware or on a MuJoCo K1.

> **Role in the stack:** This adapter is the high-level baseline and fallback path using
> Booster's built-in walk/kick. The primary competition locomotion path runs our custom RL
> policies in Custom mode through `booster/booster_deploy` (see
> [booster/README.md](../../README.md) and
> [docs/robocup-2027-qualification.md](../../../docs/robocup-2027-qualification.md)).

Moved here from `triton-droids/embedded` (`platforms/booster/`, branch
`feat/platform-abstraction`) so all Booster K1 code lives in `robocup-simulations` while
`platform_interfaces` stays shared in `embedded`.

---

## Packages

| Path | Responsibility |
| --- | --- |
| `booster/ros/booster_sdk_client/` | Pure Python (zero ROS imports): `B1LocoClient` API IDs, `RobotMode` enums, and JSON payloads (`sdk_protocol.py`); `python_sdk` and `ros2_rpc` transports (`sdk_real.py`, lazy imports); offline dry-run stub (`sdk_stub.py`); MuJoCo K1 simulator backend (`sdk_mujoco.py`); capability manifests (`caps/platform_caps_{k1,k1_slow,t1}.yaml`, loaded by `caps.py`). |
| `booster/ros/booster_platform_adapter/` | ROS 2 adapter node (`adapter_node.py`), launch files (`booster_adapter.launch.py`, `booster_robot.launch.py`), Booster safety supervisor config (`config/safety_booster.yaml`), and first-boot host diagnostic (`scripts/check_booster_host.py`). |

### SDK Backends (`sdk_backend`)

| Backend | Requires | Behavior |
| --- | --- | --- |
| `stub` (default with `dry_run:=true`) | Nothing | Logs exact `B1LocoClient` calls without touching hardware. For offline dev and CI. |
| `python_sdk` | `booster_robotics_sdk_python` | Native FastDDS `ChannelFactory.Instance().Init(...)` + `B1LocoClient`. |
| `ros2_rpc` | `booster_msgs/msg/RpcReqMsg` | Publishes on `LocoApiTopicReq` matching `robocup_demo`'s `robot_client.cpp` wire format. |
| `auto` (with `dry_run:=false`) | Either above | Tries `python_sdk`, then falls back to `ros2_rpc`. |
| `mujoco` (with `dry_run:=false`) | `mujoco`, `torch` | Runs a real-time MuJoCo K1 driven by `booster/k1_walk.py` (`k1_walk.pt`). Never chosen by `auto`. |

---

## Interface & Topic Mapping

Protocol constants, API IDs, enums, and JSON schemas match
`BoosterRobotics/booster_robotics_sdk` (`b1_loco_client.hpp`, `b1_loco_api.hpp`,
`b1_api_const.hpp`, `robot_shared.hpp`) and `BoosterRobotics/robocup_demo`
(`robot_client.cpp`, `Kick.msg`, `FallDownState.msg`, `RpcReqMsg.msg`), both Apache-2.0.

| Generic interface (`embedded`) | Booster call / topic | Notes |
| --- | --- | --- |
| `HighLevelAction` (`vx`, `vy`, `wz`) | `Move(vx, vy, vyaw)` (`kMove = 2001`) | Clamped to `caps_file` limits; zeroed on `valid_until` expiry or command timeout. Fair-scheduled in `_SdkDispatcher` so repeated identical `ChangeMode` calls coalesce and never starve `Move()` at 20 Hz. |
| `HighLevelAction.gaze`, `GazeTarget` | `RotateHead(pitch, yaw)` (`kRotateHead = 2004`) | Supports `MODE_ANGLES` and `MODE_POINT_3D` (TF2 projection accounting for K1 `head_pitch_height_m = 0.248 m`). |
| `HighLevelAction` (`kick_type`) | `VisualKick(start, version)` (`kVisualKick = 2038`) + `rt/kick_ball` | Automatically sends `VisualKick(False)` after `kick_duration_s`. |
| `HighLevelAction` (`MODE_GETUP`) | `GetUp(version)` (`kGetUp = 2008`) | Uses `kV2` on K1, falls back to `kV1` on T1; suppresses `Move()` in the same cycle. |
| `HighLevelAction` (`MODE_*`), `/safety/estop` | `ChangeMode(RobotMode)` (`kChangeMode = 2000`) | Edge-triggered on a dedicated worker thread; e-stop is fail-closed and also gates `/platform/gaze_target`. |
| `rt/imu/data`, `rt/odom`, `rt/joint_states`, `rt/tf` | `/imu/data` (+ `/imu/data_raw`), `/odom`, `/joint_states`, `/tf` | Non-mutating frame normalization: `trunk` is rewritten to REP-105 `base_link` on relayed `/odom`, `/imu/data*`, and `/tf`. |
| `rt/fall_down` (`FallDownState`) | `PlatformStatus.fallen`, `state` | Active when `booster_interface` is installed. |
| `rt/battery_state` (`BatteryState`) | `PlatformStatus.battery_percentage`, `battery_voltage_v` | Active when `booster_interface` is installed. |

### Booster K1 Camera & Sensor Defaults

`booster_sdk_client/caps/platform_caps_k1.yaml` (and `platform_caps_k1_slow.yaml`) reflect
the K1 **D-Robotics X5 wide-angle stereo camera** (`CAMERA_Model_BOOSTER_MIPI`, no head IMU):

- **Resolution & FOV**: `544×448 @ 30 fps`, HFOV `~103.7°`, VFOV `~93.1°` (`frame_id: head_color_optical_frame`, verified on physical K1)
- **Topics**:
  - Rectified RGB: `/boostercamera/head/rgb` (`/boostercamera/head/rgb/camera_info`)
  - Aligned depth (`16UC1`, mm): `/boostercamera/head/depth`
  - Depth CameraInfo: `/boostercamera/head/depth/camera_info`
- In `booster_robot.launch.py`, leaving `camera_info_topic` empty auto-selects
  `/boostercamera/head/depth/camera_info` on `booster_k1` and
  `/camera/camera/color/camera_info` on `booster_t1` when `enable_gaze_tracking:=true`.
- Any fields marked `TODO` in `platform_caps_*.yaml` have not yet been measured on physical
  hardware.

---

## Build

Requires `platform_interfaces` (and optionally `humanoid_safety`, `humanoid_vision`,
`humanoid_bringup`) from `triton-droids/embedded` branch `feat/platform-abstraction`
(commit `170314e6` or later).

### Option A — Full Isolated Build from `embedded` (Recommended)

`embedded`'s `scripts/build_platform.sh` builds all universal packages alongside
`booster_sdk_client` and `booster_platform_adapter` into isolated `build/booster` and
`install/booster` directories:

```bash
cd <embedded>
source /opt/ros/humble/setup.bash    # or /opt/ros/jazzy/setup.bash
BOOSTER_ROS_DIR=<robocup-simulations>/booster/ros \
  scripts/build_platform.sh booster_k1            # add --sequential on 7–8 GB Jetson
source install/booster/setup.bash
```

### Option B — Minimal Standalone Adapter Workspace

If you only need the adapter without the full `embedded` perception/BT stack:

```bash
mkdir -p ~/k1_ws/src && cd ~/k1_ws/src
ln -s <robocup-simulations>/booster/ros/booster_sdk_client .
ln -s <robocup-simulations>/booster/ros/booster_platform_adapter .
ln -s <embedded>/control/platform_interfaces .
cd ~/k1_ws && source /opt/ros/humble/setup.bash
colcon build --symlink-install \
  --packages-select platform_interfaces booster_sdk_client booster_platform_adapter
source install/setup.bash
```

---

## Running & First-Boot Workflow

### 1. Host Preflight Diagnostic (Physical K1/T1)

Before enabling motion on a physical robot (keep the robot on a gantry), verify installed
Booster SDK packages, DDS environment (`ROS_LOCALHOST_ONLY=0` for cross-board discovery),
and live sensor/camera topics (`imu`, `odom`, `tf`, `stereonet`, `rectif`, `x5camera`):

```bash
source <workspace>/install/setup.bash
python3 booster/ros/booster_platform_adapter/scripts/check_booster_host.py
```

It prints copy-pasteable first-boot commands with any detected topic overrides.

### 2. Adapter-Only Launch (`booster_adapter.launch.py`)

```bash
# Offline dry-run stub (no Booster SDK required)
ros2 launch booster_platform_adapter booster_adapter.launch.py \
  platform_model:=booster_k1 dry_run:=true

# On the robot (tries python_sdk, then ros2_rpc)
ros2 launch booster_platform_adapter booster_adapter.launch.py \
  platform_model:=booster_k1 dry_run:=false sdk_backend:=auto
```

### 3. Adapter + Safety + Optional Gaze/ActionMux (`booster_robot.launch.py`)

`booster_robot.launch.py` launches `booster_adapter_node` together with `embedded`'s
`humanoid_safety` supervisor (`config/safety_booster.yaml`: IMU fall, timeout, and stuck
checks), plus optional `humanoid_vision/gaze_tracker_node` (`enable_gaze_tracking:=true`)
and `humanoid_bringup/action_mux_node` (`enable_action_mux:=true`):

```bash
# Safe first-boot base on gantry (slow caps: 0.3 / 0.1 / 0.5, e-stop -> kPrepare)
ros2 launch booster_platform_adapter booster_robot.launch.py \
  platform_model:=booster_k1 dry_run:=false sdk_backend:=ros2_rpc \
  estop_mode:=kPrepare localhost_only:=0 \
  caps_file:=platform_caps_k1_slow.yaml

# Soccer mode with gaze tracking enabled
ros2 launch booster_platform_adapter booster_robot.launch.py \
  platform_model:=booster_k1 dry_run:=false sdk_backend:=auto \
  use_soccer_mode:=true enable_gaze_tracking:=true

# Dry-run adapter + safety + K1 ball vision + gaze
ros2 launch booster_platform_adapter booster_robot.launch.py \
  platform_model:=booster_k1 dry_run:=true booster_topic_prefix:=/ \
  enable_vision:=true enable_gaze_tracking:=true
```

`enable_vision:=true` needs [`booster_k1_vision`](../booster_k1_vision/README.md) and its Python
requirements. Do not combine it with `embedded`'s full-stack profiles: they start their own detector.

### 4. Full Stack via `embedded` Launch Profiles

With Option A built and sourced, launch the full perception + VO + BT + Booster stack from
`<embedded>` using `config/launch_profiles.json` (`booster_k1_dry_run`,
`booster_k1_first_boot`, `booster_k1_base`, `booster_k1_real`, `booster_t1_dry_run`,
`booster_t1_real`):

```bash
cd <embedded> && source install/booster/setup.bash
ros2 launch launch/run.launch.py profile:=booster_k1_first_boot \
  booster_dry_run:=false booster_sdk_backend:=auto
```

### Key Launch Arguments

| Argument | Default | Where | Purpose |
| --- | --- | --- | --- |
| `platform_model` | `booster_k1` | both | `booster_k1` or `booster_t1` |
| `dry_run` | `true` | both | `true` forces stub backend; `false` uses `sdk_backend` |
| `sdk_backend` | `auto` | both | `auto`, `stub`, `python_sdk`, `ros2_rpc`, or `mujoco` |
| `caps_file` | `''` | both | Override manifest (e.g. `platform_caps_k1_slow.yaml` for first boot) |
| `use_soccer_mode` | `false` | both | Request `RobotMode::kSoccer` instead of `kWalking` |
| `estop_mode` | `kDamping` | both | Booster mode requested on `/safety/estop=True` (`kDamping` or `kPrepare`) |
| `require_estop_mode` | `auto` | both | Fail-closed before first `/safety/estop` (`auto` = `true` when `dry_run:=false`) |
| `verify_mode` | `auto` | node parameter | Read the robot's own mode from `booster_rpc_service` twice a second (`auto` = `true` when `dry_run:=false`). Unreadable for 3 s, or Custom without `head_only`: `ready_for_commands` is false. Needs `booster_interface` |
| `localhost_only` | `0` | `booster_robot` | `0` enables cross-board DDS discovery; `1` confines to localhost |
| `enable_safety` | `true` | `booster_robot` | Start `humanoid_safety` supervisor (`config/safety_booster.yaml`) |
| `enable_gaze_tracking` | `false` | `booster_robot` | Start `humanoid_vision/gaze_tracker_node` |
| `camera_info_topic` | `''` | `booster_robot` | Empty auto-picks K1 `/boostercamera/head/depth/camera_info` or T1 D435 `camera_info` |
| `enable_vision` | `false` | `booster_robot` | K1 only: start `booster_k1_vision`. With `enable_gaze_tracking:=true` its parameters also configure the gaze node, and `camera_info_topic` is ignored |
| `vision_params_file` | `''` | `booster_robot` | Vision and gaze parameters (empty: `k1_vision.yaml`) |
| `vision_publish_camera_tf` | `false` | `booster_robot` | Publish the `default_cam` transform needed by `k1_vision_raw.yaml` |
| `enable_action_mux` | `false` | `booster_robot` | Start `humanoid_bringup/action_mux_node` |
| `restamp_imu_to_local_clock` | `false` | `booster_robot` | Re-stamp incoming IMU messages to local ROS clock on cross-board setups |

---

## Simulated K1 (`sdk_backend:=mujoco`)

`booster_sdk_client/sdk_mujoco.py` answers the exact same SDK calls with a K1 in MuJoCo:
Booster's walk (`booster/k1_walk.py`, `k1_walk.pt`, 50 Hz policy, 500 Hz joint PD) on the K1
MJCF, stepped in real time (`sim_realtime_factor`). It publishes `rt/odom`, `rt/imu/data`,
`rt/joint_states`, and **50 Hz dynamic `trunk -> camera_color_optical_frame` TF on `rt/tf`**
from the MJCF, which `booster_adapter_node` relays and normalizes to `base_link` just as on
the robot.

It is a lightweight physics proxy rather than Booster's firmware:

| Call / Event | Simulated behavior |
| --- | --- |
| `ChangeMode` | `kPrepare` stands (walk policy, zero command); `kWalking`/`kSoccer` follow `Move`; `kDamping` applies joint damping only; `kCustom` holds default pose. Refused while fallen. |
| `Move` | Clipped to `k1_walk.pt` training ranges; ignored outside `kWalking`/`kSoccer`. |
| `RotateHead` | Drives head joints with the walk's head PD gains (updates dynamic camera TF on `rt/tf`). |
| `GetUp` | Resets a fallen robot upright at its current `(x, y, yaw)` (no stand-up animation). |
| `VisualKick` | Recorded only (no Booster built-in kick controller in sim). |
| Fall (`tilt > 60°`) | Automatically switches to `kDamping`, mirroring Booster's fall protection. |

The ROS Python (3.10 on Humble / 3.12 on Jazzy) must be able to import `mujoco` and `torch`:

```bash
uv venv --python /usr/bin/python3 --system-site-packages ~/k1_sim_venv
uv pip install --python ~/k1_sim_venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python ~/k1_sim_venv/bin/python mujoco "numpy<2"
export PYTHONPATH=~/k1_sim_venv/lib/python3.10/site-packages:$PYTHONPATH   # match your Python version
ros2 launch booster_platform_adapter booster_adapter.launch.py dry_run:=false sdk_backend:=mujoco
```

`sdk_mujoco.py` locates `booster/k1_walk.py` via `sim_booster_dir`, then `$K1_BOOSTER_DIR`,
then the source tree (when built with `colcon build --symlink-install`). E-stop stays
fail-closed as on hardware: publish `/safety/estop = false` (transient-local QoS) or run
with `enable_safety:=true` before actions are accepted.

---

## Tests

```bash
# Pure-Python SDK client, caps, dispatcher protocol, and MuJoCo sim tests (no ROS required)
PYTHONPATH=booster/ros/booster_sdk_client \
  python3 -m pytest booster/ros/booster_sdk_client/test

# ROS 2 adapter & launch integration tests (after sourcing the built workspace)
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest booster/ros/booster_platform_adapter/test
```

The MuJoCo tests (`test_sdk_mujoco.py`, `test_adapter_drives_mujoco_k1_end_to_end`) skip
automatically when `mujoco` or `torch` is unavailable; run them with the `PYTHONPATH` setup
above to exercise the full simulated K1 loop.
