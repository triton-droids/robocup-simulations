# Booster platform adapter (K1 / T1)

A ROS 2 node that drives a Booster K1 or T1 through Booster's **high-level** locomotion API
(`B1LocoClient`: `Move`, `RotateHead`, `VisualKick`, `GetUp`, `ChangeMode`). It takes the
generic action interface of [triton-droids/embedded](https://github.com/triton-droids/embedded)
(`platform_interfaces`: `HighLevelAction`, `GazeTarget`, `PlatformStatus`), so embedded's
perception and behavior tree can run on a Booster robot.

This is **not** the competition path. The K1 plays through `booster/booster_deploy`
(our policies in Custom mode) and Booster's `robocup_demo`; see `booster/README.md` and
`docs/robocup-2027-qualification.md`. Use this adapter as a fallback and as a baseline with
Booster's own walk and kick.

Moved here from embedded (`platforms/booster/`, branch `feat/platform-abstraction`), so that all
K1 code lives in this repository.

## Packages

| Path | What it is |
|---|---|
| `booster/ros/booster_sdk_client/` | No ROS imports: `B1LocoClient` API ids, modes and JSON bodies (`sdk_protocol.py`), the `python_sdk` and `ros2_rpc` backends (`sdk_real.py`, lazy imports), a dry-run stub (`sdk_stub.py`), a simulated K1 (`sdk_mujoco.py`), and the capability manifests (`caps/platform_caps_*.yaml`, loaded by `caps.py`) |
| `booster/ros/booster_platform_adapter/` | The ROS 2 node (`adapter_node.py`), its launch files, the Booster safety config, and `scripts/check_booster_host.py` (first-boot check of the SDK, DDS settings and topics on the robot) |

Backends (`sdk_backend`):

- `stub` (the default, `dry_run:=true`): no Booster SDK; logs the exact `B1LocoClient` calls it
  would make. For offline work and CI.
- `python_sdk`: Booster's `booster_robotics_sdk_python` (`ChannelFactory.Instance().Init(...)`
  and `B1LocoClient` over FastDDS).
- `ros2_rpc`: `booster_msgs/msg/RpcReqMsg` on `LocoApiTopicReq`, the wire format of
  `robocup_demo`'s `src/brain/src/robot_client.cpp`.
- `auto` (with `dry_run:=false`): `python_sdk`, then `ros2_rpc`.
- `mujoco` (with `dry_run:=false`): a simulated K1, see below. Never chosen by `auto`.

## Interface mapping

Constants, API ids, enums and JSON fields follow `BoosterRobotics/booster_robotics_sdk`
(`b1_loco_client.hpp`, `b1_loco_api.hpp`, `b1_api_const.hpp`, `robot_shared.hpp`) and
`BoosterRobotics/robocup_demo` (`robot_client.cpp`, `Kick.msg`, `FallDownState.msg`,
`RpcReqMsg.msg`), both Apache-2.0.

| Generic interface | Booster call / topic | Notes |
|---|---|---|
| `HighLevelAction` (`vx`, `vy`, `wz`) | `Move(vx, vy, vyaw)`, `kMove = 2001` | Clamped to the caps manifest; zeroed when `valid_until` passes or the command times out |
| `HighLevelAction.gaze`, `GazeTarget` | `RotateHead(pitch, yaw)`, `kRotateHead = 2004` | `MODE_ANGLES`, or `MODE_POINT_3D` projected through TF2 |
| `HighLevelAction` (`kick_type`) | `VisualKick(start, version)`, `kVisualKick = 2038`, plus `rt/kick_ball` | Stopped with `VisualKick(False)` after `kick_duration_s` |
| `HighLevelAction` (`MODE_GETUP`) | `GetUp(version)`, `kGetUp = 2008` | `kV2` is K1 only; a T1 falls back to `kV1`. No `Move()` in the same cycle |
| `HighLevelAction` (`MODE_*`), `/safety/estop` | `ChangeMode(RobotMode)`, `kChangeMode = 2000` | Edge-triggered, on a worker thread; the e-stop is fail-closed and also gates `/platform/gaze_target` |
| `rt/imu/data`, `rt/odom`, `rt/joint_states`, `rt/tf` | `/imu/data` (+ `/imu/data_raw`), `/odom`, `/joint_states`, `/tf` | `trunk` is renamed to the REP-105 `base_link` |
| `rt/fall_down` (`booster_interface/msg/FallDownState`) | `PlatformStatus.fallen`, `state` | When `booster_interface` is installed |
| `rt/battery_state` (`booster_interface/msg/BatteryState`) | `PlatformStatus.battery_percentage`, `battery_voltage_v` | When `booster_interface` is installed |

The caps manifests' `TODO` fields have not been measured on a robot.

## Build and run

The adapter needs `platform_interfaces` from embedded. Build it in the same workspace, from
embedded commit `2bd4ecf2` (branch `feat/platform-abstraction`) or later:

```bash
mkdir -p ~/k1_ws/src && cd ~/k1_ws/src
ln -s <robocup-simulations>/booster/ros/booster_sdk_client .
ln -s <robocup-simulations>/booster/ros/booster_platform_adapter .
ln -s <embedded>/control/platform_interfaces .
cd ~/k1_ws && source /opt/ros/humble/setup.bash
colcon build --packages-select platform_interfaces booster_sdk_client booster_platform_adapter
source install/setup.bash
```

```bash
# The adapter alone, dry run (no Booster SDK)
ros2 launch booster_platform_adapter booster_adapter.launch.py platform_model:=booster_k1 dry_run:=true
# The adapter alone, on the robot
ros2 launch booster_platform_adapter booster_adapter.launch.py \
  platform_model:=booster_k1 dry_run:=false sdk_backend:=auto
```

`booster_robot.launch.py` also starts embedded's `humanoid_safety` (IMU fall, timeout and stuck
checks, `config/safety_booster.yaml`), `humanoid_vision`'s `gaze_tracker_node` and
`humanoid_bringup`'s `action_mux_node`. Build those from embedded in the same workspace, or turn
them off with `enable_safety`, `enable_gaze_tracking`, `enable_action_mux:=false`.

```bash
ros2 launch booster_platform_adapter booster_robot.launch.py \
  platform_model:=booster_k1 dry_run:=false sdk_backend:=ros2_rpc use_soccer_mode:=true
```

## Simulated K1 (`sdk_backend:=mujoco`)

`booster_sdk_client/sdk_mujoco.py` answers the same calls with a K1 in MuJoCo: Booster's walk
(`booster/k1_walk.py`, `k1_walk.pt`, 50 Hz policy, 500 Hz joint PD) on the K1 MJCF, stepped in real
time (`sim_realtime_factor`). It publishes `rt/odom`, `rt/imu/data` and `rt/joint_states`, which
the adapter relays as on the robot, so the stack above the adapter runs unchanged. It is not
Booster's firmware:

| Call | In the simulation |
| --- | --- |
| `ChangeMode` | `kPrepare` stands (walk policy, zero command); `kWalking`/`kSoccer` follow `Move`; `kDamping` is joint damping only; `kCustom` holds the default pose. Refused while fallen |
| `Move` | Clipped to the ranges `k1_walk.pt` was trained on; ignored outside `kWalking`/`kSoccer` |
| `RotateHead` | Head joints with the walk's head PD gains |
| `GetUp` | A fallen robot is put back standing at its x, y and yaw (no get-up motion) |
| `VisualKick` | Recorded only: there is no Booster kick to run |
| fall (tilt > 60 degrees) | Switches to `kDamping`, as Booster's fall protection does |

The ROS Python (3.10 on Humble) must import `mujoco` and `torch`. One way:

```bash
uv venv --python /usr/bin/python3 --system-site-packages ~/k1_sim_venv
uv pip install --python ~/k1_sim_venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python ~/k1_sim_venv/bin/python mujoco "numpy<2"
export PYTHONPATH=~/k1_sim_venv/lib/python3.10/site-packages:$PYTHONPATH   # after sourcing ROS
ros2 launch booster_platform_adapter booster_adapter.launch.py dry_run:=false sdk_backend:=mujoco
```

It finds `k1_walk.py` through `sim_booster_dir`, then `$K1_BOOSTER_DIR`, then its own place in
a source tree (`colcon build --symlink-install`). The e-stop is required as on the robot: publish
`/safety/estop` = `false` (latched QoS) before actions are accepted.

## Tests

```bash
# No ROS needed
PYTHONPATH=booster/ros/booster_sdk_client python3 -m pytest booster/ros/booster_sdk_client/test
# After sourcing the workspace above (starts the adapter through ros2 launch)
python3 -m pytest booster/ros/booster_platform_adapter/test
```

The simulation tests (`test_sdk_mujoco.py`, `test_adapter_drives_mujoco_k1_end_to_end`) skip
when `mujoco` or `torch` cannot be imported; run them with the Python above.
