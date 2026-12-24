# K1 robot reference

What our K1 is and what runs on it, measured on the robot on 2026-12-22 (firmware 1.9.0.6)
unless a line says it comes from Booster's documentation. Connecting and deploying:
[new-machine-setup.md](new-machine-setup.md). Re-check anything here after a firmware update.

Our unit: "Booster K1_346", **K1 Geek** edition, SN 01012025120031, delivered 2025-12-19.

## Body

| | |
|---|---|
| Mass | 19.67 kg (URDF): trunk 6.5, each leg 4.50 (hip-yaw link 1.65, shank 1.5, foot 0.494), each arm 1.58, head 1.0 |
| Height | about 0.955 m with straight legs; `/head_pose` z = 0.896 m standing |
| Legs | hip pitch to knee 0.1915 m, knee to ankle 0.2452 m; hips 0.192 m apart, 0.077 m below the trunk origin |
| Foot | 0.185 × 0.080 m (mesh); collision box 0.18 × 0.07 × 0.036 m; sole 0.038 m below the ankle |
| Joints | 22, in the same order as our MJCF (`k1_contract.py`). Robot names carry an `aa` prefix (`aahead_yaw_joint`) |
| IMU | HiPNUC HI13R4N (`/dev/ttyACM0`), at the trunk origin in the MJCF; magnetometer not to be used (RoboCup rule) |

Joint limits (URDF on the robot, `/opt/booster/Gait/configs/booster_assets/robots/K1/K1_22dof.urdf`):

| Joint | Range (rad) | Velocity (rad/s) | Effort (N·m) |
|---|---|---|---|
| Head yaw | ±1.012 | 7.85 | 6 |
| Head pitch | −0.314 … 0.794 (positive = down) | 7.85 | 6 |
| Shoulder pitch | −2.93 … 1.20 | 33.5 | 14 |
| Other arm joints | per URDF (L elbow yaw −2.24 … 0.82, R mirrored) | 33.5 | 14 |
| Hip pitch | −2.96 … 2.23 | 14.7 | 68 |
| Hip roll | L −0.375 … 1.536 (R mirrored) | 12.6 | 43 |
| Hip yaw | ±1.012 | 17.6 | 38.3 |
| Knee | 0 … 2.32 | 12.6 | 112 |
| Ankle pitch | −0.87 … 0.345 | 17.6 | 38.3 |
| Ankle roll | ±0.345 | 17.6 | 38.3 |

**Ankles are a parallel linkage.** Each ankle has two 38.3 N·m motors (`ankle_drive_a`,
`ankle_drive_b`) that push the foot through rods; pitch and roll share them. Booster's firmware
simulates this (`/opt/booster/Gait/configs/booster_assets/robots/K1/K1_22dof_parallel.xml`).
Our training model (`booster/assets/K1/K1_22dof.xml`, identical to Booster's serial model)
gives each axis its own 38.3 N·m. Torque the linkage can really give, from Booster's parallel
model (all motor effort to one axis; less when both axes are loaded):

| Ankle pose (pitch, roll) rad | Max pitch torque | Max roll torque |
|---|---|---|
| −0.25, 0 (our stand) | 56 N·m | 30 N·m |
| 0, 0 | 58 N·m | 38 N·m |
| −0.6, −0.3 | 40 N·m | 18 N·m |
| 0.3, 0 | 60 N·m | 47 N·m |

So the serial model underestimates ankle pitch torque and overestimates roll torque, by about
20 % at the stand pose and up to half with the foot pointed down and rolled. Booster's parallel
model also has damping 0.2 on the ankle joints and 0.1 on the drive motors, which ours lacks.
Training applies the linkage since 2026-12-22 (`booster/k1_ankle.py`, at 80 % of the motors'
peak, after each joint's own cap); see `booster/README.md`. `/low_state`'s
`motor_state_parallel` reports the two drive motors; `motor_state_serial`
reports pitch and roll.

Battery: 48 V class (50.7 V, 77.5 % when measured). Booster gives the Geek a 2 Ah pack and
about 20 min of walking at 1.1 m/s; other sources say 30-80 min. Time it ourselves.

## Head camera

The head camera is a stereo pair on a separate Horizon RDK X5 board (192.168.127.10). The X5
computes depth with a stereo network (`stereonet v2.5_int8_544_448`) and sends images to the main
computer over a USB-Ethernet link (`usbeth`). `/dev/video32` and `/dev/video33` are Qualcomm
video codecs, not cameras.

| | |
|---|---|
| Resolution | 544 × 448, nv12 (the `raw/combine/rgb` topic is left over right, 544 × 896) |
| Intrinsics | fx = fy = 212.34158, cx = 246.12515, cy = 222.74062; distortion all zero |
| Field of view | **103.7° horizontal, 93.1° vertical, about 118° diagonal**; about 3.7 px/° at the centre |
| Stereo baseline | **70.05 mm** (right P[0,3] = −14.8754 = −fx·b) |
| Depth | `mono16`, millimetres, 0 = invalid. Usable roughly 0.5-5 m; values above 5 m (and 65535) are noise |
| Ball size in image | 212·D/d px: a 0.19 m ball is 20 px at 2 m, 5 px at 8 m |

| Topic (`/boostercamera/head/...`) | Rate | Latency |
|---|---|---|
| `raw/rgb`, `raw/right/rgb`, `raw/combine/rgb` | 30 Hz | ~30-38 ms |
| `rgb`, `right/rgb`, `depth` (from `StereoNetNode`) | ~20.5 Hz | ~108 ms |
| `/booster_video_stream` (JPEG) | 10 Hz | |

- **DDS profile:** a subscriber gets about 1 Hz in bursts with ~5 s latency unless it runs with
  `RMW_IMPLEMENTATION=rmw_fastrtps_cpp` and
  `FASTRTPS_DEFAULT_PROFILES_FILE=/opt/booster/config/dds_configs/single-board_configs/fastdds_profile.xml`
  (the profile Booster's own camera consumers use).
- `raw/*` already looks rectified (`need_rectify False` in the launch file, same framing as
  `rgb`). The `rgb` camera_info has an all-zero R, and `raw/right/rgb` has the wrong sign on P[0,3].
  For detection on the left image, `raw/rgb` at 30 Hz with the K above is the faster input.
- With all seven image topics subscribed in one Python process, `rgb` and `depth` dropped to ~11 Hz.
- **Camera pose:** the camera sits on the head pitch link, with zero pitch relative to the head. Two sources disagree:
  - URDF `head_booster_stereo_rgb_link`: (0.0601, 0.0351, 0.0928) m.
  - `/tf` `head_color_optical_frame`: (0.0613, 0.0, 0.108) m, about 0.357 m above `trunk` and 0.065 m forward at zero head angles.

  Resolve this, with hand-eye calibration in the Booster app, before projecting the ball onto the ground.
- Head joints: yaw is 0.2149 m above `trunk`, pitch 0.033 m above yaw.
- RoboCup camera rule: cameras in the head; contiguous combined FOV ≤ 220° × 160°. Ours is far inside that.

## Compute

| | |
|---|---|
| Board | Qualcomm QCS8550 (Booster's Geek controller), Ubuntu 22.04 aarch64, kernel 5.15 (`SMP PREEMPT`, not real-time) |
| CPU | 8 cores: cpu0-2 Cortex-A510 2.0 GHz, cpu3-4 A715 2.8 GHz, cpu5-6 A710 2.8 GHz, cpu7 X3 3.19 GHz. Governor `performance`, clocks fixed at max |
| Reserved | `isolcpus=4-5`: Booster's `device_gateway` and `motion` (the 500 Hz control loop, SCHED_FIFO 99/70) run there. `nproc` shows 6 |
| Interrupts | all on cpu0-2 (`irqaffinity=0-2`); those cores run 45-75 % busy |
| RAM / disk | 10.9 GiB (8.3 available), 5.4 GiB swap; 94 GB disk, 47 GB free |
| GPU | Adreno 740 (OpenCL 3.0, Vulkan) |
| NPU | Hexagon V73 HTP; Qualcomm's QNN self-test passes for HTP and GPU as user `booster`, no sudo |
| Software | Python 3.10, torch 2.9 (CPU), onnxruntime 1.23.2 (CPU provider only), OpenCV 4.11, numpy 1.26, ROS 2 Humble. QNN/SNPE 2.28 in `/opt/qcom/qirp-sdk`, QNN 2.36 in `/data/local/tmp/qnn_sample_app`. No mujoco |

Measured:

| | |
|---|---|
| B-Human walk ONNX | 0.17 ms / inference |
| Booster walk TorchScript | 7.9 ms / inference |
| numpy 512² matmul, 1 thread | X3 7.4 ms, A710 10.6, A715 11.8, A510 24.5 |

- **Where our code runs:** cpu6 and cpu7 are the least loaded. `ulimit -r` is 0, so user
  `booster` cannot raise its priority. Our policy loop competes with ordinary processes, not with
  Booster's control loop on cpu4-5. Use onnxruntime `intra_op_num_threads` 1-2; extra threads
  gave nothing.
- **Ball detector, two routes:**
  - CPU ONNX works today; budget 1-2 cores at low resolution.
  - The NPU through QNN frees the CPU. Convert and quantize the ONNX model on an x86 Linux machine
    with Qualcomm's QAIRT SDK (version 2.28 or 2.36, to match the robot), then run it with the QNN
    C API, as Booster's `libyolov8_qnn.so` does.
  - Booster already ships a quantized YOLOv8s on the NPU in its soccer agent (below). There is no
    TensorRT/CUDA: that is the Jetson editions only.
- **Thermal:** CPU 67-77 °C at idle, GPU and NPU about 60 °C. Throttling starts at 95 °C or above.
  Watch it on long runs.
- **Memory headroom:** about 8 GB free.
- Biggest processes: `motion` 41 % of a core, `device_gateway` 20 %, `skill_library_service` 15 %,
  `robot_state_publisher` 14 %.

## ROS 2 and low-level interface

ROS 2 Humble, Fast DDS (`rmw_fastrtps_cpp`), domain 0. Source
`/opt/booster/BoosterRos2Interface/install/setup.bash` for `booster_interface`.

| Topic | Rate | Notes |
|---|---|---|
| `/low_state` | 485 Hz | `imu_state{rpy, gyro, acc}`, `motor_state_parallel[22]`, `motor_state_serial[22]` {q, dq, ddq, tau_est, temperature, lost} |
| `/imu/data`, `/joint_states`, `/odom` | ~500 Hz | |
| `/odometer_state` | 488 Hz | x, y, theta |
| `/head_pose` | 96 Hz | |
| `/battery_state` | 1 Hz | voltage, current, soc |
| `/joint_ctrl` | (ours, 50 Hz) | `LowCmd{cmd_type 0 parallel / 1 serial, motor_cmd[]{mode, q, dq, tau, kp, kd, weight}}`; only obeyed in Custom mode |
| `/fall_down` | on change | 0 ready, 1 falling, 2 fallen, 3 getting up, plus `is_recovery_available` |
| `/gait_speed_limits` | on change | forward/backward/lateral m/s, yaw rad/s |
| `/kick_ball` | (input) | `brain/msg/Kick{x, y (ball rel. robot), dir, goal_x, goal_y, robot_theta_to_field, power}`: triggers the firmware kick |
| `/pose_target` | (input) | firmware walk-to-pose |
| `/robocup_behavior_status`, `/robot_states` | | mode, body control |

- Robot modes: Damping, Prepare, Walking, Custom, Robocup, BoosterAgent.
- Since firmware 1.8.4, entering Custom mode can start in zero torque or in PREP.
- **DDS from the laptop:** the robot's `~/.bashrc` sets `FASTRTPS_DEFAULT_PROFILES_FILE` to
  `/opt/booster/BoosterRos2/fastdds_profile.xml`. That profile allows loopback, shared memory and
  the internal 192.168.125-128 links, not our 192.168.10.x Ethernet. So nodes started from a robot
  shell are probably not visible from the laptop; to watch topics remotely, write our own profile.
  On-robot runs are unaffected.
- **Booster SDK headers in `~/Workspace`:** they use the T1's 23-joint index (with a waist). Do not
  use them for K1 joint numbers.

Networks on the robot:

| Interface | Address | Leads to |
|---|---|---|
| eth1 | 192.168.10.102 | our laptop |
| eth0 | 192.168.13.102 | body boards (.200-.202) |
| usbeth | 192.168.127.101 | X5 camera board (.10) |

The robot has no internet and no time source. Its clock was about 23 h behind on 2026-12-22, so
log timestamps are wrong.

## What Booster ships that we can use

- **Soccer agent** `com.boosterobotics.soccer` v1.0.3, in
  `/opt/booster/booster_agent_data/data/agents/extract/com.boosterobotics.soccer/`:
  - `brain_node`: a behaviour tree with a built-in GameController UDP client.
  - QNN vision: YOLOv8s, `best_orin_1016.so`.
  - Start: remote chord **LT+RT+B**.
  - Config: team 29, player 1, striker, speed limits vx 1.6, vy 0.6 m/s, vyaw 1.5 rad/s.
  - A reference to beat, and a source of a working NPU detector.
- **Firmware skills** in `motion`:
  - RobocupGait.
  - VisualKick: reinforcement-learning kick/shoot/pass policies, started by publishing on `/kick_ball`.
  - FancyKick.
  - Goalie (RMA).
  - Push recovery: `K1_push_recovery_tcn`.
- **Get-up:** face-up and face-down policies (`FallDownRecovery`).
  - Triggered by LocoApi `GetUp()` or `GetUpWithMode()`.
  - Automatic get-up is off in `command_manager`.
- **LocoApi:** ChangeMode, Move, RotateHead, GetUp, GetUpWithMode, LieDown, Shoot, GetMode,
  GetStatus, GetRobotInfo, PlaySound, ZeroTorqueDrag, and others.
  - The installed Python SDK lacks Shoot, GetStatus and the soccer mode.
- **Other model files:**
  - `boosteros/brain/res/yolox_s_booster.onnx`: 36 MB, CPU.
  - Quantized YOLO QNN libraries in `/data/local/tmp/model_libs`.
- **Hand-eye calibration:** one click in the Booster app; results go to `/opt/booster/vision.yaml`.

## Remote controller

From Booster's [Joystick Control](https://docs.booster.tech/docs/product-manual/k1/basic-operations/joystick-control/)
and [Use Agents](https://docs.booster.tech/docs/product-manual/k1/basic-operations/agents/) pages
(mappings change with firmware; checked against 1.9 docs on 2026-12-22). Booster joystick uses
L1/L2/R1/R2 where Xbox has LB/LT/RB/RT. The Xbox controller must be in receiver mode, three
lights steady.

| Xbox | Action |
|---|---|
| LT + Back | DAMP (the emergency stop; the back-panel F1 button does the same by default) |
| LT + Start | PREP (stand) |
| RT + A | WALK (from PREP); then left stick moves, right stick turns, D-pad turns the head |
| LT + RT + A / B / X / Y / UP | agent: Booster / Soccer / Hi Chat (needs internet) / Dance / Lion Dance |
| LT + UP | Get up (Booster and Soccer agents; from DAMP or PREP) |
| A, B, X, Y | Booster agent, in WALK: handshake, wave, Ultraman, respect |
| LT + A / B / X / Y | Soccer agent, in WALK: track ball, chase ball, kick, power kick |
| booster_deploy | X: Custom mode (Booster's walk holds the stand); A: our task takes over |

- Back panel: Power (hold 3 s on/off; wait 6 s before powering on again), STAND (PREP), WALK
  (from PREP), F1 (DAMP by default, set in `/opt/booster/Gait/configs/K1/task_instruction.yaml`).
- Booster's agent skills on A and X are documented as working in WALK only; booster_deploy uses
  X and A from PREP and in CUSTOM. Check on the gantry that no skill fires.
- PROTECT: the firmware enters it by itself on a fall or a joint limit (joints as in DAMP).

## On the robot

- `~/triton/`: our workspace.
  - Our `booster_deploy` fork, its `.venv` (with system packages) and `env.sh`.
  - `logs/`.
  - `VERSION`: the fork commit.
  - Delete it all with `rm -rf ~/triton`.
- `~/Workspace`: other people's repos. Leave them. Its `booster_deploy` is someone else's branch,
  with different buttons.
- `k1-boxing.service`: another team's boxing program. It started at boot and held a second
  `/joint_ctrl` publisher.
  - Disabled 2026-12-22 (`sudo systemctl disable --now k1-boxing.service`); its files stay in
    `~/himpublic`.
  - Re-enable: `sudo systemctl enable --now k1-boxing.service`.
- `~/Documents/recovery/v1.4.1.0-release-single-aarch64.run`: an old firmware installer. Running
  it would downgrade 1.9.0.6.
- Logs: `/var/log/booster` (389 MB, per-service folders). Firmware history:
  `/opt/booster/version.txt`.

## Sources

- Measured on the robot, read-only, 2026-12-22.
- Booster docs:
  - [specifications](https://docs.booster.tech/docs/product-manual/k1/getting-started/specifications/)
  - [changelog](https://docs.booster.tech/changelog/)
  - [low-level topics](https://docs.booster.tech/docs/developer-guide/cpp/low-level-topics/motion-control-topics/)
  - [robocup_demo](https://github.com/BoosterRobotics/robocup_demo)
- Other teams' spec sheets: [HSL spec sheets 2026](https://hsl.robocup.org/).
- [HSL rules](https://github.com/RoboCup-HumanoidSoccerLeague/HSL-Rules): the K1 is a pre-approved
  platform, inspected to confirm it is unmodified.
