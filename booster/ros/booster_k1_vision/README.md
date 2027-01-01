# Booster K1 ball vision

This ROS 2 package runs the K1 soccer detector independently of the custom humanoid's
bringup. It includes five [ONNX models](assets/), [camera and tracking settings](config/k1_vision.yaml),
[detector](booster_k1_vision/football_detector.py), depth and apparent-size ranging,
and the odometry-frame [ball tracker](booster_k1_vision/tracking/tracker.py).

## Run perception

From the repository root, use a shell with ROS 2 Jazzy and its Python packages available.
Use the same Python interpreter for colcon and ONNX Runtime. For an isolated setup, create a
virtual environment with system packages and install colcon there.

```bash
source /opt/ros/jazzy/setup.bash
python3 -m venv --system-site-packages .venv-k1-vision
source .venv-k1-vision/bin/activate
python -m pip install "setuptools<80" colcon-common-extensions -r booster/ros/booster_k1_vision/requirements.txt
rosdep install --from-paths booster/ros/booster_k1_vision --ignore-src -y
python -m colcon build --base-paths booster/ros/booster_k1_vision --symlink-install
source install/setup.bash
ros2 launch booster_k1_vision k1_vision.launch.py
```

The default [K1 profile](config/k1_vision.yaml) pairs rectified RGB with the
depth stream documented as aligned to the rectified left image. Supply TF from
`odom` through `base_link` to the RGB image's optical frame (expected
`head_color_optical_frame`). The adapter's MuJoCo backend alone does not supply
camera images. Use a robot or a recorded stream.

| Signal | Topic |
| --- | --- |
| RGB and intrinsics | `/boostercamera/head/rgb` and `/boostercamera/head/rgb/camera_info` |
| Optional depth and intrinsics | `/boostercamera/head/depth` and `/boostercamera/head/depth/camera_info` |
| Pixel center and optical 3D point | `/vision/target_center` and `/vision/ball_3d_position` |
| Tracked target and status | `/ball_chase/head_target` and `/ball_chase/status` |
| Robots seen (JSON; recorded, nothing acts on them) | `/ball_chase/robots` |

Check that the RGB and depth headers use the same optical frame and that their
pixels line up on a known object. The node skips optional aligned depth when
frame IDs differ, so a ball detection alone does not confirm stereo ranging.

### Raw RGB fallback

If the firmware only supplies `/boostercamera/head/raw/rgb`, select the
[previous raw profile](config/k1_vision_raw.yaml) explicitly after sourcing the build.

```bash
ros2 launch booster_k1_vision k1_vision.launch.py \
  params_file:="$(ros2 pkg prefix --share booster_k1_vision)/config/k1_vision_raw.yaml" \
  publish_camera_tf:=true
```

This restores the legacy 2.4° transform from `head_booster_stereo_rgb_link` to
`default_cam`. Omit `publish_camera_tf:=true` if the robot or bag supplies it.
The raw profile keeps the previous depth settings. If depth is aligned only
to rectified RGB, set `depth_topic: "none"` in a copy of the raw profile and
pass it via `params_file` to use ball-size ranging instead.

## Ball search and tracking

The default [K1 configuration](config/k1_vision.yaml) uses the base YOLO26n ONNX
model throughout. The existing `ball_chase_vision` node letterboxes each view to
640×640 and stops searching as soon as a candidate yields a usable 3D position.

1. Search the full frame at `confidence: 0.25`.
2. On a miss with `roi_zoom_enable: true`, project a confirmed or coasting Kalman
   track into the camera at the image timestamp. Try one 2× crop around that
   prediction. With no valid track or camera transform, skip this step.
3. If needed, search four edge-anchored tiles with about 20% overlap.
   The [ROI helpers](booster_k1_vision/roi_zoom.py) map boxes to camera pixels and
   suppress duplicates across tiles at IoU 0.45. Both crop stages use
   `sahi_crop_confidence: 0.49`.

This costs one to six inference passes per frame. The crop threshold came from a
sweep on the HSLVision test images. Check it on independent K1 footage. The
[depth projection](booster_k1_vision/depth_projection.py) uses original camera
intrinsics and aligned depth, native depth or apparent ball size. The node sends
one accepted measurement per image to the tracker, including depth uncertainty.
The `detection_search` field of `/ball_chase/status` reports the accepted source
(`full`, `roi`, `sahi` or optional `near`) and is null when there is no current target.

For full frame plus four-tile fallback alone, set `roi_zoom_enable: false`.
To restore the previous CPU near-ball profile, set `sahi_fallback: false` and
`roi_zoom_enable: false`, use `td-perception-vio-544x640.onnx` for `model_path`,
`td-perception-vio-320x320.onnx` for `near_model_path`, and `confidence: 0.45`.

### INT8 model for CPU inference

`hsl-yolo26n-int8.onnx` is the same YOLO26n quantized to static INT8 for ONNX Runtime
on the CPU. The detect head's output convolutions and the anchor decode after them stay
float32 because quantizing them destroys ball detection. The
[INT8 profile](config/k1_vision_int8.yaml) is `k1_vision.yaml` with only `model_path`
changed.

```bash
ros2 launch booster_k1_vision k1_vision.launch.py \
  params_file:="$(ros2 pkg prefix --share booster_k1_vision)/config/k1_vision_int8.yaml"
```

No TensorRT engine is built from this file, so `device: auto` runs it on the CPU. Keep
the FP32 model and its FP16 engine on a Jetson GPU.

[`scripts/quantize_yolo26n.py`](scripts/quantize_yolo26n.py) rebuilds the model byte
for byte from `hsl-yolo26n.onnx` and the HSLVision test images, which are not stored in this
repository. Pass their directory with `--data` or `HSLVISION_DIR`. Every eighth image
calibrates, and the remaining images measure held-out AP50.

```bash
python scripts/quantize_yolo26n.py quantize           # assets/hsl-yolo26n-int8.onnx
python scripts/quantize_yolo26n.py check-repro        # rebuild and compare SHA-256
python scripts/quantize_yolo26n.py benchmark --write-provenance
```

`benchmark` also builds FP16, A16W8 and fully quantized INT8 models in
`/tmp/k1_vision_quant_bench/` for comparison. Only the INT8 model belongs in `assets/`.
The [INT8 record](assets/HSL_YOLO26N_INT8_SOURCE.json) lists the hashes, excluded nodes,
calibration split and benchmark results.

For combined turf and indoor concrete lab testing, `hsl-yolo26n-lab-int8.onnx` fine-tunes
`hsl-yolo26n.pt` on the full 7-class HSLVision dataset plus audited indoor lab balls,
Booster K1 robot detections, and hard negatives (swivel chair bases, gantry casters, and
indoor non-soccer balls), then applies static QDQ INT8 quantization with mixed calibration
(114 HSLVision + 32 indoor lab images) and a float32 decode tail. Select it with the
[lab INT8 profile](config/k1_vision_lab_int8.yaml); see the
[lab INT8 record](assets/HSL_YOLO26N_LAB_INT8_SOURCE.json) for training and quantization
provenance.

```bash
ros2 launch booster_k1_vision k1_vision.launch.py \
  params_file:="$(ros2 pkg prefix --share booster_k1_vision)/config/k1_vision_lab_int8.yaml"
```

### YOLO26n on the K1's NPU (experimental, off by default)

The [NPU profile](config/k1_vision_lab_npu.yaml) runs the lab YOLO26n on the K1's Hexagon NPU and falls
back to the CPU model if the NPU cannot be opened or fails. It also sets `crop_first`: the place the
ball should be in is enlarged and searched before the whole image, because the model loses a small ball
in the whole image. Build the library on the robot, before building the workspace:

```bash
npu/build.sh assets
```

Do not walk or kick with this profile yet. The whole robot hung while the soccer stack ran on the NPU
held at its TURBO voltage. The library now lets the clocks follow the load, up to the nominal voltage;
no hang has been seen since, but only without walking, kicking or recording, and the cause is not proven.
The [NPU record](assets/HSL_YOLO26N_LAB_R3_NPU_SOURCE.json) says where the model comes from.

The launch file isolates the legacy chase request on `/ball_chase/legacy_cmd_vel`.
Kick and shoot are disabled. The upstream custom-humanoid shooting mode needs that robot's
leg model and localization packages and is outside the K1 vision configuration.

## Check vision on the robot

With a ball visible, inspect the JSON string on the existing status topic.

```bash
ros2 topic echo /ball_chase/status --field data --once
```

Check **depth_source** first. `stereo` means the detector used a stereo
measurement, `fused` combines stereo and apparent size, and `mono_size`
estimates distance from the ball's apparent diameter alone. Even when
`depth_input` is `aligned`, the ball patch can have invalid or inconsistent
depth, causing a fallback to `mono_size`. The aligned flag reflects the
node's calibration assumption and cannot verify pixel registration.

| Field | Interpretation |
| --- | --- |
| `detection_search`, `detection_confidence` | Accepted search stage and model score |
| `ball_distance_m` | Straight-line distance from the optical center to the estimated ball center. Forward depth alone is `target.optical_m.z`. |
| `camera_frame_id` | RGB header frame of the latest processed image |
| `rgb_depth_skew_ms` | Depth stamp minus RGB stamp in ms before restamping. Positive means newer depth. Null when no valid candidate stamps exist. |
| `depth_input` | `aligned`, `reprojected`, `missing`, `invalid_stamp`, `timestamp_mismatch`, `frame_mismatch` or `unprocessed` if processing stopped before depth decoding finished |
| `inference_ms` | Detector wall time per image including all crops and ranging. Null if detection was skipped. |
| `effective_fps` | Images that ran detection in the last two seconds divided by two, including misses. Each image counts once. Allow two seconds for warm-up. The default cap is 5 Hz. |
| `diagnostics_age_s` | Seconds since the latest frame result. A rising value with zero FPS indicates no new results. |

Search, confidence, distance and depth source are null without an accepted
target, even when the tracker is coasting. Frame and timing fields remain
available to diagnose misses. If skew exceeds the default 50 ms tolerance
or optical frame IDs differ, the K1 profile drops that optional depth image.

## Optional gaze tracking

The gaze node is `gaze_tracker_node` from `embedded/perception/humanoid_vision`. Build and source
`humanoid_vision` and `platform_interfaces` from `embedded` first. Without them this option stops
the launch with a package-not-found error.

```bash
ros2 launch booster_k1_vision k1_vision.launch.py enable_gaze_tracking:=true
```

Gaze publishes `/platform/gaze_target` for the [Booster adapter](../booster_platform_adapter/README.md).
An active adapter can move the head. Use a dry-run adapter for testing. Run one vision
publisher and one gaze tracker per robot. To start the adapter, safety supervisor, vision and gaze
together, use `booster_robot.launch.py enable_vision:=true` from that package. The existing full-stack launch in `embedded`
still starts its original nodes.

## Test without ROS

With the Python requirements installed, run from the repository root.

```bash
cd booster/ros/booster_k1_vision
python -m pip install -r requirements.txt pytest pyyaml
python -m pytest -q test
```

ROS message tests run when the ROS Python packages are available.

## Provenance

Copied from [triton-droids/embedded](https://github.com/triton-droids/embedded/tree/bfeb56dedc4e8c9f2e2da2eeabc4a90becdbb1e7/perception)
on `feat/platform-abstraction`. The Python code comes from `humanoid_ball_chase` (MIT).
The ROS package names are distinct so both repositories can be built together.
Camera and tracker settings follow `booster_k1_real`. The conditional tile search
follows `td_perception/scripts/sahi_inference.py`. See [YOLO26n origin](assets/HSL_YOLO26N_SOURCE.json),
[INT8 derivation](assets/HSL_YOLO26N_INT8_SOURCE.json),
[lab INT8 derivation](assets/HSL_YOLO26N_LAB_INT8_SOURCE.json),
[VIO model origin](assets/VIO_MODEL_SOURCE.json) and
[resized model hashes](assets/VIO_RESIZED_SOURCE.json) for training provenance and the
AGPL-3.0 license recorded in their metadata.
