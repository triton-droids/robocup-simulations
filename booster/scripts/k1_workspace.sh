#!/usr/bin/env bash
# Self-contained Booster K1 single-workspace build, ROS 2 launch, and RL deploy helper.
#
# Uses the bundled git submodules inside this repository:
#   - booster/humanoid_universal/  (12 cross-platform universal ROS 2 packages)
#   - booster/booster_deploy/      (K1 walk_rough_v1, kick_rolling_v1, getup ONNX tasks)
#   - booster/ros/                 (booster_sdk_client, booster_platform_adapter, booster_k1_vision)
#
# Usage:
#   booster/scripts/k1_workspace.sh build [--sequential] [--dry-run] [-- colcon args...]
#   booster/scripts/k1_workspace.sh launch [real|dry_run|rl_soccer|base] [--dry-run] [key=val...]
#   booster/scripts/k1_workspace.sh deploy [task] [--dry-run] [deploy.py args...]
#   booster/scripts/k1_workspace.sh record [--note TEXT] [--mode full|all-raw|no-camera] [--dry-run] [...]
#
# Environment:
#   UNIVERSAL_DIR  Override path to humanoid_universal (default: booster/humanoid_universal)
#   K1_WS_DIR      Override colcon workspace root (default: booster/ws)
#   ROS_DISTRO     ROS 2 distro for sourcing /opt/ros/<distro>/setup.bash (default: jazzy)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BOOSTER_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
BOOSTER_ROS_DIR="$BOOSTER_DIR/ros"
DEPLOY_DIR="$BOOSTER_DIR/booster_deploy"
UNIVERSAL_DIR="${UNIVERSAL_DIR:-$BOOSTER_DIR/humanoid_universal}"
WS_DIR="${K1_WS_DIR:-$BOOSTER_DIR/ws}"

require_universal() {
  if [[ ! -f "$UNIVERSAL_DIR/scripts/build_universal.sh" ]]; then
    echo "ERROR: booster/humanoid_universal submodule not initialized." >&2
    echo "       Run: git submodule update --init --recursive" >&2
    exit 2
  fi
}

usage() {
  cat <<'EOF'
Usage: booster/scripts/k1_workspace.sh <build|launch|deploy|record> [options...]

Commands:
  build [--sequential] [--dry-run] [-- colcon args...]
      Build booster/humanoid_universal (12 universal pkgs) + booster/ros
      (booster_sdk_client, booster_platform_adapter, booster_k1_vision)
      into one self-contained workspace at booster/ws/.

  launch [real|dry_run|rl_soccer|base] [--dry-run] [key=value overrides...]
      Source booster/ws/install/setup.bash and launch via humanoid_universal's
      platform-routed launcher (--platform booster_k1 --mode <mode>). Default mode: rl_soccer.

  deploy [task] [--dry-run] [deploy.py args...]
      Source the ROS 2 workspace (for platform_interfaces) and run a booster_deploy
      K1 RL policy task via scripts/deploy.py --task <task>. Available tasks include:
        k1_soccer_bt_kick_v1  (default: B-Human walk + our rolling kick K1_kick_rolling_v1.onnx)
        k1_soccer_bt_ours_v1  (our rough walk K1_walk_rough_v1.onnx + our rolling kick)
        k1_rolling_kick_v1    (one-shot pass-receive/kick test: one Y, one kick, rolling trigger 1.2 m)
        k1_walk_rough_v1      (our rough walk K1_walk_rough_v1.onnx, remote control)
        k1_bhuman_getup       (B-Human slow get-up K1_getup.onnx -> walk handover)
        k1_bhuman_soccer_bt   (B-Human walk + B-Human kick)

  record [--note TEXT] [--mode full|all-raw|no-camera] [--compress] [--dry-run] [...]
      Record all ROS 2 topics (cameras, low_state, joint_ctrl, IMU, odom, TF, vision,
      safety, BT, actions) + system telemetry + metadata via booster/scripts/k1_record_all.sh.
EOF
}

detect_ros_distro() {
  if [[ -n "${ROS_DISTRO:-}" ]]; then
    echo "$ROS_DISTRO"
  elif [[ -f "/opt/ros/humble/setup.bash" ]]; then
    echo "humble"
  else
    echo "jazzy"
  fi
}

source_ros_ws() {
  local ros_dist
  ros_dist="$(detect_ros_distro)"
  set +u
  [[ -f "/opt/ros/${ros_dist}/setup.bash" ]] && source "/opt/ros/${ros_dist}/setup.bash"
  [[ -f "$WS_DIR/install/setup.bash" ]] && source "$WS_DIR/install/setup.bash"
  set -u
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

CMD="$1"
shift

case "$CMD" in
  build)
    require_universal
    exec "$UNIVERSAL_DIR/scripts/build_universal.sh" \
      --extra-ros-dir "$BOOSTER_ROS_DIR" \
      --extra-pkgs "booster_sdk_client,booster_platform_adapter,booster_k1_vision" \
      --workspace-dir "$WS_DIR" \
      "$@"
    ;;

  launch)
    require_universal
    MODE="rl_soccer"
    if [[ $# -gt 0 && "$1" != --* && "$1" != *=* && "$1" != *:=* ]]; then
      MODE="$1"
      shift
    fi
    DRY_RUN=false
    EXTRA=()
    for arg in "$@"; do
      if [[ "$arg" == "--dry-run" ]]; then
        DRY_RUN=true
      else
        EXTRA+=("$arg")
      fi
    done
    if [[ "$DRY_RUN" == "true" ]]; then
      exec python3 "$UNIVERSAL_DIR/scripts/launch_profile.py" \
        --platform booster_k1 --mode "$MODE" --dry-run "${EXTRA[@]}"
    fi
    source_ros_ws
    exec python3 "$UNIVERSAL_DIR/scripts/launch_profile.py" \
      --platform booster_k1 --mode "$MODE" "${EXTRA[@]}"
    ;;

  deploy)
    TASK="k1_soccer_bt_kick_v1"
    if [[ $# -gt 0 && "$1" != --* ]]; then
      TASK="$1"
      shift
    fi
    DRY_RUN=false
    EXTRA=()
    for arg in "$@"; do
      if [[ "$arg" == "--dry-run" ]]; then
        DRY_RUN=true
      else
        EXTRA+=("$arg")
      fi
    done
    PY="${K1_DEPLOY_PYTHON:-python3}"
    if [[ ! -f "$DEPLOY_DIR/scripts/deploy.py" ]]; then
      echo "ERROR: booster/booster_deploy/scripts/deploy.py not found (run: git submodule update --init --recursive)" >&2
      exit 2
    fi
    if [[ "$DRY_RUN" == "true" ]]; then
      printf 'cd %q && %q scripts/deploy.py --task %q' "$DEPLOY_DIR" "$PY" "$TASK"
      for a in "${EXTRA[@]}"; do printf ' %q' "$a"; done
      printf '\n'
      exit 0
    fi
    source_ros_ws
    cd "$DEPLOY_DIR"
    exec "$PY" scripts/deploy.py --task "${TASK}" "${EXTRA[@]}"
    ;;

  record)
    exec "$SCRIPT_DIR/k1_record_all.sh" "$@"
    ;;

  *)
    echo "ERROR: unknown command '$CMD'" >&2
    usage >&2
    exit 2
    ;;
esac
