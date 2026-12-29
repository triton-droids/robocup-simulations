#!/usr/bin/env bash
# Unified Booster K1 single-workspace build, ROS 2 launch, and RL deploy helper.
#
# Consolidates all K1-specific components (booster/ros/* + booster/booster_deploy)
# with the cross-platform universal layer from triton-droids/embedded into ONE workspace.
#
# Usage:
#   booster/scripts/k1_workspace.sh build [--sequential] [--dry-run] [-- colcon args...]
#   booster/scripts/k1_workspace.sh launch [real|dry_run|rl_soccer|base] [--dry-run] [key=val...]
#   booster/scripts/k1_workspace.sh deploy [task] [--dry-run] [deploy.py args...]
#
# Environment:
#   EMBEDDED_DIR   Path to triton-droids/embedded (auto-detects ../real-port-no-sim or ~/triton/embedded)
#   ROS_DISTRO     ROS 2 distro for sourcing /opt/ros/<distro>/setup.bash (default: jazzy)
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BOOSTER_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"
SIM_REPO_DIR="$(cd -- "$BOOSTER_DIR/.." && pwd)"
BOOSTER_ROS_DIR="$BOOSTER_DIR/ros"
DEPLOY_DIR="$BOOSTER_DIR/booster_deploy"

resolve_embedded_dir() {
  if [[ -n "${EMBEDDED_DIR:-}" && -d "$EMBEDDED_DIR" ]]; then
    printf '%s\n' "$EMBEDDED_DIR"
    return
  fi
  for cand in \
    "$SIM_REPO_DIR/../real-port-no-sim" \
    "$SIM_REPO_DIR/../embedded" \
    "$HOME/triton/embedded" \
    "$HOME/Github/real-port-no-sim"; do
    if [[ -d "$cand/scripts" && -f "$cand/scripts/build_platform.sh" ]]; then
      (cd "$cand" && pwd)
      return
    fi
  done
  echo "ERROR: could not find triton-droids/embedded. Set EMBEDDED_DIR=/path/to/embedded." >&2
  exit 2
}

usage() {
  cat <<'EOF'
Usage: booster/scripts/k1_workspace.sh <build|launch|deploy> [options...]

Commands:
  build [--sequential] [--dry-run] [-- colcon args...]
      Build embedded universal packages + booster/ros (booster_sdk_client,
      booster_platform_adapter, booster_k1_vision) into one isolated install/booster workspace.

  launch [real|dry_run|rl_soccer|base] [--dry-run] [key=value overrides...]
      Source install/booster and launch via embedded's platform-routed launcher
      (--platform booster_k1 --mode <mode>). Default mode: rl_soccer.

  deploy [task] [--dry-run] [deploy.py args...]
      Run a booster_deploy K1 RL policy task. Available merged tasks include:
        k1_soccer_bt_kick_v1  (default: B-Human walk + our rolling kick K1_kick_rolling_v1.onnx)
        k1_soccer_bt_ours_v1  (our rough walk K1_walk_rough_v1.onnx + our rolling kick)
        k1_bhuman_getup       (B-Human slow get-up K1_getup.onnx -> walk handover)
        k1_bhuman_soccer_bt   (B-Human walk + B-Human kick)
EOF
}

if [[ $# -lt 1 || "$1" == "-h" || "$1" == "--help" ]]; then
  usage
  exit 0
fi

CMD="$1"
shift

case "$CMD" in
  build)
    EMB="$(resolve_embedded_dir)"
    BOOSTER_ROS_DIR="$BOOSTER_ROS_DIR" exec "$EMB/scripts/build_platform.sh" booster_k1 "$@"
    ;;

  launch)
    EMB="$(resolve_embedded_dir)"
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
      exec python3 "$EMB/scripts/launch_profile.py" --platform booster_k1 --mode "$MODE" --dry-run "${EXTRA[@]}"
    fi
    ROS_DIST="${ROS_DISTRO:-jazzy}"
    set +u
    [[ -f "/opt/ros/${ROS_DIST}/setup.bash" ]] && source "/opt/ros/${ROS_DIST}/setup.bash"
    [[ -f "$EMB/install/booster/setup.bash" ]] && source "$EMB/install/booster/setup.bash"
    set -u
    exec python3 "$EMB/scripts/launch_profile.py" --platform booster_k1 --mode "$MODE" "${EXTRA[@]}"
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
      echo "ERROR: booster/booster_deploy/scripts/deploy.py not found (run: git submodule update --init booster/booster_deploy)" >&2
      exit 2
    fi
    if [[ "$DRY_RUN" == "true" ]]; then
      printf 'cd %q && %q scripts/deploy.py --config=%q' "$DEPLOY_DIR" "$PY" "$TASK"
      for a in "${EXTRA[@]}"; do printf ' %q' "$a"; done
      printf '\n'
      exit 0
    fi
    cd "$DEPLOY_DIR"
    exec "$PY" scripts/deploy.py "--config=${TASK}" "${EXTRA[@]}"
    ;;

  *)
    echo "ERROR: unknown command '$CMD'" >&2
    usage >&2
    exit 2
    ;;
esac
