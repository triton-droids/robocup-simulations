#!/usr/bin/env bash
# Record everything recordable on Booster K1 (ROS 2 bag + system telemetry + metadata + log links).
#
# Designed to run safely alongside booster_deploy (50 Hz RL loop) and the ROS 2 stack on K1:
#   - Uses `ros2 bag record -a` (auto-discovers topics started before OR after recording begins)
#   - Auto-selects `mcap` if installed, otherwise `sqlite3` (Booster K1 Humble default)
#   - Splits bag files every --max-bag-mb (default 512 MB) so power loss never corrupts prior chunks
#   - Optional file-level zstd compression (--compress) compresses closed chunks with minimal live CPU impact
#   - Runs at `nice -n 10` so recording never starves control loops
#   - Monitors free disk space and stops cleanly if free space drops below --min-free-gb (default 5 GB)
#   - Saves session metadata, topic/node snapshots, 1 Hz CPU/RAM/disk telemetry, and copies/links active logs
#
# Usage:
#   booster/scripts/k1_record_all.sh [options]
#
# Options:
#   --note TEXT          Short label appended to session folder name (e.g. "gantry_rolling_kick")
#   --out-dir DIR        Parent output directory (default: ~/triton/logs/recordings if ~/triton exists, else ./runs/recordings)
#   --mode MODE          full (default: all topics incl. cameras, excludes audio RPC noise),
#                        all-raw (literally every topic, zero exclusions),
#                        no-camera (all telemetry/control/perception topics without raw RGB/depth images),
#                        lite (only what explains a run: LITE_TOPICS below; the least load on the K1)
#   --storage PLUGIN     sqlite3 | mcap | auto (default: auto)
#   --max-bag-mb N       Split bag every N MiB (default: 512)
#   --min-free-gb N      Auto-stop if free disk drops below N GiB (default: 5)
#   --duration S         Optional auto-stop after S seconds (0 = until Ctrl-C, default: 0)
#   --compress           Enable zstd file-level compression (compresses each chunk when closed)
#   --qos-file FILE      Optional custom rosbag2 QoS override YAML
#   --dry-run            Print the exact recording command and exit without recording
#   -h, --help           Show this help
set -euo pipefail

NOTE=""
OUT_BASE=""
MODE="full"
STORAGE="auto"
MAX_BAG_MB=512
MIN_FREE_GB=5
DURATION_S=0
COMPRESS=false
QOS_FILE=""
DRY_RUN=false

usage() {
  sed -n '2,28p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --note)        NOTE="$2"; shift 2 ;;
    --out-dir)     OUT_BASE="$2"; shift 2 ;;
    --mode)        MODE="$2"; shift 2 ;;
    --storage)     STORAGE="$2"; shift 2 ;;
    --max-bag-mb)  MAX_BAG_MB="$2"; shift 2 ;;
    --min-free-gb) MIN_FREE_GB="$2"; shift 2 ;;
    --duration)    DURATION_S="$2"; shift 2 ;;
    --compress)    COMPRESS=true; shift ;;
    --qos-file)    QOS_FILE="$2"; shift 2 ;;
    --dry-run)     DRY_RUN=true; shift ;;
    -h|--help)     usage; exit 0 ;;
    *)             echo "ERROR: unknown option: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$MODE" in
  full|all-raw|no-camera|lite) ;;
  *) echo "ERROR: --mode must be full, all-raw, no-camera, or lite (got: $MODE)" >&2; exit 2 ;;
esac

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
BOOSTER_DIR="$(cd -- "$SCRIPT_DIR/.." && pwd)"

source_env() {
  set +u
  if [[ -f "$HOME/triton/ros_env.sh" ]]; then
    # On Booster K1: loads ROS 2 Humble, BoosterRos2Interface, embedded/install/booster, FastDDS XML.
    source "$HOME/triton/ros_env.sh"
    if [[ -f "$HOME/triton/ros_ws/k1_vision_ws/install/setup.bash" ]]; then
      source "$HOME/triton/ros_ws/k1_vision_ws/install/setup.bash"
    fi
  else
    local ros_dist="${ROS_DISTRO:-}"
    if [[ -z "$ros_dist" ]]; then
      if [[ -f "/opt/ros/humble/setup.bash" ]]; then
        ros_dist="humble"
      else
        ros_dist="jazzy"
      fi
    fi
    [[ -f "/opt/ros/${ros_dist}/setup.bash" ]] && source "/opt/ros/${ros_dist}/setup.bash"
    [[ -f "$BOOSTER_DIR/ws/install/setup.bash" ]] && source "$BOOSTER_DIR/ws/install/setup.bash"
  fi
  set -u
}

source_env

if ! command -v ros2 >/dev/null 2>&1; then
  echo "ERROR: ros2 CLI not found in PATH after sourcing ROS environment." >&2
  exit 2
fi

ROSBAG_HELP="$(ros2 bag record --help 2>&1 || true)"

if [[ "$STORAGE" == "auto" ]]; then
  if printf '%s' "$ROSBAG_HELP" | grep -q "mcap"; then
    STORAGE="mcap"
  else
    STORAGE="sqlite3"
  fi
fi

EXCLUDE_FLAG="--exclude"
if printf '%s' "$ROSBAG_HELP" | grep -q -- "--exclude-regex"; then
  EXCLUDE_FLAG="--exclude-regex"
fi

if [[ -z "$OUT_BASE" ]]; then
  if [[ -d "$HOME/triton" ]]; then
    OUT_BASE="$HOME/triton/logs/recordings"
  else
    OUT_BASE="$(pwd)/runs/recordings"
  fi
fi

STAMP="$(date +%Y%m%d_%H%M%S)"
SAFE_NOTE="$(printf '%s' "$NOTE" | tr -cs 'A-Za-z0-9._-' '_' | sed 's/^_//; s/_$//')"
SESSION_NAME="${STAMP}_${MODE}${SAFE_NOTE:+_${SAFE_NOTE}}"
SESSION_DIR="${OUT_BASE}/${SESSION_NAME}"
BAG_DIR="${SESSION_DIR}/bag"

MAX_BAG_BYTES=$(( MAX_BAG_MB * 1024 * 1024 ))

CMD=(
  nice -n 10
  ros2 bag record
  --all
  --output "$BAG_DIR"
  --storage "$STORAGE"
  --max-bag-size "$MAX_BAG_BYTES"
  --polling-interval 250
)

if [[ "$COMPRESS" == "true" ]]; then
  CMD+=(--compression-mode file --compression-format zstd)
fi

if [[ -n "$QOS_FILE" ]]; then
  CMD+=(--qos-profile-overrides-path "$QOS_FILE")
fi

# Detect live topics whose C++ typesupport library/symbol is missing (otherwise rosbag2
# aborts its entire discovery sweep when it hits e.g. /can_health or /booster_hand on K1).
detect_unrecordable_topics() {
  python3 - <<'PYEOF' 2>/dev/null || true
import ctypes, os, re, subprocess
try:
    from ament_index_python.packages import get_package_prefix
except Exception:
    raise SystemExit(0)
try:
    out = subprocess.check_output(["ros2", "topic", "list", "-t"], text=True, timeout=4)
except Exception:
    raise SystemExit(0)

bad = []
cache = {}
for line in out.splitlines():
    if "[" not in line or "]" not in line:
        continue
    topic = line.split()[0].strip()
    mtype = line.split("[", 1)[1].split("]", 1)[0].strip()
    if mtype in cache:
        if cache[mtype]:
            bad.append(topic)
        continue
    parts = mtype.split("/")
    if len(parts) != 3:
        continue
    pkg, sub, msg = parts
    is_bad = False
    try:
        pref = get_package_prefix(pkg)
        lib_path = os.path.join(pref, "lib", f"lib{pkg}__rosidl_typesupport_cpp.so")
        sym = f"rosidl_typesupport_cpp__get_message_type_support_handle__{pkg}__{sub}__{msg}"
        if not os.path.exists(lib_path):
            is_bad = True
        else:
            lib = ctypes.CDLL(lib_path)
            getattr(lib, sym)
    except Exception:
        is_bad = True
    cache[mtype] = is_bad
    if is_bad:
        bad.append(topic)

if bad:
    print("|".join(re.escape(t) for t in sorted(set(bad))))
PYEOF
}

AUTO_BAD_REGEX="$(detect_unrecordable_topics)"

# Known Booster K1 firmware-internal topics lacking ROS 2 typesupport libraries.
KNOWN_UNRECORDABLE='/can_health|/booster_hand|/kick_ball|/motion_state|/yolo_detection_server/person_face_results'

# Exclusion filters by mode
EXCLUDE_PARTS=()
case "$MODE" in
  full)
    # Exclude broken firmware topics + audio/wifi RPC noise & parameter_events;
    # keep ALL cameras, control, sensors, perception, BT, safety, /rosout.
    EXCLUDE_PARTS+=("$KNOWN_UNRECORDABLE" '/booster/audio/.*' '/wifi_connect(Req|Resp)' '/parameter_events')
    ;;
  no-camera)
    # Keep CameraInfo and every control/sensor/vision status topic; exclude heavy raw RGB/depth image streams.
    EXCLUDE_PARTS+=("$KNOWN_UNRECORDABLE" '/booster/audio/.*' '/wifi_connect(Req|Resp)' '/parameter_events' '.*/rgb' '.*/depth' '.*/image_raw' '.*/image_rect.*' '.*/compressed')
    ;;
  all-raw)
    # Even in all-raw, exclude topics whose missing typesupport would crash rosbag2 discovery.
    EXCLUDE_PARTS+=("$KNOWN_UNRECORDABLE")
    ;;
esac

if [[ -n "$AUTO_BAD_REGEX" ]]; then
  EXCLUDE_PARTS+=("$AUTO_BAD_REGEX")
fi

# lite: /low_state (500 Hz) already holds the joints and the IMU, so the other 500 Hz topics
# (/joint_states, /imu/data, /odom, /odometer_state, /robot_state) are left out.
LITE_TOPICS=(/low_state /joint_ctrl /remote_controller_state /tf /tf_static /booster_video_stream
  /ball_chase/status /ball_chase/robots /ball_chase/cmd_vel /ball_chase/head_target /platform/high_level_action
  /platform/gaze_target /platform/status /safety/estop /safety/status /task_bt/state)
if [[ "$MODE" == "lite" ]]; then
  for i in "${!CMD[@]}"; do [[ "${CMD[$i]}" == "--all" ]] && unset "CMD[$i]"; done
  CMD=("${CMD[@]}" "${LITE_TOPICS[@]}")
  EXCLUDE_PARTS=()
fi

EXCLUDE_REGEX=""
if (( ${#EXCLUDE_PARTS[@]} > 0 )); then
  EXCLUDE_REGEX="^($(IFS='|'; echo "${EXCLUDE_PARTS[*]}"))$"
fi

if [[ -n "$EXCLUDE_REGEX" ]]; then
  CMD+=("$EXCLUDE_FLAG" "$EXCLUDE_REGEX")
fi

if [[ "$DRY_RUN" == "true" ]]; then
  echo "Session dir : $SESSION_DIR"
  echo "Storage     : $STORAGE (max_bag=${MAX_BAG_MB} MiB, compress=${COMPRESS}, min_free=${MIN_FREE_GB} GiB)"
  printf 'Command     :'
  for arg in "${CMD[@]}"; do printf ' %q' "$arg"; done
  printf '\n'
  exit 0
fi

# Check free disk space before starting
mkdir -p "$SESSION_DIR"
FREE_KB="$(df -Pk "$SESSION_DIR" | awk 'NR==2 {print $4}')"
MIN_FREE_KB=$(( MIN_FREE_GB * 1024 * 1024 ))
if (( FREE_KB < MIN_FREE_KB )); then
  echo "ERROR: Free disk ($(( FREE_KB / 1024 / 1024 )) GiB) is below --min-free-gb (${MIN_FREE_GB} GiB). Aborting." >&2
  exit 1
fi

echo "============================================================"
echo "[k1_record] Session : $SESSION_DIR"
echo "[k1_record] Mode    : $MODE | Storage: $STORAGE | Split: ${MAX_BAG_MB} MiB | Compress: $COMPRESS"
echo "[k1_record] Disk    : $(( FREE_KB / 1024 / 1024 )) GiB free (guard: >= ${MIN_FREE_GB} GiB)"
echo "[k1_record] Press Ctrl-C to stop cleanly."
echo "============================================================"

# 1. Capture static environment & version metadata
{
  echo "timestamp_start=$(date -Iseconds)"
  echo "hostname=$(hostname)"
  echo "uname=$(uname -a)"
  echo "mode=$MODE"
  echo "storage=$STORAGE"
  echo "max_bag_mb=$MAX_BAG_MB"
  echo "compress=$COMPRESS"
  echo "note=$NOTE"
  echo "auto_excluded_missing_typesupport=${AUTO_BAD_REGEX:-none}"
  echo "ros_distro=${ROS_DISTRO:-unknown}"
  echo "ros_domain_id=${ROS_DOMAIN_ID:-0}"
  echo "ros_localhost_only=${ROS_LOCALHOST_ONLY:-unset}"
  echo "rmw_implementation=${RMW_IMPLEMENTATION:-default}"
  echo "fastrtps_profile=${FASTRTPS_DEFAULT_PROFILES_FILE:-unset}"
  echo "df_start=$(df -h "$SESSION_DIR" | awk 'NR==2 {print $2, $3, $4, $5}')"
  if [[ -f "$HOME/triton/VERSION" ]]; then
    echo "--- ~/triton/VERSION ---"
    cat "$HOME/triton/VERSION"
  fi
  if [[ -f "$HOME/triton/ros_ws/VERSION" ]]; then
    echo "--- ~/triton/ros_ws/VERSION ---"
    cat "$HOME/triton/ros_ws/VERSION"
  fi
  if [[ -f "/opt/booster/version.txt" ]]; then
    echo "--- /opt/booster/version.txt (tail) ---"
    tail -n 5 /opt/booster/version.txt
  fi
} > "${SESSION_DIR}/meta.txt"

# Capture initial topic/node list (non-fatal)
timeout 5 ros2 topic list -t > "${SESSION_DIR}/topics_start.txt" 2>&1 || true
timeout 5 ros2 node list > "${SESSION_DIR}/nodes_start.txt" 2>&1 || true

# 2. Background 1 Hz system telemetry & disk guard
BAG_PID=""
MON_PID=""
STOP_REASON="manual_ctrl_c"

monitor_loop() {
  local csv="${SESSION_DIR}/sys_monitor.csv"
  echo "iso_time,epoch_s,load1,mem_avail_mb,disk_free_mb,bag_size_mb,n_ros_procs" > "$csv"
  local t_start
  t_start="$(date +%s)"
  while true; do
    sleep 1
    local now_iso now_s load1 mem_mb free_kb free_mb bag_mb n_procs
    now_iso="$(date -Iseconds)"
    now_s="$(date +%s)"
    load1="$(awk '{print $1}' /proc/loadavg)"
    mem_mb="$(awk '/MemAvailable:/ {printf "%.0f", $2/1024}' /proc/meminfo)"
    free_kb="$(df -Pk "$SESSION_DIR" | awk 'NR==2 {print $4}')"
    free_mb=$(( free_kb / 1024 ))
    bag_mb="$(du -sm "$BAG_DIR" 2>/dev/null | awk '{print $1}' || echo 0)"
    n_procs="$(pgrep -cf 'ros2|deploy\.py|booster_adapter|ball_chase|task_bt|safety_node' 2>/dev/null || echo 0)"
    echo "${now_iso},${now_s},${load1},${mem_mb},${free_mb},${bag_mb},${n_procs}" >> "$csv"

    if (( free_kb < MIN_FREE_KB )); then
      echo "[k1_record] WARNING: Free disk dropped below ${MIN_FREE_GB} GiB! Stopping ros2 bag cleanly..." >&2
      echo "disk_guard" > "${SESSION_DIR}/.stop_reason"
      [[ -n "$BAG_PID" ]] && kill -TERM "$BAG_PID" 2>/dev/null || true
      break
    fi
    if (( DURATION_S > 0 && (now_s - t_start) >= DURATION_S )); then
      echo "[k1_record] Duration ${DURATION_S}s reached. Stopping ros2 bag cleanly..."
      echo "duration_reached" > "${SESSION_DIR}/.stop_reason"
      [[ -n "$BAG_PID" ]] && kill -TERM "$BAG_PID" 2>/dev/null || true
      break
    fi
  done
}

cleanup() {
  trap - INT TERM EXIT
  if [[ -n "$MON_PID" ]]; then
    kill "$MON_PID" 2>/dev/null || true
    wait "$MON_PID" 2>/dev/null || true
  fi
  if [[ -n "$BAG_PID" ]] && kill -0 "$BAG_PID" 2>/dev/null; then
    echo ""
    echo "[k1_record] Stopping ros2 bag record (flushing metadata)..."
    kill -TERM "$BAG_PID" 2>/dev/null || true
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      kill -0 "$BAG_PID" 2>/dev/null || break
      sleep 0.5
    done
    kill -0 "$BAG_PID" 2>/dev/null && kill -KILL "$BAG_PID" 2>/dev/null || true
    wait "$BAG_PID" 2>/dev/null || true
  fi

  if [[ -f "${SESSION_DIR}/.stop_reason" ]]; then
    STOP_REASON="$(cat "${SESSION_DIR}/.stop_reason")"
    rm -f "${SESSION_DIR}/.stop_reason"
  fi

  # Capture end-of-run topic/node snapshots & ros2 bag info
  timeout 5 ros2 topic list -t > "${SESSION_DIR}/topics_end.txt" 2>&1 || true
  timeout 5 ros2 node list > "${SESSION_DIR}/nodes_end.txt" 2>&1 || true
  if [[ -d "$BAG_DIR" ]]; then
    ros2 bag info "$BAG_DIR" > "${SESSION_DIR}/bag_info.txt" 2>&1 || true
  fi

  # Snapshot references to any booster_deploy run logs created during this session
  if [[ -d "$HOME/triton/logs/runs" ]]; then
    find "$HOME/triton/logs/runs" -maxdepth 1 -mindepth 1 -newer "${SESSION_DIR}/meta.txt" \
      > "${SESSION_DIR}/related_deploy_runs.txt" 2>/dev/null || true
  fi

  {
    echo "timestamp_end=$(date -Iseconds)"
    echo "stop_reason=$STOP_REASON"
    echo "bag_size=$(du -sh "$BAG_DIR" 2>/dev/null | awk '{print $1}' || echo 0)"
    echo "df_end=$(df -h "$SESSION_DIR" | awk 'NR==2 {print $2, $3, $4, $5}')"
  } >> "${SESSION_DIR}/meta.txt"

  echo "[k1_record] Done ($STOP_REASON). Saved to: $SESSION_DIR"
  if [[ -f "${SESSION_DIR}/bag_info.txt" ]]; then
    grep -E "^(Files|Bag size|Storage id|Duration|Messages):" "${SESSION_DIR}/bag_info.txt" || true
  fi
}

trap cleanup INT TERM EXIT

"${CMD[@]}" > "${SESSION_DIR}/rosbag_stdout.log" 2>&1 &
BAG_PID=$!
monitor_loop &
MON_PID=$!

# Stream rosbag stdout/stderr lightly so user sees newly discovered topics & errors live
tail -f "${SESSION_DIR}/rosbag_stdout.log" &
TAIL_PID=$!

BAG_RC=0
wait "$BAG_PID" || BAG_RC=$?
if [[ ! -f "${SESSION_DIR}/.stop_reason" && "$BAG_RC" -ne 0 && "$BAG_RC" -ne 130 && "$BAG_RC" -ne 143 ]]; then
  echo "rosbag_exit_${BAG_RC}" > "${SESSION_DIR}/.stop_reason"
fi
kill "$TAIL_PID" 2>/dev/null || true
wait "$TAIL_PID" 2>/dev/null || true
if [[ "$BAG_RC" -ne 0 && "$BAG_RC" -ne 130 && "$BAG_RC" -ne 143 ]]; then
  exit "$BAG_RC"
fi
