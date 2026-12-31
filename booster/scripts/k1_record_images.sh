#!/usr/bin/env bash
# Record the K1's camera on THIS computer (JPEG in an mcap bag), while the K1 records the rest itself
# (k1_record_all.sh --mode no-camera). Run it on the computer that is connected to the robot:
#
#   booster/scripts/k1_record_images.sh [--note TEXT] [--hz 5] [--quality 90] [--host booster@IP]
#
# On the K1 it only starts ~/triton/k1_rosnet_relay (already there) at low priority, bound to the
# address this ssh connection uses, and stops it on Ctrl-C or 10 s after the connection is lost.
# It does not touch the ROS 2 stack or deploy.py. (start_k1.sh relay does: it stops the stack.)
#
# Match the two bags by the image's header stamp (the K1's clock), not by the receive time. The images
# are raw/rgb; the detector uses the rectified rgb: rectify with the recorded camera_info.
set -euo pipefail

HOST="${K1_HOST:-$(cat ~/.config/k1_host 2>/dev/null || true)}"  # user@address, not kept in the repo
[ -n "$HOST" ] || { echo "Set K1_HOST=user@address, or put it in ~/.config/k1_host" >&2; exit 2; }
NOTE=""; HZ=5; QUALITY=90
while [[ $# -gt 0 ]]; do
  [[ $# -ge 2 ]] || { echo "usage: $0 [--note TEXT] [--hz N] [--quality 1-100] [--host USER@IP]" >&2; exit 2; }
  case "$1" in
    --note) NOTE="$2" ;; --hz) HZ="$2" ;; --quality) QUALITY="$2" ;; --host) HOST="$2" ;;
    *) echo "unknown option: $1" >&2; exit 2 ;;
  esac
  shift 2
done
[[ "$HZ" =~ ^[0-9]+$ && "$QUALITY" =~ ^[0-9]+$ ]] || { echo "--hz and --quality are whole numbers" >&2; exit 2; }
(( HZ >= 1 && HZ <= 30 && QUALITY >= 1 && QUALITY <= 100 )) || { echo "--hz 1-30, --quality 1-100" >&2; exit 2; }

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
SAFE="$(printf '%s' "$NOTE" | tr -cs 'A-Za-z0-9._-' '_')"
OUT="${K1_IMAGES_DIR:-$ROOT/runs/robot/images}/$(date +%Y%m%d_%H%M%S)${SAFE:+_$SAFE}"
IMAGE=/boostercamera/head/raw/rgb/compressed
TOPICS=("$IMAGE" /boostercamera/head/raw/rgb/camera_info /boostercamera/head/depth/camera_info
        /tf /tf_static /odom /imu/data /joint_states)

set +u; source /opt/ros/jazzy/setup.bash; set -u
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_DOMAIN_ID=42
export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET ROS_STATIC_PEERS="${HOST#*@}"

# Runs on the K1. Reads a heartbeat; without one for 10 s it stops what it started.
REMOTE='
set -e
addr=$(echo "$SSH_CONNECTION" | cut -d" " -f3); relay=~/triton/k1_rosnet_relay
[ -n "$addr" ] || { echo "no address" >&2; exit 1; }
if pgrep -x k1_rosnet_relay >/dev/null; then echo "a relay already runs on the K1" >&2; exit 1; fi
tmp=$(mktemp -d); pids=""
end() { trap - EXIT; kill $pids 2>/dev/null || true; wait 2>/dev/null || true; rm -r "$tmp"; }
trap end EXIT; trap "exit 0" HUP INT TERM
sed "s/10\.42\.0\.137/$addr/" $relay/fastdds_wifi_out.xml > $tmp/out.xml
grep -q "$addr" $tmp/out.xml
source ~/triton/ros_env.sh
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp ROS_LOCALHOST_ONLY=0
FASTRTPS_DEFAULT_PROFILES_FILE=$relay/fastdds_in.xml nice -n 15 $relay/k1_rosnet_relay --tag in \
  --in-domain 0 --out-domain 41 --rgb-hz HZ --jpeg-quality QUALITY --imu-hz 50 --tf-hz 15 </dev/null & pids="$pids $!"
FASTRTPS_DEFAULT_PROFILES_FILE=$tmp/out.xml nice -n 15 $relay/k1_rosnet_relay --tag lan \
  --in-domain 41 --out-domain 42 --passthrough </dev/null & pids="$pids $!"
while read -r -t 10 _; do :; done
'
REMOTE="${REMOTE//HZ/$HZ}"; REMOTE="${REMOTE//QUALITY/$QUALITY}"
mkdir -p "$OUT"
BAG=""; SSH=""
cleanup() {
  trap - EXIT; trap '' INT TERM
  [[ -z "$BAG" ]] || { kill -INT "$BAG" 2>/dev/null || true; wait "$BAG" 2>/dev/null || true; }
  exec 9>&- 2>/dev/null || true  # end of the heartbeat: the K1 stops the relay
  [[ -z "$BEAT" ]] || kill "$BEAT" 2>/dev/null || true
  [[ -z "$SSH" ]] || wait "$SSH" 2>/dev/null || true
  rm -f "$OUT/.beat"
  [[ ! -d "$OUT/bag" ]] || ros2 bag info "$OUT/bag" 2>/dev/null | grep -E "Bag size|Duration|compressed" || true
  echo "[k1_images] saved to $OUT"
}
BEAT=""
trap cleanup EXIT; trap 'exit 130' INT TERM

mkfifo "$OUT/.beat"
setsid ssh -o BatchMode=yes -o ConnectTimeout=6 "$HOST" "bash -c $(printf %q "$REMOTE")" < "$OUT/.beat" > "$OUT/relay.log" 2>&1 &
SSH=$!
exec 9> "$OUT/.beat"
( trap '' PIPE; while echo . >&9 2>/dev/null; do sleep 2; done ) & BEAT=$!

setsid python3 -c 'import os,signal,sys; signal.signal(signal.SIGINT, signal.default_int_handler); os.execvp(sys.argv[1], sys.argv[1:])' \
  ros2 bag record -s mcap -o "$OUT/bag" --topics "${TOPICS[@]}" > "$OUT/record.log" 2>&1 &
BAG=$!
echo "[k1_images] waiting for the first image ..."
# With the type given, echo waits for the topic; without it, it fails at once until the relay is up.
if ! timeout 40 ros2 topic echo --once --no-daemon --qos-reliability best_effort --field format "$IMAGE" sensor_msgs/msg/CompressedImage >/dev/null 2>&1; then
  echo "[k1_images] ERROR: no image from the K1. $OUT/relay.log says:" >&2
  tail -n 5 "$OUT/relay.log" >&2
  exit 1
fi
echo "[k1_images] recording at $HZ Hz. Ctrl-C to stop."
while kill -0 "$SSH" 2>/dev/null && kill -0 "$BAG" 2>/dev/null; do sleep 1; done
echo "[k1_images] ERROR: the connection or the recorder ended; see relay.log and record.log" >&2
exit 1
