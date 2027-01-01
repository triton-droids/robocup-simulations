#!/usr/bin/env bash
# Start and stop everything k1_soccer_bt_ours_v1 needs, on the K1, in the tmux session "k1".
#
#   ~/triton/k1_soccer.sh                 start: recording, ROS 2 stack (YOLO26n), deploy.py; then attach
#   ~/triton/k1_soccer.sh stop            stop in reverse order. Upright: PREP (stands); lying or falling: DAMP (limp)
#   ~/triton/k1_soccer.sh attach          back to the session after a lost connection
#   ~/triton/k1_soccer.sh pass            start, to pass back and forth with a person instead of chasing the ball
#   ~/triton/k1_soccer.sh mark            passing: play from where she stands now, with the person 3 m straight ahead.
#                                         After A, before Y, and again whenever she was moved; unmarked she stays put
#   options for start and pass: --note "gantry, new battery"   --no-record
#
# The robot does not move before X (Custom mode), A (our walk) and Y (chase and kick) on the remote.
# deploy.py is started only once the camera sends images, YOLO26n is loaded and no emergency stop is on.
set -euo pipefail

SESSION=k1
TRITON="$HOME/triton"
TASK=k1_soccer_bt_ours_v1
MODEL=hsl-yolo26n-lab-int8
RUNNING='run\.launch\.py|scripts/deploy\.py|ros2 bag record'

die() { echo "[k1_soccer] ERROR: $*" >&2; exit 1; }
say() { echo "[k1_soccer] $*"; }

ros_env() {
  set +u
  source "$TRITON/ros_env.sh"
  source "$TRITON/ros_ws/k1_vision_ws/install/setup.bash"  # YOLO26n (booster_k1_vision)
  set -u
}

# window NAME COMMAND: an interactive shell, so its output stays readable after the program ends.
window() {
  if tmux has-session -t "=$SESSION" 2>/dev/null; then
    tmux new-window -d -t "=$SESSION:" -n "$1"
  else
    tmux new-session -d -s "$SESSION" -n "$1"
  fi
  tmux send-keys -t "=$SESSION:$1" -l "$2"
  tmux send-keys -t "=$SESSION:$1" Enter
}

attach() {
  [[ -t 0 && -t 1 ]] || { say "attach with: tmux attach -t $SESSION"; return 0; }
  if [[ -n "${TMUX:-}" ]]; then tmux switch-client -t "=$SESSION"; else tmux attach -t "=$SESSION"; fi
}

start() {
  local note="ours_v1, yolo26n" record=true pass=false
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --note) [[ $# -ge 2 ]] || die "--note needs a text"; note="$2"; shift 2 ;;
      --no-record) record=false; shift ;;
      --pass) pass=true; note="passing, $note"; shift ;;
      *) die "unknown option: $1" ;;
    esac
  done
  tmux has-session -t "=$SESSION" 2>/dev/null && die "tmux session $SESSION exists: '$0 attach' or '$0 stop'"
  pgrep -f "$RUNNING" >/dev/null && die "already running: $(pgrep -af "$RUNNING" | head -n 3)"

  ros_env
  say "checking the camera ..."
  timeout 15 ros2 topic echo --once --field header /boostercamera/head/rgb >/dev/null 2>&1 \
    || die "no image on /boostercamera/head/rgb: restart the robot. Nothing was started."

  local log q
  log="$TRITON/logs/stack_$(date +%Y%m%d_%H%M%S)_rl_soccer.log"
  mkdir -p "$TRITON/logs"
  : > "$log"
  printf -v q '%q' "$note"
  if [[ "$record" == true ]]; then
    window record "~/triton/k1_record_all.sh --mode lite --note $q"
  fi
  window stack "source ~/triton/ros_env.sh && source ~/triton/ros_ws/k1_vision_ws/install/setup.bash && cd ~/triton/ros_ws/embedded && ros2 launch launch/run.launch.py profile:=booster_k1_rl_soccer pass_mode:=$pass 2>&1 | tee -i $(printf %q "$log")"

  say "waiting for the stack (log: $log) ..."
  local ready=false
  for _ in $(seq 90); do
    grep -aqE "process has died|Caught exception|td-perception" "$log" \
      && die "the stack failed or loaded the old model; deploy.py not started. See: $log ('$0 stop' cleans up)"
    if grep -aq "$MODEL" "$log" && grep -aq "BallChaseVision ready" "$log"; then ready=true; break; fi
    sleep 1
  done
  [[ "$ready" == true ]] || die "$MODEL not ready after 90 s; deploy.py not started. See: $log ('$0 stop' cleans up)"
  timeout 15 ros2 topic echo --once --qos-durability transient_local --qos-reliability reliable /safety/estop 2>/dev/null \
    | grep -qi "data: false" || die "emergency stop on, or no signal; deploy.py not started ('$0 stop' cleans up)"

  window policy "source ~/triton/ros_env.sh && source ~/triton/env.sh && python scripts/deploy.py --task $TASK --max-speed 0.2 --max-yaw 0.3 --exit-mode auto --note $q"
  tmux select-window -t "=$SESSION:policy"
  say "ready: camera ok, $MODEL loaded, no emergency stop. Remote: X, then A, then Y."
  [[ "$pass" == false ]] || say "passing: after A, face the person and run '$0 mark' (in another terminal), then Y"
  attach
}

mark() {
  ros_env
  timeout 15 ros2 service call /task_bt/mark_pass_spot std_srvs/srv/Trigger | grep -a "success=True" \
    || die "not marked: is it running with '$0 pass'? She stays where she is"
}

# end_window NAME PATTERN SECONDS: Ctrl-C in the window, then wait until its program is gone.
end_window() {
  tmux list-windows -t "=$SESSION" -F '#W' 2>/dev/null | grep -qx "$1" || return 0
  pgrep -f "$2" >/dev/null || return 0
  say "stopping $1 ..."
  tmux send-keys -t "=$SESSION:$1" C-c
  for _ in $(seq "$3"); do
    pgrep -f "$2" >/dev/null || return 0
    sleep 1
  done
  die "$1 still runs after $3 s; look at it with '$0 attach'"
}

stop() {
  tmux has-session -t "=$SESSION" 2>/dev/null || { say "no session $SESSION"; return 0; }
  say "deploy.py ends by the IMU: upright -> PREP (stands), lying or falling -> DAMP (limp). Be ready to hold her"
  end_window policy 'scripts/deploy\.py' 40
  end_window stack 'run\.launch\.py' 30
  end_window record 'k1_record_all\.sh|ros2 bag record' 60
  tmux kill-session -t "=$SESSION"
  say "all stopped. Logs: ~/triton/logs/"
}

cmd=start
if [[ $# -gt 0 && "$1" != --* ]]; then cmd="$1"; shift; fi
case "$cmd" in
  start) start "$@" ;;
  pass) start --pass "$@" ;;
  mark) mark ;;
  stop) stop ;;
  attach) attach ;;
  *) die "usage: $0 [start|pass [--note TEXT] [--no-record] | mark | stop | attach]" ;;
esac
