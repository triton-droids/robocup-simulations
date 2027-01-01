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
#                               --ball 3|4|5   FIFA size of the ball (default 5, the lab's; the K1's division plays 3 or 4)
#
# The robot does not move before X (Custom mode), A (our walk) and Y (chase and kick) on the remote.
# Nothing is started with a leg motor above 45 C or without the remote; deploy.py only once the camera sends
# images, YOLO26n is loaded and no emergency stop is on. While it runs, k1_motor_guard.py shows the motor
# temperatures at the bottom of the screen, and from 50 C says to sit her down.
set -euo pipefail

SESSION=k1
TRITON="$HOME/triton"
TASK=k1_soccer_bt_ours_v1
MODEL=hsl-yolo26n-lab-int8
VISION_PARAMS=k1_vision_lab_int8.yaml  # the one launch_profiles.json gives booster_k1_rl_soccer
RUNNING='run\.launch\.py|scripts/deploy\.py|ros2 bag record'

die() { echo "[k1_soccer] ERROR: $*" >&2; exit 1; }
say() { echo "[k1_soccer] $*"; }

ros_env() {
  set +u
  source "$TRITON/ros_env.sh"
  source "$TRITON/ros_ws/k1_vision_ws/install/setup.bash"  # YOLO26n (booster_k1_vision)
  set -u
}

# Only a read "false" passes. The type is given: without it echo gives up at once, instead of waiting,
# when the topic is not discovered yet, and that looked like a pressed emergency stop.
estop_clear() {
  local i value
  for i in 1 2 3; do
    value=$(timeout 10 ros2 topic echo --once --qos-durability transient_local --qos-reliability reliable \
      /safety/estop std_msgs/msg/Bool 2>/dev/null | grep -aoiE "data: (true|false)" | head -n 1) || true
    case "${value,,}" in
      "data: false") return 0 ;;
      "data: true") die "the emergency stop is ON; deploy.py not started ('$0 stop' cleans up)" ;;
    esac
    say "no emergency stop signal yet (try $i of 3) ..."
  done
  die "no emergency stop signal (/safety/estop); deploy.py not started ('$0 stop' cleans up)"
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

# vision_params SIZE FILE: the installed vision settings with this ball's size, written to FILE. A file, because
# booster_k1_vision reads only its params file: run.launch.py's vision_ball_diameter_m does not reach it.
vision_params() {
  local diameter radius share
  case "$1" in
    3) diameter=0.19 radius=0.095 ;;
    4) diameter=0.206 radius=0.103 ;;
    5) diameter=0.22 radius=0.11 ;;
    *) die "--ball needs 3, 4 or 5" ;;
  esac
  share=$(ros2 pkg prefix --share booster_k1_vision) || die "booster_k1_vision is not installed"
  sed -E -e "s/^( *ball_diameter_m:).*/\1 $diameter/" -e "s/^( *ball_radius:).*/\1 $radius/" \
    "$share/config/$VISION_PARAMS" > "$2" || die "cannot write $2"
  [[ $(grep -cE "^ *(ball_diameter_m: $diameter|ball_radius: $radius)$" "$2") == 2 ]] \
    || die "no ball size in $share/config/$VISION_PARAMS; nothing was started"
}

attach() {
  [[ -t 0 && -t 1 ]] || { say "attach with: tmux attach -t $SESSION"; return 0; }
  if [[ -n "${TMUX:-}" ]]; then tmux switch-client -t "=$SESSION"; else tmux attach -t "=$SESSION"; fi
}

start() {
  local note="ours_v1, yolo26n" record=true pass=false ball=5
  while [[ $# -gt 0 ]]; do
    case "$1" in
      --note) [[ $# -ge 2 ]] || die "--note needs a text"; note="$2"; shift 2 ;;
      --no-record) record=false; shift ;;
      --ball) [[ "${2:-}" =~ ^[345]$ ]] || die "--ball needs 3, 4 or 5"; ball="$2"; shift 2 ;;
      --pass) pass=true; note="passing, $note"; shift ;;
      *) die "unknown option: $1" ;;
    esac
  done
  note="$note, size $ball ball"
  tmux has-session -t "=$SESSION" 2>/dev/null && die "tmux session $SESSION exists: '$0 attach' or '$0 stop'"
  pgrep -f "$RUNNING" >/dev/null && die "already running: $(pgrep -af "$RUNNING" | head -n 3)"

  ros_env
  say "checking the motors and the remote ..."
  timeout 30 python3 "$TRITON/k1_motor_guard.py" check || die "not started, see above"
  say "checking the camera ..."
  timeout 15 ros2 topic echo --once --field header /boostercamera/head/rgb >/dev/null 2>&1 \
    || die "no image on /boostercamera/head/rgb: restart the robot. Nothing was started."

  local log params q
  log="$TRITON/logs/stack_$(date +%Y%m%d_%H%M%S)_rl_soccer.log"
  params="${log%.log}_vision.yaml"
  mkdir -p "$TRITON/logs"
  vision_params "$ball" "$params"
  say "ball: size $ball ($params)"
  : > "$log"
  printf -v q '%q' "$note"
  window motors "source ~/triton/ros_env.sh && python3 ~/triton/k1_motor_guard.py watch ~/triton/logs/motors_$(date +%Y%m%d_%H%M%S).csv $SESSION"
  if [[ "$record" == true ]]; then
    window record "~/triton/k1_record_all.sh --mode lite --note $q"
  fi
  window stack "source ~/triton/ros_env.sh && source ~/triton/ros_ws/k1_vision_ws/install/setup.bash && cd ~/triton/ros_ws/embedded && ros2 launch launch/run.launch.py profile:=booster_k1_rl_soccer pass_mode:=$pass vision_params_file:=$(printf %q "$params") 2>&1 | tee -i $(printf %q "$log")"

  say "waiting for the stack (log: $log) ..."
  local ready=false
  for _ in $(seq 90); do
    grep -aqE "process has died|Caught exception|td-perception" "$log" \
      && die "the stack failed or loaded the old model; deploy.py not started. See: $log ('$0 stop' cleans up)"
    if grep -aq "$MODEL" "$log" && grep -aq "BallChaseVision ready" "$log"; then ready=true; break; fi
    sleep 1
  done
  [[ "$ready" == true ]] || die "$MODEL not ready after 90 s; deploy.py not started. See: $log ('$0 stop' cleans up)"
  estop_clear

  window policy "source ~/triton/ros_env.sh && source ~/triton/env.sh && python scripts/deploy.py --task $TASK --max-speed 0.2 --max-yaw 0.3 --exit-mode auto --note $q"
  tmux select-window -t "=$SESSION:policy"
  say "ready: camera ok, $MODEL loaded, no emergency stop. Remote: X, then A, then Y."
  [[ "$pass" == false ]] || say "passing: after A, face the person and run '$0 mark' (in another terminal), then Y"
  attach
}

mark() {
  ros_env
  timeout 15 ros2 service call /task_bt/mark_pass_spot std_srvs/srv/Trigger | grep -a "success=" | tee /dev/stderr | grep -qa "success=True" \
    || die "not marked: '$0 pass' must be running and she must walk by herself (X, then A)"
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
  end_window motors 'k1_motor_guard\.py watch' 10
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
  *) die "usage: $0 [start|pass [--note TEXT] [--no-record] [--ball 3|4|5] | mark | stop | attach]" ;;
esac
