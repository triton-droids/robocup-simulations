"""scripts/k1_soccer.sh --ball: the size reaches the vision node's settings and the run's note. Nothing real is
started: tmux, ros2, pgrep and python3 are stand-ins."""

import os
import re
import subprocess
from pathlib import Path

import pytest

BOOSTER = Path(__file__).parents[1]
SCRIPT = BOOSTER / "scripts/k1_soccer.sh"
CONFIG = BOOSTER / "ros/booster_k1_vision/config/k1_vision_lab_int8.yaml"

STUBS = {
    "pgrep": "exit 1",
    "python3": "exit 0",
    "ros2": """case "$*" in
  "pkg prefix --share booster_k1_vision") echo "$SHARE" ;;
  *estop*) echo "data: false" ;;
esac""",
    # Typing the stack's command "starts" it: its log says what the script waits for.
    "tmux": """echo "$*" >> "$HOME/tmux.txt"
[[ "$1" == has-session ]] && exit 1
if [[ "$*" == *run.launch.py* ]]; then
  log=$(grep -oE "[^ ]+_rl_soccer[.]log" <<< "$*")
  echo "hsl-yolo26n-lab-int8 BallChaseVision ready" >> "$log"
fi
exit 0""",
}


def run(tmp_path, *args, config=CONFIG.read_text()):
    triton, share, bin_ = tmp_path / "triton", tmp_path / "share", tmp_path / "bin"
    (triton / "ros_ws/k1_vision_ws/install").mkdir(parents=True)
    (triton / "ros_env.sh").touch()
    (triton / "ros_ws/k1_vision_ws/install/setup.bash").touch()
    (share / "config").mkdir(parents=True)
    (share / "config/k1_vision_lab_int8.yaml").write_text(config)
    bin_.mkdir()
    for name, body in STUBS.items():
        (bin_ / name).write_text(f"#!/usr/bin/env bash\n{body}\n")
        (bin_ / name).chmod(0o755)
    env = {"HOME": str(tmp_path), "SHARE": str(share), "PATH": f"{bin_}:{os.environ['PATH']}"}
    done = subprocess.run(["bash", str(SCRIPT), *args], env=env, capture_output=True, text=True, timeout=60,
                          stdin=subprocess.DEVNULL)
    typed = tmp_path / "tmux.txt"
    return done, typed.read_text() if typed.exists() else "", list((triton / "logs").glob("*_vision.yaml"))


@pytest.mark.parametrize("args, size, diameter, radius", [
    ((), 5, "0.22", "0.11"),
    (("pass", "--ball", "4"), 4, "0.206", "0.103"),
    (("start", "--ball", "3", "--no-record"), 3, "0.19", "0.095"),
])
def test_ball_size_reaches_the_vision_node(tmp_path, args, size, diameter, radius):
    done, typed, files = run(tmp_path, *args)
    assert done.returncode == 0, done.stderr
    assert len(files) == 1
    text = files[0].read_text()
    assert re.search(rf"^    ball_diameter_m: {diameter}$", text, re.M)
    assert re.search(rf"^    ball_radius: {radius}$", text, re.M)
    other = [l for l in text.splitlines() if "ball_diameter_m" not in l and "ball_radius" not in l]
    assert other == [l for l in CONFIG.read_text().splitlines()
                     if "ball_diameter_m" not in l and "ball_radius" not in l]
    assert f"vision_params_file:={files[0]}" in typed
    policy = next(l for l in typed.splitlines() if "deploy.py" in l)
    assert f"size\\ {size}\\ ball" in policy


@pytest.mark.parametrize("args", [("--ball", "6"), ("--ball",), ("pass", "--ball", "five")])
def test_a_wrong_size_starts_nothing(tmp_path, args):
    done, typed, _ = run(tmp_path, *args)
    assert done.returncode != 0 and "--ball needs 3, 4 or 5" in done.stderr
    assert "send-keys" not in typed


def test_settings_without_a_ball_size_start_nothing(tmp_path):
    done, typed, _ = run(tmp_path, config="ball_chase_vision:\n  ros__parameters:\n    device: auto\n")
    assert done.returncode != 0 and "nothing was started" in done.stderr
    assert "send-keys" not in typed
