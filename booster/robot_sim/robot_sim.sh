#!/usr/bin/env bash
# The simulated K1 (robot_sim.py) in a MuJoCo window: the robot side of a rehearsal.
# The deploy side runs in another terminal: source booster/robot_sim/env.sh, then the
# robot's deploy.py command.
#
#   booster/robot_sim/robot_sim.sh                  # on the floor
#   booster/robot_sim/robot_sim.sh --hang           # on a gantry
#   booster/robot_sim/robot_sim.sh --ball-error 0.05 0
set -euo pipefail
cd "$(dirname "$0")/../.."
PY=mjlab/.venv/bin/python
if [[ "$(uname)" == "Darwin" && " $* " != *" --no-viewer "* ]]; then  # MuJoCo's window needs mjpython
    export DYLD_LIBRARY_PATH="$($PY -c "import sysconfig; print(sysconfig.get_config_var('LIBDIR'))")"
    PY=mjlab/.venv/bin/mjpython
fi
PYTHONPATH=booster exec "$PY" booster/robot_sim/robot_sim.py "$@"
