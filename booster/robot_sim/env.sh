# The stand-in for the robot's ~/triton/env.sh, for rehearsing deploy.py against
# robot_sim.py (the simulated K1 in another terminal). Source it in the deploy terminal:
#
#   source booster/robot_sim/env.sh
#   python scripts/deploy.py --task k1_kick_blind --exit-mode damping --max-speed 0.3 --max-yaw 0.5
#
# Like env.sh on the robot it activates the venv, makes the ROS 2 interfaces importable
# (here: stand-ins that talk to robot_sim.py over localhost) and changes into booster_deploy.
if [ -n "$ZSH_VERSION" ]; then eval '_robot_sim_here=${(%):-%x}'; else _robot_sim_here=${BASH_SOURCE[0]}; fi
_robot_sim_root=$(cd "$(dirname "$_robot_sim_here")/../.." && pwd)
source "$_robot_sim_root/mjlab/.venv/bin/activate"
case ":$PYTHONPATH:" in
    *":$_robot_sim_root/booster/robot_sim/shim:"*) ;;
    *) export PYTHONPATH="$_robot_sim_root/booster/robot_sim/shim${PYTHONPATH:+:$PYTHONPATH}" ;;
esac
cd "$_robot_sim_root/booster/booster_deploy" || return
echo "robot_sim shell: talking to the simulated K1 on udp://127.0.0.1:${ROBOT_SIM_PORT:-47510} (start it with booster/robot_sim/robot_sim.sh)"
unset _robot_sim_here _robot_sim_root
