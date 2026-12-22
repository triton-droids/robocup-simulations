"""MuJoCo stand-in for the K1, behind the same calls as B1LocoClient.

It runs Booster's walk (booster/k1_walk.py: k1_walk.pt and its 500 Hz joint PD)
on the K1 MJCF, so the adapter and everything above it can be tested on a desktop
without the robot. It is not Booster's firmware: the modes below are a
simplified model of it.

  kDamping   joint damping only (kp = 0): the robot sinks or falls
  kPrepare   the walk policy with a zero command (stands)
  kWalking   the walk policy with the last Move() command
  kSoccer    same as kWalking
  kCustom    joint PD to the default pose (no policy)

Other differences from the robot:
- A fall (body tilted more than 60 degrees, booster_deploy's test) switches to
  kDamping, as Booster's fall protection does. GetUp() puts a fallen robot back
  standing at its current x, y and yaw instead of running a get-up motion.
- VisualKick has no Booster kick to run: it is recorded and does nothing.
- RotateHead drives the two head joints with the walk's head PD gains;
  the walk policy does not use them.
- Move() is clipped to the ranges k1_walk.pt was trained on (k1_contract.py).

The simulation steps in a background thread at real time (or realtime_factor
times real time), or by step() when started with autostart=False. With a ROS
node it publishes rt/odom, rt/imu/data, rt/joint_states and rt/tf at 50 Hz, the
topics the adapter forwards from the robot. rt/tf carries trunk ->
camera_color_optical_frame, the pose of the MJCF body head_realsense_rgb_link
(already in the ROS optical convention: +X right, +Y down, +Z forward), so the
camera follows the head joints.

calls keeps the last max_call_records SDK calls. Repeated identical Move()
calls are logged once, then at most every move_log_period_s.

booster_dir is the booster/ folder of robocup-simulations (it holds k1_walk.py).
Without it: $K1_BOOSTER_DIR, then this file's location in a source checkout
(colcon --symlink-install keeps that). Needs mujoco and torch.
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, List, Optional

from .sdk_protocol import RobotMode
from .sdk_stub import SdkCallRecord

HEAD_YAW, HEAD_PITCH = 0, 1  # MJCF joint indices (k1_contract.JOINTS)
DEFAULT_HEAD_LIMITS = {'yaw': (-1.0, 1.0), 'pitch': (-0.3, 0.8)}
TRUNK_BODY = 'trunk'
CAMERA_BODY = 'head_realsense_rgb_link'  # K1_22dof.xml, child of aahead_pitch_link
TRUNK_FRAME = 'trunk'  # Booster's frame name; the adapter maps it to base_link
CAMERA_FRAME = 'camera_color_optical_frame'


def find_booster_dir(booster_dir: Optional[str | Path] = None) -> Path:
    """The booster/ folder that holds k1_walk.py; raises FileNotFoundError if none is found."""
    candidates: list[Path] = []
    if booster_dir:
        candidates.append(Path(booster_dir).expanduser())
    if os.environ.get('K1_BOOSTER_DIR'):
        candidates.append(Path(os.environ['K1_BOOSTER_DIR']).expanduser())
    candidates.append(Path(__file__).resolve().parents[3])  # booster/ros/booster_sdk_client/<pkg>/
    for cand in candidates:
        if (cand / 'k1_walk.py').is_file() and (cand / 'k1_contract.py').is_file():
            return cand.resolve()
    raise FileNotFoundError(
        'k1_walk.py not found; pass booster_dir (robocup-simulations/booster) or set K1_BOOSTER_DIR. '
        f'Tried: {[str(c) for c in candidates]}'
    )


@dataclass
class SimState:
    """Snapshot of the simulated robot (world frame, MuJoCo conventions)."""

    time_s: float
    mode: RobotMode
    command: tuple[float, float, float]
    base_pos: tuple[float, float, float]
    base_quat_wxyz: tuple[float, float, float, float]
    yaw: float
    head_target: tuple[float, float]  # (yaw, pitch)
    head_q: tuple[float, float]  # (yaw, pitch)
    fallen: bool
    falls: int
    steps: int
    joint_q: list[float] = field(default_factory=list)


class BoosterMujocoSim:
    """BoosterSdkInterface backed by a MuJoCo K1 running Booster's walk policy."""

    def __init__(
        self,
        booster_dir: Optional[str | Path] = None,
        *,
        realtime_factor: float = 1.0,
        start_mode: RobotMode = RobotMode.kPrepare,
        head_limits: Optional[dict[str, tuple[float, float]]] = None,
        ros_node: Any = None,
        topics: Optional[dict[str, str]] = None,
        logger: Optional[Callable[[str], None]] = None,
        autostart: bool = True,
        max_call_records: int = 2000,
        move_log_period_s: float = 1.0,
    ) -> None:
        self.booster_dir = find_booster_dir(booster_dir)
        # One OpenMP thread: a 690-input MLP gains nothing from more, and the default pool
        # (all cores) spins between 50 Hz inferences: measured 1717 % CPU in the adapter
        # process, 13 % with one thread. Takes effect only if torch is not imported yet.
        os.environ.setdefault('OMP_NUM_THREADS', '1')
        if str(self.booster_dir) not in sys.path:
            sys.path.insert(0, str(self.booster_dir))
        import k1_walk as kw  # noqa: E402  (booster/ on sys.path)
        import k1_contract as kc  # noqa: E402

        self._kw = kw
        self._kc = kc
        self._np = kw.np
        self._mujoco = kw.mujoco
        kw.torch.set_num_threads(1)  # also when torch was imported before this
        self.model, self.data = kw.make_sim()
        self.policy = kw.K1WalkPolicy()
        self.dt = float(kc.POLICY_DT)
        self.realtime_factor = float(realtime_factor)
        if self.realtime_factor <= 0.0:
            raise ValueError('realtime_factor must be > 0')
        self._head_limits = dict(DEFAULT_HEAD_LIMITS)
        if head_limits:
            self._head_limits.update(head_limits)
        self._logger = logger
        self.calls: List[SdkCallRecord] = []
        self._calls_lock = threading.Lock()
        self.max_call_records = max(1, int(max_call_records))
        self._move_log_period_s = max(0.0, float(move_log_period_s))
        self._last_move_log: Optional[tuple[tuple[float, float, float], str, float]] = None
        self._trunk_id = self._body_id(TRUNK_BODY)
        self._camera_id = self._body_id(CAMERA_BODY)

        self._lock = threading.RLock()
        self._mode = RobotMode(start_mode)
        self._command = (0.0, 0.0, 0.0)
        self._head_target = (0.0, 0.0)
        self._fallen = False
        self._falls = 0
        self._steps = 0
        self._kick_requests = 0

        self._ros_node = ros_node
        self._pubs: dict[str, Any] = {}
        if ros_node is not None:
            self._make_publishers(topics or {})

        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        if autostart:
            self.start()

    # ------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name='booster_mujoco_sim', daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def _run(self) -> None:
        period = self.dt / self.realtime_factor
        next_t = time.monotonic()
        while not self._stop.is_set():
            self.step()
            next_t += period
            delay = next_t - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            elif delay < -0.5:  # far behind (e.g. a slow machine): do not try to catch up
                next_t = time.monotonic()

    # ------------------------------------------------------------ simulation
    def step(self, n: int = 1) -> None:
        """Advance n policy periods (20 ms each)."""
        for _ in range(n):
            with self._lock:
                self._step_once()
            self._publish()

    def _step_once(self) -> None:
        np, kw, kc = self._np, self._kw, self._kc
        mode = self._mode
        if mode == RobotMode.kDamping:
            for _ in range(kc.DECIMATION):
                qd = self.data.qvel[6:kw.NV].astype(np.float32)
                self.data.ctrl[:] = np.clip(-kc.KD * qd, -kc.EFFORT_LIMIT, kc.EFFORT_LIMIT)
                self._mujoco.mj_step(self.model, self.data)
        else:
            if mode in (RobotMode.kWalking, RobotMode.kSoccer):
                target = self.policy.step(self.data, self._command)
            elif mode == RobotMode.kCustom:
                target = kc.DEFAULT_POS.copy()
            else:  # kPrepare (and kUnknown): stand
                target = self.policy.step(self.data, (0.0, 0.0, 0.0))
            target[HEAD_YAW], target[HEAD_PITCH] = self._head_target
            kw.pd_step(self.model, self.data, target)
        self._steps += 1
        if not self._fallen and kw.fallen(self.data):
            self._fallen = True
            self._falls += 1
            self._mode = RobotMode.kDamping
            self._command = (0.0, 0.0, 0.0)
            self._log('[BOOSTER_MUJOCO] fall detected: mode -> kDamping')

    def _yaw(self) -> float:
        w, x, y, z = (float(v) for v in self.data.qpos[3:7])
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def state(self) -> SimState:
        with self._lock:
            d = self.data
            return SimState(
                time_s=float(d.time),
                mode=self._mode,
                command=self._command,
                base_pos=tuple(float(v) for v in d.qpos[0:3]),
                base_quat_wxyz=tuple(float(v) for v in d.qpos[3:7]),
                yaw=self._yaw(),
                head_target=self._head_target,
                head_q=(float(d.qpos[7 + HEAD_YAW]), float(d.qpos[7 + HEAD_PITCH])),
                fallen=self._fallen,
                falls=self._falls,
                steps=self._steps,
                joint_q=[float(v) for v in d.qpos[7:self._kw.NQ]],
            )

    def _body_id(self, name: str) -> int:
        """MJCF body id, or -1 when the model has no such body."""
        return int(self._mujoco.mj_name2id(self.model, self._mujoco.mjtObj.mjOBJ_BODY, name))

    def camera_pose_in_trunk(self) -> Optional[tuple[tuple[float, float, float], tuple[float, float, float, float]]]:
        """Pose of camera_color_optical_frame in trunk: ((x, y, z), (w, x, y, z)), or None.

        From the MJCF body head_realsense_rgb_link, whose axes are already the ROS optical
        convention (+X right, +Y down, +Z forward). Uses the body poses MuJoCo computed for
        the last physics step (they lag the integrated state by one 2 ms substep).
        """
        if self._trunk_id < 0 or self._camera_id < 0:
            return None
        np, mj = self._np, self._mujoco
        with self._lock:
            p_t = self.data.xpos[self._trunk_id].astype(np.float64)
            q_t = self.data.xquat[self._trunk_id].astype(np.float64)
            p_c = self.data.xpos[self._camera_id].astype(np.float64)
            q_c = self.data.xquat[self._camera_id].astype(np.float64)
        q_t_inv = np.zeros(4)
        mj.mju_negQuat(q_t_inv, q_t)
        pos = np.zeros(3)
        mj.mju_rotVecQuat(pos, p_c - p_t, q_t_inv)
        quat = np.zeros(4)
        mj.mju_mulQuat(quat, q_t_inv, q_c)
        mj.mju_normalize4(quat)
        return tuple(float(v) for v in pos), tuple(float(v) for v in quat)

    # ---------------------------------------------------- BoosterSdkInterface
    def _emit(self, api: str, args: dict[str, object], formatted: str, log: bool = True) -> str:
        with self._calls_lock:
            self.calls.append(SdkCallRecord(api=api, args=args, formatted=formatted))
            excess = len(self.calls) - self.max_call_records
            if excess > 0:
                del self.calls[:excess]  # in place: calls stays the same list
        if log:
            self._log(formatted)
        return formatted

    def _should_log_move(self, cmd: tuple[float, float, float], note: str) -> bool:
        """First Move(), a changed command or mode note, then at most every move_log_period_s."""
        now = time.monotonic()
        with self._calls_lock:
            last = self._last_move_log
            if last is not None and last[0] == cmd and last[1] == note and now - last[2] < self._move_log_period_s:
                return False
            self._last_move_log = (cmd, note, now)
            return True

    def _log(self, msg: str) -> None:
        if self._logger is not None:
            self._logger(msg)

    def move(self, vx: float, vy: float, vyaw: float) -> str:
        kc = self._kc
        cmd = (
            min(max(float(vx), kc.VX_RANGE[0]), kc.VX_RANGE[1]),
            min(max(float(vy), -kc.VY_MAX), kc.VY_MAX),
            min(max(float(vyaw), -kc.VYAW_MAX), kc.VYAW_MAX),
        )
        with self._lock:
            self._command = cmd
            mode = self._mode
        note = '' if mode in (RobotMode.kWalking, RobotMode.kSoccer) else f' (stored; mode {mode.name} does not walk)'
        return self._emit(
            'Move', {'vx': cmd[0], 'vy': cmd[1], 'vyaw': cmd[2]},
            f'[BOOSTER_MUJOCO] Move(vx={cmd[0]:.3f}, vy={cmd[1]:.3f}, vyaw={cmd[2]:.3f}){note}',
            log=self._should_log_move(cmd, note),
        )

    def rotate_head(self, pitch_rad: float, yaw_rad: float) -> str:
        ylo, yhi = self._head_limits['yaw']
        plo, phi = self._head_limits['pitch']
        yaw = min(max(float(yaw_rad), ylo), yhi)
        pitch = min(max(float(pitch_rad), plo), phi)
        with self._lock:
            self._head_target = (yaw, pitch)
        return self._emit(
            'RotateHead', {'pitch': pitch, 'yaw': yaw},
            f'[BOOSTER_MUJOCO] RotateHead(pitch={pitch:.3f}, yaw={yaw:.3f})',
        )

    def rotate_head_to_point(self, frame_id: str, x: float, y: float, z: float) -> str:
        # A point in the base frame; the head's offset from the base is ignored.
        yaw = math.atan2(float(y), float(x))
        pitch = math.atan2(-float(z), math.hypot(float(x), float(y)))  # positive pitch looks down
        self.rotate_head(pitch, yaw)
        return self._emit(
            'RotateHead', {'frame_id': frame_id, 'x': x, 'y': y, 'z': z},
            f'[BOOSTER_MUJOCO] RotateHead(point_frame={frame_id}, x={x:.3f}, y={y:.3f}, z={z:.3f})',
        )

    def visual_kick(self, kick_type: str, foot: str, direction_rad: float, ball_speed_m_s: float) -> str:
        with self._lock:
            self._kick_requests += 1
        return self._emit(
            'VisualKick',
            {'kick_type': kick_type, 'foot': foot, 'direction_rad': direction_rad, 'ball_speed_m_s': ball_speed_m_s},
            f'[BOOSTER_MUJOCO] VisualKick(type={kick_type}, foot={foot}, dir={direction_rad:.3f}rad, '
            f'speed={ball_speed_m_s:.2f}m/s): not simulated',
        )

    def stop_visual_kick(self) -> str:
        return self._emit('StopVisualKick', {'start': False}, '[BOOSTER_MUJOCO] VisualKick(start=False)')

    def get_up(self) -> str:
        with self._lock:
            was_fallen = self._fallen
            if was_fallen:
                self._reset_standing()
            self._mode = RobotMode.kPrepare
            self._command = (0.0, 0.0, 0.0)
        note = 'reset to standing' if was_fallen else 'already up'
        return self._emit('GetUp', {}, f'[BOOSTER_MUJOCO] GetUp(): {note}')

    def _reset_standing(self) -> None:
        """Standing default pose at the current x, y and yaw."""
        np, kw = self._np, self._kw
        x, y, yaw = float(self.data.qpos[0]), float(self.data.qpos[1]), self._yaw()
        kw.reset_robot(self.model, self.data)
        self.data.qpos[0:2] = (x, y)
        self.data.qpos[3:7] = np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)], dtype=np.float32)
        self._mujoco.mj_forward(self.model, self.data)
        self.policy.reset()
        self._fallen = False

    def change_mode(self, mode_name: str) -> str:
        try:
            new_mode = RobotMode[str(mode_name)]
        except KeyError:
            return self._emit('ChangeMode', {'mode': mode_name},
                              f'[BOOSTER_MUJOCO] ChangeMode(mode={mode_name}) returned error code -1 (unknown mode)')
        with self._lock:
            old = self._mode
            if self._fallen and new_mode != RobotMode.kDamping:
                return self._emit('ChangeMode', {'mode': mode_name},
                                  f'[BOOSTER_MUJOCO] ChangeMode(mode={mode_name}) returned error code -1 (fallen; GetUp first)')
            if old == RobotMode.kDamping and new_mode != RobotMode.kDamping:
                self.policy.reset()  # history from damping is not one the policy has seen
            if new_mode not in (RobotMode.kWalking, RobotMode.kSoccer):
                self._command = (0.0, 0.0, 0.0)
            self._mode = new_mode
        return self._emit('ChangeMode', {'mode': mode_name}, f'[BOOSTER_MUJOCO] ChangeMode(mode={mode_name})')

    def get_mode(self) -> Optional[RobotMode]:
        with self._lock:
            return self._mode

    # ------------------------------------------------------------ ROS output
    def _make_publishers(self, topics: dict[str, str]) -> None:
        """topics: 'odom', 'imu', 'joints', 'tf' -> topic name (default: Booster's rt/ names)."""
        from geometry_msgs.msg import TransformStamped
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import Imu, JointState
        from tf2_msgs.msg import TFMessage

        from .sdk_protocol import TOPIC_ROS_IMU, TOPIC_ROS_JOINT_STATES, TOPIC_ROS_ODOM, TOPIC_TF

        names = {'odom': TOPIC_ROS_ODOM, 'imu': TOPIC_ROS_IMU, 'joints': TOPIC_ROS_JOINT_STATES, 'tf': TOPIC_TF}
        names.update({k: v for k, v in topics.items() if v and k in names})
        node = self._ros_node
        self._transform_type = TransformStamped
        self._msg_types = {'odom': Odometry, 'imu': Imu, 'joints': JointState, 'tf': TFMessage}
        self._pubs = {key: node.create_publisher(self._msg_types[key], names[key], 10) for key in names}

    def _publish(self) -> None:
        if not self._pubs:
            return
        np, kw, kc = self._np, self._kw, self._kc
        with self._lock:
            qpos = self.data.qpos.copy()
            qvel = self.data.qvel.copy()
            ctrl = self.data.ctrl.copy()
        stamp = self._ros_node.get_clock().now().to_msg()
        w, x, y, z = (float(v) for v in qpos[3:7])

        odom = self._msg_types['odom']()
        odom.header.stamp = stamp
        odom.header.frame_id = 'odom'
        odom.child_frame_id = TRUNK_FRAME
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = (float(v) for v in qpos[0:3])
        odom.pose.pose.orientation.w, odom.pose.pose.orientation.x = w, x
        odom.pose.pose.orientation.y, odom.pose.pose.orientation.z = y, z
        # Free joint: qvel[0:3] world-frame linear, qvel[3:6] body-frame angular velocity.
        rot = np.zeros(9)
        self._mujoco.mju_quat2Mat(rot, qpos[3:7].astype(np.float64))
        v_body = rot.reshape(3, 3).T @ qvel[0:3]
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = (float(v) for v in v_body)
        odom.twist.twist.angular.x, odom.twist.twist.angular.y, odom.twist.twist.angular.z = (float(v) for v in qvel[3:6])
        self._pubs['odom'].publish(odom)

        imu = self._msg_types['imu']()
        imu.header.stamp = stamp
        imu.header.frame_id = TRUNK_FRAME
        imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z = w, x, y, z
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (float(v) for v in qvel[3:6])
        # Specific force of a body at rest (gravity only); accelerations are left out.
        g_body = kw.projected_gravity(qpos[3:7].astype(np.float32)) * -9.81
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = (float(v) for v in g_body)
        self._pubs['imu'].publish(imu)

        js = self._msg_types['joints']()
        js.header.stamp = stamp
        js.name = list(kc.JOINTS)
        js.position = [float(v) for v in qpos[7:kw.NQ]]
        js.velocity = [float(v) for v in qvel[6:kw.NV]]
        js.effort = [float(v) for v in ctrl]
        self._pubs['joints'].publish(js)

        cam = self.camera_pose_in_trunk()
        if cam is not None:
            (px, py, pz), (qw, qx, qy, qz) = cam
            tf = self._transform_type()
            tf.header.stamp = stamp
            tf.header.frame_id = TRUNK_FRAME
            tf.child_frame_id = CAMERA_FRAME
            tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z = px, py, pz
            tf.transform.rotation.w, tf.transform.rotation.x = qw, qx
            tf.transform.rotation.y, tf.transform.rotation.z = qy, qz
            self._pubs['tf'].publish(self._msg_types['tf'](transforms=[tf]))
