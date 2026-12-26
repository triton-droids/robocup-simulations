"""Train the Booster K1 to kick a ball in CPU MuJoCo with PPO.

    pip install mujoco gymnasium stable-baselines3
    python k1_kick.py train stand
    python k1_kick.py play stand     # macOS: use mjpython for play
    python k1_kick.py train kick     # starts from the standing policy
    python k1_kick.py play kick
"""

import os
import re
import sys
import time

import gymnasium as gym
import mujoco
import mujoco.viewer
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

# CHANGE THIS to the module path of your config file.
from robocup_rl.robots.booster_k1 import JOINT_GROUPS, pd_gains
from robocup_rl.paths import ROBOTS_DIR

XML = str(ROBOTS_DIR / "booster_k1" / "booster_k1_actuated.xml")
DECIMATION = 4            # 200 Hz physics, 50 Hz control
EPISODE_STEPS = 250       # 5 s
ACTION_SCALE = 0.5        # rad of target offset per unit action
BALL_R, BALL_MASS = 0.07, 0.2   # about a size 1 ball; match your league's rules
DEFAULT_POSE = {"left_shoulder_roll_joint": -1.3, "right_shoulder_roll_joint": 1.3}


def build_model():
    spec = mujoco.MjSpec.from_file(XML)
    if not any(g.type == mujoco.mjtGeom.mjGEOM_PLANE for g in spec.geoms):
        spec.worldbody.add_geom(type=mujoco.mjtGeom.mjGEOM_PLANE, size=[10, 10, 0.1])
    ball = spec.worldbody.add_body(name="ball", pos=[0.3, 0, BALL_R])
    ball.add_freejoint(name="ball_joint")
    ball.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_MASS,
                  condim=6, priority=1, friction=[0.6, 0.005, 0.002], rgba=[1, 0.5, 0, 1])
    model = spec.compile()
    model.opt.timestep = 0.005
    return model


class K1KickEnv(gym.Env):
    def __init__(self, stage="kick"):
        self.stage = stage
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        m = self.model

        # Apply the same PD gains, armature and effort limits as the ProtoMotions config.
        self.qadr, self.vadr = [], []
        for a in range(m.nu):
            j = m.actuator_trnid[a, 0]
            name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
            arm, freq, zeta, effort, _ = next(
                v for p, v in JOINT_GROUPS.items() if re.fullmatch(p, name))
            kp, kd = pd_gains(arm, freq, zeta)
            m.dof_armature[m.jnt_dofadr[j]] = arm
            m.actuator_gear[a] = [1, 0, 0, 0, 0, 0]
            m.actuator_gaintype[a] = mujoco.mjtGain.mjGAIN_FIXED
            m.actuator_biastype[a] = mujoco.mjtBias.mjBIAS_AFFINE
            m.actuator_gainprm[a, :3] = [kp, 0, 0]
            m.actuator_biasprm[a, :3] = [0, -kp, -kd]
            m.actuator_ctrllimited[a] = 0
            m.actuator_forcelimited[a] = 1
            m.actuator_forcerange[a] = [-effort, effort]
            self.qadr.append(m.jnt_qposadr[j])
            self.vadr.append(m.jnt_dofadr[j])
        mujoco.mj_setConst(m, self.data)

        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0])
                 for a in range(m.nu)]
        self.default = np.array([DEFAULT_POSE.get(n, 0.0) for n in names])
        self.arms = np.array([i for i, n in enumerate(names)
                              if re.search("shoulder|elbow|head", n)])
        body = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        self.trunk = body("trunk")
        self.feet = [body("left_ankle_roll_link"), body("right_ankle_roll_link")]
        self.ball = body("ball")
        ball_j = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "ball_joint")
        self.bq, self.bv = m.jnt_qposadr[ball_j], m.jnt_dofadr[ball_j]
        root_j = m.body_jntadr[self.trunk]
        self.rq, self.rv = m.jnt_qposadr[root_j], m.jnt_dofadr[root_j]

        self.action_space = gym.spaces.Box(-1.0, 1.0, (m.nu,), np.float32)
        obs, _ = self.reset(seed=0)
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, obs.shape, np.float32)

    def _obs(self):
        d = self.data
        R = d.xmat[self.trunk].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        c, s = np.cos(yaw), np.sin(yaw)
        H = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])   # world -> heading frame
        ball_pos = H @ (d.xpos[self.ball] - d.xpos[self.trunk])
        ball_vel = H @ d.qvel[self.bv:self.bv + 3]
        direction = H @ np.array([1.0, 0.0, 0.0])            # kick direction: world +x
        kicked = float(self.kicked)
        if self.stage == "stand":
            # Noise in the ball inputs: the policy learns to ignore them for now, and the
            # normalizer doesn't see constants that would blow up in the kick stage.
            rng = self.np_random
            ball_pos = rng.uniform([0.0, -0.3, -0.6], [1.0, 0.3, -0.3])
            ball_vel = rng.uniform(-1.0, 2.0, 3)
            angle = rng.uniform(-0.3, 0.3)
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            kicked = float(rng.random() < 0.5)
        return np.concatenate([
            -R[2],                                          # gravity in trunk frame
            d.qvel[self.rv + 3:self.rv + 6],                # trunk angular velocity
            R.T @ d.qvel[self.rv:self.rv + 3],              # trunk linear velocity
            d.qpos[self.qadr] - self.default,
            0.1 * d.qvel[self.vadr],
            self.last_action,
            ball_pos,
            ball_vel,
            direction,
            [kicked],
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        d, rng = self.data, self.np_random
        mujoco.mj_resetData(self.model, d)
        d.qpos[self.rq:self.rq + 7] = [0, 0, 0.552, 1, 0, 0, 0]
        d.qpos[self.qadr] = self.default + rng.uniform(-0.03, 0.03, self.model.nu)
        d.qpos[self.bq:self.bq + 7] = [rng.uniform(0.2, 0.35), rng.uniform(-0.15, 0.15),
                                       BALL_R, 1, 0, 0, 0]
        if self.stage == "stand":
            d.qpos[self.bq] = 3.0                            # ball out of reach
        mujoco.mj_forward(self.model, d)
        self.last_action = np.zeros(self.model.nu)
        self.kicked = False
        self.steps = 0
        self.peak = 0.0
        self.prev_dist = min(np.linalg.norm(d.xpos[f] - d.xpos[self.ball]) for f in self.feet)
        return self._obs(), {}

    def step(self, action):
        d = self.data
        action = np.clip(action, -1, 1)
        d.ctrl[:] = self.default + ACTION_SCALE * action
        if self.steps % 100 == 99:                           # random shove every 2 s
            d.qvel[self.rv:self.rv + 2] += self.np_random.uniform(-0.3, 0.3, 2)
        for _ in range(DECIMATION):
            mujoco.mj_step(self.model, d)
        mujoco.mj_forward(self.model, d)
        self.steps += 1

        ball_vx = d.qvel[self.bv]
        dist = min(np.linalg.norm(d.xpos[f] - d.xpos[self.ball]) for f in self.feet)
        self.kicked = self.kicked or ball_vx > 0.3
        up = d.xmat[self.trunk][8]
        fell = d.xpos[self.trunk][2] < 0.38 or up < 0.6

        reward = (
            0.5                                                     # stay alive
            + 0.5 * up
            + (1.0 if self.kicked else np.exp(-dist / 0.2))         # reach the ball
            + 3.0 * np.clip(ball_vx, 0.0, 3.0)                      # send it forward
            - 0.5 * abs(d.qvel[self.bv + 1])                        # not sideways
            - 0.05 * np.sum((action - self.last_action) ** 2)       # smooth actions
            - 0.02 * np.sum(action ** 2)                            # stay near default
            - 0.3 * np.linalg.norm(d.qvel[self.rv:self.rv + 2])     # don't run with it
            - (20.0 if fell else 0.0)
        )
        if self.stage == "stand":
            reward = (0.5 + 0.5 * up
                      - 0.05 * np.sum((action - self.last_action) ** 2)
                      - 0.02 * np.sum(action ** 2)
                      - 0.3 * np.linalg.norm(d.qvel[self.rv:self.rv + 2])
                      - (20.0 if fell else 0.0))
        self.last_action = action.copy()
        if self.stage == "kick":
            speed = np.clip(ball_vx, 0.0, 3.0)
            reward += 20.0 * max(speed - self.peak, 0.0)   # bonus for a harder strike
            self.peak = max(self.peak, speed)
            if not self.kicked:
                reward += 5.0 * (self.prev_dist - dist)    # moving a foot closer
            self.prev_dist = dist
        arm_off = d.qpos[self.qadr][self.arms] - self.default[self.arms]
        arm_vel = d.qvel[self.vadr][self.arms]
        reward -= min(0.1 * np.sum(arm_off ** 2) + 0.001 * np.sum(arm_vel ** 2), 0.4)
        return self._obs(), float(reward), bool(fell), self.steps >= EPISODE_STEPS, {}


def train(stage):
    venv = make_vec_env(K1KickEnv, n_envs=os.cpu_count(), env_kwargs={"stage": stage},
                        vec_env_cls=SubprocVecEnv)
    if stage == "stand":
        env = VecNormalize(venv)
        model = PPO("MlpPolicy", env, n_steps=512, batch_size=2048, n_epochs=5,
                    learning_rate=3e-4, gamma=0.99, ent_coef=0.0, verbose=1, device="cpu",
                    policy_kwargs=dict(net_arch=[256, 256, 128], log_std_init=-1.5))
    else:
        env = VecNormalize.load("k1_stand_norm.pkl", venv)
        model = PPO.load("k1_stand_policy", env=env, device="cpu",
                         custom_objects={"learning_rate": 1e-4})
        model.policy.log_std.data.fill_(-1.2)        # restore exploration
    total = 4 if stage == "stand" else 20            # in blocks of 5M steps
    for i in range(total):
        model.learn(5_000_000, reset_num_timesteps=(i == 0))
        model.save(f"k1_{stage}_policy")
        env.save(f"k1_{stage}_norm.pkl")


def play(stage):
    env = K1KickEnv(stage)
    norm = VecNormalize.load(f"k1_{stage}_norm.pkl", make_vec_env(K1KickEnv, n_envs=1))
    norm.training = False
    model = PPO.load(f"k1_{stage}_policy", device="cpu")
    obs, _ = env.reset()
    with mujoco.viewer.launch_passive(env.model, env.data) as viewer:
        while viewer.is_running():
            action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
            obs, _, fell, done, _ = env.step(action)
            if fell or done:
                obs, _ = env.reset()
            viewer.sync()
            time.sleep(0.02)

def record(stage, episodes=5):
    import imageio
    env = K1KickEnv(stage)
    norm = VecNormalize.load(f"k1_{stage}_norm.pkl", make_vec_env(K1KickEnv, n_envs=1))
    norm.training = False
    model = PPO.load(f"k1_{stage}_policy", device="cpu")

    cam = mujoco.MjvCamera()
    cam.distance, cam.azimuth, cam.elevation = 2.5, 120, -15
    renderer = mujoco.Renderer(env.model, height=480, width=640)

    with imageio.get_writer(f"k1_{stage}.mp4", fps=50) as video:
        for _ in range(episodes):
            obs, _ = env.reset()
            fell = done = False
            while not (fell or done):
                action, _ = model.predict(norm.normalize_obs(obs), deterministic=True)
                obs, _, fell, done, _ = env.step(action)
                cam.lookat[:] = env.data.xpos[env.trunk]
                renderer.update_scene(env.data, camera=cam)
                video.append_data(renderer.render())
    renderer.close()

if __name__ == "__main__":
    mode, stage = sys.argv[1:3]
    assert mode in ("train", "play", "record") and stage in ("stand", "kick")
    {"train": train, "play": play, "record": record}[mode](stage)