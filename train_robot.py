import os
os.environ["MUJOCO_GL"] = "egl"

import subprocess
import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import imageio
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.vec_env import SubprocVecEnv

# 1. Tải mô hình 3D robot hình người chính thức của Google DeepMind
REPO_URL = "https://github.com" + "/google-deepmind/mujoco_menagerie.git"

if not os.path.exists("mujoco_menagerie"):
    print("Đang tải mô hình 3D robot hình người...")
    subprocess.run([
        "git", "clone", "--depth", "1",
        REPO_URL
    ], check=True)

# Dùng mẫu Unitree H1
ROBOT_XML_PATH = "mujoco_menagerie/unitree_h1/scene.xml"

# 2. Thiết lập môi trường học tăng cường
class Humanoid3DEnv(gym.Env):
    def __init__(self, xml_path=ROBOT_XML_PATH):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_dim = self.model.nq + self.model.nv
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        self.max_steps = 1000
        self.current_step = 0

    def _get_obs(self):
        return np.concatenate([self.data.qpos, self.data.qvel]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        mujoco.mj_forward(self.model, self.data)
        self.current_step = 0
        return self._get_obs(), {}

    def step(self, action):
        ctrl_range = self.model.actuator_ctrlrange
        scaled_action = ctrl_range[:, 0] + (action + 1.0) * 0.5 * (ctrl_range[:, 1] - ctrl_range[:, 0])
        self.data.ctrl[:] = scaled_action

        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
        self.current_step += 1

        # Lấy thông số vị trí, góc nghiêng và vận tốc
        torso_z = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        forward_vel = self.data.qvel[0]
        side_vel = self.data.qvel[1]
        ang_vel = self.data.qvel[3:6]

        # Độ nghiêng thân (phạt gấp đôi khi chúi đầu về trước qy)
        tilt = qx**2 + 2.0 * (qy**2)
        joint_deviation = np.sum(np.square(self.data.qpos[7:] - self.model.qpos0[7:]))

        # 1. Giảm điểm đứng im để robot chịu khó bước chân ngay từ đầu
        alive_bonus = 1.5 - 8.0 * tilt
        # 2. Tăng thưởng khi bước tiến tới trước
        forward_reward = 3.0 * np.clip(forward_vel, -0.3, 1.5)
        # 3. Các khoản phạt giúp dáng đi đẹp và tự nhiên
        side_penalty = 0.8 * abs(side_vel)
        ang_vel_penalty = 0.05 * np.sum(np.square(ang_vel))
        pose_penalty = 0.08 * joint_deviation
        ctrl_penalty = 0.005 * np.sum(np.square(action))

        reward = alive_bonus + forward_reward - side_penalty - ang_vel_penalty - pose_penalty - ctrl_penalty

        # Dừng sớm nếu ngã hoặc nghiêng quá 25 độ
        terminated = bool(torso_z < 0.82 or tilt > 0.25)
        truncated = bool(self.current_step >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, {}

if __name__ == "__main__":
    train_env = make_vec_env(Humanoid3DEnv, n_envs=4, vec_env_cls=SubprocVecEnv)
    eval_env = Humanoid3DEnv()

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_robot/",
        log_path="./logs/",
        eval_freq=10000,
        deterministic=True,
        render=False
    )

    model = PPO("MlpPolicy", train_env, device="cpu", verbose=1, learning_rate=3e-4, batch_size=256)
    print("Bắt đầu huấn luyện robot hình người 3D...")
    model.learn(total_timesteps=1500000, callback=eval_callback)

    # 3. Quay video thành quả
    print("Đang quay video thành quả...")
    best_model = PPO.load("./best_robot/best_model")
    test_env = Humanoid3DEnv()

    renderer = mujoco.Renderer(test_env.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.distance = 2.8
    camera.azimuth = 135
    camera.elevation = -20

    frames = []
    fps = 30
    obs, _ = test_env.reset()

    for _ in range(8 * fps):
        action, _ = best_model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, _ = test_env.step(action)

        camera.lookat[:] = test_env.data.qpos[:3]
        renderer.update_scene(test_env.data, camera=camera)
        frames.append(renderer.render())

        if terminated or truncated:
            obs, _ = test_env.reset()

    renderer.close()
    imageio.mimsave("robot_walk.mp4", frames, fps=fps)
    print("Hoàn tất! Đã lưu video robot_walk.mp4")
