python
import os
os.environ["MUJOCO_GL"] = "egl"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import subprocess
import torch
torch.set_num_threads(1)

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import imageio
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

# 1. Tải mô hình 3D robot hình người chính thức của Google DeepMind
REPO_URL = "https://github.com" + "/google-deepmind/mujoco_menagerie.git"

if not os.path.exists("mujoco_menagerie"):
    print("Đang tải mô hình 3D robot hình người...")
    subprocess.run([
        "git", "clone", "--depth", "1",
        REPO_URL
    ], check=True)

ROBOT_XML_PATH = "mujoco_menagerie/unitree_h1/scene.xml"

# Callback lưu đồng bộ cả Best Model lẫn VecNormalize
class SaveBestWithNormCallback(BaseCallback):
    def __init__(self, eval_env, save_path="./best_robot/", eval_freq=12500, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        os.makedirs(save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
            # Đồng bộ thống kê chuẩn hóa từ train_env sang eval_env
            self.eval_env.obs_rms = self.training_env.obs_rms
            rewards = []
            for _ in range(3):
                obs = self.eval_env.reset()
                done = False
                ep_rew = 0.0
                while not done:
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, r, dones, _ = self.eval_env.step(action)
                    ep_rew += r[0]
                    done = dones[0]
                rewards.append(ep_rew)
            mean_reward = np.mean(rewards)
            if self.verbose > 0:
                print(f"Bước {self.num_timesteps} | Điểm trung bình: {mean_reward:.2f} (Tốt nhất: {self.best_mean_reward:.2f})")
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.model.save(os.path.join(self.save_path, "best_model"))
                self.training_env.save(os.path.join(self.save_path, "vec_normalize.pkl"))
        return True

# 2. Môi trường học tăng cường tối ưu dáng đi & tốc độ
class Humanoid3DEnv(gym.Env):
    def __init__(self, xml_path=ROBOT_XML_PATH):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        # Tìm ID hai bàn chân để tính nhịp bước đi
        self.left_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_link")
        self.right_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_link")

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_dim = (self.model.nq - 2) + self.model.nv + self.model.nu + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.max_steps = 1000
        self.current_step = 0
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        self.feet_air_time = np.zeros(2, dtype=np.float32)

    def _get_foot_heights(self):
        if self.left_foot_id >= 0 and self.right_foot_id >= 0:
            lz = self.data.xpos[self.left_foot_id][2]
            rz = self.data.xpos[self.right_foot_id][2]
            return np.array([lz, rz], dtype=np.float32)
        return np.array([0.05, 0.05], dtype=np.float32)

    def _get_obs(self):
        foot_heights = self._get_foot_heights()
        return np.concatenate([
            self.data.qpos[2:],
            self.data.qvel,
            self.prev_action,
            foot_heights
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)

        self.data.qpos[7:] += self.np_random.uniform(-0.04, 0.04, size=self.model.nq - 7)
        mujoco.mj_forward(self.model, self.data)

        self.current_step = 0
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        self.feet_air_time = np.zeros(2, dtype=np.float32)
        return self._get_obs(), {}

    def step(self, action):
        x_before = self.data.qpos[0]

        # Làm mượt lực điều khiển động cơ
        smooth_action = 0.75 * action + 0.25 * self.prev_action
        ctrl_range = self.model.actuator_ctrlrange
        scaled_action = ctrl_range[:, 0] + (smooth_action + 1.0) * 0.5 * (ctrl_range[:, 1] - ctrl_range[:, 0])
        self.data.ctrl[:] = scaled_action

        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
        self.current_step += 1

        dt = self.model.opt.timestep * 5
        real_forward_vel = (self.data.qpos[0] - x_before) / dt

        torso_z = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        side_vel = self.data.qvel[1]
        ang_vel = self.data.qvel[3:6]

        # Tính nhịp nhấc chân luân phiên (chống nhảy lò cò & chống lê chân)
        foot_heights = self._get_foot_heights()
        in_air = foot_heights > 0.075
        single_stance = np.logical_xor(in_air[0], in_air[1]) # Đúng 1 chân nhấc, 1 chân trụ
        self.feet_air_time = np.where(in_air, self.feet_air_time + dt, 0.0)
        air_time_reward = 1.5 * np.sum(np.clip(self.feet_air_time, 0.0, 0.4)) if (single_stance and real_forward_vel > 0.2) else 0.0

        # Độ nghiêng thân & tư thế chuẩn
        tilt = qx**2 + 2.5 * (qy**2)
        joint_deviation = np.sum(np.square(self.data.qpos[7:] - self.model.qpos0[7:]))
        action_rate = np.sum(np.square(action - self.prev_action))

        alive_bonus = 1.5 - 10.0 * tilt
        forward_reward = 4.0 * np.clip(real_forward_vel, -0.2, 2.0)
        side_penalty = 1.2 * abs(side_vel)
        ang_vel_penalty = 0.05 * np.sum(np.square(ang_vel))
        pose_penalty = 0.06 * joint_deviation
        smooth_penalty = 0.015 * action_rate
        ctrl_penalty = 0.002 * np.sum(np.square(action))

        reward = (
            alive_bonus + forward_reward + air_time_reward
            - side_penalty - ang_vel_penalty
            - pose_penalty - smooth_penalty - ctrl_penalty
        )

        self.prev_action = action.copy()
        terminated = bool(torso_z < 0.82 or tilt > 0.22)
        truncated = bool(self.current_step >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, {}

if __name__ == "__main__":
    raw_train_env = make_vec_env(Humanoid3DEnv, n_envs=4, vec_env_cls=SubprocVecEnv)
    train_env = VecNormalize(raw_train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    raw_eval_env = make_vec_env(Humanoid3DEnv, n_envs=1)
    eval_env = VecNormalize(raw_eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    save_callback = SaveBestWithNormCallback(eval_env, save_path="./best_robot/", eval_freq=12500)

    # Mạng nơ-ron [256, 128] tối ưu tốc độ trên CPU mà vẫn cực kỳ thông minh
    policy_kwargs = dict(net_arch=dict(pi=[256, 128], vf=[256, 128]))
    model = PPO(
        "MlpPolicy",
        train_env,
        policy_kwargs=policy_kwargs,
        device="cpu",
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=512,
        n_epochs=8,
        ent_coef=0.005
    )

    print("Bắt đầu huấn luyện robot bản Ultimate (1.2 triệu bước tốc độ cao)...")
    model.learn(total_timesteps=1200000, callback=save_callback)

    # Dự phòng nếu chưa kịp lưu trong callback
    if not os.path.exists("./best_robot/best_model.zip"):
        model.save("./best_robot/best_model")
        train_env.save("./best_robot/vec_normalize.pkl")

    # 3. Quay video thành quả
    print("Đang quay video thành quả...")
    best_model = PPO.load("./best_robot/best_model")
    raw_test_env = make_vec_env(Humanoid3DEnv, n_envs=1)
    test_env = VecNormalize.load("./best_robot/vec_normalize.pkl", raw_test_env)
    test_env.training = False
    test_env.norm_reward = False

    base_env = raw_test_env.envs[0].unwrapped
    renderer = mujoco.Renderer(base_env.model, height=480, width=640)
    camera = mujoco.MjvCamera()
    camera.distance = 2.8
    camera.azimuth = 135
    camera.elevation = -20

    frames = []
    fps = 30
    obs = test_env.reset()

    for _ in range(10 * fps):
        action, _ = best_model.predict(obs, deterministic=True)
        obs, reward, dones, infos = test_env.step(action)

        camera.lookat[:] = base_env.data.qpos[:3]
        renderer.update_scene(base_env.data, camera=camera)
        frames.append(renderer.render())

    renderer.close()
    imageio.mimsave("robot_walk.mp4", frames, fps=fps)
    print("Hoàn tất! Đã lưu video robot_walk.mp4 (10 giây)")
Use code with caution.
