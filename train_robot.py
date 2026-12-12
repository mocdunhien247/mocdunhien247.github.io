python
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

# 2. Thiết lập môi trường học tăng cường nâng cao
class Humanoid3DEnv(gym.Env):
    def __init__(self, xml_path=ROBOT_XML_PATH):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)
        # Bỏ tọa độ x, y tuyệt đối để robot học tổng quát ở mọi vị trí, giữ lại độ cao z và góc nghiêng
        obs_dim = (self.model.nq - 2) + self.model.nv + self.model.nu
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)
        
        self.max_steps = 1000
        self.current_step = 0
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)

    def _get_obs(self):
        return np.concatenate([
            self.data.qpos[2:],   # Độ cao z, góc nghiêng và góc các khớp
            self.data.qvel,       # Vận tốc tịnh tiến, vận tốc góc và vận tốc khớp
            self.prev_action      # Hành động bước trước để chuyển động mượt không giật
        ]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        
        # Thêm nhiễu nhỏ ngẫu nhiên lúc bắt đầu để robot học giữ thăng bằng thực tế hơn
        self.data.qpos[7:] += self.np_random.uniform(-0.03, 0.03, size=self.model.nq - 7)
        mujoco.mj_forward(self.model, self.data)
        
        self.current_step = 0
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        return self._get_obs(), {}

    def step(self, action):
        x_before = self.data.qpos[0]
        
        # Làm mượt lực điều khiển động cơ (tránh rung lắc khớp)
        smooth_action = 0.7 * action + 0.3 * self.prev_action
        ctrl_range = self.model.actuator_ctrlrange
        scaled_action = ctrl_range[:, 0] + (smooth_action + 1.0) * 0.5 * (ctrl_range[:, 1] - ctrl_range[:, 0])
        self.data.ctrl[:] = scaled_action

        for _ in range(5):
            mujoco.mj_step(self.model, self.data)
        self.current_step += 1

        x_after = self.data.qpos[0]
        dt = self.model.opt.timestep * 5
        real_forward_vel = (x_after - x_before) / dt

        torso_z = self.data.qpos[2]
        qw, qx, qy, qz = self.data.qpos[3:7]
        side_vel = self.data.qvel[1]
        ang_vel = self.data.qvel[3:6]

        # Độ nghiêng thân & sai lệch tư thế chuẩn
        tilt = qx**2 + 2.0 * (qy**2)
        joint_deviation = np.sum(np.square(self.data.qpos[7:] - self.model.qpos0[7:]))
        action_rate = np.sum(np.square(action - self.prev_action))

        # Hàm thưởng chuẩn kỹ thuật điều khiển robot
        alive_bonus = 1.5 - 8.0 * tilt
        forward_reward = 3.5 * np.clip(real_forward_vel, -0.3, 1.8)
        side_penalty = 1.0 * abs(side_vel)
        ang_vel_penalty = 0.05 * np.sum(np.square(ang_vel))
        pose_penalty = 0.06 * joint_deviation
        smooth_penalty = 0.02 * action_rate
        ctrl_penalty = 0.003 * np.sum(np.square(action))

        reward = (
            alive_bonus + forward_reward 
            - side_penalty - ang_vel_penalty 
            - pose_penalty - smooth_penalty - ctrl_penalty
        )

        self.prev_action = action.copy()
        terminated = bool(torso_z < 0.82 or tilt > 0.25)
        truncated = bool(self.current_step >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, {}

if __name__ == "__main__":
    # Tạo môi trường huấn luyện & đánh giá có chuẩn hóa dữ liệu VecNormalize
    raw_train_env = make_vec_env(Humanoid3DEnv, n_envs=4, vec_env_cls=SubprocVecEnv)
    train_env = VecNormalize(raw_train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    raw_eval_env = make_vec_env(Humanoid3DEnv, n_envs=1)
    eval_env = VecNormalize(raw_eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./best_robot/",
        log_path="./logs/",
        eval_freq=15000,
        deterministic=True,
        render=False
    )

    # Nâng cấp bộ não mạng nơ-ron lên 256x256
    policy_kwargs = dict(net_arch=dict(pi=[256, 256], vf=[256, 256]))
    model = PPO(
        "MlpPolicy",
        train_env,
        policy_kwargs=policy_kwargs,
        device="cpu",
        verbose=1,
        learning_rate=2.5e-4,
        n_steps=2048,
        batch_size=256,
        ent_coef=0.005
    )

    print("Bắt đầu huấn luyện robot bản nâng cấp Pro (1.8 triệu bước)...")
    model.learn(total_timesteps=1800000, callback=eval_callback)
    train_env.save("./best_robot/vec_normalize.pkl")

    # 3. Quay video thành quả (đồng bộ thông số chuẩn hóa từ tập train)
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

    for _ in range(10 * fps): # Quay video dài 10 giây
        action, _ = best_model.predict(obs, deterministic=True)
        obs, reward, dones, infos = test_env.step(action)

        camera.lookat[:] = base_env.data.qpos[:3]
        renderer.update_scene(base_env.data, camera=camera)
        frames.append(renderer.render())

    renderer.close()
    imageio.mimsave("robot_walk.mp4", frames, fps=fps)
    print("Hoàn tất! Đã lưu video robot_walk.mp4 (10 giây)")
Use code with caution.
