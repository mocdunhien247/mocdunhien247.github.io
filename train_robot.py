python
import os
os.environ["MUJOCO_GL"] = "egl"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
import subprocess
import torch
torch.set_num_threads(1)

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np
import imageio
from PIL import Image, ImageDraw
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

# 1. Tải mô hình 3D Unitree H1
REPO_URL = "https://github.com" + "/google-deepmind/mujoco_menagerie.git"
if not os.path.exists("mujoco_menagerie"):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL], check=True)

ROBOT_XML_PATH = "mujoco_menagerie/unitree_h1/scene.xml"
MODEL_DIR = "./best_robot"
MODEL_PATH = os.path.join(MODEL_DIR, "best_model.zip")
NORM_PATH = os.path.join(MODEL_DIR, "vec_normalize.pkl")
TELEMETRY_PATH = "telemetry.json"

class SaveBestWithNormCallback(BaseCallback):
    def __init__(self, eval_env, save_path=MODEL_DIR, eval_freq=15000, verbose=1):
        super().__init__(verbose)
        self.eval_env = eval_env
        self.save_path = save_path
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        os.makedirs(save_path, exist_ok=True)

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq == 0:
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
            mean_reward = float(np.mean(rewards))
            if self.verbose > 0:
                print(f"[Eval] Bước {self.num_timesteps} | Điểm TB: {mean_reward:.2f} (Kỷ lục: {self.best_mean_reward:.2f})")
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                self.model.save(os.path.join(self.save_path, "best_model"))
                self.training_env.save(NORM_PATH)
        return True

# 2. Môi trường vật lý có thử thách xô đẩy bất ngờ (Push Recovery)
class HumanoidEvolutionEnv(gym.Env):
    def __init__(self, xml_path=ROBOT_XML_PATH, enable_push=True):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.enable_push = enable_push

        self.torso_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if self.torso_id < 0:
            self.torso_id = 1

        self.left_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_link")
        self.right_foot_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_link")

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(self.model.nu,), dtype=np.float32)
        obs_dim = (self.model.nq - 2) + self.model.nv + self.model.nu + 2
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        self.max_steps = 1000
        self.current_step = 0
        self.prev_action = np.zeros(self.model.nu, dtype=np.float32)
        self.feet_air_time = np.zeros(2, dtype=np.float32)
        self.push_timer = 0
        self.push_force = np.zeros(3, dtype=np.float64)

    def _get_foot_heights(self):
        if self.left_foot_id >= 0 and self.right_foot_id >= 0:
            return np.array([self.data.xpos[self.left_foot_id][2], self.data.xpos[self.right_foot_id][2]], dtype=np.float32)
        return np.array([0.05, 0.05], dtype=np.float32)

    def _get_obs(self):
        return np.concatenate([
            self.data.qpos[2:],
            self.data.qvel,
            self.prev_action,
            self._get_foot_heights()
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
        self.push_timer = 0
        self.data.xfrc_applied[:] = 0
        return self._get_obs(), {}

    def step(self, action):
        x_before = self.data.qpos[0]

        # Kích hoạt lực xô đẩy ngẫu nhiên mỗi 160 bước để rèn phản xạ giữ thăng bằng
        if self.enable_push and self.current_step > 60 and self.current_step % 160 == 0:
            self.push_timer = 12
            angle = self.np_random.uniform(0, 2 * np.pi)
            magnitude = self.np_random.uniform(45.0, 85.0) # Lực đẩy 45N - 85N
            self.push_force = np.array([magnitude * np.cos(angle), magnitude * np.sin(angle), 0.0])

        if self.push_timer > 0:
            self.data.xfrc_applied[self.torso_id, :3] = self.push_force
            self.push_timer -= 1
        else:
            self.data.xfrc_applied[self.torso_id, :3] = 0.0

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

        # Nhịp bước chân luân phiên
        foot_heights = self._get_foot_heights()
        in_air = foot_heights > 0.075
        single_stance = np.logical_xor(in_air[0], in_air[1])
        self.feet_air_time = np.where(in_air, self.feet_air_time + dt, 0.0)
        air_time_reward = 1.6 * np.sum(np.clip(self.feet_air_time, 0.0, 0.4)) if (single_stance and real_forward_vel > 0.2) else 0.0

        tilt = qx**2 + 2.5 * (qy**2)
        joint_deviation = np.sum(np.square(self.data.qpos[7:] - self.model.qpos0[7:]))
        action_rate = np.sum(np.square(action - self.prev_action))

        alive_bonus = 1.5 - 10.0 * tilt
        forward_reward = 4.2 * np.clip(real_forward_vel, -0.2, 2.2)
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
        terminated = bool(torso_z < 0.80 or tilt > 0.25)
        truncated = bool(self.current_step >= self.max_steps)
        info = {
            "speed": float(real_forward_vel),
            "distance": float(self.data.qpos[0]),
            "pushed": bool(self.push_timer > 0),
            "height": float(torso_z)
        }
        return self._get_obs(), reward, terminated, truncated, info

def render_hud_frame(main_rgb, pip_rgb, gen, step_idx, speed, distance, is_pushed):
    img = Image.fromarray(main_rgb)
    pip = Image.fromarray(pip_rgb).resize((200, 150))

    # Dán màn hình phụ (Side-View) vào góc trên bên phải có viền xanh neon
    draw = ImageDraw.Draw(img)
    draw.rectangle([428, 10, 632, 164], outline=(0, 255, 200), width=2)
    img.paste(pip, (430, 12))
    draw.text((435, 145), "SIDE-VIEW CAM", fill=(0, 255, 200))

    # Bảng thông số HUD góc trên bên trái
    draw.rectangle([10, 10, 255, 115], fill=(10, 15, 25), outline=(0, 200, 255), width=2)
    draw.text((20, 18), f"UNITREE H1 | GEN #{gen}", fill=(0, 255, 200))
    draw.text((20, 38), f"SPEED   : {speed:.2f} m/s", fill=(255, 255, 255))
    draw.text((20, 56), f"DISTANCE: {distance:.2f} m", fill=(255, 255, 255))
    draw.text((20, 74), f"TIME    : {step_idx / 30.0:.1f} s", fill=(200, 200, 200))

    if is_pushed:
        draw.rectangle([10, 122, 255, 148], fill=(200, 30, 30))
        draw.text((22, 128), "ALERT: PUSH DISTURBANCE!", fill=(255, 255, 255))
    else:
        draw.text((20, 92), "STATUS  : BALANCED & ACTIVE", fill=(100, 255, 120))

    return np.array(img)

if __name__ == "__main__":
    # Đọc lịch sử tiến hóa (nếu có) để huấn luyện nối tiếp
    generation = 1
    total_steps_trained = 0
    if os.path.exists(TELEMETRY_PATH):
        try:
            with open(TELEMETRY_PATH, "r", encoding="utf-8") as f:
                old_data = json.load(f)
                generation = old_data.get("generation", 0) + 1
                total_steps_trained = old_data.get("total_steps", 0)
        except Exception:
            pass

    raw_train_env = make_vec_env(HumanoidEvolutionEnv, n_envs=4, vec_env_cls=SubprocVecEnv)
    raw_eval_env = make_vec_env(HumanoidEvolutionEnv, n_envs=1)

    # Kế thừa bộ não từ thế hệ trước nếu đã tồn tại
    if os.path.exists(MODEL_PATH) and os.path.exists(NORM_PATH):
        print(f"Đang nạp ký ức từ Thế hệ #{generation - 1} để tiến hóa tiếp...")
        train_env = VecNormalize.load(NORM_PATH, raw_train_env)
        train_env.training = True
        train_env.norm_reward = True
        model = PPO.load(MODEL_PATH, env=train_env, device="cpu")
    else:
Use code with caution.
print("Khởi tạo Thế hệ #1 hoàn toàn mới...")
train_env = VecNormalize(raw_train_env, norm_obs=True, norm_reward=True, clip_obs=10.0)
policy_kwargs = dict(net_arch=dict(pi=[256, 128], vf=[256, 128]))
model = PPO(
"MlpPolicy", train_env, policy_kwargs=policy_kwargs,
device="cpu", verbose=1, learning_rate=3e-4,
n_steps=2048, batch_size=512, n_epochs=8, ent_coef=0.005
)
eval_env = VecNormalize(raw_eval_env, norm_obs=True, norm_reward=False, clip_obs=10.0, training=False)
save_callback = SaveBestWithNormCallback(eval_env, save_path=MODEL_DIR, eval_freq=15000)
steps_this_run = 1000000
print(f"Bắt đầu huấn luyện Thế hệ #{generation} (+{steps_this_run} bước)...")
model.learn(total_timesteps=steps_this_run, callback=save_callback, reset_num_timesteps=False)
if not os.path.exists(MODEL_PATH):
model.save(os.path.join(MODEL_DIR, "best_model"))
train_env.save(NORM_PATH)
# Quay video Đa góc nhìn + HUD thông số
print("Đang quay video Đa góc nhìn & trích xuất Telemetry...")
best_model = PPO.load(MODEL_PATH)
raw_test_env = make_vec_env(HumanoidEvolutionEnv, n_envs=1)
test_env = VecNormalize.load(NORM_PATH, raw_test_env)
test_env.training = False
test_env.norm_reward = False
base_env = raw_test_env.envs[0].unwrapped
renderer_main = mujoco.Renderer(base_env.model, height=480, width=640)
renderer_pip = mujoco.Renderer(base_env.model, height=240, width=320)
cam_main = mujoco.MjvCamera()
cam_main.distance = 2.7
cam_main.azimuth = 135
cam_main.elevation = -18
cam_pip = mujoco.MjvCamera()
cam_pip.distance = 2.4
cam_pip.azimuth = 90 # Góc nhìn ngang vuông góc để soi sải chân
cam_pip.elevation = -5
frames = []
fps = 30
obs = test_env.reset()
max_speed = 0.0
max_distance = 0.0
for step_idx in range(12 * fps): # Video 12 giây
action, _ = best_model.predict(obs, deterministic=True)
obs, reward, dones, infos = test_env.step(action)
info = infos[0]
spd = info.get("speed", 0.0)
dist = info.get("distance", 0.0)
pushed = info.get("pushed", False)
max_speed = max(max_speed, spd)
max_distance = max(max_distance, dist)
pos = base_env.data.qpos[:3]
cam_main.lookat[:] = pos
cam_pip.lookat[:] = pos
renderer_main.update_scene(base_env.data, camera=cam_main)
renderer_pip.update_scene(base_env.data, camera=cam_pip)
composed = render_hud_frame(
renderer_main.render(), renderer_pip.render(),
generation, step_idx, spd, dist, pushed
)
frames.append(composed)
renderer_main.close()
renderer_pip.close()
imageio.mimsave("robot_walk.mp4", frames, fps=fps)
# Xuất dữ liệu Telemetry lên web
telemetry = {
"generation": generation,
"total_steps": total_steps_trained + steps_this_run,
"max_speed_ms": round(max_speed, 2),
"max_distance_m": round(max_distance, 2),
"best_reward": round(save_callback.best_mean_reward, 2),
"updated_at": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
}
with open(TELEMETRY_PATH, "w", encoding="utf-8") as f:
json.dump(telemetry, f, ensure_ascii=False, indent=2)
print(f"Hoàn tất Thế hệ #{generation}! Dữ liệu đã lưu vào {TELEMETRY_PATH}")
</CreativeWritingPad>

---

### File 2: `.github/workflows/train.yml` (Tự động lưu Ký ức AI, Telemetry & Video lên Web)

File workflow này được nâng cấp để **tự động lưu cả video (`robot_walk.mp4`), chỉ số (`telemetry.json`) và bộ não AI (`best_robot/`)** về kho lưu trữ sau mỗi lần chạy, giúp robot tiến hóa vô hạn qua từng lần bấm:

<CreativeWritingPad title=".github/workflows/train.yml">
```yaml
name: Tu Dong Ren Luyen Robot

on:
  workflow_dispatch:

permissions:
  contents: write

jobs:
  train-and-render:
    runs-on: ubuntu-latest

    steps:
      - name: Tải mã nguồn & ký ức thế hệ trước
        uses: actions/checkout@v4

      - name: Cài đặt Python 3.10
        uses: actions/setup-python@v5
        with:
          python-version: '3.10'
          cache: 'pip'

      - name: Cài đặt thư viện đồ họa không màn hình
        run: |
          sudo apt-get update
          sudo apt-get install -y libgl1-mesa-glx libegl1-mesa libgles2-mesa libosmesa6-dev patchelf

      - name: Cài đặt các gói thư viện Python
        run: |
          pip install --upgrade pip
          pip install gymnasium mujoco numpy pillow imageio imageio-ffmpeg stable-baselines3 torch

      - name: Huấn luyện tiến hóa & Quay video HUD
        run: |
          python train_robot.py

      - name: Tự động cập nhật Video, Telemetry & Bộ não AI lên Web
        run: |
          git config --global user.name "github-actions[bot]"
          git config --global user.email "github-actions[bot]@users.noreply.github.com"
          git add -f robot_walk.mp4 telemetry.json best_robot/
          git commit -m "Tiến hóa Robot lên thế hệ mới nhất" || exit 0
          git push
