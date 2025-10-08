import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

class MovingObstacleEnv(gym.Env):
    def __init__(self, size=7, max_steps=80, enable_obstacles=True):
        super().__init__()
        self.size = size
        self.max_steps = max_steps
        self.enable_obstacles = enable_obstacles

        self.action_space = spaces.Discrete(4) # up, down, left, right
        obs_dim = 4 + 2 * 3  # agent pos + goal pos + 3 obstacles
        high = np.ones(obs_dim, dtype=np.float32) * (size - 1)
        self.observation_space = spaces.Box(low=np.zeros(obs_dim), high=high, dtype=np.float32)

        self.goal_pos = (self.size - 1, self.size - 1)  # ensure bottom-right in 0-based
        self.start_pos = (0, 0)

    def _obs(self):
        r, c = self.agent_pos
        gr, gc = self.goal_pos
        obs = [r, c, gr, gc]
        for (ox, oy) in self.obstacles:
            obs.extend([ox, oy])
        return np.array(obs, dtype=np.float32)

    def _move_obstacles(self):
        new_positions, new_velocities = [], []
        for (pos, vel) in zip(self.obstacles, self.velocities):
            r, c = pos
            vr, vc = vel
            nr, nc = r + vr, c + vc
            if nr < 0 or nr >= self.size:
                vr *= -1
                nr = r + vr
            if nc < 0 or nc >= self.size:
                vc *= -1
                nc = c + vc
            new_positions.append((nr, nc))
            new_velocities.append((vr, vc))
        self.obstacles = new_positions
        self.velocities = new_velocities

    def random_start_pos(self):
        free_cells = [
            (r, c) for r in range(self.size) for c in range(self.size)
            if (r, c) != self.goal_pos and (r, c) not in self.obstacles
        ]
        return free_cells[np.random.randint(len(free_cells))]

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0
        self.obstacles = [(1, 2), (3, 3), (5, 4)]
        self.velocities = [(1, 0), (-1, 0), (0, 1)]
        self.goal_pos = (self.size - 1, self.size - 1) # always bottom-right
        self.start_pos = self.random_start_pos()
        self.agent_pos = self.start_pos
        self.prev_dist = self._manhattan(self.agent_pos, self.goal_pos)
        return self._obs(), {}

    def _manhattan(self, p1, p2):
        return abs(p1[0] - p2[0]) + abs(p1[1] - p2[1])

    def step(self, action):
        r, c = self.agent_pos
        if action == 0: r -= 1
        elif action == 1: r += 1
        elif action == 2: c -= 1
        elif action == 3: c += 1

        r = int(np.clip(r, 0, self.size - 1))
        c = int(np.clip(c, 0, self.size - 1))
        self.agent_pos = (r, c)

        if self.enable_obstacles:
            self._move_obstacles()

        reward = -0.2  # small step penalty
        done = False

        # --- Goal logic ---
        if self.enable_obstacles and self.agent_pos in self.obstacles:
            reward = -50.0
            done = True
        elif self.agent_pos == self.goal_pos:
            reward = 100.0
            done = True
        else:
            dist = self._manhattan(self.agent_pos, self.goal_pos)
            reward += (self.prev_dist - dist) * 5.0
            self.prev_dist = dist

        self.steps += 1
        if self.steps >= self.max_steps:
            done = True

        return self._obs(), reward, done, False, {}

if __name__ == "__main__":
    env_easy = DummyVecEnv([lambda: MovingObstacleEnv(size=7, max_steps=80, enable_obstacles=False)])
    model = PPO("MlpPolicy", env_easy, verbose=1, learning_rate=3e-4, n_steps=512, batch_size=256)
    model.learn(total_timesteps=500000)

    env_hard = DummyVecEnv([lambda: MovingObstacleEnv(size=7, max_steps=80, enable_obstacles=True)])
    model.set_env(env_hard)
    model.learn(total_timesteps=500000)

    model.save("ppo_moving_obstacles_safe")
    print("✅ Training complete. Model saved as 'ppo_moving_obstacles_safe.zip'")
