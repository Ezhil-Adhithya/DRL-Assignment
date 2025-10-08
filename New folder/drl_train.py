import numpy as np
import gymnasium as gym
from gymnasium import spaces
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.vec_env import DummyVecEnv


class GridEnv(gym.Env):
    def __init__(self, size=30, max_steps=500, continuous=False, seed=None):
        super().__init__()
        self.size = size
        self.max_steps = max_steps
        self.steps = 0
        self.continuous = continuous
        self.rng = np.random.default_rng(seed)

        if continuous:
            self.action_space = spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        else:
            self.action_space = spaces.Discrete(4)  # Up, Down, Left, Right

        high = np.array([size - 1] * 4, dtype=np.float32)
        self.observation_space = spaces.Box(low=np.zeros(4), high=high, dtype=np.float32)

        self.goal_pos = (size - 1, size - 1)
        # Added multiple obstacles
        self.obstacles = [
            (10, 15), (12, 18), (15, 15), (20, 10), (22, 8),
            (25, 20), (18, 22), (14, 25), (5,  5), (7,  8)
        ]
        self.grid = np.zeros((self.size, self.size), dtype=int)
        self.grid[self.goal_pos] = 2
        for r, c in self.obstacles:
            self.grid[r, c] = 1

    def _obs(self):
        r, c = self.state
        gr, gc = self.goal_pos
        return np.array([r, c, gr, gc], dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.steps = 0

        free_cells = [(r, c) for r in range(self.size) for c in range(self.size)
                      if (r, c) != self.goal_pos and (r, c) not in self.obstacles]
        self.state = self.rng.choice(free_cells)
        self.start_pos = self.state

        r, c = self.state
        gr, gc = self.goal_pos
        self.prev_dist = abs(r - gr) + abs(c - gc)
        return self._obs(), {}

    def step(self, action):
        r, c = self.state

        if self.continuous:
            if abs(action[0]) > abs(action[1]):
                dr, dc = (int(np.sign(action[0])), 0)
            else:
                dr, dc = (0, int(np.sign(action[1])))
        else:
            if action == 0:
                dr, dc = (-1, 0)
            elif action == 1:
                dr, dc = (1, 0)
            elif action == 2:
                dr, dc = (0, -1)
            elif action == 3:
                dr, dc = (0, 1)
            else:
                dr, dc = (0, 0)

        r = int(np.clip(r + dr, 0, self.size - 1))
        c = int(np.clip(c + dc, 0, self.size - 1))
        self.state = (r, c)
        self.steps += 1

        cell = self.grid[r, c]
        done = False
        reward = -1.0
        if cell == 1:  # Obstacle
            reward = -20.0
            done = True
        elif cell == 2:  # Goal
            reward = 50.0
            done = True
        else:
            gr, gc = self.goal_pos
            dist = abs(r - gr) + abs(c - gc)
            delta = self.prev_dist - dist
            reward += 0.5 * delta
            self.prev_dist = dist

        if self.steps >= self.max_steps:
            done = True

        return self._obs(), reward, done, False, {}


if __name__ == "__main__":
    # PPO training (discrete)
    env_ppo = DummyVecEnv([lambda: GridEnv(size=30, max_steps=500, continuous=False)])
    model_ppo = PPO("MlpPolicy", env_ppo, verbose=1, learning_rate=3e-4, batch_size=256)
    model_ppo.learn(total_timesteps=50000)
    model_ppo.save("ppo_grid_robot_30x30")
    print("✅ PPO training completed and saved.")

    # SAC training (continuous)
    env_sac = DummyVecEnv([lambda: GridEnv(size=30, max_steps=500, continuous=True)])
    model_sac = SAC("MlpPolicy", env_sac, verbose=1, learning_rate=3e-4, batch_size=256)
    model_sac.learn(total_timesteps=50000)
    model_sac.save("sac_grid_robot_30x30")
    print("✅ SAC training completed and saved.")
