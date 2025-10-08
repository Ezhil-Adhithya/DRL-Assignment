import gym
from gym import spaces
import numpy as np
from stable_baselines3 import SAC
from stable_baselines3.common.vec_env import DummyVecEnv


# ==========================
# Custom Grid Environment (Continuous actions for SAC)
# ==========================
class GridEnv(gym.Env):
    def __init__(self, size=7, max_steps=100, seed=None):
        super().__init__()
        self.size = size
        self.max_steps = max_steps
        self.steps = 0
        self.rng = np.random.default_rng(seed)

        # Continuous actions: dx, dy ∈ [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        # Observation: agent row, col, goal row, goal col + obstacle positions
        high = np.array([size - 1, size - 1, size - 1, size - 1], dtype=np.float32)
        self.observation_space = spaces.Box(low=np.zeros(4), high=high, dtype=np.float32)

        # Fixed goal and obstacles
        self.goal_pos = (size - 1, size - 1)
        self.obstacles = [(2, 3), (3, 3), (4, 2)]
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
        self.start_pos = self.rng.choice(free_cells)
        self.state = self.start_pos

        r, c = self.state
        gr, gc = self.goal_pos
        self.prev_dist = abs(r - gr) + abs(c - gc)

        return self._obs(), {}

    def step(self, action):
        r, c = self.state

        # Map continuous action to UP/DOWN/LEFT/RIGHT (no diagonals)
        if abs(action[0]) > abs(action[1]):
            dr, dc = (np.sign(action[0]), 0)
        else:
            dr, dc = (0, np.sign(action[1]))

        r += int(dr)
        c += int(dc)

        r = int(np.clip(r, 0, self.size - 1))
        c = int(np.clip(c, 0, self.size - 1))
        self.state = (r, c)
        self.steps += 1

        # Move obstacles randomly
        self._move_obstacles()

        # Rewards
        cell = self.grid[r, c]
        done, reward = False, -1.0
        if cell == 1:  # Obstacle
            reward = -20.0
            done = True
        elif cell == 2:  # Goal
            reward = +50.0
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

    def _move_obstacles(self):
        """Move obstacles randomly in the grid (avoiding goal and start)."""
        new_positions = []
        for (r, c) in self.obstacles:
            self.grid[r, c] = 0
            moves = [(1, 0), (-1, 0), (0, 1), (0, -1)]
            dr, dc = moves[self.rng.integers(len(moves))]
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.size and 0 <= nc < self.size and (nr, nc) != self.goal_pos:
                new_positions.append((nr, nc))
            else:
                new_positions.append((r, c))
        self.obstacles = new_positions
        for r, c in self.obstacles:
            self.grid[r, c] = 1


# ==========================
# Training SAC
# ==========================
if __name__ == "__main__":
    def make_env():
        return GridEnv(size=7, max_steps=100)

    env = DummyVecEnv([make_env for _ in range(4)])

    model = SAC("MlpPolicy", env, verbose=1, learning_rate=3e-4, batch_size=256, buffer_size=100000)
    model.learn(total_timesteps=300000)
    model.save("sac_grid_robot_dynamic")

    print("✅ Training complete. Model saved as 'sac_grid_robot_dynamic.zip'")
