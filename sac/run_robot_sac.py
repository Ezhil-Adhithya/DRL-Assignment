import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from stable_baselines3 import SAC
import gym
from gym import spaces


class GridEnv(gym.Env):
    def __init__(self, size=7, max_steps=100, seed=None):
        super().__init__()
        self.size = size
        self.max_steps = max_steps
        self.steps = 0
        self.rng = np.random.default_rng(seed)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        high = np.array([size-1, size-1, size-1, size-1], dtype=np.float32)
        self.observation_space = spaces.Box(low=np.zeros(4), high=high, dtype=np.float32)

        self.goal_pos = (size - 1, size - 1)
        self.grid = np.zeros((self.size, self.size), dtype=int)
        self.grid[self.goal_pos] = 2

        self.obstacles = [(2, 3), (3, 3), (4, 2)]
        for r, c in self.obstacles:
            self.grid[r, c] = 1

    def _obs(self):
        r, c = self.state
        gr, gc = self.goal_pos
        return np.array([r, c, gr, gc], dtype=np.float32)

    def reset(self):
        free_cells = [(r, c) for r in range(self.size) for c in range(self.size)
                      if (r, c) != self.goal_pos and (r, c) not in self.obstacles]
        self.state = free_cells[self.rng.integers(len(free_cells))]
        self.start_pos = self.state
        self.steps = 0

        r, c = self.state
        gr, gc = self.goal_pos
        self.prev_dist = abs(r - gr) + abs(c - gc)
        return self._obs()

    def step(self, action):
        r, c = self.state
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

        self._move_obstacles()

        cell = self.grid[r, c]
        done = False
        reward = -1.0
        if cell == 1:
            reward = -20.0
            done = True
        elif cell == 2:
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

        return self._obs(), float(reward), done, {}

    def _move_obstacles(self):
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


cmap = mcolors.ListedColormap(['white', 'black', 'green', 'red'])
bounds = [0, 0.5, 1.5, 2.5, 3.5]
norm = mcolors.BoundaryNorm(bounds, cmap.N)


def draw_grid(grid, robot=None, trail=None, pause=0.25, start=None):
    temp_grid = grid.copy()
    if start is not None:
        temp_grid[start] = 3  # Start = red

    plt.imshow(temp_grid, cmap=cmap, norm=norm)
    plt.grid(which='major', linestyle='-', linewidth=1, color='gray')
    plt.xticks(np.arange(-0.5, grid.shape[1], 1))
    plt.yticks(np.arange(-0.5, grid.shape[0], 1))
    plt.gca().set_xticklabels([])
    plt.gca().set_yticklabels([])

    if trail and len(trail) > 1:
        rows, cols = zip(*trail)
        plt.plot(cols, rows, marker='o', linewidth=2, markersize=6, color='blue')

    if robot is not None:
        r, c = robot
        plt.plot(c, r, 'o', markersize=12, color='black')  # Robot is thick black dot

    plt.pause(pause)
    plt.clf()


if __name__ == "__main__":
    env = GridEnv(size=7, max_steps=100)
    model = SAC.load("sac_grid_robot_dynamic")

    obs = env.reset()
    done = False
    path = [env.start_pos]

    plt.figure(figsize=(6, 6))
    while not done:
        draw_grid(env.grid, robot=env.state, trail=path, pause=0.3, start=env.start_pos)
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, _ = env.step(action)
        path.append(env.state)

    draw_grid(env.grid, robot=env.state, trail=path, pause=1.0, start=env.start_pos)
    plt.close()
    print("✅ Episode finished. Final state:", env.state, "Total steps:", len(path)-1)
