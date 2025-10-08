import heapq
import numpy as np
import matplotlib.pyplot as plt
import random
import time

# ==========================
# Grid Environment
# ==========================
class GridEnv:
    def __init__(self, size=9):
        self.size = size
        self.goal_pos = (size - 1, size - 1)  # fixed goal
        self.obstacles = [(1, 2), (2, 2), (3, 1)]  # initial obstacle positions
        self.grid = np.zeros((self.size, self.size), dtype=int)
        self.update_grid()

    def update_grid(self):
        self.grid = np.zeros((self.size, self.size), dtype=int)
        self.grid[self.goal_pos] = 2
        for r, c in self.obstacles:
            self.grid[r, c] = 1

    def move_obstacles(self):
        new_positions = []
        for (r, c) in self.obstacles:
            possible_moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
            random.shuffle(possible_moves)
            new_r, new_c = r, c
            for dr, dc in possible_moves:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.size and 0 <= nc < self.size:
                    if (nr, nc) != self.goal_pos and (nr, nc) not in new_positions:
                        new_r, new_c = nr, nc
                        break
            new_positions.append((new_r, new_c))
        self.obstacles = new_positions
        self.update_grid()

    def neighbors(self, node):
        r, c = node
        moves = [(0, 1), (0, -1), (1, 0), (-1, 0)]
        valid_neighbors = []
        for dr, dc in moves:
            nr, nc = r + dr, c + dc
            if 0 <= nr < self.size and 0 <= nc < self.size and self.grid[nr, nc] != 1:
                valid_neighbors.append((nr, nc))
        return valid_neighbors

    def heuristic(self, a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def random_start(self):
        free_cells = [(r, c) for r in range(self.size) for c in range(self.size)
                      if (r, c) != self.goal_pos and (r, c) not in self.obstacles]
        return random.choice(free_cells)

    def a_star(self, start):
        goal = self.goal_pos
        open_set = []
        heapq.heappush(open_set, (0, start))
        came_from = {}
        g_score = {start: 0}
        while open_set:
            _, current = heapq.heappop(open_set)
            if current == goal:
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                path.append(start)
                path.reverse()
                return path
            for neighbor in self.neighbors(current):
                tentative_g = g_score[current] + 1
                if tentative_g < g_score.get(neighbor, float("inf")):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + self.heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))
        return None

# ==========================
# Visualization
# ==========================
def visualize(env, path, start_pos, current_step=None):
    plt.clf()
    ax = plt.gca()
    for r in range(env.size):
        for c in range(env.size):
            if (r, c) in env.obstacles:
                ax.add_patch(plt.Rectangle((c, env.size - 1 - r), 1, 1, color="black"))
            elif (r, c) == env.goal_pos:
                ax.add_patch(plt.Rectangle((c, env.size - 1 - r), 1, 1, color="green"))
            elif (r, c) == start_pos:
                ax.add_patch(plt.Rectangle((c, env.size - 1 - r), 1, 1, color="red"))

    # Path cells
    if path:
        for (r, c) in path:
            if (r, c) not in env.obstacles and (r, c) != env.goal_pos and (r, c) != start_pos:
                ax.add_patch(plt.Rectangle((c, env.size - 1 - r), 1, 1, color="blue", alpha=0.3))

    # Robot (current position) as thick black dot
    if current_step is not None:
        r, c = current_step
        ax.plot(c + 0.5, env.size - 1 - r + 0.5, 'o', color="black", markersize=20)

    ax.set_xticks(np.arange(0, env.size, 1))
    ax.set_yticks(np.arange(0, env.size, 1))
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.grid(color="gray", linestyle="-", linewidth=1)
    ax.set_xlim(0, env.size)
    ax.set_ylim(0, env.size)
    ax.set_aspect("equal")
    plt.pause(0.4)

# ==========================
# Main Program
# ==========================
if __name__ == "__main__":
    env = GridEnv(size=5)
    start_pos = env.random_start()
    print(f"🎲 Random Start Position: {start_pos}")

    current_pos = start_pos
    plt.figure(figsize=(5, 5))

    while current_pos != env.goal_pos:
        path = env.a_star(current_pos)
        if not path:
            print("❌ No path found! Stopping.")
            break
        for step in path:
            current_pos = step
            visualize(env, path, start_pos, current_pos)
            if current_pos == env.goal_pos:
                print("🎯 Goal Reached!")
                break
            env.move_obstacles()
            path = env.a_star(current_pos)
            if not path:
                print("⚠️ Path blocked after obstacle moved!")
                break
    plt.close()
