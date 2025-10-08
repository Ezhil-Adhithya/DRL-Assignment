import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import heapq
import time


class MovingObstacleGrid:
    def __init__(self, size=7):
        self.size = size
        self.goal = (size - 1, size - 1)

        # Obstacles & velocities (moving)
        self.obstacles = [(2, 3), (3, 3), (4, 2)]
        self.velocities = [(1, 0), (1, 0), (-1, 0)]

        self.reset()

    def reset(self):
        # Random start (not goal or obstacle)
        free_cells = [(r, c) for r in range(self.size) for c in range(self.size)
                      if (r, c) != self.goal and (r, c) not in self.obstacles]
        self.start = free_cells[np.random.randint(len(free_cells))]
        self.agent = self.start
        return self.agent

    def move_obstacles(self):
        """Move obstacles with bouncing behavior"""
        new_positions, new_vels = [], []
        for (r, c), (vr, vc) in zip(self.obstacles, self.velocities):
            nr, nc = r + vr, c + vc
            if nr < 0 or nr >= self.size:  # bounce vertically
                vr *= -1
                nr = r + vr
            if nc < 0 or nc >= self.size:  # bounce horizontally
                vc *= -1
                nc = c + vc
            new_positions.append((nr, nc))
            new_vels.append((vr, vc))
        self.obstacles = new_positions
        self.velocities = new_vels


# ---------- Dijkstra's Algorithm ----------
def dijkstra_path(grid: MovingObstacleGrid):
    start = grid.agent
    goal = grid.goal
    rows, cols = grid.size, grid.size

    # Priority queue: (cost, (r, c))
    pq = [(0, start)]
    visited = set()
    parent = {}

    # Directions: up, down, left, right (no diagonals)
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]

    while pq:
        cost, (r, c) = heapq.heappop(pq)

        if (r, c) in visited:
            continue
        visited.add((r, c))

        if (r, c) == goal:
            # Reconstruct path
            path = []
            while (r, c) != start:
                path.append((r, c))
                r, c = parent[(r, c)]
            path.append(start)
            return path[::-1]

        for dr, dc in directions:
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and (nr, nc) not in grid.obstacles:
                if (nr, nc) not in visited:
                    parent[(nr, nc)] = (r, c)
                    heapq.heappush(pq, (cost + 1, (nr, nc)))

    return None  # No path found


# ---------- Visualization ----------
def visualize(grid, path):
    cmap = mcolors.ListedColormap(['white', 'black', 'green', 'red'])
    bounds = [0, 0.5, 1.5, 2.5, 3.5]
    norm = mcolors.BoundaryNorm(bounds, cmap.N)

    for pos in path:
        plt.clf()
        temp = np.zeros((grid.size, grid.size), dtype=int)

        # Mark goal
        gr, gc = grid.goal
        temp[gr, gc] = 2

        # Mark obstacles
        for r, c in grid.obstacles:
            temp[r, c] = 1

        # Mark start
        sr, sc = grid.start
        temp[sr, sc] = 3

        plt.imshow(temp, cmap=cmap, norm=norm)
        plt.grid(which='major', linestyle='-', linewidth=1, color='gray')
        plt.xticks(np.arange(-0.5, grid.size, 1))
        plt.yticks(np.arange(-0.5, grid.size, 1))
        plt.gca().set_xticklabels([])
        plt.gca().set_yticklabels([])

        # Draw path so far
        path_until_now = path[:path.index(pos) + 1]
        if len(path_until_now) > 1:
            rows, cols = zip(*path_until_now)
            plt.plot(cols, rows, marker='o', markersize=6, color='blue')

        # Draw robot
        plt.plot(pos[1], pos[0], 'o', markersize=12, color='black')

        plt.pause(0.4)

        # Move obstacles for next step
        grid.move_obstacles()


if __name__ == "__main__":
    env = MovingObstacleGrid(size=7)
    env.reset()
    path = dijkstra_path(env)

    if path:
        print("✅ Path found with length:", len(path))
        plt.figure(figsize=(5, 5))
        visualize(env, path)
        plt.close()
    else:
        print("❌ No path found!")
