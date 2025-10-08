import numpy as np
import matplotlib.pyplot as plt
import time
import heapq
from collections import deque
import pandas as pd

# ---------- Grid Generation (Guaranteed Solvable) ----------
def generate_solvable_grid(size=30, obstacle_prob=0.3):
    while True:
        grid = np.random.choice([0, 1], size=(size, size), p=[1 - obstacle_prob, obstacle_prob])
        start, goal = (0, 0), (size - 1, size - 1)
        grid[start] = 0
        grid[goal] = 0
        if bfs_path_exists(grid, start, goal):
            return grid

def bfs_path_exists(grid, start, goal):
    q = deque([start])
    visited = {start}
    moves = [(0, 1), (1, 0), (-1, 0), (0, -1)]
    while q:
        x, y = q.popleft()
        if (x, y) == goal:
            return True
        for dx, dy in moves:
            nx, ny = x + dx, y + dy
            if 0 <= nx < grid.shape[0] and 0 <= ny < grid.shape[1]:
                if grid[nx, ny] == 0 and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    q.append((nx, ny))
    return False

# ---------- Pathfinding Algorithms ----------
def reconstruct_path(came_from, current):
    path = []
    while current in came_from:
        path.append(current)
        current = came_from[current]
    path.append(current)
    return path[::-1]

def a_star(grid, start, goal):
    open_set = []
    heapq.heappush(open_set, (0, start))
    came_from = {}
    g_score = {start: 0}
    visited_nodes = set()

    def heuristic(a, b):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    while open_set:
        _, current = heapq.heappop(open_set)
        visited_nodes.add(current)
        if current == goal:
            return reconstruct_path(came_from, current), visited_nodes
        for dx, dy in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < grid.shape[0] and 0 <= neighbor[1] < grid.shape[1]:
                if grid[neighbor] == 1:
                    continue
                tentative_g = g_score[current] + 1
                if neighbor not in g_score or tentative_g < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score = tentative_g + heuristic(neighbor, goal)
                    heapq.heappush(open_set, (f_score, neighbor))
    return [], visited_nodes

def dijkstra(grid, start, goal):
    open_set = [(0, start)]
    came_from = {}
    cost_so_far = {start: 0}
    visited_nodes = set()

    while open_set:
        cost, current = heapq.heappop(open_set)
        visited_nodes.add(current)
        if current == goal:
            return reconstruct_path(came_from, current), visited_nodes
        for dx, dy in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < grid.shape[0] and 0 <= neighbor[1] < grid.shape[1]:
                if grid[neighbor] == 1:
                    continue
                new_cost = cost_so_far[current] + 1
                if neighbor not in cost_so_far or new_cost < cost_so_far[neighbor]:
                    cost_so_far[neighbor] = new_cost
                    came_from[neighbor] = current
                    heapq.heappush(open_set, (new_cost, neighbor))
    return [], visited_nodes

def bfs(grid, start, goal):
    q = deque([start])
    came_from = {}
    visited_nodes = {start}
    while q:
        current = q.popleft()
        if current == goal:
            return reconstruct_path(came_from, current), visited_nodes
        for dx, dy in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < grid.shape[0] and 0 <= neighbor[1] < grid.shape[1]:
                if grid[neighbor] == 0 and neighbor not in visited_nodes:
                    visited_nodes.add(neighbor)
                    came_from[neighbor] = current
                    q.append(neighbor)
    return [], visited_nodes

def dfs(grid, start, goal):
    stack = [start]
    came_from = {}
    visited_nodes = {start}
    while stack:
        current = stack.pop()
        if current == goal:
            return reconstruct_path(came_from, current), visited_nodes
        for dx, dy in [(0, 1), (1, 0), (-1, 0), (0, -1)]:
            neighbor = (current[0] + dx, current[1] + dy)
            if 0 <= neighbor[0] < grid.shape[0] and 0 <= neighbor[1] < grid.shape[1]:
                if grid[neighbor] == 0 and neighbor not in visited_nodes:
                    visited_nodes.add(neighbor)
                    came_from[neighbor] = current
                    stack.append(neighbor)
    return [], visited_nodes

# ---------- Visualization & Animation ----------
def animate_paths(grid, paths, start, goal):
    fig, axs = plt.subplots(2, 2, figsize=(12, 12))
    algorithms = list(paths.keys())
    axs = axs.flatten()

    for ax, algo in zip(axs, algorithms):
        ax.imshow(grid, cmap="gray_r")
        ax.set_xticks(np.arange(-0.5, grid.shape[1], 1), minor=True)
        ax.set_yticks(np.arange(-0.5, grid.shape[0], 1), minor=True)
        ax.grid(which="minor", color="lightgray", linestyle="-", linewidth=0.5)
        ax.tick_params(left=False, bottom=False, labelleft=False, labelbottom=False)

        ax.scatter(start[1], start[0], c="green", s=100, label="Start")
        ax.scatter(goal[1], goal[0], c="blue", s=100, label="Goal")

        path = paths[algo]["path"]
        ax.set_title(f"{algo}: {'Path Found' if path else 'No Path'}")
        if path:
            for i in range(1, len(path)):
                y0, x0 = path[i-1]
                y1, x1 = path[i]
                ax.plot([x0, x1], [y0, y1], c="red")
                plt.pause(0.02)

    plt.tight_layout()
    plt.show()

def show_metrics_table(results):
    fig, ax = plt.subplots(figsize=(6, 2))
    ax.axis("off")
    table_data = [["Algorithm", "Path Length", "Visited Nodes", "Time (s)"]]
    for algo, res in results.items():
        table_data.append([algo, res["length"], res["visited"], f"{res['time']:.6f}"])
    table = ax.table(cellText=table_data, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.2, 1.2)
    plt.title("Performance Metrics", fontsize=14)
    plt.show()

# ---------- Main ----------
if __name__ == "__main__":
    grid = generate_solvable_grid(size=30, obstacle_prob=0.3)
    start, goal = (0, 0), (29, 29)

    algorithms = {
        "A*": a_star,
        "Dijkstra": dijkstra,
        "BFS": bfs,
        "DFS": dfs
    }

    results = {}
    for name, algo in algorithms.items():
        start_time = time.time()
        path, visited = algo(grid, start, goal)
        end_time = time.time()
        results[name] = {
            "path": path,
            "visited": len(visited),
            "time": end_time - start_time,
            "length": len(path) if path else np.inf
        }

    animate_paths(grid, results, start, goal)
    show_metrics_table(results)
