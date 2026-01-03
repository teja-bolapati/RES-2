import matplotlib.pyplot as plt
import numpy as np
from collections import deque
import heapq

# --- 8x8 Maze (0 = open, 1 = wall) ---
MAZE = np.array([
    [0, 0, 0, 1, 0, 0, 1, 0],
    [1, 1, 0, 1, 0, 1, 1, 0],
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 1, 1, 1, 1, 0, 1],
    [0, 0, 0, 0, 0, 0, 0, 1],
    [1, 1, 1, 1, 1, 1, 0, 1],
    [0, 0, 0, 0, 0, 1, 0, 0],
    [0, 1, 1, 1, 0, 0, 0, 0]
])

START = (0, 0)
GOAL = (7, 7)
DIRS = [(-1,0),(1,0),(0,-1),(0,1)]  # 4-directional

def get_neighbors(pos):
    r, c = pos
    for dr, dc in DIRS:
        nr, nc = r + dr, c + dc
        if 0 <= nr < MAZE.shape[0] and 0 <= nc < MAZE.shape[1] and MAZE[nr][nc] == 0:
            yield (nr, nc)

def reconstruct(came_from, end):
    path = []
    cur = end
    while cur:
        path.append(cur)
        cur = came_from.get(cur)
    return path[::-1]

def search(strategy):
    if strategy == 'bfs':
        frontier = deque([START])
    elif strategy == 'dfs':
        frontier = [START]
    else:
        frontier = []
        heapq.heappush(frontier, (0, START))

    came_from = {START: None}
    cost = {START: 0}
    explored = set([START])

    while frontier:
        if strategy == 'bfs':
            current = frontier.popleft()
        elif strategy == 'dfs':
            current = frontier.pop()
        else:
            _, current = heapq.heappop(frontier)

        if current == GOAL:
            return reconstruct(came_from, current), explored, cost[current]

        for neighbor in get_neighbors(current):
            new_cost = cost[current] + 1
            if neighbor not in cost or new_cost < cost[neighbor]:
                came_from[neighbor] = current
                cost[neighbor] = new_cost
                if neighbor not in explored:   # ✅ prevents DFS infinite loop
                    explored.add(neighbor)
                    if strategy in ['bfs', 'dfs']:
                        frontier.append(neighbor)
                    else:
                        priority = new_cost + abs(GOAL[0] - neighbor[0]) + abs(GOAL[1] - neighbor[1])
                        heapq.heappush(frontier, (priority, neighbor))

    return None, explored, None

def draw_maze(path, explored, title):
    # Create RGB image
    display = np.ones((*MAZE.shape, 3))

    # Walls = black
    display[MAZE == 1] = [0, 0, 0]

    # Explored = blue
    for r, c in explored:
        display[r][c] = [0.2, 0.4, 1.0]

    # Path = red
    if path:
        for r, c in path:
            display[r][c] = [1.0, 0.2, 0.2]

    # Start = green
    sr, sc = START
    display[sr][sc] = [0.0, 1.0, 0.0]

    # Goal = yellow
    gr, gc = GOAL
    display[gr][gc] = [1.0, 1.0, 0.0]

    plt.imshow(display)
    plt.title(title)
    plt.xticks([]), plt.yticks([])
    plt.show()

if __name__ == '__main__':
    for algo in ['bfs', 'dfs', 'astar']:
        path, explored, cost = search(algo)
        if path:
            print(f"{algo.upper()} | Cost: {cost}, Explored: {len(explored)}")
            draw_maze(path, explored, f"{algo.upper()} | Cost: {cost}, Explored: {len(explored)}")
        else:
            print(f"{algo.upper()} | No path found")
            draw_maze([], explored, f"{algo.upper()} | No path found")
