"""Grid loading and vectorized or loop-based terrain costs."""
from pathlib import Path
import numpy as np

TERRAIN_NAMES = {0: "road", 1: "grass", 2: "mud", 3: "ford"}
BLOCKED = -1


def load_grid(path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Grid not found: {path}. No fallback grid is used.")
    grid = np.load(path, allow_pickle=False)
    if grid.ndim != 2 or grid.shape[0] != grid.shape[1]:
        raise ValueError("Expected a square 2-D grid.")
    if not np.isin(grid, [BLOCKED, *TERRAIN_NAMES]).all():
        raise ValueError("Grid contains an unknown terrain code.")
    return grid


def build_cost_map_vectorized(grid, terrain_cost):
    costs = np.full(grid.shape, np.inf, dtype=float)
    for code, name in TERRAIN_NAMES.items():
        costs[grid == code] = float(terrain_cost[name])
    return costs


def build_cost_map_loop(grid, terrain_cost):
    costs = [[float("inf") for _ in range(grid.shape[1])] for _ in range(grid.shape[0])]
    for row in range(grid.shape[0]):
        for col in range(grid.shape[1]):
            code = int(grid[row, col])
            if code >= 0:
                costs[row][col] = float(terrain_cost[TERRAIN_NAMES[code]])
    return costs
