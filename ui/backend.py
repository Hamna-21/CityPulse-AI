"""Frontend adapters for the existing AEGIS backend."""
import csv
import hashlib
from collections import deque
from pathlib import Path

import numpy as np

from config import CMS_IDS, GRID, INSTANCE, INSTANCE_ID
from common import load_instance
from oel_instance import make_instance
from part_b.search import (DeliveryProblem, a_star, bfs, depth_limited_search,
                           greedy_best_first_search, iterative_deepening_search,
                           uniform_cost_search)
from world.transitions import directed_edges_from_instance, legal_neighbors

from .config import ROOT

PLANNERS = {"BFS": bfs, "Uniform Cost Search": uniform_cost_search,
            "Depth-Limited Search": lambda p: depth_limited_search(p, 80),
            "Iterative Deepening Search": lambda p: iterative_deepening_search(p, 80),
            "Greedy Best-First": greedy_best_first_search, "A*": a_star}


def load_ui_grid():
    return GRID.copy(), "CMS generated instance grid"


def make_edges(grid, instance_id=None, start=None, stops=None):
    return directed_edges_from_instance(
        grid, INSTANCE_ID if instance_id is None else instance_id,
        INSTANCE["start"] if start is None else start,
        INSTANCE["delivery_stops"] if stops is None else stops)


def validate_mission(grid, start, stops, allowed_edges=None):
    grid = np.asarray(grid)
    issues = []
    if grid.ndim != 2 or not grid.size:
        return ["Grid must be a non-empty 2D array."]

    def normalize(cell, label):
        try:
            if len(cell) != 2:
                raise ValueError
            row, col = int(cell[0]), int(cell[1])
        except (TypeError, ValueError, IndexError):
            issues.append(f"{label} must be a row and column pair.")
            return None
        if not (0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]):
            issues.append(f"{label} {(row, col)} is outside the grid.")
            return None
        if int(grid[row, col]) < 0:
            issues.append(f"{label} {(row, col)} is an obstacle.")
            return None
        return row, col

    start = normalize(start, "Starting position")
    stops = [normalize(cell, f"Delivery stop {index + 1}")
             for index, cell in enumerate(stops or [])]
    if not stops:
        issues.append("Select at least one delivery stop.")
    valid_stops = [cell for cell in stops if cell is not None]
    if len(set(valid_stops)) != len(valid_stops):
        issues.append("Delivery stops must be unique.")
    if start is not None:
        current = start
        for index, target in enumerate(valid_stops, start=1):
            queue = deque([current])
            reached = {current}
            while queue and target not in reached:
                cell = queue.popleft()
                for nxt in legal_neighbors(grid, cell, allowed_edges):
                    if nxt not in reached:
                        reached.add(nxt)
                        queue.append(nxt)
            if target not in reached:
                rule = "directed streets" if allowed_edges is not None else "grid movement"
                issues.append(f"Delivery stop {index} is unreachable under {rule}.")
                break
            current = target
    return issues


def official_mission():
    """Load official JSON metadata and verify it against the CMS-generated grid."""
    metadata = load_instance()
    generated, grid = make_instance(CMS_IDS)
    checks = ("instance_id", "grid_size", "start", "delivery_stops", "terrain_cost",
              "adversary", "slip_probability", "adversary_search_depth", "twists")
    for key in checks:
        expected = generated.get(key)
        actual = metadata.get(key)
        if key in {"start", "delivery_stops"}:
            expected = np.asarray(expected).tolist()
        if actual != expected:
            raise ValueError(f"Official instance.json does not match the CMS-generated {key}.")
    if grid.shape != GRID.shape or not np.array_equal(grid, GRID):
        raise ValueError("Official CMS-generated grid does not match the configured grid.")
    start = tuple(metadata["start"])
    stops = [tuple(cell) for cell in metadata["delivery_stops"]]
    return GRID.copy(), start, stops, metadata["instance_id"], metadata


def custom_mission(start, stops, one_way=False):
    grid = GRID.copy()
    normalized_start = tuple(map(int, start))
    normalized_stops = [tuple(map(int, cell)) for cell in stops]
    token = f"{normalized_start}:{normalized_stops}".encode()
    mission_id = f"{INSTANCE_ID}-custom-{hashlib.sha256(token).hexdigest()[:10]}"
    edges = make_edges(grid, mission_id, normalized_start, normalized_stops) if one_way else None
    issues = validate_mission(grid, normalized_start, normalized_stops, edges)
    return grid, normalized_start, normalized_stops, mission_id, issues


def _largest_passable_component(grid):
    remaining = {tuple(map(int, cell)) for cell in np.argwhere(grid >= 0)}
    largest = set()
    while remaining:
        root = remaining.pop()
        component = {root}
        queue = deque([root])
        while queue:
            cell = queue.popleft()
            for nxt in legal_neighbors(grid, cell):
                if nxt in remaining:
                    remaining.remove(nxt)
                    component.add(nxt)
                    queue.append(nxt)
        if len(component) > len(largest):
            largest = component
    return sorted(largest)


def generated_scenario(seed):
    """Permute official terrain counts and sample stops from a connected region."""
    seed = int(seed)
    rng = np.random.default_rng(seed)
    required = len(INSTANCE["delivery_stops"]) + 1
    for _ in range(128):
        grid = rng.permutation(GRID.reshape(-1)).reshape(GRID.shape)
        component = _largest_passable_component(grid)
        if len(component) >= required:
            indices = rng.choice(len(component), size=required, replace=False)
            cells = [component[int(index)] for index in indices]
            scenario_id = f"{INSTANCE_ID}-scenario-{seed}"
            return grid.copy(), cells[0], cells[1:], scenario_id
    raise RuntimeError("Could not generate a connected scenario from the official terrain distribution.")


def make_problem(grid, start, stops, flood_enabled=False, flooded=(), one_way=False,
                 fog_enabled=None, fog_radius=None, instance_id=None,
                 allowed_edges=None, deadlines=None, elapsed_cost=0.0):
    edges = (allowed_edges if allowed_edges is not None else
             make_edges(grid, instance_id, start, stops) if one_way else None)
    minimum_cost = min(float(value) for value in INSTANCE["terrain_cost"].values())
    deadline_values = (deadlines if deadlines is not None else
                       [INSTANCE["adversary_search_depth"] * 4 * minimum_cost
                        for _ in stops])
    return DeliveryProblem(grid, tuple(start), [tuple(x) for x in stops], INSTANCE["terrain_cost"],
                           allowed_edges=edges,
                           fog_enabled=("fog_partial_observability" in INSTANCE["twists"]
                                        if fog_enabled is None else bool(fog_enabled)),
                           fog_radius=int(INSTANCE.get("fog_radius_assumption", 4)
                                          if fog_radius is None else fog_radius),
                           deadlines=deadline_values, elapsed_cost=elapsed_cost)


def run_search(problem, label):
    return PLANNERS[label](problem)


def plan(grid, start, stops, name, flood=False, flooded=(), one_way=False,
         fog_enabled=None, fog_radius=None):
    return run_search(make_problem(grid, start, stops, flood, flooded, one_way,
                                   fog_enabled=fog_enabled, fog_radius=fog_radius), name)


def read_csv(path: Path):
    with path.open(encoding="utf-8") as stream:
        return list(csv.DictReader(stream))
