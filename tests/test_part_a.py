import unittest
from pathlib import Path
import runpy

import numpy as np

from config import GRID, INSTANCE, INSTANCE_ID
from part_a.environment import (belief_grid, make_edges, plan_from_observation,
                               run_fog_mission)
from world.fog import observe
from world.grid import BLOCKED, build_cost_map_loop, build_cost_map_vectorized
from world.transitions import is_legal_move, legal_neighbors

PART_A_REPORT = runpy.run_path(str(Path(__file__).resolve().parents[1] / "part_a.py"))
benchmark = PART_A_REPORT["benchmark"]
verify_instance = PART_A_REPORT["verify_instance"]


class PartATests(unittest.TestCase):
    def test_loads_and_verifies_the_live_cms_instance(self):
        start, stops = verify_instance()
        self.assertEqual(INSTANCE_ID, "64409bfc")
        self.assertEqual(GRID.shape, (38, 38))
        self.assertEqual(len(stops), 3)
        self.assertGreater(int(np.count_nonzero(GRID == BLOCKED)), 0)
        self.assertGreater(int(np.count_nonzero(GRID >= 0)), 0)
        self.assertGreaterEqual(int(GRID[start]), 0)

    def test_cost_maps_match_and_obstacles_are_infinite(self):
        vector = build_cost_map_vectorized(GRID, INSTANCE["terrain_cost"])
        loop = np.asarray(build_cost_map_loop(GRID, INSTANCE["terrain_cost"]))
        np.testing.assert_allclose(vector, loop)
        self.assertTrue(np.isinf(vector[GRID == BLOCKED]).all())
        for code, name in ((0, "road"), (1, "grass"), (2, "mud"), (3, "ford")):
            self.assertTrue(np.all(vector[GRID == code] == INSTANCE["terrain_cost"][name]))

    def test_benchmark_compares_equivalent_outputs_and_measures_time(self):
        rows = benchmark(GRID, INSTANCE["terrain_cost"], samples=1, repeats=1)
        self.assertEqual(len(rows), 1)
        self.assertGreater(rows[0]["vectorized_seconds"], 0)
        self.assertGreater(rows[0]["python_loop_seconds"], 0)
        self.assertGreater(rows[0]["speedup"], 0)

    def test_fog_hides_cells_and_belief_uses_cheapest_unknown_terrain(self):
        observed, mask = observe(GRID, (10, 10), 1)
        self.assertTrue(np.all(observed[~mask] == -2))
        known = {(10, 10)}
        belief = belief_grid(GRID, known, cheapest_code=0)
        self.assertEqual(int(belief[10, 10]), int(GRID[10, 10]))
        unknown = next(tuple(map(int, cell)) for cell in np.argwhere(~mask))
        self.assertEqual(int(belief[unknown]), 0)

    def test_observation_planner_replans_and_executes_legally(self):
        grid = np.zeros((3, 4), dtype=int)
        costs = INSTANCE["terrain_cost"]
        first = plan_from_observation(grid, (1, 0), [(1, 3)], costs,
                                      {(1, 0)}, allowed_edges=None)
        self.assertTrue(first.found)
        result = run_fog_mission(grid, (1, 0), [(1, 3)], costs,
                                 radius=1, slip_probability=0.0, seed=7)
        self.assertTrue(result["found"])
        self.assertGreaterEqual(result["replans"], 1)
        self.assertEqual(result["route"][-1], (1, 3))
        self.assertTrue(all(is_legal_move(grid, source, target)
                            for source, target in zip(result["route"], result["route"][1:])))

    def test_one_way_generation_is_repeatable_legal_and_stop_reachable(self):
        start, stops = verify_instance()
        edges_a = make_edges(GRID, INSTANCE_ID, start, stops)
        edges_b = make_edges(GRID, INSTANCE_ID, start, stops)
        self.assertEqual(edges_a, edges_b)
        source, target = next((source, target) for source, target in edges_a
                              if (target, source) not in edges_a)
        self.assertTrue(is_legal_move(GRID, source, target, edges_a))
        self.assertFalse(is_legal_move(GRID, target, source, edges_a))
        current = start
        for goal in stops:
            queue = [current]
            seen = {current}
            while queue and goal not in seen:
                cell = queue.pop(0)
                for neighbor in legal_neighbors(GRID, cell, edges_a):
                    if neighbor not in seen:
                        seen.add(neighbor)
                        queue.append(neighbor)
            self.assertIn(goal, seen)
            current = goal


if __name__ == "__main__":
    unittest.main()
