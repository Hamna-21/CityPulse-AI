import unittest

import numpy as np

from config import GRID, INSTANCE, INSTANCE_ID
from part_b.search import DeliveryProblem, a_star, uniform_cost_search
from ui.backend import make_edges
from ui.config import AppContext
from ui.mission import advance_mission_tick, create_mission_state
from ui.pages import _build_rival_game
from world.fog import visible_mask
from world.transitions import is_legal_move, legal_neighbors


COSTS = INSTANCE["terrain_cost"]


def settings(**changes):
    value = {
        "planner": "A*", "rival_type": "chaser", "rival_depth": 2,
        "fog": False, "one_way": False, "deadlines": False,
        "fog_radius": 4, "slip": 0.0,
    }
    value.update(changes)
    return value


def setup_state(grid, start, rival, stops, config=None, deadlines=None, name="mission-test"):
    config = config or settings()
    edges = make_edges(grid, name, start, stops) if config["one_way"] else None
    state = create_mission_state(grid, start, rival, stops, name, 0, config,
                                 edges, COSTS, deadline_values=deadlines)
    ctx = AppContext(grid, tuple(start), tuple(rival), list(stops), name)

    def build_game(agent, rival_cell, target, rival_type, depth, one_way):
        return _build_rival_game(ctx, agent, rival_cell, target,
                                 rival_type, depth, one_way)

    return state, edges, build_game


def run_to_terminal(state, grid, edges, build_game, limit=None):
    maximum = limit or grid.size * max(1, len(state["stops"]))
    while state["status"] not in {"Failed", "Mission complete"} and state["tick"] < maximum:
        advance_mission_tick(state, grid, COSTS, edges, build_game)
    return state


class MissionTests(unittest.TestCase):
    def test_reset_is_deterministic(self):
        grid = np.zeros((8, 8), dtype=int)
        config = settings(slip=0.2)
        first, edges, builder = setup_state(grid, (2, 2), (7, 7), [(2, 5)], config)
        second, _, _ = setup_state(grid, (2, 2), (7, 7), [(2, 5)], config)
        run_to_terminal(first, grid, edges, builder)
        run_to_terminal(second, grid, edges, builder)
        assert first["path"] == second["path"]
        assert first["rival"] == second["rival"]
        assert first["status"] == second["status"]


    def test_slip_zero_has_no_slips_or_slip_replans(self):
        grid = np.zeros((7, 7), dtype=int)
        state, edges, builder = setup_state(grid, (1, 1), (6, 6), [(1, 4)])
        run_to_terminal(state, grid, edges, builder)
        assert state["slips"] == 0
        assert state["slip_events"] == 0
        assert state["replans"] == 0


    def test_slip_high_records_slips_and_terminates(self):
        grid = np.zeros((7, 7), dtype=int)
        state, edges, builder = setup_state(
            grid, (3, 3), (0, 0), [(3, 5)], settings(slip=0.5), deadlines=[20])
        run_to_terminal(state, grid, edges, builder)
        assert state["slips"] > 0
        assert state["replans"] >= state["slips"]
        assert state["status"] in {"Failed", "Mission complete"}


    def test_fog_visible_cell_counts_match_requested_positions(self):
        assert int(visible_mask((38, 38), (25, 3), 16).sum()) == 580
        assert int(visible_mask((38, 38), (1, 23), 4).sum()) == 54


    def test_path_is_legal_and_respects_one_way_edges(self):
        start = tuple(INSTANCE["start"])
        stops = [tuple(cell) for cell in INSTANCE["delivery_stops"]]
        edges = make_edges(GRID, INSTANCE_ID, start, stops)
        problem = DeliveryProblem(GRID, start, stops, COSTS, allowed_edges=edges,
                                  deadlines=(), fog_enabled=False)
        result = a_star(problem)
        assert result.found
        for source, target in zip(result.path, result.path[1:]):
            assert abs(source[0] - target[0]) + abs(source[1] - target[1]) == 1
            assert GRID[target] >= 0
            assert is_legal_move(GRID, source, target, edges)


    def test_cost_sum_matches_plan_cost_without_deadline_penalties(self):
        grid = np.array([[0, 1, 0], [0, 2, 0], [0, 0, 0]])
        problem = DeliveryProblem(grid, (0, 0), [(0, 2)], COSTS,
                                  deadlines=(), fog_enabled=False)
        result = a_star(problem)
        assert result.found
        expected = sum(float(COSTS[("road", "grass", "mud", "ford")[int(grid[cell])]])
                       for cell in result.path[1:])
        assert result.cost == expected


    def test_rival_moves_after_agent_tick(self):
        grid = np.zeros((8, 8), dtype=int)
        state, edges, builder = setup_state(grid, (1, 1), (7, 7), [(1, 4)])
        start_rival = state["rival"]
        advance_mission_tick(state, grid, COSTS, edges, builder)
        assert state["rival"] != start_rival
        assert state["previous_rival"] == start_rival

    def test_official_rival_moves_on_generated_one_way_streets(self):
        start = tuple(INSTANCE["start"])
        stops = [tuple(cell) for cell in INSTANCE["delivery_stops"]]
        free = [tuple(map(int, cell)) for cell in np.argwhere(GRID >= 0)]
        farthest = max(abs(row - start[0]) + abs(col - start[1])
                       for row, col in free)
        rival = min(cell for cell in free
                    if abs(cell[0] - start[0]) + abs(cell[1] - start[1]) == farthest)
        config = settings(one_way=True, rival_depth=2)
        state, edges, builder = setup_state(
            GRID, start, rival, stops, config, name=INSTANCE_ID)
        previous = state["rival"]
        advance_mission_tick(state, GRID, COSTS, edges, builder)
        assert state["rival"] != previous
        assert tuple(state["rival"]) in legal_neighbors(GRID, previous, edges)


    def test_a_star_matches_ucs_cost_and_expands_no_more_states(self):
        start = tuple(INSTANCE["start"])
        stops = [tuple(cell) for cell in INSTANCE["delivery_stops"]]
        edges = make_edges(GRID, INSTANCE_ID, start, stops)
        make = lambda: DeliveryProblem(GRID, start, stops, COSTS,
                                       allowed_edges=edges, deadlines=(), fog_enabled=False)
        astar_result = a_star(make())
        ucs_result = uniform_cost_search(make())
        assert astar_result.found and ucs_result.found
        assert astar_result.cost == ucs_result.cost
        assert astar_result.nodes_expanded <= ucs_result.nodes_expanded

    def test_deadline_search_preserves_optimal_cost_with_dominance(self):
        grid = np.zeros((5, 5), dtype=int)

        def problem():
            return DeliveryProblem(grid, (2, 0), [(2, 4), (4, 4)], COSTS,
                                   deadlines=(2, 4))

        astar_result = a_star(problem())
        ucs_result = uniform_cost_search(problem())
        assert astar_result.found and ucs_result.found
        assert astar_result.cost == ucs_result.cost


    def test_impossible_deadline_fails_cleanly(self):
        grid = np.zeros((5, 5), dtype=int)
        config = settings(deadlines=True)
        state, edges, builder = setup_state(
            grid, (2, 1), (4, 4), [(2, 2)], config, deadlines=[0])
        advance_mission_tick(state, grid, COSTS, edges, builder)
        assert state["status"] == "Failed"
        assert "deadline" in state["failure_reason"].lower()
