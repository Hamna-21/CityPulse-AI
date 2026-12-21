"""Core API of the control tower: plan(start, goals) and cost(a, b).

Both calls use the OEL planner (A* with our custom heuristic, one-way streets,
terrain costs). Nothing here is hard-coded: grid, costs and edges come from config.
"""
from dataclasses import dataclass
from functools import lru_cache

from config import GRID, INSTANCE, INSTANCE_ID
from part_a.environment import make_edges
from part_b.search import DeliveryProblem, a_star

# Hook for risk-aware costs: None, or a function (cell_a, cell_b) -> factor >= 1.
_multiplier = None


@dataclass
class Route:
    cells: list      # visited cells, start first
    cost: float      # total travel cost
    found: bool      # False if no route exists


def _edges():
    """One-way streets of this instance (same set the OEL planner uses)."""
    return make_edges(GRID, INSTANCE_ID, tuple(INSTANCE["start"]),
                      [tuple(s) for s in INSTANCE["delivery_stops"]])


_EDGES = _edges()


def set_cost_multiplier(func):
    """Plug in (or remove with None) a cost multiplier. Clears the cost cache."""
    global _multiplier
    _multiplier = func
    cost.cache_clear()


def plan(start, goals, multiplier=None):
    """Route from start visiting every goal. multiplier overrides the global hook."""
    hook = multiplier if multiplier is not None else _multiplier
    problem = DeliveryProblem(GRID, tuple(start), [tuple(g) for g in goals],
                              INSTANCE["terrain_cost"], allowed_edges=_EDGES,
                              cost_multiplier=hook)
    result = a_star(problem)
    return Route(list(result.path), float(result.cost), bool(result.found))


@lru_cache(maxsize=None)
def cost(a, b):
    """Travel cost from cell a to cell b (inf if unreachable). Cached."""
    route = plan(a, [b])
    return route.cost if route.found else float("inf")
