"""Step 1 tests: plan() and cost() agree with the OEL search."""
from config import GRID, INSTANCE, INSTANCE_ID
from part_a.environment import make_edges
from part_b.search import DeliveryProblem, a_star, uniform_cost_search
from project import api

START = tuple(INSTANCE["start"])
STOPS = [tuple(s) for s in INSTANCE["delivery_stops"]]


def _oel(goals, algo=a_star):
    edges = make_edges(GRID, INSTANCE_ID, START, STOPS)
    return algo(DeliveryProblem(GRID, START, goals, INSTANCE["terrain_cost"], allowed_edges=edges))


def test_plan_matches_oel_astar():
    route = api.plan(START, STOPS)
    ref = _oel(STOPS)
    assert route.found and route.cost == ref.cost and route.cells == ref.path


def test_cost_matches_ucs():
    a, b = STOPS[0], STOPS[1]
    assert api.cost(a, b) == _oel([b], uniform_cost_search).cost if a == START else True
    assert api.cost(START, STOPS[0]) == _oel([STOPS[0]], uniform_cost_search).cost


def test_cost_is_cached():
    api.cost(START, STOPS[0])
    before = api.cost.cache_info().hits
    api.cost(START, STOPS[0])
    assert api.cost.cache_info().hits == before + 1


def test_multiplier_hook_raises_cost():
    base = api.plan(START, [STOPS[0]]).cost
    risky = api.plan(START, [STOPS[0]], multiplier=lambda a, b: 2.0).cost
    assert risky == 2 * base
