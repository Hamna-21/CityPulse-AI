"""Part A world rules, fog belief, deterministic streets, and step execution."""
from __future__ import annotations

import random

import numpy as np

from part_b.search import DeliveryProblem, a_star
from world.fog import observe, visible_mask
from world.grid import BLOCKED, TERRAIN_NAMES
from world.transitions import (apply_slip, directed_edges_from_instance,
                               is_legal_move)

FOG_RADIUS = 4


def make_edges(grid, instance_id, start, stops):
    """Return the instance-stable one-way streets and reachable stop corridors."""
    return directed_edges_from_instance(grid, instance_id, start, stops)


def belief_grid(full_grid, known_cells, cheapest_code=0):
    """Copy known cells and assume unknown cells are cheapest terrain.

    Unknown obstacles are optimistically treated as cheapest passable terrain.
    If the real world blocks a planned move, execution rejects it and reveals
    the local observation before planning again.
    """
    belief = np.full(np.asarray(full_grid).shape, cheapest_code, dtype=int)
    for cell in known_cells:
        belief[tuple(cell)] = int(full_grid[tuple(cell)])
    return belief


def plan_from_observation(full_grid, position, stops, terrain_cost,
                          known_cells, allowed_edges=None, planner=a_star):
    """Plan on the current belief, never reading unknown terrain costs."""
    costs = {name: float(value) for name, value in terrain_cost.items()}
    cheapest_name = min(costs, key=costs.get)
    cheapest_code = next(code for code, name in TERRAIN_NAMES.items()
                         if name == cheapest_name)
    view = belief_grid(full_grid, known_cells, cheapest_code)
    problem = DeliveryProblem(view, position, stops, costs,
                             allowed_edges=allowed_edges)
    return planner(problem)


def run_fog_mission(grid, start, stops, terrain_cost, *, radius=FOG_RADIUS,
                    allowed_edges=None, slip_probability=0.0, seed=0,
                    max_steps=None, planner=a_star):
    """Execute a bounded receding-horizon mission with local observations.

    A fresh plan is made after every move. The simulator always checks the
    intended movement against the true grid and the same directed-edge set
    used by the planner. Slips select only legal outgoing moves.
    """
    full_grid = np.asarray(grid, dtype=int)
    position = tuple(start)
    goals = tuple(tuple(stop) for stop in stops)
    remaining = list(goals)
    known = set(map(tuple, np.argwhere(visible_mask(full_grid.shape, position, radius))))
    route = [position]
    delivered = {stop for stop in remaining if stop == position}
    remaining = [stop for stop in remaining if stop != position]
    rng = random.Random(seed)
    steps = replans = 0
    cost = 0.0
    limit = max_steps if max_steps is not None else full_grid.size * max(1, len(goals)) * 2
    while remaining and steps < limit:
        result = plan_from_observation(full_grid, position, remaining,
                                       terrain_cost, known, allowed_edges,
                                       planner=planner)
        if not result.found or len(result.path) < 2:
            return {"found": False, "route": route, "delivered": delivered,
                    "steps": steps, "replans": replans, "cost": cost,
                    "known_cells": known}
        intended = tuple(result.path[1])
        if not is_legal_move(full_grid, position, intended, allowed_edges):
            # A rejected action is still safe. A new observation is consumed
            # below, then a new plan is attempted from the unchanged position.
            actual = position
        else:
            movement = apply_slip(full_grid, position, intended,
                                  slip_probability, rng, allowed_edges)
            actual = movement.actual
        replans += 1
        steps += 1
        position = tuple(actual)
        route.append(position)
        if position != route[-2]:
            cost += float(terrain_cost[TERRAIN_NAMES[int(full_grid[position])]])
        _, mask = observe(full_grid, position, radius)
        known.update(map(tuple, np.argwhere(mask)))
        for stop in tuple(remaining):
            if position == stop:
                delivered.add(stop)
                remaining.remove(stop)
    return {"found": not remaining, "route": route, "delivered": delivered,
            "steps": steps, "replans": max(0, replans - 1), "cost": cost,
            "known_cells": known}


__all__ = ["FOG_RADIUS", "BLOCKED", "TERRAIN_NAMES", "observe",
           "visible_mask", "belief_grid", "plan_from_observation",
           "make_edges", "run_fog_mission"]
