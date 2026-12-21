"""Deterministic setup and one-tick execution for the Mission Control simulator."""
import hashlib
import random
import time

from common import MEMBERS
from part_b.search import DEFAULT_LATE_PENALTY, a_star
from ui.backend import PLANNERS, make_problem
from world.grid import TERRAIN_NAMES
from world.fog import visible_mask
from world.transitions import legal_neighbors


def _terrain_cost(grid, cell, costs):
    return float(costs[TERRAIN_NAMES[int(grid[cell])]])


def _seed(instance_id, scenario_seed, label):
    cms_ids = "|".join(cms for _, cms in MEMBERS)
    value = f"{cms_ids}|{instance_id}|{scenario_seed}|{label}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:8], "big")


def _deadline_values(grid, start, stops, instance_id, settings, allowed_edges,
                     terrain_cost):
    if not settings["deadlines"]:
        return tuple()
    baseline_problem = make_problem(
        grid, start, stops, one_way=settings["one_way"],
        fog_enabled=False, instance_id=instance_id,
        allowed_edges=allowed_edges, deadlines=())
    baseline = a_star(baseline_problem)
    if not baseline.found:
        raise ValueError("Could not establish arrival times for parcel deadlines.")
    arrival = {}
    elapsed = 0.0
    for index, cell in enumerate(baseline.path):
        if index:
            elapsed += _terrain_cost(grid, cell, terrain_cost)
        for stop_index, stop in enumerate(stops):
            if cell == tuple(stop) and stop_index not in arrival:
                arrival[stop_index] = elapsed
    slack = max(terrain_cost.values()) * settings["rival_depth"]
    return tuple(arrival[index] + slack for index in range(len(stops)))


def create_mission_state(grid, start, rival, stops, instance_id, scenario_seed,
                         settings, allowed_edges, terrain_cost,
                         deadline_values=None):
    """Create a fresh, repeatable state. Deadline slack is based on a real route."""
    deadlines = (tuple(deadline_values) if deadline_values is not None else
                 _deadline_values(grid, start, stops, instance_id, settings,
                                  allowed_edges, terrain_cost))
    seed = _seed(instance_id, scenario_seed, "simulation")
    known = (frozenset(map(tuple, zip(*visible_mask(
        grid.shape, start, settings["fog_radius"]).nonzero())))
        if settings["fog"] else frozenset())
    return {
        "mission_id": instance_id,
        "start": tuple(start),
        "agent": tuple(start),
        "rival": tuple(rival),
        "previous_rival": None,
        "stops": tuple(map(tuple, stops)),
        "delivered": set(),
        "delivery_arrivals": {},
        "deadline_status": ["Pending" for _ in stops],
        "deadlines": deadlines,
        "late_penalty": DEFAULT_LATE_PENALTY,
        "path": [tuple(start)],
        "last_plan_path": [tuple(start)],
        "planned_path": [tuple(start)],
        "cost": 0.0,
        "travel_time": 0.0,
        "tick": 0,
        "slips": 0,
        "slip_events": 0,
        "replans": 0,
        "search_time_total": 0.0,
        "nodes_expanded_total": 0,
        "last_runtime": 0.0,
        "last_search": None,
        "known_cells": known,
        "config": dict(settings),
        "running": False,
        "status": "Paused",
        "failure_reason": "",
        "rng_slip": random.Random(_seed(instance_id, scenario_seed, "slip")),
        "rng_rival": random.Random(_seed(instance_id, scenario_seed, "rival-tie")),
    }


def _record_search(state, result, origin, replanned=False):
    state["search_time_total"] += result.runtime_seconds
    state["nodes_expanded_total"] += result.nodes_expanded
    state["last_search"] = {
        "found": result.found,
        "algorithm": result.algorithm,
        "cost": result.cost if result.found else None,
        "nodes": result.nodes_expanded,
        "runtime": result.runtime_seconds,
        "origin": tuple(origin),
        "replanned": replanned,
    }


def _fail(state, reason):
    state["running"] = False
    state["status"] = "Failed"
    state["failure_reason"] = reason


def _newly_visible_plan_is_worse(state, grid, path, terrain_cost):
    if not state["config"]["fog"]:
        return False
    visible_now = frozenset(map(tuple, zip(*visible_mask(
        grid.shape, state["agent"], state["config"]["fog_radius"]).nonzero())))
    now_known = state["known_cells"] | visible_now
    newly_known = now_known - state["known_cells"]
    state["known_cells"] = now_known
    minimum = min(terrain_cost.values())
    for cell in path:
        if cell not in newly_known:
            continue
        if grid[cell] < 0 or _terrain_cost(grid, cell, terrain_cost) > minimum:
            return True
    return False


def advance_mission_tick(state, grid, terrain_cost, allowed_edges, game_builder):
    """Plan and execute one agent move, then one rival move when the game continues."""
    if state["status"] in {"Failed", "Mission complete"}:
        return
    started = time.perf_counter()
    settings = state["config"]
    stops = state["stops"]
    remaining_indices = [i for i in range(len(stops)) if i not in state["delivered"]]
    remaining = [stops[i] for i in remaining_indices]
    if not remaining:
        state["running"] = False
        state["status"] = "Mission complete"
        return

    problem = make_problem(
        grid, state["agent"], remaining, one_way=settings["one_way"],
        fog_enabled=settings["fog"], fog_radius=settings["fog_radius"],
        instance_id=state["mission_id"], allowed_edges=allowed_edges,
        deadlines=([state["deadlines"][i] for i in remaining_indices]
                   if settings["deadlines"] else ()),
        elapsed_cost=state["travel_time"])
    result = PLANNERS[settings["planner"]](problem)
    _record_search(state, result, state["agent"])
    if not result.found:
        _fail(state, "No legal route exists to the remaining delivery stops.")
        return
    if len(result.path) < 2:
        _fail(state, "Stuck: the planner returned no legal next move.")
        return

    state["planned_path"] = list(result.path)
    state["last_plan_path"] = list(result.path)
    previous = tuple(state["agent"])
    intended = tuple(result.path[1])
    if intended not in legal_neighbors(grid, previous, allowed_edges):
        _fail(state, "Planner proposed a move that violates an obstacle or one-way street.")
        return

    actual = intended
    slip_triggered = state["rng_slip"].random() < settings["slip"]
    if slip_triggered:
        state["slip_events"] += 1
        alternatives = [cell for cell in legal_neighbors(grid, previous, allowed_edges)
                        if cell != intended]
        if alternatives:
            actual = tuple(state["rng_slip"].choice(alternatives))
            state["slips"] += 1

    state["tick"] += 1
    move_cost = _terrain_cost(grid, actual, terrain_cost)
    state["travel_time"] += move_cost
    state["cost"] += move_cost
    state["agent"] = actual
    state["path"].append(actual)
    event = {"Tick": state["tick"], "Origin": str(previous), "Intended": str(intended),
             "Actual": str(actual), "Slip": actual != intended, "Replanned": False,
             "Move cost": move_cost,
             "Move cost difference": move_cost - _terrain_cost(grid, intended, terrain_cost)}
    state.setdefault("movement_log", []).append(event)
    delivered_now = []
    for index, stop in enumerate(stops):
        if actual == stop and index not in state["delivered"]:
            state["delivered"].add(index)
            state["delivery_arrivals"][index] = state["travel_time"]
            delivered_now.append(index)
            if settings["deadlines"]:
                if state["travel_time"] <= state["deadlines"][index]:
                    state["deadline_status"][index] = "Met"
                else:
                    state["deadline_status"][index] = "Missed"
                    state["cost"] += state["late_penalty"]
    if state["agent"] == state["rival"]:
        _fail(state, "Delivery agent collided with the rival.")
        return

    late_indices = [i for i, deadline in enumerate(state["deadlines"])
                    if settings["deadlines"] and i not in state["delivered"]
                    and state["deadline_status"][i] == "Pending"
                    and state["travel_time"] > deadline]
    for index in late_indices:
        state["deadline_status"][index] = "Missed"
        state["cost"] += state["late_penalty"]

    remaining_path = list(result.path[1:]) if actual == intended else []
    fog_replan = _newly_visible_plan_is_worse(
        state, grid, remaining_path[1:] if remaining_path else (), terrain_cost)
    if actual != intended or fog_replan:
        event["Replanned"] = True
        state["replans"] += 1
        new_indices = [i for i in range(len(stops)) if i not in state["delivered"]]
        if new_indices:
            new_stops = [stops[i] for i in new_indices]
            replan_problem = make_problem(
                grid, state["agent"], new_stops, one_way=settings["one_way"],
                fog_enabled=settings["fog"], fog_radius=settings["fog_radius"],
                instance_id=state["mission_id"], allowed_edges=allowed_edges,
                deadlines=([state["deadlines"][i] for i in new_indices]
                           if settings["deadlines"] else ()),
                elapsed_cost=state["travel_time"])
            replanned = PLANNERS[settings["planner"]](replan_problem)
            _record_search(state, replanned, state["agent"], replanned=True)
            state["planned_path"] = list(replanned.path) if replanned.found else [state["agent"]]
            state["last_plan_path"] = list(state["planned_path"])
            if not replanned.found:
                _fail(state, "Replanning found no legal route after new information or a slip.")
                return
        else:
            state["planned_path"] = [state["agent"]]
    else:
        state["planned_path"] = remaining_path

    # Keep the rival turn deterministic except for equally valued moves, which use its seeded stream.
    rival_targets = [stops[i] for i in range(len(stops)) if i not in state["delivered"]]
    target = rival_targets[0] if rival_targets else stops[-1]
    game = game_builder(state["agent"], state["rival"], target,
                        settings["rival_type"], settings["rival_depth"],
                        settings["one_way"])
    from part_c.game import rival_alpha_beta
    decision = rival_alpha_beta(game, game.start_state, depth=settings["rival_depth"])
    state["search_time_total"] += decision.runtime_seconds
    state["nodes_expanded_total"] += decision.stats.nodes
    choices = [action for action, value in decision.candidates
               if value == min(score for _, score in decision.candidates)]
    moving_choices = [action for action in choices if action != "wait"]
    if moving_choices:
        choices = moving_choices
    action = state["rng_rival"].choice(choices) if choices else decision.move
    rival_moves = dict(game.legal_moves(state["rival"]))
    rival_next = tuple(rival_moves.get(action, state["rival"]))
    if rival_next != state["rival"] and rival_next not in legal_neighbors(
            grid, state["rival"], allowed_edges):
        _fail(state, "Rival search returned a move that violates an obstacle or one-way street.")
        return
    state["previous_rival"] = state["rival"]
    state["rival"] = rival_next

    if state["agent"] == state["rival"]:
        _fail(state, "Rival intercepted the delivery agent.")
    elif late_indices or any(state["deadline_status"][i] == "Missed"
                             for i in delivered_now):
        missed = sorted(set(late_indices + [i for i in delivered_now
                            if state["deadline_status"][i] == "Missed"]))
        _fail(state, "Parcel deadline missed for delivery " +
              ", ".join(str(i + 1) for i in missed) + ".")
    elif len(state["delivered"]) == len(stops):
        state["running"] = False
        state["status"] = "Mission complete"
    elif state["agent"] == previous:
        _fail(state, "Stuck: agent could not leave its current cell.")
    elif state["tick"] >= grid.size * max(1, len(stops)):
        _fail(state, "Stuck: mission exceeded the finite move bound for this grid.")
    else:
        state["status"] = "Running" if state["running"] else "Paused"
    state["last_runtime"] = time.perf_counter() - started


def planned_arrival_rows(state, grid, terrain_cost):
    arrival_by_stop = {}
    arrival = state["travel_time"]
    for index, cell in enumerate(state["planned_path"]):
        if index:
            arrival += _terrain_cost(grid, cell, terrain_cost)
        for stop_index, stop in enumerate(state["stops"]):
            if tuple(cell) == stop and stop_index not in arrival_by_stop:
                arrival_by_stop[stop_index] = arrival
    rows = []
    for index, stop in enumerate(state["stops"]):
        planned = state["delivery_arrivals"].get(index, arrival_by_stop.get(index))
        deadline = state["deadlines"][index] if index < len(state["deadlines"]) else None
        if not state["config"]["deadlines"]:
            status = "Deadlines disabled"
        elif state["deadline_status"][index] != "Pending":
            status = state["deadline_status"][index]
        elif planned is None:
            status = "No planned arrival"
        else:
            status = "OK" if planned <= deadline else "LATE"
        rows.append({
            "Delivery": index + 1,
            "Destination (row, column)": stop,
            "Deadline (terrain cost units)": deadline,
            "Planned arrival (terrain cost units)": planned,
            "Status": status,
        })
    return rows
