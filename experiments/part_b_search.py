"""Run reproducible Part B experiments on the official generated instance."""
from __future__ import annotations

import csv
import gc
import statistics
import tracemalloc
from pathlib import Path
from time import perf_counter

import numpy as np

from config import GRID, GROUP_STAMP, INSTANCE, INSTANCE_ID
from part_a.environment import run_fog_mission, make_edges
from part_b.search import (DeliveryProblem, a_star, bfs,
                           depth_limited_search, greedy_best_first_search,
                           iterative_deepening_search, uniform_cost_search)
from world.grid import TERRAIN_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part_b"
MEMORY_LIMIT_BYTES = 64 * 1024 * 1024
TERRAIN_COST = INSTANCE["terrain_cost"]
START = tuple(INSTANCE["start"])
STOPS = tuple(map(tuple, INSTANCE["delivery_stops"]))
EDGES = make_edges(GRID, INSTANCE_ID, START, STOPS)


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def measured_search(solver, problem):
    gc.collect()
    tracemalloc.start()
    began = perf_counter()
    result = solver(problem)
    wall_seconds = perf_counter() - began
    _, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return result, wall_seconds, peak_bytes


def row_identity(row):
    row["instance_id"] = INSTANCE_ID
    row["group_stamp"] = GROUP_STAMP
    return row


def standard_problem(stops=STOPS, **kwargs):
    return DeliveryProblem(GRID, START, stops, TERRAIN_COST,
                           allowed_edges=EDGES, **kwargs)


def run_searches():
    baseline = standard_problem((STOPS[0],))
    optimum = a_star(baseline)
    depth_limit = max(len(optimum.path) + 8, 24) if optimum.found else GRID.size
    algorithms = [
        ("BFS", lambda p: bfs(p)),
        ("UCS", lambda p: uniform_cost_search(p)),
        ("DLS", lambda p: depth_limited_search(p, depth_limit)),
        ("IDS", lambda p: iterative_deepening_search(p, depth_limit)),
        ("Greedy Best-First", lambda p: greedy_best_first_search(p)),
        ("A*", lambda p: a_star(p)),
    ]
    rows = []
    results = {}
    for name, solver in algorithms:
        result, wall, peak = measured_search(solver, standard_problem((STOPS[0],)))
        results[name] = result
        rows.append(row_identity({
            "algorithm": name, "found": result.found,
            "solution_cost": result.cost if result.found else "",
            "path_length": len(result.path), "nodes_expanded": result.nodes_expanded,
            "runtime_seconds": result.runtime_seconds, "wall_seconds": wall,
            "peak_memory_bytes": peak, "depth_limit": depth_limit if name in {"DLS", "IDS"} else "",
            "target": STOPS[0],
            "movement_rules": "actual generated grid and Part A one-way edges; single generated stop benchmark",
        }))
        print(f"{name}: found={result.found} cost={result.cost} nodes={result.nodes_expanded} peak_bytes={peak}")
    csv_write(OUT / "search_algorithms.csv", rows)
    return results, rows


def consistency_audit(problem):
    pending = [problem.initial_state()]
    seen = {problem.state_key(pending[0])}
    violations = []
    edges_checked = 0
    while pending:
        state = pending.pop()
        for successor, step_cost in problem.successors(state):
            edges_checked += 1
            left = problem.heuristic(state)
            right = step_cost + problem.heuristic(successor)
            if left > right + 1e-9:
                violations.append((state, successor, left, right))
            key = problem.state_key(successor)
            if key not in seen:
                seen.add(key)
                pending.append(successor)
    return {"states_checked": len(seen), "edges_checked": edges_checked,
            "violations": len(violations)}


def run_heuristics():
    rows = []
    results = {}
    for variant in ("custom", "scaled_manhattan", "farthest"):
        problem = standard_problem(heuristic_variant=variant)
        result, wall, peak = measured_search(a_star, problem)
        results[variant] = result
        rows.append(row_identity({
            "heuristic": variant, "found": result.found,
            "solution_cost": result.cost if result.found else "",
            "nodes_expanded": result.nodes_expanded,
            "runtime_seconds": result.runtime_seconds, "wall_seconds": wall,
            "peak_memory_bytes": peak,
        }))
    csv_write(OUT / "heuristic_comparison.csv", rows)
    return results, rows


def run_inadmissible_case():
    records = []
    found = None
    optimal_problem = standard_problem()
    optimal = uniform_cost_search(optimal_problem)
    custom_astar = a_star(standard_problem())
    if not optimal.found:
        raise RuntimeError("The generated delivery route is unreachable under the Part A street rules.")
    for weight in (1.5, 2.0, 3.0, 5.0, 8.0):
        for shift in range(len(STOPS)):
            shifted = STOPS[shift:] + STOPS[:shift]
            problem = standard_problem(shifted, heuristic_weight=weight)
            weighted = a_star(problem, inadmissible=True)
            row = row_identity({
                "weight": weight, "stop_order": shift,
                "optimal_ucs_cost": optimal.cost,
                "weighted_a_star_cost": weighted.cost if weighted.found else "",
                "cost_gap": weighted.cost - optimal.cost if weighted.found else "",
                "weighted_nodes": weighted.nodes_expanded,
                "custom_astar_nodes": custom_astar.nodes_expanded,
                "weighted_runtime_seconds": weighted.runtime_seconds,
                "custom_astar_runtime_seconds": custom_astar.runtime_seconds,
                "found_worse_route": bool(weighted.found and weighted.cost > optimal.cost + 1e-9),
            })
            records.append(row)
            if row["found_worse_route"] and found is None:
                found = row
    if found is None:
        raise RuntimeError("Weighted A* did not produce a worse route in the tested real-instance variants.")
    csv_write(OUT / "inadmissible_heuristic.csv", records)
    return found, records


def run_memory_comparison():
    target_problem = standard_problem((STOPS[0],))
    a_result, a_wall, a_peak = measured_search(a_star, target_problem)
    bound = max(len(a_result.path) + 5, 25) if a_result.found else 100
    ids_result, ids_wall, ids_peak = measured_search(
        lambda p: iterative_deepening_search(p, bound), standard_problem((STOPS[0],)))
    rows = []
    for name, result, wall, peak in (("A*", a_result, a_wall, a_peak),
                                     ("IDS", ids_result, ids_wall, ids_peak)):
        rows.append(row_identity({
            "algorithm": name, "found": result.found,
            "solution_cost": result.cost if result.found else "",
            "nodes_expanded": result.nodes_expanded, "runtime_seconds": wall,
            "peak_memory_bytes": peak, "memory_limit_bytes": MEMORY_LIMIT_BYTES,
            "within_memory_limit": peak <= MEMORY_LIMIT_BYTES,
            "scope": "actual 38x38 grid, one generated stop, shared one-way edges",
        }))
    csv_write(OUT / "ids_vs_astar_memory.csv", rows)
    return rows


def render_route(grid, path, stops, start, rival, stamp, instance_id):
    size = 16
    pad = 8
    w_grid = grid.shape[1] * size
    h_grid = grid.shape[0] * size
    colors = {-1: "#17130f", 0: "#f1f1ee", 1: "#d6d9cf", 2: "#c6bba8", 3: "#a9cbe8"}
    defs = (
        '<defs>'
        '<pattern id="grass" width="8" height="8" patternUnits="userSpaceOnUse"><path d="M2 6l1.5-3M5 7l1.5-3" stroke="#8a8a6a" stroke-width=".9" opacity=".7"/></pattern>'
        '<pattern id="mud" width="6" height="6" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1" fill="#8a6a42" opacity=".8"/><circle cx="5" cy="5" r=".7" fill="#8a6a42" opacity=".6"/></pattern>'
        '<pattern id="ford" width="8" height="6" patternUnits="userSpaceOnUse"><path d="M0 3q2-2 4 0t4 0" fill="none" stroke="#5b8fbf" stroke-width=".9"/></pattern>'
        '</defs>'
    )
    W, H = w_grid + 2 * pad, h_grid + 2 * pad + 56
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        defs,
        f'<rect width="100%" height="100%" fill="#e6e6e3"/>',
        f'<rect x="{pad-2}" y="{pad-2}" width="{w_grid+4}" height="{h_grid+4}" fill="#d4d4d0" stroke="#17130f" stroke-width="2"/>',
    ]
    for r in range(grid.shape[0]):
        for c in range(grid.shape[1]):
            v = int(grid[r, c])
            x, y, cw = pad + c * size, pad + r * size, size - 1
            pieces.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{cw}" fill="{colors[v]}"/>')
            if v == -1:
                pieces.append(f'<rect x="{x+2}" y="{y+2}" width="{cw-4}" height="{cw-4}" fill="none" stroke="#6b5f4e" stroke-width="0.9"/>')
            elif v in (1, 2, 3):
                pat = {1: "grass", 2: "mud", 3: "ford"}[v]
                pieces.append(f'<rect x="{x}" y="{y}" width="{cw}" height="{cw}" fill="url(#{pat})"/>')
    if path:
        points = " ".join(f"{pad + c*size + size/2},{pad + r*size + size/2}" for r, c in path)
        pieces.append(f'<polyline points="{points}" fill="none" stroke="#f7f7f5" stroke-width="7.5" stroke-linecap="round" stroke-linejoin="round"/>')
        pieces.append(f'<polyline points="{points}" fill="none" stroke="#f26a1b" stroke-width="4.8" stroke-linecap="round" stroke-linejoin="round"/>')
    # Rival: black diamond
    rr, rc = rival
    rx, ry, d = pad + rc * size + size / 2, pad + rr * size + size / 2, size * 0.42
    pieces.append(f'<polygon points="{rx},{ry-d} {rx+d},{ry} {rx},{ry+d} {rx-d},{ry}" fill="#17130f" stroke="#f7f7f5" stroke-width="1.5"/>')
    # Delivery stations: white numbered discs with black outline
    for i, (r, c) in enumerate(stops, 1):
        cx, cy = pad + c * size + size / 2, pad + r * size + size / 2
        pieces.append(f'<circle cx="{cx}" cy="{cy}" r="6.8" fill="#ffffff" stroke="#17130f" stroke-width="2.1"/>')
        pieces.append(f'<text x="{cx}" y="{cy+3.2}" text-anchor="middle" font-family="Georgia,serif" font-weight="700" fill="#17130f" font-size="9.2">{i}</text>')
    # Start / courier: orange square with black border
    sr, sc = start
    sx, sy = pad + sc * size + size / 2, pad + sr * size + size / 2
    pieces.append(f'<rect x="{sx-4.5}" y="{sy-4.5}" width="9" height="9" fill="#f26a1b" stroke="#17130f" stroke-width="1.8"/>')
    # Legend row & attribution stamp
    ly = pad + h_grid + 24
    pieces.append(
        f'<rect x="{pad}" y="{ly-9}" width="10" height="10" fill="#f26a1b" stroke="#17130f" stroke-width="1.5"/>'
        f'<text x="{pad+15}" y="{ly}" font-family="Georgia,serif" font-size="11.5" font-weight="700" fill="#17130f">Start</text>'
        f'<circle cx="{pad+76}" cy="{ly-4}" r="5.5" fill="#ffffff" stroke="#17130f" stroke-width="1.7"/>'
        f'<text x="{pad+87}" y="{ly}" font-family="Georgia,serif" font-size="11.5" font-weight="700" fill="#17130f">Numbered delivery station</text>'
        f'<polygon points="{pad+272},{ly-10} {pad+278},{ly-4} {pad+272},{ly+2} {pad+266},{ly-4}" fill="#17130f" stroke="#f7f7f5" stroke-width="1"/>'
        f'<text x="{pad+284}" y="{ly}" font-family="Georgia,serif" font-size="11.5" font-weight="700" fill="#17130f">Rival display position</text>'
        f'<line x1="{pad+442}" y1="{ly-4}" x2="{pad+464}" y2="{ly-4}" stroke="#f26a1b" stroke-width="4.5" stroke-linecap="round"/>'
        f'<text x="{pad+471}" y="{ly}" font-family="Georgia,serif" font-size="11.5" font-weight="700" fill="#17130f">Planned route</text>'
    )
    pieces.append(
        f'<text x="{W/2}" y="{ly+22}" text-anchor="middle" font-family="Georgia,serif" font-size="9.5" fill="#4f483d">'
        f'{stamp} | instance_id: {instance_id}</text></svg>'
    )
    (OUT / "planned_route.svg").write_text("".join(pieces), encoding="utf-8")


def render_heuristic_graph(rows):
    metrics = [("nodes_expanded", "Nodes expanded"),
               ("wall_seconds", "Runtime seconds"),
               ("peak_memory_bytes", "Peak memory bytes"),
               ("solution_cost", "Solution cost")]
    width, height = 1000, 650
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="#f6faf8"/><text x="500" y="34" text-anchor="middle" font-size="23" fill="#17362d">A* heuristic and baseline comparison</text>']
    names = [r["heuristic"] for r in rows]
    colors = ["#16856a", "#3a83b8", "#d89a38"]
    for index,(key,label) in enumerate(metrics):
        col=index%2; row=index//2; x0=55+col*490; y0=75+row*260
        values=[float(r[key]) for r in rows]
        maximum=max(values) or 1
        parts.append(f'<text x="{x0}" y="{y0}" font-size="16" fill="#23332f">{label}</text>')
        for j,value in enumerate(values):
            x=x0+28+j*145; bar_h=155*value/maximum; y=y0+205-bar_h
            parts.append(f'<rect x="{x}" y="{y:.1f}" width="76" height="{bar_h:.1f}" rx="5" fill="{colors[j]}"/><text x="{x+38}" y="{y-5:.1f}" text-anchor="middle" font-size="11" fill="#23332f">{value:.4g}</text><text x="{x+38}" y="{y0+225}" text-anchor="middle" font-size="10" fill="#52665f">{names[j]}</text>')
    parts.append(f'<text x="10" y="635" font-size="9" fill="#52665f">{GROUP_STAMP} | instance_id: {INSTANCE_ID}</text></svg>')
    (OUT / "heuristic_comparison.svg").write_text("".join(parts), encoding="utf-8")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    print(GROUP_STAMP)
    print(f"instance_id: {INSTANCE_ID}")
    print("Running six from-scratch search algorithms on the generated grid and Part A one-way edges.")
    results, search_rows = run_searches()
    heuristics, heuristic_rows = run_heuristics()
    consistency = consistency_audit(standard_problem())
    consistency.update({"instance_id": INSTANCE_ID, "group_stamp": GROUP_STAMP})
    (OUT / "heuristic_consistency.json").write_text(__import__("json").dumps(consistency, indent=2), encoding="utf-8")
    print(f"Heuristic consistency: {consistency['violations']} violations across {consistency['edges_checked']} transitions")
    worse, _ = run_inadmissible_case()
    print(f"Weighted A* worse-route gap: {worse['cost_gap']} (weight={worse['weight']}, stop order={worse['stop_order']})")
    memory_rows = run_memory_comparison()
    print("IDS vs A* measured peak bytes:", [(r["algorithm"], r["peak_memory_bytes"], r["within_memory_limit"]) for r in memory_rows])
    fog = run_fog_mission(GRID, START, STOPS, TERRAIN_COST, radius=4,
                          allowed_edges=EDGES, slip_probability=INSTANCE["slip_probability"],
                          seed=int(INSTANCE_ID[:8], 16))
    fog_evidence = {key: value for key, value in fog.items() if key != "known_cells"}
    fog_evidence["route"] = [list(map(int, cell)) for cell in fog["route"]]
    fog_evidence["delivered"] = [list(map(int, cell)) for cell in sorted(fog["delivered"])]
    fog_evidence["known_cells_count"] = len(fog["known_cells"])
    row_identity(fog_evidence)
    (OUT / "fog_replanning.json").write_text(__import__("json").dumps(fog_evidence, indent=2), encoding="utf-8")
    print(f"Fog online mission found={fog['found']} steps={fog['steps']} replans={fog['replans']} cost={fog['cost']}")
    route_result = a_star(standard_problem())
    if route_result.found:
        render_route(GRID, route_result.path, STOPS, START,
                     min((tuple(map(int, cell)) for cell in np.argwhere(GRID >= 0)),
                         key=lambda cell: (-abs(cell[0]-START[0])-abs(cell[1]-START[1]),cell[0],cell[1])),
                     GROUP_STAMP, INSTANCE_ID)
    render_heuristic_graph(heuristic_rows)
    print(f"Part B evidence saved to {OUT}")


if __name__ == "__main__":
    main()
