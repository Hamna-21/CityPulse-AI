"""Generate the Part A world, agent, and genuine cost-map benchmark evidence."""
from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path

import numpy as np

from config import CMS_IDS, GROUP_STAMP, GRID, INSTANCE, INSTANCE_ID
from part_a.environment import FOG_RADIUS, make_edges
from world.grid import BLOCKED, TERRAIN_NAMES, build_cost_map_loop, build_cost_map_vectorized
from world.transitions import is_passable

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results" / "part_a"


def verify_instance():
    """Fail loudly if the generated instance is internally inconsistent."""
    expected_shape = (int(INSTANCE["grid_size"]), int(INSTANCE["grid_size"]))
    if GRID.shape != expected_shape:
        raise RuntimeError(f"Generated grid shape {GRID.shape} does not match instance shape {expected_shape}.")
    if not np.isin(GRID, [BLOCKED, *TERRAIN_NAMES]).all():
        raise ValueError("The generated grid contains an invalid terrain code.")
    start = tuple(INSTANCE["start"])
    stops = tuple(map(tuple, INSTANCE["delivery_stops"]))
    if len(stops) != 3:
        raise RuntimeError(f"Expected three generated delivery stops, got {len(stops)}.")
    if not is_passable(GRID, start) or any(not is_passable(GRID, cell) for cell in stops):
        raise RuntimeError("Generated start and delivery stops must be traversable.")
    if not {"fog_partial_observability", "one_way_streets"}.issubset(INSTANCE["twists"]):
        raise RuntimeError("The requested fog and one-way twists are not present in the generated instance.")
    return start, stops


def rival_cell_by_rule(grid, start):
    """The generator provides rival type but no position, so choose the farthest free cell.

    Manhattan distance is maximized; row then column ascending breaks ties.
    This is a documented demo placement rule, not an instance-provided value.
    """
    cells = [tuple(map(int, cell)) for cell in np.argwhere(grid >= 0)]
    return min(cells, key=lambda cell: (-abs(cell[0] - start[0]) - abs(cell[1] - start[1]),
                                        cell[0], cell[1]))


def benchmark(grid, terrain_cost, samples=7, repeats=30):
    """Time equivalent implementations and verify their complete output arrays."""
    build_cost_map_vectorized(grid, terrain_cost)
    build_cost_map_loop(grid, terrain_cost)
    rows = []
    for sample in range(samples):
        functions = [("vectorized", build_cost_map_vectorized),
                     ("python_loop", build_cost_map_loop)]
        if sample % 2:
            functions.reverse()
        timings = {}
        outputs = {}
        for name, function in functions:
            started = time.perf_counter()
            for _ in range(repeats):
                output = function(grid, terrain_cost)
            timings[name] = (time.perf_counter() - started) / repeats
            outputs[name] = output
        vector_seconds = timings["vectorized"]
        loop_seconds = timings["python_loop"]
        vector = outputs["vectorized"]
        loop = outputs["python_loop"]
        if not np.allclose(vector, np.asarray(loop), equal_nan=True):
            raise AssertionError("Vectorized and pure-Python cost maps differ.")
        rows.append({"sample": sample + 1,
                     "vectorized_seconds": vector_seconds,
                     "python_loop_seconds": loop_seconds,
                     "speedup": loop_seconds / vector_seconds if vector_seconds else float("inf")})
    return rows


def _write_graph(rows, stamp, instance_id):
    vector = statistics.median(row["vectorized_seconds"] for row in rows)
    loop = statistics.median(row["python_loop_seconds"] for row in rows)
    scale = max(vector, loop)
    bars = [("NumPy vectorized", vector, "#16856a"),
            ("Pure Python loop", loop, "#d89a38")]
    bar_svg = []
    for index, (label, value, color) in enumerate(bars):
        y = 105 + index * 82
        width = max(2, 500 * value / scale)
        bar_svg.append(f'<text x="32" y="{y+20}" fill="#23332f" font-size="16">{label}</text>')
        bar_svg.append(f'<rect x="210" y="{y}" width="{width:.2f}" height="34" rx="7" fill="{color}"/>')
        bar_svg.append(f'<text x="{220+width:.2f}" y="{y+22}" fill="#23332f" font-size="14">{value:.8f} s</text>')
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="900" height="350" viewBox="0 0 900 350">
<rect width="900" height="350" fill="#f6faf8"/><text x="32" y="42" fill="#102a24" font-size="23" font-family="Arial">Terrain cost map benchmark</text>
<text x="32" y="70" fill="#45625a" font-size="13" font-family="Arial">Median of {len(rows)} measured samples, each averaging 30 runs. instance_id: {instance_id}</text>
{''.join(bar_svg)}
<text x="32" y="285" fill="#23332f" font-size="16">Computed speed-up: {loop/vector:.3f}x</text>
<text x="32" y="318" fill="#45625a" font-size="11">{stamp}</text></svg>'''
    (RESULTS / "cost_map_benchmark.svg").write_text(svg, encoding="utf-8")


def build_report():
    start, stops = verify_instance()
    rival = rival_cell_by_rule(GRID, start)
    edges = make_edges(GRID, INSTANCE_ID, start, stops)
    benchmark_rows = benchmark(GRID, INSTANCE["terrain_cost"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    with (RESULTS / "cost_map_benchmark.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["sample", "vectorized_seconds", "python_loop_seconds", "speedup", "instance_id", "stamp"])
        writer.writeheader()
        for row in benchmark_rows:
            writer.writerow({**row, "instance_id": INSTANCE_ID, "stamp": GROUP_STAMP})
    _write_graph(benchmark_rows, GROUP_STAMP, INSTANCE_ID)

    counts = {"obstacles": int(np.count_nonzero(GRID == BLOCKED)),
              **{TERRAIN_NAMES[code]: int(np.count_nonzero(GRID == code)) for code in TERRAIN_NAMES}}
    summary = {
        "instance_id": INSTANCE_ID, "stamp": GROUP_STAMP, "cms_ids": CMS_IDS,
        "grid_shape": list(GRID.shape), "terrain_counts": counts,
        "terrain_cost": INSTANCE["terrain_cost"], "obstacle_density": INSTANCE["obstacle_density"],
        "start": start, "delivery_stops": stops, "rival_type": INSTANCE["adversary"],
        "rival_cell": rival, "rival_cell_rule": "free cell farthest from start by Manhattan distance; row and column ascending break ties",
        "slip_probability": INSTANCE["slip_probability"],
        "rival_search_depth": INSTANCE["adversary_search_depth"],
        "official_twists": list(INSTANCE["twists"]), "fog_radius_assumption": FOG_RADIUS,
        "directed_edge_count": len(edges),
    }
    (RESULTS / "world_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    vector = statistics.median(row["vectorized_seconds"] for row in benchmark_rows)
    loop = statistics.median(row["python_loop_seconds"] for row in benchmark_rows)
    return summary, vector, loop


def print_formalisation(summary, speedup):
    print("A1 World Representation")
    print(json.dumps(summary, indent=2))
    print("A2 NumPy Cost Map")
    print("Terrain codes are mapped with vectorized equality masks. Obstacle code -1 maps to infinity, so planners cannot enter it.")
    print("A3 Performance Benchmark")
    print(f"NumPy speed-up over Python loop: {speedup:.3f}x (measured median, this run)")
    print("A4 PEAS")
    print("Performance: deliver all three generated parcels, minimize terrain movement cost, avoid illegal moves, and respond to slips.")
    print(f"Environment: {summary['grid_shape'][0]} by {summary['grid_shape'][1]} generated grid, four terrain types, obstacles, fog, directed streets, and a {summary['rival_type']} rival.")
    print("Actuators: move to an adjacent cell, deliver when reaching a stop, and replan after each move or unexpected outcome.")
    print("Sensors: current position, terrain and obstacles within the fog radius, stop completion, and rival state supplied by the simulator.")
    print("A5 Agent Classification")
    print("Delivery agent: goal-based because all three stops must be reached; utility-based because terrain cost ranks feasible plans; model-based because it searches a grid and maintains known cells; not learning because it does not update a learned policy from experience.")
    print("Chaser rival: goal-based and model-based because it selects moves by searching the reduced grid toward the delivery agent; utility-based through its adversarial evaluation; not learning because it uses fixed evaluation rules.")
    print("Overall system: multi-agent, model-based, goal-directed, and cost-sensitive; its agents do not learn during execution.")
    print("A6 Environment Classification")
    print("Partially observable: fog hides cells outside the assumed local sensing radius.")
    print("Stochastic: movement may slip with the generated probability, although route planning uses deterministic actions.")
    print("Sequential: each movement changes position, knowledge, delivery progress, and later choices.")
    print("Dynamic: agent and rival positions and the agent's knowledge change during execution; the underlying terrain map is static in this model.")
    print("Discrete: locations, actions, terrain, and deliveries are grid/discrete values.")
    print("Multi-agent: the generated instance names a chaser adversary that acts against the delivery agent.")
    print("A7 Assigned Twists")
    print("Fog: a Chebyshev-radius sensor view is used; unknown cells are assumed to be cheapest passable terrain, and the plan is recomputed after every move. This radius and optimistic treatment of unknown obstacles are explicit modeling assumptions because the generator does not specify them.")
    print("One-way streets: SHA-256 of instance_id and directed adjacent coordinates determines default directions; shortest-path forward corridors are then added from start through stops in generated order. Planning and simulation use the same edge set. This deterministic construction is an implementation assumption because the generator specifies no street layout.")
    print("Spreading flood is not an assigned twist in this instance and is not part of this Part A world model.")
    print("A8 Agent Architecture")
    print("Simple reflex maps only the current percept to an action and cannot reliably sequence three stops or reason about unseen terrain and rival moves.")
    print("Model-based agents track a changing world estimate; goal-based agents plan toward delivery predicates; utility-based agents rank routes by cost and risk; learning agents improve from experience, which AEGIS does not implement.")
    print("AEGIS uses a model-based, goal-based planner with cost-based utility, plus a model-based adversarial search for the chaser.")
    print("A9 Testing and Evidence")
    print("Run python -m unittest tests.test_part_a -v. Genuine timing samples and the world summary are saved under results/part_a.")


def main():
    print(GROUP_STAMP)
    print(f"instance_id: {INSTANCE_ID}")
    summary, vector, loop = build_report()
    print_formalisation(summary, loop / vector if vector else float("inf"))


if __name__ == "__main__":
    main()
