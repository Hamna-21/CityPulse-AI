"""Task 1: rival agent on a local WINDOW x WINDOW game around the vehicle.

Reuses part_c (own Minimax / Alpha-Beta, 5-feature evaluation) and the OEL
simulate() loop (slip + replan). Rival type, depth and slip come from the instance.
"""
import csv
import random
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import CMS_IDS, GRID, GROUP_STAMP, INSTANCE_ID
from experiments.part_c_adversarial import HORIZON, simulate
from part_a.environment import make_edges
from part_c.game import (DEFAULT_WEIGHTS, ReducedDeliveryGame, alpha_beta,
                         confidence_interval, minimax)
from project.params import load_params, seed_base
from world.grid import TERRAIN_NAMES

WINDOW = 7          # side of the local window (design choice, brief says e.g. 7 x 7)
GAMES = 30          # brief asks for at least 30 games
TUNE_GAMES = 6      # games per weight setting in the small tuning experiment
TUNE_DEPTH = 2      # shallow search keeps tuning fast
OUT = Path(__file__).resolve().parents[1] / "results" / "project" / "task1"
OEL, PROJ = load_params()
SEED = seed_base(CMS_IDS)


def window_bounds(centre):
    """Top-left corner of a WINDOW x WINDOW box centred on the vehicle (kept inside the grid)."""
    half = WINDOW // 2
    r0 = min(max(centre[0] - half, 0), GRID.shape[0] - WINDOW)
    c0 = min(max(centre[1] - half, 0), GRID.shape[1] - WINDOW)
    return r0, c0


def reachable_cells(start, cells, edges):
    """Cells the vehicle can reach inside the window (plain breadth-first search)."""
    seen, queue = {start}, [start]
    while queue:
        cur = queue.pop(0)
        for a, b in edges:
            if a == cur and b not in seen:
                seen.add(b)
                queue.append(b)
    return seen


def make_window_game(seed, stop_index, weights=None):
    """Game on the window around the vehicle. Goal = reachable window cell nearest the real stop."""
    start = tuple(OEL["start"])
    stops = [tuple(s) for s in OEL["delivery_stops"]]
    stop = stops[stop_index % len(stops)]
    r0, c0 = window_bounds(start)
    cells = {(r, c) for r in range(r0, r0 + WINDOW) for c in range(c0, c0 + WINDOW) if GRID[r, c] >= 0}
    all_edges = make_edges(GRID, INSTANCE_ID, start, stops)
    edges = {(a, b) for a, b in all_edges if a in cells and b in cells}
    reach = reachable_cells(start, cells, edges) - {start}
    goal = min(reach, key=lambda c: (abs(c[0] - stop[0]) + abs(c[1] - stop[1]), c))
    far = sorted(reach - {goal}, key=lambda c: (-abs(c[0] - start[0]) - abs(c[1] - start[1]), c))
    rival = far[random.Random(seed).randrange(min(5, len(far)))]
    costs = {c: float(OEL["terrain_cost"][TERRAIN_NAMES[int(GRID[c])]]) for c in cells}
    return ReducedDeliveryGame(cells, start, rival, [goal], horizon=HORIZON, allowed_edges=edges,
                               weights=weights, rival_type=OEL["adversary"], cell_costs=costs)


def tune_weights():
    """Small grid search over two weights; best mean points (win=1, draw=.5) wins."""
    rows = []
    for goal_w in (3.0, 5.0, 8.0):
        for sep_w in (0.5, 1.0, 2.0):
            w = dict(DEFAULT_WEIGHTS, target_distance=-goal_w, rival_separation=sep_w)
            pts = []
            for t in range(TUNE_GAMES):
                seed = SEED + 2000 + t
                res = simulate(make_window_game(seed, t, w), TUNE_DEPTH, OEL["slip_probability"], seed)
                pts.append({"win": 1.0, "draw": 0.5, "loss": 0.0}[res["outcome"]])
            rows.append({"target_distance_weight": -goal_w, "rival_separation_weight": sep_w,
                         "games": TUNE_GAMES, "mean_points": sum(pts) / len(pts)})
    best = max(rows, key=lambda r: (r["mean_points"], r["target_distance_weight"], -r["rival_separation_weight"]))
    return dict(DEFAULT_WEIGHTS, target_distance=best["target_distance_weight"],
                rival_separation=best["rival_separation_weight"]), rows


def depth_table(weights):
    """Nodes searched by Minimax and Alpha-Beta at each depth; values must match."""
    game = make_window_game(SEED + 17, 0, weights)
    rows = []
    for depth in range(1, int(OEL["adversary_search_depth"]) + 1):
        mm, ab = minimax(game, depth=depth), alpha_beta(game, depth=depth)
        assert abs(mm.value - ab.value) < 1e-9, f"value mismatch at depth {depth}"
        rows.append({"depth": depth, "minimax_nodes": mm.stats.nodes, "alphabeta_nodes": ab.stats.nodes,
                     "value": mm.value, "same_value": True})
    return rows


def play_games(weights):
    """GAMES games with the instance slip probability; counts W/D/L and replans."""
    depth, slip = int(OEL["adversary_search_depth"]), float(OEL["slip_probability"])
    rows = []
    for i in range(GAMES):
        seed = SEED + 10000 + i
        res = simulate(make_window_game(seed, i, weights), depth, slip, seed + 11)
        rows.append({"game": i, "seed": seed, "rival": OEL["adversary"], "depth": depth, "slip": slip,
                     "outcome": res["outcome"], "slip_events": res["slip_events"],
                     "replans": res["replans"], "move_attempts": res["move_attempts"]})
    return rows


def summary(rows):
    """W/D/L counts with 95% Wilson intervals plus replan totals."""
    n, out = len(rows), []
    for o in ("win", "draw", "loss"):
        k = sum(r["outcome"] == o for r in rows)
        lo, hi = confidence_interval(k / n, n)
        out.append({"metric": o, "count": k, "games": n, "rate": k / n, "ci95_low": lo, "ci95_high": hi})
    for m in ("slip_events", "replans"):
        out.append({"metric": f"total_{m}", "count": sum(r[m] for r in rows), "games": n,
                    "rate": sum(r[m] for r in rows) / n, "ci95_low": "", "ci95_high": ""})
    return out


def write_csv(name, rows):
    """Every CSV row carries the group stamp."""
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [dict(r, instance_id=INSTANCE_ID, group_stamp=GROUP_STAMP) for r in rows]
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def figure(depth_rows, sum_rows):
    """Two plots (node counts, outcomes) with the stamp at the bottom."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.6))
    d = [r["depth"] for r in depth_rows]
    ax[0].plot(d, [r["minimax_nodes"] for r in depth_rows], "o-", label="Minimax")
    ax[0].plot(d, [r["alphabeta_nodes"] for r in depth_rows], "s-", label="Alpha-Beta")
    ax[0].set(yscale="log", xlabel="depth", ylabel="nodes searched", title="Nodes per depth")
    ax[0].legend()
    wdl = [r for r in sum_rows if r["metric"] in ("win", "draw", "loss")]
    rates = [r["rate"] for r in wdl]
    err = [[r["rate"] - r["ci95_low"] for r in wdl], [r["ci95_high"] - r["rate"] for r in wdl]]
    ax[1].bar([r["metric"] for r in wdl], rates, yerr=err, capsize=5)
    ax[1].set(ylabel="rate", title="Outcomes with 95% Wilson CI")
    fig.text(0.5, 0.01, f"{GROUP_STAMP} | instance {INSTANCE_ID}", ha="center", fontsize=6)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(OUT / "task1_rival.png", dpi=150)


def main():
    print(GROUP_STAMP)
    print(f"instance {INSTANCE_ID}: rival={OEL['adversary']} depth={OEL['adversary_search_depth']} "
          f"slip={OEL['slip_probability']} window={WINDOW}x{WINDOW}")
    weights, tuning = tune_weights()
    depth_rows, games = depth_table(weights), play_games(weights)
    sums = summary(games)
    for name, rows in (("weight_tuning.csv", tuning), ("search_depths.csv", depth_rows),
                       ("games.csv", games), ("summary.csv", sums)):
        write_csv(name, rows)
    figure(depth_rows, sums)
    for r in depth_rows:
        print(f"depth {r['depth']}: minimax={r['minimax_nodes']} alpha-beta={r['alphabeta_nodes']}")
    for r in sums:
        print(r["metric"], r["count"], f"{r['rate']:.3f}", r["ci95_low"], r["ci95_high"])
    print("weights:", weights)
    print(GROUP_STAMP)
    return weights


if __name__ == "__main__":
    main()
