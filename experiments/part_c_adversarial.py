"""Reproducible Part C adversarial search and paired slip experiments."""
from __future__ import annotations

import csv
import hashlib
import random
from pathlib import Path

from config import CMS_IDS, GRID, GROUP_STAMP, INSTANCE, INSTANCE_ID
from part_a.environment import make_edges
from part_c.game import (DEFAULT_WEIGHTS, ReducedDeliveryGame, alpha_beta,
                         confidence_interval, minimax, render_move_svg,
                         rival_alpha_beta)
from world.grid import TERRAIN_NAMES

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "part_c"
SEED_BASE = int(hashlib.sha256("|".join(sorted(CMS_IDS)).encode()).hexdigest()[:12], 16)
DEPTH_LIMIT = int(INSTANCE["adversary_search_depth"])
GAMES = 30
HORIZON = 16


def csv_write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def identity(row):
    row["instance_id"] = INSTANCE_ID
    row["group_stamp"] = GROUP_STAMP
    return row


def reachable(start, goal, cells, edges):
    queue = [start]
    seen = {start}
    while queue:
        current = queue.pop(0)
        if current == goal:
            return True
        for source, target in edges:
            if source == current and target in cells and target not in seen:
                seen.add(target)
                queue.append(target)
    return False


def make_game(seed, horizon=HORIZON, weights=None, target_index=None):
    rng = random.Random(seed)
    start = tuple(INSTANCE["start"])
    stops = tuple(map(tuple, INSTANCE["delivery_stops"]))
    target = stops[(seed % len(stops)) if target_index is None else target_index]
    all_edges = make_edges(GRID, INSTANCE_ID, start, stops)
    row_low, row_high = sorted((start[0], target[0]))
    col_low, col_high = sorted((start[1], target[1]))
    padding = 3
    while True:
        r0, r1 = max(0, row_low-padding), min(GRID.shape[0]-1, row_high+padding)
        c0, c1 = max(0, col_low-padding), min(GRID.shape[1]-1, col_high+padding)
        cells = {(r,c) for r in range(r0,r1+1) for c in range(c0,c1+1)
                 if GRID[r,c] >= 0}
        edges = {(a,b) for a,b in all_edges if a in cells and b in cells}
        if reachable(start, target, cells, edges):
            break
        padding += 2
        if r0 == 0 and r1 == GRID.shape[0]-1 and c0 == 0 and c1 == GRID.shape[1]-1:
            raise RuntimeError("Could not make the generated target reachable in the local game window.")
    candidates = sorted(cells - {start, target},
                        key=lambda cell: (-abs(cell[0]-start[0])-abs(cell[1]-start[1]), cell))
    rival = candidates[rng.randrange(len(candidates))]
    cell_costs = {tuple(map(int, (r,c))): float(INSTANCE["terrain_cost"][TERRAIN_NAMES[int(GRID[r,c])]])
                  for r,c in cells}
    return ReducedDeliveryGame(cells, start, rival, [target], horizon=horizon,
                               allowed_edges=edges, weights=weights,
                               rival_type=INSTANCE["adversary"], cell_costs=cell_costs)


def simulate(game, depth, slip_probability, seed, planner_weights=None):
    rng = random.Random(seed)
    state = game.start_state
    slip_events = unexpected_slips = replans = attempts = 0
    movement_cost = 0.0
    rival_actions = []
    while game.terminal_value(state) is None:
        decision = alpha_beta(game, state, depth)
        intended = decision.move
        actual = intended
        attempts += 1
        if rng.random() < slip_probability:
            slip_events += 1
            actual = rng.choice([action for action, _ in game.legal_moves(state.agent)])
            if actual != intended:
                unexpected_slips += 1
                replans += 1
        previous = state.agent
        state = game.move(state, "agent", actual)
        if state.agent != previous:
            movement_cost += game.movement_cost(state.agent)
        if game.terminal_value(state) is not None:
            break
        rival_decision = rival_alpha_beta(game, state, depth)
        rival_actions.append(rival_decision.move)
        state = game.move(state, "rival", rival_decision.move)
    terminal = game.terminal_value(state)
    return {
        "outcome": "win" if terminal == 1 else "loss" if terminal == -1 else "draw",
        "slips": unexpected_slips, "slip_events": slip_events,
        "unexpected_slips": unexpected_slips, "replans": replans,
        "move_attempts": attempts,
        "slip_frequency": slip_events / max(1, attempts),
        "movement_cost": movement_cost, "final_agent": state.agent,
        "final_rival": state.rival, "target": game.targets[0],
        "rival_actions": "|".join(rival_actions),
        "final_target_distance": game._distance(state.agent, game.targets[0]),
        "final_rival_distance": game._distance(state.agent, state.rival),
    }


def tune_weights():
    weight_rows = []
    for goal_weight in (3.0, 5.0, 8.0):
        for separation_weight in (0.5, 1.0, 2.0):
            weights = dict(DEFAULT_WEIGHTS)
            weights["target_distance"] = -goal_weight
            weights["rival_separation"] = separation_weight
            outcomes = []
            scores = []
            target_distances = []
            for trial in range(4):
                seed = SEED_BASE + 2000 + trial
                game = make_game(seed, horizon=12, weights=weights, target_index=0)
                result = simulate(game, 2, 0.0, seed)
                outcomes.append(result["outcome"])
                scores.append({"win": 1.0, "draw": 0.5, "loss": 0.0}[result["outcome"]])
                target_distances.append(result["final_target_distance"])
            wins = outcomes.count("win")
            losses = outcomes.count("loss")
            weight_rows.append(identity({
                "target_distance_weight": -goal_weight,
                "rival_separation_weight": separation_weight,
                "games": len(outcomes), "wins": wins,
                "draws": outcomes.count("draw"), "losses": losses,
                "mean_points": sum(scores)/len(scores),
                "mean_final_target_distance": sum(target_distances)/len(target_distances),
            }))
    best = max(weight_rows, key=lambda row: (row["mean_points"], -row["losses"],
                                             -row["mean_final_target_distance"],
                                             row["target_distance_weight"],
                                             row["rival_separation_weight"]))
    weights = dict(DEFAULT_WEIGHTS)
    weights["target_distance"] = best["target_distance_weight"]
    weights["rival_separation"] = best["rival_separation_weight"]
    csv_write(OUT / "weight_tuning.csv", weight_rows)
    return weights, weight_rows, best


def run_depth_comparison(weights):
    game = make_game(SEED_BASE + 17, horizon=HORIZON, weights=weights, target_index=0)
    rows = []
    for depth in range(2, DEPTH_LIMIT + 1):
        mm = minimax(game, depth=depth)
        ab = alpha_beta(game, depth=depth)
        if abs(mm.value - ab.value) > 1e-9:
            raise AssertionError(f"Alpha-Beta value mismatch at depth {depth}.")
        pruning = 100.0 * (mm.stats.nodes-ab.stats.nodes) / max(1, mm.stats.nodes)
        rows.extend([
            identity({"depth": depth, "algorithm": "Minimax", "nodes": mm.stats.nodes,
                      "value": mm.value, "cutoffs": mm.stats.cutoffs,
                      "pruning_percent": 0.0, "selected_move": mm.move,
                      "rival_type": INSTANCE["adversary"]}),
            identity({"depth": depth, "algorithm": "Alpha-Beta", "nodes": ab.stats.nodes,
                      "value": ab.value, "cutoffs": ab.stats.cutoffs,
                      "pruning_percent": pruning, "selected_move": ab.move,
                      "rival_type": INSTANCE["adversary"]}),
        ])
    csv_write(OUT / "search_depths.csv", rows)
    render_move_svg(game, game.start_state, alpha_beta(game, depth=DEPTH_LIMIT),
                    OUT / "candidate_moves.svg", GROUP_STAMP, INSTANCE_ID)
    return rows, game


def run_games(weights):
    rows = []
    paired = {}
    for index in range(GAMES):
        seed = SEED_BASE + 10000 + index
        game = make_game(seed, horizon=HORIZON, weights=weights, target_index=0)
        deterministic = simulate(game, 2, 0.0, seed + 11)
        stochastic = simulate(game, 2, float(INSTANCE["slip_probability"]), seed + 11)
        paired[index] = (deterministic, stochastic)
        for condition, result in (("deterministic", deterministic),
                                  ("stochastic_slip", stochastic)):
            rows.append(identity({
                "scenario": index, "seed": seed, "condition": condition,
                "rival_type": game.rival_type, "depth": 2,
                "slip_probability": 0.0 if condition == "deterministic" else INSTANCE["slip_probability"],
                **result,
                "additional_route_cost": (stochastic["movement_cost"] - deterministic["movement_cost"]
                                          if condition == "stochastic_slip" else 0.0),
            }))
    csv_write(OUT / "game_results.csv", rows)
    summary = []
    for condition in ("deterministic", "stochastic_slip"):
        subset = [row for row in rows if row["condition"] == condition]
        n = len(subset)
        for outcome in ("win", "draw", "loss"):
            count = sum(row["outcome"] == outcome for row in subset)
            low, high = confidence_interval(count/n, n)
            summary.append(identity({"condition": condition, "metric": outcome,
                                     "count": count, "games": n,
                                     "rate": count/n, "ci95_low": low, "ci95_high": high}))
        summary.append(identity({"condition": condition, "metric": "mean_slip_events",
                                 "count": sum(row["slip_events"] for row in subset), "games": n,
                                 "rate": sum(row["slip_events"] for row in subset)/n,
                                 "ci95_low": "", "ci95_high": ""}))
        total_attempts = sum(int(row["move_attempts"]) for row in subset)
        total_slips = sum(int(row["slip_events"]) for row in subset)
        summary.append(identity({"condition": condition, "metric": "unexpected_slips",
                                 "count": sum(int(row["unexpected_slips"]) for row in subset),
                                 "games": n, "rate": sum(int(row["unexpected_slips"]) for row in subset)/n,
                                 "ci95_low": "", "ci95_high": ""}))
        summary.append(identity({"condition": condition, "metric": "slip_frequency",
                                 "count": total_slips, "games": total_attempts,
                                 "rate": total_slips/max(1,total_attempts),
                                 "ci95_low": "", "ci95_high": ""}))
        summary.append(identity({"condition": condition, "metric": "mean_replans",
                                 "count": sum(row["replans"] for row in subset), "games": n,
                                 "rate": sum(row["replans"] for row in subset)/n,
                                 "ci95_low": "", "ci95_high": ""}))
        summary.append(identity({"condition": condition, "metric": "mean_movement_cost",
                                 "count": sum(row["movement_cost"] for row in subset), "games": n,
                                 "rate": sum(row["movement_cost"] for row in subset)/n,
                                 "ci95_low": "", "ci95_high": ""}))
    stochastic_rows = [row for row in rows if row["condition"] == "stochastic_slip"]
    avg_extra = sum(row["additional_route_cost"] for row in stochastic_rows) / len(stochastic_rows)
    summary.append(identity({"condition": "paired_comparison", "metric": "mean_additional_route_cost",
                              "count": sum(row["additional_route_cost"] for row in stochastic_rows),
                              "games": GAMES, "rate": avg_extra, "ci95_low": "", "ci95_high": ""}))
    csv_write(OUT / "game_summary.csv", summary)
    return rows, summary


def graph_depth(rows):
    depths = sorted({row["depth"] for row in rows})
    width, height = 900, 500
    max_nodes = max(row["nodes"] for row in rows) or 1
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="#f6faf8"/><text x="450" y="32" text-anchor="middle" font-size="22" fill="#17362d">Minimax and Alpha-Beta node counts</text>']
    for idx, depth in enumerate(depths):
        group_x=110+idx*125
        for j,algorithm in enumerate(("Minimax","Alpha-Beta")):
            row=next(r for r in rows if r["depth"]==depth and r["algorithm"]==algorithm)
            bar_h=330*row["nodes"]/max_nodes; x=group_x+j*42; y=410-bar_h
            color="#c18b30" if j==0 else "#18876d"
            parts.append(f'<rect x="{x}" y="{y:.1f}" width="32" height="{bar_h:.1f}" fill="{color}"/><text x="{x+16}" y="{y-6:.1f}" text-anchor="middle" font-size="9" fill="#273d35">{row["nodes"]}</text>')
        parts.append(f'<text x="{group_x+36}" y="435" text-anchor="middle" font-size="12" fill="#273d35">Depth {depth}</text>')
    parts.append(f'<text x="10" y="480" font-size="9" fill="#52665f">{GROUP_STAMP} | instance_id: {INSTANCE_ID}</text></svg>')
    (OUT/"search_nodes.svg").write_text("".join(parts),encoding="utf-8")


def graph_outcomes(rows):
    width,height=980,560
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="#f6faf8"/><text x="490" y="32" text-anchor="middle" font-size="22" fill="#17362d">Game outcomes with 95% Wilson intervals</text>']
    conditions=("deterministic","stochastic_slip"); outcomes=("win","draw","loss"); colors=("#18876d","#d89a38","#cc5b50")
    for ci,condition in enumerate(conditions):
        for oi,outcome in enumerate(outcomes):
            subset=[r for r in rows if r["condition"]==condition]
            count=sum(r["outcome"]==outcome for r in subset); rate=count/len(subset)
            low,high=confidence_interval(rate,len(subset)); x=200+ci*410+oi*90
            bar_h=300*rate; y=420-bar_h
            parts.append(f'<rect x="{x}" y="{y:.1f}" width="58" height="{bar_h:.1f}" fill="{colors[oi]}"/><line x1="{x+29}" x2="{x+29}" y1="{420-300*high:.1f}" y2="{420-300*low:.1f}" stroke="#243a33" stroke-width="2"/><line x1="{x+20}" x2="{x+38}" y1="{420-300*high:.1f}" y2="{420-300*high:.1f}" stroke="#243a33"/><line x1="{x+20}" x2="{x+38}" y1="{420-300*low:.1f}" y2="{420-300*low:.1f}" stroke="#243a33"/><text x="{x+29}" y="{y-8:.1f}" text-anchor="middle" font-size="11" fill="#243a33">{count}/{len(subset)}</text><text x="{x+29}" y="445" text-anchor="middle" font-size="11" fill="#52665f">{outcome}</text>')
        parts.append(f'<text x="{410+ci*410}" y="480" text-anchor="middle" font-size="13" fill="#243a33">{condition}</text>')
    parts.append(f'<text x="10" y="540" font-size="9" fill="#52665f">{GROUP_STAMP} | instance_id: {INSTANCE_ID}</text></svg>')
    (OUT/"game_outcomes.svg").write_text("".join(parts),encoding="utf-8")


def graph_weights(rows):
    width,height=960,480
    parts=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}"><rect width="100%" height="100%" fill="#f6faf8"/><text x="480" y="30" text-anchor="middle" font-size="21" fill="#17362d">Evaluation weight grid search, mean game points</text>']
    maximum=max((r["mean_points"] for r in rows),default=1) or 1
    for index,row in enumerate(rows):
        x=65+(index%3)*290; y=70+(index//3)*120; h=70*row["mean_points"]/maximum
        parts.append(f'<rect x="{x}" y="{y+70-h:.1f}" width="210" height="{h:.1f}" fill="#16856a"/><text x="{x+105}" y="{y+65}" text-anchor="middle" font-size="11" fill="#243a33">d={row["target_distance_weight"]}, sep={row["rival_separation_weight"]}, pts={row["mean_points"]:.2f}</text>')
    parts.append(f'<text x="10" y="465" font-size="9" fill="#52665f">{GROUP_STAMP} | instance_id: {INSTANCE_ID}</text></svg>')
    (OUT/"weight_tuning.svg").write_text("".join(parts),encoding="utf-8")


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    print(GROUP_STAMP)
    print(f"instance_id: {INSTANCE_ID}; rival={INSTANCE['adversary']}; generated depth={DEPTH_LIMIT}")
    weights,tuning_rows,best=tune_weights()
    print("Selected evaluation weights:",weights)
    depth_rows,_=run_depth_comparison(weights)
    for depth in range(2,DEPTH_LIMIT+1):
        mm=next(r for r in depth_rows if r["depth"]==depth and r["algorithm"]=="Minimax")
        ab=next(r for r in depth_rows if r["depth"]==depth and r["algorithm"]=="Alpha-Beta")
        print(f"depth={depth} minimax_nodes={mm['nodes']} alpha_beta_nodes={ab['nodes']} pruned={ab['pruning_percent']:.2f}% value={ab['value']:.3f}")
    game_rows,summary=run_games(weights)
    for condition in ("deterministic","stochastic_slip"):
        rows=[r for r in game_rows if r["condition"]==condition]
        counts={outcome:sum(r["outcome"]==outcome for r in rows) for outcome in ("win","draw","loss")}
        print(f"{condition}: n={len(rows)} outcomes={counts}")
    print("Mean paired additional movement cost:", next(r["rate"] for r in summary if r["metric"]=="mean_additional_route_cost"))
    graph_depth(depth_rows)
    graph_outcomes(game_rows)
    graph_weights(tuning_rows)
    print(f"Part C evidence saved to {OUT}")
    return weights


if __name__=="__main__":
    main()
