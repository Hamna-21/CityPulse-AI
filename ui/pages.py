"""Streamlit page renderers. Each page calls existing AEGIS backends."""
import json
import html
import streamlit as st
import numpy as np
import time

from common import stamp
from config import GRID
from part_c.game import (DEFAULT_WEIGHTS, ReducedDeliveryGame, rival_alpha_beta,
                         rival_minimax)
from project.dispatcher import CityPulseDispatcher as AEGISCommandInterface
from world.fog import observe
from world.transitions import legal_neighbors

from .backend import (INSTANCE, PLANNERS, ROOT, read_csv, make_problem,
                      custom_mission, generated_scenario, make_edges,
                      official_mission, validate_mission)
from .config import AppContext
from .components import draw, hero
from .mission import (advance_mission_tick, create_mission_state,
                      planned_arrival_rows)


def live_fleet_operations(ctx):
    """Main project view with an incremental, stateful company day."""
    from project.live_fleet import new_official_day

    st.title("Live Fleet Operations")
    st.caption("Three company vehicles, 47 official daily parcels and the generated disruptions. "
               "The map and tables below come from the current simulation state.")
    mode = st.radio("Live routing configuration", ["C1 ordinary A*", "C2 Bayesian risk-aware A*"],
                    horizontal=True, key="fleet_mode")
    mode_id = mode[:2]
    if "fleet_day" not in st.session_state or st.session_state.get("fleet_mode_active") != mode_id:
        try:
            st.session_state["fleet_day"], st.session_state["fleet_previews"] = new_official_day(mode=mode_id)
            st.session_state["fleet_playing"] = False
            st.session_state["fleet_mode_active"] = mode_id
        except RuntimeError as exc:
            st.error(str(exc))
            return
    if st.session_state.pop("citypulse_run_live_now", False):
        st.session_state["fleet_playing"] = True
    if st.session_state.get("fleet_playing", False):
        _live_fleet_panel_running()
    else:
        _live_fleet_panel_paused()


@st.fragment(run_every="600ms")
def _live_fleet_panel_running():
    _render_live_fleet_panel()


@st.fragment
def _live_fleet_panel_paused():
    _render_live_fleet_panel()


def _render_live_fleet_panel():
    from project.live_fleet import fleet_snapshot, new_official_day
    from ui.fleet_map import VEHICLE_COLORS, draw_fleet_map

    day = st.session_state["fleet_day"]
    playing = bool(st.session_state.get("fleet_playing", False))
    finished = day.clock // 120 >= day.ext["horizon_slots"]
    controls = st.columns([1, 1, 1, 1, 1, 2], vertical_alignment="bottom")
    start = controls[0].button("Start", key="fleet_start", type="primary",
                               disabled=playing or day.clock > 0 or finished, width="stretch")
    pause = controls[1].button("Pause", key="fleet_pause", disabled=not playing, width="stretch")
    resume = controls[2].button("Resume", key="fleet_resume",
                                disabled=playing or day.clock == 0 or finished, width="stretch")
    step = controls[3].button("Step", key="fleet_step", disabled=playing or finished, width="stretch")
    reset = controls[4].button("Reset", key="fleet_reset", width="stretch")
    speed = controls[5].select_slider("Ticks per refresh", options=[1, 5, 10, 20, 40],
                                      value=10, key="fleet_speed")
    if reset:
        day, previews = new_official_day(mode=st.session_state["fleet_mode_active"])
        st.session_state["fleet_day"] = day
        st.session_state["fleet_previews"] = previews
        st.session_state["fleet_playing"] = False
    else:
        if pause:
            st.session_state["fleet_playing"] = False
        if start or resume:
            st.session_state["fleet_playing"] = True
        if step:
            day.step()
            st.session_state["fleet_playing"] = False
        elif st.session_state["fleet_playing"]:
            for _ in range(int(speed)):
                if not day.step():
                    st.session_state["fleet_playing"] = False
                    break
            if day.clock // 120 >= day.ext["horizon_slots"]:
                st.session_state["fleet_playing"] = False
    if reset or pause or start or resume or (playing and not st.session_state["fleet_playing"]):
        st.rerun(scope="app")
    snapshot = fleet_snapshot(day, st.session_state["fleet_previews"])
    clock_col, state_col = st.columns([3, 2], vertical_alignment="bottom")
    clock_col.write(f"**Simulation clock:** tick {snapshot['clock']} / {snapshot['horizon']}  |  "
                    f"slot {min(snapshot['slot'], day.ext['horizon_slots'])} / {day.ext['horizon_slots']}")
    state_col.write("**State:** " + ("Finished" if snapshot["finished"] else
                                     "Running" if st.session_state["fleet_playing"] else "Paused"))
    st.progress(min(1.0, snapshot["clock"] / snapshot["horizon"]))

    counts = snapshot["counts"]
    metrics = st.columns(6)
    for column, label, value in zip(metrics,
                                    ("Pending", "In transit", "Delivered", "Late", "Rush parcels", "Route cost"),
                                    (counts["pending"], counts["in-transit"], counts["delivered"],
                                     counts["late"], snapshot["rush_count"], f"{snapshot['cost']:.0f}")):
        column.metric(label, value)
    st.subheader("Live city map")
    st.caption(f"This is the official {GRID.shape[0]} by {GRID.shape[1]} city grid. "
               "A cell is identified by (row, column). White is road, pale green is grass, "
               "tan is mud, pale blue is ford and grey is blocked. "
               "The vehicle and parcel markers sit on these actual grid cells.")
    draw_fleet_map(snapshot)

    with st.expander("Inspect a grid cell", expanded=False):
        from world.grid import TERRAIN_NAMES
        from world.transitions import legal_neighbors
        inspect_cols = st.columns(2)
        row = inspect_cols[0].number_input("Grid row", min_value=0,
                                           max_value=int(GRID.shape[0] - 1),
                                           value=int(day.depot[0]), key="fleet_grid_row")
        col = inspect_cols[1].number_input("Grid column", min_value=0,
                                           max_value=int(GRID.shape[1] - 1),
                                           value=int(day.depot[1]), key="fleet_grid_column")
        cell = (int(row), int(col))
        code = int(GRID[cell])
        terrain = TERRAIN_NAMES.get(code, "blocked")
        exits = legal_neighbors(GRID, cell, day.edges) if code >= 0 else []
        here = [p["id"] for p in snapshot["parcels"] if p["destination"] == cell]
        present = [v["id"] for v in snapshot["vehicles"] if v["position"] == cell]
        incoming = next((a for a, b in day.edges if tuple(b) == cell), None)
        factor = (day.risk_multiplier(incoming, cell)
                  if incoming is not None and day.risk_multiplier else 1.0)
        base_cost = INSTANCE["terrain_cost"].get(terrain)
        st.write({"cell": cell, "terrain": terrain,
                  "base entry cost": base_cost,
                  "delay probability from one incoming road":
                  (factor - 1) / day.ext["risk_lambda"] if day.risk_multiplier else None,
                  "adjusted entry cost": base_cost * factor if base_cost is not None else None,
                  "legal one-way exits": exits, "vehicles here": present,
                  "parcel destinations here": here})
    if snapshot["risk_routing"]:
        st.caption("C2 uses the learned Bayesian delay probability and the official risk factor "
                   "on each planned road entry. Hover over a dashed route cell for its base and adjusted cost.")
        st.dataframe(snapshot["risk_steps"][:20], width="stretch", hide_index=True,
                     alt="Bayesian delay probability and adjusted road entry costs for planned route cells")

    st.subheader("What the AI is doing")
    schedule = snapshot["schedule_info"]
    ai_rows = []
    if schedule:
        ai_rows.append({"Algorithm": "CSP: MRV, backtracking, forward checking",
                        "Actual evidence": f"{schedule['assigned']} assigned; "
                        f"validator {'PASS' if schedule['valid'] else 'FAIL'}; "
                        f"{schedule['assignments_tried']} assignments tried",
                        "Where to inspect": "Parcel manifest below"})
    route_events = [e for e in day.events if e["kind"] == "route_plan"]
    ai_rows.append({"Algorithm": "A* route search",
                    "Actual evidence": f"{len(route_events)} route searches; "
                    f"{sum(len(v['actual_route']) - 1 for v in snapshot['vehicles'])} "
                    "executed vehicle moves",
                    "Where to inspect": "Dashed plans and solid paths on the grid"})
    ai_rows.append({"Algorithm": "Alpha-Beta rival search",
                    "Actual evidence": f"{snapshot['adversarial_searches']} searches; "
                    f"{snapshot['adversarial_nodes']} nodes evaluated; "
                    f"{len(snapshot['rival_path']) - 1 if snapshot['rival_path'] else 0} rival moves",
                    "Where to inspect": "Rival path and event log below"})
    ai_rows.append({"Algorithm": "Alpha-Beta vehicle decisions",
                    "Actual evidence": f"{snapshot['vehicle_searches']} close-encounter searches; "
                    f"{snapshot['vehicle_search_nodes']} nodes evaluated",
                    "Where to inspect": "Latest AI decisions and movement path"})
    ai_rows.append({"Algorithm": "Stochastic slips and replanning",
                    "Actual evidence": f"{snapshot['slips']} slips; {snapshot['replans']} replans",
                    "Where to inspect": "Solid paths and latest AI decisions below"})
    ai_rows.append({"Algorithm": "Minimax reference",
                    "Actual evidence": "Runs on the Rival Intelligence page for comparison",
                    "Where to inspect": "03 The Rival"})
    ai_rows.append({"Algorithm": "Bayesian delivery risk",
                    "Actual evidence": "Risk-aware routing active" if snapshot["risk_routing"] else
                    "Standard live run: risk-aware routing is off",
                    "Where to inspect": "Company Operations risk comparison"})
    ai_rows.append({"Algorithm": "CSP disruption recovery",
                    "Actual evidence": f"{sum(e['kind'] == 'reschedule' for e in day.events)} "
                    "rescheduling attempts",
                    "Where to inspect": "Disruption records below"})
    schedule_file = ROOT / "results" / "citypulse" / "scheduling.csv"
    if schedule_file.is_file():
        stress = [row for row in read_csv(schedule_file)
                  if row.get("method") == "min_conflicts" and row.get("size") == "stress"]
        if stress:
            ai_rows.append({"Algorithm": "Min-conflicts stress solver",
                            "Actual evidence": "Independent validator " +
                            ("PASS" if str(stress[0].get("validator_ok", "")).lower() == "true"
                             else "FAIL") + f" for {stress[0].get('parcels')} parcels",
                            "Where to inspect": "Company Operations, Fleet scheduling"})
    risk_file = ROOT / "results" / "citypulse" / "risk_queries.csv"
    if risk_file.is_file():
        risk_queries = read_csv(risk_file)
        sample_sizes = sorted({str(row.get("samples")) for row in risk_queries if row.get("samples")})
        ai_rows.append({"Algorithm": "Bayesian CPTs, exact inference, rejection sampling",
                        "Actual evidence": f"{len(risk_queries)} saved query comparisons; "
                        f"sample sizes {', '.join(sample_sizes)}",
                        "Where to inspect": "Company Operations, Bayesian risk intelligence"})
    ai_rows.append({"Algorithm": "LLM tool selection and validation",
                    "Actual evidence": "Runs only when you submit a dispatcher request",
                    "Where to inspect": "04 The Dispatcher"})
    st.dataframe(ai_rows, width="stretch", hide_index=True,
                 alt="Live algorithm evidence from the company simulation")
    if snapshot["ai_events"]:
        with st.expander("Latest AI decisions and their inputs", expanded=True):
            st.dataframe(snapshot["ai_events"], width="stretch", hide_index=True,
                         alt="Actual route search, rival search, slip and recovery events")
    else:
        st.caption("Press Step or Start to see actual route searches, movement and recovery decisions.")

    st.subheader("Company vehicles")
    cards = st.columns(3)
    for column, vehicle in zip(cards, snapshot["vehicles"]):
        with column.container(border=True):
            vid = vehicle["id"]
            st.markdown(f'<span style="color:{VEHICLE_COLORS[vid]};font-weight:800">'
                        f'{vid}</span>  |  position {vehicle["position"]}', unsafe_allow_html=True)
            st.write(f"Load {len(vehicle['load'])} / {vehicle['capacity']}  |  "
                     f"Assigned {len(vehicle['assigned'])} parcels")
            st.caption(f"Planned route: {len(vehicle['planned_route'])} cells "
                       f"({vehicle['route_kind']})  |  actual movements: "
                       f"{max(0, len(vehicle['actual_route']) - 1)}")
            st.caption("On board: " + (", ".join(vehicle["load"]) if vehicle["load"] else "none"))

    st.subheader("Parcel manifest and assignments")
    chosen = st.selectbox("Show assigned parcels", ["All vehicles", "V1", "V2", "V3"],
                          key="fleet_vehicle_filter")
    manifest = [p for p in snapshot["parcels"]
                if chosen == "All vehicles" or p["vehicle"] == chosen]
    st.caption(f"Showing {len(manifest)} of {len(snapshot['parcels'])} parcels. "
               "All 47 daily IDs appear on the map at their destination; rush IDs appear at slot 9.")
    st.dataframe([{"Parcel ID": p["id"], "Vehicle": p["vehicle"] or "Unassigned",
                   "Destination": str(p["destination"]), "Load slot": p["assigned_slot"],
                   "Deadline slot": p["deadline"], "Type": p["kind"],
                   "Status": p["state"]} for p in manifest],
                 width="stretch", hide_index=True, alt="Live parcel IDs, vehicle assignments and deadlines")

    st.subheader("Rival and disruptions")
    st.write(f"Chaser location: {snapshot['rival']}  |  "
             f"interceptions: {snapshot['interceptions']}  |  "
             f"slips: {snapshot['slips']}  |  replans: {snapshot['replans']}")
    active = []
    if snapshot["slot"] < day.depot_closed_until:
        active.append("Depot outage")
    if snapshot["slot"] < day.swarm_until:
        active.append("Rival swarm")
    st.write("Active disruptions: " + (", ".join(active) if active else "none"))
    if snapshot["disruptions"]:
        st.dataframe(snapshot["disruptions"], width="stretch", hide_index=True,
                     alt="Triggered disruptions and automatic recovery decisions")
    else:
        st.caption("Depot outage starts at slot 2, rival swarm at slot 5 and rush parcels at slot 9.")
    with st.expander("Recent movement and delivery events"):
        st.dataframe(snapshot["recent_events"], width="stretch", hide_index=True,
                     alt="Recent actual vehicle movement, rival movement and parcel events")
    if snapshot["finished"]:
        valid, errors = day.validate_events()
        st.success("Completed day passed independent event validation" if valid else
                   f"Event validation failed: {errors[:5]}")


def _route_step_rows(grid, path, stops, instance_id=None):
    terrain_names = {0: "road", 1: "grass", 2: "mud", 3: "ford"}
    stops = [tuple(stop) for stop in stops]
    reached = list(dict.fromkeys(tuple(cell) for cell in path if tuple(cell) in stops))
    delivery_number = {cell: index + 1 for index, cell in enumerate(reached)}
    rows = []
    running_cost = 0.0
    for step, cell in enumerate(path):
        cell = tuple(cell)
        terrain = terrain_names.get(int(grid[cell]), "unknown")
        move_cost = 0.0 if step == 0 else float(INSTANCE["terrain_cost"].get(terrain, 0.0))
        running_cost += move_cost
        rows.append({
            "Step": step,
            "Position (row, column)": f"({cell[0]}, {cell[1]})",
            "Terrain": terrain,
            "Move cost": move_cost,
            "Terrain cost so far": running_cost,
            "Delivery": f"Delivery {delivery_number[cell]}" if cell in delivery_number else "",
            "team_members": stamp(),
            "instance_id": instance_id or INSTANCE.get("instance_id", "unknown"),
        })
    return rows


def _build_rival_game(ctx, agent_position, rival_position, target, rival_type, depth,
                      one_way):
    radius = max(4, depth + 1)
    passable = set()
    for center in (agent_position, rival_position):
        passable.update((r, c)
                        for r in range(max(0, center[0] - radius),
                                       min(ctx.grid.shape[0], center[0] + radius + 1))
                        for c in range(max(0, center[1] - radius),
                                       min(ctx.grid.shape[1], center[1] + radius + 1))
                        if ctx.grid[r, c] >= 0)
    passable.update((tuple(agent_position), tuple(rival_position), tuple(target)))
    edges = None
    if one_way:
        edges = {(a, b) for a, b in make_edges(
            ctx.grid, getattr(ctx, "instance_id", INSTANCE["instance_id"]),
            ctx.start, ctx.stops) if a in passable and b in passable}
    horizon = max(12, int(INSTANCE["adversary_search_depth"]) + 1)
    return ReducedDeliveryGame(passable, tuple(agent_position), tuple(rival_position),
                               [tuple(target)], horizon=horizon,
                               allowed_edges=edges, rival_type=rival_type)


def _tree_svg(tree, selected_path=(), max_nodes=60, width=1800,
              show_bounds=False):
    if not tree:
        return ""
    by_id = {node["id"]: node for node in tree}
    children = {}
    for node in tree:
        if node["parent"] is not None:
            children.setdefault(node["parent"], []).append(node["id"])
    principal = set(selected_path)
    ordered = []
    queue = [tree[0]["id"]]
    while queue and len(ordered) < max_nodes:
        node_id = queue.pop(0)
        ordered.append(node_id)
        queue.extend(children.get(node_id, []))
    for node_id in selected_path:
        if node_id not in ordered:
            ordered.append(node_id)
    layers = {}
    for node_id in ordered:
        level = int(tree[0]["remaining"] - by_id[node_id]["remaining"])
        layers.setdefault(level, []).append(node_id)
    width = max(1000, int(width))
    height = max(layers) * 112 + 100
    width = max(width, max(map(len, layers.values())) * 145)
    positions = {}
    for level, ids in layers.items():
        y = 52 + level * 112
        for i, node_id in enumerate(ids):
            positions[node_id] = (width * (i + 1) / (len(ids) + 1), y)
    svg = [f'<div style="max-width:100%;overflow:auto;border:1px solid #17130f;border-radius:8px;background:#fff"><svg xmlns="http://www.w3.org/2000/svg" width="{width}px" height="{height}px" viewBox="0 0 {width} {height}" role="img" aria-label="Game tree from the selected adversarial search">']
    for node_id in ordered:
        node = by_id[node_id]
        parent = node["parent"]
        if parent in positions:
            x1, y1 = positions[parent]
            x2, y2 = positions[node_id]
            selected_edge = node_id in principal and parent in principal
            color = "#17130f" if node["kind"] == "pruned" else ("#f26a1b" if selected_edge else "#8a7f6c")
            dash = ' stroke-dasharray="6 5"' if node["kind"] == "pruned" else ""
            line_width = 3 if selected_edge else 1.4
            svg.append(f'<line x1="{x1:.1f}" y1="{y1+31:.1f}" x2="{x2:.1f}" y2="{y2-31:.1f}" stroke="{color}" stroke-width="{line_width}"{dash}/>')
    for node_id in ordered:
        node = by_id[node_id]
        x, y = positions[node_id]
        kind = node["kind"]
        if kind == "pruned":
            fill, stroke = "#d4d4d0", "#17130f"
        elif node_id in principal:
            fill, stroke = "#fbd3b6", "#f26a1b"
        elif node["actor"] == "MAX":
            fill, stroke = "#f7f7f5", "#17130f"
        else:
            fill, stroke = "#f7f7f5", "#f26a1b"
        move = html.escape(str(node["action"] or "root"))
        score = (f"leaf={node['score']:.1f}" if kind == "leaf" and node["score"] is not None
                 else ("pruned" if kind == "pruned" else f"d={node['remaining']}"))
        if show_bounds:
            alpha = node.get("alpha", -float("inf"))
            beta = node.get("beta", float("inf"))
            state_detail = f"α={alpha:.1f} β={beta:.1f}"
            if kind == "leaf":
                state_detail = f"v={node['score']:.1f} " + state_detail
            elif kind == "pruned":
                state_detail = "cutoff " + state_detail
        else:
            state_detail = score
        tooltip = html.escape(
            f"{node['actor']} {move}; {score}; alpha={node.get('alpha')}; beta={node.get('beta')}; "
            f"agent={node['agent']}; rival={node['rival']}", quote=True)
        svg.append(f'<g><title>{tooltip}</title><rect x="{x-62:.1f}" y="{y-31:.1f}" width="124" height="62" rx="7" fill="{fill}" stroke="{stroke}" stroke-width="{2.4 if node_id in principal else 1.2}"/>')
        svg.append(f'<text x="{x:.1f}" y="{y-12:.1f}" text-anchor="middle" font-family="Georgia,serif" font-size="12" font-weight="700" fill="#17130f">{node["actor"]}</text>')
        svg.append(f'<text x="{x:.1f}" y="{y+3:.1f}" text-anchor="middle" font-family="Georgia,serif" font-size="10" fill="#3a3226">{move}</text>')
        svg.append(f'<text x="{x:.1f}" y="{y+19:.1f}" text-anchor="middle" font-family="Georgia,serif" font-size="8.5" fill="#3a3226">{html.escape(state_detail)}</text></g>')
    svg.append("</svg></div>")
    return "".join(svg)


def _candidate_rows(game, decision, actor_position, attribution):
    legal = dict(game.legal_moves(actor_position))
    return [{"move": action, "next position": legal.get(action),
             "minimax value": score, "selected": action == decision.move,
             **attribution}
            for action, score in decision.candidates]


def _render_search_tree(decision, label, show_bounds, width):
    st.markdown(f"**{label} game tree**")
    st.caption("MAX nodes are delivery-agent choices. MIN nodes are rival choices. Green outlines mark the selected minimax path; pale nodes were explored; dashed red branches were pruned by Alpha-Beta. Leaf labels show evaluation values.")
    st.markdown(_tree_svg(decision.stats.tree, decision.stats.selected_path,
                          max_nodes=60, width=width, show_bounds=show_bounds),
                unsafe_allow_html=True)
    shown = min(60, len(decision.stats.tree))
    if len(decision.stats.tree) > shown:
        st.caption(f"Showing up to 60 breadth-first tree entries plus the selected path, from {len(decision.stats.tree)} captured records. Scroll horizontally to pan; adjust tree width to zoom.")


def world_model(ctx):
    hero("A · WORLD MODEL", "The generated city", "Inspect the actual CMS-generated world and its active environmental rules.")

    official_twists = set(INSTANCE.get("twists", ()))
    st.session_state.setdefault("mission_fog", "fog_partial_observability" in official_twists)
    st.session_state.setdefault("mission_oneway", "one_way_streets" in official_twists)
    st.session_state.setdefault("mission_deadlines", True)
    st.session_state.setdefault("mission_fog_radius", int(INSTANCE.get("fog_radius_assumption", 4)))
    fog_on = bool(st.session_state["mission_fog"])
    one_way_on = bool(st.session_state["mission_oneway"])
    deadline_on = bool(st.session_state["mission_deadlines"])
    radius = int(st.session_state["mission_fog_radius"])
    observed, mask = observe(ctx.grid, ctx.start, radius) if fog_on else (ctx.grid, np.ones(ctx.grid.shape, dtype=bool))
    survey, notes = st.columns([3, 1])
    with notes:
        lens = st.radio("City lens", ["Terrain survey", "Agent perception"])
        st.caption(f"{ctx.grid.shape[0]} × {ctx.grid.shape[1]} cells | " + " · ".join(f"{name} {cost}" for name, cost in INSTANCE["terrain_cost"].items()))
        row = st.number_input("Survey row", 0, int(ctx.grid.shape[0]-1), int(ctx.start[0]))
        col = st.number_input("Survey column", 0, int(ctx.grid.shape[1]-1), int(ctx.start[1]))
        cell = (int(row), int(col))
        terrain = {0:"road", 1:"grass", 2:"mud", 3:"ford"}.get(int(ctx.grid[cell]), "obstacle")
        if lens == "Agent perception" and not mask[cell]:
            st.code(f"{cell} | outside perception")
        else:
            st.code(f"{cell} | {terrain}\nEntry cost: {INSTANCE['terrain_cost'].get(terrain, 'blocked')}")
        st.caption(f"Blocked cells: {np.count_nonzero(ctx.grid < 0)/ctx.grid.size:.1%} | Rival: {INSTANCE['adversary']} | Slip: {INSTANCE['slip_probability']:.0%}")
    with survey:
        draw(ctx.grid, ctx.start, ctx.rival, ctx.stops, [], fog=radius if fog_on and lens == "Agent perception" else None, search_windows=[(cell, 0, "#f26a1b")])
    st.caption(f"Visible cells: {int(mask.sum())} of {ctx.grid.size}. One-way mode: {'on' if one_way_on else 'off'}. Deadlines: {'on' if deadline_on else 'off'}.")

    st.subheader("PEAS and environment")
    st.graphviz_chart('digraph {rankdir=LR; node [shape=plaintext]; Environment -> Sensors -> Agent -> Actuators -> Environment; Agent -> Performance [label="evaluated by"]; }')
    peas = [
        {"element": "Performance", "description": "Deliver every parcel, minimize terrain and late penalties, and avoid illegal moves."},
        {"element": "Environment", "description": f"{ctx.grid.shape[0]} by {ctx.grid.shape[1]} grid with weighted terrain, obstacles, fog={fog_on}, one-way streets={one_way_on}, deadlines={deadline_on}, and a rival."},
        {"element": "Actuators", "description": "Move to a legal adjacent cell, deliver at a stop, and replan after new observations or slips."},
        {"element": "Sensors", "description": f"Position, deliveries, rival state, and terrain within the configured fog radius ({radius})."},
    ]
    st.dataframe(peas, width="stretch", hide_index=True)
    classifications = [
        {"property": "Fully or partially observable", "classification": "Partially observable" if fog_on else "Fully observable", "reason": "Fog hides cells outside the sensing radius." if fog_on else "Fog is disabled, so the full grid is available."},
        {"property": "Deterministic or stochastic", "classification": "Stochastic" if float(st.session_state.get("mission_slip", INSTANCE["slip_probability"])) > 0 else "Deterministic", "reason": "Slip is sampled by mission execution." if float(st.session_state.get("mission_slip", INSTANCE["slip_probability"])) > 0 else "Slip probability is zero."},
        {"property": "Episodic or sequential", "classification": "Sequential", "reason": "Moves change position and delivery progress."},
        {"property": "Static or dynamic", "classification": "Dynamic during execution", "reason": "Agent and rival positions evolve each turn."},
        {"property": "Discrete or continuous", "classification": "Discrete", "reason": "Cells, actions, and delivery flags are discrete."},
        {"property": "Single-agent or multi-agent", "classification": "Multi-agent", "reason": f"A {INSTANCE.get('adversary', 'chaser')} rival acts in the same world."},
    ]
    st.dataframe(classifications, width="stretch", hide_index=True)
    st.caption("AEGIS is model-based and goal-directed, with cost-sensitive utility. A simple reflex rule cannot plan a multi-stop route or revise beliefs under fog.")

    current_edges = make_edges(ctx.grid, ctx.instance_id, ctx.start, ctx.stops) if one_way_on else None
    exits = legal_neighbors(ctx.grid, ctx.start, current_edges)
    st.caption(f"Demonstration from generated start {ctx.start}: {len(exits)} legal next cells. Active outgoing street rules are used by the same planner and simulator.")
    st.caption(stamp())


def route_planning(ctx):
    hero("B · ROUTE PLANNING", "Multi-delivery search", "Run one of the six implemented planners on the active mission.")
    snapshot = st.session_state.get("rival_snapshot")
    mission_state = st.session_state.get("mission_state", {})
    if snapshot:
        mission_ctx = AppContext(snapshot["grid"], tuple(snapshot["start"]),
                                 tuple(snapshot["rival_start"]), list(snapshot["stops"]),
                                 snapshot["instance_id"])
        mission_start = tuple(mission_state.get("agent", mission_ctx.start))
        mission_rival = tuple(mission_state.get("rival", mission_ctx.rival))
        delivered = set(mission_state.get("delivered", set()))
        mission_stops = [stop for index, stop in enumerate(mission_ctx.stops)
                         if index not in delivered]
    else:
        mission_ctx, mission_start, mission_rival, mission_stops = ctx, ctx.start, ctx.rival, list(ctx.stops)
    st.caption(f"Instance {mission_ctx.instance_id} | {stamp()}")
    st.session_state.setdefault("route_planner", "A*")
    planner = st.selectbox("Search algorithm", list(PLANNERS), key="route_planner")
    if st.button("Plan route", type="primary", key="route_planning_run"):
        one_way = bool(st.session_state.get("mission_oneway", "one_way_streets" in INSTANCE.get("twists", ())))
        fog = bool(st.session_state.get("mission_fog", "fog_partial_observability" in INSTANCE.get("twists", ())))
        radius = int(st.session_state.get("mission_fog_radius", INSTANCE.get("fog_radius_assumption", 4)))
        edges = make_edges(mission_ctx.grid, mission_ctx.instance_id, mission_start, mission_stops) if one_way else None
        problem = make_problem(mission_ctx.grid, mission_start, mission_stops, one_way=one_way,
                               allowed_edges=edges, fog_enabled=fog, fog_radius=radius,
                               instance_id=mission_ctx.instance_id)
        if not st.session_state.get("mission_deadlines", True):
            problem.deadlines = ()
        result = PLANNERS[planner](problem)
        microscope = []
        cost = 0.0
        previous = None
        for state in getattr(result, "states", ()):
            if previous is not None:
                cost += next(edge for successor, edge in problem.successors(previous) if successor == state)
            estimate = problem.heuristic(state)
            microscope.append({"Cell": str(state.position), "Delivered stops": str(sorted(i+1 for i in state.delivered)),
                               "g": cost, "h": estimate, "f": cost + estimate,
                               "Visible cells": len(state.known_cells) if problem.fog_enabled else int(problem.grid.size)})
            previous = state
        st.session_state["route_planning_result"] = {
            "found": result.found, "cost": result.cost, "nodes": result.nodes_expanded,
            "runtime": result.runtime_seconds, "path": [tuple(cell) for cell in result.path],
            "algorithm": planner, "instance_id": mission_ctx.instance_id, "microscope": microscope,
        }
    result = st.session_state.get("route_planning_result")
    if result and result.get("instance_id") == mission_ctx.instance_id:
        if result["found"]:
            metrics = st.columns(4)
            metrics[0].metric("Route found", "Yes")
            metrics[1].metric("Cost", f"{result['cost']:.2f}")
            metrics[2].metric("Expanded", result["nodes"])
            metrics[3].metric("Runtime", f"{result['runtime'] * 1000:.2f} ms")
            draw(mission_ctx.grid, mission_start, mission_rival, mission_stops, result["path"])
            states = result.get("microscope", [])
            if len(states) > 1:
                step = st.slider("Decision microscope: solution step", 0, len(states)-1)
                st.json(states[step])
            visited = [cell for cell in result["path"] if cell in mission_stops]
            ordered_deliveries = list(dict.fromkeys(visited))
            st.caption("Route order: " + " → ".join(
                f"Delivery {index}: ({cell[0]}, {cell[1]})"
                for index, cell in enumerate(ordered_deliveries, 1)))
            st.caption("The white numbered station discs identify delivery stops only. They are not movement-step numbers and are unrelated to Rival Intelligence node counts or evaluation scores. Use the table below for the exact cell-by-cell route.")
            st.markdown("**Numbered route steps**")
            st.caption("Step 0 is the starting cell. Each following row is the next cell on the planner's returned path. Terrain cost shown here excludes any deadline penalty, while the Cost metric above is the planner's full objective cost.")
            st.dataframe(_route_step_rows(mission_ctx.grid, result["path"], mission_stops,
                                          mission_ctx.instance_id),
                         width="stretch", hide_index=True, height=260,
                         alt="Ordered route steps, coordinates, terrain and movement cost")
            st.caption(f"{stamp()} | instance_id: {mission_ctx.instance_id}")
        else:
            st.warning("No legal route exists under the current environment settings.")
    st.subheader("How the planner represents the task")
    st.caption("All six algorithms search the same multi-delivery state: position, delivered-stop set, elapsed time, and fog knowledge when needed. Obstacles, terrain costs, directed streets and active deadline rules are applied by the shared problem model.")
    st.markdown("**How each algorithm chooses a route**")
    algorithm_guides = [
        {"algorithm": "BFS", "choice rule": "Expands by number of moves, shallowest first.", "cost guarantee": "Fewest moves when the graph is finite; may ignore cheaper terrain."},
        {"algorithm": "Uniform Cost Search", "choice rule": "Expands the frontier state with the lowest accumulated travel cost g.", "cost guarantee": "Lowest cost with non-negative step costs."},
        {"algorithm": "Depth-Limited Search", "choice rule": "Depth-first exploration, stopped at the configured limit of 80 moves.", "cost guarantee": "Not optimal; can miss routes beyond its limit."},
        {"algorithm": "Iterative Deepening Search", "choice rule": "Repeats depth-limited search with increasing limits and avoids states on the current path.", "cost guarantee": "Fewest moves when a solution is within the finite limit; not terrain-cost optimal."},
        {"algorithm": "Greedy Best-First", "choice rule": "Expands the state with the smallest estimated remaining cost h.", "cost guarantee": "Guides toward stops, but does not guarantee the cheapest route."},
        {"algorithm": "A*", "choice rule": "Expands the state with the smallest g + h, combining cost so far and estimated cost left.", "cost guarantee": "Optimal with this admissible heuristic and non-negative costs."},
    ]
    st.dataframe(algorithm_guides, width="stretch", hide_index=True)
    st.caption("The custom heuristic actually used by Greedy and A* is h(s) = c_min × min over stop orders π of [Manhattan(p, π₁) + Σ Manhattan(πᵢ, πᵢ₊₁)], where p is the current position, the πᵢ are undelivered stops, and c_min is the cheapest terrain cost. It estimates the cheapest obstacle-free order for visiting every remaining stop. It does not add a return trip.")
    st.caption("Why it is admissible: every real move changes one row or column by one and costs at least c_min. For any actual delivery order, each travel leg therefore costs at least c_min times its Manhattan distance. The heuristic takes the cheapest relaxed order, while obstacles and one-way streets can only add cost. It cannot overestimate the real remaining cost. Consistency counts, baseline comparisons, the inadmissible cost gap, and IDS/A* memory measurements are in Analytics, Search.")
    st.caption(stamp())


def rival_intelligence(default_ctx):
    hero("C · RIVAL INTELLIGENCE", "Adversarial search", "Inspect actual Minimax and Alpha-Beta decisions for the active mission.")
    snapshot = st.session_state.get("rival_snapshot")
    if snapshot is None:
        grid, start, stops, scenario_id, mission_data = official_mission()
        free_cells = [tuple(map(int, cell)) for cell in np.argwhere(grid >= 0)]
        distance = max(abs(cell[0] - start[0]) + abs(cell[1] - start[1]) for cell in free_cells)
        rival_start = min(cell for cell in free_cells
                          if abs(cell[0] - start[0]) + abs(cell[1] - start[1]) == distance)
        snapshot = {"grid": grid, "start": start, "stops": stops,
                    "instance_id": scenario_id, "rival_start": rival_start,
                    "one_way": "one_way_streets" in mission_data["twists"],
                    "rival_type": mission_data.get("adversary", "chaser"),
                    "depth_limit": int(mission_data["adversary_search_depth"]),
                    "slip": float(mission_data["slip_probability"]),
                    "fog": "fog_partial_observability" in mission_data["twists"]}
        mission_state = {"agent": start, "rival": rival_start,
                         "previous_rival": None, "delivered": set(), "replans": 0,
                         "path": [start], "cost": 0.0, "last_runtime": 0.0}
    else:
        mission_state = st.session_state.get("mission_state", {})
        snapshot = dict(snapshot)
    mission_ctx = AppContext(snapshot["grid"], tuple(snapshot["start"]),
                             tuple(snapshot["rival_start"]), list(snapshot["stops"]),
                             snapshot["instance_id"])
    agent = tuple(mission_state.get("agent", mission_ctx.start))
    rival = tuple(mission_state.get("rival", mission_ctx.rival))
    delivered = set(mission_state.get("delivered", set()))
    remaining = [stop for index, stop in enumerate(mission_ctx.stops) if index not in delivered]
    if not remaining:
        st.info("The selected mission has delivered every stop. Reset or choose another mission in Mission Control to inspect a next-move search.")
        return

    rival_options = ["chaser", "blocker", "interceptor"]
    st.session_state.setdefault("mission_rival_type", snapshot["rival_type"])
    st.session_state.setdefault("mission_slip", float(snapshot["slip"]))
    rival_type = st.selectbox("Rival strategy", rival_options, key="mission_rival_type")
    slip_value = st.slider("Simulation slip probability", 0.0, 1.0,
                           step=0.01, key="mission_slip")
    snapshot["rival_type"] = rival_type
    snapshot["slip"] = float(slip_value)
    st.session_state["rival_snapshot"] = snapshot
    depth_limit = min(6, max(2, int(snapshot["depth_limit"])))
    depth = st.slider("Search depth", min_value=2, max_value=depth_limit,
                      value=depth_limit, key="rival_analysis_depth")
    tree_width = st.slider("Game tree zoom width", min_value=1800, max_value=8000,
                           value=3600, step=600, key="rival_tree_width")
    target = tuple(remaining[0])
    game = _build_rival_game(mission_ctx, agent, rival, target,
                             rival_type, depth, snapshot["one_way"])
    state = game.start_state
    attribution = {"team_members": stamp(), "instance_id": snapshot["instance_id"]}
    minimax_result = rival_minimax(game, state, depth=depth, trace=True)
    alpha_beta_result = rival_alpha_beta(game, state, depth=depth, trace=True)
    same_value = minimax_result.value == alpha_beta_result.value
    if not same_value:
        st.error("Search consistency check failed: Minimax and Alpha-Beta returned different values for the same state and depth.")
    st.caption(f"Scenario {snapshot['instance_id']} | rival: {snapshot['rival_type']} | agent: {agent} | rival position: {rival} | target: {target} | both searches use this same state and depth {depth}.")
    st.caption(f"Previous rival position: {mission_state.get('previous_rival')} | next target is the first undelivered stop. The rival move is a one-step strategic choice, not a delivery route.")
    st.caption(f"The search uses deterministic moves. Mission simulation uses slip probability {snapshot['slip']:.0%} and replans after unexpected movement.")
    strategy_text = {
        "chaser": "Chaser scores separation from the agent, so its adversarial moves pursue the agent.",
        "blocker": "Blocker scores relative distance to the next delivery target, so its moves aim to obstruct the route.",
        "interceptor": "Interceptor scores distance to the midpoint between agent and target, so its moves aim to meet the agent ahead.",
    }
    st.caption(strategy_text[rival_type] + " All three use the same implemented Alpha-Beta decision engine in mission execution; Minimax is the reference comparison here.")
    search_radius = max(4, depth + 1)
    st.subheader("Search area on the actual city grid")
    draw(mission_ctx.grid, agent, rival, [target],
         search_windows=[(agent, search_radius, "#f26a1b"),
                         (rival, search_radius, "#17130f")])
    st.caption(
        f"Dashed window around the orange agent: free cells within {search_radius} rows and columns of the agent. "
        f"Dashed window around the black-diamond rival: free cells within {search_radius} rows and columns of the rival. "
        f"White station: current target ({target[0]}, {target[1]}). "
        f"This {mission_ctx.grid.shape[0]}×{mission_ctx.grid.shape[1]} city has "
        f"{int(np.count_nonzero(mission_ctx.grid >= 0))} passable cells; the reduced game "
        f"searches {len(game.passable)} positions from these local windows plus the target."
    )
    st.markdown("**Evaluation features and implementation weights**")
    feature_explanations = {
        "delivery_progress": "Fraction of targets reached.",
        "target_distance": "Directed shortest-step distance to the next target.",
        "rival_separation": "Agent distance, or strategy-specific blocking/interception distance.",
        "agent_mobility": "Count of legal agent moves.",
        "rival_mobility": "Negative count of legal rival moves.",
    }
    st.dataframe([{"feature": key, "weight": value,
                   "meaning": feature_explanations[key]}
                  for key, value in DEFAULT_WEIGHTS.items()],
                 width="stretch", hide_index=True)

    st.subheader("Minimax")
    st.caption("Unpruned adversarial search. MAX is the delivery agent, MIN is the rival. The chosen move is one strategic action, not a full delivery route.")
    _render_decision(game, state, minimax_result, rival, attribution, tree_width, False)
    st.subheader("Alpha-Beta pruning")
    st.caption("Uses the same state and depth, with legal moves ordered by the implemented evaluator. Dashed red branches are cutoffs; alpha and beta values appear in nodes.")
    _render_decision(game, state, alpha_beta_result, rival, attribution, tree_width, True)

    st.subheader("Live algorithm comparison")
    rows = []
    comparison = []
    for search_depth in range(2, depth_limit + 1):
        mm = minimax_result if search_depth == depth else rival_minimax(game, state, depth=search_depth)
        ab = alpha_beta_result if search_depth == depth else rival_alpha_beta(game, state, depth=search_depth)
        reduction = 100.0 * (mm.stats.nodes - ab.stats.nodes) / max(1, mm.stats.nodes)
        comparison.append({"depth": search_depth,
                           "Minimax": mm.stats.nodes,
                           "Alpha-Beta": ab.stats.nodes,
                           "Minimax time ms": mm.runtime_seconds * 1000,
                           "Alpha-Beta time ms": ab.runtime_seconds * 1000})
        for result in (mm, ab):
            rows.append({"depth": search_depth, "algorithm": result.algorithm,
                         "move": result.move, "evaluation": result.value,
                         "value agrees": mm.value == ab.value,
                         "nodes explored": result.stats.nodes,
                         "nodes pruned": result.stats.pruned_branches,
                         "node reduction %": reduction if result.algorithm == "Alpha-Beta" else 0.0,
                         "time ms": result.runtime_seconds * 1000, **attribution})
    st.line_chart(comparison, x="depth", y=["Minimax", "Alpha-Beta"],
                  x_label="Search depth", y_label="Nodes explored",
                  alt="Live Minimax and Alpha-Beta node counts on the same game")
    st.line_chart(comparison, x="depth", y=["Minimax time ms", "Alpha-Beta time ms"],
                  x_label="Search depth", y_label="Execution time in milliseconds",
                  alt="Live Minimax and Alpha-Beta execution times on the same game")
    st.dataframe(rows, width="stretch", hide_index=True)
    st.caption("Saved rival outcomes, confidence intervals, tuning, slip frequency and scenario aggregates have one home in Analytics.")


def _render_decision(game, state, decision, actor_position, attribution, tree_width, bounds):
    metrics = st.columns(5)
    metrics[0].metric("Selected move", decision.move)
    metrics[1].metric("Evaluation", f"{decision.value:.2f}")
    metrics[2].metric("Nodes explored", decision.stats.nodes)
    metrics[3].metric("Nodes pruned", decision.stats.pruned_branches)
    metrics[4].metric("Execution", f"{decision.runtime_seconds * 1000:.2f} ms")
    st.dataframe(_candidate_rows(game, decision, actor_position, attribution),
                 width="stretch", hide_index=True)
    nodes = {node["id"]: node for node in decision.stats.tree}
    path_rows = [{"ply": index, "actor": nodes[node_id]["actor"],
                  "move": nodes[node_id]["action"], "agent": nodes[node_id]["agent"],
                  "rival": nodes[node_id]["rival"],
                  "leaf score": nodes[node_id]["score"] if nodes[node_id]["kind"] == "leaf" else None,
                  **attribution} for index, node_id in enumerate(decision.stats.selected_path)
                  if node_id in nodes]
    st.markdown("**Selected optimal decision path**")
    st.dataframe(path_rows, width="stretch", hide_index=True)
    chosen_state = game.move(state, "rival", decision.move)
    features = game.evaluation_features(chosen_state)
    st.caption("The selected move minimizes the worst-case backed-up delivery-agent score. The feature table shows the evaluator inputs after that rival move; deeper replies also affect the backed-up choice.")
    st.dataframe([{"feature": key, "value": features[key], "weight": game.weights[key],
                   "weighted contribution": features[key] * game.weights[key]}
                  for key in game.weights], width="stretch", hide_index=True)
    _render_search_tree(decision, decision.algorithm, bounds, tree_width)

def mission_control(ctx):
    hero("E · INTEGRATION & MISSION CONTROL", "Autonomous delivery mission",
         "Choose a mission, configure the world, then play or advance one tick at a time.")
    st.subheader("Mission setup")
    mode = st.radio("Mission mode", ["Official Instance", "Custom Mission", "Generated Scenario"],
                    horizontal=True, key="mission_mode")
    mission_seed = None
    if mode == "Official Instance":
        try:
            mission_grid, mission_start, mission_stops, mission_id, mission_data = official_mission()
        except (OSError, ValueError, KeyError) as error:
            st.error(f"Official instance could not be verified: {error}")
            return
    elif mode == "Generated Scenario":
        mission_seed = int(st.number_input("Reproducible scenario seed", value=0,
                                           step=1, key="mission_scenario_seed"))
        mission_grid, mission_start, mission_stops, mission_id = generated_scenario(mission_seed)
        mission_data = INSTANCE
    else:
        mission_grid, mission_data = GRID.copy(), INSTANCE
        free = [tuple(map(int, cell)) for cell in np.argwhere(mission_grid >= 0)]
        default_start = tuple(mission_data["start"])
        start_index = free.index(default_start) if default_start in free else 0
        mission_start = st.selectbox("Starting position", free, index=start_index,
                                     format_func=lambda cell: f"row {cell[0]}, column {cell[1]}",
                                     key="mission_custom_start")
        stop_options = [cell for cell in free if cell != tuple(mission_start)]
        default_stops = [tuple(stop) for stop in mission_data["delivery_stops"]
                         if tuple(stop) in stop_options]
        if not default_stops and stop_options:
            default_stops = [stop_options[0]]
        mission_stops = st.multiselect(
            "Delivery destinations", stop_options, default=default_stops,
            format_func=lambda cell: f"row {cell[0]}, column {cell[1]}",
            key="mission_custom_stops")
        mission_start = tuple(mission_start)
        mission_stops = [tuple(stop) for stop in mission_stops]
        _, mission_start, mission_stops, mission_id, _ = custom_mission(
            mission_start, mission_stops, one_way=False)

    st.caption("Settings apply to the active run when you press Reset. Official research scenarios remain unchanged.")
    active_twists = set(mission_data.get("twists", ()))
    st.session_state.setdefault("mission_fog", "fog_partial_observability" in active_twists)
    st.session_state.setdefault("mission_oneway", "one_way_streets" in active_twists)
    st.session_state.setdefault("mission_deadlines", True)
    st.session_state.setdefault("mission_fog_radius", int(mission_data.get("fog_radius_assumption", 4)))
    st.session_state.setdefault("mission_rival_type", mission_data.get("adversary", "chaser"))
    st.session_state.setdefault("mission_slip", float(mission_data["slip_probability"]))
    st.session_state.setdefault("route_planner", "A*")
    st.session_state.setdefault("mission_rival_depth", int(mission_data["adversary_search_depth"]))
    st.session_state.setdefault("mission_speed", 3)

    st.subheader("Mission controls")
    first = st.columns(3)
    planner = first[0].selectbox("Planner", ["BFS", "Uniform Cost Search",
        "Iterative Deepening Search", "Greedy Best-First", "A*"], key="route_planner")
    rival_type = first[1].selectbox("Rival type", ["chaser", "blocker", "interceptor"],
                                    key="mission_rival_type")
    rival_depth = int(first[2].slider("Rival search depth", min_value=2,
        max_value=max(2, int(mission_data["adversary_search_depth"])),
        key="mission_rival_depth"))
    second = st.columns(3)
    fog_on = bool(second[0].checkbox("Fog enabled", key="mission_fog"))
    one_way_on = bool(second[1].checkbox("One-way streets enabled", key="mission_oneway"))
    deadline_on = bool(second[2].checkbox("Parcel deadlines enabled", key="mission_deadlines"))
    third = st.columns(3)
    fog_radius = int(third[0].slider("Fog radius", min_value=0,
        max_value=max(mission_grid.shape), key="mission_fog_radius", disabled=not fog_on))
    slip = float(third[1].slider("Slip probability", min_value=0.0,
        max_value=1.0, step=0.01, key="mission_slip"))
    tick_rate = int(third[2].slider("Simulation speed (ticks per second)",
        min_value=1, max_value=10, key="mission_speed"))
    pending_settings = {"planner": planner, "rival_type": rival_type,
        "rival_depth": rival_depth, "fog": fog_on, "one_way": one_way_on,
        "deadlines": deadline_on, "fog_radius": fog_radius, "slip": slip}
    pending_edges = (make_edges(mission_grid, mission_id, mission_start, mission_stops)
                     if one_way_on and mission_stops else None)
    issues = validate_mission(mission_grid, mission_start, mission_stops, pending_edges)
    if issues:
        for issue in issues:
            st.error(issue)
        return

    free_cells = [tuple(map(int, cell)) for cell in np.argwhere(mission_grid >= 0)]
    farthest_distance = max(abs(cell[0] - mission_start[0]) + abs(cell[1] - mission_start[1])
                            for cell in free_cells)
    mission_rival = min(cell for cell in free_cells
                        if abs(cell[0] - mission_start[0]) + abs(cell[1] - mission_start[1]) == farthest_distance)
    mission_identity = (mode, mission_id, tuple(mission_start), tuple(map(tuple, mission_stops)))
    state = st.session_state.get("mission_state")
    if (state is None or state.get("mission_identity") != mission_identity or
            "config" not in state):
        state = create_mission_state(mission_grid, mission_start, mission_rival,
            mission_stops, mission_id, mission_seed, pending_settings, pending_edges,
            INSTANCE["terrain_cost"])
        state["mission_identity"] = mission_identity
        state["grid_shape"] = mission_grid.shape
        st.session_state["mission_state"] = state
        st.session_state["running"] = False

    active_settings = state["config"]
    st.session_state.setdefault("running", state["running"])
    state["running"] = bool(st.session_state["running"])
    active_edges = (make_edges(mission_grid, mission_id, mission_start, mission_stops)
                    if active_settings["one_way"] and mission_stops else None)
    if pending_settings != active_settings:
        st.info("Settings changed. Press Reset to apply them to the active mission.")

    def reset_mission():
        fresh = create_mission_state(mission_grid, mission_start, mission_rival,
            mission_stops, mission_id, mission_seed, pending_settings, pending_edges,
            INSTANCE["terrain_cost"])
        fresh["mission_identity"] = mission_identity
        fresh["grid_shape"] = mission_grid.shape
        return fresh

    old_speed = state.get("speed", tick_rate)
    if state["running"] and old_speed != tick_rate:
        state["next_tick_at"] = time.perf_counter() + 1.0 / tick_rate
    state["speed"] = tick_rate
    state.setdefault("next_tick_at", 0.0)
    buttons = st.columns(3)
    if buttons[0].button("Pause" if state["running"] else "Play", key="mission_play_pause",
        type="primary", width="stretch", disabled=state["status"] in {"Failed", "Mission complete"}):
        st.session_state["running"] = not st.session_state["running"]
        state["running"] = st.session_state["running"]
        state["status"] = "Running" if state["running"] else "Paused"
        state["speed"] = tick_rate
        state["next_tick_at"] = time.perf_counter() + 1.0 / tick_rate
    step_clicked = buttons[1].button("Step", key="mission_step", width="stretch",
                                     disabled=state["running"])
    reset_clicked = buttons[2].button("Reset", key="mission_reset", width="stretch")
    if reset_clicked:
        state = reset_mission()
        state["speed"] = tick_rate
        state["running"] = False
        st.session_state["running"] = False
        state["status"] = "Paused"
        st.session_state["mission_state"] = state
    elif step_clicked and not state["running"]:
        advance_mission_tick(state, mission_grid, INSTANCE["terrain_cost"], active_edges,
            lambda agent, rival, target, type_, depth, one_way:
                _build_rival_game(AppContext(mission_grid, tuple(mission_start),
                    tuple(mission_rival), list(mission_stops), mission_id),
                    agent, rival, target, type_, depth, one_way))
        st.session_state["running"] = state["running"]

    def save_rival_snapshot():
        st.session_state["rival_snapshot"] = {
            "grid": mission_grid.copy(), "start": tuple(mission_start),
            "stops": list(mission_stops), "instance_id": mission_id,
            "rival_start": tuple(mission_rival), "agent_position": tuple(state["agent"]),
            "rival_position": tuple(state["rival"]),
            "one_way": bool(active_settings["one_way"]),
            "rival_type": active_settings["rival_type"],
            "depth_limit": int(active_settings["rival_depth"]),
            "slip": float(active_settings["slip"]),
            "fog": bool(active_settings["fog"]),
        }
    save_rival_snapshot()

    @st.fragment(run_every=(1.0 / tick_rate if state["running"] else None),
                 key="mission_simulator")
    def render_simulator():
        if state["running"] and state["status"] == "Running":
            now = time.perf_counter()
            if now >= state["next_tick_at"]:
                advance_mission_tick(state, mission_grid, INSTANCE["terrain_cost"], active_edges,
                    lambda agent, rival, target, type_, depth, one_way:
                        _build_rival_game(AppContext(mission_grid, tuple(mission_start),
                            tuple(mission_rival), list(mission_stops), mission_id),
                            agent, rival, target, type_, depth, one_way))
                state["next_tick_at"] = time.perf_counter() + 1.0 / state["speed"]
                st.session_state["running"] = state["running"]
                save_rival_snapshot()
                if state["status"] in {"Failed", "Mission complete"}:
                    st.rerun(scope="app")
        if state["status"] == "Running":
            st.info("Running")
        elif state["status"] == "Paused":
            st.info("Paused")
        elif state["status"] == "Mission complete":
            st.success("Mission complete")
        else:
            st.error("Failed: " + state["failure_reason"])

        st.caption(f"Tick {state['tick']} | Cost {state['cost']:.2f} | Slips {state['slips']} | Replans {state['replans']} | Algorithm {active_settings['planner']} | {stamp()} | instance_id: {mission_id}")
        metrics = st.columns(3)
        metrics[0].metric("Agent", f"({state['agent'][0]}, {state['agent'][1]})")
        metrics[1].metric("Rival", f"({state['rival'][0]}, {state['rival'][1]})")
        metrics[2].metric("Deliveries", f"{len(state['delivered'])}/{len(mission_stops)}")
        metrics = st.columns(3)
        metrics[0].metric("Replans", state["replans"])
        metrics[1].metric("Slips", state["slips"])
        metrics[2].metric("Total cost so far", f"{state['cost']:.2f}")
        st.caption(f"Last step {state['last_runtime']:.3f} s | Total search {state['search_time_total']:.3f} s | Nodes expanded {state['nodes_expanded_total']}")

        display_path = (state["planned_path"] if len(state["planned_path"]) > 1
                        else state["last_plan_path"])
        with st.container(border=True):
            st.markdown("**Current agent observation**")
            _, observation_mask = observe(mission_grid, state["agent"],
                active_settings["fog_radius"]) if active_settings["fog"] else (
                    mission_grid, np.ones(mission_grid.shape, dtype=bool))
            draw(mission_grid, state["agent"], state["rival"], mission_stops,
                display_path, fog=(active_settings["fog_radius"] if active_settings["fog"] else None),
                executed_path=state["path"], allowed_edges=active_edges)
            st.caption(f"Agent at ({state['agent'][0]}, {state['agent'][1]}) observes {int(observation_mask.sum())} of {mission_grid.size} cells. Map arrows show permitted one-way directions.")

        st.caption("Deadline time is accumulated terrain cost, not number of moves.")
        if state.get("movement_log"):
            with st.expander("Route autopsy"):
                st.dataframe([dict(event, instance_id=mission_id, team=stamp())
                              for event in state["movement_log"]], hide_index=True, width="stretch")
                st.caption("Move cost difference compares the actual and intended terrain entries on that tick.")
        deadline_rows = planned_arrival_rows(state, mission_grid, INSTANCE["terrain_cost"])
        for row in deadline_rows:
            row["team_members"] = stamp()
            row["instance_id"] = mission_id
        st.dataframe(deadline_rows,
                     width="stretch", hide_index=True,
                     alt="Delivery deadlines and planned arrival estimates")
        if len(display_path) > 1:
            ordered = list(dict.fromkeys(cell for cell in display_path if cell in mission_stops))
            if ordered:
                st.caption("Current plan reaches deliveries in order: " + " → ".join(
                    f"{index}. ({cell[0]}, {cell[1]})" for index, cell in enumerate(ordered, 1)))
            st.caption("White numbered stations show delivery order. They are separate from movement-step numbers in the table and rival search metrics.")
            st.markdown("**Current planned path, in step order**")
            st.dataframe(_route_step_rows(mission_grid, display_path, mission_stops,
                                          mission_id),
                         width="stretch", hide_index=True, height=240,
                         alt="Current mission route in execution order")

        if state["status"] in {"Mission complete", "Failed"}:
            with st.container(border=True):
                st.subheader("Mission summary")
                met = sum(value == "Met" for value in state["deadline_status"])
                missed = sum(value == "Missed" for value in state["deadline_status"])
                summary = st.columns(4)
                summary[0].metric("Traveled cost", f"{state['cost']:.2f}")
                summary[1].metric("Steps", state["tick"])
                summary[2].metric("Slips", state["slips"])
                summary[3].metric("Replans", state["replans"])
                summary = st.columns(4)
                summary[0].metric("Deliveries made", f"{len(state['delivered'])}/{len(mission_stops)}")
                summary[1].metric("Deadlines met", met)
                summary[2].metric("Deadlines missed", missed)
                summary[3].metric("Search time", f"{state['search_time_total']:.3f} s")
                st.metric("Nodes expanded total", state["nodes_expanded_total"])
                st.caption(f"{stamp()} | instance_id: {mission_id}")

    render_simulator()

def assistant(ctx):
    hero("D · LLM DISPATCHER", "CityPulse AI Dispatcher", "Ask Gemini to choose a company tool and inspect the Python result.")
    if "interface" not in st.session_state:
        st.session_state.interface = AEGISCommandInterface(grid=ctx.grid, log_path=ROOT / "outputs" / "ui_part_d_events.jsonl")
    interface = st.session_state.interface
    if interface.mode == "unavailable":
        st.warning("Gemini key not found. Add GOOGLE_API_KEY to the project-root .env file, then restart Streamlit.")
        st.code("GOOGLE_API_KEY=your-key\nGEMINI_MODEL=gemini-3-flash-preview", language="ini")
    else:
        last = getattr(interface, "last_result", None)
        st.success(f"Gemini ready | primary: {interface.models[0]}")
        if last:
            st.caption(f"Answered by {last['model']} | cache {'hit' if last['cache_hit'] else 'miss'}")
    with st.container(border=True):
        st.subheader("Delivery command")
        st.caption("Available tools: plan_route, simulate, reschedule and query_risk. Gemini selects a tool; Python validates and executes it.")
        command = st.text_area(
            "Natural-language request",
            value="Plan the official route from the depot to delivery stop 1.",
            placeholder="Example: What is the delay risk when weather and rush hour are active?",
            height=105,
            key="assistant_command_input",
        )
        if st.button("Run assistant command", type="primary", key="assistant_execute", width="stretch"):
            try:
                st.session_state.assistant_result = interface.handle(command)
            except Exception as error:
                st.error(str(error))
    result_data = st.session_state.get("assistant_result")
    if result_data:
        result = result_data["result"]
        st.divider()
        st.subheader("Executed company tool")
        parsed = result_data.get("parsed") or {}
        st.write("Selected tool:", parsed.get("tool", "Unavailable"))
        st.write("Validated arguments:", parsed.get("args", {}))
        if result.get("ok"):
            st.success("Python tool completed")
        else:
            st.error("Python tool did not complete successfully")
        st.json(result)
        path = result.get("path", [])
        if path:
            draw(ctx.grid, tuple(path[0]), ctx.rival, ctx.stops, path)
            st.caption(f"Instance {result.get('instance_id', INSTANCE.get('instance_id'))} | Algorithm {result.get('algorithm', 'simulation')}")
        if path:
            st.caption("Route: " + " → ".join(f"({r}, {c})" for r, c in path))
        trace = result_data.get("trace", [])
        st.caption("Tool execution: " + " → ".join(event["phase"] for event in trace))
        with st.expander("Execution record"):
            st.json(trace)
    with st.expander("Recorded dispatcher trials"):
        evidence_path = ROOT / "results" / "citypulse" / "llm_evaluation.json"
        if evidence_path.is_file():
            trials = json.loads(evidence_path.read_text(encoding="utf-8"))
            st.dataframe([{k: v for k, v in row.items() if k != "tool_output"} for row in trials],
                         hide_index=True, width="stretch")
        else:
            st.info("Run python -m project.llm_eval to generate uncached CityPulse request evidence.")


def _result_csv(name):
    path = ROOT / "results" / name
    return read_csv(path) if path.is_file() else []


def _part_csv(part, name):
    path = ROOT / "results" / part / name
    return read_csv(path) if path.is_file() else []


def _mean(values):
    return sum(values) / len(values) if values else None


def _wilson(successes, total):
    if total <= 0:
        return 0.0, 0.0
    z = 1.96
    rate = successes / total
    denom = 1 + z * z / total
    center = (rate + z * z / (2 * total)) / denom
    margin = z * ((rate * (1 - rate) / total + z * z / (4 * total * total)) ** 0.5) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def _mean_ci(values):
    if not values:
        return None, None
    mean = _mean(values)
    if len(values) == 1:
        return mean, mean
    # Normal 95% interval is used for this compact on-screen descriptive view.
    variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    margin = 1.96 * (variance / len(values)) ** 0.5
    return mean - margin, mean + margin


def analytics(ctx):
    hero("ANALYTICS", "Research results", "The central home for generated measurements, comparisons and confidence intervals.")
    st.caption(f"Instance {INSTANCE.get('instance_id', 'unknown')} | {stamp()}")
    analytics_view = st.selectbox("Research area", ["Overall", "World", "Search", "Rival", "LLM dispatcher"],
                                  key="analytics_area")

    search_rows = _result_csv("part_b_search_raw.csv")
    rival_rows = _result_csv("part_c_rival_raw.csv")
    game_rows = _result_csv("part_c_games_raw.csv")
    llm_rows = _result_csv("part_d_llm_raw.csv")
    ablation_rows = _result_csv("ablation_a_star_raw.csv")
    failures = _result_csv("failure_analysis.csv")

    if analytics_view == "Overall":
        st.subheader("Overall scenario results")
        if not search_rows:
            st.info("Search experiment data is missing. Run `python run_all.py` to create it.")
        else:
            configs = sorted({row["configuration"] for row in search_rows})
            algorithms = sorted({row["algorithm"] for row in search_rows})
            chosen_algorithm = st.selectbox("Scenario algorithm", algorithms, key="analytics_overview_algorithm")
            scenario_summary = []
            for config in configs:
                subset = [row for row in search_rows if row["configuration"] == config and
                          row["algorithm"] == chosen_algorithm]
                solved = [row for row in subset if row.get("found") == "True"]
                low, high = _wilson(len(solved), len(subset))
                costs = [float(row["cost"]) for row in solved if row.get("cost") not in (None, "")]
                runtimes = [float(row["runtime_seconds"]) for row in subset if row.get("runtime_seconds")]
                cost_low, cost_high = _mean_ci(costs)
                time_low, time_high = _mean_ci(runtimes)
                scenario_summary.append({
                    "configuration": config, "runs": len(subset), "solved": len(solved),
                    "success_rate": len(solved) / len(subset) if subset else 0.0,
                    "success_CI95_low": low, "success_CI95_high": high,
                    "mean_cost": _mean(costs), "cost_CI95_low": cost_low, "cost_CI95_high": cost_high,
                    "mean_runtime_seconds": _mean(runtimes), "runtime_CI95_low": time_low,
                    "runtime_CI95_high": time_high,
                })
            st.bar_chart(scenario_summary, x="configuration", y="success_rate",
                         x_label="Environment configuration", y_label="Scenario success rate",
                         alt="Observed route success rate by generated environment configuration")
            st.caption("The chart shows the measured fraction of generated routes solved. The table gives Wilson 95% intervals for success and normal 95% intervals for continuous means.")
            st.dataframe(scenario_summary, width="stretch", hide_index=True)

        if ablation_rows:
            st.subheader("Ablation: effect of heuristic guidance")
            variants = sorted({row["variant"] for row in ablation_rows})
            ablation_summary = []
            for variant in variants:
                subset = [row for row in ablation_rows if row["variant"] == variant and row.get("found") == "True"]
                nodes = [float(row["nodes_expanded"]) for row in subset]
                costs = [float(row["cost"]) for row in subset if row.get("cost")]
                ablation_summary.append({"variant": variant, "scenarios": len(subset),
                                         "mean_nodes": _mean(nodes), "mean_cost": _mean(costs)})
            st.bar_chart(ablation_summary, x="variant", y="mean_nodes", x_label="Ablation variant",
                         y_label="Mean expanded nodes", alt="Measured node counts for heuristic ablation")
            st.caption("Removing the heuristic increases search work when the measured node count is higher. Solution cost is listed to show whether route quality changed.")
            st.dataframe(ablation_summary, width="stretch", hide_index=True)

        if failures:
            st.subheader("Recorded failures")
            st.dataframe(failures[:50], width="stretch", hide_index=True)
        else:
            st.info("No failure-analysis CSV is available in the generated results.")

        graph_names = [
            "graph1_search_runtime.svg", "graph2_search_nodes.svg", "graph3_rival_nodes.svg",
            "graph4_rival_outcomes_ci.svg", "graph5_scenario_success_ci.svg",
            "graph6_ablation_nodes.svg", "graph7_ablation_cost.svg", "graph8_dispatch_success_ci.svg",
        ]
        graph_paths = []
        for name in graph_names:
            path = ROOT / "results" / name
            if not path.is_file():
                path = None
            if path:
                graph_paths.append((name, path))
        st.subheader("Generated research figures")
        if graph_paths:
            selected_figure = st.selectbox("Figure", graph_paths,
                                           format_func=lambda item: item[0].replace("_", " ").removesuffix(".svg"),
                                           key="analytics_figure")
            name, path = selected_figure
            svg = path.read_text(encoding="utf-8")
            svg = svg.replace('<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="620">',
                              '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 620" preserveAspectRatio="xMidYMid meet" style="display:block;width:100%;height:auto">')
            svg = svg.replace('<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="640">',
                              '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 640" preserveAspectRatio="xMidYMid meet" style="display:block;width:100%;height:auto">')
            st.markdown(f'<div class="analytics-figure">{svg}</div>', unsafe_allow_html=True)
            st.caption(f"{name.replace('_', ' ').removesuffix('.svg')} | source: generated experiment result")
        else:
            st.info("No research figures exist yet. Run `python run_all.py`.")

    if analytics_view == "World":
        st.subheader("Generated terrain distribution")
        summary_path = ROOT / "results" / "part_a" / "world_summary.json"
        benchmark = _part_csv("part_a", "cost_map_benchmark.csv")
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            terrain = summary.get("terrain_counts", {})
            distribution = [{"terrain": name.title(), "cells": int(count)} for name, count in terrain.items()]
            st.bar_chart(distribution, x="terrain", y="cells", x_label="Terrain type",
                         y_label="Grid cells", alt="Cell counts by generated terrain type")
            st.caption("Counts are loaded from the current CMS-generated world summary. Obstacles are included as a terrain category.")
            st.dataframe(distribution, width="stretch", hide_index=True)
            total = sum(int(value) for value in terrain.values())
            obstacle_count = int(terrain.get("obstacles", 0))
            left, right = st.columns(2)
            left.metric("Obstacle cells", obstacle_count)
            right.metric("Obstacle share", f"{obstacle_count / total:.1%}" if total else "N/A")
        else:
            st.info("World summary is missing. Run `python run_all.py` to regenerate world evidence.")
        if benchmark:
            vector = [float(row["vectorized_seconds"]) * 1000 for row in benchmark]
            loop = [float(row["python_loop_seconds"]) * 1000 for row in benchmark]
            times = [{"sample": int(row["sample"]), "NumPy vectorized (ms)": float(row["vectorized_seconds"]) * 1000,
                      "Python loop (ms)": float(row["python_loop_seconds"]) * 1000} for row in benchmark]
            st.subheader("NumPy and Python-loop cost-map timing")
            st.line_chart(times, x="sample", y=["NumPy vectorized (ms)", "Python loop (ms)"],
                          x_label="Benchmark sample", y_label="Execution time (milliseconds)",
                          alt="Measured cost-map execution time by implementation")
            left, right = st.columns(2)
            left.metric("Mean measured speed-up", f"{_mean([float(row['speedup']) for row in benchmark]):.2f}x")
            right.metric("Samples", len(benchmark))
            st.caption("Each point is a real benchmark sample. The speed-up is computed from the recorded loop and vectorized times.")
            st.dataframe(times, width="stretch", hide_index=True)
        else:
            st.info("Cost-map benchmark data is missing. Run `python run_all.py`.")

    if analytics_view == "Search":
        st.subheader("Six search algorithms on generated scenarios")
        detailed = _part_csv("part_b", "search_algorithms.csv")
        if not search_rows:
            st.info("Search scenario results are missing. Run `python run_all.py`.")
        else:
            config_names = ["All configurations"] + sorted({row["configuration"] for row in search_rows})
            selected_config = st.selectbox("Search configuration", config_names, key="analytics_search_config")
            alg_names = ["All algorithms"] + sorted({row["algorithm"] for row in search_rows})
            selected_alg = st.selectbox("Search algorithm", alg_names, key="analytics_search_algorithm")
            subset = [row for row in search_rows
                      if (selected_config == "All configurations" or row["configuration"] == selected_config)
                      and (selected_alg == "All algorithms" or row["algorithm"] == selected_alg)]
            summary = []
            for algorithm in sorted({row["algorithm"] for row in subset}):
                group = [row for row in subset if row["algorithm"] == algorithm]
                solved = [row for row in group if row.get("found") == "True"]
                summary.append({"algorithm": algorithm, "scenarios": len(group),
                                "solved": len(solved), "mean_nodes": _mean([float(row["nodes_expanded"]) for row in group]),
                                "mean_runtime_seconds": _mean([float(row["runtime_seconds"]) for row in group]),
                                "mean_cost": _mean([float(row["cost"]) for row in solved if row.get("cost")])})
            st.bar_chart(summary, x="algorithm", y="mean_nodes", x_label="Search algorithm",
                         y_label="Mean expanded nodes", alt="Search algorithm nodes expanded")
            st.caption("All algorithms use the same generated scenario seeds within a selected configuration. Bounded DLS and IDS may report a failed search when the solution exceeds the configured depth bound.")
            time_rows = [{"algorithm": row["algorithm"], "runtime_ms": row["mean_runtime_seconds"] * 1000}
                         for row in summary if row["mean_runtime_seconds"] is not None]
            cost_rows = [{"algorithm": row["algorithm"], "cost": row["mean_cost"]}
                         for row in summary if row["mean_cost"] is not None]
            cols = st.columns(2)
            with cols[0]:
                st.subheader("Mean execution time")
                st.bar_chart(time_rows, x="algorithm", y="runtime_ms", x_label="Algorithm",
                             y_label="Mean runtime (milliseconds)", alt="Runtime by search algorithm")
            with cols[1]:
                st.subheader("Mean solution cost")
                st.bar_chart(cost_rows, x="algorithm", y="cost", x_label="Algorithm",
                             y_label="Mean cost of solved routes", alt="Route cost by search algorithm")
            st.dataframe(summary, width="stretch", hide_index=True)

        if detailed:
            st.subheader("Peak memory on the same generated route")
            st.caption("This benchmark runs all six planners against the actual instance and the same first delivery stop. Memory is measured with tracemalloc.")
            detailed_numeric = [{**row, "nodes_expanded": int(row["nodes_expanded"]),
                                 "runtime_seconds": float(row["runtime_seconds"]),
                                 "solution_cost": float(row["solution_cost"]),
                                 "peak_memory_bytes": int(row["peak_memory_bytes"])} for row in detailed]
            st.bar_chart(detailed_numeric, x="algorithm", y="peak_memory_bytes", x_label="Search algorithm",
                         y_label="Peak Python memory (bytes)", alt="Peak traced memory by search algorithm")
            st.dataframe(detailed_numeric, width="stretch", hide_index=True)
        else:
            st.info("The detailed peak-memory comparison is missing.")

        heuristics = _part_csv("part_b", "heuristic_comparison.csv")
        if heuristics:
            st.subheader("Custom heuristic and two admissible baselines")
            heuristics_numeric = [{**row, "nodes_expanded": int(row["nodes_expanded"]),
                                   "solution_cost": float(row["solution_cost"]),
                                   "runtime_seconds": float(row["runtime_seconds"]),
                                   "peak_memory_bytes": int(row["peak_memory_bytes"])} for row in heuristics]
            st.bar_chart(heuristics_numeric, x="heuristic", y="nodes_expanded", x_label="Heuristic",
                         y_label="Expanded nodes", alt="Heuristic comparison using expanded nodes")
            st.caption("The table compares the custom multi-stop lower bound, scaled Manhattan distance, and farthest-stop distance using the same generated task.")
            st.dataframe(heuristics_numeric, width="stretch", hide_index=True)
        else:
            st.info("Heuristic comparison data is missing.")

        weighted = _part_csv("part_b", "inadmissible_heuristic.csv")
        worse = [row for row in weighted if row.get("found_worse_route") == "True"]
        if worse:
            example = max(worse, key=lambda row: float(row["cost_gap"]))
            comparison = [
                {"planner": "Optimal UCS", "cost": float(example["optimal_ucs_cost"]), "nodes": float(example["custom_astar_nodes"]),
                 "runtime_ms": float(example["custom_astar_runtime_seconds"]) * 1000},
                {"planner": f"Weighted A* (w={example['weight']})", "cost": float(example["weighted_a_star_cost"]),
                 "nodes": float(example["weighted_nodes"]), "runtime_ms": float(example["weighted_runtime_seconds"]) * 1000},
            ]
            st.subheader("Inadmissible heuristic: faster, costlier case")
            st.bar_chart(comparison, x="planner", y="cost", x_label="Planner",
                         y_label="Measured solution cost", alt="Solution cost gap from weighted A star")
            a, b, c = st.columns(3)
            a.metric("Cost gap", f"+{float(example['cost_gap']):.1f}")
            b.metric("Weighted expanded nodes", example["weighted_nodes"])
            c.metric("Custom A* expanded nodes", example["custom_astar_nodes"])
            st.metric("Heuristic weight", example["weight"])
            st.caption(f"In this measured case the weighted heuristic returned cost {example['weighted_a_star_cost']} versus optimal cost {example['optimal_ucs_cost']}. The recorded gap is {example['cost_gap']}. Lower expansions do not guarantee an optimal route.")
            st.bar_chart(comparison, x="planner", y="runtime_ms", x_label="Planner",
                         y_label="Measured runtime (milliseconds)", alt="Runtime comparison for the weighted heuristic example")
            st.caption("This runtime chart uses the same worse-route experiment row as the cost comparison above.")
            st.dataframe(comparison, width="stretch", hide_index=True)
        elif weighted:
            st.warning("The generated inadmissible-heuristic experiment contains no worse-route example. Do not infer a cost gap from this run.")
        else:
            st.info("The inadmissible-heuristic experiment has not been generated.")

        memory_rows = _part_csv("part_b", "ids_vs_astar_memory.csv")
        if memory_rows:
            st.subheader("IDS versus A* under the recorded memory limit")
            memory_numeric = [{**row, "peak_memory_bytes": int(row["peak_memory_bytes"]),
                               "memory_limit_bytes": int(row["memory_limit_bytes"]),
                               "nodes_expanded": int(row["nodes_expanded"]),
                               "runtime_seconds": float(row["runtime_seconds"])} for row in memory_rows]
            st.bar_chart(memory_numeric, x="algorithm", y="peak_memory_bytes", x_label="Algorithm",
                         y_label="Peak memory (bytes)", alt="IDS and A star measured memory use")
            st.caption(f"Memory limit: {memory_numeric[0]['memory_limit_bytes'] / (1024 * 1024):.0f} MiB. The table reports the measured peak and whether each run stayed under the limit.")
            st.dataframe(memory_numeric, width="stretch", hide_index=True)
        else:
            st.info("IDS versus A* memory results are missing.")

    if analytics_view == "Rival":
        st.subheader("Minimax and Alpha-Beta by depth")
        if rival_rows:
            depth_values = sorted({int(row["depth"]) for row in rival_rows})
            selected_depths = st.multiselect("Depths to include", depth_values, default=depth_values,
                                             key="analytics_rival_depths")
            selected_rows = [row for row in rival_rows if int(row["depth"]) in selected_depths]
            profile = []
            pruning = []
            for depth in selected_depths:
                entry = {"depth": depth}
                for engine in ("Minimax", "Alpha-Beta"):
                    values = [float(row["nodes"]) for row in selected_rows
                              if int(row["depth"]) == depth and row["algorithm"] == engine]
                    entry[engine] = _mean(values)
                profile.append(entry)
                prunes = [float(row["pruning_percent"]) for row in selected_rows
                          if int(row["depth"]) == depth and row.get("pruning_percent") not in (None, "")]
                pruning.append({"depth": depth, "mean_pruning_percent": _mean(prunes)})
            st.line_chart(profile, x="depth", y=["Minimax", "Alpha-Beta"], x_label="Search depth",
                          y_label="Mean nodes expanded", alt="Minimax and alpha beta nodes by depth")
            st.caption("Alpha-Beta returns the same minimax value while pruning branches that cannot affect the final choice.")
            st.dataframe(profile, width="stretch", hide_index=True)
            st.subheader("Mean Alpha-Beta pruning")
            st.bar_chart(pruning, x="depth", y="mean_pruning_percent", x_label="Search depth",
                         y_label="Nodes pruned (percent)", alt="Alpha beta pruning percentage by depth")
            st.dataframe(pruning, width="stretch", hide_index=True)
        else:
            st.info("Rival search measurements are missing.")

        weights = _part_csv("part_c", "weight_tuning.csv")
        if weights:
            st.subheader("Evaluation-weight tuning")
            tuning = [{"weights": f"target {row['target_distance_weight']}, separation {row['rival_separation_weight']}",
                       "mean_points": float(row["mean_points"]), "wins": int(row["wins"]),
                       "draws": int(row["draws"]), "losses": int(row["losses"])} for row in weights]
            st.bar_chart(tuning, x="weights", y="mean_points", x_label="Tested weight pair",
                         y_label="Mean points per tuning game", alt="Measured evaluation-weight tuning results")
            st.caption("Each bar is the observed game score for a tested evaluation-weight pair.")
            st.dataframe(tuning, width="stretch", hide_index=True)
        else:
            st.info("Evaluation-weight tuning results are missing.")

        if game_rows:
            st.subheader("Game outcomes and slip effects")
            conditions = sorted({row["configuration"] for row in game_rows})
            outcomes = []
            slip_metrics = []
            for condition in conditions:
                subset = [row for row in game_rows if row["configuration"] == condition]
                for label in ("win", "draw", "loss"):
                    count_value = sum(row["outcome"] == label for row in subset)
                    low, high = _wilson(count_value, len(subset))
                    outcomes.append({"condition": condition, "outcome": label,
                                     "count": count_value, "games": len(subset),
                                     "rate": count_value / len(subset) if subset else 0.0,
                                     "CI95_low": low, "CI95_high": high})
                slip_metrics.append({"condition": condition, "games": len(subset),
                                     "mean_slips": _mean([float(row["slips"]) for row in subset]),
                                     "mean_replans": _mean([float(row["replans"]) for row in subset]),
                                     "mean_extra_cost": _mean([float(row["slip_extra_cost"]) for row in subset])})
            outcome_chart = []
            for condition in conditions:
                row = {"condition": condition}
                for label in ("win", "draw", "loss"):
                    match = next(item for item in outcomes
                                 if item["condition"] == condition and item["outcome"] == label)
                    row[label.title()] = match["rate"]
                outcome_chart.append(row)
            st.bar_chart(outcome_chart, x="condition", y=["Win", "Draw", "Loss"],
                         color=["#f26a1b", "#8a7f6c", "#17130f"],
                         x_label="Movement condition", y_label="Outcome rate",
                         alt="Win draw and loss rates with measured 95 percent intervals in table")
            st.caption("Rates use the recorded game outcomes. Wilson 95% intervals are shown in the table. Slip cost can be negative when a random move shortens a route.")
            st.dataframe(outcomes, width="stretch", hide_index=True)
            st.dataframe(slip_metrics, width="stretch", hide_index=True)
        else:
            st.info("Game outcome data is missing.")

    if analytics_view == "LLM dispatcher":
        st.subheader("Gemini versus direct planner")
        if not llm_rows:
            st.selectbox("validation status", ["Unavailable: no live LLM result file"],
                         disabled=True, key="analytics_llm_unavailable")
            st.info("No live Gemini evaluation data is available. Run `python run_all.py` with GOOGLE_API_KEY configured. No offline parser results are substituted.")
        else:
            available = sorted({row.get("validation", "") for row in llm_rows if row.get("attempted", "True") == "True"})
            validation_profile = []
            for setting in available:
                setting_rows = [row for row in llm_rows if row.get("validation") == setting and
                                row.get("attempted", "True") == "True"]
                llm_success = sum(row.get("success") == "True" for row in setting_rows)
                direct_rows = [row for row in setting_rows if row.get("direct_success") not in (None, "")]
                direct_success = sum(row.get("direct_success") == "True" for row in direct_rows)
                llm_low, llm_high = _wilson(llm_success, len(setting_rows))
                direct_low, direct_high = _wilson(direct_success, len(direct_rows))
                validation_profile.append({
                    "validation": "On" if setting == "True" else "Off",
                    "Gemini success rate": llm_success / len(setting_rows) if setting_rows else 0.0,
                    "Gemini CI95 low": llm_low, "Gemini CI95 high": llm_high,
                    "Direct success rate": direct_success / len(direct_rows) if direct_rows else 0.0,
                    "Direct CI95 low": direct_low, "Direct CI95 high": direct_high,
                    "Gemini tool calls": sum(int(row.get("tool_calls") or 0) for row in setting_rows),
                    "Direct tool calls": sum(int(row.get("direct_tool_calls") or 0) for row in setting_rows),
                })
            st.subheader("Validation on versus off")
            st.bar_chart(validation_profile, x="validation",
                         y=["Gemini success rate", "Direct success rate"],
                         x_label="Preflight validation", y_label="Success rate",
                         alt="Measured Gemini and direct planner success with validation enabled and disabled")
            st.caption("Both settings use the same generated request set. Confidence limits and tool-call totals are included in the table.")
            st.dataframe(validation_profile, width="stretch", hide_index=True)
            selected_validation = st.selectbox("Validation setting", available,
                                               format_func=lambda value: "On" if value == "True" else "Off",
                                               key="analytics_llm_validation")
            subset = [row for row in llm_rows if row.get("validation") == selected_validation and
                      row.get("attempted", "True") == "True"]
            comparisons = []
            for label, success_key, cost_key, calls_key in (
                ("Gemini tool", "success", "cost", "tool_calls"),
                ("Direct planner", "direct_success", "direct_cost", "direct_tool_calls"),
            ):
                successes = [row for row in subset if row.get(success_key) == "True"]
                costs = [float(row[cost_key]) for row in successes if row.get(cost_key) not in (None, "")]
                success_low, success_high = _wilson(len(successes), len(subset))
                comparisons.append({"method": label, "attempted": len(subset), "successes": len(successes),
                                    "success_rate": len(successes) / len(subset) if subset else 0.0,
                                    "success_CI95_low": success_low, "success_CI95_high": success_high,
                                    "mean_success_cost": _mean(costs),
                                    "mean_tool_calls": _mean([float(row.get(calls_key) or 0) for row in subset])})
            invalid_counts = {
                "wrong tool": sum(row.get("wrong_tool") == "True" for row in subset),
                "invented arguments": sum(row.get("invented_arguments") == "True" for row in subset),
                "ignored constraints": sum(row.get("ignored_constraints") == "True" for row in subset),
                "validation rejected": sum(row.get("validation_rejected") == "True" for row in subset),
            }
            model_names = sorted({row["model"] for row in subset if row.get("model")})
            st.write({"requests": len({row.get("request_id") for row in subset}),
                      "answering models": model_names,
                      "direct outcome matches": sum(row.get("direct_planner_match") == "True" for row in subset),
                      "failure counts": invalid_counts})
            st.bar_chart(comparisons, x="method", y="success_rate", x_label="Execution path",
                         y_label="Success rate", alt="Gemini tool and direct planner success rates")
            st.caption("The direct planner executes the parsed tool arguments against the project planner. Cost uses successful requests only; call counts include unsuccessful requests too.")
            st.dataframe(comparisons, width="stretch", hide_index=True)
            cost_comparison = [{"method": row["method"], "mean_cost": row["mean_success_cost"]} for row in comparisons]
            call_comparison = [{"method": row["method"], "mean_calls": row["mean_tool_calls"]} for row in comparisons]
            cols = st.columns(2)
            with cols[0]:
                st.subheader("Successful solution cost")
                st.bar_chart(cost_comparison, x="method", y="mean_cost", x_label="Execution path",
                             y_label="Mean successful cost", alt="Successful cost for Gemini and direct planner")
            with cols[1]:
                st.subheader("Tool calls per request")
                st.bar_chart(call_comparison, x="method", y="mean_calls", x_label="Execution path",
                             y_label="Mean calls per request", alt="Tool calls per request comparison")
            st.caption("Validation comparison across settings is recorded in the experiment CSV; select On and Off to inspect each measured set.")
    with st.expander("Experiment data downloads", expanded=False):
        research_dir = ROOT / "results"
        csv_files = sorted(research_dir.glob("*.csv")) if research_dir.is_dir() else []
        if csv_files:
            selected_csv = st.selectbox("Research CSV", csv_files,
                                        format_func=lambda path: path.name,
                                        key="analytics_download_csv")
            st.download_button("Download selected CSV", selected_csv.read_bytes(),
                               file_name=selected_csv.name, mime="text/csv",
                               key="analytics_download_selected")
            summary_path = research_dir / "summary_tables.csv"
            if summary_path.is_file():
                st.caption("Summary table from the generated experiment pipeline.")
                st.dataframe(read_csv(summary_path), width="stretch", hide_index=True)
        else:
            st.info("No generated experiment CSVs are available yet. Run python run_all.py.")
    st.caption(stamp())


def render(page, ctx):
    {
        "A · World Model": world_model,
        "B · Route Planning": route_planning,
        "C · Rival Intelligence": rival_intelligence,
        "D · LLM Dispatcher": assistant,
        "E · Integration & Mission Control": mission_control,
        "Analytics": analytics,
        "G · Company Operations": company_operations,
    }[page](ctx)


def company_operations(ctx):
    """Show saved CityPulse extension evidence and clearly expose failed runs."""
    from project.params import load_params
    _, extension = load_params()
    result_dir = ROOT / "results" / "citypulse"
    hero("CityPulse AI project layer", "Company Operations",
         "Fleet schedules, Bayesian risk queries, generated disruptions, and matched configuration metrics.")
    st.caption(f"This page extends the inherited OEL route planner. {stamp()} | instance {ctx.instance_id}")
    cols = st.columns(4)
    cols[0].metric("Daily parcel demand", extension["parcels_per_day"])
    cols[1].metric("Stress-test demand", extension["stress_test_parcels"])
    cols[2].metric("Fleet size", extension["fleet_size"])
    cols[3].metric("Risk factor lambda", extension["risk_lambda"])
    st.subheader("Fleet scheduling")
    schedule_path = result_dir / "scheduling.csv"
    if schedule_path.is_file():
        frame = read_csv(schedule_path)
        st.dataframe(frame, width="stretch", hide_index=True)
        if any(str(row.get("validator_ok", "")).lower() == "false" for row in frame):
            st.warning("At least one solver run failed independent validation. See its termination and conflict count above.")
        stress_path = result_dir / "stress_trips.csv"
        stress_ok = any(row.get("size") == "stress" and row.get("method") == "min_conflicts"
                        and str(row.get("validator_ok", "")).lower() == "true" for row in frame)
        if stress_ok and stress_path.is_file():
            stress_rows = read_csv(stress_path)
            st.caption(f"Validated stress schedule: {len(stress_rows)} parcels in sequential trips. "
                       "Each recorded loading interval uses one bay, and directed travel time "
                       "and vehicle availability are checked independently.")
            with st.expander("Inspect all stress trip assignments"):
                st.dataframe(stress_rows, width="stretch", hide_index=True)
        elif (result_dir / "stress_partial.csv").is_file():
            partial = read_csv(result_dir / "stress_partial.csv")
            st.caption(f"Earlier partial stress schedule: {len(partial)} of "
                       f"{extension['stress_test_parcels']} parcels. This is not complete.")
            with st.expander("Inspect feasible stress subset"):
                st.dataframe(partial, width="stretch", hide_index=True)
    else:
        st.info("Scheduling experiment output is missing. Run python run_all.py from the project folder.")
    st.subheader("Bayesian risk intelligence")
    risk_path = result_dir / "risk_queries.csv"
    if risk_path.is_file():
        from project.task3_risk import DeliveryRisk
        risk_structure = DeliveryRisk(extension["bn_extra_causes"])
        edges = [f'"{parent}" -> "{node}";'
                 for node, parents in risk_structure.parents.items() for parent in parents]
        nodes = [f'"{node}";' for node in risk_structure.nodes]
        st.caption("The six nodes below are the actual network structure used for exact inference.")
        st.graphviz_chart("digraph { rankdir=LR; " + " ".join(nodes + edges) + " }",
                          width="stretch")
        cpt_path = result_dir / "learned_cpts.json"
        if cpt_path.is_file():
            learned = json.loads(cpt_path.read_text(encoding="utf-8"))["tables"]
            with st.expander("Inspect learned probability tables"):
                st.dataframe([{"node": node, "parent states": row["parents"],
                               "P(0)": row["p0"], "P(1)": row["p1"]}
                              for node, rows in learned.items() for row in rows],
                             width="stretch", hide_index=True)
        st.dataframe(read_csv(risk_path), width="stretch", hide_index=True)
        example_path = result_dir / "risk_route_example.json"
        if example_path.is_file():
            example = json.loads(example_path.read_text(encoding="utf-8"))
            if example.get("changed"):
                st.subheader("Measured route change")
                st.caption(f"From {example['source']} to {example['destination']} with risk lambda {extension['risk_lambda']}")
                st.dataframe([
                    {"route": "Ordinary A*", "base cost": example["ordinary_base_cost"],
                     "risk-adjusted cost": example["ordinary_adjusted_cost"],
                     "mean delay probability": example["ordinary_mean_delay_risk"]},
                    {"route": "Risk-aware A*", "base cost": example["risk_aware_base_cost"],
                     "risk-adjusted cost": example["risk_adjusted_cost"],
                     "mean delay probability": example["risk_aware_mean_delay_risk"]},
                ], width="stretch", hide_index=True)
                with st.expander("Inspect both executed planner paths"):
                    st.write("Ordinary:", example["ordinary_path"])
                    st.write("Risk-aware:", example["risk_aware_path"])
    else:
        st.info("Risk query output is missing. Run python run_all.py.")
    st.subheader("Generated disruption plan")
    st.dataframe(extension["disruptions"], width="stretch", hide_index=True)
    st.caption("These events execute in Live Fleet Operations. Open that section to inspect event and recovery records.")
    impact_path = result_dir / "disruption_impacts.csv"
    if impact_path.is_file():
        st.subheader("Measured disruption impact")
        st.caption("Each row compares the same seeded company day with one event removed. "
                   "Additional cost is the difference in executed travel cost; extra arrival "
                   "delay sums positive slot differences for parcels delivered in both days.")
        st.dataframe(read_csv(impact_path), width="stretch", hide_index=True)
    st.subheader("C0, C1, and C2 comparison")
    summary_path = result_dir / "comparison_summary.csv"
    if summary_path.is_file():
        st.dataframe(read_csv(summary_path), width="stretch", hide_index=True)
        st.caption("Metrics come from validated movement and delivery events across ten matched simulated days per configuration.")
    else:
        st.info("Configuration comparison output is missing. Run python run_all.py.")
    st.caption(stamp())
