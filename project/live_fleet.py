"""Read-only fleet snapshots and official day construction for the dashboard."""
from config import INSTANCE
import time
from project.api import plan
from project.citypulse import EXT, OEL, SEED, cost, vehicles
from project.simulation import CompanyDay
from project.task2_csp import FleetCSP, make_parcels


def new_official_day(seed=SEED, mode="C1"):
    if mode not in ("C1", "C2"):
        raise ValueError("Live routing mode must be C1 or C2")
    parcels = make_parcels(EXT["parcels_per_day"], OEL["delivery_stops"],
                           EXT["special_parcel_classes"], EXT["horizon_slots"],
                           EXT["time_window_width_slots"], SEED + EXT["parcels_per_day"])
    solver = FleetCSP(parcels, vehicles(), range(EXT["horizon_slots"]),
                      EXT["vehicle_capacity"], cost, slot_cost=120,
                      depot_limit=EXT["charging_bays"], timeout=8)
    started = time.perf_counter()
    assigned, stats = solver.solve()
    solve_seconds = time.perf_counter() - started
    valid, errors = solver.validate(assigned)
    if not valid:
        raise RuntimeError(f"Official day schedule failed: {stats['termination']}; {errors[:5]}")
    # Give an idle company vehicle a whole depot load only when the independent
    # six-constraint validator accepts the revised complete schedule.
    used = {vehicle["id"] for vehicle, _ in assigned.values()}
    for idle in (v for v in vehicles() if v["id"] not in used):
        groups = sorted({(vehicle["id"], slot) for vehicle, slot in assigned.values()},
                        key=lambda item: item[1])
        for source_id, source_slot in groups:
            load = [p for p, (vehicle, slot) in assigned.items()
                    if vehicle["id"] == source_id and slot == source_slot]
            candidate = dict(assigned)
            candidate.update({p: (idle, source_slot) for p in load})
            if solver.validate(candidate)[0]:
                assigned = candidate
                used.add(idle["id"])
                break
    valid, errors = solver.validate(assigned)
    if not valid:
        raise RuntimeError(f"Balanced official schedule failed validation: {errors[:5]}")
    assignment = [(p.id, v["id"], slot, p.location, p.kind)
                  for p, (v, slot) in assigned.items()]
    multiplier = None
    if mode == "C2":
        from project.task3_risk import DeliveryRisk
        import random
        model = DeliveryRisk(EXT["bn_extra_causes"], SEED)
        model.simulate(2000)
        weather = int(random.Random(seed).random() < .28)
        rush = int(random.Random(seed + 1).random() < .42)
        risk_cache = {}

        def multiplier(a, b):
            evidence = {"weather": weather, "rush_hour": rush,
                        EXT["bn_extra_causes"][0]: int((a[0] + b[0]) % 5 == 0),
                        EXT["bn_extra_causes"][1]: int((a[1] + b[1]) % 7 == 0)}
            key = tuple(sorted(evidence.items()))
            if key not in risk_cache:
                risk_cache[key] = model.exact(evidence, "delay")
            return 1 + EXT["risk_lambda"] * risk_cache[key]
    day = CompanyDay(EXT, parcels, assignment, seed=seed, risk_multiplier=multiplier)
    day.routing_mode = mode
    day.schedule_info = {"algorithm": "MRV backtracking with forward checking",
                         "assigned": len(assignment), "valid": valid,
                         "assignments_tried": stats["attempts"],
                         "solve_seconds": solve_seconds,
                         "vehicle_loads": {vid: sum(row[1] == vid for row in assignment)
                                           for vid in day.vehicles}}
    previews = {}
    for vehicle_id in day.vehicles:
        jobs = sorted((slot, pid) for pid, (vid, slot) in day.assignment.items()
                      if vid == vehicle_id)
        if jobs:
            route = plan(day.depot, [day.parcels[jobs[0][1]].location], multiplier=multiplier)
            previews[vehicle_id] = route.cells if route.found else []
        else:
            previews[vehicle_id] = []
    return day, previews


def fleet_snapshot(day, previews):
    """Return only observed engine state and a labeled route preview."""
    slot = day.clock // 120
    by_vehicle = {vid: [] for vid in day.vehicles}
    for pid, (vid, assigned_slot) in day.assignment.items():
        by_vehicle[vid].append((assigned_slot, pid))
    actual_paths = {vid: [day.depot] for vid in day.vehicles}
    rival_path = []
    for event in day.events:
        if event["kind"] == "movement":
            actual_paths[event["vehicle"]].append(tuple(event["position"]))
        elif event["kind"] == "rival_move":
            if not rival_path:
                rival_path.append(tuple(event["source"]))
            rival_path.append(tuple(event["position"]))
    vehicle_rows = []
    risk_cells = {}
    risk_steps = []
    for vid, vehicle in day.vehicles.items():
        jobs = sorted(by_vehicle[vid])
        active = bool(vehicle.path)
        planned = [vehicle.position, *vehicle.path] if active else previews.get(vid, [])
        for source, destination in zip(planned, planned[1:]):
            from config import GRID
            from world.grid import TERRAIN_NAMES
            base = float(INSTANCE["terrain_cost"][TERRAIN_NAMES[int(GRID[tuple(destination)])]])
            factor = day.risk_multiplier(tuple(source), tuple(destination)) if day.risk_multiplier else 1.0
            risk = (factor - 1) / EXT["risk_lambda"] if day.risk_multiplier else None
            row = {"vehicle": vid, "from": tuple(source), "to": tuple(destination),
                   "base_cost": base, "delay_probability": risk,
                   "adjusted_cost": base * factor}
            risk_cells[tuple(destination)] = row
            risk_steps.append(row)
        vehicle_rows.append({"id": vid, "position": tuple(vehicle.position),
                             "capacity": vehicle.capacity, "load": tuple(vehicle.load),
                             "assigned": tuple(pid for _, pid in jobs),
                             "planned_route": tuple(tuple(c) for c in planned),
                             "route_kind": "active" if active else "first assignment preview",
                             "actual_route": tuple(actual_paths[vid])})
    parcel_rows = []
    for parcel in day.parcels.values():
        state = day.status[parcel.id]
        late = (day.arrivals.get(parcel.id, slot) > parcel.latest
                if state == "delivered" else slot > parcel.latest)
        display = "late" if late else "in-transit" if state == "aboard" else state
        vid, assigned_slot = day.assignment.get(parcel.id, (None, None))
        parcel_rows.append({"id": parcel.id, "destination": tuple(parcel.location),
                            "vehicle": vid, "assigned_slot": assigned_slot,
                            "earliest": parcel.earliest, "deadline": parcel.latest,
                            "kind": parcel.kind, "state": display,
                            "raw_state": state, "late": late,
                            "rush": parcel.id.startswith("R")})
    counts = {name: sum(p["state"] == name for p in parcel_rows)
              for name in ("pending", "in-transit", "delivered", "late")}
    disruptions = [e for e in day.events if e["kind"] in ("disruption", "reschedule")]
    ai_events = [e for e in day.events if e["kind"] in
                 ("route_plan", "rival_search", "vehicle_search", "slip",
                  "reschedule", "disruption")]
    return {"clock": day.clock, "slot": slot, "horizon": EXT["horizon_slots"] * 120,
            "vehicles": vehicle_rows, "parcels": parcel_rows, "counts": counts,
            "rival": tuple(day.rival), "rival_path": rival_path,
            "disruptions": disruptions, "recent_events": day.events[-25:],
            "ai_events": ai_events[-12:],
            "schedule_info": getattr(day, "schedule_info", None),
            "adversarial_searches": day.adversarial_searches,
            "adversarial_nodes": day.adversarial_nodes,
            "vehicle_searches": day.vehicle_searches,
            "vehicle_search_nodes": day.vehicle_search_nodes,
            "risk_routing": day.risk_multiplier is not None,
            "routing_mode": getattr(day, "routing_mode", "C1"),
            "risk_cells": risk_cells, "risk_steps": risk_steps,
            "cost": day.cost, "interceptions": day.interceptions,
            "slips": day.slips, "replans": day.replans,
            "finished": slot >= EXT["horizon_slots"],
            "original_parcels": EXT["parcels_per_day"],
            "rush_count": sum(p["rush"] for p in parcel_rows),
            "depot": tuple(INSTANCE["start"])}
