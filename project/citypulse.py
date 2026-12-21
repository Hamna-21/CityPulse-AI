"""Task 2 to 4 integration runner for the CS-370 project extension."""
from dataclasses import asdict
from pathlib import Path
import csv
import json
import os
import random
import time

from common import MEMBERS
from config import CMS_IDS, GROUP_STAMP, INSTANCE, INSTANCE_ID, GRID
from project.params import load_params, seed_base
from project.task2_csp import FleetCSP, make_parcels
from project.task3_risk import DeliveryRisk

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "citypulse"
OEL, EXT = load_params()
SEED = seed_base(CMS_IDS)


def vehicles():
    return [{"id": f"V{i + 1}", "capacity": EXT["vehicle_capacity"],
             "capabilities": ["standard", *caps]}
            for i, caps in enumerate(EXT["vehicle_capabilities"])]


def cost(a, b):
    from project.api import cost as oel_cost
    return oel_cost(tuple(a), tuple(b))


def write_csv(name, rows):
    OUT.mkdir(parents=True, exist_ok=True)
    data = [dict(row, instance_id=INSTANCE_ID, group_stamp=GROUP_STAMP) for row in rows]
    with (OUT / name).open("w", newline="", encoding="utf-8") as f:
        fields = list(dict.fromkeys(key for row in data for key in row)) if data else ["group_stamp"]
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(data)


def scheduling_experiments(risk_model):
    rows, schedule_files = [], {}
    stops = OEL["delivery_stops"]
    fleet = vehicles()
    for label, count in (("daily", EXT["parcels_per_day"]), ("stress", EXT["stress_test_parcels"])):
        parcels = make_parcels(count, stops, EXT["special_parcel_classes"], EXT["horizon_slots"],
                               EXT["time_window_width_slots"], SEED + count)
        if label == "stress":
            from project.trip_schedule import TripScheduler
            for method in ("backtracking", "min_conflicts"):
                trip_solver = TripScheduler(parcels, fleet, OEL["start"], cost,
                                            EXT["horizon_slots"], EXT["charging_bays"],
                                            timeout=10)
                started = time.perf_counter()
                if method == "backtracking":
                    assignment, stats = trip_solver.backtracking()
                else:
                    assignment, stats = trip_solver.min_conflicts(seed=SEED + count,
                                                                  steps=500, restarts=4)
                seconds = time.perf_counter() - started
                checked, errors = trip_solver.validate(assignment)
                stats.update(size=label, method=method, parcels=count, seconds=seconds,
                             assignments_tried=trip_solver.attempts, validator_ok=checked,
                             violations=errors, trips=len(assignment or {}),
                             scheduling_model="sequential_trips_with_tick_level_bay")
                rows.append(stats)
                if checked and method == "min_conflicts":
                    write_csv("stress_trips.csv", [
                        {"parcel": parcel.id, "vehicle": placed.vehicle,
                         "destination": str(trip.location), "kind": parcel.kind,
                         "load_start_tick": placed.load_start,
                         "delivery_tick": placed.arrival,
                         "delivery_slot": placed.arrival // trip_solver.slot_ticks,
                         "return_tick": placed.return_tick,
                         "trip_load": len(trip.parcels), "validator_ok": checked}
                        for trip, placed in assignment.items() for parcel in trip.parcels])
            print(f"{GROUP_STAMP}\nCSP stress trips: {rows[-2:]}")
            continue
        csp = FleetCSP(parcels, fleet, range(EXT["horizon_slots"]), EXT["vehicle_capacity"], cost,
                       # Modeling assumption: one generated slot represents a full
                       # delivery shift, not one grid edge. 120 cost units covers
                       # the longest measured OEL stop-to-stop route in this city.
                       slot_cost=120, depot_limit=EXT["charging_bays"], timeout=8)
        for method in ("backtracking", "min_conflicts"):
            started = time.perf_counter()
            if method == "backtracking":
                csp.timeout = 2 if label == "stress" else 8
                assignment, stats = csp.solve()
            else:
                assignment, stats = csp.min_conflicts(steps=350, restarts=2, seed=SEED + count)
            seconds = time.perf_counter() - started
            checked, errors = csp.validate(assignment)
            stats.update(size=label, method=method, parcels=count, seconds=seconds,
                         assignments_tried=csp.attempts, validator_ok=checked, violations=errors)
            if label == "stress":
                stats["single_load_model_bound"] = (EXT["horizon_slots"] *
                                                     EXT["charging_bays"] * EXT["vehicle_capacity"])
                stats["bound_exceeded_under_current_model"] = count > stats["single_load_model_bound"]
            if not checked:
                stats["conflict_count"] = len(errors)
                stats["violations"] = ";".join(errors[:12])
            rows.append(stats)
            if checked and label == "daily" and method == "backtracking":
                schedule_files[label] = [(p.id, val[0]["id"], val[1], p.location, p.kind)
                                         for p, val in assignment.items()]
        print(f"{GROUP_STAMP}\nCSP {label}: {rows[-2:]}")
    write_csv("scheduling.csv", rows)
    return schedule_files.get("daily", []), rows


def risk_experiments():
    model = DeliveryRisk(EXT["bn_extra_causes"], SEED)
    model.simulate(2000)
    queries = []
    for target, evidence in model.query_set():
        exact = model.exact(evidence, target)
        for n in (1000, 100000):
            sampled = model.rejection(evidence, n, target)
            queries.append({"target": target, "evidence": json.dumps(evidence), "exact": exact,
                            "absolute_error": abs(sampled["estimate"] - exact)
                            if sampled["estimate"] is not None else None, **sampled})
    OUT.mkdir(parents=True, exist_ok=True)
    tables = {node: [{"parents": list(key), "p0": values[0], "p1": values[1]}
                     for key, values in table.items()] for node, table in model.tables.items()}
    (OUT / "learned_cpts.json").write_text(json.dumps({"stamp": GROUP_STAMP, "tables": tables}, indent=2), encoding="utf8")
    write_csv("risk_queries.csv", queries)
    return model, queries


def _legacy_planned_comparison(model, schedule):
    from project.api import plan
    rows = []
    stops = [tuple(s) for s in OEL["delivery_stops"]]
    for day in range(10):
        rng = random.Random(SEED + day)
        weather, rush = int(rng.random() < .28), int(rng.random() < .42)
        for config in ("C0", "C1", "C2"):
            started = time.perf_counter()
            parcels = schedule if config != "C0" and schedule else ([] if config != "C0" else [
                (f"P{i + 1:04d}", f"V{i % len(vehicles()) + 1}", i % EXT["horizon_slots"],
                 stops[i % len(stops)], "standard") for i in range(EXT["parcels_per_day"])])
            total, complete, on_time, interceptions, replans = 0.0, 0, 0, 0, 0
            failed = 0
            unavailable = set()
            events = [event for event in EXT["disruptions"] if event["slot"] <= EXT["horizon_slots"]]
            # Each configured event changes the day's available resources or demand.
            for event in events:
                if event["type"] == "vehicle_breakdown":
                    unavailable.add(f"V{event['target'] + 1}")
                elif event["type"] == "depot_outage":
                    unavailable.update(v["id"] for v in vehicles()[event["target"]:])
                elif event["type"] == "rush_parcel":
                    failed += int(event["target"])
                elif event["type"] in ("road_closure", "rival_swarm"):
                    replans += 1
            for i, item in enumerate(parcels):
                pid, vid, slot, destination, kind = item
                if vid in unavailable:
                    failed += 1
                    continue
                start = tuple(OEL["start"])
                multiplier = None
                if config == "C2":
                    risk_cache = {}
                    def multiplier(a, b, w=weather, h=rush):
                        evidence = {"weather": w, "rush_hour": h,
                                    EXT["bn_extra_causes"][0]: int((a[0] + b[0]) % 5 == 0),
                                    EXT["bn_extra_causes"][1]: int((a[1] + b[1]) % 7 == 0)}
                        key = tuple(sorted(evidence.items()))
                        if key not in risk_cache:
                            risk_cache[key] = model.exact(evidence, "delay")
                        return 1 + EXT["risk_lambda"] * risk_cache[key]
                route = plan(start, [tuple(destination)], multiplier=multiplier)
                if not route.found:
                    failed += 1
                    continue
                complete += 1
                total += route.cost
                due = min(EXT["horizon_slots"] - 1, slot + EXT["time_window_width_slots"] - 1)
                arrival = slot + max(1, int(route.cost // max(1, OEL["grid_size"])))
                on_time += int(arrival <= due)
                # This runner plans routes but does not execute rival turns.
            elapsed = time.perf_counter() - started
            rows.append({"day": day + 1, "seed": SEED + day, "configuration": config,
                         "on_time": None, "planned_on_time": on_time / max(1, complete),
                         "route_cost": total, "interceptions": None,
                         "planned_reachable": complete, "failed": failed,
                         "replans": replans, "seconds": elapsed, "weather": weather, "rush_hour": rush})
    write_csv("daily_metrics.csv", rows)
    summary = []
    from scipy.stats import t
    from statistics import mean, stdev
    for config in ("C0", "C1", "C2"):
        for key in ("on_time", "route_cost", "interceptions"):
            vals = [r[key] for r in rows if r["configuration"] == config and r[key] is not None]
            m = mean(vals) if vals else None
            margin = t.ppf(.975, len(vals) - 1) * stdev(vals) / len(vals) ** .5 if len(vals) > 1 else None
            summary.append({"configuration": config, "metric": key, "n": len(vals), "mean": m,
                            "ci95_low": m - margin if margin is not None else None,
                            "ci95_high": m + margin if margin is not None else None})
    write_csv("comparison_summary.csv", summary)
    return rows, summary


def daily_comparison(model, schedule):
    """Compare configurations using executed fleet events on matched days."""
    from statistics import mean, stdev
    from scipy.stats import t
    from project.simulation import CompanyDay

    rows = []
    for day_index in range(10):
        day_seed = SEED + day_index
        parcels = make_parcels(EXT["parcels_per_day"], OEL["delivery_stops"],
                               EXT["special_parcel_classes"], EXT["horizon_slots"],
                               EXT["time_window_width_slots"], SEED + EXT["parcels_per_day"])
        solver = FleetCSP(parcels, vehicles(), range(EXT["horizon_slots"]),
                          EXT["vehicle_capacity"], cost, slot_cost=120,
                          depot_limit=EXT["charging_bays"], timeout=8)
        assigned, solve_info = solver.solve()
        schedule_valid, schedule_errors = solver.validate(assigned)
        planned = ([(p.id, v["id"], slot, p.location, p.kind)
                    for p, (v, slot) in assigned.items()] if schedule_valid else [])
        baseline = [(p.id, "V1", 0, p.location, p.kind) for p in parcels]
        weather = int(random.Random(day_seed).random() < .28)
        rush = int(random.Random(day_seed + 1).random() < .42)
        risk_cache = {}

        def multiplier(a, b):
            evidence = {"weather": weather, "rush_hour": rush,
                        EXT["bn_extra_causes"][0]: int((a[0] + b[0]) % 5 == 0),
                        EXT["bn_extra_causes"][1]: int((a[1] + b[1]) % 7 == 0)}
            key = tuple(sorted(evidence.items()))
            if key not in risk_cache:
                risk_cache[key] = model.exact(evidence, "delay")
            return 1 + EXT["risk_lambda"] * risk_cache[key]

        for config in ("C0", "C1", "C2"):
            started = time.perf_counter()
            if config != "C0" and not schedule_valid:
                rows.append({"day": day_index + 1, "seed": day_seed,
                             "configuration": config, "status": "schedule_failed",
                             "schedule_errors": ";".join(schedule_errors[:5]),
                             "solve_termination": solve_info["termination"]})
                continue
            simulation = CompanyDay(EXT, parcels, baseline if config == "C0" else planned,
                                    seed=day_seed, risk_multiplier=multiplier if config == "C2" else None)
            outcome = simulation.run()
            rows.append({"day": day_index + 1, "seed": day_seed,
                         "configuration": config, "status": "validated" if outcome["validated"] else "invalid",
                         "schedule_valid": schedule_valid if config != "C0" else None,
                         "generated": outcome["generated"],
                         "delivered": outcome["delivered"], "undelivered": outcome["undelivered"],
                         "on_time": outcome["on_time_rate"], "route_cost": outcome["executed_cost"],
                         "interceptions": outcome["interceptions"], "replans": outcome["replans"],
                         "slips": outcome["slips"], "disruptions": outcome["disruptions"],
                         "violations": ";".join(outcome["violations"]),
                         "seconds": time.perf_counter() - started,
                         "weather": weather, "rush_hour": rush})
    write_csv("daily_metrics.csv", rows)
    summary = []
    for config in ("C0", "C1", "C2"):
        for key in ("delivered", "undelivered", "on_time", "route_cost", "interceptions"):
            vals = [r[key] for r in rows if r["configuration"] == config and r["status"] == "validated"]
            m = mean(vals) if vals else None
            margin = t.ppf(.975, len(vals) - 1) * stdev(vals) / len(vals) ** .5 if len(vals) > 1 else None
            lower = m - margin if margin is not None else None
            upper = m + margin if margin is not None else None
            if lower is not None:
                lower = max(0.0, lower)
            if upper is not None and key == "on_time":
                upper = min(1.0, upper)
            summary.append({"configuration": config, "metric": key, "n": len(vals),
                            "mean": m, "ci95_low": lower, "ci95_high": upper})
    write_csv("comparison_summary.csv", summary)
    return rows, summary


def main():
    print(GROUP_STAMP)
    print(f"CityPulse AI instance {INSTANCE_ID}")
    risk, queries = risk_experiments()
    from project.risk_route_example import find_route_change
    route_example = find_route_change()
    (OUT / "risk_route_example.json").write_text(json.dumps(route_example, indent=2), encoding="utf-8")
    schedule, sched_rows = scheduling_experiments(risk)
    daily, summary = daily_comparison(risk, schedule)
    from project.disruption_impact import measure_impacts
    daily_parcels = make_parcels(EXT["parcels_per_day"], OEL["delivery_stops"],
                                 EXT["special_parcel_classes"], EXT["horizon_slots"],
                                 EXT["time_window_width_slots"], SEED + EXT["parcels_per_day"])
    impacts = measure_impacts(EXT, daily_parcels, schedule, SEED)
    write_csv("disruption_impacts.csv", impacts)
    result = {"instance_id": INSTANCE_ID, "stamp": GROUP_STAMP,
              "extension": EXT, "risk_queries": len(queries), "schedule_runs": sched_rows,
              "risk_route_changed": route_example["changed"],
              "daily_days_per_configuration": 10, "summary": summary,
              "disruption_impacts": impacts,
              "live_llm_status": "configured_not_evaluated_here" if os.getenv("GOOGLE_API_KEY") else "blocked_without_GOOGLE_API_KEY",
              "comparison_scope": "executed vehicle events with independent movement and delivery validation"}
    result["official_requirements_met"] = (
        all(row["validator_ok"] for row in sched_rows)
        and all(item["n"] >= 10 for item in summary)
        and all(row.get("delivered") == row.get("generated")
                for row in daily if row["configuration"] == "C2")
    )
    result["completion_status"] = "PASS" if result["official_requirements_met"] else "PARTIAL"
    (OUT / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf8")
    print(json.dumps(result, indent=2))
    print(GROUP_STAMP)
    if not result["official_requirements_met"]:
        raise RuntimeError("CityPulse official requirements remain incomplete: the current slot model cannot schedule 128 parcels; see summary.json and scheduling.csv")
    return result


if __name__ == "__main__":
    main()
