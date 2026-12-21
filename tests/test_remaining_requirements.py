"""Integration checks for adversarial fleet moves, live risk, and impacts."""
from config import GRID
from project.citypulse import EXT, OEL, SEED, cost, vehicles
from project.disruption_impact import measure_impacts
from project.live_fleet import fleet_snapshot, new_official_day
from project.task2_csp import FleetCSP, make_parcels
from ui.fleet_map import fleet_svg
from world.transitions import legal_neighbors


def test_close_rival_triggers_legal_vehicle_alpha_beta_action():
    day, _ = new_official_day()
    day.rival = legal_neighbors(GRID, day.depot, day.edges)[0]
    day.step()
    assert day.vehicle_searches >= 1
    assert any(event["kind"] == "vehicle_search" for event in day.events)
    assert day.validate_events()[0]


def test_live_c2_exposes_real_delay_and_adjusted_road_cost():
    day, previews = new_official_day(mode="C2")
    snapshot = fleet_snapshot(day, previews)
    assert snapshot["routing_mode"] == "C2"
    assert snapshot["risk_steps"]
    assert all(0 <= row["delay_probability"] <= 1 for row in snapshot["risk_steps"])
    assert all(row["adjusted_cost"] >= row["base_cost"] for row in snapshot["risk_steps"])
    assert "P(delay)" in fleet_svg(snapshot)


def test_each_disruption_has_valid_matched_cost_and_delay_measurement():
    parcels = make_parcels(EXT["parcels_per_day"], OEL["delivery_stops"],
                           EXT["special_parcel_classes"], EXT["horizon_slots"],
                           EXT["time_window_width_slots"], SEED + EXT["parcels_per_day"])
    solver = FleetCSP(parcels, vehicles(), range(EXT["horizon_slots"]),
                      EXT["vehicle_capacity"], cost, slot_cost=120,
                      depot_limit=EXT["charging_bays"], timeout=8)
    assigned, _ = solver.solve()
    assert solver.validate(assigned)[0]
    schedule = [(p.id, v["id"], slot, p.location, p.kind)
                for p, (v, slot) in assigned.items()]
    rows = measure_impacts(EXT, parcels, schedule, SEED)
    assert {row["event"] for row in rows} == {e["type"] for e in EXT["disruptions"]}
    assert all(row["full_validated"] and row["without_validated"] for row in rows)
    assert all(row["additional_cost"] == row["full_day_cost"] - row["without_event_cost"]
               for row in rows)
    assert all(row["extra_arrival_delay_slots"] >= 0 for row in rows)
