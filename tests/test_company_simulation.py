"""Independent checks for executed company events and CityPulse tools."""
from unittest.mock import patch
import pytest

from config import INSTANCE
from project.citypulse import EXT, OEL, SEED, cost, vehicles
from project.dispatcher import CityPulseDispatcher
from project.simulation import CompanyDay
from project.task2_csp import FleetCSP, Parcel, make_parcels
from project.risk_route_example import find_route_change
from part_d.interface import ValidationError


def scheduled_day():
    parcels = make_parcels(47, OEL["delivery_stops"], EXT["special_parcel_classes"],
                           EXT["horizon_slots"], EXT["time_window_width_slots"], SEED + 47)
    csp = FleetCSP(parcels, vehicles(), range(12), 8, cost, slot_cost=120,
                   depot_limit=1, timeout=8)
    assigned, _ = csp.solve()
    assert csp.validate(assigned)[0]
    return parcels, [(p.id, v["id"], slot, p.location, p.kind)
                     for p, (v, slot) in assigned.items()]


def test_company_day_counts_only_actual_deliveries():
    parcels, assignment = scheduled_day()
    day = CompanyDay(EXT, parcels, assignment, SEED)
    result = day.run()
    assert result["validated"]
    assert result["generated"] == 52
    assert result["delivered"] == sum(e["kind"] == "delivery" for e in day.events)
    assert result["delivered"] + result["undelivered"] == 52
    assert all(e["kind"] != "delivery" or e["parcel"] in day.arrivals for e in day.events)


def test_unscheduled_parcels_are_never_counted_as_delivered():
    parcels, _ = scheduled_day()
    day = CompanyDay({**EXT, "disruptions": []}, parcels, [], SEED)
    result = day.run()
    assert result["undelivered"] == 47
    assert all(day.status[p.id] == "pending" for p in parcels)


@pytest.mark.parametrize("event", EXT["disruptions"], ids=lambda e: e["type"])
def test_each_official_disruption_has_recovery_record(event):
    parcels, assignment = scheduled_day()
    day = CompanyDay({**EXT, "disruptions": [event]}, parcels, assignment, SEED)
    outcome = day.run()
    records = [e for e in day.events if e["kind"] == "disruption"]
    assert outcome["validated"]
    assert len(records) == 1
    assert records[0]["event"] == event["type"]
    assert "before" in records[0] and "after" in records[0]
    assert "recovery" in records[0]
    assert any(e["kind"] == "reschedule" for e in day.events)


def test_bayesian_route_change_is_from_real_planner_paths():
    example = find_route_change()
    assert example["changed"]
    assert example["ordinary_path"] != example["risk_aware_path"]
    assert example["risk_adjusted_cost"] < example["ordinary_adjusted_cost"]


def test_independent_csp_validator_reports_each_official_rule():
    a = Parcel("A", (0, 0), "standard", 2, 0, 0)
    b = Parcel("B", (0, 1), "fragile", 1, 0, 1)
    v1 = {"id": "V1", "capacity": 2, "capabilities": ["standard", "fragile"]}
    v2 = {"id": "V2", "capacity": 2, "capabilities": ["standard"]}
    base = FleetCSP([a, b], [v1, v2], [0, 1], 2,
                    lambda x, y: 1 if x != y else 0, slot_cost=2, depot_limit=1)
    assert base.validate({a: (v1, 0), b: (v1, 1)})[0]
    assert "time_window:A" in base.validate({a: (v1, 1), b: (v1, 0)})[1]
    assert "vehicle_capability:B" in base.validate({a: (v1, 0), b: (v2, 1)})[1]
    assert any(x.startswith("vehicle_capacity") for x in base.validate({a: (v1, 0), b: (v1, 0)})[1])
    assert any(x.startswith("depot_capacity") for x in base.validate({a: (v1, 0), b: (v2, 0)})[1])
    slow = FleetCSP([a, b], [v1], [0, 1], 2, lambda x, y: 10, slot_cost=2)
    assert any(x.startswith("directed_travel") for x in slow.validate({a: (v1, 0), b: (v1, 1)})[1])
    one_way = FleetCSP([a, b], [v1], [0, 1], 2, lambda x, y: float("inf"), slot_cost=2)
    assert any(x.startswith("one_way_unreachable") for x in one_way.validate({a: (v1, 0), b: (v1, 1)})[1])


def test_event_validator_rejects_illegal_movement_and_false_delivery():
    parcels, assignment = scheduled_day()
    day = CompanyDay(EXT, parcels, assignment, SEED)
    day.events.append({"tick": 0, "kind": "movement", "vehicle": "V1",
                       "source": day.depot, "position": (-1, -1)})
    day.events.append({"tick": 0, "slot": 0, "kind": "delivery", "vehicle": "V1",
                       "parcel": parcels[0].id, "on_time": True})
    valid, errors = day.validate_events()
    assert not valid
    assert any(x.startswith("illegal_move") for x in errors)
    assert any(x.startswith("undelivered_load") for x in errors)


def test_dispatcher_rejects_invented_arguments_and_evidence():
    dispatcher = CityPulseDispatcher()
    with patch.object(dispatcher, "_llm_request", return_value={"tool": "simulate", "args": {"fake": 1}}):
        try:
            dispatcher.handle("run day")
            assert False
        except ValidationError:
            pass
    with patch.object(dispatcher, "_llm_request", return_value={"tool": "query_risk", "args": {"evidence": {"weather": 2}}}):
        try:
            dispatcher.handle("risk")
            assert False
        except ValidationError:
            pass


def test_dispatcher_all_four_tools_execute_python_backends():
    dispatcher = CityPulseDispatcher()
    calls = [
        ("plan_route", {"start": INSTANCE["start"], "goal": INSTANCE["delivery_stops"][0]}),
        ("reschedule", {"seed": SEED + 47}),
        ("simulate", {"seed": SEED + 47}),
        ("query_risk", {"evidence": {"weather": 1}}),
    ]
    for tool, args in calls:
        with patch.object(dispatcher, "_llm_request", return_value={"tool": tool, "args": args}):
            outcome = dispatcher.handle(tool)
        assert outcome["parsed"]["tool"] == tool
        assert outcome["result"]["ok"]
        assert outcome["cache_hit"] is False
