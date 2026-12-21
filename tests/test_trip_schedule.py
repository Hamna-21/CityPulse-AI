"""Independent evidence for sequential stress trips and official streets."""
from dataclasses import replace

from config import GRID, INSTANCE, INSTANCE_ID
from part_a.environment import make_edges
from project.api import _EDGES
from project.citypulse import EXT, OEL, SEED, cost, vehicles
from project.task2_csp import make_parcels
from project.trip_schedule import TripScheduler


def official_solver():
    parcels = make_parcels(EXT["stress_test_parcels"], OEL["delivery_stops"],
                           EXT["special_parcel_classes"], EXT["horizon_slots"],
                           EXT["time_window_width_slots"], SEED + EXT["stress_test_parcels"])
    return TripScheduler(parcels, vehicles(), OEL["start"], cost,
                         EXT["horizon_slots"], EXT["charging_bays"], timeout=10)


def test_both_methods_cover_all_128_with_independent_validation():
    solver = official_solver()
    backtracked, backtrack_info = solver.backtracking()
    assert backtrack_info["valid"]
    assert solver.validate(backtracked) == (True, [])
    assert sum(len(trip.parcels) for trip in backtracked) == 128

    local = official_solver()
    repaired, local_info = local.min_conflicts(seed=SEED + 128, steps=500, restarts=4)
    assert local_info["valid"]
    assert local_info["iterations"] > 0
    assert local.validate(repaired) == (True, [])
    assert sum(len(trip.parcels) for trip in repaired) == 128
    assert len({placed.load_start // 120 for placed in repaired.values()}) < len(repaired)


def test_validator_rejects_timing_and_depot_collision():
    solver = official_solver()
    assigned, _ = solver.backtracking()
    first = next(iter(assigned))
    invalid = dict(assigned)
    invalid[first] = replace(invalid[first], arrival=invalid[first].load_start)
    assert any(error.startswith("travel_time") for error in solver.validate(invalid)[1])

    trips = list(assigned)
    invalid = dict(assigned)
    invalid[trips[1]] = replace(invalid[trips[1]],
                                load_start=invalid[trips[0]].load_start)
    assert any(error.startswith("depot_capacity") for error in solver.validate(invalid)[1])


def test_trip_cost_uses_unchanged_official_one_way_city():
    assert GRID.shape == (INSTANCE["grid_size"], INSTANCE["grid_size"])
    assert _EDGES == make_edges(GRID, INSTANCE_ID, tuple(INSTANCE["start"]),
                                [tuple(stop) for stop in INSTANCE["delivery_stops"]])
    solver = official_solver()
    assert all(solver.travel[trip.location][0] == cost(solver.depot, trip.location)
               and solver.travel[trip.location][1] == cost(trip.location, solver.depot)
               for trip in solver.trips)
