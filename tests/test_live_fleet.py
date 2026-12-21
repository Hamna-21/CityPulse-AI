"""The live dashboard must expose real company state, not planned outcomes."""

from project.live_fleet import fleet_snapshot, new_official_day
from ui.fleet_map import fleet_svg


def test_official_live_map_has_all_vehicles_and_parcels():
    day, previews = new_official_day()
    snapshot = fleet_snapshot(day, previews)
    svg = fleet_svg(snapshot)

    assert len(snapshot["vehicles"]) == 3
    assert len(snapshot["parcels"]) == 47
    assert all(vehicle["assigned"] for vehicle in snapshot["vehicles"])
    assert sum(len(vehicle["assigned"]) for vehicle in snapshot["vehicles"]) == 47
    assert snapshot["counts"] == {"pending": 47, "in-transit": 0,
                                   "delivered": 0, "late": 0}
    assert all(parcel["id"] in svg for parcel in snapshot["parcels"])
    assert all(vehicle["id"] in svg for vehicle in snapshot["vehicles"])
    assert snapshot["schedule_info"]["valid"]
    assert snapshot["schedule_info"]["assigned"] == 47
    assert snapshot["schedule_info"]["assignments_tried"] > 0
    assert "Grid cell (0, 0)" in svg

    day.step()
    advanced = fleet_snapshot(day, previews)
    assert advanced["clock"] == 1
    assert advanced["counts"]["in-transit"] > 0
    assert sum(len(vehicle["actual_route"]) - 1 for vehicle in advanced["vehicles"]) > 0
    assert any(event["kind"] == "route_plan" for event in advanced["ai_events"])
    assert day.validate_events()[0]
