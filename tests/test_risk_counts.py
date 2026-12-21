"""Counted CPT columns must retain the meaning of binary states."""

from project.task3_risk import DeliveryRisk


def test_cpt_zero_and_one_columns_match_observed_counts():
    model = DeliveryRisk(["vehicle_condition", "sensor_outage"])
    model.rows = [
        {"weather": 1, "rush_hour": 0, "congestion": 1,
         "vehicle_condition": 0, "sensor_outage": 0, "delay": 1},
        {"weather": 1, "rush_hour": 0, "congestion": 1,
         "vehicle_condition": 0, "sensor_outage": 0, "delay": 1},
        {"weather": 0, "rush_hour": 0, "congestion": 1,
         "vehicle_condition": 0, "sensor_outage": 0, "delay": 0},
    ]
    model.fit(alpha=1)

    assert model.tables["weather"][()] == (2 / 5, 3 / 5)
    assert model.tables["delay"][(1, 0, 0)] == (2 / 5, 3 / 5)
    assert abs(sum(model.tables["delay"][(1, 0, 0)]) - 1) < 1e-12
