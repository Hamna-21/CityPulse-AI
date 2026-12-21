"""Search measured city routes for a genuine Bayesian route change."""
import json
import random
from pathlib import Path

import numpy as np

from config import GRID, GROUP_STAMP, INSTANCE, INSTANCE_ID
from world.grid import TERRAIN_NAMES
from project.api import plan
from project.citypulse import EXT, SEED
from project.task3_risk import DeliveryRisk


def find_route_change(limit=250):
    model = DeliveryRisk(EXT["bn_extra_causes"], SEED)
    model.simulate(2000)
    cache = {}

    def multiplier(a, b):
        evidence = {"weather": 1, "rush_hour": 1,
                    EXT["bn_extra_causes"][0]: int((a[0] + b[0]) % 5 == 0),
                    EXT["bn_extra_causes"][1]: int((a[1] + b[1]) % 7 == 0)}
        key = tuple(sorted(evidence.items()))
        if key not in cache:
            cache[key] = model.exact(evidence, "delay")
        return 1 + EXT["risk_lambda"] * cache[key]

    def path_scores(path):
        base = adjusted = 0.0
        risks = []
        for source, destination in zip(path, path[1:]):
            step = INSTANCE["terrain_cost"][TERRAIN_NAMES[int(GRID[tuple(destination)])]]
            factor = multiplier(tuple(source), tuple(destination))
            base += step
            adjusted += step * factor
            risks.append((factor - 1) / EXT["risk_lambda"])
        return base, adjusted, sum(risks) / len(risks) if risks else 0.0

    candidates = [tuple(INSTANCE["start"]), *[tuple(x) for x in INSTANCE["delivery_stops"]]]
    free = [tuple(map(int, x)) for x in np.argwhere(GRID >= 0)]
    candidates += random.Random(SEED).sample(free, 24)
    attempts = 0
    for source in candidates:
        for destination in candidates:
            if source == destination or attempts >= limit:
                continue
            attempts += 1
            ordinary = plan(source, [destination])
            if not ordinary.found:
                continue
            aware = plan(source, [destination], multiplier=multiplier)
            if aware.found and ordinary.cells != aware.cells:
                normal_base, normal_adjusted, normal_risk = path_scores(ordinary.cells)
                aware_base, aware_adjusted, aware_risk = path_scores(aware.cells)
                result = {"instance_id": INSTANCE_ID, "group_stamp": GROUP_STAMP,
                          "source": source, "destination": destination,
                          "ordinary_path": ordinary.cells, "ordinary_base_cost": normal_base,
                          "ordinary_adjusted_cost": normal_adjusted, "ordinary_mean_delay_risk": normal_risk,
                          "risk_aware_path": aware.cells, "risk_aware_base_cost": aware_base,
                          "risk_adjusted_cost": aware_adjusted,
                          "risk_aware_mean_delay_risk": aware_risk,
                          "risk_probabilities": {str(k): v for k, v in cache.items()},
                          "attempts": attempts, "changed": True}
                return result
    return {"instance_id": INSTANCE_ID, "group_stamp": GROUP_STAMP,
            "changed": False, "attempts": attempts,
            "risk_probabilities": {str(k): v for k, v in cache.items()}}


if __name__ == "__main__":
    result = find_route_change()
    output = Path(__file__).resolve().parents[1] / "results" / "citypulse" / "risk_route_example.json"
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print({k: v for k, v in result.items() if k not in {"ordinary_path", "risk_aware_path", "risk_probabilities"}})
