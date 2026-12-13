"""CS-370 OEL instance generator. Usage: python oel_instance.py CMS_ID_1 CMS_ID_2 CMS_ID_3

Every plot, table, log and UI screen must print stamp(MEMBERS): the full name and CMS ID of each member."""
import hashlib, json, sys
import numpy as np
from collections import deque

ADVERSARIES = ["chaser", "blocker", "interceptor"]
TWISTS = ["fuel_limit_with_charging_stations", "one_way_streets", "rush_hour_time_varying_costs",
          "fog_partial_observability", "toll_gates_budget", "teleport_tunnels",
          "wind_drift", "rival_steals_parcels"]
TERRAINS = ["road", "grass", "mud", "ford"]

SPECIAL_CLASSES = ["fragile", "cold_chain", "hazmat"]
BN_EXTRA_CAUSES = ["roadworks", "driver_fatigue", "vehicle_condition", "sensor_outage", "public_event"]
DISRUPTIONS = ["road_closure", "vehicle_breakdown", "rush_parcel", "depot_outage", "rival_swarm"]

def reachable(grid, start, targets):
    n = len(grid); seen = {start}; q = deque([start])
    while q:
        r, c = q.popleft()
        for dr, dc in ((1,0),(-1,0),(0,1),(0,-1)):
            nr, nc = r+dr, c+dc
            if 0 <= nr < n and 0 <= nc < n and grid[nr][nc] >= 0 and (nr, nc) not in seen:
                seen.add((nr, nc)); q.append((nr, nc))
    return all(t in seen for t in targets)

def stamp(members):
    """members = [('Full Name', 'CMS ID'), ...] -> one line to print on every output."""
    return " | ".join(f"{name} ({cms})" for name, cms in members)

def make_instance(cms_ids):
    key = "|".join(sorted(r.strip().upper() for r in cms_ids))
    h = hashlib.sha256(key.encode()).hexdigest()
    rng = np.random.default_rng(int(h[:16], 16))
    n = int(rng.integers(20, 41))
    costs = sorted(int(x) for x in rng.choice(np.arange(1, 10), 4, replace=False))
    density = float(rng.uniform(0.15, 0.30))
    while True:
        grid = rng.choice(4, size=(n, n), p=[0.4, 0.3, 0.2, 0.1])
        grid[rng.random((n, n)) < density] = -1          # -1 = blocked
        free = np.argwhere(grid >= 0)
        pick = free[rng.choice(len(free), 1 + int(rng.integers(3, 7)), replace=False)]
        start, stops = tuple(map(int, pick[0])), [tuple(map(int, p)) for p in pick[1:]]
        if reachable(grid.tolist(), start, stops):
            break
    return {"instance_id": h[:8], "grid_size": n, "terrain_cost": dict(zip(TERRAINS, costs)),
            "obstacle_density": round(density, 3), "start": start, "delivery_stops": stops,
            "adversary": str(rng.choice(ADVERSARIES)), "slip_probability": round(float(rng.uniform(0.10, 0.30)), 2),
            "adversary_search_depth": int(rng.integers(3, 7)),
            "twists": [str(t) for t in rng.choice(TWISTS, 2, replace=False)]}, grid

def make_project_extension(cms_ids):
    """Deterministic semester-project settings derived from all four CMS IDs.

    The repository's original OEL generator exposes only ``make_instance``;
    this extension is kept here so CityPulse can report that mismatch clearly
    while still deriving project settings from the same CMS identity.
    """
    key = "|".join(sorted(x.strip().upper() for x in cms_ids))
    h = hashlib.sha256((key + "|CITYPULSE_PROJECT").encode()).hexdigest()
    rng = np.random.default_rng(int(h[:16],16)); fleet=int(rng.integers(3,6)); horizon=int(rng.choice([8,10,12]))
    classes=[str(x) for x in rng.choice(SPECIAL_CLASSES,2,replace=False)]
    capabilities=[]
    for i in range(fleet): capabilities.append(["standard"]+[c for c in classes if rng.random()<.65])
    for i,c in enumerate(classes):
        if not any(c in v for v in capabilities): capabilities[i%fleet].append(c)
    return {"fleet_size":fleet,"vehicle_capacity":int(rng.integers(4,9)),"vehicle_capabilities":capabilities,
            "special_parcel_classes":classes,"parcels_per_day":int(rng.integers(30,61)),
            "stress_test_parcels":int(rng.integers(100,151)),"horizon_slots":horizon,
            "time_window_width_slots":int(rng.integers(2,5)),"charging_bays":int(rng.integers(1,3)),
            "bn_extra_causes":[str(x) for x in rng.choice(BN_EXTRA_CAUSES,2,replace=False)],
            "risk_lambda":round(float(rng.uniform(.5,2.0)),2),
            "disruptions":[{"slot":int(x),"type":str(k),"target":int(rng.integers(1,5))} for x,k in zip(sorted(rng.choice(np.arange(2,horizon-1),3,replace=False)),rng.choice(DISRUPTIONS,3,replace=False))]}

if __name__ == "__main__":
    inst, grid = make_instance(sys.argv[1:])
    np.save(f"grid_{inst['instance_id']}.npy", grid)
    print(json.dumps(inst, indent=2))
