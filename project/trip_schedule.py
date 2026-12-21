"""Trip-level CSP for sequential depot visits in the official stress day."""
from dataclasses import dataclass
import math
import random
import time


@dataclass(frozen=True)
class Trip:
    parcels: tuple
    location: tuple
    kind: str
    earliest: int
    latest: int


@dataclass(frozen=True)
class TripPlacement:
    vehicle: str
    load_start: int
    arrival: int
    return_tick: int


class TripScheduler:
    """One vehicle load at a time in the bay, with several trips per slot."""

    def __init__(self, parcels, vehicles, depot, cost, horizon_slots, bay_count=1,
                 slot_ticks=120, timeout=8):
        self.parcels = list(parcels)
        self.vehicles = {v["id"]: v for v in vehicles}
        self.depot = tuple(depot)
        self.cost = cost
        self.horizon_slots = horizon_slots
        self.bay_count = bay_count
        self.slot_ticks = slot_ticks
        self.timeout = timeout
        self.trips = self._batch()
        self.attempts = 0
        self.travel = {}
        for trip in self.trips:
            if trip.location not in self.travel:
                self.travel[trip.location] = (cost(self.depot, trip.location),
                                              cost(trip.location, self.depot))

    def _batch(self):
        groups = {}
        for parcel in self.parcels:
            # Keep early and late demand in separate two-slot delivery waves.
            # This prevents late parcels from forcing an early trip to wait.
            groups.setdefault((tuple(parcel.location), parcel.earliest // 2), []).append(parcel)
        trips = []
        capacity = max(v["capacity"] for v in self.vehicles.values())
        for (location, wave), rows in groups.items():
            standard = sorted((p for p in rows if p.kind == "standard"),
                              key=lambda p: (p.latest, p.earliest, p.id))
            for kind in sorted({p.kind for p in rows if p.kind != "standard"}):
                special = sorted((p for p in rows if p.kind == kind),
                                 key=lambda p: (p.latest, p.earliest, p.id))
                while special:
                    first = special.pop(0)
                    batch = [first]
                    lo, hi = first.earliest, first.latest
                    for p in list(special):
                        if len(batch) < capacity and max(lo, p.earliest) <= min(hi, p.latest):
                            batch.append(p)
                            special.remove(p)
                            lo, hi = max(lo, p.earliest), min(hi, p.latest)
                    for p in list(standard):
                        if len(batch) < capacity and max(lo, p.earliest) <= min(hi, p.latest):
                            batch.append(p)
                            standard.remove(p)
                            lo, hi = max(lo, p.earliest), min(hi, p.latest)
                    trips.append(Trip(tuple(batch), location, kind, lo, hi))
            while standard:
                first = standard.pop(0)
                batch = [first]
                lo, hi = first.earliest, first.latest
                for p in list(standard):
                    if len(batch) < capacity and max(lo, p.earliest) <= min(hi, p.latest):
                        batch.append(p)
                        standard.remove(p)
                        lo, hi = max(lo, p.earliest), min(hi, p.latest)
                trips.append(Trip(tuple(batch), location, "standard", lo, hi))
        return sorted(trips, key=lambda t: (t.latest, t.earliest, t.location, t.kind))

    def _placement(self, trip, vid, start):
        outbound, inbound = self.travel[trip.location]
        if not math.isfinite(outbound) or not math.isfinite(inbound):
            return None
        arrival = max(start + len(trip.parcels) + math.ceil(outbound),
                      trip.earliest * self.slot_ticks)
        return TripPlacement(vid, start, arrival, arrival + math.ceil(inbound))

    def _conflicts(self, trip, placement, assigned):
        if placement is None:
            return 1
        vehicle = self.vehicles[placement.vehicle]
        score = 0
        score += int(trip.kind not in vehicle["capabilities"])
        score += int(sum(p.demand for p in trip.parcels) > vehicle["capacity"])
        score += int(placement.arrival // self.slot_ticks > trip.latest)
        score += int(placement.load_start < 0)
        for other, placed in assigned.items():
            bay_overlap = (placement.load_start < placed.load_start + len(other.parcels)
                           and placed.load_start < placement.load_start + len(trip.parcels))
            if bay_overlap:
                simultaneous = 1 + sum(
                    existing.load_start < min(placement.load_start + len(trip.parcels),
                                              placed.load_start + len(other.parcels))
                    and existing.load_start + len(t.parcels) >
                    max(placement.load_start, placed.load_start)
                    for t, existing in assigned.items() if t is not other)
                score += int(simultaneous >= self.bay_count)
            if (placement.vehicle == placed.vehicle
                    and placement.load_start < placed.return_tick
                    and placed.load_start < placement.return_tick):
                score += 1
        return score

    def _options(self, trip, assigned, rng=None):
        outbound, _ = self.travel[trip.location]
        if not math.isfinite(outbound):
            return []
        earliest = max(0, trip.earliest * self.slot_ticks - len(trip.parcels) - math.ceil(outbound))
        latest = min(self.horizon_slots * self.slot_ticks - 1,
                     (trip.latest + 1) * self.slot_ticks - 1 - len(trip.parcels) - math.ceil(outbound))
        eligible = [vid for vid, v in self.vehicles.items()
                    if trip.kind in v["capabilities"] and sum(p.demand for p in trip.parcels) <= v["capacity"]]
        if rng:
            rng.shuffle(eligible)
        options = []
        for vid in eligible:
            for start in range(earliest, max(earliest, latest) + 1):
                self.attempts += 1
                placement = self._placement(trip, vid, start)
                if self._conflicts(trip, placement, assigned) == 0:
                    options.append(placement)
                    break
        return sorted(options, key=lambda x: (x.return_tick, x.load_start))

    def solve(self, seed=370, restarts=20):
        """Constraint-aware constructive starts used by both search methods."""
        started = time.monotonic()
        rng = random.Random(seed)
        best = {}
        for restart in range(restarts):
            if time.monotonic() - started > self.timeout:
                break
            ordered = list(self.trips)
            if restart:
                rng.shuffle(ordered)
                ordered.sort(key=lambda t: t.latest)
            assigned = {}
            for trip in ordered:
                options = self._options(trip, assigned, rng)
                if options:
                    assigned[trip] = options[0] if restart == 0 else rng.choice(options)
            if len(assigned) > len(best):
                best = assigned
            if len(assigned) == len(self.trips) and self.validate(assigned)[0]:
                return assigned, {"valid": True, "iterations": restart + 1,
                                  "restarts": restart, "attempts": self.attempts,
                                  "termination": "solved"}
        return best, {"valid": False, "iterations": restarts, "restarts": restarts,
                      "attempts": self.attempts, "termination": "timeout_or_no_solution"}

    def backtracking(self):
        started = time.monotonic()
        assigned = {}
        nodes = 0

        def search(index):
            nonlocal nodes
            if index == len(self.trips):
                return dict(assigned)
            if time.monotonic() - started > self.timeout:
                return None
            trip = self.trips[index]
            for placement in self._options(trip, assigned):
                nodes += 1
                assigned[trip] = placement
                result = search(index + 1)
                if result is not None:
                    return result
                del assigned[trip]
            return None

        found = search(0)
        valid, errors = self.validate(found)
        return found, {"valid": valid, "attempts": self.attempts,
                       "nodes": nodes, "termination": "solved" if valid else
                       ("timeout" if time.monotonic() - started > self.timeout else "infeasible"),
                       "violations": errors}

    def min_conflicts(self, seed=370, steps=350, restarts=3):
        """Repair a complete trip assignment by minimizing conflicting constraints."""
        rng = random.Random(seed)
        started = time.monotonic()
        best = None
        best_violations = None
        for restart in range(restarts):
            assigned = {}
            for trip in self.trips:
                outbound, _ = self.travel[trip.location]
                eligible = [vid for vid, v in self.vehicles.items()
                            if trip.kind in v["capabilities"]]
                if not eligible or not math.isfinite(outbound):
                    return None, {"valid": False, "termination": "no_domain",
                                  "iterations": 0, "restarts": restart, "attempts": self.attempts}
                start = max(0, trip.earliest * self.slot_ticks -
                            len(trip.parcels) - math.ceil(outbound))
                assigned[trip] = self._placement(trip, rng.choice(eligible), start)
            for iteration in range(steps):
                conflicts = {trip: self._conflicts(trip, placed,
                             {other: value for other, value in assigned.items() if other is not trip})
                             for trip, placed in assigned.items()}
                if not any(conflicts.values()):
                    valid, errors = self.validate(assigned)
                    if valid:
                        return assigned, {"valid": True, "termination": "solved",
                                          "iterations": restart * steps + iteration,
                                          "restarts": restart, "attempts": self.attempts,
                                          "violations": []}
                score = sum(conflicts.values())
                if best_violations is None or score < best_violations:
                    best, best_violations = dict(assigned), score
                worst = max(conflicts.values())
                selected = rng.choice([t for t, value in conflicts.items() if value == worst])
                outbound, _ = self.travel[selected.location]
                earliest = max(0, selected.earliest * self.slot_ticks -
                               len(selected.parcels) - math.ceil(outbound))
                latest = ((selected.latest + 1) * self.slot_ticks - 1 -
                          len(selected.parcels) - math.ceil(outbound))
                others = {t: value for t, value in assigned.items() if t is not selected}
                candidates = []
                for vid, vehicle in self.vehicles.items():
                    if selected.kind not in vehicle["capabilities"]:
                        continue
                    for start in range(earliest, latest + 1, 4):
                        self.attempts += 1
                        placed = self._placement(selected, vid, start)
                        candidates.append((self._conflicts(selected, placed, others),
                                           placed.return_tick, placed))
                if candidates:
                    minimum = min(item[0] for item in candidates)
                    ties = [item for item in candidates if item[0] == minimum]
                    assigned[selected] = rng.choice(ties)[2]
                if time.monotonic() - started > self.timeout:
                    break
        valid, errors = self.validate(best)
        return best, {"valid": valid, "termination": "timeout_or_no_solution",
                      "iterations": steps * restarts, "restarts": restarts,
                      "attempts": self.attempts, "violations": errors}

    def validate(self, schedule):
        """Independent full replay of parcel, road, vehicle and bay constraints."""
        errors = []
        if schedule is None:
            return False, ["no_schedule"]
        if set(schedule) != set(self.trips):
            errors.append("missing_or_extra_trips")
        seen = [p.id for trip in schedule for p in trip.parcels]
        if len(seen) != len(set(seen)) or set(seen) != {p.id for p in self.parcels}:
            errors.append("parcel_coverage")
        for trip, placed in schedule.items():
            vehicle = self.vehicles.get(placed.vehicle)
            if vehicle is None or trip.kind not in vehicle["capabilities"]:
                errors.append(f"capability:{trip.parcels[0].id}")
                continue
            if sum(p.demand for p in trip.parcels) > vehicle["capacity"]:
                errors.append(f"capacity:{placed.vehicle}")
            outbound = self.cost(self.depot, trip.location)
            inbound = self.cost(trip.location, self.depot)
            if not math.isfinite(outbound) or not math.isfinite(inbound):
                errors.append(f"one_way_unreachable:{trip.parcels[0].id}")
            elif (placed.arrival < placed.load_start + len(trip.parcels) + math.ceil(outbound)
                  or placed.return_tick < placed.arrival + math.ceil(inbound)):
                errors.append(f"travel_time:{trip.parcels[0].id}")
            for parcel in trip.parcels:
                if not parcel.earliest <= placed.arrival // self.slot_ticks <= parcel.latest:
                    errors.append(f"time_window:{parcel.id}")
        for tick in range(self.horizon_slots * self.slot_ticks):
            bay_users = sum(p.load_start <= tick < p.load_start + len(t.parcels)
                            for t, p in schedule.items())
            if bay_users > self.bay_count:
                errors.append(f"depot_capacity:{tick}")
                break
        for vid in self.vehicles:
            intervals = sorted((p.load_start, p.return_tick) for p in schedule.values()
                               if p.vehicle == vid)
            if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
                errors.append(f"vehicle_overlap:{vid}")
        return not errors, errors
