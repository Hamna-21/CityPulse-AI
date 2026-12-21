"""Task 2 scheduling primitives, using project constraints and OEL costs."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Parcel:
    id: str
    location: tuple
    kind: str
    demand: int
    earliest: int
    latest: int


class FleetCSP:
    """MRV backtracking with forward checking and an independent validator."""
    def __init__(self, parcels, vehicles, slots, capacity, cost, slot_cost=10,
                 depot_limit=1, timeout=20):
        self.parcels, self.vehicles, self.slots = list(parcels), list(vehicles), list(slots)
        self.capacity, self.cost, self.slot_cost = capacity, cost, slot_cost
        self.depot_limit, self.timeout = depot_limit, timeout
        self.attempts = 0

    def _compatible(self, p, value, assigned):
        vehicle, slot = value
        if not p.earliest <= slot <= p.latest or p.kind not in vehicle["capabilities"]:
            return False
        same_slot = [(q, v) for q, v in assigned.items()
                     if v[0]["id"] == vehicle["id"] and v[1] == slot]
        if sum(q.demand for q, _ in same_slot) + p.demand > min(self.capacity, vehicle["capacity"]):
            return False
        using_depot = {v[0]["id"] for v in assigned.values() if v[1] == slot}
        using_depot.add(vehicle["id"])
        if len(using_depot) > self.depot_limit:
            return False
        same = [(q, v) for q, v in assigned.items() if v[0]["id"] == vehicle["id"]]
        for q, (v, t) in same:
            if t < slot and (not math.isfinite(self.cost(q.location, p.location)) or
                             (slot - t) * self.slot_cost < self.cost(q.location, p.location)):
                return False
            if t > slot and (not math.isfinite(self.cost(p.location, q.location)) or
                             (t - slot) * self.slot_cost < self.cost(p.location, q.location)):
                return False
        return True

    def solve(self):
        import time
        total_demand = sum(p.demand for p in self.parcels)
        max_slot_load = self.depot_limit * min(self.capacity, max(v["capacity"] for v in self.vehicles))
        capacity_bound = len(self.slots) * max_slot_load
        if total_demand > capacity_bound:
            return None, {"attempts": 0, "valid": False, "termination": "infeasible_under_current_model",
                          "reason": "one_load_per_vehicle_slot_bound", "demand": total_demand,
                          "capacity_bound": capacity_bound}
        started = time.monotonic()
        timed_out = False
        domains = {p: [(v, s) for v in self.vehicles for s in self.slots
                       if p.earliest <= s <= p.latest and p.kind in v["capabilities"]]
                   for p in self.parcels}
        assigned = {}
        def search(todo, dom):
            nonlocal timed_out
            if not todo:
                return dict(assigned)
            if time.monotonic() - started > self.timeout:
                timed_out = True
                return None
            p = min(todo, key=lambda x: (len([xv for xv in dom[x] if self._compatible(x, xv, assigned)]), x.id))
            for val in dom[p]:
                self.attempts += 1
                if not self._compatible(p, val, assigned):
                    continue
                assigned[p] = val
                rest = [q for q in todo if q is not p]
                narrowed = {q: [x for x in dom[q] if self._compatible(q, x, assigned)] for q in rest}
                if all(narrowed.values()):
                    result = search(rest, narrowed)
                    if result is not None:
                        return result
                del assigned[p]
            return None
        result = search(self.parcels, domains)
        return result, {"attempts": self.attempts, "valid": result is not None,
                        "termination": "solved" if result is not None else ("timeout" if timed_out else "infeasible")}

    def validate(self, assignments, allow_partial=False):
        if assignments is None:
            return False, ["no_complete_assignment"]
        parcel_set = set(self.parcels)
        errors = []
        missing = parcel_set - set(assignments)
        extra = set(assignments) - parcel_set
        if not allow_partial:
            errors.extend(f"unassigned:{p.id}" for p in sorted(missing, key=lambda x: x.id))
        errors.extend(f"unknown_parcel:{p.id}" for p in sorted(extra, key=lambda x: x.id))
        by_vehicle_slot = {}
        by_slot = {}
        by_vehicle = {}
        valid_ids = {v["id"]: v for v in self.vehicles}
        for p, value in assignments.items():
            if p not in parcel_set:
                continue
            if not isinstance(value, tuple) or len(value) != 2:
                errors.append(f"invalid_assignment:{p.id}")
                continue
            vehicle, slot = value
            if not isinstance(vehicle, dict) or vehicle.get("id") not in valid_ids or slot not in self.slots:
                errors.append(f"invalid_domain:{p.id}")
                continue
            vid = vehicle["id"]
            if not p.earliest <= slot <= p.latest:
                errors.append(f"time_window:{p.id}")
            if p.kind not in valid_ids[vid]["capabilities"]:
                errors.append(f"vehicle_capability:{p.id}")
            by_vehicle_slot.setdefault((vid, slot), []).append(p)
            by_slot.setdefault(slot, set()).add(vid)
            by_vehicle.setdefault(vid, []).append((p, slot))
        for (vid, slot), load in by_vehicle_slot.items():
            if sum(p.demand for p in load) > min(self.capacity, valid_ids[vid]["capacity"]):
                errors.append(f"vehicle_capacity:{vid}:{slot}")
        for slot, depot_users in by_slot.items():
            if len(depot_users) > self.depot_limit:
                errors.append(f"depot_capacity:{slot}")
        for vid, tasks in by_vehicle.items():
            for i, (a, a_slot) in enumerate(tasks):
                for b, b_slot in tasks[i + 1:]:
                    if a_slot == b_slot:
                        continue
                    earlier, later = ((a, b) if a_slot < b_slot else (b, a))
                    gap = abs(b_slot - a_slot) * self.slot_cost
                    directed_cost = self.cost(earlier.location, later.location)
                    if not math.isfinite(directed_cost):
                        errors.append(f"one_way_unreachable:{vid}:{earlier.id}:{later.id}")
                    elif directed_cost > gap:
                        errors.append(f"directed_travel:{vid}:{earlier.id}:{later.id}")
        return not errors, errors

    def best_partial(self, restarts=8, seed=370):
        """Greedy feasible subset; never labels it a complete schedule."""
        import random
        rng = random.Random(seed)
        domains = {p: [(v, s) for v in self.vehicles for s in self.slots
                       if p.earliest <= s <= p.latest and p.kind in v["capabilities"]]
                   for p in self.parcels}
        best = {}
        for _ in range(restarts):
            order = list(self.parcels)
            rng.shuffle(order)
            order.sort(key=lambda p: len(domains[p]))
            chosen = {}
            for parcel in order:
                options = list(domains[parcel])
                rng.shuffle(options)
                for value in options:
                    if self._compatible(parcel, value, chosen):
                        chosen[parcel] = value
                        break
            if len(chosen) > len(best):
                best = chosen
        valid, errors = self.validate(best, allow_partial=True)
        return best, {"assigned": len(best), "unassigned": len(self.parcels) - len(best),
                      "partial_valid": valid, "partial_errors": errors}

    def min_conflicts(self, steps=2000, restarts=4, seed=370):
        """Complete-assignment local search for the supplied stress-test parcels."""
        import random
        rng = random.Random(seed)
        for restart in range(restarts):
            assignment = {}
            for p in self.parcels:
                choices = [(v, s) for v in self.vehicles for s in self.slots
                           if p.earliest <= s <= p.latest and p.kind in v["capabilities"]]
                if not choices:
                    continue
                assignment[p] = rng.choice(choices)
            for step in range(steps):
                valid, errors = self.validate(assignment)
                if valid:
                    return assignment, {"valid": True, "iterations": restart * steps + step,
                                        "restarts": restart, "unassigned": 0}
                unassigned = [p for p in self.parcels if p not in assignment]
                if unassigned:
                    p = rng.choice(unassigned)
                    choices = [(v, s) for v in self.vehicles for s in self.slots
                               if p.earliest <= s <= p.latest and p.kind in v["capabilities"]]
                    if choices:
                        assignment[p] = rng.choice(choices)
                    continue
                conflict_ids = {part for error in errors for part in error.split(":")[1:]
                                if part.startswith("P")}
                for error in errors:
                    parts = error.split(":")
                    if parts[0] == "vehicle_capacity":
                        conflict_ids.update(q.id for q, (v, s) in assignment.items()
                                            if v["id"] == parts[1] and s == int(parts[2]))
                    elif parts[0] == "depot_capacity":
                        conflict_ids.update(q.id for q, (_, s) in assignment.items()
                                            if s == int(parts[1]))
                conflicted = [q for q in self.parcels if q.id in conflict_ids]
                p = rng.choice(conflicted or self.parcels)
                candidates = [(v, s) for v in self.vehicles for s in self.slots
                              if p.earliest <= s <= p.latest and p.kind in v["capabilities"]]
                best = []
                score = None
                for value in candidates:
                    trial = dict(assignment)
                    trial[p] = value
                    # Score this variable's constraints only, avoiding a whole CSP
                    # validation for every candidate value.
                    others = {q: val for q, val in trial.items() if q is not p}
                    cost = int(not self._compatible(p, value, others))
                    if score is None or cost < score:
                        score, best = cost, [value]
                    elif cost == score:
                        best.append(value)
                if best:
                    assignment[p] = rng.choice(best)
        valid, errors = self.validate(assignment)
        return assignment, {"valid": valid, "iterations": steps * restarts,
                            "restarts": restarts, "unassigned": sum(p not in assignment for p in self.parcels),
                            "violations": errors}


def make_parcels(count, stops, classes, horizon, width, seed=370):
    """Create reproducible request records from the generated instance bounds."""
    import random
    rng = random.Random(seed)
    parcels = []
    choices = ["standard", *classes]
    for i in range(count):
        stop_index = i % len(stops)
        # The official OEL one-way corridors connect stops in generated order.
        # Assign time windows in that same order so a feasible daily plan exists.
        band = max(1, horizon // len(stops))
        base = stop_index * band
        lo = min(horizon - 1, base + rng.randrange(max(1, min(width, band))))
        parcels.append(Parcel(f"P{i + 1:04d}", tuple(stops[i % len(stops)]),
                              rng.choices(choices, weights=[.72] + [.28 / len(classes)] * len(classes))[0],
                              1, lo, min(horizon - 1, lo + width - 1)))
    return parcels
