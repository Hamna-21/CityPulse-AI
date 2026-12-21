"""Company movement simulation using the official OEL city and instance settings."""
from dataclasses import dataclass, field
import random
import numpy as np

from config import GRID, INSTANCE, INSTANCE_ID
from part_a.environment import make_edges
from project.api import plan
from world.grid import TERRAIN_NAMES
from world.transitions import apply_slip, legal_neighbors, is_legal_move


@dataclass
class Vehicle:
    id: str
    position: tuple
    capacity: int
    load: list = field(default_factory=list)
    path: list = field(default_factory=list)
    available: bool = True


class CompanyDay:
    """Execute scheduled loads with explicit parcel states and movement events."""
    def __init__(self, extension, parcels, assignment, seed=0, risk_multiplier=None):
        self.ext = extension
        self.parcels = {p.id: p for p in parcels}
        self.status = {p.id: "pending" for p in parcels}
        self.assignment = {pid: (vid, slot) for pid, vid, slot, *_ in assignment}
        self.depot = tuple(INSTANCE["start"])
        self.vehicles = {f"V{i+1}": Vehicle(f"V{i+1}", self.depot, extension["vehicle_capacity"])
                         for i in range(extension["fleet_size"])}
        self.edges = make_edges(GRID, INSTANCE_ID, self.depot,
                                [tuple(s) for s in INSTANCE["delivery_stops"]])
        self.rng = random.Random(seed)
        self.risk_multiplier = risk_multiplier
        self.events = []
        self.clock = 0
        self.cost = 0.0
        self.slips = 0
        self.replans = 0
        self.interceptions = 0
        self.depot_closed_until = -1
        self.swarm_until = -1
        free = [tuple(map(int, cell)) for cell in np.argwhere(GRID >= 0)]
        farthest = max(abs(cell[0] - self.depot[0]) + abs(cell[1] - self.depot[1])
                       for cell in free)
        self.rival = min(cell for cell in free
                         if abs(cell[0] - self.depot[0]) + abs(cell[1] - self.depot[1]) == farthest)
        self.arrivals = {}
        self.triggered = set()
        self.return_blocked = set()
        self.contacting = set()
        self.adversarial_searches = 0
        self.adversarial_nodes = 0
        self.vehicle_searches = 0
        self.vehicle_search_nodes = 0

    def _record(self, kind, **details):
        self.events.append({"tick": self.clock, "slot": self.clock // 120,
                            "kind": kind, **details})

    def _load(self, vehicle, slot):
        if vehicle.position != self.depot or slot < self.depot_closed_until:
            return
        available = [pid for pid, (vid, scheduled) in self.assignment.items()
                     if vid == vehicle.id and scheduled <= slot and self.status.get(pid) == "pending"]
        for pid in available[:max(0, vehicle.capacity - len(vehicle.load))]:
            vehicle.load.append(pid)
            self.status[pid] = "aboard"
            self._record("pickup", parcel=pid, vehicle=vehicle.id,
                         position=vehicle.position, load=len(vehicle.load))

    def _disrupt(self, slot):
        for index, event in enumerate(self.ext["disruptions"]):
            if index in self.triggered or slot != event["slot"]:
                continue
            self.triggered.add(index)
            kind, target = event["type"], event["target"]
            before = {"pending": sum(s == "pending" for s in self.status.values()),
                      "aboard": sum(s == "aboard" for s in self.status.values())}
            affected_vehicles = []
            affected_parcels = []
            if kind == "depot_outage":
                self.depot_closed_until = slot + int(target)
                affected_vehicles = [v.id for v in self.vehicles.values() if v.position == self.depot]
                affected_parcels = [pid for pid, (vid, scheduled) in self.assignment.items()
                                    if slot <= scheduled < self.depot_closed_until and self.status.get(pid) == "pending"]
            elif kind == "rival_swarm":
                self.swarm_until = slot + 1
                self.swarm_moves = int(target)
                affected_vehicles = [v.id for v in self.vehicles.values() if v.load]
                affected_parcels = [pid for v in self.vehicles.values() for pid in v.load]
            elif kind == "rush_parcel":
                from project.task2_csp import Parcel
                for i in range(int(target)):
                    pid = f"R{slot:02d}{i+1:02d}"
                    stop = tuple(INSTANCE["delivery_stops"][i % len(INSTANCE["delivery_stops"])])
                    self.parcels[pid] = Parcel(pid, stop, "standard", 1, slot,
                                               min(self.ext["horizon_slots"] - 1, slot + 1))
                    self.status[pid] = "pending"
                    affected_parcels.append(pid)
            recovery = self._reschedule_pending(slot)
            self._record("disruption", event=kind, target=target, before=before,
                         affected_vehicles=affected_vehicles,
                         affected_parcels=affected_parcels,
                         recovery=recovery,
                         after={"pending": sum(s == "pending" for s in self.status.values()),
                                "aboard": sum(s == "aboard" for s in self.status.values())})

    def _reschedule_pending(self, slot):
        from project.task2_csp import FleetCSP
        from project.api import cost
        from dataclasses import replace
        pending = [p for p in self.parcels.values() if self.status[p.id] == "pending"]
        feasible = [replace(p, earliest=max(p.earliest, slot)) for p in pending if p.latest >= slot]
        if not feasible:
            outcome = {"valid": False, "reason": "no_remaining_feasible_parcels",
                       "expired": [p.id for p in pending]}
            self._record("reschedule", **outcome)
            return outcome
        fleet = [{"id": v.id, "capacity": v.capacity, "capabilities": ["standard"]}
                 for v in self.vehicles.values() if v.available]
        if not fleet:
            outcome = {"valid": False, "reason": "no_available_vehicle"}
            self._record("reschedule", **outcome)
            return outcome
        fleet = [{"id": v["id"], "capacity": v["capacity"],
                  "capabilities": ["standard", *self.ext["vehicle_capabilities"][int(v["id"][1:]) - 1]]}
                 for v in fleet]
        slots = [s for s in range(slot, self.ext["horizon_slots"])
                 if s >= self.depot_closed_until]
        solver = FleetCSP(feasible, fleet, slots,
                          self.ext["vehicle_capacity"], cost, slot_cost=120,
                          depot_limit=self.ext["charging_bays"], timeout=0.5)
        result, info = solver.solve()
        valid, errors = solver.validate(result)
        expired = [p.id for p in pending if p.latest < slot]
        if valid and not expired:
            self.assignment.update({p.id: (v["id"], t) for p, (v, t) in result.items()})
        outcome = {"valid": bool(valid and not expired), "reason": info["termination"],
                   "errors": errors[:5], "expired": expired,
                   "reassigned": len(result) if valid and not expired else 0}
        self._record("reschedule", **outcome)
        return outcome

    def _rival_turn(self, slot):
        moves = self.swarm_moves if slot < self.swarm_until else 1
        for _ in range(moves):
            targets = [v for v in self.vehicles.values() if v.available and (v.load or v.path)]
            if not targets:
                self.contacting.clear()
                return
            target = min(targets, key=lambda v: abs(v.position[0]-self.rival[0]) + abs(v.position[1]-self.rival[1]))
            neighbors = legal_neighbors(GRID, self.rival, self.edges)
            if not neighbors:
                return
            rival_before = self.rival
            chosen = None
            distance = abs(target.position[0]-self.rival[0]) + abs(target.position[1]-self.rival[1])
            if distance <= 6 and self.clock % 20 == 0:
                from part_c.game import ReducedDeliveryGame, rival_alpha_beta
                centres = (target.position, self.rival)
                cells = {(r, c) for centre in centres
                         for r in range(max(0, centre[0]-4), min(GRID.shape[0], centre[0]+5))
                         for c in range(max(0, centre[1]-4), min(GRID.shape[1], centre[1]+5))
                         if GRID[r, c] >= 0}
                cells.add(target.position)
                cells.add(self.rival)
                directed = {(a, b) for a, b in self.edges if a in cells and b in cells}
                goal = (self.parcels[target.load[0]].location if target.load
                        else target.position)
                cells.add(tuple(goal))
                game = ReducedDeliveryGame(cells, target.position, self.rival, [goal],
                                           horizon=12, allowed_edges=directed,
                                           rival_type=INSTANCE["adversary"])
                decision = rival_alpha_beta(game, game.start_state,
                                            depth=INSTANCE["adversary_search_depth"])
                chosen = dict(game.legal_moves(self.rival)).get(decision.move)
                self.adversarial_searches += 1
                self.adversarial_nodes += decision.stats.nodes
                self._record("rival_search", algorithm="Alpha-Beta",
                             depth=INSTANCE["adversary_search_depth"],
                             nodes=decision.stats.nodes, move=decision.move,
                             target_vehicle=target.id)
            self.rival = (chosen if chosen is not None else
                          min(neighbors, key=lambda c: (abs(c[0]-target.position[0]) +
                                                      abs(c[1]-target.position[1]), c)))
            self._record("rival_move", source=rival_before, position=self.rival,
                         target_vehicle=target.id)
            current_contacts = {v.id for v in targets if v.position == self.rival}
            if target.id in current_contacts and target.id not in self.contacting:
                self.interceptions += 1
                self._record("interception", vehicle=target.id, position=self.rival)
                target.path.clear()
            self.contacting = current_contacts

    def _vehicle_adversarial_move(self, vehicle, target_id, intended):
        distance = abs(vehicle.position[0] - self.rival[0]) + abs(vehicle.position[1] - self.rival[1])
        if distance > 6 or self.clock % 20:
            return intended
        from part_c.game import ReducedDeliveryGame, alpha_beta
        cells = {(r, c) for center in (vehicle.position, self.rival)
                 for r in range(max(0, center[0] - 4), min(GRID.shape[0], center[0] + 5))
                 for c in range(max(0, center[1] - 4), min(GRID.shape[1], center[1] + 5))
                 if GRID[r, c] >= 0}
        cells.update((vehicle.position, self.rival))
        goal = tuple(self.parcels[target_id].location)
        cells.add(goal)
        directed = {(a, b) for a, b in self.edges if a in cells and b in cells}
        game = ReducedDeliveryGame(cells, vehicle.position, self.rival, [goal],
                                   horizon=12, allowed_edges=directed,
                                   rival_type=INSTANCE["adversary"])
        decision = alpha_beta(game, game.start_state,
                              depth=INSTANCE["adversary_search_depth"])
        proposed = dict(game.legal_moves(vehicle.position)).get(decision.move)
        accepted = (proposed is not None and proposed != vehicle.position and
                    is_legal_move(GRID, vehicle.position, proposed, self.edges))
        self.vehicle_searches += 1
        self.vehicle_search_nodes += decision.stats.nodes
        self._record("vehicle_search", algorithm="Alpha-Beta",
                     depth=INSTANCE["adversary_search_depth"],
                     vehicle=vehicle.id, target=target_id,
                     proposed=proposed, chosen=proposed if accepted else intended,
                     nodes=decision.stats.nodes)
        if accepted and proposed != intended:
            vehicle.path.clear()
            self.replans += 1
            return proposed
        return intended

    def step(self):
        slot = self.clock // 120
        if slot >= self.ext["horizon_slots"]:
            return False
        self._disrupt(slot)
        for vehicle in self.vehicles.values():
            if not vehicle.available:
                continue
            self._load(vehicle, slot)
            if not vehicle.load:
                if vehicle.position != self.depot and vehicle.id not in self.return_blocked:
                    future = [pid for pid, (vid, scheduled) in self.assignment.items()
                              if vid == vehicle.id and self.status.get(pid) == "pending"
                              and scheduled >= slot]
                    if future:
                        route = plan(vehicle.position, [self.depot])
                        self._record("route_plan", algorithm="A*", vehicle=vehicle.id,
                                     source=vehicle.position, destination=self.depot,
                                     purpose="return to depot", found=route.found,
                                     cost=route.cost, cells=len(route.cells),
                                     risk_adjusted=self.risk_multiplier is not None)
                        if route.found and len(route.cells) > 1:
                            vehicle.path = list(route.cells[1:])
                            self.replans += 1
                        else:
                            self.return_blocked.add(vehicle.id)
                            self._record("depot_return_unreachable", vehicle=vehicle.id,
                                         position=vehicle.position, pending=len(future))
                if vehicle.path:
                    source = vehicle.position
                    intended = tuple(vehicle.path.pop(0))
                    outcome = apply_slip(GRID, source, intended,
                                         INSTANCE["slip_probability"], self.rng, self.edges)
                    vehicle.position = tuple(outcome.actual)
                    self.cost += INSTANCE["terrain_cost"][TERRAIN_NAMES[int(GRID[vehicle.position])]]
                    if outcome.slipped:
                        self.slips += 1
                        vehicle.path.clear()
                    self._record("movement", vehicle=vehicle.id, source=source,
                                 position=vehicle.position)
                continue
            target_id = min(vehicle.load, key=lambda pid: (self.parcels[pid].latest, pid))
            destination = self.parcels[target_id].location
            if vehicle.position == destination:
                vehicle.load.remove(target_id)
                self.status[target_id] = "delivered"
                self.arrivals[target_id] = slot
                self._record("delivery", parcel=target_id, vehicle=vehicle.id,
                             position=vehicle.position,
                             on_time=slot <= self.parcels[target_id].latest)
                vehicle.path.clear()
                continue
            if not vehicle.path or vehicle.path[-1] != destination:
                route = plan(vehicle.position, [destination], multiplier=self.risk_multiplier)
                self._record("route_plan", algorithm="A*", vehicle=vehicle.id,
                             source=vehicle.position, destination=destination,
                             purpose=f"deliver {target_id}", found=route.found,
                             cost=route.cost, cells=len(route.cells),
                             risk_adjusted=self.risk_multiplier is not None)
                if not route.found or len(route.cells) < 2:
                    self._record("route_unreachable", vehicle=vehicle.id, parcel=target_id)
                    continue
                vehicle.path = list(route.cells[1:])
                self.replans += 1
            intended = tuple(vehicle.path.pop(0))
            intended = self._vehicle_adversarial_move(vehicle, target_id, intended)
            outcome = apply_slip(GRID, vehicle.position, intended,
                                 INSTANCE["slip_probability"], self.rng, self.edges)
            source = vehicle.position
            vehicle.position = tuple(outcome.actual)
            self.cost += INSTANCE["terrain_cost"][TERRAIN_NAMES[int(GRID[vehicle.position])]]
            if outcome.slipped:
                self.slips += 1
                vehicle.path.clear()
                self._record("slip", vehicle=vehicle.id, actual=vehicle.position)
            self._record("movement", vehicle=vehicle.id, source=source,
                         position=vehicle.position)
        self._rival_turn(slot)
        self.clock += 1
        return True

    def run(self):
        while self.step():
            pass
        delivered = sum(s == "delivered" for s in self.status.values())
        on_time = sum(slot <= self.parcels[pid].latest for pid, slot in self.arrivals.items())
        valid, violations = self.validate_events()
        return {"generated": len(self.parcels), "delivered": delivered,
                "undelivered": len(self.parcels) - delivered,
                "on_time_rate": on_time / len(self.parcels) if self.parcels else 0.0,
                "executed_cost": self.cost, "interceptions": self.interceptions,
                "slips": self.slips, "replans": self.replans,
                "adversarial_searches": self.adversarial_searches,
                "adversarial_nodes": self.adversarial_nodes,
                "vehicle_searches": self.vehicle_searches,
                "vehicle_search_nodes": self.vehicle_search_nodes,
                "disruptions": len(self.triggered), "events": len(self.events),
                "depot_returns_blocked": len(self.return_blocked),
                "validated": valid, "violations": violations}

    def validate_events(self):
        """Check event history without trusting the simulation counters."""
        errors = []
        aboard = {vid: set() for vid in self.vehicles}
        positions = {vid: self.depot for vid in self.vehicles}
        depot_users = {}
        delivered = set()
        for event in self.events:
            kind = event["kind"]
            vid = event.get("vehicle")
            if kind == "pickup":
                pid = event["parcel"]
                if (tuple(event["position"]) != self.depot or positions[vid] != self.depot
                        or pid in delivered or pid in aboard[vid]):
                    errors.append(f"invalid_pickup:{pid}")
                depot_users.setdefault(event["tick"], set()).add(vid)
                aboard[vid].add(pid)
                if len(aboard[vid]) > self.vehicles[vid].capacity:
                    errors.append(f"capacity:{vid}")
            elif kind == "movement":
                if (tuple(event["source"]) != positions[vid]
                        or not is_legal_move(GRID, event["source"], event["position"], self.edges)):
                    errors.append(f"illegal_move:{vid}:{event['tick']}")
                positions[vid] = tuple(event["position"])
            elif kind == "delivery":
                pid = event["parcel"]
                if pid not in aboard[vid]:
                    errors.append(f"undelivered_load:{pid}")
                else:
                    aboard[vid].remove(pid)
                if pid in delivered:
                    errors.append(f"duplicate_delivery:{pid}")
                delivered.add(pid)
                if positions[vid] != tuple(self.parcels[pid].location):
                    errors.append(f"wrong_destination:{pid}")
                if event["on_time"] != (event["slot"] <= self.parcels[pid].latest):
                    errors.append(f"deadline:{pid}")
        for tick, users in depot_users.items():
            if len(users) > self.ext["charging_bays"]:
                errors.append(f"depot_occupancy:{tick}")
        if delivered != {pid for pid, status in self.status.items() if status == "delivered"}:
            errors.append("delivery_state_mismatch")
        return not errors, errors
