"""CityPulse four-tool Gemini dispatcher with strict Python execution."""
from dataclasses import asdict
import json

from config import INSTANCE, INSTANCE_ID
from part_d.interface import AEGISCommandInterface, ValidationError
from project.api import plan
from project.citypulse import EXT, OEL, SEED, cost, vehicles
from project.task2_csp import FleetCSP, make_parcels
from project.task3_risk import DeliveryRisk
from project.simulation import CompanyDay


class CityPulseDispatcher(AEGISCommandInterface):
    TOOLS = {"plan_route", "simulate", "reschedule", "query_risk"}

    def _llm_request(self, request, validation=True):
        if not self.api_key_available:
            raise ValidationError("GOOGLE_API_KEY is not configured")
        from langchain_core.messages import HumanMessage, SystemMessage
        system = ("You are the CityPulse company dispatcher. Return one JSON object only: "
                  '{"tool":"name","args":{}}. Valid tools: '
                  "plan_route with start [row,col] and goal [row,col]; "
                  "simulate with optional seed integer; reschedule with optional seed integer; "
                  "query_risk with evidence object containing only binary weather, rush_hour, "
                  "congestion, vehicle_condition, sensor_outage. A query_risk evidence object "
                  "may contain any nonempty subset of those causes; omit unknown causes. "
                  "Interpret poor vehicle condition as vehicle_condition=1, an active sensor "
                  "outage as sensor_outage=1, active weather as weather=1 and active rush hour "
                  "as rush_hour=1. "
                  f"Use the official start {INSTANCE['start']} and stops {INSTANCE['delivery_stops']} "
                  "only when the user explicitly requests the official route. "
                  "Do not invent coordinates or observations. Return an error key for missing values.")
        self.last_cache_hit = False
        for model in self.models:
            try:
                content = self._llm_for(model).invoke([SystemMessage(content=system),
                                                       HumanMessage(content=request)]).content
                if isinstance(content, list):
                    content = "".join(x.get("text", "") if isinstance(x, dict) else str(x) for x in content)
                content = str(content).strip().removeprefix("```json").removeprefix("```").removesuffix("```").strip()
                parsed = json.loads(content)
                if not isinstance(parsed, dict) or parsed.get("tool") not in self.TOOLS or not isinstance(parsed.get("args"), dict):
                    raise ValidationError(f"Invalid CityPulse tool call: {parsed}")
                self.last_model = model
                return parsed
            except (json.JSONDecodeError, ValidationError):
                raise
            except Exception as exc:
                if self._rate_limited(exc) or self._model_unavailable(exc) or self._network_unavailable(exc):
                    continue
                raise ValidationError(f"Gemini request failed: {type(exc).__name__}") from exc
        raise ValidationError("No configured Gemini model is available")

    def _validate(self, tool, args):
        allowed = {"plan_route": {"start", "goal"}, "simulate": {"seed"},
                   "reschedule": {"seed"}, "query_risk": {"evidence"}}[tool]
        if set(args) - allowed:
            raise ValidationError(f"Unsupported arguments: {sorted(set(args) - allowed)}")
        if tool == "plan_route":
            if set(args) != {"start", "goal"}:
                raise ValidationError("plan_route requires start and goal")
            return self._cell(args["start"], "start"), self._cell(args["goal"], "goal")
        if tool in ("simulate", "reschedule"):
            if type(args.get("seed", SEED)) is not int:
                raise ValidationError("seed must be an integer")
        if tool == "query_risk":
            evidence = args.get("evidence")
            causes = {"weather", "rush_hour", "congestion", *EXT["bn_extra_causes"]}
            if not isinstance(evidence, dict) or not evidence or set(evidence) - causes:
                raise ValidationError("evidence must contain only supported risk causes")
            if any(type(value) is not int or value not in (0, 1) for value in evidence.values()):
                raise ValidationError("risk evidence values must be 0 or 1")

    def _schedule(self, seed):
        parcels = make_parcels(EXT["parcels_per_day"], OEL["delivery_stops"],
                               EXT["special_parcel_classes"], EXT["horizon_slots"],
                               EXT["time_window_width_slots"], seed)
        solver = FleetCSP(parcels, vehicles(), range(EXT["horizon_slots"]),
                          EXT["vehicle_capacity"], cost, slot_cost=120,
                          depot_limit=EXT["charging_bays"], timeout=8)
        assigned, stats = solver.solve()
        valid, errors = solver.validate(assigned)
        assignment = ([(p.id, v["id"], slot, p.location, p.kind)
                       for p, (v, slot) in assigned.items()] if valid else [])
        return parcels, assignment, {"valid": valid, "errors": errors, **stats}

    def handle(self, request, validation=True):
        if not isinstance(request, str) or not request.strip():
            raise ValidationError("request must be non-empty text")
        parsed = self._llm_request(request, validation)
        tool, args = parsed["tool"], parsed["args"]
        self._validate(tool, args)
        if tool == "plan_route":
            start, goal = self._cell(args["start"], "start"), self._cell(args["goal"], "goal")
            route = plan(start, [goal])
            result = {"ok": route.found, "path": route.cells, "cost": route.cost}
        elif tool == "query_risk":
            model = DeliveryRisk(EXT["bn_extra_causes"], SEED)
            model.simulate(2000)
            result = {"ok": True, "evidence": args["evidence"],
                      "delay_probability": model.exact(args["evidence"], "delay")}
        else:
            parcels, assignment, schedule = self._schedule(args.get("seed", SEED))
            if tool == "reschedule":
                result = {"ok": schedule["valid"], "schedule": assignment,
                          "validation": schedule}
            elif not schedule["valid"]:
                result = {"ok": False, "validation": schedule}
            else:
                day = CompanyDay(EXT, parcels, assignment, seed=args.get("seed", SEED))
                outcome = day.run()
                result = {"ok": outcome["validated"], **outcome}
        self._event("Act", f"citypulse.{tool}", args, result)
        self.last_result = {"mode": self.mode, "request": request, "parsed": parsed,
                            "result": result, "model": self.last_model,
                            "cache_hit": False, "validation": True,
                            "trace": [asdict(self.events[-1])]}
        return self.last_result
