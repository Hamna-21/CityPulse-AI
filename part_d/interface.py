"""Validated Part D tools with a real Gemini LangChain command adapter."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np

from config import (GEMINI_CACHE_DIR, GEMINI_FALLBACK_MODELS, GRID, GROUP_STAMP,
                    INSTANCE, INSTANCE_ID)
from part_b.search import DeliveryProblem, a_star, bfs, greedy_best_first_search, uniform_cost_search
from world.fog import observe
from world.transitions import apply_slip, directed_edges_from_instance

ALGORITHMS = {"bfs": bfs, "ucs": uniform_cost_search, "uniform cost": uniform_cost_search,
              "a*": a_star, "astar": a_star, "greedy": greedy_best_first_search}
TOOLS = {"plan_route", "simulate", "observe_fog"}


@dataclass
class Event:
    timestamp: str
    phase: str
    name: str
    arguments: dict
    observation: dict


class ValidationError(ValueError):
    pass


def default_grid():
    grid = np.zeros((7, 7), dtype=int)
    for cell in ((1, 2), (2, 2), (4, 4), (5, 4)):
        grid[cell] = -1
    return grid


class AEGISCommandInterface:
    """Natural-language interface backed by Gemini through LangChain.

    Direct tool methods remain deterministic and do not require a key. The
    natural-language ``handle`` method refuses to run without Gemini, so no
    offline parser result can be mistaken for an LLM result.
    """

    def __init__(self, grid=None, terrain_cost=None, log_path=None, cache_dir=None):
        self.grid = np.asarray(grid if grid is not None else GRID, dtype=int)
        self.terrain_cost = terrain_cost or INSTANCE["terrain_cost"]
        self.events = []
        self.log_path = Path(log_path) if log_path else None
        self.api_key_available = bool(os.getenv("GOOGLE_API_KEY"))
        self.mode = "gemini_langchain" if self.api_key_available else "unavailable"
        self.models = list(dict.fromkeys(GEMINI_FALLBACK_MODELS))
        self.cache_dir = Path(cache_dir or GEMINI_CACHE_DIR)
        self.llms = {}
        self.last_model = ""
        self.last_cache_hit = False
        if self.api_key_available:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self._chat_model_type = ChatGoogleGenerativeAI
            except ImportError as exc:
                raise ValidationError("Install langchain-google-genai to use Gemini Part D") from exc

    def _cache_path(self, model, request, validation):
        material = json.dumps({"model": model, "request": request,
                               "validation": bool(validation)}, sort_keys=True).encode()
        return self.cache_dir / f"{hashlib.sha256(material).hexdigest()}.json"

    def _llm_for(self, model):
        if model not in self.llms:
            self.llms[model] = self._chat_model_type(
                model=model, temperature=0, google_api_key=os.environ["GOOGLE_API_KEY"],
                timeout=30, max_retries=0
            )
        return self.llms[model]

    def _save_cache(self, path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")

    def _rate_limited(self, error):
        text = str(error).lower()
        return "429" in text or "resource_exhausted" in text or "quota" in text or "rate limit" in text

    def _model_unavailable(self, error):
        text = str(error).lower()
        return "404" in text or "not_found" in text or "not found" in text or "not supported for generatecontent" in text

    def _network_unavailable(self, error):
        text = str(error).lower()
        return any(token in text for token in (
            "getaddrinfo", "name or service not known", "temporary failure in name resolution",
            "connection refused", "network is unreachable", "timed out", "connection error",
            "503", "504", "unavailable", "deadline_exceeded", "deadline expired",
        ))

    def _event(self, phase, name, arguments, observation):
        observation = dict(observation or {})
        observation.setdefault("stamp", GROUP_STAMP)
        observation.setdefault("instance_id", INSTANCE_ID)
        event = Event(datetime.now(timezone.utc).isoformat(), phase, name,
                      self._jsonable(arguments), self._jsonable(observation))
        self.events.append(event)
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(asdict(event)) + "\n")

    def _jsonable(self, value):
        if isinstance(value, dict):
            return {str(k): self._jsonable(v) for k, v in value.items()}
        if isinstance(value, (list, tuple, set, frozenset)):
            return [self._jsonable(v) for v in value]
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        return value

    def _cell(self, value, label):
        if not isinstance(value, (list, tuple)) or len(value) != 2 or any(type(x) is not int for x in value):
            raise ValidationError(f"{label} must be [row, col]")
        cell = tuple(value)
        if not (0 <= cell[0] < self.grid.shape[0] and 0 <= cell[1] < self.grid.shape[1]):
            raise ValidationError(f"{label} is outside the grid")
        if self.grid[cell] < 0:
            raise ValidationError(f"{label} is an obstacle")
        return cell

    def _problem(self, start, stops, avoid_mud=False, one_way=None, fog_radius=None):
        start = self._cell(start, "start")
        if not isinstance(stops, list) or not stops:
            raise ValidationError("stops must be a non-empty list")
        stops = [self._cell(stop, "stop") for stop in stops]
        if type(avoid_mud) is not bool:
            raise ValidationError("avoid_mud must be true or false")
        if one_way is None:
            one_way = "one_way_streets" in INSTANCE["twists"]
        if type(one_way) is not bool:
            raise ValidationError("one_way must be true or false")
        if fog_radius is not None and (type(fog_radius) is not int or fog_radius < 0 or fog_radius > max(self.grid.shape)):
            raise ValidationError("fog_radius is outside the supported grid range")
        grid = self.grid.copy()
        if avoid_mud:
            grid[grid == 2] = -1
        edges = directed_edges_from_instance(grid, INSTANCE_ID, start, stops) if one_way else None
        return DeliveryProblem(
            grid, start, stops, self.terrain_cost, allowed_edges=edges,
            fog_enabled="fog_partial_observability" in INSTANCE["twists"],
            fog_radius=(INSTANCE.get("fog_radius_assumption", 4)
                        if fog_radius is None else fog_radius),
        )

    def plan_route(self, start, stops, algorithm="a*", avoid_mud=False,
                   max_cost=None, one_way=None, fog_radius=None, ordered=False):
        args = {"start": start, "stops": stops, "algorithm": algorithm,
                "avoid_mud": avoid_mud, "max_cost": max_cost,
                "one_way": one_way, "fog_radius": fog_radius, "ordered": ordered}
        self._event("Sense", "plan_route.request", args, {"instance_id": INSTANCE_ID})
        key = str(algorithm).lower().strip()
        if key not in ALGORITHMS:
            obs = {"ok": False, "error": f"unsupported algorithm: {algorithm}"}
            self._event("Reason", "plan_route.validation", args, obs)
            raise ValidationError(obs["error"])
        if max_cost is not None and (type(max_cost) not in (int, float) or not math.isfinite(max_cost) or max_cost < 0):
            raise ValidationError("max_cost must be a non-negative number")
        if type(ordered) is not bool:
            raise ValidationError("ordered must be true or false")
        problem = self._problem(start, stops, avoid_mud, one_way, fog_radius)
        if ordered:
            current = tuple(start)
            full_path = [current]
            total_cost = 0.0
            expanded = 0
            runtime = 0.0
            for stop in stops:
                segment = self._problem(current, [stop], avoid_mud, one_way, fog_radius)
                segment.allowed_edges = problem.allowed_edges
                result = ALGORITHMS[key](segment)
                expanded += result.nodes_expanded
                runtime += result.runtime_seconds
                if not result.found:
                    observation = {"found": False, "cost": None, "path": [],
                                   "nodes_expanded": expanded, "runtime_seconds": runtime,
                                   "instance_id": INSTANCE_ID}
                    self._event("Reason", "plan_route.search", args, observation)
                    raise ValidationError("no route exists while visiting stops in the requested order")
                total_cost += result.cost
                full_path.extend(result.path[1:])
                current = tuple(stop)
            found = True
            path = full_path
        else:
            result = ALGORITHMS[key](problem)
            found = result.found
            path = result.path if found else []
            total_cost = result.cost if found else None
            expanded = result.nodes_expanded
            runtime = result.runtime_seconds
        observation = {"found": found, "cost": total_cost if found else None,
                       "path": path, "nodes_expanded": expanded,
                       "runtime_seconds": runtime, "instance_id": INSTANCE_ID}
        self._event("Reason", "plan_route.search", args, observation)
        if not found:
            raise ValidationError("no route exists for the requested delivery")
        if max_cost is not None and total_cost > float(max_cost):
            raise ValidationError(f"no route meets the requested cost limit of {max_cost}")
        self._event("Act", "plan_route.result", args, observation)
        labels = {"bfs": "BFS", "ucs": "UCS", "uniform cost": "Uniform Cost Search",
                  "a*": "A*", "astar": "A*", "greedy": "Greedy Best-First"}
        return {"ok": True, "mode": self.mode, "algorithm": labels[key], **observation}

    def observe_fog(self, position, radius=4):
        position = self._cell(position, "position")
        if type(radius) is not int or radius < 0 or radius > max(self.grid.shape):
            raise ValidationError("radius is outside the supported grid range")
        args = {"position": position, "radius": radius}
        self._event("Sense", "observe_fog.request", args, {"instance_id": INSTANCE_ID})
        observed, mask = observe(self.grid, position, radius)
        observation = {"ok": True, "position": position, "radius": radius,
                       "visible_cells": int(mask.sum()), "grid": observed.tolist(),
                       "instance_id": INSTANCE_ID}
        self._event("Act", "observe_fog.result", args, observation)
        return observation

    def simulate(self, start, stops, slip_probability=None, seed=0, algorithm="a*",
                 one_way=None, fog_radius=None, ordered=False):
        if slip_probability is None:
            slip_probability = INSTANCE["slip_probability"]
        if type(slip_probability) not in (int, float) or not math.isfinite(slip_probability) or not 0 <= slip_probability <= 1:
            raise ValidationError("slip_probability must be between 0 and 1")
        if type(seed) is not int:
            raise ValidationError("seed must be an integer")
        if type(ordered) is not bool:
            raise ValidationError("ordered must be true or false")
        start = self._cell(start, "start")
        if not isinstance(stops, list) or not stops:
            raise ValidationError("stops must be a non-empty list")
        stops = [self._cell(stop, "stop") for stop in stops]
        key = str(algorithm).lower().strip()
        if key not in ALGORITHMS:
            raise ValidationError(f"unsupported algorithm: {algorithm}")
        args = {"start": start, "stops": stops, "slip_probability": slip_probability,
                "seed": seed, "algorithm": algorithm, "one_way": one_way,
                "fog_radius": fog_radius, "ordered": ordered}
        self._event("Sense", "simulate.request", args, {"instance_id": INSTANCE_ID})
        problem = self._problem(start, stops, one_way=one_way, fog_radius=fog_radius)
        rng = random.Random(seed)
        actual = [start]
        position = start
        remaining = list(stops)
        slips = 0
        replans = 0
        total_cost = 0.0
        initial_plan = None
        max_steps = max(1, self.grid.size * max(1, len(stops)))
        allowed_edges = problem.allowed_edges
        terrain_names = {0: "road", 1: "grass", 2: "mud", 3: "ford"}
        for _ in range(max_steps):
            if ordered:
                if remaining and remaining[0] == position:
                    remaining.pop(0)
            else:
                remaining = [stop for stop in remaining if stop != position]
            if not remaining:
                break
            current_problem = self._problem(position, remaining, one_way=one_way,
                                            fog_radius=fog_radius)
            current_problem.allowed_edges = allowed_edges
            planned = ALGORITHMS[key](current_problem)
            if not planned.found or len(planned.path) < 2:
                raise ValidationError("simulation stopped because no legal route remains")
            if initial_plan is None:
                initial_plan = planned
            intended = tuple(planned.path[1])
            outcome = apply_slip(self.grid, position, intended, float(slip_probability),
                                 rng=rng, allowed_edges=allowed_edges)
            actual_position = outcome.actual
            if outcome.slipped:
                slips += 1
                replans += 1
            terrain = terrain_names.get(int(self.grid[actual_position]), "road")
            total_cost += float(self.terrain_cost[terrain])
            position = actual_position
            actual.append(position)
        complete = not [stop for stop in remaining if stop != position]
        if ordered:
            if remaining and remaining[0] == position:
                remaining.pop(0)
        elif position in remaining:
            remaining.remove(position)
        complete = not remaining
        observation = {"ok": True, "complete": complete,
                       "planned_cost": initial_plan.cost if initial_plan else 0.0,
                       "executed_cost": total_cost,
                       "planned_path": initial_plan.path if initial_plan else [start],
                       "executed_path": actual, "slips": slips,
                       "replans": replans, "replanned": replans > 0,
                       "final_position": position, "instance_id": INSTANCE_ID}
        self._event("Reason", "simulate.execution", args, observation)
        self._event("Act", "simulate.result", args, observation)
        return observation

    def _parse_llm_content(self, content):
        if isinstance(content, list):
            content = "".join(item.get("text", "") if isinstance(item, dict) else str(item) for item in content)
        content = str(content).strip()
        if content.startswith("```"):
            content = content.strip("`").replace("json", "", 1).strip()
        try:
            parsed = json.loads(content)
        except json.JSONDecodeError as exc:
            raise ValidationError("Gemini returned invalid JSON") from exc
        if not isinstance(parsed, dict) or parsed.get("error"):
            raise ValidationError(str(parsed.get("error", "Gemini returned an invalid command")))
        if parsed.get("tool") not in TOOLS or not isinstance(parsed.get("args"), dict):
            raise ValidationError("Gemini returned an unsupported or malformed tool call")
        return parsed

    def _llm_request(self, request, validation=True):
        if not self.api_key_available:
            raise ValidationError("GOOGLE_API_KEY is not set; Part D was skipped. Set it before using natural-language commands.")
        from langchain_core.messages import HumanMessage, SystemMessage
        validation_text = "Validate that all requested values are explicit and inside the supplied grid." if validation else "Extract only explicit values. The execution layer will still enforce safety validation."
        system = f"""You are the AEGIS command parser. Return JSON only, with no markdown.
Use exactly one tool: plan_route, simulate, or observe_fog.
JSON shape: {{\"tool\": string, \"args\": object}}.
For plan_route and simulate, args must include start as [row,col], stops as a non-empty list of [row,col], and algorithm from {sorted(ALGORITHMS)}.
For plan_route, optional arguments are avoid_mud (boolean), max_cost (non-negative number), one_way (boolean), fog_radius (non-negative integer), ordered (boolean).
For simulate, optional arguments are slip_probability between 0 and 1, seed (integer), one_way (boolean), fog_radius (non-negative integer), ordered (boolean).
For observe_fog, args must include position as [row,col] and may include radius.
The grid shape is {list(self.grid.shape)}. {validation_text}
Never invent a result. If the request is missing required values, return {{\"error\": \"missing required values\"}}.
Instance ID is {INSTANCE_ID}."""
        self.last_model = ""
        self.last_cache_hit = False
        for model in self.models:
            cache_path = self._cache_path(model, request, validation)
            if cache_path.exists():
                cached = json.loads(cache_path.read_text(encoding="utf-8"))
                if cached.get("status") != "success":
                    cache_path.unlink(missing_ok=True)
                    continue
                self.last_model = model
                self.last_cache_hit = True
                return self._parse_llm_content(cached["content"])
            try:
                response = self._llm_for(model).invoke([SystemMessage(content=system), HumanMessage(content=request)])
                content = response.content
                self.last_model = model
                parsed = self._parse_llm_content(content)
                self._save_cache(cache_path, {"status": "success", "model": model,
                                               "request": request, "validation": bool(validation),
                                               "content": content})
                return parsed
            except Exception as exc:
                limited = self._rate_limited(exc)
                unavailable = self._model_unavailable(exc)
                network_down = self._network_unavailable(exc)
                if limited or unavailable or network_down:
                    reason = ("quota exhausted" if limited else "model unavailable" if unavailable else
                              "network or provider temporarily unavailable")
                    print(f"Gemini model {model}: {reason}. Trying the next configured model.")
                    cache_path.unlink(missing_ok=True)
                    continue
                cache_path.unlink(missing_ok=True)
                raise ValidationError(f"Gemini request failed for model {model}: {exc}") from exc
        raise ValidationError("No configured Gemini model is currently available. Check model IDs, API access, and quota.")

    def handle(self, request, validation=True):
        if not isinstance(request, str) or not request.strip():
            raise ValidationError("request must be non-empty text")
        self._event("Sense", "user.request", {"text": request}, {"mode": self.mode, "instance_id": INSTANCE_ID})
        event_start = len(self.events)
        parsed = self._llm_request(request, validation=validation)
        allowed = {
            "plan_route": {"start", "stops", "algorithm", "avoid_mud", "max_cost", "one_way", "fog_radius", "ordered"},
            "simulate": {"start", "stops", "algorithm", "slip_probability", "seed", "one_way", "fog_radius", "ordered"},
            "observe_fog": {"position", "radius"},
        }
        extras = set(parsed["args"]) - allowed[parsed["tool"]]
        if extras:
            self._event("Reason", "dispatcher.validation", parsed["args"],
                        {"ok": False, "invented_arguments": sorted(extras)})
            raise ValidationError(f"unsupported arguments for {parsed['tool']}: {sorted(extras)}")
        self._event("Reason", "gemini_langchain.tool_call", {"text": request, "validation": validation,
                                                               "model": self.last_model, "cache_hit": self.last_cache_hit}, parsed)
        if validation:
            try:
                self._validate_tool_arguments(parsed["tool"], parsed["args"])
            except ValidationError as exc:
                self._event("Reason", "dispatcher.validation", parsed["args"],
                            {"ok": False, "error": str(exc)})
                raise
        result = getattr(self, parsed["tool"])(**parsed["args"])
        self._event("Act", "gemini_langchain.result", parsed["args"], result)
        self.last_result = {"mode": self.mode, "request": request, "parsed": parsed, "result": result,
                "model": self.last_model, "cache_hit": self.last_cache_hit, "validation": validation,
                "trace": [asdict(event) for event in self.events[event_start:]]}
        return self.last_result

    def _validate_tool_arguments(self, tool, args):
        allowed = {
            "plan_route": {"start", "stops", "algorithm", "avoid_mud", "max_cost", "one_way", "fog_radius", "ordered"},
            "simulate": {"start", "stops", "algorithm", "slip_probability", "seed", "one_way", "fog_radius", "ordered"},
            "observe_fog": {"position", "radius"},
        }[tool]
        extras = set(args) - allowed
        if extras:
            raise ValidationError(f"unsupported arguments for {tool}: {sorted(extras)}")
        required = {"plan_route": {"start", "stops", "algorithm"},
                    "simulate": {"start", "stops", "algorithm"},
                    "observe_fog": {"position"}}[tool]
        missing = required - set(args)
        if missing:
            raise ValidationError(f"missing required arguments: {sorted(missing)}")
        if tool == "observe_fog":
            self._cell(args["position"], "position")
            radius = args.get("radius", INSTANCE.get("fog_radius_assumption", 4))
            if type(radius) is not int or radius < 0 or radius > max(self.grid.shape):
                raise ValidationError("radius is outside the supported grid range")
            return
        self._cell(args["start"], "start")
        if not isinstance(args["stops"], list) or not args["stops"]:
            raise ValidationError("stops must be a non-empty list")
        for stop in args["stops"]:
            self._cell(stop, "stop")
        key = str(args["algorithm"]).lower().strip()
        if key not in ALGORITHMS:
            raise ValidationError(f"unsupported algorithm: {args['algorithm']}")
        if tool == "plan_route":
            self._problem(args["start"], args["stops"], args.get("avoid_mud", False),
                          args.get("one_way"), args.get("fog_radius"))
            if type(args.get("ordered", False)) is not bool:
                raise ValidationError("ordered must be true or false")
            limit = args.get("max_cost")
            if limit is not None and (type(limit) not in (int, float) or not math.isfinite(limit) or limit < 0):
                raise ValidationError("max_cost must be a non-negative number")
        else:
            probability = args.get("slip_probability", INSTANCE["slip_probability"])
            if type(probability) not in (int, float) or not math.isfinite(probability) or not 0 <= probability <= 1:
                raise ValidationError("slip_probability must be between 0 and 1")
            seed = args.get("seed", 0)
            if type(seed) is not int:
                raise ValidationError("seed must be an integer")
            if type(args.get("ordered", False)) is not bool:
                raise ValidationError("ordered must be true or false")

    def metrics(self, expected):
        if not expected:
            return {"requests": 0, "success_rate": 0.0, "mean_cost": None, "mean_tool_calls": 0.0}
        successes = sum(1 for item in expected if item["success"])
        costs = [item["cost"] for item in expected if item["cost"] is not None]
        return {"requests": len(expected), "success_rate": successes / len(expected),
                "mean_cost": sum(costs) / len(costs) if costs else None,
                "mean_tool_calls": sum(item["tool_calls"] for item in expected) / len(expected)}
