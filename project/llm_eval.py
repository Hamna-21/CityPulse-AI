"""Run ten uncached CityPulse Gemini requests and save validation evidence."""
import json
from pathlib import Path
from unittest.mock import patch

from config import GROUP_STAMP, INSTANCE_ID
from project.dispatcher import CityPulseDispatcher


CASES = [
    ("Plan the official route from the depot to delivery stop 1.", "plan_route"),
    ("Find a route from the official depot to delivery stop 2.", "plan_route"),
    ("What is the delay risk if weather and rush hour are both active?", "query_risk"),
    ("Estimate delay risk when vehicle condition is poor.", "query_risk"),
    ("Estimate delay risk when a sensor outage is active.", "query_risk"),
    ("Run today's official company delivery simulation.", "simulate"),
    ("Simulate the company day with seed 110228657731104.", "simulate"),
    ("Reschedule the official daily fleet parcels.", "reschedule"),
    ("Make a fresh daily fleet schedule with seed 110228657731104.", "reschedule"),
    ("Plan the official route from the depot to delivery stop 3.", "plan_route"),
]


def main():
    dispatcher = CityPulseDispatcher()
    rows = []
    for request, expected in CASES:
        row = {"request": request, "expected_tool": expected, "instance_id": INSTANCE_ID,
               "group_stamp": GROUP_STAMP, "cache_hit": False}
        try:
            parsed = dispatcher._llm_request(request)
            row.update(selected_tool=parsed["tool"], arguments=parsed["args"],
                       tool_selection_correct=parsed["tool"] == expected)
            with patch.object(dispatcher, "_llm_request", return_value=parsed):
                result = dispatcher.handle(request)
            row.update(validation="passed", execution_success=bool(result["result"].get("ok")),
                       tool_output=result["result"])
        except Exception as exc:
            row.update(validation="failed", execution_success=False,
                       error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        print(f"{len(rows)}/10 selected={row.get('selected_tool')} valid={row['validation']} "
              f"executed={row['execution_success']}", flush=True)
    output = Path(__file__).resolve().parents[1] / "results" / "citypulse" / "llm_evaluation.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
