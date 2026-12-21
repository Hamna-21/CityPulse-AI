import json
import os
import tempfile
import unittest
from unittest.mock import patch

from part_d import AEGISCommandInterface, ValidationError
from part_d.interface import default_grid


class PartDTests(unittest.TestCase):
    def setUp(self):
        self.interface = AEGISCommandInterface(grid=default_grid())

    @unittest.skipUnless(
        os.getenv("GOOGLE_API_KEY") and os.getenv("AEGIS_RUN_LIVE_LLM_TESTS") == "1",
        "requires GOOGLE_API_KEY and explicit AEGIS_RUN_LIVE_LLM_TESTS=1",
    )
    def test_twenty_natural_language_requests_dispatch(self):
        valid_targets = [(0, 1), (0, 2), (0, 3), (0, 4), (0, 5),
                         (0, 6), (1, 0), (1, 1), (1, 3), (1, 4)]
        requests = [f"Plan a route from (0,0) to {valid_targets[i % 10]} using A*"
                    for i in range(20)]
        successes = 0
        for request in requests:
            try:
                response = self.interface.handle(request)
                successes += int(response["result"]["ok"])
            except ValidationError:
                pass
        self.assertGreaterEqual(successes, 18)
        self.assertTrue(all(event.phase in {"Sense", "Reason", "Act"}
                            for event in self.interface.events))

    def test_invalid_and_impossible_requests_are_rejected(self):
        with self.assertRaises(ValidationError):
            self.interface.plan_route([0, 0], [[99, 99]])
        with self.assertRaises(ValidationError):
            self.interface.plan_route([0, 0], [[1, 2]], algorithm="made-up")
        with self.assertRaises(ValidationError):
            self.interface.observe_fog([0, 0], radius=999)
        with patch.object(self.interface, "_llm_request", return_value={"tool": "plan_route", "args": {}}):
            with self.assertRaisesRegex(ValidationError, "missing required"):
                self.interface.handle("please do something vague")

    def test_tools_and_trace_are_real(self):
        plan = self.interface.plan_route([0, 0], [[6, 6]])
        self.assertTrue(plan["ok"])
        simulation = self.interface.simulate([0, 0], [[6, 6]], slip_probability=1.0, seed=2)
        self.assertTrue(simulation["replanned"])
        fog = self.interface.observe_fog([0, 0], radius=1)
        self.assertTrue(fog["ok"])
        names = [event.name for event in self.interface.events]
        self.assertIn("plan_route.search", names)
        self.assertIn("simulate.execution", names)
        self.assertIn("observe_fog.result", names)
        self.assertEqual(simulation["complete"], True)
        self.assertEqual(simulation["replans"], simulation["slips"])

    def test_planner_constraints_are_validated_and_applied(self):
        with self.assertRaisesRegex(ValidationError, "unsupported arguments"):
            self.interface._validate_tool_arguments("plan_route", {
                "start": [0, 0], "stops": [[6, 6]], "algorithm": "a*", "fuel": 5
            })
        with self.assertRaisesRegex(ValidationError, "cost limit"):
            self.interface.plan_route([0, 0], [[6, 6]], max_cost=0)
        result = self.interface.plan_route([0, 0], [[6, 6]], algorithm="A*")
        self.assertTrue(result["found"])
        self.assertTrue(result["path"])

    def test_preflight_rejection_is_logged_as_validation(self):
        response = {"tool": "plan_route", "args": {
            "start": [0, 0], "stops": [[99, 99]], "algorithm": "a*"}}
        with patch.object(self.interface, "_llm_request", return_value=response):
            with self.assertRaisesRegex(ValidationError, "outside the grid"):
                self.interface.handle("Deliver to the invalid cell")
        validations = [event for event in self.interface.events if event.name == "dispatcher.validation"]
        self.assertEqual(len(validations), 1)
        self.assertFalse(validations[0].observation["ok"])

    def test_network_failure_tries_fallbacks_without_caching_failure(self):
        class OfflineModel:
            def invoke(self, messages):
                raise OSError("getaddrinfo failed")

        with tempfile.TemporaryDirectory() as folder:
            agent = AEGISCommandInterface(grid=default_grid(), cache_dir=folder)
            agent.api_key_available = True
            agent.models = ["primary", "fallback"]
            with patch.object(agent, "_llm_for", return_value=OfflineModel()) as model:
                with self.assertRaisesRegex(ValidationError, "No configured Gemini model"):
                    agent._llm_request("Plan from (0,0) to (0,1)")
            self.assertEqual(model.call_count, 2)
            self.assertEqual(list(__import__("pathlib").Path(folder).glob("*.json")), [])
            self.assertEqual(agent.last_model, "")

    def test_temporary_gemini_503_uses_next_model(self):
        class BusyModel:
            def invoke(self, messages):
                raise RuntimeError("503 UNAVAILABLE, temporary high demand")

        class AvailableModel:
            content = '{"tool":"observe_fog","args":{"position":[0,0],"radius":1}}'
            def invoke(self, messages):
                return self

        with tempfile.TemporaryDirectory() as folder:
            agent = AEGISCommandInterface(grid=default_grid(), cache_dir=folder)
            agent.api_key_available = True
            agent.models = ["busy", "available"]
            with patch.object(agent, "_llm_for", side_effect=[BusyModel(), AvailableModel()]):
                parsed = agent._llm_request("Observe fog near (0,0)")
            self.assertEqual(parsed["tool"], "observe_fog")
            self.assertEqual(agent.last_model, "available")
            self.assertFalse(agent.last_cache_hit)

    def test_ordered_delivery_visits_stops_in_requested_order(self):
        result = self.interface.plan_route([0, 0], [[0, 6], [6, 6]],
                                           ordered=True, one_way=False)
        self.assertLess(result["path"].index((0, 6)), result["path"].index((6, 6)))

    def test_no_key_does_not_fake_an_llm_result(self):
        if os.getenv("GOOGLE_API_KEY"):
            self.skipTest("no-key behavior is not applicable when GOOGLE_API_KEY is set")
        with self.assertRaisesRegex(ValidationError, "GOOGLE_API_KEY"):
            self.interface.handle("Plan a route from (0,0) to (0,1)")
        json.dumps({"mode": self.interface.mode})


if __name__ == "__main__":
    unittest.main()
