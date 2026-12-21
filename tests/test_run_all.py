import csv
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path

from experiments.run_all import ci95, game_for_seed, generated_request_cases, run_direct_case, team_fields
from config import GRID, INSTANCE


class ResearchPipelineTests(unittest.TestCase):
    def test_confidence_interval_and_team_metadata(self):
        low, high = ci95([1, 0, 1, 1])
        self.assertLessEqual(low, 0.75)
        self.assertGreaterEqual(high, 0.75)
        self.assertIn("team_members", team_fields())
        self.assertIn("cms_ids", team_fields())

    def test_csv_round_trip_shape(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "raw.csv"
            with path.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["seed", "team_members"])
                writer.writeheader(); writer.writerow({"seed": 1, "team_members": team_fields()["team_members"]})
            with path.open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(rows[0]["seed"], "1")
            self.assertTrue(rows[0]["team_members"])

    def test_dispatcher_cases_use_live_instance_and_all_tools(self):
        cases = generated_request_cases()
        self.assertEqual(len(cases), 20)
        self.assertEqual({row["expected_tool"] for row in cases},
                         {"plan_route", "simulate", "observe_fog"})
        start = tuple(INSTANCE["start"])
        self.assertIn(f"({start[0]},{start[1]})", cases[0]["request"])
        self.assertTrue(all(case["expected_args"]["ordered"] for case in cases
                            if case["expected_tool"] == "simulate"))

    def test_direct_comparison_uses_expected_arguments(self):
        interface = Mock()
        interface.plan_route.return_value = {"ok": True, "found": True, "cost": 17}
        case = {"expected_tool": "plan_route", "expected_args": {
            "start": [0, 0], "stops": [[0, 1]], "ordered": True}}
        result = run_direct_case(interface, case)
        interface.plan_route.assert_called_once_with(start=[0, 0], stops=[[0, 1]], ordered=True)
        interface.simulate.assert_not_called()
        self.assertTrue(result["success"])
        self.assertEqual(result["cost"], 17)

    def test_incomplete_simulation_is_not_direct_success(self):
        interface = Mock()
        interface.simulate.return_value = {"ok": True, "complete": False, "executed_cost": 9}
        result = run_direct_case(interface, {"expected_tool": "simulate", "expected_args": {}})
        self.assertFalse(result["success"])
        self.assertEqual(result["cost"], 9)

    def test_research_rival_uses_a_local_window_of_the_generated_grid(self):
        game = game_for_seed(12)
        self.assertLess(len(game.passable), GRID.size)
        self.assertEqual(game.start_state.agent, tuple(INSTANCE["start"]))
        self.assertEqual(game.rival_type, INSTANCE["adversary"])
        self.assertIn(game.targets[0], game.passable)


if __name__ == "__main__":
    unittest.main()
