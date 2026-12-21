import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock
from pathlib import Path
from unittest.mock import patch

import numpy as np

from ui.app import build_context, load_ui_grid, make_edges, make_problem, run_search, main
from ui.backend import custom_mission, generated_scenario, official_mission, validate_mission
from ui.pages import (_build_rival_game, analytics, assistant, mission_control,
                      rival_intelligence, route_planning, world_model, render)
from ui.components import inject_styles
from part_c.game import ReducedDeliveryGame, rival_alpha_beta
from common import MEMBERS, stamp
from config import CMS_IDS, INSTANCE, INSTANCE_ID
from oel_instance import make_instance
from ui.config import PAGES


class TestSessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


class UITests(unittest.TestCase):
    def test_navigation_has_one_location_for_each_oel_area_and_analytics(self):
        self.assertEqual(PAGES, ["A · World Model", "B · Route Planning",
                                 "C · Rival Intelligence", "D · LLM Dispatcher",
                                 "E · Integration & Mission Control", "Analytics"])
        self.assertEqual(len(PAGES), len(set(PAGES)))
        self.assertTrue(all("Part" not in page for page in PAGES))

    def test_navigation_dispatches_all_six_single_home_sections(self):
        ctx = build_context()
        routes = {
            "A · World Model": "world_model",
            "B · Route Planning": "route_planning",
            "C · Rival Intelligence": "rival_intelligence",
            "D · LLM Dispatcher": "assistant",
            "E · Integration & Mission Control": "mission_control",
            "Analytics": "analytics",
        }
        for label, function_name in routes.items():
            with self.subTest(section=label), patch(f"ui.pages.{function_name}") as page:
                render(label, ctx)
                page.assert_called_once_with(ctx)

    def test_chapter_header_lists_all_members_and_live_instance_id(self):
        ctx = build_context()
        with patch("ui.app.st") as fake_st, patch("ui.app.inject_styles"), \
                patch("ui.app.build_context", return_value=ctx), \
                patch("ui.app.render"):
            fake_st.radio.return_value = "01 The World"
            main()
        sidebar_text = repr(fake_st.caption.call_args_list)
        self.assertIn(f"Instance {ctx.instance_id}", sidebar_text)
        for name, cms_id in MEMBERS:
            self.assertIn(name, sidebar_text)
            self.assertIn(cms_id, sidebar_text)

    def test_hamna_first_in_shared_stamp_without_changing_generated_instance(self):
        self.assertEqual(MEMBERS[0], ("Hamna Mushtaq", "486820"))
        self.assertTrue(stamp().startswith("Hamna Mushtaq (486820) |"))
        self.assertEqual(INSTANCE_ID, make_instance(sorted(CMS_IDS))[0]["instance_id"])

    def test_grid_source_and_edges(self):
        grid, source = load_ui_grid()
        self.assertEqual(grid.ndim, 2)
        self.assertTrue(source)
        self.assertTrue(make_edges(grid))

    def test_official_mission_uses_checked_assignment_data(self):
        grid, start, stops, scenario_id, metadata = official_mission()
        self.assertEqual(scenario_id, INSTANCE_ID)
        self.assertEqual(start, tuple(INSTANCE["start"]))
        self.assertEqual(stops, [tuple(stop) for stop in INSTANCE["delivery_stops"]])
        self.assertEqual(grid.shape, (metadata["grid_size"], metadata["grid_size"]))
        self.assertEqual(validate_mission(grid, start, stops), [])

    def test_custom_mission_validates_cells_and_directed_reachability(self):
        _, start, stops, _, _ = official_mission()
        grid, chosen_start, chosen_stops, scenario_id, issues = custom_mission(
            start, stops[:2], one_way=True)
        self.assertFalse(issues)
        self.assertNotEqual(scenario_id, INSTANCE_ID)
        edges = make_edges(grid, scenario_id, chosen_start, chosen_stops)
        self.assertEqual(validate_mission(grid, chosen_start, chosen_stops, edges), [])
        self.assertTrue(validate_mission(grid, (-1, 0), chosen_stops))
        obstacle = tuple(map(int, np.argwhere(grid < 0)[0]))
        self.assertTrue(any("obstacle" in issue for issue in
                            validate_mission(grid, start, [obstacle])))

    def test_generated_scenario_repeats_by_seed_and_supports_one_way_routes(self):
        grid_a, start_a, stops_a, id_a = generated_scenario(3817)
        grid_b, start_b, stops_b, id_b = generated_scenario(3817)
        grid_c, start_c, stops_c, id_c = generated_scenario(3818)
        self.assertEqual(id_a, id_b)
        self.assertTrue(np.array_equal(grid_a, grid_b))
        self.assertEqual((start_a, stops_a), (start_b, stops_b))
        self.assertNotEqual((id_a, grid_a.tolist(), start_a, stops_a),
                            (id_c, grid_c.tolist(), start_c, stops_c))
        edges = make_edges(grid_a, id_a, start_a, stops_a)
        self.assertEqual(validate_mission(grid_a, start_a, stops_a, edges), [])

    def test_rival_start_uses_farthest_free_cell_with_ascending_tie_break(self):
        ctx = build_context()
        free = [tuple(cell) for cell in np.argwhere(ctx.grid >= 0)]
        distance = max(abs(cell[0] - ctx.start[0]) + abs(cell[1] - ctx.start[1])
                       for cell in free)
        expected = min(cell for cell in free
                       if abs(cell[0] - ctx.start[0]) + abs(cell[1] - ctx.start[1]) == distance)
        self.assertEqual(ctx.rival, expected)

    def test_live_search_controls_use_real_algorithms(self):
        grid = np.zeros((5, 5), dtype=int)
        for label in ("BFS", "Uniform Cost Search", "Depth-Limited Search", "Iterative Deepening Search", "Greedy Best-First", "A*"):
            result = run_search(make_problem(grid, (0, 0), [(4, 4)]), label)
            self.assertTrue(result.found, label)
        street_edges = make_edges(grid, "ui-custom", (0, 0), [(4, 4)])
        for label in ("BFS", "Uniform Cost Search", "Depth-Limited Search", "Iterative Deepening Search", "Greedy Best-First", "A*"):
            problem = make_problem(grid, (0, 0), [(4, 4)], one_way=True,
                                   fog_enabled=False, instance_id="ui-custom",
                                   allowed_edges=street_edges)
            self.assertTrue(run_search(problem, label).found, label)

    def test_twist_controls_change_the_planning_problem(self):
        grid = np.zeros((5, 5), dtype=int)
        plain = make_problem(grid, (0, 0), [(4, 4)], one_way=False, fog_enabled=False)
        twisted = make_problem(grid, (0, 0), [(4, 4)], one_way=True, fog_enabled=True)
        self.assertFalse(plain.fog_enabled)
        self.assertTrue(twisted.fog_enabled)
        self.assertIsNone(plain.allowed_edges)
        self.assertTrue(twisted.allowed_edges)

    def test_rival_type_control_changes_game_evaluation(self):
        cells = {(r, c) for r in range(5) for c in range(5)}
        values = []
        for rival_type in ("chaser", "blocker", "interceptor"):
            game = ReducedDeliveryGame(cells, (0, 0), (4, 4), [(0, 4)],
                                       rival_type=rival_type)
            values.append(game.evaluation(game.start_state))
        self.assertEqual(len(set(values)), 3)

    def test_rival_analysis_uses_real_agent_and_rival_roles_and_legal_moves(self):
        ctx = build_context()
        game = _build_rival_game(ctx, ctx.start, ctx.rival, ctx.stops[0],
                                 "chaser", 2, one_way=False)
        self.assertEqual(game.start_state.agent, ctx.start)
        self.assertEqual(game.start_state.rival, ctx.rival)
        from part_c.game import rival_alpha_beta, rival_minimax
        minimax_result = rival_minimax(game, game.start_state, depth=2)
        alpha_beta_result = rival_alpha_beta(game, game.start_state, depth=2)
        self.assertEqual(minimax_result.value, alpha_beta_result.value)
        self.assertIn(minimax_result.move,
                      dict(game.legal_moves(game.start_state.rival)))

    def test_mission_control_shows_simulation_controls_and_live_metrics(self):
        ctx = build_context()
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), patch("ui.pages.draw"):
            rendered_columns = []
            def columns(count):
                values = [MagicMock(__enter__=lambda self: self, __exit__=lambda *args: False)
                          for _ in range(count)]
                rendered_columns.extend(values)
                for value in values:
                    value.button.return_value = False
                    value.slider.side_effect = lambda label, *args, **kwargs: {
                        "Rival search depth": int(INSTANCE["adversary_search_depth"]),
                        "Fog radius": int(INSTANCE.get("fog_radius_assumption", 4)),
                        "Slip probability": float(INSTANCE["slip_probability"]),
                        "Simulation speed (ticks per second)": 3,
                    }[label]
                return values
            fake_st.columns.side_effect = columns
            fake_st.checkbox.side_effect = [True, True, True]
            fake_st.selectbox.side_effect = ["A*", "chaser"]
            fake_st.radio.return_value = "Official Instance"
            fake_st.session_state = TestSessionState()
            fake_st.fragment.side_effect = lambda **kwargs: lambda function: function
            mission_control(ctx)
        rendered_metrics = repr([column.metric.call_args_list for column in rendered_columns])
        self.assertIn(str(ctx.start), rendered_metrics)
        self.assertIn(f"({int(ctx.rival[0])}, {int(ctx.rival[1])})", rendered_metrics)
        self.assertIn("Deliveries", rendered_metrics)
        button_calls = repr([column.button.call_args_list for column in rendered_columns])
        self.assertIn("Step", button_calls)
        self.assertIn("Play", button_calls)
        self.assertIn("mission_state", fake_st.session_state)

    def test_rival_intelligence_renders_real_minimax_and_alpha_beta_analysis(self):
        ctx = build_context()
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"):
            rendered_columns = []
            fake_st.session_state = TestSessionState(
                rival_snapshot={
                    "grid": ctx.grid, "start": ctx.start, "stops": ctx.stops,
                    "instance_id": INSTANCE_ID, "rival_start": ctx.rival,
                    "one_way": False, "rival_type": "chaser",
                    "depth_limit": 3, "slip": .11, "fog": False,
                },
                mission_state={"agent": ctx.start, "rival": ctx.rival,
                               "previous_rival": None, "delivered": set(),
                               "replans": 0})
            fake_st.slider.side_effect = lambda label, *args, **kwargs: (
                float(INSTANCE["slip_probability"]) if kwargs.get("key") == "mission_slip"
                else kwargs.get("max_value", args[1] if len(args) > 1 else kwargs.get("value", 2)))
            fake_st.selectbox.return_value = "chaser"
            def columns(count):
                values = [MagicMock() for _ in range(count)]
                rendered_columns.extend(values)
                return values
            fake_st.columns.side_effect = columns
            rival_intelligence(ctx)
        fake_st.tabs.assert_not_called()
        headings = repr(fake_st.subheader.call_args_list)
        self.assertIn("Minimax", headings)
        self.assertIn("Alpha-Beta", headings)
        metrics = repr([column.metric.call_args_list for column in rendered_columns])
        self.assertIn("Nodes explored", metrics)
        self.assertIn("Nodes pruned", metrics)
        self.assertIn("Execution", metrics)
        self.assertGreaterEqual(fake_st.line_chart.call_count, 2)
        node_chart = fake_st.line_chart.call_args_list[0].args[0]
        self.assertEqual(set(node_chart[0]) >= {"depth", "Minimax", "Alpha-Beta"}, True)
        self.assertTrue(any(row["Minimax"] != row["Alpha-Beta"] for row in node_chart))
        headings = repr(fake_st.markdown.call_args_list)
        self.assertIn("Selected optimal decision path", headings)
        svg_calls = [call for call in fake_st.markdown.call_args_list
                     if "<svg" in str(call.args[0])]
        self.assertEqual(len(svg_calls), 2)
        self.assertIn("MAX", str(svg_calls[0].args[0]))
        self.assertIn("MIN", str(svg_calls[0].args[0]))
        self.assertIn("alpha=", str(svg_calls[1].args[0]))

    def test_mission_play_step_and_reset_keep_distinct_behaviors(self):
        ctx = build_context()

        def no_route(problem):
            return SimpleNamespace(found=False, nodes_expanded=0,
                                   runtime_seconds=0.001, cost=float("inf"), path=[],
                                   algorithm="A*")

        planners = dict(__import__("ui.backend", fromlist=["PLANNERS"]).PLANNERS)
        planners["A*"] = no_route
        for clicked in ("Step", "Play", "Reset"):
            with self.subTest(button=clicked), \
                    patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                    patch("ui.pages.draw"), patch("ui.mission.PLANNERS", planners):
                def columns(count):
                    values = [MagicMock() for _ in range(count)]
                    for column in values:
                        column.button.side_effect = lambda label, **kwargs: label == clicked
                        column.checkbox.side_effect = lambda label, value=False, **kwargs: value
                        column.selectbox.side_effect = lambda label, *args, **kwargs: (
                            "A*" if label == "Planner" else "chaser")
                        column.slider.side_effect = lambda label, *args, **kwargs: {
                            "Rival search depth": int(INSTANCE["adversary_search_depth"]),
                            "Fog radius": int(INSTANCE.get("fog_radius_assumption", 4)),
                            "Slip probability": 0.0,
                            "Simulation speed (ticks per second)": 3,
                        }[label]
                    return values
                fake_st.columns.side_effect = columns
                fake_st.session_state = TestSessionState()
                fake_st.radio.return_value = "Official Instance"
                fake_st.selectbox.side_effect = ["A*", "chaser"]
                fake_st.fragment.side_effect = lambda **kwargs: lambda function: function
                mission_control(ctx)
                mission_state = fake_st.session_state["mission_state"]
                if clicked == "Reset":
                    self.assertEqual(mission_state["agent"], ctx.start)
                    self.assertIsNone(mission_state["last_search"])
                elif clicked == "Step":
                    self.assertFalse(mission_state["last_search"]["found"])
                    self.assertEqual(mission_state["status"], "Failed")
                else:
                    self.assertTrue(mission_state["running"])
                    self.assertIsNone(mission_state["last_search"])

    def test_pause_stops_the_tick_loop(self):
        ctx = build_context()
        selected = {"button": "Play"}
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                patch("ui.pages.draw"):
            def columns(count):
                values = [MagicMock() for _ in range(count)]
                for column in values:
                    column.button.side_effect = lambda label, **kwargs: label == selected["button"]
                    column.checkbox.side_effect = lambda label, value=False, **kwargs: value
                    column.selectbox.side_effect = lambda label, *args, **kwargs: (
                        "A*" if label == "Planner" else "chaser")
                    column.slider.side_effect = lambda label, *args, **kwargs: {
                        "Rival search depth": int(INSTANCE["adversary_search_depth"]),
                        "Fog radius": int(INSTANCE.get("fog_radius_assumption", 4)),
                        "Slip probability": 0.0,
                        "Simulation speed (ticks per second)": 3,
                    }[label]
                return values
            fake_st.columns.side_effect = columns
            fake_st.session_state = TestSessionState()
            fake_st.radio.return_value = "Official Instance"
            fake_st.fragment.side_effect = lambda **kwargs: lambda function: function
            mission_control(ctx)
            self.assertTrue(fake_st.session_state["running"])
            tick_before_pause = fake_st.session_state["mission_state"]["tick"]
            selected["button"] = "Pause"
            mission_control(ctx)
            self.assertFalse(fake_st.session_state["running"])
            self.assertEqual(fake_st.session_state["mission_state"]["tick"], tick_before_pause)

    def test_mission_step_uses_part_c_rival_search(self):
        grid = np.zeros((6, 6), dtype=int)
        mission_data = {"twists": [], "adversary_search_depth": 2,
                        "slip_probability": 0.0, "fog_radius_assumption": 1,
                        "adversary": "chaser"}
        fake_mission = (grid, (0, 0), [(0, 2)], "ui-step-test", mission_data)
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                patch("ui.pages.draw"), patch("ui.pages.official_mission",
                                               return_value=fake_mission), \
                patch("part_c.game.rival_alpha_beta", wraps=rival_alpha_beta) as rival_search:
            fake_st.session_state = TestSessionState()
            fake_st.radio.return_value = "Official Instance"
            fake_st.selectbox.side_effect = ["A*", "chaser"]
            def make_columns(count):
                values = [MagicMock() for _ in range(count)]
                for column in values:
                    column.button.side_effect = lambda label, **kwargs: label == "Step"
                    column.checkbox.side_effect = lambda label, value=False, **kwargs: value
                    column.selectbox.side_effect = lambda label, *args, **kwargs: (
                        "A*" if label == "Planner" else "chaser")
                    column.slider.side_effect = lambda label, *args, **kwargs: {
                        "Rival search depth": 2,
                        "Fog radius": 1,
                        "Slip probability": 0.0,
                        "Simulation speed (ticks per second)": 3,
                    }[label]
                return values
            fake_st.columns.side_effect = make_columns
            fake_st.fragment.side_effect = lambda **kwargs: lambda function: function
            mission_control(build_context())
        mission_state = fake_st.session_state["mission_state"]
        self.assertEqual(len(mission_state["path"]), 2)
        rival_search.assert_called_once()
        self.assertEqual(rival_search.call_args.kwargs["depth"], 2)


    def test_analytics_reads_generated_research_and_reports_llm_attempts(self):
        results = Path(__file__).resolve().parents[1] / "results"
        required = ("part_b_search_raw.csv", "part_c_rival_raw.csv", "part_c_games_raw.csv")
        if not all((results / name).is_file() for name in required):
            self.skipTest("run python run_all.py to generate the experiment CSVs")
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"):
            fake_st.columns.side_effect = lambda count: [MagicMock(__enter__=lambda self: self,
                                                                    __exit__=lambda *args: False)
                                                          for _ in range(count)]
            view = ["Overall"]
            fake_st.selectbox.side_effect = lambda label, options, **kwargs: (
                view[0] if label == "Research area" else options[0])
            fake_st.multiselect.side_effect = lambda label, options, default=None, **kwargs: default
            for area in ("Overall", "World", "Search", "Rival", "LLM dispatcher"):
                view[0] = area
                analytics(build_context())
            fake_st.tabs.assert_not_called()
            figures = [call.args[0] for call in fake_st.markdown.call_args_list
                       if "analytics-figure" in str(call.args[0])]
            self.assertEqual(len(figures), 1)
            self.assertIn('viewBox="0 0 1080 620"', figures[0])
            self.assertIn('style="display:block;width:100%;height:auto"', figures[0])
            displayed_tables = repr(fake_st.dataframe.call_args_list)
            self.assertIn("A*_default_heuristic", displayed_tables)
            self.assertIn("validation", repr(fake_st.selectbox.call_args_list))
            self.assertGreaterEqual(fake_st.download_button.call_count, 1)
            headings = repr(fake_st.subheader.call_args_list)
            for expected in ("Generated terrain distribution", "Six search algorithms",
                             "Minimax and Alpha-Beta", "Gemini versus direct planner"):
                self.assertIn(expected, headings)

    def test_world_model_and_route_planning_render_without_experiment_controls(self):
        ctx = build_context()
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), patch("ui.pages.draw"):
            fake_st.session_state = TestSessionState()
            fake_st.columns.side_effect = lambda count: [MagicMock(__enter__=lambda self: self,
                                                                     __exit__=lambda *args: False)
                                                           for _ in range(count if isinstance(count, int) else len(count))]
            fake_st.checkbox.return_value = True
            fake_st.slider.return_value = int(INSTANCE.get("fog_radius_assumption", 4))
            world_model(ctx)
            self.assertNotIn("Minimax", repr(fake_st.subheader.call_args_list))
            self.assertTrue(any("PEAS" in str(call) for call in fake_st.subheader.call_args_list))
            fake_st.reset_mock()
            fake_st.session_state = TestSessionState()
            fake_st.selectbox.return_value = "A*"
            fake_st.button.return_value = False
            route_planning(ctx)
            self.assertIn("Search algorithm", repr(fake_st.selectbox.call_args_list))
            self.assertNotIn("Rival behaviour", repr(fake_st.selectbox.call_args_list))

    def test_route_planning_button_runs_selected_planner_on_active_problem(self):
        ctx = build_context()
        calls = []
        def planner(problem):
            calls.append(problem)
            return SimpleNamespace(found=True, cost=3.0, nodes_expanded=4,
                                   runtime_seconds=.002, path=[problem.start])
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                patch("ui.pages.draw"), patch("ui.pages.PLANNERS", {"A*": planner}):
            fake_st.session_state = TestSessionState(route_planner="A*",
                                                      mission_oneway=False,
                                                      mission_fog=False,
                                                      mission_deadlines=True)
            fake_st.selectbox.return_value = "A*"
            fake_st.button.return_value = True
            fake_st.columns.side_effect = lambda count: [MagicMock() for _ in range(count)]
            route_planning(ctx)
            self.assertTrue(fake_st.session_state["route_planning_result"]["found"])
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0].start, ctx.start)
        self.assertEqual(calls[0].stops, tuple(ctx.stops))

    def test_assistant_command_and_submit_control_are_visible(self):
        fake_interface = MagicMock()
        fake_interface.mode = "unavailable"
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                patch("ui.pages.AEGISCommandInterface", return_value=fake_interface):
            fake_st.container.return_value.__enter__.return_value = MagicMock()
            fake_st.columns.side_effect = lambda count: [MagicMock(__enter__=lambda self: self,
                                                                    __exit__=lambda *args: False)
                                                          for _ in range(count)]
            fake_st.session_state.get.return_value = None
            fake_st.button.return_value = False
            assistant(build_context())
        self.assertEqual(fake_st.text_area.call_args.args[0], "Natural-language request")
        self.assertEqual(fake_st.text_area.call_args.kwargs["height"], 105)
        self.assertEqual(fake_st.button.call_args.args[0], "Run assistant command")
        self.assertTrue(fake_st.button.call_args.kwargs["type"] == "primary")

    def test_assistant_submit_button_executes_the_dispatcher(self):
        ctx = build_context()
        fake_interface = MagicMock()
        fake_interface.mode = "gemini_langchain"
        fake_interface.models = ["configured-model"]
        fake_interface.handle.return_value = {
            "result": {"found": False, "path": []}, "model": "configured-model", "trace": []}
        with patch("ui.pages.st") as fake_st, patch("ui.pages.hero"), \
                patch("ui.pages.AEGISCommandInterface", return_value=fake_interface):
            fake_st.session_state = TestSessionState(interface=fake_interface)
            fake_st.container.return_value.__enter__.return_value = MagicMock()
            fake_st.columns.side_effect = lambda count: [MagicMock() for _ in range(count)]
            fake_st.text_area.return_value = "deliver to the first stop"
            fake_st.button.return_value = True
            assistant(ctx)
        fake_interface.handle.assert_called_once_with("deliver to the first stop")

    def test_button_styles_force_readable_foreground_and_background(self):
        with patch("ui.components.st") as fake_st:
            inject_styles()
        style = fake_st.markdown.call_args.args[0]
        self.assertIn("color:var(--ink) !important", style)
        self.assertIn("background:var(--orange) !important", style)
        self.assertIn("focus-visible", style)
        self.assertIn("Fraunces", style)
        self.assertIn("[data-testid=\"stRadio\"] p", style)
        self.assertIn("font-size:.9rem !important", style)


if __name__ == "__main__":
    unittest.main()
