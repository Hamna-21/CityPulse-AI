import unittest

from part_c.game import (DEFAULT_WEIGHTS, ReducedDeliveryGame, alpha_beta,
                         minimax, render_move_svg, rival_alpha_beta,
                         rival_minimax)
from experiments.part_c_adversarial import simulate


class PartCTests(unittest.TestCase):
    def setUp(self):
        cells = {(r, c) for r in range(4) for c in range(4)}
        self.game = ReducedDeliveryGame(cells, (3, 0), (0, 3), [(0, 0)], horizon=8)

    def test_more_rival_mobility_lowers_agent_score(self):
        cells = {(r, c) for r in range(4) for c in range(4)}
        weights = {key: 0.0 for key in DEFAULT_WEIGHTS}
        weights["rival_mobility"] = -1.5
        scores = []
        for rival in ((0, 3), (1, 2)):
            game = ReducedDeliveryGame(cells, (3, 0), rival, [(0, 0)], weights=weights)
            features = game.evaluation_features(game.start_state)
            self.assertGreater(features["rival_mobility"], 0)
            score = game.evaluation(game.start_state)
            self.assertEqual(score, sum(weights[k] * v for k, v in features.items()))
            scores.append(score)
        self.assertLess(scores[1], scores[0])

    def test_alpha_beta_matches_minimax_value(self):
        for depth in range(2, 6):
            mm = minimax(self.game, depth=depth)
            ab = alpha_beta(self.game, depth=depth)
            self.assertEqual(mm.value, ab.value)

    def test_alpha_beta_orders_and_prunes(self):
        mm = minimax(self.game, depth=5)
        ab = alpha_beta(self.game, depth=5)
        self.assertGreaterEqual(mm.stats.nodes, ab.stats.nodes)
        self.assertGreaterEqual(ab.stats.cutoffs, 0)
        self.assertTrue(ab.candidates)
        self.assertGreater(ab.stats.cutoffs, 0)

    def test_search_trace_records_max_min_leaves_and_skipped_branches(self):
        decision = alpha_beta(self.game, depth=5, trace=True)
        actors = {node["actor"] for node in decision.stats.tree}
        kinds = {node["kind"] for node in decision.stats.tree}
        self.assertIn("MAX", actors)
        self.assertIn("MIN", actors)
        self.assertIn("leaf", kinds)
        self.assertIn("pruned", kinds)
        self.assertEqual(decision.stats.pruned_branches,
                         sum(node["kind"] == "pruned" for node in decision.stats.tree))
        self.assertGreaterEqual(decision.runtime_seconds, 0.0)

    def test_rival_trace_is_from_real_search_and_marks_the_selected_path(self):
        decision = rival_alpha_beta(self.game, self.game.start_state,
                                    depth=4, trace=True)
        nodes = {node["id"]: node for node in decision.stats.tree}
        self.assertEqual(nodes[0]["actor"], "MIN")
        self.assertTrue(decision.stats.selected_path)
        self.assertEqual(decision.stats.selected_path[0], 0)
        self.assertTrue(all(nodes[node_id]["principal"]
                            for node_id in decision.stats.selected_path))
        self.assertEqual(nodes[nodes[0]["best_child"]]["action"], decision.move)
        for parent_id, child_id in zip(decision.stats.selected_path,
                                       decision.stats.selected_path[1:]):
            self.assertEqual(nodes[child_id]["parent"], parent_id)
        self.assertTrue(any(node["kind"] == "leaf" and node["score"] is not None
                            for node in decision.stats.tree))
        pruned = [node for node in decision.stats.tree if node["kind"] == "pruned"]
        self.assertTrue(pruned)
        self.assertTrue(all("alpha" in node and "beta" in node for node in pruned))

    def test_evaluation_has_rival_features_and_svg_visualization(self):
        decision = alpha_beta(self.game, depth=3)
        self.assertNotEqual(self.game.evaluation(self.game.start_state), 0)
        path = "outputs/test_part_c_moves.svg"
        render_move_svg(self.game, self.game.start_state, decision, path)
        with open(path, encoding="utf-8") as stream:
            text = stream.read()
        self.assertIn("<svg", text)
        self.assertIn("#1976d2", text)

    def test_evaluation_exposes_five_weighted_features(self):
        features = self.game.evaluation_features(self.game.start_state)
        self.assertEqual(set(features), set(DEFAULT_WEIGHTS))
        self.assertEqual(len(features), 5)
        self.assertEqual(self.game.evaluation(self.game.start_state),
                         sum(DEFAULT_WEIGHTS[key] * value for key, value in features.items()))

    def test_rival_minimax_and_alpha_beta_agree_and_choose_legal_moves(self):
        mm = rival_minimax(self.game, self.game.start_state, depth=4)
        ab = rival_alpha_beta(self.game, self.game.start_state, depth=4)
        self.assertEqual(mm.value, ab.value)
        self.assertIn(ab.move, dict(self.game.legal_moves(self.game.start_state.rival)))

    def test_one_way_game_moves_only_over_directed_edges(self):
        edges = {((3, 0), (2, 0)), ((2, 0), (2, 1)),
                 ((0, 3), (1, 3)), ((1, 3), (2, 3))}
        game = ReducedDeliveryGame({(r,c) for r in range(4) for c in range(4)},
                                   (3,0),(0,3),[(0,0)],allowed_edges=edges)
        self.assertIn(("up", (2,0)), game.legal_moves((3,0)))
        self.assertNotIn(("down", (3,0)), game.legal_moves((2,0)))

    def test_slip_simulation_counts_unexpected_move_and_replan(self):
        cells = {(r,c) for r in range(3) for c in range(3)}
        game = ReducedDeliveryGame(cells,(2,0),(0,2),[(0,0)],horizon=4)
        result = simulate(game,depth=2,slip_probability=1.0,seed=0)
        self.assertGreater(result["slips"],0)
        self.assertEqual(result["slips"],result["replans"])
        self.assertGreater(result["move_attempts"],0)


if __name__ == "__main__":
    unittest.main()
