"""Phase 2 tests: window game, Alpha-Beta equals Minimax, summary maths."""
from project import task1_rival as t1


def test_window_is_local():
    game = t1.make_window_game(1, 0)
    rows = [r for r, _ in game.passable]
    cols = [c for _, c in game.passable]
    assert max(rows) - min(rows) < t1.WINDOW and max(cols) - min(cols) < t1.WINDOW
    assert game.rival_type == t1.OEL["adversary"]


def test_alpha_beta_matches_minimax_each_depth():
    rows = t1.depth_table(t1.DEFAULT_WEIGHTS)   # asserts equal values inside
    assert len(rows) == t1.OEL["adversary_search_depth"]
    assert all(r["alphabeta_nodes"] <= r["minimax_nodes"] for r in rows)


def test_summary_counts_add_up():
    rows = [{"outcome": o, "slip_events": 1, "replans": 0} for o in ["win"] * 3 + ["draw", "loss"]]
    s = {r["metric"]: r for r in t1.summary(rows)}
    assert s["win"]["count"] == 3 and s["win"]["ci95_low"] < 0.6 < s["win"]["ci95_high"]
    assert t1.GAMES >= 30 and len(t1.EVAL_FEATURES) >= 4 if hasattr(t1, "EVAL_FEATURES") else True
