"""Part C adversarial delivery game and from-scratch game-tree search."""
from __future__ import annotations

from dataclasses import dataclass, field
from math import sqrt
from pathlib import Path
from time import perf_counter
from typing import Iterable

Cell = tuple[int, int]
PASS = "wait"
MOVES = ((-1, 0, "up"), (1, 0, "down"), (0, -1, "left"),
         (0, 1, "right"), (0, 0, PASS))
DEFAULT_WEIGHTS = {
    "delivery_progress": 100.0,
    "target_distance": -2.0,
    "rival_separation": 3.0,
    "agent_mobility": 1.0,
    "rival_mobility": -1.5,
}


@dataclass(frozen=True)
class GameState:
    agent: Cell
    rival: Cell
    target_index: int
    ply: int = 0


@dataclass
class SearchStats:
    nodes: int = 0
    cutoffs: int = 0
    pruned_branches: int = 0
    max_depth_reached: int = 0
    tree: list[dict] = field(default_factory=list)
    selected_path: list[int] = field(default_factory=list)


@dataclass
class Decision:
    move: str
    value: float
    candidates: list[tuple[str, float]]
    stats: SearchStats
    algorithm: str
    depth: int
    runtime_seconds: float = 0.0


class ReducedDeliveryGame:
    """Small deterministic game used by planning and stochastic execution.

    The agent moves first. After an agent move, the rival chooses a move.
    Reaching the target advances delivery. A collision is a loss for the
    agent. Delivery of all targets is a win. A depth limit produces a draw.
    """

    def __init__(self, passable: Iterable[Cell], start: Cell, rival_start: Cell,
                 targets: Iterable[Cell], horizon=12, allowed_edges=None,
                 weights=None, rival_type="chaser", cell_costs=None):
        self.passable = frozenset(tuple(x) for x in passable)
        self.targets = tuple(tuple(x) for x in targets)
        self.horizon = int(horizon)
        self.allowed_edges = (None if allowed_edges is None else
                              frozenset((tuple(a), tuple(b)) for a, b in allowed_edges))
        self.weights = dict(DEFAULT_WEIGHTS if weights is None else weights)
        if set(self.weights) != set(DEFAULT_WEIGHTS):
            raise ValueError("weights must define all five evaluation features")
        if rival_type not in {"chaser", "blocker", "interceptor"}:
            raise ValueError("unsupported rival type")
        self.rival_type = rival_type
        self.cell_costs = {tuple(cell): float(cost) for cell, cost in (cell_costs or {}).items()}
        self._target_distance_cache = {}
        self.start_state = GameState(tuple(start), tuple(rival_start), 0, 0)
        if self.start_state.agent not in self.passable or self.start_state.rival not in self.passable:
            raise ValueError("start positions must be passable")

    def legal_moves(self, position: Cell):
        moves = []
        for dr, dc, name in MOVES:
            nxt = (position[0] + dr, position[1] + dc)
            if nxt == position:
                moves.append((name, nxt))
            elif nxt in self.passable and (self.allowed_edges is None or
                                           (tuple(position), nxt) in self.allowed_edges):
                moves.append((name, nxt))
        return moves

    def move(self, state: GameState, actor: str, action: str):
        source = state.agent if actor == "agent" else state.rival
        options = dict(self.legal_moves(source))
        nxt = options.get(action, source)
        if actor == "agent":
            index = state.target_index
            if index < len(self.targets) and nxt == self.targets[index]:
                index += 1
            return GameState(nxt, state.rival, index, state.ply + 1)
        return GameState(state.agent, nxt, state.target_index, state.ply)

    def terminal_value(self, state: GameState):
        if state.agent == state.rival:
            return -1.0
        if state.target_index == len(self.targets):
            return 1.0
        if state.ply >= self.horizon:
            return 0.0
        return None

    def rival_successors(self, state: GameState):
        for action, _ in self.legal_moves(state.rival):
            yield action, self.move(state, "rival", action)

    def after_agent_move(self, state: GameState, action: str):
        moved = self.move(state, "agent", action)
        if self.terminal_value(moved) is not None:
            return [(PASS, moved)]
        return list(self.rival_successors(moved))

    def _distance(self, a: Cell, b: Cell):
        return abs(a[0] - b[0]) + abs(a[1] - b[1])

    def _distance_to_target(self, source: Cell, target: Cell):
        """Shortest directed step distance in the reduced legal-move graph."""
        key = (tuple(source), tuple(target))
        if key in self._target_distance_cache:
            return self._target_distance_cache[key]
        frontier = [(tuple(source), 0)]
        seen = {tuple(source)}
        found = len(self.passable) + 1
        while frontier:
            cell, distance = frontier.pop(0)
            if cell == target:
                found = distance
                break
            for _, neighbor in self.legal_moves(cell):
                if neighbor != cell and neighbor not in seen:
                    seen.add(neighbor)
                    frontier.append((neighbor, distance + 1))
        self._target_distance_cache[key] = found
        return found

    def evaluation(self, state: GameState):
        """Weighted five-feature score from the delivery agent's perspective."""
        terminal = self.terminal_value(state)
        if terminal is not None:
            return terminal * 1000.0
        target = self.targets[state.target_index] if state.target_index < len(self.targets) else state.agent
        separation = self._distance(state.rival, state.agent)
        if self.rival_type == "blocker":
            separation = (self._distance(state.rival, target) -
                          self._distance(state.agent, target))
        elif self.rival_type == "interceptor":
            midpoint = (state.agent[0] + (target[0] - state.agent[0]) // 2,
                        state.agent[1] + (target[1] - state.agent[1]) // 2)
            separation = self._distance(state.rival, midpoint)
        features = {
            "delivery_progress": state.target_index / max(1, len(self.targets)),
            "target_distance": self._distance_to_target(state.agent, target),
            "rival_separation": separation,
            "agent_mobility": len(self.legal_moves(state.agent)),
            "rival_mobility": len(self.legal_moves(state.rival)),
        }
        return sum(self.weights[key] * value for key, value in features.items())

    def evaluation_features(self, state: GameState):
        if self.terminal_value(state) is not None:
            return {key: 0.0 for key in DEFAULT_WEIGHTS}
        target = self.targets[state.target_index] if state.target_index < len(self.targets) else state.agent
        separation = self._distance(state.rival, state.agent)
        if self.rival_type == "blocker":
            separation = (self._distance(state.rival, target) -
                          self._distance(state.agent, target))
        elif self.rival_type == "interceptor":
            midpoint = (state.agent[0] + (target[0] - state.agent[0]) // 2,
                        state.agent[1] + (target[1] - state.agent[1]) // 2)
            separation = self._distance(state.rival, midpoint)
        return {
            "delivery_progress": state.target_index / max(1, len(self.targets)),
            "target_distance": self._distance_to_target(state.agent, target),
            "rival_separation": separation,
            "agent_mobility": len(self.legal_moves(state.agent)),
            "rival_mobility": len(self.legal_moves(state.rival)),
        }

    def movement_cost(self, cell):
        return self.cell_costs.get(tuple(cell), 1.0)

    def ordered_agent_moves(self, state: GameState):
        return sorted(self.legal_moves(state.agent),
                      key=lambda item: (-self.evaluation(self.move(state, "agent", item[0])),
                                        item[0]))

    def ordered_rival_moves(self, state: GameState):
        return sorted(self.legal_moves(state.rival),
                      key=lambda item: (self.evaluation(self.move(state, "rival", item[0])),
                                        item[0]))


def minimax(game: ReducedDeliveryGame, state=None, depth=4, trace=False):
    return _search(game, state or game.start_state, depth, False, False,
                   capture_tree=trace)


def alpha_beta(game: ReducedDeliveryGame, state=None, depth=4, trace=False):
    return _search(game, state or game.start_state, depth, True, True,
                   capture_tree=trace)


def rival_minimax(game: ReducedDeliveryGame, state, depth=4, trace=False):
    return _search(game, state, depth, False, False, root_actor="rival",
                   capture_tree=trace)


def rival_alpha_beta(game: ReducedDeliveryGame, state, depth=4, trace=False):
    return _search(game, state, depth, True, True, root_actor="rival",
                   capture_tree=trace)


def _search(game, root, depth, pruning, ordering, root_actor="agent", capture_tree=False):
    started = perf_counter()
    stats = SearchStats()

    def add_tree_node(parent_id, actor, remaining, state, action=None, kind="node",
                      score=None, alpha=None, beta=None):
        if not capture_tree:
            return None
        node_id = len(stats.tree)
        stats.tree.append({"id": node_id, "parent": parent_id, "actor": actor,
                           "remaining": remaining, "action": action, "kind": kind,
                           "score": score, "agent": state.agent, "rival": state.rival,
                           "alpha": alpha, "beta": beta, "best_child": None,
                           "principal": False})
        return node_id

    def value(state, remaining, maximizing, alpha, beta, parent_id=None, action=None):
        stats.nodes += 1
        stats.max_depth_reached = max(stats.max_depth_reached, depth - remaining)
        actor = "MAX" if maximizing else "MIN"
        node_id = add_tree_node(parent_id, actor, remaining, state, action,
                                alpha=alpha, beta=beta)
        terminal = game.terminal_value(state)
        if terminal is not None or remaining == 0:
            score = game.evaluation(state)
            if capture_tree:
                stats.tree[node_id]["kind"] = "leaf"
                stats.tree[node_id]["score"] = score
                stats.tree[node_id]["alpha_after"] = alpha
                stats.tree[node_id]["beta_after"] = beta
            return score
        if maximizing:
            best = -float("inf")
            best_child_id = None
            moves = game.ordered_agent_moves(state) if ordering else game.legal_moves(state.agent)
            for index, (move_name, _) in enumerate(moves):
                child = game.move(state, "agent", move_name)
                child_id = len(stats.tree) if capture_tree else None
                score = value(child, remaining - 1, False, alpha, beta,
                              node_id, move_name)
                if score > best:
                    best, best_child_id = score, child_id
                if pruning:
                    alpha = max(alpha, best)
                    if beta <= alpha:
                        stats.cutoffs += 1
                        skipped = moves[index + 1:]
                        stats.pruned_branches += len(skipped)
                        for skipped_name, _ in skipped:
                            add_tree_node(node_id, "PRUNED", remaining - 1,
                                          game.move(state, "agent", skipped_name),
                                          skipped_name, "pruned", alpha=alpha, beta=beta)
                        break
            if capture_tree:
                stats.tree[node_id]["score"] = best
                stats.tree[node_id]["best_child"] = best_child_id
                stats.tree[node_id]["alpha_after"] = alpha
                stats.tree[node_id]["beta_after"] = beta
            return best
        best = float("inf")
        best_child_id = None
        moves = game.ordered_rival_moves(state) if ordering else game.legal_moves(state.rival)
        for index, (move_name, _) in enumerate(moves):
            child = game.move(state, "rival", move_name)
            child_id = len(stats.tree) if capture_tree else None
            score = value(child, remaining - 1, True, alpha, beta,
                          node_id, move_name)
            if score < best:
                best, best_child_id = score, child_id
            if pruning:
                beta = min(beta, best)
                if beta <= alpha:
                    stats.cutoffs += 1
                    skipped = moves[index + 1:]
                    stats.pruned_branches += len(skipped)
                    for skipped_name, _ in skipped:
                        add_tree_node(node_id, "PRUNED", remaining - 1,
                                      game.move(state, "rival", skipped_name),
                                      skipped_name, "pruned", alpha=alpha, beta=beta)
                    break
        if capture_tree:
            stats.tree[node_id]["score"] = best
            stats.tree[node_id]["best_child"] = best_child_id
            stats.tree[node_id]["alpha_after"] = alpha
            stats.tree[node_id]["beta_after"] = beta
        return best

    candidates = []
    if root_actor == "rival":
        moves = game.ordered_rival_moves(root) if ordering else game.legal_moves(root.rival)
    else:
        moves = game.ordered_agent_moves(root) if ordering else game.legal_moves(root.agent)
    root_id = add_tree_node(None, "MIN" if root_actor == "rival" else "MAX",
                            depth, root, alpha=-float("inf"), beta=float("inf"))
    if game.terminal_value(root) is not None or depth <= 0 or not moves:
        return Decision(PASS, game.evaluation(root), [], stats,
                        "Alpha-Beta" if pruning else "Minimax", depth,
                        perf_counter() - started)
    stats.nodes = 1
    for action, _ in moves:
        child = game.move(root, root_actor, action)
        child_id = len(stats.tree) if capture_tree else None
        next_maximizing = root_actor == "rival"
        score = value(child, depth - 1, next_maximizing,
                      -float("inf"), float("inf"), root_id, action)
        candidates.append((action, score))
    key = lambda item: (item[1], item[0] != PASS, item[0])
    chosen, score = (min(candidates, key=key) if root_actor == "rival"
                     else max(candidates, key=key))
    if capture_tree:
        stats.tree[root_id]["score"] = score
        stats.tree[root_id]["best_child"] = next(
            node["id"] for node in stats.tree
            if node["parent"] == root_id and node["action"] == chosen
        )
        node_by_id = {node["id"]: node for node in stats.tree}
        cursor = root_id
        while cursor is not None:
            stats.selected_path.append(cursor)
            node = node_by_id[cursor]
            node["principal"] = True
            cursor = node.get("best_child")
    return Decision(chosen, score, candidates, stats,
                    "Alpha-Beta" if pruning else "Minimax", depth,
                    perf_counter() - started)


def confidence_interval(rate, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    denominator = 1.0 + z * z / n
    center = (rate + z * z / (2.0 * n)) / denominator
    margin = z * sqrt(rate * (1.0 - rate) / n + z * z / (4.0 * n * n)) / denominator
    return max(0.0, center - margin), min(1.0, center + margin)


def render_move_svg(game, state, decision, path: str | Path,
                    group_stamp="", instance_id=""):
    """Write a dependency-free SVG showing candidate and selected moves."""
    if not group_stamp or not instance_id:
        from config import GROUP_STAMP, INSTANCE_ID
        group_stamp = group_stamp or GROUP_STAMP
        instance_id = instance_id or INSTANCE_ID
    rows = max(r for r, _ in game.passable) + 1
    cols = max(c for _, c in game.passable) + 1
    size = 44; width, height = cols * size, rows * size
    footer = 30 if group_stamp or instance_id else 0
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height + footer}">']
    for r in range(rows):
        for c in range(cols):
            fill = "#f2f2f2" if (r, c) in game.passable else "#333333"
            parts.append(f'<rect x="{c*size}" y="{r*size}" width="{size}" height="{size}" fill="{fill}" stroke="#bbbbbb"/>')
    for action, _ in decision.candidates:
        target = dict(game.legal_moves(state.agent)).get(action, state.agent)
        x1, y1 = state.agent[1] * size + size // 2, state.agent[0] * size + size // 2
        x2, y2 = target[1] * size + size // 2, target[0] * size + size // 2
        color = "#1976d2" if action == decision.move else "#90caf9"
        parts.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="{5 if action == decision.move else 2}"/>')
    for pos, color in ((state.agent, "#2e7d32"), (state.rival, "#c62828")):
        parts.append(f'<circle cx="{pos[1]*size+size//2}" cy="{pos[0]*size+size//2}" r="12" fill="{color}"/>')
    for target in game.targets[state.target_index:]:
        parts.append(f'<circle cx="{target[1]*size+size//2}" cy="{target[0]*size+size//2}" r="8" fill="#ffb300"/>')
    if footer:
        parts.append(f'<text x="5" y="{height+14}" font-size="10" fill="#26352f">{group_stamp} | instance_id: {instance_id}</text>')
    parts.append("</svg>")
    Path(path).write_text("".join(parts), encoding="utf-8")
