from dataclasses import dataclass
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from part_b.search import DeliveryProblem, a_star

@dataclass
class RoutePlan:
    path: list[tuple[int,int]]
    cost: float
    found: bool
    explanation: str

def plan(start, goals, grid, terrain_cost, risk=None):
    goals = [tuple(g) for g in goals]
    weighted = dict(terrain_cost)
    multiplier = 1 + (sum(risk or []) / max(1, len(risk or [])))
    weighted = {k: v * multiplier for k, v in weighted.items()}
    position = tuple(start); full=[]; total=0.0
    for goal in goals:
        problem=DeliveryProblem(grid, position, [goal], weighted)
        result=a_star(problem)
        if not result.found:
            return RoutePlan(full, float('inf'), False, f'No feasible route exists from {position} to {goal}.')
        full.extend(result.path if not full else result.path[1:]); total += result.cost; position=goal
    reason='risk-aware cost' if risk else 'shortest terrain-weighted cost'
    return RoutePlan(full,total,True,f'Selected this route using the OEL A* planner and {reason}; all obstacles were respected.')

def cost(a,b,grid,terrain_cost):
    if abs(a[0]-b[0])+abs(a[1]-b[1]) != 1: return float('inf')
    return float(terrain_cost.get('road',1)) if grid[b] >= 0 else float('inf')
