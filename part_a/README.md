# Part A: World Model and Agent Formalisation

This document describes only Part A of AEGIS. The actual world is created by
`make_instance(CMS_IDS)` in the root `config.py`. Part A checks the generated
grid against the dimensions and fields supplied by that instance, and rejects
an invalid grid, missing assigned twist, or invalid start/stop. It does not
load `data/instance.json`, a ZIP file, or a synthetic fallback.

Run Part A and create its evidence with:

```powershell
python -m part_a.run
```

## A1. World Representation

The checked instance is `64409bfc`, generated from the four CMS IDs in
`common.py`. Its grid is 38 by 38. The actual start, three stops, terrain-cost
map, obstacle density, adversary type, slip probability, search depth, and
twists are read from `config.INSTANCE` and `config.GRID` at runtime.

| Instance field | Runtime source | How Part A verifies it |
| --- | --- | --- |
| Grid dimensions and terrain | `config.GRID`, `INSTANCE["grid_size"]` | Shape and terrain codes are checked |
| Obstacles | Grid value `-1` | Counted separately; not traversable |
| Start and three stops | `INSTANCE["start"]`, `INSTANCE["delivery_stops"]` | Each must be in bounds and passable |
| Rival | `INSTANCE["adversary"]` | The generator supplies rival type, not rival location |
| Rival demo location | Derived by `rival_cell_by_rule` | Free cell farthest from start by Manhattan distance; row and column order break ties |
| Other parameters | `INSTANCE` | Printed and saved in the world summary |

`oel_instance.py` remains the source of generated values. The rival location
is explicitly a presentation rule because the generator does not provide a
rival coordinate.

## A2. NumPy Cost Map

`world/grid.py` contains two equivalent conversions. The vectorized version
uses NumPy equality masks for each terrain code. Every obstacle receives
positive infinity, which makes its cost unusable by cost-based search. The
loop version applies the same mapping one cell at a time. `part_a.py` checks
the complete output arrays for equality before reporting benchmark results.

| Grid value | Terrain | Cost source |
| --- | --- | --- |
| -1 | Obstacle | Infinite, blocked |
| 0 | Road | `INSTANCE["terrain_cost"]["road"]` |
| 1 | Grass | `INSTANCE["terrain_cost"]["grass"]` |
| 2 | Mud | `INSTANCE["terrain_cost"]["mud"]` |
| 3 | Ford | `INSTANCE["terrain_cost"]["ford"]` |

## A3. Performance Benchmark

`part_a.py` warms both functions, then times seven samples of 30 calls per
implementation with `time.perf_counter`. It calculates the median time per
call and speed-up as Python-loop time divided by NumPy time. These are measured
values, not constants. Results are written to
`results/part_a/cost_map_benchmark.csv`; a comparison SVG is written to
`results/part_a/cost_map_benchmark.svg`. Both identify the instance and group.
Benchmark timings vary by computer and load.

## A4. PEAS

| Element | AEGIS delivery agent |
| --- | --- |
| Performance | Deliver all three parcels, avoid illegal moves, and minimize terrain movement cost while recovering from slips. |
| Environment | The generated grid with four terrain types and obstacles, fog, directed streets, stochastic movement, and the generated chaser rival. |
| Actuators | Move to an adjacent cell, complete a delivery on arrival, and request a new route after a movement outcome. |
| Sensors | Current position; terrain and obstacles within local visibility; delivery progress; and rival state supplied by the game simulator. |

## A5. Agent Classification

| Agent | Goal-based | Utility-based | Model-based | Learning |
| --- | --- | --- | --- | --- |
| Delivery agent | Yes. It must reach all generated stops. | Yes. Terrain cost ranks valid delivery plans. | Yes. It plans over a grid and tracks cells it has observed. | No. It does not learn or update a policy from experience. |
| Chaser rival | Yes. Its objective is to pursue or intercept the delivery agent. | Yes. Its adversarial evaluation scores candidate states. | Yes. Minimax search uses a reduced representation of the world. | No. Its evaluation rules are fixed during a run. |
| Overall system | Delivery and pursuit objectives are explicit. | Search costs and adversarial scores guide choices. | Both agents use state models and search. | No learning component is implemented. |

The delivery task combines goal-based planning with utility through path cost.
Calling it only goal-based would omit the cost trade-off. Calling it a
learning agent would be inaccurate.

## A6. Environment Classification

| Property | Classification | Reason in this model |
| --- | --- | --- |
| Observability | Partially observable | Fog reveals only cells within the assumed sensing radius. |
| Transition | Stochastic | The generated slip probability can move the agent to another legal neighbor. Search itself plans deterministic intended moves. |
| Episodes | Sequential | Each action changes position, delivery progress, and later decisions. |
| Change over time | Dynamic during execution | Agent and rival positions and the agent's knowledge change. The terrain map itself is static. |
| State space | Discrete | Cells, actions, terrain labels, stops, and deliveries are discrete. |
| Agents | Multi-agent | The instance includes a chaser rival acting in the same world. |

## A7. Assigned Twists

The generated instance assigns `fog_partial_observability` and
`one_way_streets`. Spreading flood is not an assigned twist in this instance
and is not described as one here.

### Fog and partial observability

`part_a/environment.py` maintains the set of known cells. The sensor returns
the true grid only within a Chebyshev radius of four cells. The generator does
not specify a radius, so four is a named Part A modeling assumption. Unknown
cells are optimistically treated as cheapest passable terrain. Unknown
obstacles are therefore initially assumed clear. The planner uses this belief
grid only. The simulator checks every attempted move against the real grid,
reveals newly visible cells, and replans after each move. A rejected move
cannot pass through an obstacle.

### One-way streets

`world/transitions.py` derives directed edges from the instance ID and
coordinates using SHA-256. The generator specifies the twist but not how its
street directions are placed. To keep every delivery reachable, the code adds
forward shortest-path corridors from the start through stops in their
generated order. This is deterministic for an instance. Both planning and
simulation receive the same directed-edge set. Reverse movement is allowed
only if its reverse edge exists.

## A8. Agent Architecture

| Architecture | What it does | Fit for AEGIS |
| --- | --- | --- |
| Simple reflex | Chooses an action from the current percept only. | Insufficient. It cannot reliably sequence three stops, retain fog discoveries, or plan around directed streets and a rival. |
| Model-based | Maintains an internal world estimate as percepts arrive. | Needed for known-cell tracking and replanning. |
| Goal-based | Searches for actions that reach delivery goals. | Needed to complete every stop. |
| Utility-based | Scores outcomes such as route cost and adversarial risk. | Useful to choose among valid routes and rival moves. |
| Learning | Improves a policy from experience. | Not implemented in this project. |

AEGIS is best described as a model-based, goal-based delivery planner with
cost-based utility, paired with a model-based adversarial rival. Simple reflex
rules may be used for local movement safeguards, but they do not solve the
whole task.

## A9. Testing and Evidence

`tests/test_part_a.py` checks the live CMS-generated instance, terrain map
equivalence and obstacle costs, timing output shape, fog belief and
observations, replanning during execution, and directed-movement legality and
reachability. Run it with:

```powershell
python -m unittest tests.test_part_a -v
```

The command `python -m part_a.run` writes a JSON world summary, raw benchmark
CSV, and measured SVG comparison under `results/part_a/`. These files are
generated from the current instance and benchmark run.

### Implementation map

| File | Role |
| --- | --- |
| `config.py`, `oel_instance.py` | CMS-based instance construction and source values |
| `world/grid.py` | Grid validation and vectorized/loop cost maps |
| `world/fog.py` | Observation masks and partial observations |
| `world/transitions.py` | Obstacles, legal moves, directed streets, and slip execution |
| `part_a/environment.py` | Belief grid, observation-based planning, and step execution |
| `part_a.py` | Instance audit, PEAS/classification output, benchmark, and evidence generation |
| `tests/test_part_a.py` | Part A behavior tests |
