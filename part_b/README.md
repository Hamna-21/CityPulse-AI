# Part B: Route Planning

This Part B implementation uses the actual instance created by
`make_instance(CMS_IDS)` through the root `config.py`. All search algorithms
are written in `part_b/search.py`, without a library search implementation.

Run the evidence pipeline with:

```powershell
python -m experiments.part_b_search
```

Run the Part B tests with:

```powershell
python -m unittest tests.test_search -v
```

## Search state and problem

`SearchState` contains the agent's current cell, delivered-stop indices,
elapsed timestep, and the known-cell set used by fog. The generated instance
does not define fuel or a budget, so neither is invented as a state variable.
Parcel deadlines use elapsed time. A legacy flood transition hook remains
disabled by default and is not an assigned twist in this instance. For a
static world, equivalent states are merged without elapsed time in the search
key. Deadline searches retain bounded time states.

The goal test succeeds only when all generated delivery stops have been
delivered. Successors reject obstacles and, when enabled, require the directed
edge used by Part A. For fog search, unseen cells use the Part A optimistic
assumption of cheapest passable terrain. The online fog experiment calls the
Part A receding-horizon executor, validates the actual move against the real
grid and directed street set, observes new cells, and plans again.

## Six algorithms

| Algorithm | Simple description | Cost guarantee |
| --- | --- | --- |
| BFS | Explores states in increasing number of moves using a queue. | Finds a fewest-move route, not necessarily the cheapest terrain route. |
| UCS | Expands the lowest accumulated path cost first. | Finds a minimum-cost route with non-negative step costs. |
| DLS | Runs depth-first search but stops at a chosen depth. | Complete only when the depth bound reaches a solution. |
| IDS | Repeats depth-limited search with increasing limits. | Finds a shallowest solution; current-path state keys prevent cycles. |
| Greedy Best-First | Expands the state with the smallest estimated remaining cost. | Fast guidance, but not guaranteed to minimize total route cost. |
| A* | Expands the state with the smallest path cost plus estimated remaining cost. | Optimal when the heuristic is admissible and costs are non-negative. |

### Completeness, optimality, complexity, and repeated states

Let `b` be the maximum number of legal successors, `d` the depth of a
shallowest solution, `m` the maximum search depth, and `L` the DLS limit.
The listed tree bounds are worst-case bounds. AEGIS stores multi-delivery
state keys, so the reachable state graph can reduce repeated work compared
with the tree bound. The full graph is finite when time-dependent rules have
a finite time cap.

| Algorithm | Complete when | Optimal for | Worst-case time | Worst-case space | Repeated states and cycles | AEGIS trade-off |
| --- | --- | --- | --- | --- | --- | --- |
| BFS | Finite branching and a finite-depth goal | Fewest moves when each move has equal cost | `O(b^(d+1))` | `O(b^(d+1))` | Global visited set keyed by position, deliveries, and active twist state | Simple baseline; terrain cost differences mean fewest moves may cost more |
| UCS | Finite branching and every step cost is at least some positive `epsilon` | Minimum accumulated terrain and deadline cost | `O(b^(1+floor(C*/epsilon)))` | Same order as expanded states | Best-known `g` cost and closed-state tracking suppress costlier repeats | Correct cost baseline, can expand many low-cost states |
| DLS | A solution is within limit `L` | No general cost optimality; returns its first depth-first solution | `O(b^L)` | `O(bL)` | Rejects states already on the current recursion path; permits revisits by a different path | Small memory, but can miss a route beyond its limit |
| IDS | Finite branching and a finite-depth goal | Fewest moves for equal step costs | `O(b^d)` | `O(bd)` | Uses DLS current-path checks at each limit; earlier levels are intentionally searched again | Low memory and complete for finite-depth tasks, with repeated shallow expansions |
| Greedy Best-First | The reachable state graph is finite | No cost optimality guarantee | `O(b^m)` | `O(b^m)` | Closed keys prevent revisiting an expanded state; best frontier entries are retained | Often quick, but the heuristic alone can lead to an expensive route |
| A* | Finite branching, positive step-cost lower bound, admissible heuristic | Minimum accumulated cost when the heuristic is admissible; the custom heuristic is also tested consistent | `O(b^d)` worst case | `O(b^d)` | Best-known `g` values and closed keys discard stale or dominated states | Balances terrain cost and remaining deliveries, at the cost of a priority queue and state map |

UCS and A* add the actual entered-terrain cost to `g`. They therefore prefer a
longer route through roads over a shorter route through expensive mud or ford
cells when the total cost is lower. BFS and IDS compare move depth, not those
terrain costs. Greedy compares only `h`, so it may ignore expensive terrain
already paid or still ahead. Every solver receives the same `DeliveryProblem`
state, stops, transition function, costs, and enabled twist settings. The
unit tests run each solver on the same multi-delivery problem; the six-row
timing benchmark uses the same generated start, first stop, and one-way edge
set to keep algorithm runtimes comparable.

For DLS and IDS, current-path cycle avoidance is important: revisiting a
state already on the current path cannot improve that path and can otherwise
create loops. DLS does not globally ban a state reached by a different path,
because that other path may have different remaining depth or cost. IDS
repeats its bounded searches as the limit grows, so its total expansions are
the sum across all limits.

## Custom heuristic and proof

For a state at position `p` with remaining stops `R`, the custom heuristic is
the minimum over all visit orders of the sum of Manhattan distances from `p`
through every stop, multiplied by the minimum terrain cost `c_min`:

```text
h(p, R) = c_min * min over permutations pi of
          [d1(p, pi1) + sum d1(pii, pi(i+1))]
```

This is the exact multi-stop route length in an obstacle-free Manhattan
relaxation. Every legal grid move changes one coordinate by one, obstacles and
one-way restrictions can only add moves, and every entered terrain costs at
least `c_min`. Therefore every real completion costs at least `h`, so the
heuristic is admissible. For any transition, the relaxed optimal tour from the
old state can be prefixed by the transition and then continued from the new
state. The entered-cell cost is at least `c_min`, so `h(s) <= cost(s,s') +
h(s')`; the heuristic is consistent. The tests check this inequality on
reachable states, and the experiment writes its tested state and edge counts
to `heuristic_consistency.json`.

The baselines are nearest-stop Manhattan distance multiplied by `c_min` and
farthest-stop Manhattan distance multiplied by `c_min`. Both are lower bounds
because a complete delivery route must at least reach every remaining stop.
The inadmissible variant multiplies the custom heuristic by a configurable
weight greater than one. Weighted A* may return a faster but more expensive
route; the experiment searches the actual generated delivery task and writes
the observed cost gap to `inadmissible_heuristic.csv`.

## Comparison and memory

The six-algorithm runtime and memory table uses the first generated stop on
the actual 38 by 38 map. This bounded target keeps depth-limited search and IDS
measurable on the real world. Multi-stop completion is checked for all six
algorithms by the unit tests, and the heuristic comparison, consistency audit,
weighted-A* experiment, route graph, and online fog mission use all three
generated stops. The heuristic table reports nodes, runtime, peak traced
Python memory, and solution cost for custom A* and both baselines. Timing and
memory are measurements from the current run and machine.

IDS is compared with A* on the generated grid with the first generated stop
and the same one-way edges. The experiment records a 64 MiB memory limit and
whether each measured peak is below it. IDS stores the current depth-first
path and recursion stack rather than a broad frontier. A* stores its priority
queue and best-cost state map, so it can use more memory while expanding fewer
states.

## Twist behavior and evidence

Fog radius and unseen-cell assumptions are defined in Part A. One-way streets
come from the deterministic Part A edge builder. The simulation and planner
share that edge set. Every online move is checked against the real generated
grid. The route view labels the generated start, stops, rival, and selected
route.

`results/part_b/` contains generated raw CSV files for algorithm comparisons,
heuristic comparisons, the inadmissible cost gap, and IDS versus A* memory. It
also contains a JSON consistency audit, online fog-replanning result, a route
SVG, and a heuristic comparison SVG. Each result contains the group stamp and
instance ID where applicable.

## Measured results from the current generated run

These values are read from the CSV files under `results/part_b/`. Runtime is
machine-dependent. The first table is a common one-stop, 38 by 38 generated
grid benchmark with shared directed street rules. All six found cost 27 in
this particular case. These results do not imply equal performance on other
routes or that BFS is cost-optimal.

| Algorithm | Found | Cost | Expanded nodes | Runtime (ms) | Peak traced memory (bytes) |
| --- | ---: | ---: | ---: | ---: | ---: |
| BFS | Yes | 27 | 38 | 12.95 | 65,464 |
| UCS | Yes | 27 | 43 | 8.51 | 70,200 |
| DLS | Yes | 27 | 10 | 2.86 | 41,816 |
| IDS | Yes | 27 | 244 | 53.21 | 55,264 |
| Greedy Best-First | Yes | 27 | 10 | 3.53 | 38,088 |
| A* | Yes | 27 | 30 | 11.31 | 61,744 |

The heuristic comparison uses the same generated multi-stop task and records
peak memory with `tracemalloc`:

| Heuristic | Cost | Expanded nodes | Runtime (ms) | Peak memory (bytes) |
| --- | ---: | ---: | ---: | ---: |
| Custom multi-stop heuristic | 215 | 776 | 212.13 | 787,336 |
| Scaled Manhattan baseline | 215 | 981 | 136.73 | 950,952 |
| Farthest-stop baseline | 215 | 875 | 81.89 | 868,624 |

The empirical consistency audit checked 1,315 states and 2,579 transitions
and recorded zero violations. This is empirical evidence for this generated
instance; the admissibility and consistency arguments above are mathematical
properties of the relaxed metric under the documented transition costs.

The weighted A* experiment includes a measured counterexample. At weight 5,
weighted A* expanded 114 nodes in about 2.26 ms and returned cost 226. The
optimal UCS cost was 215, so the excess cost was `226 - 215 = 11`, about
5.12 percent. In that row, ordinary custom A* expanded 776 nodes. The
corresponding row is marked `found_worse_route=True` in
`inadmissible_heuristic.csv`; the result demonstrates speed and quality
trade-offs for this run, not a guarantee for every instance. On the same
recorded comparison, weighted A* took about 2.26 ms and custom A* took about
42.89 ms; these timings are particularly sensitive to machine load and are
included as one measured run, not a stable ranking.

Under the recorded 64 MiB limit, IDS used 55,184 peak bytes and A* used
61,744 peak bytes on the same one-stop task. Both were below the limit. IDS
expanded 244 nodes while A* expanded 30. The generated graphics are
`planned_route.svg` and `heuristic_comparison.svg`; the numeric source tables
are the CSV files beside them.

![Planned route on the generated AEGIS grid](../results/part_b/planned_route.svg)

![Measured heuristic comparison](../results/part_b/heuristic_comparison.svg)
