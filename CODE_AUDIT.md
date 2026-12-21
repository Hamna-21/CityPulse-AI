# CityPulse AI code audit

**Current verification:** The Bayesian CPT binary columns were corrected in `project/task3_risk.py` and verified by `tests/test_risk_counts.py`. The generated risk queries and C0/C1/C2 metrics were refreshed. The live fleet map and simulation controls work. The sequential-trip stress schedule places and independently validates all 128 parcels. `run_all.py` completed successfully. The detailed status is in `PROJECT_REQUIREMENT_CHECKLIST.md`.

**Project root:** `C:\Users\Dell\Desktop\CityPulse-AI`

**Original OEL backup:** `C:\Users\Dell\Desktop\AEGIS-OEL-Backup`
**Official instance:** `64409bfc`; 38 by 38 grid, chaser at depth 6, slip probability 0.11, fog and one-way streets. The extension has 3 vehicles, capacity 8, 47 daily parcels, 128 stress parcels, 12 slots, one charging bay, risk lambda 1.53, risk causes vehicle condition and sensor outage, and depot outage, rival swarm, and rush parcel disruptions. Source: `results/project/instance.json`.

## Architecture and file inventory

Generated `results/`, `outputs/`, caches and `.git/` are excluded from the source inventory. The old `final_project*` folders and `project_impl.py` were inspected, found to be unused legacy copies, and removed from the active folder. The original OEL backup remains outside the project.

```text
CityPulse-AI/
  app.py, config.py, common.py, oel_instance.py, part_a.py
  run_all.py, check_all.py, requirements.txt, README.md
  world/                          grid, transitions, fog, flood
  part_a/                         generated OEL street graph
  part_b/                         OEL route search
  part_c/                         OEL adversarial search
  part_d/                         OEL Gemini dispatcher
  project/                        CityPulse extension API and tasks
  ui/                             Streamlit shell, pages, components, mission
  experiments/                    measured OEL experiment runners
  tests/                          OEL and project checks
  data/                           generated OEL instance data
  results/                        measured output and browser screenshots
```

| Source files | Purpose, important code, inputs and outputs | Status |
|---|---|---|
| `app.py`, `ui/app.py`, `ui/config.py` | Streamlit entry, CMS generated context, navigation. Inputs: session controls. Output: pages. | Working in Chrome. |
| `ui/pages.py`, `ui/backend.py`, `ui/components.py`, `ui/mission.py` | Page controls, OEL planner adapters, white and orange visuals, single-agent mission and company day view. Inputs: grid, controls and session state. Outputs: routes, map, search trees, fleet events. | Chrome executed the company day and UI tests pass. |
| `common.py`, `config.py`, `oel_instance.py`, `data/` | Member identity, official seeded city and grid. Inputs: four CMS IDs. Outputs: instance JSON and NumPy grid. | Instance `64409bfc` observed in runner and browser. |
| `world/grid.py`, `world/transitions.py`, `world/fog.py`, `world/flood.py` | Terrain costs, legal moves, slip outcome, visibility and optional flood. Inputs: grid, cells, movement action. Outputs: costs, observations and next positions. | OEL tests pass. Flood is legacy, not an assigned project twist. |
| `part_a/environment.py`, `part_a.py` | Deterministic one-way edge set and world checks. Inputs: official grid. Outputs: directed edges and benchmark evidence. | Runner passed. |
| `part_b/search.py` | OEL BFS, UCS, depth-limited, iterative deepening, Greedy, A*. Inputs: `DeliveryProblem`. Output: `SearchResult`. | OEL planner tests and A* versus UCS checks pass. |
| `part_c/game.py` | OEL game state, evaluation, Minimax, Alpha-Beta. Inputs: local game and depth. Output: decision, value, node counts. | 30 deterministic and 30 slip game experiment runs completed. |
| `part_d/interface.py` | Gemini JSON tool selection, validation, route, fog, and OEL simulation tools. Inputs: request text and configured key. Output: validated result and event log. | One uncached live Gemini route call succeeded. Semester project requires two more tools. |
| `project/api.py`, `project/params.py` | Reusable OEL `plan()` and `cost()` API, plus generated project settings. Inputs: cells and instance JSON. Outputs: routes, travel costs, extension parameters. | Route API test passes. |
| `project/task1_rival.py` | Project window game and extra adversarial evidence. Inputs: official rival, depth and slip. Outputs: games, tuning, depth CSVs and plot. | Implementation present; OEL runner also produces 30 game evidence. |
| `project/task2_csp.py`, `project/trip_schedule.py` | Daily parcel CSP and sequential stress trips. Inputs: parcels, vehicles, directed OEL costs, depot capacity and time windows. Outputs: validated parcel assignments and trip placements. | Daily 47 and stress 128 both pass independent validation. |
| `project/task3_risk.py` | Six-node Bayesian net, 2,000 simulator rows, learned CPTs, pgmpy inference and rejection sampling. Inputs: two official causes and evidence. Outputs: probabilities and sample counts. | Runner completed exact and sampling queries. |
| `project/simulation.py`, `project/citypulse.py` | Actual vehicle and parcel states, movement, slips, rival turns, disruptions, recovery and matched C0/C1/C2 experiments. Inputs: official extension and validated schedule. Outputs: event-based metrics and stamped CSV and JSON. | Official day delivered 52 of 52 after rush event; independent event validation passed. |
| `project/dispatcher.py`, `project/llm_eval.py` | Four validated Gemini-selected CityPulse tools and ten uncached natural-language evaluations. | Ten of ten requests selected the expected tool and executed. |
| `project/risk_route_example.py` | Search actual city paths for a normal versus risk-aware route difference. | Changed route found after 11 candidate pairs. |
| `experiments/part_b_search.py`, `experiments/part_c_adversarial.py`, `experiments/part_d_interface.py`, `experiments/run_all.py` | OEL research experiments and cached or live LLM comparisons. Inputs: seeded cases. Outputs: CSV, graphs and traces. | Full pipeline completed. This run's 40 Part D responses were cache hits. |
| `run_all.py`, `check_all.py` | Pipeline entry and legacy aggregate checks. `run_all.py` calls OEL and CityPulse experiment runners. | Latest full pipeline exited 0 and wrote validated stress and disruption artifacts. |
| `tests/test_*.py` | Planner, world, rival, dispatcher, UI, mission, project API, company simulation and runner checks. | 105 passed, 2 skipped, 9 subtests passed in the latest run. |

## Algorithm flow

`oel_instance.py` produces the city. `project/params.py` reads its project extension. `project/api.py:40` wraps `part_b/search.py:252` to plan routes. `project/task2_csp.py:15` asks that API for directed travel feasibility. `project/task3_risk.py:6` learns probabilities and `project/citypulse.py:126` applies `1 + lambda * P(delay)` to road costs. The dashboard calls OEL UI functions in `ui/pages.py`; the Company Operations page reads the project runner's saved CSVs.

Key source excerpts:

```python
# part_b/search.py:275-296, A* uses accumulated cost plus the heuristic.
new_g = g[key] + step
h = problem.heuristic(nxt, inadmissible) if mode in ("greedy", "astar") else 0
heappush(heap, (h if mode == "greedy" else new_g + h,
                next(serial), new_g, nxt))

# part_c/game.py:221-280, recursive MAX and MIN search with alpha and beta bounds.
score = value(child, remaining - 1, False, alpha, beta, node_id, move_name)

# project/task2_csp.py:59-75, MRV and forward checking.
p = min(todo, key=lambda x: (len([xv for xv in dom[x] if self._compatible(x, xv, assigned)]), x.id))
narrowed = {q: [x for x in dom[q] if self._compatible(q, x, assigned)] for q in rest}

# project/task3_risk.py:47-57, observed counts with Laplace smoothing.
yes = sum(r[node] for r in subset)
den = len(subset) + 2 * alpha
self.tables[node][key] = ((yes + alpha) / den, (len(subset) - yes + alpha) / den)
```

Min-conflicts in `project/task2_csp.py` begins with a complete candidate, chooses a conflicted parcel, scores its possible values, and restarts within a bound. It is a local search, so no valid answer is guaranteed. `DeliveryRisk.exact` in `project/task3_risk.py` constructs pgmpy CPDs and calls variable elimination. `DeliveryRisk.rejection` draws ancestral samples and discards rows that do not match evidence. Its zero-acceptance result is `None`, not a fabricated probability. The inherited OEL dispatcher has three tools; `project/dispatcher.py` adds the four required company tools.

## Bugs, corrections and open issues

Representative before and after corrections:

```python
# Before: project/task2_csp.py used the solver predicate as its validator.
if not self._compatible(p, val, chosen):
    errors.append(f"constraint:{p.id}")

# After: the validator separately computes window, capability, load,
# depot and directed travel violations from the completed assignment.
if self.cost(earlier.location, later.location) > gap:
    errors.append(f"directed_travel:{vid}:{earlier.id}:{later.id}")

# Before: project/citypulse.py counted a found plan as a delivery.
complete += 1

# After: the company engine counts a delivery only at the destination.
self.status[target_id] = "delivered"
self.arrivals[target_id] = slot
self._record("delivery", parcel=target_id, vehicle=vehicle.id,
             position=vehicle.position, on_time=slot <= self.parcels[target_id].latest)
```

| File and line | Problematic code or behavior | Root cause | Correction or required action | Verification |
|---|---|---|---|---|
| `requirements.txt:1` | Runner imported pandas, SciPy, matplotlib and pgmpy but requirements omitted them. | Environment could pass only when packages were already installed. | Added the four dependencies. | Runner completed with locally installed packages; clean install not attempted. |
| `project/task2_csp.py:77` | Validator called the solver's own `_compatible` method. | Solver and validator could share the same mistake. | Replaced with separate checks for windows, capability, load, depot limit and directed travel. | Daily backtracking and min-conflicts both validate. |
| `project/task2_csp.py:45` | Failure originally mixed timeout and infeasibility. | No bound was checked before search. | Added a demand bound for the current one-load-per-vehicle-per-slot model. | Stress backtracking reports infeasible under that model: 128 demand exceeds its 96 capacity. |
| `project/task2_csp.py:116` | Local search selected arbitrary parcels after validator error format changed. | Conflict parsing expected only `constraint:P...`. | Select parcels named in errors and those in overloaded vehicle and depot slots. | Stress conflicts fell to 77 in 700 iterations; schedule is still invalid. |
| `project/task2_csp.py:45` | The original stress model allowed one load per depot user per slot, producing a 96-parcel upper bound for 128 parcels. | A slot-level depot count conflated simultaneous occupancy with all operations during the slot. | Added `project/trip_schedule.py` with sequential trips, explicit loading intervals, directed outbound and return travel, vehicle availability and per-tick bay checks. | Both backtracking and min-conflicts place all 128 parcels in 19 trips; independent validator passes. |
| `project/citypulse.py:186` | Planned routes were previously counted as delivered, and an overlap proxy reported interceptions. | No company movement loop. | Replaced comparison with `CompanyDay` event results and independent event replay. | Ten matched days each for C0, C1 and C2; C1 and C2 delivered all 52 generated parcels per day in the latest run. |
| `project/citypulse.py:182` | LLM status always said key missing. | Hardcoded output. | Status now reflects whether a key is configured, while marking this runner's LLM work unevaluated. | `run_all.py` reports `configured_not_evaluated_here`. |
| `ui/pages.py:1260` | Company Operations called `.to_dict()` on `read_csv()` output. | `read_csv()` returns a list of dictionaries. | Iterate over the list directly. | Chrome reached risk and disruption sections with no AttributeError. |
| `ui/app.py:46` | Mocked session state could route the page unexpectedly. | A truthy mocked `.pop()` result was treated as a real flag. | Check membership before reading the flag. | UI suite passes. |
| `ui/components.py:115` | Second style tag rendered CSS as page text. | Two style elements inside one Streamlit Markdown block. | Merged into one style element. | Browser screenshot shows styled page; source has one matching tag pair. |
| `part_d/interface.py:23` | Inherited OEL adapter has only three tools. | Semester project needs four company tools. | Added `CityPulseDispatcher` with strict schemas and Python tool execution. A live risk request initially failed because the prompt implied all causes were required; the prompt now permits a subset of known evidence. | Initial uncached run: 9 of 10 executed. Final uncached rerun: 10 of 10 selected and executed the expected tool. Both logs are preserved. |
| `ui/app.py:74` | Home button previously opened OEL Mission playback. | Company engine was disconnected from the UI. | Button now runs and displays a real 47-parcel fleet day. | Chrome displayed 52 delivered, 0 undelivered and `Event validation: PASS` after the latest backend run. |

## Official requirement status

| Requirement | Status | Evidence and limitation |
|---|---|---|
| Same OEL city, reusable plan and cost | PASS | Instance `64409bfc`; `project/api.py`; planner tests. |
| Task 1 Minimax, Alpha-Beta, tuning, slips, 30 games and confidence intervals | PASS for OEL experiment | `results/part_c/`; 30 deterministic and 30 slip games. Project task runner is separate. |
| Task 2 six constraints, MRV, forward checking, independent validation | PASS | Daily 47 succeeds. All six rules have injection tests. Stress 128 places all parcels with per-tick capacity and travel checks; both solvers validate independently. |
| Task 3 six nodes, 2,000 observations, pgmpy, explaining away and rejection sampling | PASS | `risk_queries.csv`, `learned_cpts.json` and a genuine changed route in `risk_route_example.json`. |
| Task 4 actual company movement, rival, slips, three events, rescheduling | PASS with limitation | Official single day delivered 52 of 52; event validation passed. Alpha-Beta is used at close encounters; greedy chase covers other rival turns. |
| Task 4 four-tool LLM dispatcher | PASS | Ten uncached Gemini requests selected and executed the expected tool. |
| Task 4 matched 10-day C0/C1/C2 with measured delivery KPIs | PASS | Thirty event-based days with means and confidence intervals in `comparison_summary.csv`. |
| Dashboard | PARTIAL | Chrome executed the company day. All control groups are visible; final exhaustive interaction of every control and animated fleet map remain outstanding. |

## Verification and use

The latest complete test run returned **111 passed, 2 skipped, 9 subtests passed**. The no-key behavior test is inapplicable because a key is set. The other skip requires explicit `AEGIS_RUN_LIVE_LLM_TESTS=1`; ten separate uncached CityPulse requests were executed earlier. `python -u run_all.py` exited **0** and wrote 128 validated stress assignments plus measured disruption comparisons.

The dashboard runs at `http://localhost:8501`. Chrome loaded the Control Tower, Company Operations, Live Fleet Operations and Dispatcher screens. Final screenshots: `results/citypulse/live_fleet_final.png`, `company_operations_final.png` and `dispatcher_final.png`. The final live fleet screenshot shows 52 delivered, zero undelivered, 100% on-time and executed cost 1395.0 with no Streamlit exception.

Chrome also opened Route Planning, clicked **Plan route**, and visited Rival Intelligence and the Dispatcher page without a Streamlit exception. Ten uncached natural-language requests succeeded through the project dispatcher API; direct browser submission of all four tools remains untested.

To use the working features: on **00 Control Tower**, press **Run Daily Simulation** to execute the 47-parcel company day in **06 Live Fleet Operations**. The **Fleet Scheduling** or **Risk Intelligence** cards open Company Operations. **01 The World** shows the official map and twists. **02 The Search** has **Plan route**. **03 The Rival** compares Minimax and Alpha-Beta. **04 The Dispatcher** has **Run assistant command** for one of four CityPulse tools. **05 The Evidence** offers experiment charts and the inherited single-agent Mission playback. See `USER_GUIDE.md` for actual controls.

The active project has a verified sequential-trip stress schedule, fleet movement, disruptions and live C1/C2 risk selection. The official city grid is byte-for-byte equal to the OEL backup and its 2277 directed legal edges match the backup with zero additions or removals. Browser checks covered the major live controls and each page, but every option in every control has not been exhaustively exercised. The report and viva are deferred by user instruction. Source-level details and official requirement statuses are in `PROJECT_REQUIREMENT_CHECKLIST.md`.
