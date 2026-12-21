# Part E: Integration, UI, and Evaluation

## Streamlit application

Run the interface with `python -m streamlit run app.py`. The navigation has one
destination for each OEL area and one central Analytics destination:

| Navigation | Content and controls |
| --- | --- |
| A · World Model | Live generated grid, terrain cost table, PEAS, environment classification, fog and directed-street demonstrations. Shared world controls live here. |
| B · Route Planning | Six from-scratch search algorithms, live route selection and result metrics, plus the custom heuristic explanation. |
| C · Rival Intelligence | Rival strategy and slip controls, separate Minimax and Alpha-Beta search output, captured game trees, evaluation features, and live same-state comparison. |
| D · LLM Dispatcher | Natural-language command execution, actual tool observations, validation status and Sense-Reason-Act trace. Missing live Gemini access is reported directly. |
| E · Integration & Mission Control | Official, custom and seeded scenarios; grid, route, agent and rival; Step, Run and Reset; delivery progress. It reads world, planner and rival settings from A, B and C. |
| Analytics | Saved experiment graphs, numerical comparisons, confidence intervals, failure data and CSV downloads. One selector switches research areas and a second selector shows one generated figure at a time. |

Mission Control does not repeat planner, twist, rival, or slip controls. A
changed shared setting changes the mission signature and resets the simulation
before the next action. Its rival uses the existing deterministic Alpha-Beta
search internally to preserve the simulator. Search-tree controls and Minimax
versus Alpha-Beta analysis are shown only in Rival Intelligence. The tree comes
from the actual search trace and supports horizontal scrolling and width
adjustment. The group stamp is visible in the application shell on every page.

Analytics reads generated CSV and JSON from `results/`, including its
`part_a/`, `part_b/`, and `part_c/` subfolders. Missing data is
labelled and is never replaced with sample values. The single-figure selector
keeps the graphs readable on laptop screens. The download section remains
available in Analytics.

## Reproducible experiments

Run `python run_all.py` to regenerate files in `results/`. It clears old
generated research files first while
leaving the LLM response cache intact. Scenario seeds are derived from the
CMS IDs. Each of the five route configurations has 30 generated runs, with all
six search algorithms measured on the same scenario. To keep the real-grid
benchmark bounded, each seeded route uses one or two of the first two
instance-generated stops, perturbed by at most two Manhattan cells. Full
three-stop delivery is tested in Part B and Mission Control. Rival games are recorded
separately from the search-node table, with 30 deterministic games and 30
stochastic-slip games. The LLM evaluation uses 20 requests in each validation
setting when real Gemini calls or cached real responses are available.

The raw CSVs preserve each observation. `summary_tables.csv` contains means
and 95% intervals. Continuous means use a Student-t approximation; binary
success and game-outcome rates use Wilson score intervals. The ablation
compares default A* with uniform-cost search, which removes heuristic guidance
while retaining the same problem. `failure_analysis.csv` lists failed routes,
agent losses, and dispatcher validation or constraint issues. Each result row
and figure includes the team stamp and instance ID.

| Figure | Generated file | Evidence displayed |
| --- | --- | --- |
| 1 | `graph1_search_runtime.svg` | Mean search time by algorithm |
| 2 | `graph2_search_nodes.svg` | Mean expanded nodes by algorithm |
| 3 | `graph3_rival_nodes.svg` | Minimax and Alpha-Beta nodes by depth |
| 4 | `graph4_rival_outcomes_ci.svg` | Game outcomes with 95% Wilson intervals |
| 5 | `graph5_scenario_success_ci.svg` | A* scenario success by environment configuration |
| 6 | `graph6_ablation_nodes.svg` | Expanded nodes before and after heuristic ablation |
| 7 | `graph7_ablation_cost.svg` | Solution costs for the ablation variants |
| 8 | `graph8_dispatch_success_ci.svg` | Real Gemini success intervals or an explicit unavailable status |

In the UI, generated figures are available from a figure selector in Analytics.
The area selector displays one research view at a time instead of rendering
all eight large figures in one long column.

When credentials or quota prevent live Gemini evaluation, Part D results are
marked unavailable. Figure 8 then reports the status without invented values.
The rest of the experiment pipeline still runs.

The final `python run_all.py` run also regenerated detailed Part A, B, and
C results directly in `results/part_a`, `results/part_b`, and
`results/part_c`. The separate Part C tuning graph is
`results/part_c/weight_tuning.svg`.

In the latest verified run, all five Part B configurations had 30 scenarios.
A*, BFS, UCS, and Greedy solved 30 of 30 baseline cases; bounded DLS and IDS
solved 2 of 30 within the configured depth cap. The root research pipeline's
60 local-window rival games produced 10 wins and 20 draws in each movement
condition, with no losses. In the separate Part C game experiment, the
deterministic condition had 27 wins, 3 draws, and no losses; stochastic slip
had 27 wins, 2 draws, and 1 loss, with Wilson 95 percent intervals in
`results/part_c/game_summary.csv`. The root stochastic set averaged 0.833
unexpected slips and replans per game. Its mean paired extra movement cost
was -0.60, showing that some random moves happened to shorten the route.

The 30-scenario heuristic ablation averaged 186.27 expanded nodes for A* and
287.90 for uniform-cost search, with mean solution cost 42.60 for both. The
live Part D run answered all 40 request settings using Gemini, with 16 of 20
successful tool executions in each validation condition and 20 of 20 direct
planner outcome matches in each condition. All eight root research graphs
were regenerated from the current experiment CSVs; graph 8 contains measured
Gemini success intervals for this run.

## Failure analysis and limitations

Routes can fail when a stop is unreachable under obstacles, directed streets,
or a mud-avoidance constraint. A rival can intercept the delivery agent in the
reduced game. Slips can send the agent onto a different legal neighboring
cell, increase travel cost, or require more replanning. The dispatcher can
choose the wrong tool, omit a constraint, invent an argument, or be rejected
by validation. These outcomes are written to the raw logs where applicable.

The environment generator does not define the exact one-way street layout or
fog sensor radius. AEGIS documents its deterministic edge-generation rule and
the configured radius assumption in Part A. Runtime measurements vary with
hardware and Python version. Live language results depend on provider model
availability, quota, and network access. The interface test suite verifies
planner, twist, and rival controls at the application logic boundary; manual
visual inspection is still needed for display differences across browsers.

## Ethics and reflection

An unsafe decision can affect the delivery recipient, the robot operator,
pedestrians, cyclists, nearby drivers, and people whose property lies along a
route. A rival agent that predicts movement incorrectly may cause a collision
or force the delivery agent into a longer route. A language dispatcher may
misread an address, omit a delivery stop, or treat an ambiguous command as
permission to act. Incorrect deliveries can expose private packages or delay
important goods. A mistaken route may also enter a blocked or restricted
street.

AEGIS reduces these risks by checking coordinates against the generated grid,
rejecting obstacles and malformed arguments, using directed movement rules,
executing only legal steps, and replanning after unexpected movement. The
dispatcher reports tool observations rather than accepting a model's claimed
success. The simulator and UI make the selected route and agent state visible
so a human can review them. These protections do not make the system safe for
real streets. The project does not model pedestrian traffic, road regulations,
communication loss, localization error, package identity, or human override
procedures. A deployed system would need validated maps, collision sensors,
operational supervision, privacy safeguards, and trials in a controlled area
before carrying real deliveries.

## Verification commands

```powershell
python -m unittest discover -s tests -v
python run_all.py
python check_all.py
```
