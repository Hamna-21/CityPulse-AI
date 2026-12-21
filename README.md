# AEGIS

AEGIS is a CS-370 autonomous delivery agent project. The world is generated
from the group's CMS IDs by the instructor's `make_instance` function. Search,
adversarial planning, the Gemini dispatcher, and the Streamlit UI use that
generated world.

## Run

```powershell
python -m pip install -r requirements.txt
python -m pytest -v
python -m unittest discover -s tests -v
python run_all.py
python check_all.py
python -m streamlit run app.py
```

Set `GOOGLE_API_KEY` in a local `.env` file for live Gemini commands. The key
is not stored in source control. The dispatcher does not substitute an offline
parser for the LLM. If credentials or quota are unavailable, Part D is marked
unavailable and the other experiments still complete.

## Project areas

| Area | Implementation | Evidence |
| --- | --- | --- |
| Part A world and agent model | `world/`, `part_a/` | `part_a/README.md`, `results/part_a/` |
| Part B route planning | `part_b/` | `part_b/README.md`, tests and generated research CSVs |
| Part C rival planning | `part_c/` | `part_c/README.md`, tests and generated research CSVs |
| Part D language dispatcher | `part_d/` | `part_d/README.md`, live-call logs and traces when available |
| Part E integration and evaluation | `ui/`, `experiments/`, `run_all.py` | `part_e/README.md`, `results/` |

The required algorithms are implemented in project code. `run_all.py` runs
the Part A benchmark, the detailed Part B and Part C experiments, and the
seeded research pipeline. All generated evidence is stored once under
`results/`, with detailed per-area data in `results/part_a/`, `results/part_b/`,
and `results/part_c/`. The research pipeline creates raw CSV data,
summary tables, eight figures, and a failure log. Seeds are derived from the
CMS IDs. Execution timings can vary between machines and runs.

The interface keeps the generated grid and places planner, slip, rival, fog,
one-way street and deadline controls in their matching navigation sections.
Mission Control reads those shared settings and calls the same planners and
world movement rules as the research code.

## Streamlit layout

Night Dispatch opens with a horizontal index of five research chapters.
The World surveys the seeded city. The Search exposes the six planners and
lets you inspect a solution state's accumulated cost and heuristic. The Rival
shows the reduced game and its search trees. The Dispatcher pairs the live
command desk with recorded trials. In The Evidence, switch between Experiment
results and Mission playback. Expand Route autopsy after stepping a mission
to compare intended and actual moves.

For the viva, follow a move from the chapter control in `ui/app.py` to the
renderer in `ui/pages.py`. The renderer calls the project's planner or game
model. The map draws its returned coordinates in `ui/components.py`, and
`ui/mission.py` records the actual transition for playback.

| Navigation | Single home for | Shared with Mission Control |
| --- | --- | --- |
| A · World Model | Generated grid, terrain costs, obstacles, PEAS, environment classification, fog and one-way demonstrations | Fog, street direction and deadline settings |
| B · Route Planning | Six live planners, the selected route, and heuristic explanation | Selected search algorithm |
| C · Rival Intelligence | Rival type, slip setting, live Minimax and Alpha-Beta trees and their live comparison | Rival strategy and slip probability |
| D · LLM Dispatcher | Natural-language requests, validation result and live trace | No mission controls |
| E · Integration & Mission Control | Official, custom and seeded mission setup, grid, agent, rival, route, Step, Run and Reset | Reads settings chosen in A, B and C |
| Analytics | Generated experiment comparisons, graphs, summary tables, confidence intervals and CSV downloads | No simulation controls |

Mission Control does not contain planner, twist, rival-type or slip controls.
It reads the current values from the matching OEL section and resets the run
when a changed setting changes the mission configuration. Minimax and
Alpha-Beta analysis is shown only in Rival Intelligence. Their deterministic
search remains part of the simulated rival decision process. The dispatcher
page reports live Gemini availability and never substitutes parser output.
Analytics uses one research-area selector rather than nested tabs, and its
generated figure selector displays one figure at a time. The group stamp is
shown in the application shell and in research outputs.

See the Part-specific READMEs (`part_a/README.md` through `part_e/README.md`) for assumptions, limitations, experiment design, and explanations suitable for a project demonstration.
