# CityPulse AI user guide

CityPulse AI runs at `http://localhost:8501` after:

```powershell
cd C:\Users\Dell\Desktop\CityPulse-AI
python -m streamlit run app.py --server.port 8501
```

The header must show instance `64409bfc` and all four names and CMS IDs. The city has three vehicles, 47 daily parcels, 12 scheduling slots and one depot bay. A rush event adds five parcels during the day.

## Where the grid and AI decisions appear

Open `06 Live Fleet Operations`, the first page. Under `Live city map`, the colored squares are the official 38 by 38 city grid. A location is written `(row, column)`. White squares are roads, pale green is grass, tan is mud, pale blue is a ford and grey is blocked. Hover over a square to see its coordinates, terrain and entry cost. Open `Inspect a grid cell` to enter a row and column and see its legal one-way exits, vehicles and parcel destinations.

The blue, purple and green markers are V1, V2 and V3. Each orange circle is a destination stop. The panel beside the grid lists every parcel ID and its assigned vehicle. Dashed colored lines are planned A* routes. Solid lines are movements the vehicles actually made. The red diamond and trail show the chaser.

Select `C1 ordinary A*` or `C2 Bayesian risk-aware A*` under `Live routing configuration`. C2 uses the learned delay probabilities and the official risk lambda 1.53. Hover over a planned route square to see `P(delay)` and its adjusted entry cost, or open `Inspect a grid cell`. The `Risk-adjusted planned road steps` table gives the same values for the route. Changing modes starts a fresh official day at tick zero.

Press `Step` once and read `What the AI is doing` below the grid. The CSP row reports how many parcels passed scheduling validation and how many assignments were tried. The A* row counts real route searches and executed moves. The Alpha-Beta rows report actual rival and close-encounter vehicle searches and tree nodes. `Latest AI decisions and their inputs` lists route, vehicle search, slip and recovery events from the simulation. Minimax is a reference comparison on `03 The Rival`. The AI Dispatcher is on `04 The Dispatcher`.

## Main controls

| Page or control | What to do | What runs and what to look for |
|---|---|---|
| `06 Live Fleet Operations` | This is the opening page. Press `Start` to play, `Pause` to stop, `Resume` to continue, `Step` for one simulation tick or `Reset` for a new official day. Set `Ticks per refresh` to change playback speed. | The validated schedule assigns all 47 parcels. The map shows V1, V2 and V3 in blue, purple and green, parcel IDs at each destination, dashed planned routes, solid actual movement, and the red chaser. The clock, parcel counts, assignments, deadlines and event log update from the actual company simulation. |
| `00 Control Tower` | Press `▶  Run Daily Simulation`. | Opens the live fleet page and starts playback. |
| `00 Control Tower` Fleet Scheduling card | Press `Open section`. | Opens Company Operations with daily and stress solver rows. Both 47-parcel daily methods and both 128-parcel sequential-trip methods passed independent validation. Open `Validated stress trip assignments` to see the 128 parcel-to-trip rows. |
| `00 Control Tower` Risk Intelligence card | Press `Open section`. | Opens Company Operations with Bayesian exact and sampling results. `Measured route change` compares two actual A* paths with base costs, risk-adjusted costs and mean delay probability. |
| `01 The World` | Choose `Terrain survey` or `Agent perception`, then change `Survey row` and `Survey column`. | Displays terrain, entry cost, fog visibility and the official city map. |
| `02 The Search` | Select a route planner and press `Plan route`. | Runs the chosen OEL search algorithm on the city and displays the route, cost and search measurements. A* is the normal cost-aware planner. |
| `03 The Rival` | Choose `Rival strategy`, `Simulation slip probability` and `Search depth`. | Executes Minimax and Alpha-Beta on the same local game state. Compare the selected move, score, tree and node counts. The official rival is chaser at depth 6. |
| `04 The Dispatcher` | Type a request and press `Run assistant command`. | Gemini selects one of `plan_route`, `simulate`, `reschedule` or `query_risk`; Python validates arguments and executes the tool. The page displays the chosen tool, arguments and actual output. Requires `GOOGLE_API_KEY` in the project `.env`. |
| `05 The Evidence` | Choose `Experiment results` or `Mission playback`. | Experiment results show saved research outputs. Mission playback is the original single-agent OEL simulator with its own play, step, pause and reset controls. It is separate from the company day. |

## Useful requests for the AI Dispatcher

- `Plan the official route from the depot to delivery stop 1.`
- `What is the delay risk if weather and rush hour are both active?`
- `Run today's official company delivery simulation.`
- `Reschedule the official daily fleet parcels.`

The dispatcher never executes an unsupported argument. The ten uncached request results are in `results/citypulse/llm_evaluation.json`.

## Reading the company results

`Delivered` counts only parcels whose vehicles actually reached the destination. `Undelivered` includes pending or aboard parcels at the end of the 12-slot horizon. `On-time rate` divides on-time deliveries by all parcels generated that day, including rush parcels. `Executed route cost` sums terrain entry costs for actual movements. `Disruptions and recovery` lists the depot outage at slot 2, rival swarm at slot 5 and five rush parcels at slot 9, with the solver's recovery result. `Measured disruption impact` compares the executed day with a matched day where one event is removed. Additional cost is a signed difference and can be negative; arrival delay is measured on parcels delivered in both runs. `Event validation: PASS` means the independent replay checked legal moves, pickup location, capacity, delivery destination, deadline flags and simultaneous depot use.

## Reproducing experiments

```powershell
python -m pytest -v
python run_all.py
python -m project.llm_eval
```

`run_all.py` completed with exit code 0 in the latest run. See `results/citypulse/scheduling.csv`, `stress_trips.csv`, `disruption_impacts.csv` and `summary.json`. The 128-parcel schedule uses sequential trips with directed travel and per-tick one-bay depot occupancy. Its depot service duration is one simulation tick per loaded parcel because the PDF does not define that duration. The ten Gemini evaluation calls are separate so the dashboard remains usable without network access.
