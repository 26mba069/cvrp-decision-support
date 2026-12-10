# Vehicle Routing Decision-Support System (CVRP)

A Streamlit application and command-line tool that plan delivery routes for one depot and many customers. Each vehicle has a capacity limit, and the goal is the shortest total travel distance (the classical capacitated vehicle routing problem, CVRP). The solver was written from scratch by the project group. It uses only NumPy and the Python standard library, with no external routing or optimisation packages.

## Features

- **Upload any standard CVRP `.vrp` file** (one depot, `EDGE_WEIGHT_TYPE: EUC_2D`). Files are read in memory and kept separate for each browser session.
- **Default Benchmark Mode, one click:** original capacity, unlimited identical vehicles, integer EUC_2D distance, seed 42, 30-second limit.
- **Summary figures:** total distance, vehicles used against the lower bound ⌈Σq/Q⌉, capacity use (average, minimum, maximum), operating cost, `elapsed_sec`, `best_found_sec`, and a feasibility result from an independent audit.
- **Interactive route map:** zoomable, colour-coded routes that can be switched on and off, hover details for each stop (node, demand, running load), a filter to show selected vehicles only, and an animated step-by-step replay.
- **Convergence curve:** how the best distance improved over the 30-second run.
- **Fleet diagnostics:** a utilisation chart and a sortable table per vehicle (stops, distance, load, spare capacity, utilisation, visit sequence `1 -> … -> 1`), with `.sol`, `.csv` and `.json` downloads.
- **Live vehicle movement:** an animated map where each 🚚 drives its route on a shared clock and pauses at each customer for the service time. Customers change colour once they have been served. You can choose playback speed and smoothness, and drag a slider to any moment.
- **Navigation view (single vehicle):** a dark navigation-console map for one chosen vehicle. A glowing route shows the part already driven and the part still ahead, a heading arrow moves along it, and stops are numbered (hover for demand and ETA). A live heading shows the clock, stops done, distance driven and remaining.
- **3D map:** a tilted 3D map you can rotate and zoom. Customers stand as pillars (height = demand). Route height can show the load still on board or the clock, and a single vehicle can be highlighted and animated.
- **What-if scenario studio.** Results are never mixed with the benchmark. Each scenario can set:
  - **Answer speed:** Quick (5 s), Balanced (15 s), Thorough (30 s) or a custom optimisation time.
  - **Fleet, capacity and demand:** number of vehicles available, and capacity or demand changed by a percentage.
  - **Delivery speed and route limits:** vehicle speed and service time per stop, plus either a maximum shift length in hours or a maximum route distance.
  - **Disruptions:** circular **closed zones** (road works, government renovation, events). Vehicles drive around the circle, and customers inside it are not served. **Slow zones** (congestion, markets, functions) make travel inside the circle take *factor* times longer. Individual customers can also be marked unavailable or postponed.
  - **Cost objective:** a fixed cost per vehicle plus a cost per distance unit, optionally included in the optimisation.
- **Compare plans:** up to 8 scenarios side by side with the benchmark. Shows distance, distance actually driven, vehicles, utilisation, vehicle hours and cost, with the change from the benchmark, charts and a CSV download.

## Method (summary)

| Stage | Details |
|---|---|
| Distances | `d_ij = floor(sqrt((xi-xj)^2 + (yi-yj)^2) + 0.5)` for each edge. The total is the sum of these whole-number edge distances, including both trips to and from the depot. |
| Preprocessing | NumPy `int64` distance matrix and a list of the 30 nearest neighbours for each customer. This runs inside the timer. |
| Construction | Parallel Clarke–Wright savings with λ ∈ {0.7, 0.85, 1.0, 1.15, 1.3}, plus 2 polar sweeps with cheapest insertion. Local search then improves the best 2 starting solutions. |
| Local search (VND) | Within a route: 2-opt and Or-opt (moving chains of 1–3 customers). Between routes: relocate (1-0), swap (1-1) and 2-opt\* (4 orientation variants). Every move is checked for capacity, evaluated by its change in cost, and limited to nearby customers. |
| Iterated Local Search | Each iteration removes customers in one of three ways: a radial group (8–26 nearby customers), strings from nearby routes, or a whole low-utilisation route. They are put back with Regret-2 cheapest feasible insertion, followed by local search. New solutions are accepted with a simulated-annealing rule, and the best solution is kept. |
| Timing | `time.monotonic()` starts before the distance matrix is built. The search stops at `time_limit − 0.25 s` (29.75 s by default). |
| Audit | An independent check recomputes customer coverage, node IDs, depot start and end, loads, and the integer distance from the raw parsed data. |

## Setup (local)

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate      macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Running without a browser (same solver and defaults as the app)

```bash
python solve_cli.py path/to/instance.vrp                     # Default Benchmark Mode: 30 s, seed 42
python solve_cli.py path/to/instance.vrp --time-limit 30 --seed 42 --json-out out.json --sol-out out.sol
```

The command prints every route, the audit checks, the total integer distance, the number of vehicles used, `elapsed_sec` (actual optimisation time) and `best_found_sec` (when the returned solution was found). The JSON file also contains the full convergence history. The exit code is 0 for a feasible solution and 1 otherwise.

The solver can also be called from Python:

```python
from solver import parse_vrp_file, solve, SolverConfig
res = solve(parse_vrp_file("instance.vrp"), SolverConfig())   # defaults = benchmark mode
print(res.total_distance, res.vehicles_used, res.elapsed_sec, res.best_found_sec, res.feasible)
```

**Randomness:** the seed (default 42) fixes the solver's random sequence. The search stops on wall-clock time, so the number of iterations, and sometimes the final result, can differ slightly between machines or under different system load.

## Deploying on Streamlit Community Cloud

1. Push this repository to a public GitHub repository. `.gitignore` keeps out `.venv/`, `NOTE.md`, `*.vrp`, `*.sol` and local logs.
2. On <https://share.streamlit.io>, choose **New app**, then select the repository and branch, and enter `app.py` as the main file.
3. Deploy. The app needs no secrets, local instance files or external APIs. Users upload `.vrp` files in the browser.

## Files

| File | Purpose |
|---|---|
| `solver.py` | Parser, distance matrix, construction, local search, ILS, auditor, `SolverConfig` and `SolveResult` |
| `solve_cli.py` | Command-line entry point |
| `app.py` | Streamlit user interface |
| `requirements.txt` | Pinned dependencies (streamlit, numpy, pandas, plotly) |
