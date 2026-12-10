"""
Headless, reproducible entry point to the same solver and defaults used by app.py.

Usage:
    python solve_cli.py <path_to_vrp> [--time-limit 30] [--seed 42] [--json-out out.json]
                        [--sol-out out.sol] [--quiet]

Without optional flags this runs the Default Benchmark Mode: original capacity,
unrestricted homogeneous fleet, integer EUC_2D distance, 30 s budget, seed 42.
"""
from __future__ import annotations

import argparse
import json
import sys

from solver import DEFAULT_SEED, DEFAULT_TIME_LIMIT, SolverConfig, VRPParseError, parse_vrp_file, solve


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="CVRP solver (ILS + VND), default benchmark mode.")
    ap.add_argument("vrp", help="path to a CVRP .vrp file (EUC_2D)")
    ap.add_argument("--time-limit", type=float, default=DEFAULT_TIME_LIMIT, help="optimisation budget in seconds (default 30)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED, help="random seed (default 42)")
    ap.add_argument("--json-out", help="write the full result as JSON")
    ap.add_argument("--sol-out", help="write routes in CVRPLIB .sol format")
    ap.add_argument("--quiet", action="store_true", help="do not print the full route list")
    args = ap.parse_args(argv)

    if args.time_limit > 30.0:
        print("warning: time limit above 30 s is outside the project rules", file=sys.stderr)
    try:
        inst = parse_vrp_file(args.vrp)
    except (OSError, VRPParseError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    cfg = SolverConfig(time_limit=args.time_limit, seed=args.seed)
    res = solve(inst, cfg)
    v = res.validation

    print(f"Instance        : {res.instance_name}  ({inst.n_customers} customers, capacity {inst.capacity})")
    print(f"Mode            : {res.mode}  (time limit {cfg.time_limit}s, seed {cfg.seed})")
    if not args.quiet:
        print("Routes (node IDs as in the input file, depot omitted):")
        for k, rt in enumerate(res.routes, 1):
            d = res.route_details[k - 1]
            print(f"  Route #{k}: {' '.join(map(str, rt))}   [load {d['load']}/{inst.capacity}, dist {d['distance']}]")
    print(f"Total distance  : {res.total_distance}")
    print(f"Vehicles used   : {res.vehicles_used}  (lower bound ceil(sum q / Q) = {res.lower_bound_vehicles})")
    print(f"elapsed_sec     : {res.elapsed_sec:.3f}")
    print(f"best_found_sec  : {res.best_found_sec:.3f}")
    print(f"ILS iterations  : {res.iterations}")
    print(f"Feasibility     : {'FEASIBLE' if res.feasible else 'INFEASIBLE'}")
    for name, ok in v["checks"].items():
        print(f"  [{'OK' if ok else 'FAIL'}] {name}")
    for err in v["errors"]:
        print(f"  error: {err}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(res.to_dict(), fh, indent=2)
    if args.sol_out:
        with open(args.sol_out, "w", encoding="utf-8") as fh:
            fh.write(res.to_sol_text())
    return 0 if res.feasible else 1


if __name__ == "__main__":
    raise SystemExit(main())
