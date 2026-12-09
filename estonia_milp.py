"""MILP for expected coverage on all of Estonia.

Takes a while, so it runs as a script rather than in the notebook:

    python estonia_milp.py

Each (radius, k, p) runs in its own process with one HiGHS thread, starting
from the greedy + local search solution, with a time limit. Writes
results/expected/estonia_milp.csv, which expected_coverage.ipynb reads.
"""

import csv
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from coverage import make_covers
from expected_coverage import (covers_matrix, expected_score, local_search,
                               solve_greedy, solve_milp)

SITES = [50, 100, 200]
RADII = [1, 2, 3, 5]
PROBABILITIES = [0, 0.1, 0.3, 0.5]
TIME_LIMIT = 300
WORKERS = 6
output = Path("results") / "expected"


def solve(radius_km, k, p):
    data = np.load(Path("prepared") / "estonia.npz")
    population = data["population"]
    A = covers_matrix(make_covers(data["coordinates"], radius_km))

    greedy, greedy_seconds = solve_greedy(A, population, p, k)
    improved, ls_seconds, _ = local_search(A, population, p, greedy)
    start_value = expected_score(improved, A, population, p)

    selected, info, milp_seconds = solve_milp(A, population, p, k,
                                              time_limit=TIME_LIMIT, start=improved)
    value = expected_score(selected, A, population, p)
    # The exact recomputed value is what we report. HiGHS's own objective can
    # differ slightly because of its feasibility tolerances.
    assert value >= start_value - 1e-6
    return {"radius_km": radius_km, "k": k, "p": p,
            "start_value": start_value,
            "milp_value": value,
            "upper_bound": max(info["upper_bound"], value),
            "solver_objective": info["objective"],
            "optimal": info["optimal"],
            "status": info["status"],
            "gap_percent": 100 * (max(info["upper_bound"], value) - value) / value,
            "start_seconds": greedy_seconds + ls_seconds,
            "milp_seconds": milp_seconds,
            "selected": json.dumps(selected)}


if __name__ == "__main__":
    output.mkdir(parents=True, exist_ok=True)
    path = output / "estonia_milp.csv"
    rows = []
    if path.exists():  # resume: keep finished runs
        with open(path) as file:
            rows = list(csv.DictReader(file))
    done = {(int(r["radius_km"]), int(r["k"]), float(r["p"])) for r in rows}
    jobs = [(r, k, p) for k in reversed(SITES) for r in RADII for p in PROBABILITIES
            if (r, k, p) not in done]

    def save():
        rows.sort(key=lambda r: (int(r["radius_km"]), int(r["k"]), float(r["p"])))
        with open(path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(solve, *job) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            save()
            print(f"r={row['radius_km']} k={row['k']} p={row['p']}: {row['status']}, "
                  f"gap {row['gap_percent']:.4f}%, {row['milp_seconds']:.1f} s", flush=True)

    print("Optimal:", sum(str(r["optimal"]) == "True" for r in rows), "of", len(rows))
