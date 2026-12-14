"""MILP for expected coverage on all of Estonia.

Takes a while, so it runs as a script rather than in the notebook:

    python estonia_milp.py

Each (radius, k, p) runs in its own process with one HiGHS thread, starting
from the greedy + local search solution, with a time limit. Writes
results/expected/estonia_milp.csv, which expected_coverage.ipynb reads.

    python estonia_milp.py --finish

reruns the runs that hit the time limit with no limit, starting from the best
solution found so far, until they are proved optimal.
"""

import csv
import sys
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


def solve(radius_km, k, p, time_limit=TIME_LIMIT, best_known=None):
    data = np.load(Path("prepared") / "estonia.npz")
    population = data["population"]
    A = covers_matrix(make_covers(data["coordinates"], radius_km))

    greedy, greedy_seconds = solve_greedy(A, population, p, k)
    improved, ls_seconds, _ = local_search(A, population, p, greedy)
    start_value = expected_score(improved, A, population, p)

    start = improved
    if best_known is not None and expected_score(best_known, A, population, p) > start_value:
        start = best_known
    selected, info, milp_seconds = solve_milp(A, population, p, k,
                                              time_limit=time_limit, start=start)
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
    key = lambda r: (int(r["radius_km"]), int(r["k"]), float(r["p"]))
    finish = "--finish" in sys.argv
    best_known = {}
    if finish:  # rerun unproved runs without a time limit
        best_known = {key(r): json.loads(r["selected"]) for r in rows
                      if str(r["optimal"]) != "True"}
        rows = [r for r in rows if key(r) not in best_known]
    done = {key(r) for r in rows}
    jobs = [(r, k, p) for k in reversed(SITES) for r in RADII for p in PROBABILITIES
            if (r, k, p) not in done]
    time_limit = None if finish else TIME_LIMIT

    def save():
        rows.sort(key=lambda r: (int(r["radius_km"]), int(r["k"]), float(r["p"])))
        with open(path, "w", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    with ProcessPoolExecutor(WORKERS) as pool:
        futures = [pool.submit(solve, *job, time_limit, best_known.get(job)) for job in jobs]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            save()
            print(f"r={row['radius_km']} k={row['k']} p={row['p']}: {row['status']}, "
                  f"gap {row['gap_percent']:.4f}%, {row['milp_seconds']:.1f} s", flush=True)

    print("Optimal:", sum(str(r["optimal"]) == "True" for r in rows), "of", len(rows))
