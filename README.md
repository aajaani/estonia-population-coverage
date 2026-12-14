# Estonia population coverage

**Algorithmics (MTAT.03.238)** project

Aaron Anders Jaani, Marten Mathias Jaani and Richard Mario Raun 

We pick k sites and try to cover as many people as possible within a given radius.

Data is the 2025 population grid from [Statistics Estonia](https://www.stat.ee/en/find-statistics/spatial-data). The original CSV and shapefile files are included so data prep can be rerun.

To set up:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Open the notebooks from this folder and select this repo's .venv as the Python environment.

`data_preparation.ipynb` loads the data and saves the arrays in `prepared/`. They're already included, so you can use them directly. `exact_solver.ipynb` finds the optimal solutions.

For the algorithms, load `prepared/tartu_small.npz` or `prepared/estonia.npz`. Both contain coordinates, population and grid_ids. Sites are the populated cell centres, indexed from 0.

```python
import numpy as np
from coverage import make_covers, score

data = np.load("prepared/tartu_small.npz")
coordinates = data["coordinates"]
population = data["population"]
covers = make_covers(coordinates, radius_km=2)

selected = [0, 10, 20]  # replace with your algorithm's choices
print(score(selected, covers, population))
```

Use at most k distinct sites. Time your algorithm after building covers.

The exact results are in `results/combinations/summary.csv`, with selected sites in the JSON files. We tested k = 1, 3, 5, 10, 20 on both datasets, plus 50, 100, 200 for Estonia. Radii are 1, 2, 3, 5 km. All 52 cases were proved optimal. Compare using the same dataset, radius and k: `100 * your_score / optimal_score`.

## Unreliable sites: maximum expected covering

New parameter **p**: the probability that a site can't serve someone when they need it (busy, occupied, full or broken). Sites are unavailable independently of each other with the same p. A cell covered by n chosen sites is served with probability 1 − pⁿ, so we maximise the expected covered population

```
sum(population[i] * (1 - p ** n[i]))
```

This is the maximum expected covering model (MEXCLP), with at most one site per cell. p = 0 is the original problem. With p > 0, covering a cell twice is worth something, so sites overlap in dense areas (see the map below). We ran p = 0, 0.1, 0.3 and 0.5.

Code: `expected_coverage.py` (greedy, swap local search, MILP), `expected_coverage.ipynb` (all runs and plots), `estonia_milp.py` (Estonia MILP, run separately: up to 300 s per instance, 6 in parallel). Results are in `results/expected/`: `*_summary.csv`, the chosen sites in `*_selected.json`, and `estonia_milp.csv`.

```python
from expected_coverage import covers_matrix, expected_score, solve_greedy, local_search, solve_milp

A = covers_matrix(make_covers(coordinates, radius_km=2))
selected, seconds = solve_greedy(A, population, p=0.3, k=5)
selected, seconds, info = local_search(A, population, 0.3, selected)
print(expected_score(selected, A, population, 0.3))
```

**Greedy**: add the site with the largest expected gain, k times. One more site covering cell i adds `population[i] * (1 - p) * p ** n[i]`. The objective is still submodular, so the (1 − 1/e) guarantee holds. With p = 0 it picks exactly the same sites as `greedy.ipynb`.

**Local search**: start from greedy. For each chosen site, take it out, find the best unchosen replacement given the others, and swap if that's an improvement. Repeat until a full pass makes no swap.

**MILP**: x[j] opens site j. y[i, l] means "cell i has at least l open sites covering it", with weight `population[i] * (1 - p) * p ** (l - 1)`. Constraints: `sum(x) <= k` and `sum_l y[i, l] <= sum(x[j] covering i)`. The weights fall with l, so the optimum fills levels in order and y doesn't need to be integer. Solved with HiGHS (bundled with scipy) on **one thread**. With the default threads, HiGHS 1.8 waits at the end for a background "analytic centre" step. On Estonia that wait took more than 25 minutes for a model that was solved in 6 seconds, and it ignored the time limit. `scipy.optimize.milp` can't change the thread count, so `solve_milp` calls HiGHS directly.

Checks: the MILP matches brute force on random small instances. With p = 0, greedy matches the old greedy and the MILP matches `results/combinations` (Tartu and Estonia).

### Runtime vs % of optimum

| | Greedy | Greedy + local search | MILP |
|---|---|---|---|
| **Tartu** (80 runs: k = 1–20, r = 1–5 km, 4 values of p) | mean 98.95%, worst 89.3%, median 0.4 ms | mean 99.45%, worst 89.3%, median 1.2 ms | 100% (all proved optimal), median 0.1 s, max 3.7 s |
| **Estonia** (48 runs: k = 50, 100, 200, r = 1–5 km, 4 values of p) | mean 99.47%, worst 97.8%, median 8 ms | mean 99.69%, worst 98.1%, median 32 ms | 45/48 proved optimal, median 27 s, 300 s limit |

Local search finds the optimum in 33/80 Tartu runs, against 20/80 for plain greedy. The worst Tartu case (r = 1 km, k = 3, p = 0, 89.3%) is a local optimum that one swap can't escape. For Estonia the MILP starts from the greedy + local search solution. The three runs that hit the limit are all k = 200, r = 5 km, with final gaps of 0.18%, 0.02% and 0.001%. There, % is measured against HiGHS's proven upper bound, so it is a lower bound on the real % of optimum.

![Tartu runtime vs optimum](results/expected/tartu_runtime_vs_optimum.png)

![Estonia runtime vs optimum](results/expected/estonia_runtime_vs_optimum.png)

### Effect of p

![Tartu optimal expected coverage by p](results/expected/tartu_optimal_by_p.png)

![Estonia greedy + local search](results/expected/estonia_results.png)

### Estonia map

Greedy + local search, k = 200, radius 5 km, p = 0.3. Colour shows the chance that someone in the cell is served. Sites cluster in Tallinn, Tartu, Pärnu and Narva, so that 69% of people have 3 or more sites in reach.

![Estonia map](results/expected/estonia_k200_r5km_p0.3.png)
