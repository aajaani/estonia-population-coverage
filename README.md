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

## Evolutionary algorithm

A population-based search for the same problem, with p = 0 and with unreliable sites. It is compared with greedy, greedy + local search and the MILP on the same instances: Tartu k = 1–20, Estonia k = 50, 100, 200, r = 1–5 km, p = 0, 0.1, 0.3, 0.5, 3 seeds each.

Code: `evolutionary.py` (the algorithm), `evolutionary.ipynb` (all runs and plots). Results are in `results/evolutionary/`: `*_summary.csv` and the chosen sites in `*_selected.json`; p > 0 runs have `_unreliable` in the name.

```python
from expected_coverage import covers_matrix
from evolutionary import evolutionary

A = covers_matrix(make_covers(coordinates, radius_km=2))
selected, seconds, info = evolutionary(A, population, k=5, budget=500, p=0.3, memetic=True)
print(info["best_score"])
```

**Evolutionary algorithm (EA)**: a solution is a set of k distinct sites, fitness is `expected_score`. The population of 40 starts from the greedy solution plus random ones. Each generation keeps the 2 best and fills the rest with children: each parent is the best of 3 random solutions (tournament), crossover (probability 0.8) keeps the sites both parents share and fills up to k from the others, and mutation moves each site with probability 1/k, to a site within the radius 80% of the time and anywhere 20%. The budget is the number of fitness evaluations (5,000). A child identical to a parent reuses its score, and the search stops early after 20 generations that try nothing new.

**EA + local search (memetic)**: the same, but every child is improved by `local_search` before it is scored. Each evaluation costs much more time, so the budget is 500 and the two are compared by seconds.

Without local search, the greedy solution takes over the population and random swaps rarely find the move that helps. Local search gives each child that move, and the population keeps the variety.

Checks: both versions find the optimum on 90 random small instances solved by brute force and all 768 saved solutions were re-scored from the result files.

### Results

% is against the proved optimum for Tartu and HiGHS's upper bound for Estonia, as above. Runtime includes the greedy start.

| | EA | EA + local search |
|---|---|---|
| **Tartu** (240 runs: 20 instances, 4 values of p, 3 seeds) | mean 99.84%, worst 97.6%, optimal 135/240, median 0.18 s | mean 99.996%, worst 99.6%, optimal 230/240, median 0.7 s |
| **Estonia** (144 runs: 12 instances, 4 values of p, 3 seeds) | mean 99.58%, worst 98.1%, median 1.1 s | mean 99.94%, worst 99.4%, 65/144 reach the MILP bound, median 14 s, max 433 s |

EA + local search escapes greedy's worst case (Tartu, r = 1 km, k = 3: 89.3%) and finds the optimum with every seed. On Estonia its worst seed beats greedy + local search on 45 of 48 instances. The plain EA is below greedy + local search on Estonia: it needs local search to scale. With p > 0, local search keeps finding small improvements, so EA + local search gets slower as p grows (median 8.6 s at p = 0, 29 s at p = 0.5), while the MILP gets faster (36 s to 6 s). At p = 0.3 and 0.5 the MILP is both exact and faster on Estonia.

![Runtime vs quality](results/evolutionary/runtime_vs_quality.png)

![Quality by p](results/evolutionary/quality_by_p.png)

### Greedy's trap

![Greedy trap](results/evolutionary/tartu_k3_r1km_greedy_trap.png)

### Quality over time

![Convergence](results/evolutionary/estonia_k100_r2km_convergence.png)

### Estonia maps

k = 200, radius 5 km, p = 0. EA + local search moves 87 of greedy's 200 sites, mostly over short distances, and covers 6,547 more people.

![Estonia map vs greedy](results/evolutionary/estonia_k200_r5km_vs_greedy.png)

The same k and radius with p = 0.3, the instance of the greedy + local search map in the unreliable-sites section. Colour shows the chance that someone in the cell is served. EA + local search differs from greedy + local search in 46 of 200 sites, almost all inside cities, where overlapping sites matter when p > 0, and serves 864 more people on average.

![Estonia map vs greedy, p = 0.3](results/evolutionary/estonia_k200_r5km_p0.3_vs_greedy.png)
