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

`data_preparation.ipynb` loads the data and saves the arrays in `prepared/`. They're already included, so you can use them directly.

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

## Unreliable sites: maximum expected covering

New parameter **p**: the probability that a site can't serve someone when they need it (busy, occupied, full or broken). Sites are unavailable independently of each other with the same p. A cell covered by n chosen sites is served with probability 1 − pⁿ, so we maximise the expected covered population

```
sum(population[i] * (1 - p ** n[i]))
```

This is the maximum expected covering model (MEXCLP), with at most one site per cell. p = 0 is the original problem. With p > 0, covering a cell twice is worth something, so sites overlap in dense areas (see the map below). We ran p = 0, 0.1, 0.3 and 0.5.

Code: `expected_coverage.py` (greedy, swap local search, MILP), `expected_coverage.ipynb` (all runs and plots), `estonia_milp.py` (Estonia MILP, run separately: up to 300 s per instance, 6 in parallel; `--finish` reruns the unproved ones with no time limit). Results are in `results/expected/`: `*_summary.csv`, the chosen sites in `*_selected.json`, and `estonia_milp.csv`.

Evolutionary algorithm: `evolutionary.py` and `evolutionary.ipynb`, results in `results/evolutionary/`. The notebook loads the saved runs by default (`RERUN = False`, a few minutes). Set `RERUN = True` to run them again (about 80 minutes).

```python
from expected_coverage import covers_matrix, expected_score, solve_greedy, local_search, solve_milp

A = covers_matrix(make_covers(coordinates, radius_km=2))
selected, seconds = solve_greedy(A, population, p=0.3, k=5)
selected, seconds, info = local_search(A, population, 0.3, selected)
print(expected_score(selected, A, population, 0.3))
```

### How the algorithms work

Greedy, local search and the MILP use the same idea: **what is one more site worth to a cell?** If a cell of 1000 people is already covered by n chosen sites, one more site adds `1000 * (1 - p) * p ** n` expected people. With p = 0.3:

| sites already covering the cell | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| value of one more site | 700 | 210 | 63 | 19 |

Each extra site is worth p times the previous one. So with p > 0 a second site over a city can beat a first site over a forest. With p = 0 only the first site counts.

**Greedy**: pick k sites one at a time, always taking the site that adds the most right now. After each pick, the cells it covers become worth less (×p), so the gains of nearby sites go down. Only those nearby gains are updated, which makes it take milliseconds even on all of Estonia. It never takes back a pick, so an early choice can block a better combination. Still, the objective has diminishing returns (it's submodular), which guarantees at least 63% (1 − 1/e) of the optimum. In practice it gets about 99%.

**Local search**: start from greedy's sites and try swaps. For each chosen site: remove it, find the best unchosen site to put in its place, and swap if that's better. Keep going until a full pass makes no swap. The score only goes up. It stops at a set that no single swap can improve, which isn't always the optimum: sometimes two sites would have to move at once.

**MILP**: an exact model that a solver (HiGHS) solves with branch and bound. It always finds the best set and proves that nothing is better, but it can take minutes. It starts from the greedy + local search solution, so most of its time goes into the proof. p = 0 is the slowest: overlap is worth nothing, so the leftover sites become a puzzle of tiling the countryside with discs, where many layouts score almost the same and are hard to rule out.

**Evolutionary (EA)**: keeps a population of 40 solutions (sets of k sites). Each generation keeps the 2 best and fills the rest with children. Two parents are each chosen as the best of 3 random members. The child keeps the sites both parents share and fills up to k from the rest. Then each site is swapped with probability 1/k, usually for a nearby site and sometimes for a random one. The first population is greedy's solution plus random sets. The budget is 5,000 fitness evaluations.

**EA + local search (memetic)**: the same, but every child is improved with the swap local search before it is scored, so the population consists of local optima. Each evaluation costs more, so the budget is 500. It gets out of traps that stop greedy and local search: on the worst Tartu case (r = 1 km, k = 3) it finds the optimum the other two miss.

MILP details: x[j] opens site j. y[i, l] means "cell i has at least l open sites covering it", with weight `population[i] * (1 - p) * p ** (l - 1)`. Constraints: `sum(x) <= k` and `sum_l y[i, l] <= sum(x[j] covering i)`. The weights fall with l, so the optimum fills levels in order and y doesn't need to be integer. Solved with HiGHS (bundled with scipy) on **one thread**. With the default threads, HiGHS 1.8 waits at the end for a background "analytic centre" step. On Estonia that wait took more than 25 minutes for a model that was solved in 6 seconds, and it ignored the time limit. `scipy.optimize.milp` can't change the thread count, so `solve_milp` calls HiGHS directly.

Checks: the MILP matches brute force on random small instances, and with p = 0 the expected score equals the plain covered population from `coverage.score`.

### Runtime vs % of optimum

Every instance has a proven optimum, so all % are of the true optimum. The EA runs 3 seeds per instance.

**Tartu** (80 instances: k = 1–20, r = 1–5 km, p = 0, 0.1, 0.3, 0.5)

| | mean | worst | optimal | median time |
|---|---|---|---|---|
| Greedy | 98.95% | 89.3% | 20/80 | 0.5 ms |
| Greedy + local search | 99.45% | 89.3% | 33/80 | 1.4 ms |
| EA | 99.84% | 97.6% | 135/240 | 0.18 s |
| EA + local search | 99.996% | 99.6% | 230/240 | 0.69 s |
| MILP | 100% | 100% | 80/80 | 0.1 s (max 4.1 s) |

**Estonia** (48 instances: k = 50, 100, 200, r = 1–5 km, p = 0, 0.1, 0.3, 0.5)

| | mean | worst | optimal | median time |
|---|---|---|---|---|
| Greedy | 99.47% | 97.8% | 0/48 | 8 ms |
| Greedy + local search | 99.69% | 98.1% | 3/48 | 34 ms |
| EA | 99.59% | 98.1% | 0/144 | 1.1 s |
| EA + local search | 99.95% | 99.4% | 67/144 | 14 s (max 7 min) |
| MILP | 100% | 100% | 48/48 | 27 s (max 3.3 h) |

On Estonia, plain EA only just beats greedy: it starts from greedy and its random swaps rarely improve a 200-site solution within the budget. EA + local search is the best heuristic, and with p = 0.5 it finds the optimum in 35 of 36 runs. On Tartu, EA + local search is close to the MILP in both quality and time.

The worst Tartu case for greedy (r = 1 km, k = 3, p = 0, 89.3%) is a local optimum that one swap can't escape. For Estonia the MILP starts from the greedy + local search solution. Three runs hit the 300 s limit, all k = 200, r = 5 km. Rerun with no limit, p = 0.5 was proved optimal in 186 s and p = 0.1 in 987 s (which also found a slightly better solution). p = 0 was still unproved after more than an hour: overlap is worth nothing there, so many layouts score almost the same and branch and bound can rule out very few. Our earlier exact solver for p = 0 (`exact_solver.ipynb`, now only in git history) had proved it optimal in 12,043 s (3.3 h): 1,294,306 people, 0.14% more than the 300 s MILP solution. `estonia_milp.csv` uses that result for this run.

![Tartu runtime vs optimum](results/expected/tartu_runtime_vs_optimum.png)

![Estonia runtime vs optimum](results/expected/estonia_runtime_vs_optimum.png)

All five methods, p = 0 (dot: median time and mean %, bars: range and worst run):

![Runtime vs quality, all methods](results/evolutionary/runtime_vs_quality.png)

Best solution so far over time, Estonia r = 2 km, k = 100:

![EA convergence](results/evolutionary/estonia_k100_r2km_convergence.png)

The greedy trap: on Tartu, r = 1 km, k = 3, greedy's first site blocks the best pair, and the EA finds it:

![Greedy trap](results/evolutionary/tartu_k3_r1km_greedy_trap.png)

### Effect of p

![Tartu optimal expected coverage by p](results/expected/tartu_optimal_by_p.png)

![Estonia greedy + local search](results/expected/estonia_results.png)

All methods by p (solid: mean, dashed: worst):

![Quality by p](results/evolutionary/quality_by_p.png)

### Estonia map

k = 200, radius 5 km, p = 0.3. Colour shows the chance that someone in the cell is served. Sites cluster in Tallinn, Tartu, Pärnu and Narva, so that 69% of people have 3 or more sites in reach. Greedy + local search (85.8% expected served) and EA + local search (85.9%) share 154 of their 200 sites. The other 46 differ mostly by small shifts inside the cities.

![Estonia map, greedy + local search vs EA](results/evolutionary/estonia_k200_r5km_p0.3_vs_greedy.png)

Greedy + local search alone: [map](results/expected/estonia_k200_r5km_p0.3.png). p = 0, greedy vs EA + local search: [map](results/evolutionary/estonia_k200_r5km_vs_greedy.png).
