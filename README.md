# Estonia population coverage

**Algorithmics (MTAT.03.238)** project

Aaron Anders Jaani, Marten Mathias Jaani and Richard Raun 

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
