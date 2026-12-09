"""Maximum expected covering with unreliable sites.

Each selected site is unavailable (busy, full, broken) independently with
probability p. A cell covered by n selected sites is served with probability
1 - p**n, so the objective is

    expected covered population = sum(population[i] * (1 - p**n[i]))

With p = 0 this is the ordinary maximum covering problem from coverage.py.
Sites are distinct: at most k different cells, each used at most once.
"""

from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import Bounds, LinearConstraint, milp


def covers_matrix(covers):
    """Sparse 0/1 matrix A with A[j, i] = 1 when site j covers cell i.

    Covers are symmetric (same cells are sites and demand points), so A == A.T.
    """
    rows = np.repeat(np.arange(len(covers)), [len(c) for c in covers])
    cols = np.concatenate([np.fromiter(c, dtype=np.int64, count=len(c)) for c in covers])
    A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(covers),) * 2)
    A.sort_indices()
    return A


def site_counts(selected, A):
    """n[i] = number of selected sites covering cell i."""
    n = np.zeros(A.shape[1], dtype=np.int64)
    for j in selected:
        n[A.indices[A.indptr[j]:A.indptr[j + 1]]] += 1
    return n


def expected_score(selected, A, population, p):
    """Expected covered population of a set of distinct sites."""
    assert len(set(selected)) == len(selected), "sites must be distinct"
    n = site_counts(selected, A)
    return float(np.sum(population * (1.0 - p ** n)))


def _cells(A, j):
    return A.indices[A.indptr[j]:A.indptr[j + 1]]


def solve_greedy(A, population, p, k):
    """Add the site with the largest expected gain, k times.

    w[i] = population[i] * (1 - p) * p**n[i] is what one more covering site adds
    for cell i, and gain = A @ w. Picking site j multiplies w by p on its cells,
    so the gains only change for sites near j.
    The objective is submodular, so greedy keeps its (1 - 1/e) guarantee.
    """
    start_time = perf_counter()
    w = population.astype(float) * (1.0 - p)
    gain = A @ w
    chosen = np.zeros(A.shape[0], dtype=bool)
    selected = []
    for _ in range(k):
        masked = np.where(chosen, -np.inf, gain)
        j = int(np.argmax(masked))
        if masked[j] <= 1e-9:
            break
        selected.append(j)
        chosen[j] = True
        cells = _cells(A, j)
        delta = w[cells] * (1.0 - p)
        w[cells] *= p
        gain -= A[cells].T @ delta  # A is symmetric
    return selected, perf_counter() - start_time


def local_search(A, population, p, selected, max_seconds=60.0):
    """Swap local search: replace one chosen site by one unchosen site.

    For each chosen site j: remove it, find the unchosen site s with the largest
    gain given the others, and swap if that beats what j contributed.
    Repeat passes over the chosen sites until a full pass makes no swap.
    Each check costs O(cells near j + number of sites).
    """
    start_time = perf_counter()
    pop = population.astype(float)
    selected = list(selected)
    n = site_counts(selected, A)
    w = pop * (1.0 - p) * p ** n           # value of one more site per cell
    gain = A @ w
    chosen = np.zeros(A.shape[0], dtype=bool)
    chosen[selected] = True
    tolerance = 1e-9 * pop.sum()
    swaps = 0
    passes = 0

    improved = True
    while improved and perf_counter() - start_time < max_seconds:
        improved = False
        passes += 1
        for position in range(len(selected)):
            j = selected[position]
            cells = _cells(A, j)
            w_without = pop[cells] * (1.0 - p) * p ** (n[cells] - 1)
            loss = w_without.sum()          # what j contributes now
            gain_without = gain + A[cells].T @ (w_without - w[cells])
            gain_without[chosen] = -np.inf
            s = int(np.argmax(gain_without))
            if gain_without[s] - loss <= tolerance:
                continue

            # Swap j -> s and update counts, weights and gains.
            changed = np.concatenate([cells, _cells(A, s)])
            n[cells] -= 1
            n[_cells(A, s)] += 1
            changed = np.unique(changed)
            new_w = pop[changed] * (1.0 - p) * p ** n[changed]
            gain += A[changed].T @ (new_w - w[changed])
            w[changed] = new_w
            chosen[j], chosen[s] = False, True
            selected[position] = s
            swaps += 1
            improved = True

    return selected, perf_counter() - start_time, {"swaps": swaps, "passes": passes}


def build_milp(A, population, p, k):
    """MILP for maximum expected covering with distinct sites.

    x[j] binary: open site j.
    y[i, l] in [0, 1] for l = 1..min(k, |N_i|): cell i has at least l open
    sites covering it. Its weight is population[i] * (1 - p) * p**(l - 1).

    max  sum population[i] * (1 - p) * p**(l - 1) * y[i, l]
    s.t. sum(x) <= k
         sum_l y[i, l] <= sum(x[j] for j covering i)

    The weights fall with l, so for integer x the best y fills levels
    1..n[i] and gives population[i] * (1 - p**n[i]). y need not be integer.
    For p = 0 only level 1 has weight, which is the ordinary covering model.
    """
    m = A.shape[0]
    pop = population.astype(float)
    degree = np.diff(A.indptr)
    levels = np.minimum(degree, k) if p > 0 else np.minimum(degree, 1)
    cell_of_y = np.repeat(np.arange(m), levels)
    level_of_y = np.concatenate([np.arange(L) for L in levels])  # l - 1
    weights = pop[cell_of_y] * (1.0 - p) * p ** level_of_y
    ny = len(cell_of_y)

    costs = np.concatenate([np.zeros(m), -weights])
    # Row 0: sum x <= k. Rows 1..m: sum_l y[i, l] - (A.T x)[i] <= 0.
    budget = sparse.csr_matrix(np.concatenate([np.ones(m), np.zeros(ny)])[None, :])
    link = sparse.hstack([-A.T, sparse.csr_matrix(
        (np.ones(ny), (cell_of_y, np.arange(ny))), shape=(m, ny))])
    matrix = sparse.vstack([budget, link]).tocsr()
    upper = np.concatenate([[k], np.zeros(m)])
    integrality = np.concatenate([np.ones(m), np.zeros(ny)])
    return costs, LinearConstraint(matrix, -np.inf, upper), integrality


def solve_milp_scipy(A, population, p, k):
    """Small instances only, used as a cross-check of solve_milp.

    scipy.optimize.milp can't pass threads=1, so on Estonia it hangs (see solve_milp).
    """
    costs, constraint, integrality = build_milp(A, population, p, k)
    result = milp(costs, integrality=integrality, bounds=Bounds(0, 1),
                  constraints=constraint, options={"mip_rel_gap": 0})
    return np.flatnonzero(result.x[:A.shape[0]] > 0.5).tolist(), result


def _highs_module():
    """Public highspy if installed, otherwise the copy bundled inside scipy >= 1.15."""
    try:
        import highspy
        return highspy, highspy.Highs
    except ImportError:
        import scipy.optimize._highspy._core as core
        return core, core._Highs


def solve_milp(A, population, p, k, time_limit=None, start=None, verbose=False):
    """Solve the MILP with HiGHS.

    HiGHS is called directly rather than through scipy.optimize.milp, because
    milp can't set threads. With several threads, HiGHS 1.8 computes an
    "analytic centre" in a background task and waits for it at the end. On
    Estonia that wait lasted over 25 minutes for a model that solved in 6
    seconds, and it ignored the time limit. One thread avoids it.

    start: optional list of sites (e.g. greedy + local search) given to HiGHS
    as a starting solution.

    Returns selected sites, info dict and seconds (model building included).
    """
    start_time = perf_counter()
    h, Highs = _highs_module()
    costs, constraint, integrality = build_milp(A, population, p, k)
    matrix = constraint.A.tocsc()
    n_rows, n_cols = matrix.shape

    lp = h.HighsLp()
    lp.num_col_, lp.num_row_ = n_cols, n_rows
    lp.col_cost_ = costs
    lp.col_lower_, lp.col_upper_ = np.zeros(n_cols), np.ones(n_cols)
    lp.row_lower_, lp.row_upper_ = np.full(n_rows, -np.inf), constraint.ub
    lp.a_matrix_.num_col_, lp.a_matrix_.num_row_ = n_cols, n_rows
    lp.a_matrix_.format_ = h.MatrixFormat.kColwise
    lp.a_matrix_.start_ = matrix.indptr
    lp.a_matrix_.index_ = matrix.indices
    lp.a_matrix_.value_ = matrix.data
    lp.integrality_ = [h.HighsVarType(int(t)) for t in integrality]

    solver = Highs()
    solver.setOptionValue("output_flag", verbose)
    solver.setOptionValue("threads", 1)
    solver.setOptionValue("mip_rel_gap", 0.0)
    if time_limit is not None:
        solver.setOptionValue("time_limit", float(time_limit))
    solver.passModel(lp)

    m = A.shape[0]
    if start is not None:
        x = np.zeros(n_cols)
        x[list(start)] = 1
        # Fill y levels 1..n[i] for each cell, in the same order as build_milp.
        degree = np.diff(A.indptr)
        levels = np.minimum(degree, k) if p > 0 else np.minimum(degree, 1)
        offsets = m + np.concatenate([[0], np.cumsum(levels)[:-1]])
        filled = np.minimum(site_counts(start, A), levels)
        y_index = np.repeat(offsets, filled) + (
            np.arange(filled.sum()) - np.repeat(np.cumsum(filled) - filled, filled))
        x[y_index] = 1
        solution = h.HighsSolution()
        solution.col_value = list(x)
        solver.setSolution(solution)

    solver.run()
    runtime = perf_counter() - start_time

    status = solver.modelStatusToString(solver.getModelStatus())
    info = solver.getInfo()
    values = np.array(solver.getSolution().col_value)
    selected = np.flatnonzero(values[:m] > 0.5).tolist() if len(values) else []
    assert len(selected) <= k
    return selected, {"status": status, "optimal": status == "Optimal",
                      "objective": -info.objective_function_value,
                      "upper_bound": -info.mip_dual_bound,
                      "gap_percent": 100 * info.mip_gap}, runtime
