"""Evolutionary algorithm for maximum covering.

A solution is a list of k distinct sites. Fitness is expected_score from
expected_coverage.py. With p = 0 (the default) that is the ordinary covered
population and with p > 0 each site is unavailable with probability p.

The budget is the number of fitness evaluations. Every scored candidate
counts and unchanged candidates (elites, children identical to a parent)
reuse their stored score for free.
"""
from time import perf_counter

import numpy as np

from expected_coverage import expected_score, local_search, solve_greedy

class BudgetExhausted(Exception):
    pass

def tournament(P, scores, size, rng):
    """Pick a defined number (size) of random members and return the best
    one with its score."""
    picked = rng.choice(len(P), size=size, replace=False)
    best = max(picked, key=lambda i: scores[i])
    return P[best], scores[best]

def crossover(parent_a, parent_b, k, rng):
    """Keep the sites both parents agree on, fill up to k from the rest."""
    child = set(parent_a) & set(parent_b)
    pool = list((set(parent_a) | set(parent_b)) - child)
    rng.shuffle(pool)
    child.update(pool[:k - len(child)])
    return [int(j) for j in child]

def mutate(S, mutation_rate, near_rate, A, n_sites, rng):
    """Swap each site with probability mutation_rate.

    With probability near_rate(default as 0.8) the new site is an unchosen
    site within the radius of the old one (a small move), otherwise any
    unchosen site (a jump). If every site within the radius is already
    chosen, then it jumps instead.
    """
    S = list(S)
    chosen = set(S)
    for position, j in enumerate(S):
        if rng.random() >= mutation_rate:
            continue
        s = None
        if rng.random() < near_rate:
            in_radius = A[j].indices
            nearby = [c for c in in_radius if c not in chosen]
            if nearby:
                s = int(rng.choice(nearby))
        while s is None or s in chosen:
            s = int(rng.integers(n_sites))
        chosen.discard(j)
        chosen.add(s)
        S[position] = s
    return S

def evolutionary(A, population, k, budget, pop_size=40, seed=0, seed_greedy=True,
                 p=0.0, tournament_size=3, crossover_rate=0.8, mutation_rate=None,
                 near_rate=0.8, elite=2, memetic=False, max_stall=20):
    """Generational evolutionary algorithm with elitism.

    A: covers_matrix (A[j, i] = 1 when site j covers cell i).
    mutation_rate defaults to 1/k, so on average one swap per child.
    memetic: improve every child with local_search before scoring it.
    Stops when the budget is used or after max_stall generations in a row
    that try nothing new.

    Returns (best sites, seconds, info). info has the evaluations used,
    generations, best-so-far after every evaluation (history) and the seconds
    at which each evaluation finished (history_seconds).
    """
    rng = np.random.default_rng(seed)
    n_sites = A.shape[0]
    if mutation_rate is None:
        mutation_rate = 1.0 / k
    evaluations = 0
    best_score, best = -np.inf, None
    history = []
    history_seconds = []

    # Fitness: every call costs one evaluation
    def fitness(S):
        nonlocal evaluations, best_score, best
        if evaluations >= budget:
            raise BudgetExhausted
        evaluations += 1
        f = expected_score(list(S), A, population, p)
        if f > best_score:
            best_score, best = f, list(S)
        history.append(best_score)
        history_seconds.append(perf_counter() - start_time)
        return f

    start_time = perf_counter()
    generations = 0
    stalled = 0

    try:
        # 1. Initial population
        P = []
        if seed_greedy:
            greedy = solve_greedy(A, population, p, k)[0]
            if len(greedy) == k:  # skip if greedy used fewer than k sites
                P.append(greedy)
        while len(P) < pop_size:
            P.append(rng.choice(n_sites, size=k, replace=False).tolist())
        scores = [fitness(S) for S in P]

        # 2. Generations
        while evaluations < budget:
            evaluations_before = evaluations
            order = np.argsort(scores)[::-1]
            next_P = [P[i] for i in order[:elite]] # elite scores are kept
            next_scores = [scores[i] for i in order[:elite]]

            while len(next_P) < pop_size:
                parent_a, score_a = tournament(P, scores, tournament_size, rng)
                parent_b, score_b = tournament(P, scores, tournament_size, rng)
                if rng.random() < crossover_rate:
                    child = crossover(parent_a, parent_b, k, rng)
                else:
                    child = list(parent_a)
                child = mutate(child, mutation_rate, near_rate, A, n_sites, rng)
                if memetic:
                    child = local_search(A, population, p, child)[0] # Marten's swap local search

                if set(child) == set(parent_a):   # unchanged meaning no extra evaluation
                    child_score = score_a
                elif set(child) == set(parent_b):
                    child_score = score_b
                else:
                    child_score = fitness(child)
                next_P.append(child)
                next_scores.append(child_score)

            P, scores = next_P, next_scores
            generations += 1
            if evaluations == evaluations_before: # nothing new was tried
                stalled += 1
                if stalled >= max_stall:
                    break
            else:
                stalled = 0

    except BudgetExhausted:
        pass
    runtime = perf_counter() - start_time

    assert len(best) == len(set(best)) <= k # check for duplicates and at most k sites
    return best, runtime, {"evaluations": evaluations, "generations": generations,
                           "best_score": best_score, "history": history,
                           "history_seconds": history_seconds,
                           "stalled": stalled >= max_stall}