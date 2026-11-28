"""Shared functions. Site and demand IDs are zero-based array indices."""

import numpy as np


def make_covers(coordinates, radius_km):
    """Each populated cell is both a demand point and a candidate site.

    Coordinates are in metres. Include points exactly on the radius.
    Calculate one site's distances at a time, avoiding a full distance matrix.
    """
    covers = []
    for point in coordinates:
        distances2 = np.sum((coordinates - point) ** 2, axis=1)
        covers.append(set(np.flatnonzero(distances2 <= (radius_km * 1000) ** 2)))
    return covers


def covered_cells(selected, covers):
    """Union of the demand cells covered by the selected site IDs."""
    covered = set()
    for j in selected:
        covered.update(covers[j])
    return covered


def score(selected, covers, population):
    """Covered population, counting each cell only once.

    This evaluates coverage; each optimiser must enforce its own k-site limit.
    """
    covered = covered_cells(selected, covers)
    return sum(int(population[i]) for i in covered)
