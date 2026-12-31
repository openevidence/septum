"""Where nuclei are given in one part of a field only, the nearest one may be far away.  It must be found as fast and as surely as ever."""
from __future__ import annotations

import time

import numpy as np
import pytest

from septum import _core, reference
from septum import solver as S


def field(side: int, share: float, seed: int = 0) -> S._Field:
    """One molecule in every unit square on the average, and nuclei of 28 of them in the left part of the field only."""
    rng = np.random.default_rng(seed)
    n = side * side
    x, y = rng.uniform(0.0, side, (2, n))
    row, col = (y // 12).astype(np.int64), (x // 12).astype(np.int64)
    inside = (np.hypot(x - 12 * col - 6, y - 12 * row - 6) < 3.0) & (x < share * side)
    return S._Field(x, y, None, S._codes(rng.integers(0, 50, n)), np.where(inside, row * side + col + 1, 0), None, 2, _core)


def seconds(f: S._Field) -> float:
    took = []
    for _ in range(3):
        t = time.perf_counter()
        f.nearest(np.empty(0, dtype=np.float32), np.ones(f.n, dtype=np.bool_))
        took.append(time.perf_counter() - t)
    return min(took)


def test_far_from_all_nuclei_the_search_costs_as_much_as_near_them():
    """Before, every molecule looked through all squares up to its nearest nucleus: a hundred times slower on this small field, and
    hours on a whole slide with nuclei in one part of it."""
    assert seconds(field(500, 0.1)) < 8.0 * seconds(field(500, 1.0)) + 0.05


@pytest.mark.parametrize("share", [0.1, 1.0])
def test_the_nearest_nucleus_is_the_nearest(share):
    f = field(60, share)
    live = np.random.default_rng(1).random(f.n) < 0.8
    none = np.empty(0, dtype=np.float32)
    for other in (False, True):
        ask = f.X, f.Y, none, f.nuc, live, f.start, f.side, f.nx, f.ny, other
        for a, b in zip(_core.nearest(*ask, 3), reference.nearest(*ask, 1)):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
