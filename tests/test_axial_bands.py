"""Whole-depth vote tapes agree across axial and lateral partitions."""
import numpy as np
import pytest

from septum import _core, reference
from septum.solver import _kernel


@pytest.mark.parametrize("levels", [1, 28, 133])
@pytest.mark.parametrize("pool", [1, 3])
def test_projected_and_native_votes(levels, pool):
    # Repeated, weighted deposits and incomplete pooling blocks on all axes.
    rng = np.random.default_rng(87)
    h, w, n = 17, 22, 2003
    x, y = rng.uniform(size=(2, n)).astype(np.float32)
    x *= w
    y *= h
    z = rng.integers(0, levels, n, dtype=np.int32)
    x[1::3] = x[:-1:3]
    y[1::3] = y[:-1:3]
    z[1::3] = z[:-1:3]
    half = rng.integers(0, 2, n, dtype=np.uint8)
    half[1::3] = half[:-1:3]
    weight = rng.integers(0, 31, n, dtype=np.int64)
    side = 8.0
    nx, ny = 1 + int(w // side), 1 + int(h // side)
    start, order = _core.cell_sort(x, y, side, nx, ny)
    args = (x[order], y[order], z[order], half[order], weight[order], start, side, nx, ny,
            1.0, h, w, levels, _kernel(1.25), _kernel(1.0), 2, 3)
    up, down, disagree, seen, top, _ = reference.vote_map(*args, 32, 1)
    row, col = np.nonzero(seen)
    width = (seen.shape[1] + pool - 1) // pool
    keys, index = np.unique((row // pool) * width + col // pool, return_inverse=True)
    for workers, tile in [(1, 32), (7, 32), (5, 5)]:
        projected = _core.volume_sample(*args, tile, workers, pool, True)
        native = _core.volume_sample(*args, tile, workers, pool, False)
        assert projected.top == native.top == top
        np.testing.assert_array_equal(projected.keys(), keys)
        native_keys, groups = np.unique(native.keys() % (native.height * native.width), return_inverse=True)
        np.testing.assert_array_equal(native_keys, keys)
        for source, value, full in zip((up, down, disagree), projected.events(), native.events()):
            np.testing.assert_array_equal(value, np.bincount(index, weights=source[seen]))
            np.testing.assert_array_equal(value, np.bincount(groups, weights=full))
