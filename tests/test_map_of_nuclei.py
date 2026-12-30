"""Without given nuclei, molecules climb to where the genes of nuclei prevail, be nuclei brighter or darker than the cell."""

import numpy as np
import pytest

import septum
from septum import _core, reference, solver


def packed(seed, nucleus, side=16, spacing=10.0, radius=3.0, clumps=15, held=8, wide=1.4):
    """Cells side by side, each in one square of a jittered lattice, with a nucleus `nucleus` times as dense as the cytoplasm.
    RNA lies in clumps, and most of it where cells meet, as in many tissues.  Two thirds of the genes tell nuclei from cytoplasm."""
    rng = np.random.default_rng(seed)
    row, col = (v.ravel() for v in np.meshgrid(np.arange(side), np.arange(side), indexing="ij"))
    cy, cx = ((v + 0.5) * spacing + rng.normal(0.0, 0.4, v.size) for v in (row, col))
    far = lambda x, y: np.sqrt(((x[:, None] - cx) ** 2 + (y[:, None] - cy) ** 2).min(1))
    x, y = rng.uniform(0.0, side * spacing, (2, 4 * clumps * side * side))
    d = far(x, y)
    dense = np.where(d < radius, nucleus, 1.0 + (d > 0.6 * spacing))
    keep = np.nonzero(rng.random(x.size) < dense / max(nucleus, 2.0))[0]
    keep = np.repeat(keep, rng.poisson(held, keep.size))
    x, y = (np.clip(v[keep] + rng.normal(0.0, wide, keep.size), 0.0, side * spacing) for v in (x, y))
    inside = far(x, y) < radius
    kind = rng.random(x.size)
    gene = np.where(kind < 1 / 3, rng.integers(40, 60, x.size), np.where((kind < 1 / 3 + 0.5) == inside, rng.integers(0, 20, x.size), rng.integers(20, 40, x.size)))
    return x, y, gene, ((x[:, None] - cx) ** 2 + (y[:, None] - cy) ** 2).argmin(1)


def agreement(a, b):
    """The adjusted Rand index of two divisions."""
    pairs = lambda n: float((n * (n - 1.0) / 2.0).sum())
    count = lambda v: np.unique(v, return_counts=True)[1].astype(float)
    both = pairs(count(a.astype(np.int64) * (int(b.max()) + 1) + b))
    one, two, all_ = pairs(count(a)), pairs(count(b)), a.size * (a.size - 1.0) / 2.0
    return (both - one * two / all_) / (0.5 * (one + two) - one * two / all_)


@pytest.mark.parametrize("nucleus, least", [(0.4, 0.45), (1.0, 0.6), (2.0, 0.78)])
def test_cells_are_found_whether_their_nuclei_are_dark_or_bright(nucleus, least):
    x, y, gene, cell = packed(1, nucleus)
    found = septum.segment(x, y, gene)
    assert agreement(np.asarray(found.cell_id), cell) > least
    phases = found.diagnostics["phases"]
    assert phases["spread"] > 0.0 and phases["bulge"] > phases["cave"]


@pytest.mark.parametrize("deep, counted", [(False, False), (False, True), (True, False), (True, True)])
def test_kernels_of_the_map_equal_the_reference(deep, counted):
    rng = np.random.default_rng(3)
    n, layers = 700, 3 if deep else 1
    x, y, z = rng.uniform(0, 22, n), rng.uniform(0, 15, n), rng.uniform(0, 3, n)
    mass = rng.integers(1, 5, n).astype(float) if counted else None
    f = solver._Field(x, y, z if deep else None, rng.integers(0, 12, n), None, mass, 2, _core)
    s = 4.0 * f.gap
    layer, px, h, w, k, kz = f.grid(s, 4, layers)
    unit = solver._WEIGHT_SCALE if counted else 1.0
    score = np.rint(rng.normal(0, 0.5, 12) * 1024).astype(np.int64)[f.gene] * (f.Wq if counted else 1)
    one, two = (f.X, f.Y, layer, f.half, f.Wq), (f.start, f.side, f.nx, f.ny)
    seen = reference.survey(*one, score, *two, 1 / 1024, unit, px, h, w, layers, k, kz, 32, 1)
    usual = seen[0] / seen[1] * unit * 4096
    turn = reference.corners(*one, score, *two, 0.1 * usual, px, h, w, layers, k, solver._kernel(4 * s / px), kz, 32, 1)
    at = ((f.Y + 0.5 * px) / px).astype(np.int64) * w + ((f.X + 0.5 * px) / px).astype(np.int64)
    at += layer.astype(np.int64) * h * w if deep else 0
    shape = [usual, 3.0, 0.01, 0.3 * usual]
    top = at.copy()
    height, *rims = reference.climb_rims(top, *one, *two, px, h, w, layers, k, kz, 4.0, 32, 1, score, shape)
    for tile, threads in ((32, 1), (7, 3), (256, 2)):
        assert _core.survey(*one, score, *two, 1 / 1024, unit, px, h, w, layers, k, kz, tile, threads) == seen
        assert _core.corners(*one, score, *two, 0.1 * usual, px, h, w, layers, k, solver._kernel(4 * s / px), kz, tile, threads) == turn
        got = at.copy()
        level, *edges = _core.climb_rims(got, *one, *two, px, h, w, layers, k, kz, 4.0, tile, threads, score, shape)
        assert np.array_equal(got, top) and np.array_equal(level, height)
        assert edges[1].sum() == rims[1].sum()
        for which in (0, 1):
            want, have, pair = at.copy(), at.copy(), top.copy()
            reference.climb(want, which, *one, *two, px, h, w, layers, k, kz, 4.0, 32, 44, 1, score, shape)
            _core.climb_pair(have, pair, which, *one, *two, px, h, w, layers, k, kz, 4.0, tile, threads, score, shape)
            assert np.array_equal(have, want)
