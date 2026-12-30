"""Cells that hold thousands of molecules or are very large, panels in which one gene marks one kind of cell, and the nulls
that the rules for them must keep: smooth tissue without cells, and molecules read more than once."""
from __future__ import annotations

import numpy as np
import pytest
import pytest
ndimage = pytest.importorskip('scipy.ndimage')

import septum
from septum import _core, reference
from septum import solver as fs


def _ari(a, b):
    from conftest import adjusted_rand_score
    return float(adjusted_rand_score(a, b))


def _genes(n, G=300, seed=1):
    p = 1.0 / np.arange(1, G + 1)
    return np.random.default_rng(seed).choice(G, n, p=p / p.sum()).astype(np.int32)


def _soft_cells(side, per, pitch=14.0, spread=3.5, layers=1, seed=0):
    """Cells whose density falls off like a bell on a jittered lattice."""
    rng = np.random.default_rng(seed)
    gx, gy, gz = np.meshgrid(np.arange(side), np.arange(side), np.arange(layers))
    centre = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]) * pitch + rng.normal(0.0, 0.08 * pitch, (gx.size, 3))
    c = np.repeat(np.arange(len(centre)), per)
    return centre[c] + rng.normal(0.0, spread, (c.size, 3)), c


@pytest.mark.parametrize("per, unit", [(100, 1.0), (1500, 1.0), (3000, 1.0), (3000, 7.0)])
def test_cells_at_any_number_of_molecules_and_any_size(per, unit):
    p, c = _soft_cells(12, per)
    r = septum.segment(unit * p[:, 0], unit * p[:, 1], _genes(len(p), 2000), n_threads=4)
    assert abs(r.n_cells - 144) < 30 and _ari(c, r.cell_id) > 0.7


def test_deep_stacks():
    p, c = _soft_cells(5, 3000, layers=4, pitch=12.0, spread=2.5)
    r = septum.segment(p[:, 0], p[:, 1], _genes(len(p)), z=p[:, 2], n_threads=4)
    assert r.diagnostics["layers"] > 6 and _ari(c, r.cell_id) > 0.7


def _round_cells(side=16, per=120, pitch=12.0, seed=0):
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(side), np.arange(side))
    centre = np.column_stack([gx.ravel(), gy.ravel()]) * pitch + rng.normal(0.0, 1.2, (gx.size, 2))
    c = np.repeat(np.arange(len(centre)), per)
    d, a = 5.0 * np.sqrt(rng.random(c.size)), rng.uniform(0.0, 2.0 * np.pi, c.size)
    return centre[c, 0] + d * np.cos(a), centre[c, 1] + d * np.sin(a), c, np.where(d < 2.5, c + 1, 0).astype(np.int64)


def _one_gene_one_kind(c, G, kinds, seed=7):
    rng = np.random.default_rng(seed)
    own = rng.integers(0, kinds, int(c.max()) + 1)[c] * (G // kinds) + rng.integers(0, G // kinds, c.size)
    return np.where(rng.random(c.size) < 0.95, own, rng.integers(0, G, c.size)).astype(np.int32)


@pytest.mark.parametrize("G, kinds", [(1, 1), (2, 2), (8, 8), (16, 8)])
def test_genes_that_each_mark_one_kind_of_cell(G, kinds):
    x, y, c, nucleus = _round_cells()
    g = _one_gene_one_kind(c, G, kinds)
    for prior, least in ((None, 0.65), (nucleus, 0.9)):
        assert _ari(c, septum.segment(x, y, g, prior_cell_id=prior, n_threads=4).cell_id) > least


@pytest.mark.parametrize("density", [0.25, 4.0])
@pytest.mark.parametrize("more", [0.5, 2.0])
def test_molecules_read_again_are_no_cells(density, more):
    rng, n = np.random.default_rng(8), 40_000
    x, y = rng.uniform(0.0, np.sqrt(n / density), (2, n))
    g, i = _genes(n, 90), rng.integers(0, n, int(more * n))
    for away in (0.03, 0.2):
        xx, yy = np.r_[x, x[i] + rng.normal(0.0, away, i.size)], np.r_[y, y[i] + rng.normal(0.0, away, i.size)]
        assert septum.segment(xx, yy, np.r_[g, g[i]], n_threads=4).n_cells == 0


@pytest.mark.parametrize("smooth_um", [15.0, 30.0])
def test_smooth_tissue_without_cells(smooth_um):
    rng = np.random.default_rng(0)
    f = np.exp(1.2 * ndimage.gaussian_filter(rng.normal(size=(300, 300)), 6) * 12.0 * np.sqrt(np.pi))
    f = ndimage.gaussian_filter(f, smooth_um / 2.0)
    for n in (60_000, 600_000):
        q = rng.choice(f.size, n, p=f.ravel() / f.sum())
        x, y = (q % 300 + rng.random(n)) * 2.0, (q // 300 + rng.random(n)) * 2.0
        assert septum.segment(x, y, _genes(n, 90), n_threads=4).n_cells == 0


def test_new_kernels_equal_their_reference():
    x, y, c, _ = _round_cells(side=8, per=60)
    rng = np.random.default_rng(3)
    w = rng.uniform(1.0, 9.0, x.size)
    z = rng.uniform(0.0, 30.0, x.size)
    for g in (_genes(x.size, 40), _one_gene_one_kind(c, 8, 8), np.zeros(x.size, np.int32)):
        for weights in (None, w):
            a, b = (fs._Field(x, y, z, g, None, weights, 3, K) for K in (_core, reference))
            assert np.array_equal(a.half, b.half) and set(np.unique(a.half)) == {0, 1}
            for s, L in ((a.gap, 1), (2.0 * a.gap, 1), (2.0 * a.gap, 9)):
                layer, px, h, wd, k, kz = a.grid(s, fs.COARSE, L)
                args = (a.X, a.Y, layer, a.half, a.Wq, a.start, a.side, a.nx, a.ny, px, h, wd, L, k, kz, float(fs.COARSE), 256.0 if a.Wq.size else 1.0)
                p, q = _core.passes(*args), reference.passes(*args)
                assert p[:2] == q[:2] and p[2] == pytest.approx(q[2], rel=1e-12)
