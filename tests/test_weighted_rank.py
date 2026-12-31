"""Weights are relative: their units and the order of the rows must not change the gene ranking or the labels."""
from __future__ import annotations

import numpy as np
import pytest

import septum
from septum.solver import _frequent

SCALES = (0.1, 1 / 3, 7.3, 1e-4, 1e4)


def _tissue(seed):
    """16 cells of 5 kinds on a jittered grid, with whole-count weights and nuclei; many genes have equal totals."""
    rng = np.random.default_rng(seed)
    grid = np.linspace(15, 75, 4)
    centers = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2) + rng.uniform(-2.5, 2.5, (16, 2))
    owner = np.repeat(np.arange(16), rng.poisson(45, 16))
    angle, radius = rng.uniform(0, 2 * np.pi, owner.size), 6 * np.sqrt(rng.random(owner.size))
    xy = centers[owner] + (radius * np.array([np.cos(angle), np.sin(angle)])).T
    marker = 6 * (owner % 5) + rng.integers(0, 6, owner.size)
    gene = np.where(rng.random(owner.size) < 0.6, marker, rng.integers(0, 30, owner.size))
    xy, gene = np.r_[xy, rng.uniform(0, 90, (80, 2))], np.r_[gene, rng.integers(0, 30, 80)]
    nuclei = np.r_[np.where(radius < 3, owner + 1, 0), np.zeros(80, dtype=np.int64)]
    return xy[:, 0], xy[:, 1], gene, 1.0 + rng.poisson(2.0, gene.size), nuclei, rng


def _nuclear_tissue(seed):
    """16 cells whose nuclei hold genes the cytoplasm lacks, so the stain-free solver weighs the genes again."""
    rng = np.random.default_rng(seed)
    cx, cy = np.repeat(14.0 * np.stack(np.divmod(np.arange(16), 4)) + 7.0, 260, axis=1)
    inner = np.tile(np.arange(260) < 60, 16)
    angle, radius = rng.uniform(0, 2 * np.pi, cx.size), 7.2 * np.sqrt(rng.random(cx.size))
    dx, dy = np.where(inner, rng.normal(0, 1.8, (2, cx.size)), radius * np.array([np.cos(angle), np.sin(angle)]))
    gene = np.where(inner, rng.integers(0, 20, cx.size), rng.integers(20, 60, cx.size))
    return cx + dx, cy + dy, gene, 1.0 + rng.poisson(2.0, cx.size), rng


def _assert_same(a, b, rows=slice(None)):
    assert np.array_equal(a.cell_id[rows], b.cell_id)
    assert np.allclose(a.posterior[rows], b.posterior, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize("seed", range(12))
def test_weights_ignore_scale(seed):
    x, y, g, w, _, _ = _tissue(seed)
    whole = septum.segment(x, y, g, weights=w)
    assert whole.n_cells > 0
    for scale in SCALES:
        _assert_same(whole, septum.segment(x, y, g, weights=w * scale))


@pytest.mark.parametrize("scale", (*SCALES, 1e-200, 1e305))
def test_gene_ranking_ignores_scale(scale):
    for seed in range(12):
        x, y, g, w, _, _ = _tissue(seed)
        assert np.array_equal(_frequent(x, y, g, w), _frequent(x, y, g, w * scale))


def test_gene_ranking_extreme_weights():
    x, y, g, w, _, _ = _tissue(0)
    few = (np.arange(w.size) % 7 == 0).astype(np.float64)  # median weight 0
    assert np.array_equal(_frequent(x, y, g, few), _frequent(x, y, g, few * 1e10))
    heavy, huge = w.copy(), w.copy()
    heavy[5], huge[5] = w.sum() + 1.0, 1e40  # one molecule outweighs the rest: their order must survive
    assert np.array_equal(_frequent(x, y, g, heavy), _frequent(x, y, g, huge))
    zero = _frequent(x, y, g, np.zeros(w.size))
    assert np.array_equal(zero, np.lexsort([[v[g == i].min() for i in range(g.max() + 1)] for v in (y, x)]))
    none = np.empty(0)
    assert _frequent(none, none, np.empty(0, dtype=np.int64), none).size == 0


@pytest.mark.parametrize("seed", range(12))
def test_fractional_weights_ignore_row_order(seed):
    x, y, g, w, _, rng = _tissue(seed)
    w, o = w * 0.1, rng.permutation(x.size)
    assert np.array_equal(_frequent(x, y, g, w), _frequent(x[o], y[o], g[o], w[o]))
    _assert_same(septum.segment(x, y, g, weights=w), septum.segment(x[o], y[o], g[o], weights=w[o]), o)


@pytest.mark.parametrize("value", (1.0, 0.1, 7.3))
def test_constant_weights_equal_none(value):
    for seed in range(12):
        x, y, g, w, nuclei, _ = _tissue(seed)
        for prior in (None, nuclei):
            a = septum.segment(x, y, g, prior_cell_id=prior)
            b = septum.segment(x, y, g, prior_cell_id=prior, weights=np.full(x.size, value))
            assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)


@pytest.mark.parametrize("seed,backend", ((0, "cpu"), (1, "cpu"), (2, "cpu"), (0, "reference")))
def test_reweighed_genes_ignore_scale_and_row_order(seed, backend):
    x, y, g, w, rng = _nuclear_tissue(seed)
    o = rng.permutation(x.size)
    whole = septum.segment(x, y, g, weights=w, backend=backend)
    assert whole.n_cells == 16 and whole.diagnostics["phases"]["spread"] > 0.0
    _assert_same(septum.segment(x, y, g, weights=w, backend="cpu"), whole)
    for scale in SCALES:
        _assert_same(whole, septum.segment(x, y, g, weights=w * scale, backend=backend))
    _assert_same(whole, septum.segment(x[o], y[o], g[o], weights=w[o] * 0.1, backend=backend), o)
