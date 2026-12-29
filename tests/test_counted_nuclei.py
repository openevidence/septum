"""Counts per record (Visium HD, Stereo-seq) must not cost a nucleus its molecules."""

import numpy as np
import pytest

import septum


def _packed_tissue(seed: int, side: int = 14, spacing: float = 9.0, clumps: int = 900, n: int = 40000):
    """Packed cells with a nucleus each, and RNA in clumps that do not care for the borders of nuclei."""
    rng = np.random.default_rng(seed)
    wide = side * spacing
    grid = np.meshgrid(np.arange(side), np.arange(side))
    cx, cy = (v.ravel() * spacing + spacing / 2 + rng.normal(0, 0.8, side * side) for v in grid)
    middle = rng.uniform(0, wide, (clumps, 2))
    of = rng.integers(0, clumps, n)
    x, y = np.clip(middle[of] + rng.normal(0, 1.2, (n, 2)), 0, wide).T
    far = np.hypot(x[:, None] - cx, y[:, None] - cy)
    cell = far.argmin(1) + 1
    gene = (rng.integers(0, 40, n) + 30 * (cell % 3)) % 100
    return x, y, gene, cell, np.where(far.min(1) < 3.5, cell, 0)


@pytest.mark.parametrize("seed", range(3))
def test_counts_leave_nuclei_and_cells_as_they_are(seed):
    x, y, gene, cell, nucleus = _packed_tissue(seed)
    plain = septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=2).cell_id
    counts = np.ones(x.size)
    counts[:5] = 2.0
    counted = septum.segment(x, y, gene, prior_cell_id=nucleus, weights=counts, n_threads=2).cell_id
    inside = nucleus > 0
    assert (counted == nucleus)[inside].mean() > 0.999
    assert (counted != plain).mean() < 0.005
    assert (counted == cell).mean() > (plain == cell).mean() - 0.005


def test_weighted_empty_prior_and_extreme_weight_range_no_crash():
    x, y, gene, _, nucleus = _packed_tissue(0, side=6, spacing=9.0, clumps=120, n=3000)
    # All-zero prior with weights -> must not fail on empty nuclear slice
    w_ones = np.ones(x.size, dtype=np.float64)
    r_empty = septum.segment(x, y, gene, prior_cell_id=np.zeros(x.size, dtype=np.int64), weights=w_ones, n_threads=2)
    assert r_empty.cell_id.shape == (x.size,)
    assert int(r_empty.diagnostics.get("nan_count", 0)) == 0
    # Wide finite weights spanning [1e-300, 1e306] with prior nuclei
    w_wide = np.full(x.size, 1e-300, dtype=np.float64)
    w_wide[::2] = 1e306
    r_wide = septum.segment(x, y, gene, prior_cell_id=nucleus, weights=w_wide, n_threads=2)
    assert r_wide.cell_id.shape == (x.size,)
    assert int(r_wide.diagnostics.get("nan_count", 0)) == 0
    assert np.all(np.isfinite(r_wide.posterior))
