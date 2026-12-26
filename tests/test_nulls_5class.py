"""All 5 mandatory null classes & adversarial negative-control suite for SEPTUM v0.15.0."""
from __future__ import annotations

import numpy as np
import pytest
import septum


def test_null_class1_depth_ramp_3x_sf_and_fake_prior():
    rng = np.random.default_rng(77)
    u = rng.uniform(0.0, 1.0, 40_000)
    x = 1000.0 * (np.sqrt(1.0 + 8.0 * u) - 1.0) / 2.0
    y = rng.uniform(0.0, 1000.0, 40_000)
    g = rng.integers(0, 30, size=40_000, dtype=np.int32)
    assert septum.segment(x, y, g, n_threads=4).n_cells == 0
    gx = (x // 25.0).astype(np.int64); gy = (y // 25.0).astype(np.int64)
    pr = np.where((x % 25.0 < 8.0) & (y % 25.0 < 8.0), gx * 100 + gy + 1, 0)
    assert septum.segment(x, y, g, prior_cell_id=pr, n_threads=4).n_cells == 0


def test_null_class5_homogeneous_poisson_2d_3d_and_gaussian():
    for n_sz in (4_000, 16_000, 40_000):
        rng = np.random.default_rng(n_sz)
        L = 500.0 * np.sqrt(n_sz / 10_000.0)
        x = rng.uniform(0.0, L, n_sz); y = rng.uniform(0.0, L, n_sz)
        g = rng.integers(0, 20, size=n_sz, dtype=np.int32)
        assert septum.segment(x, y, g, n_threads=4).n_cells == 0
    # 3D uniform Poisson
    rng3 = np.random.default_rng(303)
    x3 = rng3.uniform(0.0, 300.0, 25_000); y3 = rng3.uniform(0.0, 300.0, 25_000); z3 = rng3.uniform(0.0, 60.0, 25_000)
    g3 = rng3.integers(0, 25, size=25_000, dtype=np.int32)
    assert septum.segment(x3, y3, g3, z=z3, n_threads=4).n_cells == 0
    # Single unimodal Gaussian cloud (SF & fake nuclei)
    rg = np.random.default_rng(404)
    xg = rg.normal(0.0, 80.0, 20_000); yg = rg.normal(0.0, 80.0, 20_000)
    gg = rg.integers(0, 25, size=20_000, dtype=np.int32)
    assert septum.segment(xg, yg, gg, n_threads=4).n_cells == 0


def test_null_sep_f2_optical_redetections_10pct_jittered():
    rng = np.random.default_rng(505)
    n0 = 20_000
    x0 = rng.uniform(0.0, 400.0, n0); y0 = rng.uniform(0.0, 400.0, n0)
    g0 = rng.integers(0, 30, size=n0, dtype=np.int32)
    dup = rng.choice(n0, size=2_000, replace=False)
    x = np.concatenate([x0, x0[dup] + rng.normal(0.0, 0.05, dup.size)])
    y = np.concatenate([y0, y0[dup] + rng.normal(0.0, 0.05, dup.size)])
    g = np.concatenate([g0, g0[dup]])
    assert septum.segment(x, y, g, n_threads=4).n_cells == 0


def test_null_sub_poisson_binned_lattice():
    rng = np.random.default_rng(606)
    gx, gy = np.meshgrid(np.arange(0, 200, 2.0), np.arange(0, 200, 2.0))
    x = gx.ravel(); y = gy.ravel()
    g = rng.integers(0, 30, size=x.size, dtype=np.int32)
    assert septum.segment(x, y, g, n_threads=4).n_cells == 0
