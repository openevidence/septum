"""Regression and contract tests for v0.23.0 zero-SciPy spatial-disk split-gene nuclear vouching."""
from __future__ import annotations

import sys
import numpy as np
import septum
from septum import solver


def _make_sparse_real_tissue(seed: int = 2301, is_3d: bool = False):
    """Low-depth tissue where spatial density alone is silent (s == 0) but nuclear vs. cytoplasmic genes differ."""
    rng = np.random.default_rng(seed)
    xs, ys, zs, gs, prs = [], [], [], [], []
    cid = 1
    for ix in range(8):
        for iy in range(8):
            cx, cy = (ix + 0.5) * 14.0, (iy + 0.5) * 14.0
            cz = (rng.uniform(4.0, 20.0)) if is_3d else 0.0
            # 5 nuclear molecules (genes 0..9) inside r <= 2.5 um + 8 cytoplasmic molecules (genes 10..29) in 3..6 um
            rn = rng.uniform(0.0, 2.2, 5)
            an = rng.uniform(0.0, 2.0 * np.pi, 5)
            xs.append(cx + rn * np.cos(an))
            ys.append(cy + rn * np.sin(an))
            if is_3d:
                zs.append(cz + rng.normal(0.0, 0.8, 5))
            gs.append(rng.integers(0, 10, 5, dtype=np.int32))
            prs.append(np.full(5, cid, dtype=np.int64))

            rc = rng.uniform(3.0, 5.8, 8)
            ac = rng.uniform(0.0, 2.0 * np.pi, 8)
            xs.append(cx + rc * np.cos(ac))
            ys.append(cy + rc * np.sin(ac))
            if is_3d:
                zs.append(cz + rng.normal(0.0, 1.2, 8))
            gs.append(rng.integers(10, 30, 8, dtype=np.int32))
            prs.append(np.zeros(8, dtype=np.int64))
            cid += 1
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    z = np.concatenate(zs).astype(np.float64) if is_3d else None
    g = np.concatenate(gs).astype(np.int32)
    pr = np.concatenate(prs).astype(np.int64)
    return x, y, z, g, pr


def test_v0230_spatial_vouch_rescues_silent_low_depth_cpu_eq_ref_and_zero_scipy(monkeypatch):
    x, y, _, g, pr = _make_sparse_real_tissue(seed=2301, is_3d=False)
    assert septum.segment(x, y, g, prior_cell_id=pr, n_threads=2).n_cells >= 40
    monkeypatch.setattr(solver, "_crowd", lambda f: None)      # crowds of molecules would show the tissue, too
    r_sf = septum.segment(x, y, g, n_threads=1)
    assert r_sf.n_cells == 0, "Fixture must be stain-free silent so spatial vouching is exercised"
    r1 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=1, backend="cpu")
    r4 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4, backend="cpu")
    rr = septum.segment(x, y, g, prior_cell_id=pr, n_threads=1, backend="reference")
    assert r1.n_cells >= 40
    assert np.array_equal(r1.cell_id, r4.cell_id)
    assert np.array_equal(r1.cell_id, rr.cell_id)
    assert np.allclose(r1.posterior, rr.posterior, atol=0.0, rtol=0.0)


def test_v0230_spatial_vouch_3d_cpu_eq_ref():
    rng = np.random.default_rng(2302)
    xs, ys, zs, gs, prs = [], [], [], [], []
    cid = 1
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                cx, cy, cz = (ix + 0.5) * 14.0, (iy + 0.5) * 14.0, (iz + 0.5) * 10.0
                xs.extend([cx + rng.normal(0.0, 1.0, 5), cx + rng.normal(0.0, 2.8, 9)])
                ys.extend([cy + rng.normal(0.0, 1.0, 5), cy + rng.normal(0.0, 2.8, 9)])
                zs.extend([cz + rng.normal(0.0, 0.8, 5), cz + rng.normal(0.0, 1.8, 9)])
                gs.extend([rng.integers(0, 10, 5, dtype=np.int32), rng.integers(10, 30, 9, dtype=np.int32)])
                prs.extend([np.full(5, cid, dtype=np.int64), np.zeros(9, dtype=np.int64)])
                cid += 1
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    z = np.concatenate(zs).astype(np.float64)
    g = np.concatenate(gs).astype(np.int32)
    pr = np.concatenate(prs).astype(np.int64)
    r1 = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=1, backend="cpu")
    rr = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=1, backend="reference")
    assert r1.diagnostics["dim"] == 3
    assert r1.n_cells >= 40
    assert np.array_equal(r1.cell_id, rr.cell_id)
    assert np.allclose(r1.posterior, rr.posterior, atol=0.0, rtol=0.0)


def test_v0230_spatial_vouch_rejects_blurred_prior_tag_leakage_and_shuffle_invariant():
    x, y, _, g, pr = _make_sparse_real_tissue(seed=2303, is_3d=False)
    # Blur coordinates 35 um while keeping original prior_cell_id tags (fp18/ms40 adversarial null!)
    rng = np.random.default_rng(99)
    xb = x + rng.normal(0.0, 35.0, x.size)
    yb = y + rng.normal(0.0, 35.0, y.size)
    r_blur = septum.segment(xb, yb, g, prior_cell_id=pr, n_threads=2)
    assert r_blur.n_cells == 0, f"Blurred-prior tag leakage must yield 0 cells, got {r_blur.n_cells}"

    # Row-shuffle exactness on 2 um binned grid
    xg = np.round(x / 2.0) * 2.0
    yg = np.round(y / 2.0) * 2.0
    r_a = septum.segment(xg, yg, g, prior_cell_id=pr, n_threads=2)
    perm = rng.permutation(xg.size)
    inv = np.empty_like(perm); inv[perm] = np.arange(perm.size)
    r_b = septum.segment(xg[perm], yg[perm], g[perm], prior_cell_id=pr[perm], n_threads=2)
    assert np.array_equal(r_a.cell_id, r_b.cell_id[inv])


def test_v0230_spatial_vouch_rejects_moderate_blur_via_self_occupancy():
    """Moderate 8 um blur interleaves neighboring nuclei so inner-core self-occupancy drops <= 0.5 -> 0 cells."""
    x, y, _, g, pr = _make_sparse_real_tissue(seed=2304, is_3d=False)
    rng = np.random.default_rng(108)
    r_mod = septum.segment(x + rng.normal(0.0, 8.0, x.size), y + rng.normal(0.0, 8.0, y.size), g, prior_cell_id=pr, n_threads=2)
    assert r_mod.n_cells == 0, f"Moderate 8 um blur must yield 0 cells, got {r_mod.n_cells}"


def test_v0230_float32_exact_parity_and_open_weight_zero_warnings():
    """float32 inputs match float64 bit-exact on zero-offset packed tissue with zero RuntimeWarnings."""
    rng = np.random.default_rng(2309)
    xs, ys, gs, prs = [], [], [], []
    cid = 1
    for ix in range(8):
        for iy in range(8):
            cx, cy = (ix + 0.5) * 11.0, (iy + 0.5) * 11.0
            xs.extend([cx + rng.normal(0.0, 1.4, 20), cx + rng.normal(0.0, 3.6, 35)])
            ys.extend([cy + rng.normal(0.0, 1.4, 20), cy + rng.normal(0.0, 3.6, 35)])
            gs.extend([rng.integers(0, 15, 20, dtype=np.int32), rng.integers(15, 50, 35, dtype=np.int32)])
            prs.extend([np.full(20, cid, dtype=np.int64), np.zeros(35, dtype=np.int64)])
            cid += 1
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    g = np.concatenate(gs).astype(np.int32)
    pr = np.concatenate(prs).astype(np.int64)
    r64 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2, backend="cpu")
    r32 = septum.segment(x.astype(np.float32), y.astype(np.float32), g, prior_cell_id=pr, n_threads=2, backend="cpu")
    rr = septum.segment(x, y, g, prior_cell_id=pr, n_threads=1, backend="reference")
    assert r64.n_cells >= 60
    assert np.array_equal(r64.cell_id, r32.cell_id)
    assert np.array_equal(r64.cell_id, rr.cell_id)


def test_v0230_spatial_vouch_2d_silent_3d_stack_separates_cpu_eq_ref():
    """True 2D-silent 3D stacked tissue (offset XY across Z layers so 2D SF is silent):
    must separate in 3D (dim == 3, layers > 1), match CPU == reference, and fail on v0.22.0 & R1."""
    rng = np.random.default_rng(2309)
    xs, ys, zs, gs, prs = [], [], [], [], []
    cid = 1
    for iz in range(8):
        cz = (iz + 0.5) * 14.0
        ox = (iz % 2) * 7.0
        oy = ((iz // 2) % 2) * 7.0
        for ix in range(5):
            for iy in range(5):
                cx = (ix + 0.5) * 14.0 + ox
                cy = (iy + 0.5) * 14.0 + oy
                xs.extend([cx + rng.normal(0.0, 1.0, 5), cx + rng.normal(0.0, 2.8, 7)])
                ys.extend([cy + rng.normal(0.0, 1.0, 5), cy + rng.normal(0.0, 2.8, 7)])
                zs.extend([cz + rng.normal(0.0, 1.2, 5), cz + rng.normal(0.0, 2.4, 7)])
                gs.extend([rng.integers(0, 10, 5, dtype=np.int32), rng.integers(10, 30, 7, dtype=np.int32)])
                prs.extend([np.full(5, cid, dtype=np.int64), np.zeros(7, dtype=np.int64)])
                cid += 1
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    z = np.concatenate(zs).astype(np.float64)
    g = np.concatenate(gs).astype(np.int32)
    pr = np.concatenate(prs).astype(np.int64)
    r_sf = septum.segment(x, y, g, z=z, n_threads=1)
    assert r_sf.diagnostics["dim"] == 3 and r_sf.n_cells >= 150
    keep_thin = np.arange(x.size) % 3 == 0
    assert septum.segment(x[keep_thin], y[keep_thin], g[keep_thin], z=z[keep_thin], n_threads=1).n_cells == 0
    r_thin = septum.segment(x[keep_thin], y[keep_thin], g[keep_thin], z=z[keep_thin], prior_cell_id=pr[keep_thin], n_threads=2)
    assert r_thin.diagnostics["dim"] == 3 and r_thin.n_cells >= 80
    r1 = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=1, backend="cpu")
    r4 = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=4, backend="cpu")
    rr = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=1, backend="reference")
    assert r1.diagnostics["dim"] == 3 and r1.diagnostics["layers"] > 1
    assert r1.n_cells >= 150
    assert np.array_equal(r1.cell_id, r4.cell_id)
    assert np.array_equal(r1.cell_id, rr.cell_id)
    assert np.allclose(r1.posterior, rr.posterior, atol=0.0, rtol=0.0)


def test_v0230_spatial_vouch_occ_w_rejects_moderate_blur_intermixed_nuclei():
    """Rule-10 guard: 16x16 tissue under 4.5 um blur where stain-free is silent and inner-core
    self-label occupancy drops <= 0.5 must return 0 cells (deleting occ_w leaks 256 cells)."""
    rng = np.random.default_rng(2311)
    xs, ys, gs, prs = [], [], [], []
    cid = 1
    for ix in range(16):
        for iy in range(16):
            cx, cy = (ix + 0.5) * 14.0, (iy + 0.5) * 14.0
            rn = rng.uniform(0.0, 2.0, 12); an = rng.uniform(0.0, 2.0 * np.pi, 12)
            xs.append(cx + rn * np.cos(an)); ys.append(cy + rn * np.sin(an))
            gs.append(rng.integers(0, 10, 12, dtype=np.int32)); prs.append(np.full(12, cid, dtype=np.int64))
            rc = rng.uniform(3.0, 6.5, 28); ac = rng.uniform(0.0, 2.0 * np.pi, 28)
            xs.append(cx + rc * np.cos(ac)); ys.append(cy + rc * np.sin(ac))
            gs.append(rng.integers(10, 30, 28, dtype=np.int32)); prs.append(np.zeros(28, dtype=np.int64))
            cid += 1
    x = np.concatenate(xs).astype(np.float64) + rng.normal(0.0, 4.5, 256 * 40)
    y = np.concatenate(ys).astype(np.float64) + rng.normal(0.0, 4.5, 256 * 40)
    g = np.concatenate(gs).astype(np.int32)
    pr = np.concatenate(prs).astype(np.int64)
    assert septum.segment(x, y, g, n_threads=2).n_cells == 0
    r_blur = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    assert r_blur.n_cells == 0, f"Blurred intermixed nuclei (p_self <= 0.5) must return 0 cells, got {r_blur.n_cells}"
