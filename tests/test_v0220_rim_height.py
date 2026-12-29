"""v0.22.0 regression tests: K.climb_rims 2D+3D empty-seam parity, C++ bounds safety, zero-level NaN safety, z->2D UserWarning, and rim-height guided segmentation."""
from __future__ import annotations
import importlib.util
import warnings
import numpy as np
import pytest
import septum
from septum import _core as K, reference as R, solver as sv


def test_v0220_climb_rims_multitile_empty_seam_parity():
    """K.climb_rims across empty-neighbor tile seams (2D and 3D) must match single-tile and reference.py bit-for-bit."""
    rng = np.random.default_rng(123)
    X = rng.uniform(11.0, 15.8, 800).astype(np.float32)
    Y = rng.uniform(6.0, 14.0, 800).astype(np.float32)
    Zl = np.zeros(X.size, np.int32)
    half = rng.integers(0, 2, X.size, np.uint8)
    Wq = np.empty(0, np.int64)
    st, order = K.cell_sort(X, Y, 4.0, 9, 9)
    X, Y, half = X[order], Y[order], half[order]
    k, kz = sv._kernel(1.8), np.ones(1, np.float64)
    at16 = np.floor(Y + 0.5).astype(np.int64) * 32 + np.floor(X + 0.5).astype(np.int64)
    at64, atref = at16.copy(), at16.copy()
    r16 = K.climb_rims(at16, X, Y, Zl, half, Wq, st, 4.0, 9, 9, 1.0, 32, 32, 1, k, kz, 1.0, 16, 4)
    r64 = K.climb_rims(at64, X, Y, Zl, half, Wq, st, 4.0, 9, 9, 1.0, 32, 32, 1, k, kz, 1.0, 64, 4)
    pk16, h16 = K.distinct(at16); pk64, h64 = K.distinct(at64)
    sh16 = sv._own_share(pk16, h16, r16[0], r16[1:])
    sh64 = sv._own_share(pk64, h64, r64[0], r64[1:])
    assert np.array_equal(at16, at64) and np.array_equal(sh16, sh64)
    Zl3 = rng.integers(0, 4, X.size, np.int32)
    kz3 = sv._kernel(0.8)
    at3_16 = Zl3.astype(np.int64) * 1024 + np.floor(Y + 0.5).astype(np.int64) * 32 + np.floor(X + 0.5).astype(np.int64)
    at3_64, at3_rf = at3_16.copy(), at3_16.copy()
    r3_16 = K.climb_rims(at3_16, X, Y, Zl3, half, Wq, st, 4.0, 9, 9, 1.0, 32, 32, 4, k, kz3, 1.0, 16, 4)
    r3_64 = K.climb_rims(at3_64, X, Y, Zl3, half, Wq, st, 4.0, 9, 9, 1.0, 32, 32, 4, k, kz3, 1.0, 64, 4)
    pk3a, h3a = K.distinct(at3_16); pk3b, h3b = K.distinct(at3_64)
    sh3a = sv._own_share(pk3a, h3a, r3_16[0], r3_16[1:])
    sh3b = sv._own_share(pk3b, h3b, r3_64[0], r3_64[1:])
    assert np.array_equal(at3_16, at3_64) and np.array_equal(sh3a, sh3b)
    if importlib.util.find_spec("scipy") is not None:
        rrf = R.climb_rims(atref, X, Y, Zl, half, Wq, st, 4.0, 9, 9, 1.0, 32, 32, 1, k, kz, 1.0, 16, 1)
        pkrf, hrf = K.distinct(atref)
        shrf = sv._own_share(pkrf, hrf, rrf[0], rrf[1:])
        assert np.array_equal(at16, atref) and np.array_equal(sh16, shrf)
        r3_rf = R.climb_rims(at3_rf, X, Y, Zl3, half, Wq, st, 4.0, 9, 9, 1.0, 32, 32, 4, k, kz3, 1.0, 16, 1)
        pk3r, h3r = K.distinct(at3_rf)
        sh3r = sv._own_share(pk3r, h3r, r3_rf[0], r3_rf[1:])
        assert np.array_equal(at3_16, at3_rf) and np.array_equal(sh3a, sh3r)


def test_v0220_climb_rims_and_next_nearest_invalid_args_raise():
    """Empty kernels or invalid dimensions in K.climb_rims & K.next_nearest must raise ValueError cleanly (zero UB)."""
    X = np.array([1.0, 2.0], np.float32); Y = np.array([1.0, 2.0], np.float32)
    Z = np.empty(0, np.float32); Zl = np.zeros(2, np.int32)
    half = np.array([0, 1], np.uint8); Wq = np.empty(0, np.int64); at = np.array([5, 6], np.int64)
    st, _ = K.cell_sort(X, Y, 4.0, 2, 2)
    k_ok = sv._kernel(1.0)
    with pytest.raises(ValueError):
        K.climb_rims(at.copy(), X, Y, Zl, half, Wq, st, 4.0, 2, 2, 1.0, 4, 4, 1, np.empty(0, np.float64), k_ok, 1.0, 16, 1)
    with pytest.raises(ValueError):
        K.climb_rims(at.copy(), X, Y, Zl, half, Wq, st, 4.0, 2, 2, 1.0, 4, 4, 1, k_ok, np.empty(0, np.float64), 1.0, 16, 1)
    with pytest.raises(ValueError):
        K.climb_rims(at.copy(), X, Y, Zl, half, Wq, st, 4.0, 2, 2, 1.0, 4, 4, 1, k_ok, k_ok, 1.0, 16, 0)
    with pytest.raises(ValueError):
        K.next_nearest(X, Y, Z, np.array([0], np.int32), np.array([True, True]), np.array([0, 0], np.int32), st, 2, 2, 1)
    with pytest.raises(ValueError):
        K.next_nearest(X, Y, Z, np.array([0, 1], np.int32), np.array([True, True]), np.array([0, 1], np.int32), st, 2, 2, 0)


def test_v0220_own_share_zero_level_no_nan():
    """Zero density under a zero-weight molecule must produce finite 0.0 share (no NaN / RuntimeWarning)."""
    peak = np.array([0, 1], np.int64)
    hill = np.array([0, 1, 0], np.int32)
    level = np.array([10.0, 0.0, 5.0], np.float32)
    rims = (np.array([0], np.int64), np.array([1.0]), np.array([4.0]))
    sh = sv._own_share(peak, hill, level, rims)
    assert np.all(np.isfinite(sh)) and sh[1] == 0.0


def test_v0220_z_fallback_emits_user_warning_real_3d_silent():
    """Passing flat z that falls back to 2D must emit UserWarning; genuinely separated 3D stacks must emit zero warnings."""
    rng = np.random.default_rng(220)
    xs, ys, zs, gs = [], [], [], []
    for i in range(5):
        for j in range(5):
            pts = rng.normal(0.0, 1.8, (100, 2))
            xs.append(i * 12.0 + pts[:, 0]); ys.append(j * 12.0 + pts[:, 1])
            zs.append(rng.uniform(0.0, 1.0, 100))
            gs.append(rng.integers(((i + j) % 4) * 10, ((i + j) % 4 + 1) * 10, 100, np.int32))
    with pytest.warns(UserWarning, match="using 2D segmentation"):
        r2 = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), z=np.concatenate(zs), n_threads=2)
    assert r2.diagnostics["dim"] == 2 and r2.n_cells >= 20

    xs3, ys3, zs3, gs3 = [], [], [], []
    for iz in range(3):
        for i in range(4):
            for j in range(4):
                pts = rng.normal(0.0, 1.8, (150, 3))
                xs3.append(i * 12.0 + pts[:, 0]); ys3.append(j * 12.0 + pts[:, 1]); zs3.append(iz * 14.0 + pts[:, 2])
                gs3.append(rng.integers(((i + j + iz) % 4) * 10, ((i + j + iz) % 4 + 1) * 10, 150, np.int32))
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        r3 = septum.segment(np.concatenate(xs3), np.concatenate(ys3), np.concatenate(gs3), z=np.concatenate(zs3), n_threads=2)
    assert r3.diagnostics["dim"] == 3 and len(wrec) == 0


def test_v0220_rim_height_nuclear_width_and_missing_correction():
    """Guided mode must expose own_share_nuclear, same_hill_nuclear, and nuclei_missing and measure higher nuclei_missing when half of nuclei are absent."""
    rng = np.random.default_rng(221)
    xs, ys, gs, prs_all, prs_half = [], [], [], [], []
    cid = 1
    for i in range(8):
        for j in range(8):
            pts = rng.normal(0.0, 2.2, (120, 2))
            xs.append(i * 10.5 + pts[:, 0]); ys.append(j * 10.5 + pts[:, 1])
            gs.append(rng.integers(((i + j) % 4) * 10, ((i + j) % 4 + 1) * 10, 120, np.int32))
            in_n = np.hypot(pts[:, 0], pts[:, 1]) <= 1.7
            prs_all.append(np.where(in_n, cid, 0).astype(np.int64))
            prs_half.append(np.where(in_n & ((i + j) % 2 == 0), cid, 0).astype(np.int64))
            cid += 1
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    ra = septum.segment(x, y, g, prior_cell_id=np.concatenate(prs_all), n_threads=4)
    rh = septum.segment(x, y, g, prior_cell_id=np.concatenate(prs_half), n_threads=4)
    assert "own_share_nuclear" in ra.diagnostics and "same_hill_nuclear" in ra.diagnostics and "nuclei_missing" in ra.diagnostics
    assert rh.diagnostics["nuclei_missing"] > ra.diagnostics["nuclei_missing"] + 0.3
    assert ra.n_cells == 64
    # Cells that are added are cells whose nucleus was taken away, each one once.
    true, given = np.repeat(np.arange(1, 65), 120), np.unique(np.concatenate(prs_half))
    added = np.setdiff1d(np.unique(rh.cell_id[rh.cell_id > 0]), given)
    own = [int(np.bincount(true[rh.cell_id == c]).argmax()) for c in added]
    assert not np.isin(own, given).any() and len(set(own)) == len(own)
    assert rh.n_cells == 32 + len(own)


def test_v0220_climb_rims_empty_tile_zero_initialized():
    """Direct K.climb_rims call with a valid pixel in an empty tile must return exact 0.0f matching reference.py."""
    rng = np.random.default_rng(2207)
    x = rng.uniform(1.0, 1.5, 24).astype(np.float32)
    y = rng.uniform(1.0, 1.5, 24).astype(np.float32)
    z = np.zeros(x.size, dtype=np.int32)
    half = rng.integers(0, 2, x.size, dtype=np.uint8)
    wq = np.empty(0, dtype=np.int64)
    st, ord_i = K.cell_sort(x, y, 4.0, 16, 16)
    x, y, half = x[ord_i], y[ord_i], half[ord_i]
    k = np.array([1.0, 0.5], dtype=np.float64)
    kz = np.array([1.0], dtype=np.float64)
    # Place pixel 1 at (50, 50) inside empty tile (3, 3) on a 64x64 grid (tile=16).
    at_cpp = np.full(x.size, 1 * 64 + 1, dtype=np.int64)
    at_cpp[1] = 50 * 64 + 50
    at_ref = at_cpp.copy()
    lv_c, h_c, s_c, t_c = K.climb_rims(
        at_cpp, x, y, z, half, wq, st, 4.0, 16, 16, 1.0, 64, 64, 1, k, kz, 4.0, 16, 1
    )
    lv_r, h_r, s_r, t_r = R.climb_rims(
        at_ref, x, y, z, half, wq, st, 4.0, 16, 16, 1.0, 64, 64, 1, k, kz, 4.0, 16, 1
    )
    assert float(lv_r[1]) == 0.0
    assert float(lv_c[1]) == 0.0
    assert np.allclose(lv_c, lv_r, atol=0.0, rtol=0.0)
    assert np.array_equal(at_cpp, at_ref)
