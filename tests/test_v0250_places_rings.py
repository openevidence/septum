"""Unit and bit-exact parity tests for C++20 K.places_rings acceleration of _places()."""
from __future__ import annotations

import numpy as np
import pytest
from septum import _core, reference


@pytest.mark.parametrize("deep", [False, True])
@pytest.mark.parametrize("with_gone", [False, True])
def test_places_rings_cpu_matches_reference_bit_exact(deep: bool, with_gone: bool) -> None:
    rng = np.random.default_rng(41 + 2 * int(deep) + int(with_gone))
    n = 900
    Lx, Ly = 240.0, 180.0
    x = rng.uniform(5.0, 90.0, n).astype(np.float32)
    y = rng.uniform(5.0, 75.0, n).astype(np.float32)
    z = rng.uniform(2.0, 22.0, n).astype(np.float32) if deep else np.empty(0, dtype=np.float32)
    nuc = np.where(rng.random(n) < 0.35, rng.integers(0, 25, n, dtype=np.int32), -1).astype(np.int32)
    side = 8.0
    nx, ny = 31, 24
    start, order = _core.cell_sort(x, y, side, nx, ny)
    xs, ys, zs, ns = x[order], y[order], (z[order] if deep else z), nuc[order]
    zmin = float(zs.min()) if deep else 0.0
    tall = float(np.ptp(zs)) if deep else 0.0
    gone: tuple = ()
    if with_gone:
        dense = np.zeros((18, 24), dtype=np.bool_)
        dense[2:7, 3:9] = True
        sparse = np.array([10, 15, 42, 99, 130], dtype=np.int64)
        gone = ((dense, 18, 24, 10.0), (sparse, 18, 24, 10.0))
    o_c1 = _core.places_rings(xs, ys, zs, ns, start, side, nx, ny, Lx, Ly, zmin, tall, 0.5, 128, gone, 1)
    o_c4 = _core.places_rings(xs, ys, zs, ns, start, side, nx, ny, Lx, Ly, zmin, tall, 0.5, 128, gone, 4)
    o_rf = reference.places_rings(xs, ys, zs, ns, start, side, nx, ny, Lx, Ly, zmin, tall, 0.5, 128, gone, 1)
    assert np.array_equal(o_c1, o_c4)
    assert np.array_equal(o_c1, o_rf)


def test_places_rings_empty_and_validation() -> None:
    e = np.empty(0, dtype=np.float32)
    ei = np.empty(0, dtype=np.int32)
    st = np.zeros(5, dtype=np.int64)
    o = _core.places_rings(e, e, e, ei, st, 1.0, 2, 2, 10.0, 10.0, 0.0, 0.0, 0.5, 128, (), 1)
    assert o.shape == (129,) and np.all(o == 0.0)
    with pytest.raises(ValueError):
        _core.places_rings(e, e, e, ei, st, 0.0, 2, 2, 10.0, 10.0, 0.0, 0.0, 0.5, 128, (), 1)
    with pytest.raises(ValueError):
        _core.places_rings(e, e, e, ei, st, 1.0, 2, 2, 10.0, 10.0, 0.0, 0.0, 0.0, 128, (), 1)


@pytest.mark.parametrize("w_lo", [1e308, 1.0, 1e-20, 1e-280])
def test_wide_range_weight_aggregation_invariance_no_overflow_or_underflow(w_lo: float) -> None:
    import septum

    rng = np.random.default_rng(123)
    xs, ys, gs = [], [], []
    for gx in range(6):
        for gy in range(6):
            cx, cy = 10.0 + gx * 14.0, 10.0 + gy * 14.0
            xs.append(cx + rng.normal(0.0, 1.5, 35))
            ys.append(cy + rng.normal(0.0, 1.5, 35))
            gs.append(rng.integers(0, 20, 35))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs).astype(np.int32)
    n = x.size
    w = np.full(n, w_lo, dtype=np.float64)
    w[0] = 1e308
    x2 = np.concatenate([x, x])
    y2 = np.concatenate([y, y])
    g2 = np.concatenate([g, g])
    w2 = np.concatenate([w * 0.5, w * 0.5])
    r1 = septum.segment(x, y, g, weights=w, backend="cpu", n_threads=4)
    r2 = septum.segment(x2, y2, g2, weights=w2, backend="cpu", n_threads=4)
    assert np.array_equal(r1.cell_id, r2.cell_id[:n])
    assert float(np.max(np.abs(r1.posterior - r2.posterior[:n]))) == 0.0


def test_depth_votes_11_layer_exact_plateau_cpu_matches_reference() -> None:
    from septum import solver

    for seed in (4, 6, 8, 18, 22):
        rng = np.random.default_rng(seed)
        n_xy = 120
        bx = rng.uniform(4.0, 46.0, n_xy).astype(np.float32)
        by = rng.uniform(4.0, 46.0, n_xy).astype(np.float32)
        bg = rng.integers(0, 18, n_xy, dtype=np.int32)
        X = np.tile(bx, 11).astype(np.float64)
        Y = np.tile(by, 11).astype(np.float64)
        G = np.tile(bg, 11)
        Z = np.repeat(np.arange(11, dtype=np.float64), n_xy)
        fc = solver._Field(X, Y, Z, G, None, None, 4, _core)
        fr = solver._Field(X, Y, Z, G, None, None, 1, reference)
        for s in (1.2, 2.0, 3.0):
            assert fc.depth_votes(s, 11) == fr.depth_votes(s, 11)


def test_reactive_provenance_merkle_determinism_speed_and_anndata(tmp_path) -> None:
    import time
    import septum

    rng = np.random.default_rng(31)
    xs, ys, gs = [], [], []
    for gx in range(4):
        for gy in range(4):
            xs.append(10.0 + gx * 14.0 + rng.normal(0.0, 1.5, 40))
            ys.append(10.0 + gy * 14.0 + rng.normal(0.0, 1.5, 40))
            gs.append(rng.integers(0, 15, 40))
    x = np.concatenate(xs)
    y = np.concatenate(ys)
    g = np.concatenate(gs).astype(np.int32)
    res = septum.segment(x, y, g, backend="cpu", n_threads=2)
    t0 = time.perf_counter()
    p1 = res.provenance(x, y, g)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    p2 = res.provenance(np.where(x == 0.0, -0.0, x), y, g)
    assert dt_ms < 50.0
    assert p1 == p2
    assert p1["schema"] == "septum_provenance/v1"
    assert p1["version"] == septum.__version__
    assert p1["n_cells"] == res.n_cells and p1["n_molecules"] == res.n_transcripts
    assert len(p1["merkle_sha256"]) == 64
    x_alt = x.copy(); x_alt[0] += 1e-6
    p_alt = res.provenance(x_alt, y, g)
    assert p_alt["input_sha256"] != p1["input_sha256"]
    assert p_alt["merkle_sha256"] != p1["merkle_sha256"]
    ad_mod = pytest.importorskip("anndata")
    adata = res.to_anndata(x, y, g)
    assert adata.uns["septum_provenance"] == p1
    h5 = tmp_path / "cells.h5ad"
    res.save_anndata(h5, x, y, g)
    adata2 = ad_mod.read_h5ad(h5)
    assert dict(adata2.uns["septum_provenance"]) == p1
