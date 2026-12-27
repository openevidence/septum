"""Tests for SEPTUM v0.17.0 3D engine (hierarchical nearest, active-plane streaming,
uncapped 3D layers, and native 3D volumetric (z, r, c) tissue mask)."""
from __future__ import annotations

import numpy as np
import septum
from septum import _core, reference as ref, solver as sol


def test_v0170_volume_cut_l1_matches_2d_dual_cut_bit_exact():
    """For L=1 (2D), native 3D VolumeTape + VolumeReduced + refine equals 2D dual_cut bit-for-bit."""
    rng = np.random.default_rng(1701)
    xs, ys, gs = [], [], []
    for i in range(6):
        for j in range(6):
            pts = rng.normal(0.0, 2.0, size=(70, 2))
            xs.append(i * 15.0 + pts[:, 0])
            ys.append(j * 15.0 + pts[:, 1])
            gs.append(rng.integers(0, 25, size=70, dtype=np.int32))
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    g = np.concatenate(gs).astype(np.int32)

    f = sol._Field(x, y, None, sol._codes(g), None, None, 2, _core)
    s = 4.0
    up, dn, no, seen, _, _ = f.votes(s, 1)
    mask_2d, ev_2d = sol._tissue(_core, up, dn, no, seen, threads=2, save=True, pooled=False)

    tape = f.volume_tape(s, 1, 1, projected=False)
    assert tape.planes == 1
    assert tape.ledger() == [int(up.sum()), int(dn.sum()), int(no.sum())]
    vmask, ev_3d = sol._tissue_volume(tape, _core, 2, summary=False)
    assert abs(ev_3d["log_e"] - ev_2d["log_e"]) <= 1e-9
    assert ev_3d["rate_tissue"] == ev_2d["rate_tissue"]
    rr, cc = np.indices(mask_2d.shape)
    got_2d = vmask.lookup(np.zeros_like(rr), rr, cc)
    np.testing.assert_array_equal(got_2d, mask_2d)


def test_v0170_hierarchical_nearest_matches_reference_exact():
    """Bottom-up bounding-box quadtree nearest/nearest_joint matches exact brute-force oracle bit-for-bit."""
    rng = np.random.default_rng(1702)
    n = 600
    x = rng.uniform(0.0, 120.0, size=n).astype(np.float32)
    y = rng.uniform(0.0, 95.0, size=n).astype(np.float32)
    z = rng.uniform(0.0, 80.0, size=n).astype(np.float32)
    x[10] = x[11]; y[10] = y[11]; z[10] = z[11]
    side = 7.5
    nx = int(x.max() // side) + 1
    ny = int(y.max() // side) + 1
    st, idx = _core.cell_sort(x, y, side, nx, ny)
    xs, ys, zs = x[idx], y[idx], z[idx]
    nuc = np.where(rng.random(n) < 0.15, rng.integers(0, 40, size=n), -1).astype(np.int32)
    nuc[0] = 5; nuc[1] = 2
    xs[0] = xs[1]; ys[0] = ys[1]; zs[0] = zs[1]
    live = np.ones(n, dtype=np.bool_)

    def brute(deep: bool, other: bool):
        pts = np.column_stack([xs, ys, zs] if deep else [xs, ys]).astype(np.float64)
        elig = np.nonzero(nuc >= 0)[0]
        d_out = np.full(n, np.inf, dtype=np.float32)
        w_out = np.full(n, -1, dtype=np.int32)
        for i in range(n):
            if nuc[i] >= 0 and not other:
                d_out[i] = 0.0; w_out[i] = nuc[i]; continue
            cand = elig[elig != i]
            diff = pts[cand] - pts[i]
            d2 = np.sum(diff * diff, axis=1)
            order = np.lexsort((nuc[cand], d2))
            best = cand[order[0]]
            d_out[i] = np.float32(d2[order[0]])
            w_out[i] = nuc[best]
        return d_out, w_out

    for other in (False, True):
        d2_c, w2_c = _core.nearest(xs, ys, np.zeros(0, np.float32), nuc, live, st, side, nx, ny, other, 2)
        d2_r, w2_r = brute(False, other)
        np.testing.assert_array_equal(w2_c, w2_r)
        np.testing.assert_allclose(d2_c, d2_r, rtol=0.0, atol=1e-6)

        d3_c, w3_c = _core.nearest(xs, ys, zs, nuc, live, st, side, nx, ny, other, 2)
        d3_r, w3_r = brute(True, other)
        np.testing.assert_array_equal(w3_c, w3_r)
        np.testing.assert_allclose(d3_c, d3_r, rtol=0.0, atol=1e-6)

    _, _, _, _, m2, m3 = _core.nearest_joint(xs, ys, zs, nuc, live, st, side, nx, ny, True, 2)
    _, w2_r = brute(False, True)
    _, w3_r = brute(True, True)
    ins = nuc >= 0
    assert int(m2) == int((w2_r[ins] == nuc[ins]).sum())
    assert int(m3) == int((w3_r[ins] == nuc[ins]).sum())


def test_v0170_active_plane_depth_votes_and_climb_match_reference():
    """Active-plane O(mz) depth_votes and 3D climb match reference.py bit-for-bit."""
    rng = np.random.default_rng(1703)
    xs, ys, zs, gs = [], [], [], []
    for ix in range(4):
        for iy in range(4):
            for iz in range(4):
                p = rng.normal(0.0, 1.4, size=(35, 3))
                xs.append(ix * 12.0 + p[:, 0])
                ys.append(iy * 12.0 + p[:, 1])
                zs.append(iz * 10.0 + p[:, 2])
                gs.append(rng.integers(0, 20, size=35, dtype=np.int32))
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    z = np.concatenate(zs).astype(np.float64)
    g = np.concatenate(gs).astype(np.int32)

    f = sol._Field(x, y, z, sol._codes(g), None, None, 2, _core)
    L = 12
    layer, px, h, w, k, kz = f.grid(3.0, sol.COARSE, L)
    dv_c = _core.depth_votes(f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny, px, h, w, L, k, kz, 4, 3, 16, 2)
    dv_r = ref.depth_votes(f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny, px, h, w, L, k, kz, 4, 3, 16, 2)
    assert dv_c == dv_r

    layer_f, px_f, hf, wf, kf, kzf = f.grid(3.0, sol.FINE, L)
    hw = hf * wf
    at0 = ((f.Y + 0.5 * px_f) / px_f).astype(np.int64) * wf + ((f.X + 0.5 * px_f) / px_f).astype(np.int64) + layer_f.astype(np.int64) * hw
    at_c = at0.copy()
    at_r = at0.copy()
    _core.climb(at_c, 2, f.X, f.Y, layer_f, f.half, f.Wq, f.start, f.side, f.nx, f.ny, px_f, hf, wf, L, kf, kzf, 4.0, 32, 44, 2)
    ref.climb(at_r, 2, f.X, f.Y, layer_f, f.half, f.Wq, f.start, f.side, f.nx, f.ny, px_f, hf, wf, L, kf, kzf, 4.0, 32, 44, 2)
    np.testing.assert_array_equal(at_c, at_r)


def test_v0170_3d_vertical_occlusion_zero_overlay_noise():
    """Native 3D (z, r, c) tissue mask rejects a 40 um-separated homogeneous noise box above real 3D cells."""
    rng = np.random.default_rng(1704)
    xs, ys, zs, gs = [], [], [], []
    for ix in range(5):
        for iy in range(5):
            for iz in range(6):
                p = rng.normal(0.0, 1.8, size=(60, 3))
                xs.append(ix * 14.0 + p[:, 0])
                ys.append(iy * 14.0 + p[:, 1])
                zs.append(iz * 12.0 + p[:, 2])
                gs.append(rng.integers(0, 30, size=60, dtype=np.int32))
    n_true = sum(a.size for a in xs)
    x_t = np.concatenate(xs); y_t = np.concatenate(ys); z_t = np.concatenate(zs); g_t = np.concatenate(gs)
    z_gap_lo = float(z_t.max()) + 40.0
    z_gap_hi = z_gap_lo + float(z_t.max() - z_t.min())
    x_n = rng.uniform(float(x_t.min()), float(x_t.max()), size=n_true)
    y_n = rng.uniform(float(y_t.min()), float(y_t.max()), size=n_true)
    z_n = rng.uniform(z_gap_lo, z_gap_hi, size=n_true)
    g_n = rng.permutation(g_t)

    x = np.concatenate([x_t, x_n])
    y = np.concatenate([y_t, y_n])
    z = np.concatenate([z_t, z_n])
    g = np.concatenate([g_t, g_n])

    res = septum.segment(x, y, g, z=z, n_threads=4)
    assert res.diagnostics["dim"] == 3
    noise_assigned = int((res.cell_id[n_true:] > 0).sum())
    true_assigned = int((res.cell_id[:n_true] > 0).sum())
    assert noise_assigned == 0, f"expected 0 assigned molecules in 40 um-separated vertical noise box, got {noise_assigned}"
    assert true_assigned >= int(0.85 * n_true), f"lost too many true 3D molecules: {true_assigned}/{n_true}"


def test_v0170_3d_structureless_uniform_null_zero_cells():
    """Uniform 3D Poisson cloud returns 0 false cells."""
    rng = np.random.default_rng(1705)
    n = 40_000
    x = rng.uniform(0.0, 200.0, size=n)
    y = rng.uniform(0.0, 200.0, size=n)
    z = rng.uniform(0.0, 120.0, size=n)
    g = rng.integers(0, 40, size=n, dtype=np.int32)
    res = septum.segment(x, y, g, z=z, n_threads=4)
    assert res.n_cells == 0
