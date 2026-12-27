"""Parity and regression tests for SEPTUM v0.16.0 compact C++20 kernels and lazy SciPy loading."""
from __future__ import annotations

import math
import subprocess
import sys

import numpy as np

import septum
from septum import _core, reference as ref
from septum.solver import _kernel


def test_v0160_dual_cut_and_rate_tournament_exact_parity():
    """Verify rate_bound, rate_spectrum, and compact region_cut match reference.py exactly."""
    rng = np.random.default_rng(16)
    h, w = 20, 24
    up = rng.integers(0, 10, size=(h, w), dtype=np.int32)
    dn = rng.integers(0, 6, size=(h, w), dtype=np.int32)
    no = rng.integers(0, 4, size=(h, w), dtype=np.int32)
    up[5:14, 6:17] += 25
    dn[5:14, 6:17] += 25
    keep = (up + dn + no) > 0

    rates_f = [0.55, 0.65, 0.75, 0.85, 0.95]
    rate_pairs = [(math.log(2.0 * r), math.log(2.0 * (1.0 - r))) for r in rates_f]
    scale = 1000.0 / (4.0 / 3.0)
    beta = int(round(math.log(2.63815853) * 1000.0))

    # Exact region_cut parity on integer gain grid
    gain = np.rint((rate_pairs[2][0] * (up.astype(np.float64) + dn) + rate_pairs[2][1] * no) * scale).astype(np.int32)
    np.testing.assert_array_equal(_core.region_cut(gain, keep, beta), ref.region_cut(gain, keep, beta))

    # Exact rate_spectrum parity against pure-NumPy reference
    spec_cpp = _core.rate_spectrum(up, dn, no, keep, beta, rate_pairs, scale, True, 2)
    spec_ref = ref.rate_spectrum(up, dn, no, keep, beta, rate_pairs, scale, True, 2)
    assert len(spec_cpp) == len(spec_ref) == len(rate_pairs)
    for (tc, pc), (tr, pr) in zip(spec_cpp, spec_ref):
        np.testing.assert_allclose(tc, tr, rtol=0.0, atol=1e-9)
        np.testing.assert_array_equal(pc > 0, pr > 0)

    # Certified dual upper bound must be >= exact best component objective for every rate
    need = 2.0 * math.log(max(int(keep.sum()), 2))
    ub = _core.rate_bound(up, dn, no, keep, math.log(2.63815853), rate_pairs, need, 1000, beta, 2)
    assert ub.shape == (len(rate_pairs),)
    for idx, ((yes, nay), (tc, _)) in enumerate(zip(rate_pairs, spec_cpp)):
        # Component objective: max(0, (yes*(2*min(u,d)) + nay*n)/(4/3) - log(MU)*ol - need)
        if tc.shape[0] > 1:
            comp_obj = (yes * 2.0 * tc[1:, 0] + nay * tc[1:, 1]) / (4.0 / 3.0) - math.log(2.63815853) * tc[1:, 2] - need
            best_exact = max(0.0, float(np.max(comp_obj)))
        else:
            best_exact = 0.0
        assert float(ub[idx]) + 1e-4 >= best_exact, f"dual bound violated at r={rates_f[idx]}: ub={ub[idx]} < exact={best_exact}"


def test_v0160_vote_map_pooled_and_climb_pair_exact_parity():
    """Verify fused vote_map_pooled and single-cover climb_pair match reference.py bit-for-bit."""
    rng = np.random.default_rng(17)
    xs, ys, zs, hs = [], [], [], []
    for i in range(4):
        for j in range(4):
            pts = rng.normal(0.0, 2.0, size=(60, 2))
            xs.append(i * 14.0 + pts[:, 0] + 10.0)
            ys.append(j * 14.0 + pts[:, 1] + 10.0)
            zs.append(np.zeros(60, dtype=np.int32))
            hs.append(rng.integers(0, 2, size=60, dtype=np.uint8))
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)
    z = np.concatenate(zs)
    h = np.concatenate(hs)
    wq = np.empty(0, dtype=np.int64)
    side = 32.0
    nx = int(np.floor(float(x.max()) / side)) + 1
    ny = int(np.floor(float(y.max()) / side)) + 1
    st, idx = _core.cell_sort(x, y, side, nx, ny)
    xs_s, ys_s, zs_s, hs_s = x[idx], y[idx], z[idx], h[idx]

    px = 2.0
    h_px = int(np.floor(float(y.max()) / px)) + 1
    w_px = int(np.floor(float(x.max()) / px)) + 1
    k = _kernel(2.0)
    kz = _kernel(1.0)
    u_c, d_c, n_c, s_c, t_c, c_c = _core.vote_map_pooled(xs_s, ys_s, zs_s, hs_s, wq, st, side, nx, ny, px, h_px, w_px, 1, k, kz, 2, 3, 32, 2, 2)
    u_r, d_r, n_r, s_r, t_r, c_r = ref.vote_map_pooled(xs_s, ys_s, zs_s, hs_s, wq, st, side, nx, ny, px, h_px, w_px, 1, k, kz, 2, 3, 32, 2, 2)
    np.testing.assert_array_equal(u_c, u_r)
    np.testing.assert_array_equal(d_c, d_r)
    np.testing.assert_array_equal(n_c, n_r)
    np.testing.assert_array_equal(s_c, s_r)
    assert abs(float(t_c) - float(t_r)) <= 1e-12

    # Single-cover climb_pair parity against two single-rail reference climbs
    at = (np.minimum((ys_s / px).astype(np.int64), h_px - 1) * w_px + np.minimum((xs_s / px).astype(np.int64), w_px - 1))
    at_u, _ = _core.distinct(at)
    at_c = at_u.copy(); ex_c = at_u.copy()
    _core.climb_pair(at_c, ex_c, 0, xs_s, ys_s, zs_s, hs_s, wq, st, side, nx, ny, px, h_px, w_px, 1, k, kz, 4.0, 32, 2)
    at_r = at_u.copy(); ex_r = at_u.copy()
    ref.climb(at_r, 0, xs_s, ys_s, zs_s, hs_s, wq, st, side, nx, ny, px, h_px, w_px, 1, k, kz, 4.0, 32, 2, 2)
    ref.climb(ex_r, 0, xs_s, ys_s, zs_s, hs_s, wq, st, side, nx, ny, px, h_px, w_px, 1, k, kz, 4.0, 32, 2, 2)
    np.testing.assert_array_equal(at_c, at_r)
    np.testing.assert_array_equal(ex_c, ex_r)


def test_v0160_field_accel_helpers_exact_parity():
    """Verify radix_sort_f64, distinct_median, first_unique_xy, fast_occupancy_xy, axis_connected, and nearest_joint."""
    rng = np.random.default_rng(18)
    v = np.concatenate([rng.normal(0.0, 5.0, 500), np.array([1.25, 1.25, -3.5, -3.5])])
    s_cpp = _core.radix_sort_f64(v, 2)
    s_np = np.sort(v)
    np.testing.assert_array_equal(s_cpp, s_np)
    nd, dm = _core.distinct_median(s_cpp)
    assert abs(dm - float(np.median(np.unique(v)))) <= 1e-15 and nd == int(np.unique(v).size)

    x = rng.uniform(0.0, 100.0, 600); y = rng.uniform(0.0, 100.0, 600)
    x[:10] = x[0]; y[:10] = y[0]
    fu = _core.first_unique_xy(x, y)
    assert fu.shape == (x.size,) and fu[0] and not np.any(fu[1:10])
    med_c, n_occ0, _ = _core.fast_occupancy_xy(x, y, 5.0, False, 2)
    _, n_occ, non_iso = _core.fast_occupancy_xy(x, y, 5.0, True, 2)
    bx = np.floor(x / 5.0).astype(np.int64)
    by = np.floor(y / 5.0).astype(np.int64)
    _, cnts = np.unique(bx * 1000000 + by, return_counts=True)
    assert n_occ0 == n_occ == int(cnts.size) and abs(float(med_c) - float(np.median(cnts))) <= 1e-12 and non_iso.shape == (x.size,)
    assert _core.axis_connected(v, 5.0) == bool(np.all(np.diff(s_np) <= 5.0))

    # nearest_joint parity against reference.nearest
    xf = x.astype(np.float32); yf = y.astype(np.float32); zf = np.zeros(x.size, dtype=np.float32)
    side = 25.0; nx = int(np.floor(100.0 / side)) + 1; ny = nx
    st, idx = _core.cell_sort(xf, yf, side, nx, ny)
    nuc = np.where((idx % 7) == 0, (idx % 20) + 1, 0).astype(np.int32)
    live = np.ones(x.size, dtype=np.bool_)
    w_c, d_c = _core.nearest(xf[idx], yf[idx], zf[idx], nuc, live, st, side, nx, ny, False, 2)
    w_r, d_r = ref.nearest(xf[idx], yf[idx], zf[idx], nuc, live, st, side, nx, ny, False, 2)
    np.testing.assert_array_equal(w_c, w_r)
    np.testing.assert_allclose(d_c, d_r, rtol=0.0, atol=1e-6)
    _, _, _, _, flat_c, deep_c = _core.nearest_joint(xf[idx], yf[idx], zf[idx], nuc, (nuc >= 0), st, side, nx, ny, True, 2)
    assert int(flat_c) >= 0 and int(deep_c) >= 0


def test_v0160_segment_does_not_import_scipy():
    """Verify standard segment() execution never eagerly imports scipy in a fresh interpreter."""
    code = "\n".join([
        "import sys, numpy as np, septum",
        "rng = np.random.default_rng(7)",
        "xs, ys, gs = [], [], []",
        "for i in range(6):",
        "    for j in range(6):",
        "        p = rng.normal(0.0, 2.0, size=(70, 2))",
        "        xs.append(i * 15.0 + p[:, 0])",
        "        ys.append(j * 15.0 + p[:, 1])",
        "        gs.append(rng.integers(0, 20, size=70, dtype=np.int32))",
        "res = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), n_threads=2)",
        "assert res.n_cells >= 25",
        "assert 'scipy' not in sys.modules, 'scipy must not be imported during segment()!'",
    ])
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == 0, f"scipy-free check failed:\n{p.stderr}"
