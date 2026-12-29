"""Regression tests for v0.24.0 structural robustness, weighted row aggregation, and posterior calibration."""
from __future__ import annotations

import warnings
import numpy as np
import pytest
import septum


def _pure_ari(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.int64); b = np.asarray(b, dtype=np.int64)
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    na, nb = int(ai.max()) + 1, int(bi.max()) + 1
    _, cnt = np.unique(ai * nb + bi, return_counts=True)
    ra = np.bincount(ai, minlength=na); rb = np.bincount(bi, minlength=nb)
    n = len(a)
    sc = float(np.sum(cnt * (cnt - 1) / 2.0))
    sa = float(np.sum(ra * (ra - 1) / 2.0)); sb = float(np.sum(rb * (rb - 1) / 2.0))
    tot = n * (n - 1) / 2.0
    exp = sa * sb / tot if tot > 0 else 0.0
    den = 0.5 * (sa + sb) - exp
    return float((sc - exp) / den) if den != 0 else 0.0


def test_p1_1_heavy_tail_secretory_cells_no_wipeout():
    rng = np.random.default_rng(1100)
    xs, ys, gs, cids = [], [], [], []
    cid = 1
    for iy in range(8):
        for ix in range(8):
            cx, cy = (ix + 0.5) * 18.0, (iy + 0.5) * 18.0
            n_m = 15000 if cid in (1, 10, 20) else 800
            ang = rng.uniform(0, 2 * np.pi, n_m); rad = 4.5 * np.sqrt(rng.uniform(0, 1, n_m))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
            gs.append(rng.integers(0, 40, n_m)); cids.append(np.full(n_m, cid))
            cid += 1
    x, y, g, c = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs).astype(np.int32), np.concatenate(cids)
    res = septum.segment(x, y, g, n_threads=2)
    assert res.n_cells >= 60
    assert _pure_ari(c, res.cell_id) >= 0.95


def test_p1_2_spatial_domain_exclusive_markers_cpu_eq_ref():
    rng = np.random.default_rng(1200)
    xs, ys, gs, cids = [], [], [], []
    cid = 1
    for iy in range(10):
        for ix in range(10):
            cx, cy = (ix + 0.5) * 14.0, (iy + 0.5) * 14.0
            ang = rng.uniform(0, 2 * np.pi, 40); rad = 3.5 * np.sqrt(rng.uniform(0, 1, 40))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
            gs.append(rng.integers(0, 20, 40) if ix < 5 else rng.integers(20, 40, 40))
            cids.append(np.full(40, cid)); cid += 1
    x, y, g, c = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs).astype(np.int32), np.concatenate(cids)
    rc = septum.segment(x, y, g, n_threads=2, backend="cpu")
    rr = septum.segment(x, y, g, n_threads=1, backend="reference")
    assert np.array_equal(rc.cell_id, rr.cell_id)
    assert _pure_ari(c, rc.cell_id) >= 0.85


def test_p1_4_guided_3d_mixed_monolayer_and_6plane_stack():
    rng = np.random.default_rng(1300)
    xs, ys, zs, gs, cids, prs = [], [], [], [], [], []
    cid = 1
    for iy in range(8):
        for ix in range(8):
            cx, cy = (ix + 0.5) * 12.0, (iy + 0.5) * 12.0
            ang = rng.uniform(0, 2 * np.pi, 40); rad = 3.5 * np.sqrt(rng.uniform(0, 1, 40))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang)); zs.append(np.zeros(40))
            gs.append(rng.integers(0, 30, 40)); cids.append(np.full(40, cid)); prs.append(np.where(rad <= 2.0, cid, 0))
            cid += 1
    for iz in range(2):
        zc = 4.0 + iz * 12.0
        for iy in range(5):
            for ix in range(5):
                cx, cy = 120.0 + (ix + 0.5) * 12.0, (iy + 0.5) * 12.0
                pts = rng.normal(0, 1, (50, 3)); pts /= np.linalg.norm(pts, axis=1, keepdims=True)
                rad = 3.5 * (rng.uniform(0, 1, 50) ** (1 / 3))
                xs.append(cx + rad * pts[:, 0]); ys.append(cy + rad * pts[:, 1]); zs.append(zc + rad * pts[:, 2])
                gs.append(rng.integers(0, 30, 50)); cids.append(np.full(50, cid)); prs.append(np.where(rad <= 2.0, cid, 0))
                cid += 1
    x, y, z = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
    g, c, p = np.concatenate(gs).astype(np.int32), np.concatenate(cids), np.concatenate(prs)
    r_mix = septum.segment(x, y, g, z=z, prior_cell_id=p, n_threads=2)
    assert r_mix.diagnostics["dim"] == 3
    m3d = x >= 115.0
    assert _pure_ari(c[m3d], r_mix.cell_id[m3d]) >= 0.95

    # 6-plane quantized 3D stack
    xs, ys, zs, gs, cids, prs = [], [], [], [], [], []
    cid = 1
    for iz in range(2):
        zc = 5.0 + iz * 10.0
        for iy in range(6):
            for ix in range(6):
                cx, cy = (ix + 0.5) * 12.0, (iy + 0.5) * 12.0
                pts = rng.normal(0, 1, (50, 3)); pts /= np.linalg.norm(pts, axis=1, keepdims=True)
                rad = 3.6 * (rng.uniform(0, 1, 50) ** (1 / 3))
                xs.append(cx + rad * pts[:, 0]); ys.append(cy + rad * pts[:, 1]); zs.append(zc + rad * pts[:, 2])
                gs.append(rng.integers(0, 30, 50)); cids.append(np.full(50, cid)); prs.append(np.where(rad <= 2.0, cid, 0))
                cid += 1
    x6, y6 = np.concatenate(xs), np.concatenate(ys)
    z6 = np.round(np.clip(np.concatenate(zs), 0, 20) / 20.0 * 5) * (20.0 / 5)
    g6, c6, p6 = np.concatenate(gs).astype(np.int32), np.concatenate(cids), np.concatenate(prs)
    r6 = septum.segment(x6, y6, g6, z=z6, prior_cell_id=p6, n_threads=2)
    assert r6.diagnostics["dim"] == 3
    assert _pure_ari(c6, r6.cell_id) >= 0.95


def test_p2_1_weighted_homes_and_off_home_bleed_immune():
    rng = np.random.default_rng(2100)
    xs, ys, gs, cids, prs, ws = [], [], [], [], [], []
    cid = 1
    for iy in range(8):
        for ix in range(8):
            cx, cy = (ix + 0.5) * 14.0, (iy + 0.5) * 14.0
            ang = rng.uniform(0, 2 * np.pi, 35); rad = 4.5 * np.sqrt(rng.uniform(0, 1, 35))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang))
            gs.append(rng.integers(0, 30, 35)); cids.append(np.full(35, cid))
            prs.append(np.zeros(35, np.int64)); ws.append(np.full(35, 50.0))
            xs.append(np.array([cx - 0.3, cx + 0.3])); ys.append(np.array([cy, cy]))
            gs.append(np.array([0, 1])); cids.append(np.array([cid, cid]))
            prs.append(np.array([cid, cid])); ws.append(np.array([500.0, 500.0]))
            if ix < 7:
                xs.append(np.array([cx + 12.0, cx + 12.2, cx + 11.8]))
                ys.append(np.array([cy, cy + 0.2, cy - 0.2]))
                gs.append(np.array([2, 3, 4])); cids.append(np.array([cid, cid, cid]))
                prs.append(np.array([cid, cid, cid])); ws.append(np.array([0.1, 0.1, 0.1]))
            cid += 1
    x, y = np.concatenate(xs), np.concatenate(ys)
    g, c, p, w = np.concatenate(gs).astype(np.int32), np.concatenate(cids), np.concatenate(prs), np.concatenate(ws)
    res = septum.segment(x, y, g, prior_cell_id=p, weights=w, n_threads=2)
    cyto = p == 0
    assert float((res.cell_id[cyto] == c[cyto]).mean()) >= 0.98
    assert float(res.diagnostics["own_share_nuclear"]) >= 0.95


def test_p0_1b_and_p0_3_posterior_strictly_positive_and_calibrated():
    rng = np.random.default_rng(4000)
    xs, ys, gs, cids, prs, rts = [], [], [], [], [], []
    cid = 1
    for iy in range(10):
        for ix in range(14):
            cx, cy = (ix + 0.5) * 7.5, (iy + 0.5) * 7.5
            ang = rng.uniform(0, 2 * np.pi, 30); rad = 1.8 * np.sqrt(rng.uniform(0, 1, 30))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang)); gs.append(rng.integers(0, 30, 30))
            cids.append(np.full(30, cid)); prs.append(np.full(30, cid)); rts.append(rad)
            ang = rng.uniform(0, 2 * np.pi, 35); rad = np.sqrt(rng.uniform(1.8**2, 3.2**2, 35))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang)); gs.append(rng.integers(0, 30, 35))
            cids.append(np.full(35, cid)); prs.append(np.zeros(35, np.int64)); rts.append(rad)
            cid += 1
    xs.append(rng.uniform(0, 105, 1200)); ys.append(rng.uniform(0, 75, 1200)); gs.append(rng.integers(0, 30, 1200))
    cids.append(np.zeros(1200, np.int64)); prs.append(np.zeros(1200, np.int64)); rts.append(np.full(1200, -1.0))
    n_small = sum(len(a) for a in xs)
    for iy in range(6):
        for ix in range(10):
            cx, cy = 120.0 + (ix + 0.5) * 20.0, (iy + 0.5) * 20.0
            ang = rng.uniform(0, 2 * np.pi, 110); rad = 2.5 * np.sqrt(rng.uniform(0, 1, 110))
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang)); gs.append(rng.integers(0, 30, 110))
            cids.append(np.full(110, cid)); prs.append(np.full(110, cid)); rts.append(rad)
            ang = rng.uniform(0, 2 * np.pi, 310); rad = rng.uniform(2.5, 8.5, 310)
            xs.append(cx + rad * np.cos(ang)); ys.append(cy + rad * np.sin(ang)); gs.append(rng.integers(0, 30, 310))
            cids.append(np.full(310, cid)); prs.append(np.zeros(310, np.int64)); rts.append(rad)
            cid += 1
    xs.append(rng.uniform(120, 320, 2400)); ys.append(rng.uniform(0, 120, 2400)); gs.append(rng.integers(0, 30, 2400))
    cids.append(np.zeros(2400, np.int64)); prs.append(np.zeros(2400, np.int64)); rts.append(np.full(2400, -1.0))
    x, y = np.concatenate(xs), np.concatenate(ys)
    g, c, p, rt = np.concatenate(gs).astype(np.int32), np.concatenate(cids), np.concatenate(prs), np.concatenate(rts)
    ms = np.arange(len(x)) < n_small; ml = ~ms

    rg = septum.segment(x, y, g, prior_cell_id=p, n_threads=2)
    rsf = septum.segment(x, y, g, n_threads=2)
    # Strictly positive posterior whenever cell_id > 0 (0 zero-posterior calls!)
    assert int(np.sum((rg.cell_id > 0) & (rg.posterior <= 0.0))) == 0
    assert int(np.sum((rsf.cell_id > 0) & (rsf.posterior <= 0.0))) == 0
    assert int(np.sum((rg.cell_id == 0) & (rg.posterior != 0.0))) == 0
    assert int(np.sum((rsf.cell_id == 0) & (rsf.posterior != 0.0))) == 0
    # Outer large-cell true cytoplasm ranked cleanly above small-cell background/wrong calls!
    right_l = ml & (c > 0) & (p == 0) & (rg.cell_id == c) & (rt >= 6.0)
    wrong_s = ms & (rg.cell_id > 0) & (rg.cell_id != c)
    assert float(np.median(rg.posterior[right_l])) > float(np.median(rg.posterior[wrong_s])) + 0.15


def test_weighted_row_aggregation_invariance_sf_and_prior():
    """Splitting weighted rows (x, y, g, w) into identical-coordinate half-weight rows (x, y, g, w/2),
    including single-occurrence genes sharing a spot, must yield bit-exact cell_id and posterior."""
    rng = np.random.default_rng(42)
    xs, ys, gs, ws, prs = [], [], [], [], []
    cid = 1
    for ix in range(8):
        for iy in range(8):
            cx, cy = (ix + 0.5) * 14.0, (iy + 0.5) * 14.0
            ang = rng.uniform(0, 2 * np.pi, 60); rad = 4.2 * np.sqrt(rng.uniform(0, 1, 60))
            xs.append(np.round((cx + rad * np.cos(ang)) / 1.0) * 1.0)
            ys.append(np.round((cy + rad * np.sin(ang)) / 1.0) * 1.0)
            g_c = rng.integers(0, 30, 60, dtype=np.int32)
            g_c[:15] = 100 + cid * 15 + np.arange(15)
            gs.append(g_c); ws.append(rng.uniform(1.0, 5.0, 60))
            prs.append(np.where(rad <= 2.0, cid, 0))
            cid += 1
    x, y, g, w, pr = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs).astype(np.int32), np.concatenate(ws), np.concatenate(prs)
    m_sp = (np.arange(len(x)) % 2 == 0)
    xb = np.concatenate([x[~m_sp], x[m_sp], x[m_sp]])
    yb = np.concatenate([y[~m_sp], y[m_sp], y[m_sp]])
    gb = np.concatenate([g[~m_sp], g[m_sp], g[m_sp]])
    wb = np.concatenate([w[~m_sp], w[m_sp] * 0.5, w[m_sp] * 0.5])
    prb = np.concatenate([pr[~m_sp], pr[m_sp], pr[m_sp]])
    n_ns = int((~m_sp).sum())
    for p0, pb in [(None, None), (pr, prb)]:
        r0 = septum.segment(x, y, g, prior_cell_id=p0, weights=w, n_threads=2)
        rb = septum.segment(xb, yb, gb, prior_cell_id=pb, weights=wb, n_threads=2)
        assert r0.n_cells >= 60 and rb.n_cells == r0.n_cells
        rb_cid = np.empty_like(r0.cell_id); rb_post = np.empty_like(r0.posterior)
        rb_cid[~m_sp] = rb.cell_id[:n_ns]; rb_cid[m_sp] = rb.cell_id[n_ns:n_ns + int(m_sp.sum())]
        rb_post[~m_sp] = rb.posterior[:n_ns]; rb_post[m_sp] = rb.posterior[n_ns:n_ns + int(m_sp.sum())]
        assert np.array_equal(r0.cell_id, rb_cid)
        assert np.allclose(r0.posterior, rb_post, atol=0.0, rtol=0.0)
    # Signed-zero (-0.0 vs +0.0) canonicalization and huge-weight (1e308) sum overflow safety
    xz = x - x.min(); xz_neg = xz.copy(); xz_neg[xz_neg == 0.0] = -0.0
    m0 = xz == 0.0
    rz0 = septum.segment(xz, y, g, weights=w, n_threads=2)
    rz1 = septum.segment(np.concatenate([xz, xz_neg[m0]]), np.concatenate([y, y[m0]]),
                         np.concatenate([g, g[m0]]),
                         weights=np.concatenate([np.where(m0, w * 0.5, w), w[m0] * 0.5]), n_threads=2)
    assert np.array_equal(rz0.cell_id, rz1.cell_id[:len(xz)])
    w_big = np.full(len(x), 1e308, dtype=np.float64)
    r_big = septum.segment(np.repeat(x, 2), np.repeat(y, 2), np.repeat(g, 2), weights=np.repeat(w_big, 2), n_threads=2)
    assert r_big.n_cells >= 60 and bool(np.isfinite(r_big.posterior).all())


@pytest.mark.parametrize("w_lo", [1.0, 1e-20, 1e-280])
def test_weighted_row_aggregation_wide_dynamic_range_1e308_and_1(w_lo: float) -> None:
    """Splitting a single small-weight row beside a 1e308 outlier must be bit-exact in stain-free and prior-guided modes."""
    rng = np.random.default_rng(77)
    xs, ys, gs, ps = [], [], [], []
    cid = 0
    for gx in range(6):
        for gy in range(6):
            cid += 1
            cx, cy = 12.0 + gx * 14.0, 12.0 + gy * 14.0
            xs.append(cx + rng.normal(0.0, 1.4, 20)); ys.append(cy + rng.normal(0.0, 1.4, 20))
            gs.append(rng.integers(0, 24, 20)); ps.append(np.full(20, cid, dtype=np.int64))
            xs.append(cx + rng.normal(0.0, 3.2, 20)); ys.append(cy + rng.normal(0.0, 3.2, 20))
            gs.append(rng.integers(0, 24, 20)); ps.append(np.zeros(20, dtype=np.int64))
    # Include 200 uniform ambient background molecules
    xs.append(rng.uniform(0.0, 96.0, 200)); ys.append(rng.uniform(0.0, 96.0, 200))
    gs.append(rng.integers(0, 24, 200)); ps.append(np.zeros(200, dtype=np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs).astype(np.int32); p = np.concatenate(ps)
    n = x.size
    w = np.full(n, w_lo, dtype=np.float64)
    w[0] = 1e308
    # Split index 1 (a w_lo row) into two identical half-weight rows
    x_s = np.concatenate([x, [x[1]]]); y_s = np.concatenate([y, [y[1]]]); g_s = np.concatenate([g, [g[1]]]); p_s = np.concatenate([p, [p[1]]])
    w_s = np.concatenate([w.copy(), [0.5 * w[1]]]); w_s[1] = 0.5 * w[1]
    for pr_in, pr_s in ((None, None), (p, p_s)):
        r1 = septum.segment(x, y, g, prior_cell_id=pr_in, weights=w, backend="cpu", n_threads=4)
        r2 = septum.segment(x_s, y_s, g_s, prior_cell_id=pr_s, weights=w_s, backend="cpu", n_threads=4)
        assert np.array_equal(r1.cell_id, r2.cell_id[:n])
        assert float(np.max(np.abs(r1.posterior - r2.posterior[:n]))) == 0.0
