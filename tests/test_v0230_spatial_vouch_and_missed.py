from __future__ import annotations

import numpy as np
import septum
from septum import _core as K
from septum import reference as R


def _make_grid_tissue(seed: int, n_side: int = 16, spacing: float = 24.0, per: int = 55, stained_frac: float = 1.0):
    rng = np.random.default_rng(seed)
    G = 120
    Pn = rng.dirichlet(np.full(G // 2, 0.3), 4)
    Pc = rng.dirichlet(np.full(G // 2, 0.3), 4)
    xs, ys, gs, trues, prs = [], [], [], [], []
    cid = 1
    for ix in range(n_side):
        for iy in range(n_side):
            cx = (ix + 0.5) * spacing + rng.normal(0.0, 1.0)
            cy = (iy + 0.5) * spacing + rng.normal(0.0, 1.0)
            ty = int(rng.integers(0, 4))
            m = max(12, int(rng.poisson(float(per) * rng.gamma(6.0, 1.0 / 6.0))))
            in_n = rng.random(m) < 0.4
            th = rng.uniform(0.0, 2.0 * np.pi, m)
            r_outer = min(10.0, 0.42 * spacing)
            d = np.where(in_n, 3.0 * np.sqrt(rng.random(m)), np.sqrt(9.0 + (r_outer ** 2 - 9.0) * rng.random(m)))
            xs.append(cx + d * np.cos(th))
            ys.append(cy + d * np.sin(th))
            gs.append(np.where(in_n, rng.choice(G // 2, m, p=Pn[ty]), G // 2 + rng.choice(G // 2, m, p=Pc[ty])).astype(np.int32))
            trues.append(np.full(m, cid, dtype=np.int64))
            keep = (stained_frac >= 1.0) or (((ix + iy) % 2 == 0) if abs(stained_frac - 0.5) < 1e-6 else (rng.random() < stained_frac))
            prs.append(np.where(in_n & keep, cid, 0).astype(np.int64))
            cid += 1
    return (
        np.concatenate(xs).astype(np.float64),
        np.concatenate(ys).astype(np.float64),
        np.concatenate(gs).astype(np.int32),
        np.concatenate(trues).astype(np.int64),
        np.concatenate(prs).astype(np.int64),
    )


def test_v0230_missed_fit_q1_point_null_prior_cpu_eq_ref():
    """C++20 accel::missed_fit and reference.missed_fit agree on the 0.5 point-null prior for q=1."""
    rng = np.random.default_rng(2320)
    nh = 120
    look = rng.normal(0.0, 1.0, (nh, 3))
    X = np.ascontiguousarray(np.column_stack([np.ones(nh), look]), dtype=np.float64)
    has = look[:, 0] > -0.2
    count = np.ones(int(has.sum()), dtype=np.float64)
    c1, q1 = K.missed_fit(X, has, count, 1)
    c4, q4 = K.missed_fit(X, has, count, 4)
    rf, qr = R.missed_fit(X, has, count, 1)
    assert np.array_equal(c1, c4) and q1 == q4
    assert abs(q1 - qr) < 1e-6
    assert np.allclose(c1, rf, atol=1e-6, rtol=1e-6)
    assert q1 > 0.90


def test_v0230_partial_nuclei_recovery_and_zero_false_new_on_complete_stain():
    """50%-stained gapped tissue recovers unseeded cells cleanly; 100%-stained adds 0 false de novo cells."""
    x, y, g, true, pr_all = _make_grid_tissue(seed=2321, n_side=16, spacing=24.0, per=55, stained_frac=1.0)
    r_all = septum.segment(x, y, g, prior_cell_id=pr_all, n_threads=4)
    assert r_all.n_cells == 256
    assert int(r_all.diagnostics.get("cells_without_nucleus", 0)) == 0

    x2, y2, g2, true2, pr_half = _make_grid_tissue(seed=2321, n_side=16, spacing=24.0, per=55, stained_frac=0.5)
    r_half = septum.segment(x2, y2, g2, prior_cell_id=pr_half, n_threads=4)
    assert int(r_half.diagnostics.get("cells_without_nucleus", 0)) >= 95
    cid = np.asarray(r_half.cell_id, dtype=np.int64)
    m = cid > 0
    wrong = 0
    for pc in np.unique(cid[m]):
        tm = true2[cid == pc]
        u, cnt = np.unique(tm[tm > 0], return_counts=True)
        if u.size:
            wrong += int((tm[tm > 0] != u[int(np.argmax(cnt))]).sum())
    assert wrong / float(m.sum()) < 0.03


def test_v0230_box_40um_fake_nuclei_zero_false_and_zero_new_cells():
    """A 40 um separated homogeneous noise box with painted fake nuclei yields 0 false and 0 de novo cells."""
    x, y, g, _, pr = _make_grid_tissue(seed=2322, n_side=10, spacing=18.0, per=50, stained_frac=1.0)
    rng = np.random.default_rng(2323)
    x0 = float(x.max()) + 40.0
    n_noise = 12_000
    xn = rng.uniform(x0, x0 + 180.0, n_noise)
    yn = rng.uniform(float(y.min()), float(y.max()), n_noise)
    gn = rng.choice(g, size=n_noise, replace=True).astype(np.int32)
    gx = np.floor((xn - x0) / 18.0).astype(np.int64)
    gy = np.floor((yn - float(y.min())) / 18.0).astype(np.int64)
    dx = (xn - x0) - (gx + 0.5) * 18.0
    dy = (yn - float(y.min())) - (gy + 0.5) * 18.0
    fake_id = int(pr.max()) + 1 + gx * 12 + gy
    prn = np.where(dx * dx + dy * dy <= 9.0, fake_id, 0).astype(np.int64)
    xb = np.concatenate([x, xn]); yb = np.concatenate([y, yn]); gb = np.concatenate([g, gn]); prb = np.concatenate([pr, prn])
    seg = septum.segment(xb, yb, gb, prior_cell_id=prb, n_threads=4)
    cid = np.asarray(seg.cell_id, dtype=np.int64)
    noise_m = np.arange(xb.size) >= x.size
    assert int((cid[noise_m] > 0).sum()) == 0
    assert int(seg.diagnostics.get("cells_without_nucleus", 0)) == 0


def test_v0230_sparse_vouch_and_8um_blur_zero_false_calls():
    """Low-depth tissue with nuclear/cytoplasmic split vouches cleanly; 8 um Gaussian blur yields 0 cells."""
    x, y, g, _, pr = _make_grid_tissue(seed=2324, n_side=14, spacing=16.0, per=24, stained_frac=1.0)
    seg = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    assert seg.n_cells >= 150
    rng = np.random.default_rng(2325)
    xb = x + rng.normal(0.0, 8.0, x.size)
    yb = y + rng.normal(0.0, 8.0, y.size)
    seg_b = septum.segment(xb, yb, g, prior_cell_id=pr, n_threads=4)
    assert seg_b.n_cells == 0


def test_v0230_missed_fit_rejects_int32_wrapped_column_count():
    """Blocker-2 guard: X.shape(1) == (1 << 32) + 2 must raise ValueError in both C++ and reference."""
    import pytest
    from septum import _core as K, reference as R
    X = np.empty((0, (1 << 32) + 2), dtype=np.float64)
    has = np.empty(0, dtype=np.bool_)
    cnt = np.empty(0, dtype=np.float64)
    with pytest.raises(ValueError):
        K.missed_fit(X, has, cnt, 1)
    with pytest.raises(ValueError):
        R.missed_fit(X, has, cnt, 1)
