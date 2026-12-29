"""Hardening, adversarial safety, and twin-reference parity tests for SEPTUM v0.15.0."""
from __future__ import annotations

import math
import numpy as np
import pytest

import septum
from conftest import adjusted_rand_score
from septum import solver as fs


def _make_cells(nx=8, ny=8, spacing=18.0, sigma=2.6, m_tx=90, G=40, K=4, seed=42):
    rng = np.random.default_rng(seed)
    xs, ys, gs, yt, pr = [], [], [], [], []
    cid = 1
    for i in range(nx):
        for j in range(ny):
            pts = rng.normal(0.0, sigma, size=(m_tx, 2))
            xs.append(i * spacing + pts[:, 0])
            ys.append(j * spacing + pts[:, 1])
            base = ((i + j) % K) * (G // K)
            gs.append(rng.integers(base, base + max(G // K, 1), size=m_tx, dtype=np.int32))
            yt.append(np.full(m_tx, cid, dtype=np.int64))
            rad = np.hypot(pts[:, 0], pts[:, 1])
            pr.append(np.where(rad < 0.7 * sigma, cid, 0).astype(np.int64))
            cid += 1
    return (
        np.concatenate(xs), np.concatenate(ys), np.concatenate(gs),
        np.concatenate(yt), np.concatenate(pr),
    )


def test_v0150_c1_550k_colocalized_pileup_no_int32_overflow():
    """Reproduces aa1d3190 signed int32 overflow in Molecules::fill (>524,288 tx in one pixel)."""
    rng = np.random.default_rng(1)
    x = np.concatenate([rng.normal(5.0, 0.01, 550_000), rng.uniform(0.0, 200.0, 10_000)])
    y = np.concatenate([rng.normal(5.0, 0.01, 550_000), rng.uniform(0.0, 200.0, 10_000)])
    g = rng.integers(0, 20, size=x.size, dtype=np.int32)
    r = septum.segment(x, y, g, n_threads=4)
    assert r.cell_id.shape == (x.size,)
    assert np.all(np.isfinite(r.posterior))


def test_v0150_c1_elongated_strip_no_infinite_loop():
    """Reproduces aa1d3190 infinite loop -> float inf crash on 4000x20 um narrow strips."""
    rng = np.random.default_rng(2)
    x = rng.uniform(0.0, 4000.0, 12_000)
    y = rng.uniform(0.0, 20.0, 12_000)
    g = rng.integers(0, 20, size=x.size, dtype=np.int32)
    r = septum.segment(x, y, g, n_threads=4)
    assert r.n_cells == 0 and np.all(r.cell_id == 0)


def test_v0150_c1_extreme_float64_coords_1e39_and_1e_40():
    """Reproduces aa1d3190 float32 overflow crash at >3.4e38 and verifies exact scale invariance."""
    from conftest import adjusted_rand_score
    x, y, g, yt, _ = _make_cells(6, 6, spacing=20.0, sigma=2.8, m_tx=80, seed=3)
    r_base = septum.segment(x, y, g, n_threads=2)
    for mult in (1e37, 1e-40):
        r = septum.segment(x * mult, y * mult, g, n_threads=2)
        assert float(adjusted_rand_score(yt, r.cell_id)) > 0.85
        assert float(adjusted_rand_score(r_base.cell_id, r.cell_id)) > 0.99


def test_v0150_c1_single_1e7_stray_2d_outlier():
    """Reproduces aa1d3190 2-iteration _spacing collapse on one stray coordinate at 1e7."""
    from conftest import adjusted_rand_score
    x, y, g, yt, _ = _make_cells(10, 10, spacing=18.0, sigma=2.5, m_tx=100, seed=4)
    r = septum.segment(np.concatenate([x, [1e7]]), np.concatenate([y, [1e7]]), np.concatenate([g, [0]]), n_threads=4)
    assert float(adjusted_rand_score(yt, r.cell_id[:-1])) > 0.85
    assert int(r.cell_id[-1]) == 0


def test_v0150_c1_single_z_80000_outlier_no_bad_alloc():
    """Reproduces aa1d3190 std::bad_alloc / int16 layer wrap on one stray z=80,000 outlier."""
    from conftest import adjusted_rand_score
    rng = np.random.default_rng(5)
    x, y, g, yt, _ = _make_cells(8, 8, spacing=18.0, sigma=2.5, m_tx=100, seed=5)
    z = rng.uniform(0.0, 20.0, x.size)
    z[-1] = 80_000.0
    with pytest.warns(UserWarning, match="using 2D segmentation"):
        r = septum.segment(x, y, g, z=z, n_threads=4)
    assert float(adjusted_rand_score(yt, r.cell_id)) > 0.85


def test_v0150_c1_tma_core_with_2p5cm_sparse_ambient_halo():
    """Reproduces aa1d3190 4x gap inflation on 200 um TMA core + 7% sparse ambient across 2.5 cm."""
    from conftest import adjusted_rand_score
    rng = np.random.default_rng(6)
    x, y, g, yt, _ = _make_cells(10, 10, spacing=20.0, sigma=2.8, m_tx=150, seed=6)
    n_amb = int(0.07 * x.size)
    xa = rng.uniform(0.0, 25_000.0, n_amb)
    ya = rng.uniform(0.0, 25_000.0, n_amb)
    ga = rng.integers(0, 40, size=n_amb, dtype=np.int32)
    r = septum.segment(np.concatenate([x, xa]), np.concatenate([y, ya]), np.concatenate([g, ga]), n_threads=4)
    assert float(adjusted_rand_score(yt, r.cell_id[:x.size])) > 0.85
    assert int(np.sum(r.cell_id[x.size:] > 0)) == 0


def test_v0150_c2_guided_nuclear_posterior_strictly_monotone_when_base_lt_1():
    """Reproduces aa1d3190 Bug #3 (chance[-1]=base < 1.0 causing cyto posterior > nuclear posterior)."""
    # Distinct cells with slightly wider nuclear masks so a few edge nuclear tx climb a neighbor's hill -> base < 1.0!
    # Geometric nuclear masks (radius 3.5 um) shifted slightly across a packed 12-um lattice
    # guarantee some mask-edge transcripts climb a neighbor's hill -> 0.5 < same_hill_nuclear < 0.98!
    rng = np.random.default_rng(7)
    xs, ys, gs, cxs, cys = [], [], [], [], []
    for i in range(12):
        for j in range(12):
            cx, cy = i * 12.0, j * 12.0
            cxs.append(cx); cys.append(cy)
            pts = rng.normal(0.0, 2.6, size=(120, 2))
            xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1])
            base_g = ((i + j) % 4) * 10
            gs.append(rng.integers(base_g, base_g + 10, size=120, dtype=np.int32))
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    # Assign each transcript to the nearest shifted nuclear disc (cx + 2.5, cy) within radius 4.5
    from scipy.spatial import cKDTree
    ctr = np.column_stack([np.asarray(cxs) + 2.5, np.asarray(cys)])
    d_n, idx_n = cKDTree(ctr).query(np.column_stack([x, y]), k=1)
    pr = np.where(d_n < 4.5, idx_n + 1, 0).astype(np.int64)
    r = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    assert float(r.diagnostics["same_hill_nuclear"]) < 0.999, "Fixture must exercise base < 1.0"
    in_a = (pr > 0) & (r.cell_id > 0)
    cy_a = (pr == 0) & (r.cell_id > 0)
    assert np.any(in_a) and np.any(cy_a)
    assert float(r.posterior[in_a].min()) == 1.0
    assert float(r.posterior[in_a].min()) >= float(r.posterior[cy_a].max())


def test_v0150_c2_dead_nucleus_does_not_shadow_live_tissue():
    """Dead nucleus outside accepted tissue must not shadow adjacent live border cytoplasm (kills reverted nuc_live)."""
    rng = np.random.default_rng(13)
    xs, ys, gs, pr = [], [], [], []
    cid = 1
    for i in range(6):
        for j in range(6):
            cx, cy = i * 16.0, j * 16.0
            pts = rng.normal(0.0, 2.2, size=(80, 2))
            xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1])
            gs.append(rng.integers(0, 20, size=80, dtype=np.int32))
            rad = np.hypot(pts[:, 0], pts[:, 1])
            pr.append(np.where(rad < 2.2, cid, 0).astype(np.int64))
            cid += 1
    # 3 live border cytoplasm transcripts at x=84.5..85.5, y=32.0
    xs.append(np.array([84.5, 85.0, 85.5])); ys.append(np.array([32.0, 32.0, 32.0]))
    gs.append(np.array([0, 1, 2], dtype=np.int32)); pr.append(np.zeros(3, dtype=np.int64))
    # Dead nucleus 9999: 19 molecules in a tight dead noise cluster at x=140 (so nuc_alive[9999]=False)
    # plus 1 stray molecule at x=87.5 right beside the border cytoplasm (closer than x=80 nucleus at <=82.2!)
    xs.append(np.concatenate([np.array([87.5]), rng.normal(140.0, 0.3, 19)]))
    ys.append(np.concatenate([np.array([32.0]), rng.normal(32.0, 0.3, 19)]))
    gs.append(rng.integers(0, 20, 20, dtype=np.int32))
    pr.append(np.full(20, 9999, dtype=np.int64))
    xs.append(rng.uniform(93.0, 190.0, 400)); ys.append(rng.uniform(0.0, 80.0, 400))
    gs.append(rng.integers(0, 20, 400, dtype=np.int32))
    pr.append(np.zeros(400, dtype=np.int64))
    res = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), prior_cell_id=np.concatenate(pr), n_threads=2)
    assert not np.any(res.cell_id == 9999), "Dead-region nucleus 9999 must never be assigned to live tissue!"
    assert np.all(res.cell_id[2880:2883] > 0), "Dead nucleus 9999 must not shadow adjacent live border cytoplasm!"
    assert res.n_cells >= 30


def test_v0150_c2_visium_hd_weights_scale_invariant_and_active():
    """Verifies weights are genuinely used in deposition & strictly invariant to positive rescaling."""
    x, y, g, yt, _ = _make_cells(8, 8, spacing=18.0, sigma=2.8, m_tx=80, seed=8)
    rng = np.random.default_rng(88)
    w = rng.uniform(1.0, 20.0, size=x.size)
    r1 = septum.segment(x, y, g, weights=w, n_threads=4)
    r2 = septum.segment(x, y, g, weights=w * 9.25, n_threads=4)
    r0 = septum.segment(x, y, g, n_threads=4)
    assert np.array_equal(r1.cell_id, r2.cell_id)
    assert np.allclose(r1.posterior, r2.posterior, atol=1e-12)
    assert (not np.array_equal(r1.cell_id, r0.cell_id)) or abs(r1.diagnostics["width"] - r0.diagnostics["width"]) > 1e-6


def test_v0150_cpu_vs_pure_python_reference_parity():
    """Verifies exact twin-reference parity between C++ _field_core and pure-NumPy field_reference."""
    x, y, g, yt, pr = _make_cells(5, 5, spacing=18.0, sigma=2.6, m_tx=70, seed=99)
    rng = np.random.default_rng(99)
    w = rng.uniform(1.0, 5.0, size=x.size)
    for pr_arg, w_arg in ((None, None), (pr, None), (None, w)):
        c_cpu, p_cpu, _ = fs.segment_field(x, y, g, prior_cell_id=pr_arg, weights=w_arg, n_threads=4, backend="cpu")
        c_ref, p_ref, _ = fs.segment_field(x, y, g, prior_cell_id=pr_arg, weights=w_arg, n_threads=1, backend="reference")
        assert np.array_equal(c_cpu, c_ref)
        assert float(np.max(np.abs(p_cpu - p_ref))) < 1e-12


def test_v0150_by_place_cross_cut_fixed_half_no_oob_and_parity():
    """Reproduces cross-cut by_place OOB bug when gene has half==2 on one side and fixed half in {0,1} on the other."""
    from septum import _core, reference

    X = np.array([1.0, 2.99, 3.01, 5.0], dtype=np.float32)
    Y = np.array([1.0, 1.00, 1.00, 1.0], dtype=np.float32)
    gene = np.array([0, 0, 0, 0], dtype=np.int32)
    start, order = _core.cell_sort(X, Y, 2.0, 3, 1)
    Xo, Yo, go = X[order], Y[order], gene[order]
    # Left molecules marked 2, right molecules fixed to half=1; pair (2.99, 3.01) straddles the boundary!
    h_init = np.where(Xo < 3.0, 2, 1).astype(np.uint8)
    h_cpp = h_init.copy()
    h_ref = h_init.copy()
    _core.by_place(h_cpp, Xo, Yo, go, start, 2.0, 3, 1, 1.0, 2)
    reference.by_place(h_ref, Xo, Yo, go, start, 2.0, 3, 1, 1.0, 1)
    assert np.array_equal(h_cpp, h_ref)
    assert set(np.unique(h_cpp)).issubset({0, 1})
    # The molecule at x=2.99 has nearest same-gene neighbor at x=3.01 (fixed half=1) -> must inherit 1!
    idx_299 = int(np.argmin(np.abs(Xo - 2.99)))
    assert int(h_cpp[idx_299]) == 1


def test_v0150_r2_fake_prior_on_smoothed_tissue_zero_cells():
    """Regression test: fake nuclear priors on non-cellular smoothed tissue must not bypass _apart (fails on b8edc507)."""
    rng = np.random.default_rng(115)
    n = 12000
    centers = rng.uniform(0.0, 240.0, size=(12, 2))
    pick = rng.integers(0, 12, size=n)
    x = centers[pick, 0] + rng.normal(0.0, 22.0, size=n)
    y = centers[pick, 1] + rng.normal(0.0, 22.0, size=n)
    g = rng.integers(0, 40, size=n, dtype=np.int32)
    pr = np.zeros(n, dtype=np.int64)
    cid = 1
    for cx in np.arange(0.0, 240.0, 35.0):
        for cy in np.arange(0.0, 240.0, 35.0):
            m = (x - cx) ** 2 + (y - cy) ** 2 <= 9.0 ** 2
            pr[m] = cid
            cid += 1
    res = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    assert res.n_cells == 0, f"Fake prior on smooth tissue leaked {res.n_cells} false cells!"


def test_v0150_r2_deal_segregated_single_marker_compartments():
    """Regression test: spatially segregated 1-gene compartments must not be wiped out by deal() (fails on b8edc507)."""
    rng = np.random.default_rng(42)
    xs, ys, gs, yt, pr = [], [], [], [], []
    cid = 1
    for ix in range(16):
        for iy in range(6):
            cx = ix * 16.0 + (40.0 if ix >= 8 else 0.0)
            cy = iy * 16.0
            pts = rng.normal(0.0, 2.2, size=(90, 2))
            xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1])
            gs.append(np.full(90, 0 if ix < 8 else 1, dtype=np.int32))
            yt.append(np.full(90, cid, dtype=np.int64))
            pr.append(np.where(np.hypot(pts[:, 0], pts[:, 1]) < 2.8, cid, 0).astype(np.int64))
            cid += 1
    x, y, g, truth, prior = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(yt), np.concatenate(pr)
    res_sf = septum.segment(x, y, g, n_threads=2)
    res_pr = septum.segment(x, y, g, prior_cell_id=prior, n_threads=2)
    assert res_sf.n_cells >= 85 and adjusted_rand_score(truth, res_sf.cell_id) >= 0.90
    assert res_pr.n_cells >= 85 and adjusted_rand_score(truth, res_pr.cell_id) >= 0.90


def test_v0150_r2_deal_cut_clamped_nx1_and_right_heavy_parity():
    """Regression test: deal() must not read empty [nx, nx) when nx==1 or right column >50% (fails on b8edc507)."""
    from septum import _core, reference
    X = np.array([0.5, 2.5, 2.6, 2.7], dtype=np.float32)
    Y = np.array([0.5, 0.5, 0.6, 0.7], dtype=np.float32)
    g = np.zeros(4, dtype=np.int32)
    st, order = _core.cell_sort(X, Y, 2.0, 2, 1)
    h_cpp = _core.deal(g[order], np.empty(0, np.int64), st, 2, 1, np.array([0], np.int64))
    h_ref = reference.deal(g[order], np.empty(0, np.int64), st, 2, 1, np.array([0], np.int64))
    assert np.array_equal(h_cpp, h_ref) and np.all(h_cpp == 2)
    st1, ord1 = _core.cell_sort(np.array([0.2, 0.4, 0.6, 0.8], np.float32), Y, 2.0, 1, 1)
    h1_cpp = _core.deal(g[ord1], np.empty(0, np.int64), st1, 1, 1, np.array([0], np.int64))
    h1_ref = reference.deal(g[ord1], np.empty(0, np.int64), st1, 1, 1, np.array([0], np.int64))
    assert np.array_equal(h1_cpp, h1_ref) and np.all(h1_cpp == 2)
    # G=2 co-expressed right-heavy check (deterministically kills reverted cut clamp!)
    X2 = np.array([0.4, 0.5, 2.5, 2.55, 2.6, 2.65, 2.7, 2.75], dtype=np.float32)
    Y2 = np.array([0.4, 0.5, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75], dtype=np.float32)
    g2 = np.array([0, 1, 0, 1, 0, 1, 0, 1], dtype=np.int32)
    st2, ord2 = _core.cell_sort(X2, Y2, 2.0, 2, 1)
    h2_cpp = _core.deal(g2[ord2], np.empty(0, np.int64), st2, 2, 1, np.array([0, 1], np.int64))
    h2_ref = reference.deal(g2[ord2], np.empty(0, np.int64), st2, 2, 1, np.array([0, 1], np.int64))
    assert np.array_equal(h2_cpp, h2_ref) and int(h2_cpp[0]) in (0, 1)


def test_v0150_r2_diagonal_collinear_zero_cells():
    """Regression test: 45-degree diagonal collinear transcripts must return 0 cells (fails on b8edc507)."""
    x = np.linspace(0.0, 1000.0, 5000)
    g = (np.arange(5000, dtype=np.int32) % 20)
    res = septum.segment(x, x, g, n_threads=2)
    assert res.n_cells == 0 and not np.any(res.cell_id > 0)
    res30 = septum.segment(x * 0.8660254037844386, x * 0.5, g, n_threads=2)
    assert res30.n_cells == 0


def test_v0150_r3_deal_segregated_compartments_with_stray_and_ambient_noise():
    """Regression test: 1 stray tx (0.02%) and 1% ambient noise across 2- and 3-compartment single-marker tissues (fails on 583d684f)."""
    rng = np.random.default_rng(141)
    xs, ys, gs, prs, tru = [], [], [], [], []
    cid = 1
    for comp in (0, 1):
        ox = comp * 140.0
        for i in range(6):
            for j in range(8):
                p = rng.normal(0.0, 2.0, size=(45, 2))
                xs.append(ox + i * 16.0 + p[:, 0]); ys.append(j * 16.0 + p[:, 1])
                gs.append(np.full(45, comp, dtype=np.int32))
                prs.append(np.where(np.hypot(p[:, 0], p[:, 1]) < 2.2, cid, 0).astype(np.int64))
                tru.append(np.full(45, cid, dtype=np.int64))
                cid += 1
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs)
    pr = np.concatenate(prs); t = np.concatenate(tru)
    g[0] = 1
    g[-1] = 0
    r_sf = septum.segment(x, y, g, n_threads=2)
    r_pr = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    assert r_sf.n_cells >= 90 and adjusted_rand_score(t, r_sf.cell_id) >= 0.98
    assert r_pr.n_cells >= 90 and adjusted_rand_score(t, r_pr.cell_id) >= 0.98

    xs3, ys3, gs3, tru3 = [], [], [], []
    cid = 1
    for comp in (0, 1, 2):
        ox = comp * 140.0
        for i in range(6):
            for j in range(8):
                p = rng.normal(0.0, 2.0, size=(45, 2))
                xs3.append(ox + i * 16.0 + p[:, 0]); ys3.append(j * 16.0 + p[:, 1])
                gc = np.full(45, comp, dtype=np.int32)
                flip = rng.random(45) < 0.01
                gc[flip] = rng.integers(0, 3, size=int(flip.sum()), dtype=np.int32)
                gs3.append(gc); tru3.append(np.full(45, cid, dtype=np.int64))
                cid += 1
    r3 = septum.segment(np.concatenate(xs3), np.concatenate(ys3), np.concatenate(gs3), n_threads=2)
    assert r3.n_cells >= 135 and adjusted_rand_score(np.concatenate(tru3), r3.cell_id) >= 0.98

    x_n = rng.uniform(0.0, 400.0, 10000); y_n = rng.uniform(0.0, 400.0, 10000)
    g_n = (x_n >= 200.0).astype(np.int32)
    fl = rng.random(10000) < 0.01
    g_n[fl] = 1 - g_n[fl]
    assert septum.segment(x_n, y_n, g_n, n_threads=2).n_cells == 0

    ranks = np.arange(1, 501, dtype=np.float64); probs = (1.0 / ranks) / np.sum(1.0 / ranks)
    nz = 8000
    xz = rng.uniform(0.0, 400.0, nz); yz = rng.uniform(0.0, 400.0, nz)
    gz = rng.choice(500, size=nz, p=probs).astype(np.int32)
    dups = rng.choice(nz, size=nz // 5, replace=False)
    xz = np.concatenate([xz, xz[dups] + rng.normal(0.0, 0.08, dups.size)])
    yz = np.concatenate([yz, yz[dups] + rng.normal(0.0, 0.08, dups.size)])
    gz = np.concatenate([gz, gz[dups]])
    assert septum.segment(xz, yz, gz, n_threads=2).n_cells == 0


def test_v0150_r3_collinear_shifted_jittered_and_1e16_outlier_safe():
    """Regression test: shifted/jittered collinear lines -> 0 cells, 1e12/1e16 outlier -> 100 cells, 20x2 duct -> 40 cells (fails on 583d684f)."""
    import math
    t = np.linspace(0.0, 1000.0, 5000)
    g = np.arange(5000, dtype=np.int32) % 20
    rng = np.random.default_rng(91)

    for deg in (0.0, 15.0, 17.0, 30.0, 37.0, 45.0, 60.0, 89.9):
        th = math.radians(deg)
        bx, by = t * math.cos(th), t * math.sin(th)
        for ox, oy in ((0.0, 0.0), (12345.67, -98765.43)):
            assert septum.segment(bx + ox, by + oy, g, n_threads=2).n_cells == 0
    for eps in (1e-9, 1e-6, 1e-3):
        x = t + rng.normal(0.0, eps, t.size) + 12345.67
        y = t - rng.normal(0.0, eps, t.size) - 98765.43
        assert septum.segment(x, y, g, n_threads=2).n_cells == 0, f"eps={eps} leaked false cells!"

    xs, ys, gs, tru = [], [], [], []
    cid = 1
    for i in range(10):
        for j in range(10):
            p = rng.normal(0.0, 2.0, size=(80, 2))
            xs.append(i * 20.0 + p[:, 0]); ys.append(j * 20.0 + p[:, 1])
            gs.append(rng.integers(0, 30, size=80, dtype=np.int32))
            tru.append(np.full(80, cid, dtype=np.int64))
            cid += 1
    bx = np.concatenate(xs); by = np.concatenate(ys); bg = np.concatenate(gs); bt = np.concatenate(tru)
    for D in (1e12, 1e16):
        r_out = septum.segment(np.concatenate([bx, [D]]), np.concatenate([by, [D]]), np.concatenate([bg, [0]]), n_threads=2)
        assert r_out.n_cells >= 95 and adjusted_rand_score(bt, r_out.cell_id[:-1]) >= 0.98
        assert r_out.cell_id[-1] == 0

    xd, yd, gd, td = [], [], [], []
    cid = 1
    for i in range(20):
        for j in range(2):
            p = rng.normal(0.0, 2.0, size=(80, 2))
            xd.append(i * 15.0 + p[:, 0]); yd.append(j * 15.0 + p[:, 1])
            gd.append(rng.integers(0, 30, size=80, dtype=np.int32))
            td.append(np.full(80, cid, dtype=np.int64))
            cid += 1
    r_d = septum.segment(np.concatenate(xd), np.concatenate(yd), np.concatenate(gd), n_threads=2)
    assert r_d.n_cells >= 38 and adjusted_rand_score(np.concatenate(td), r_d.cell_id) >= 0.98
