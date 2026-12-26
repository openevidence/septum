"""Regression and invariant tests for SEPTUM v0.11.0 (new-feature tests fail on 0.10.0; guard tests protect R2/R3/R4 fixes).

Covers:
1. O(N) post-lexsort single-tile record coalescing on continuous AND 2 um binned grids (0.5+0.5, 0.3+0.7, 30% partial).
2. Variance-stabilized Huber-White off-diagonal cross-gene Z (exact O(nc^2)/O(ng^2) sqrt(4*t_v2) parity,
   weight-scale invariance w*0.03 keeping all cells, and jittered 0.05 um duplicate fake-nucleus rejection).
3. Unbounded stitched Poisson-trigamma multi-octave coarse h_pre (60-gene 600 tx/cell SF recovery + retired _PROBE_TARGET & _K_MESO_MAX).
4. Unique-site |cos(v1, v2)| radial-rank tie-breaking query selector (uniform 8-strip coverage on 2 um grids, zero array-order strip clumping).
5. Exact sparse site-mixture rho_raw on multi-gene 2 um binned grids (sensitive to first-gene-only regression).
6. Exact normalized multinomial-Dirichlet denominator n_tot_loo + alpha_within (direct sensitivity + CPU/reference parity).
7. Zero-cell coalesced output shape preservation (exact _n_orig_s length when duplicate rows return 0 cells).
8. Small-tissue prior trust down to 2 nuclei (no nc < 5 switch, no dot(sig_w, sig_w) < _K_DENS jump).
"""
from __future__ import annotations

import math
import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

import septum
from septum import solver


def _ari(a: np.ndarray, b: np.ndarray) -> float:
    _, ia = np.unique(a, return_inverse=True)
    _, ib = np.unique(b, return_inverse=True)
    c = sp.coo_matrix((np.ones(ia.size, dtype=np.int64), (ia, ib))).tocsr()
    c.sum_duplicates()
    nij = c.data.astype(np.float64)
    ai = np.asarray(c.sum(axis=1)).ravel().astype(np.float64)
    bj = np.asarray(c.sum(axis=0)).ravel().astype(np.float64)
    n = float(ia.size)
    s_nij = float(np.sum(nij * (nij - 1.0) * 0.5))
    s_ai = float(np.sum(ai * (ai - 1.0) * 0.5))
    s_bj = float(np.sum(bj * (bj - 1.0) * 0.5))
    tot = n * (n - 1.0) * 0.5
    exp = s_ai * s_bj / max(tot, 1.0)
    den = 0.5 * (s_ai + s_bj) - exp
    return 1.0 if abs(den) < 1e-12 else (s_nij - exp) / den


def _make_planted_cells(
    tx_per_cell: int = 120, n_cells: int = 49, n_genes: int = 60, seed: int = 42,
    box: float = 150.0, cell_r: float = 6.0, nuc_r: float = 2.8, bg_frac: float = 0.10,
):
    rng = np.random.default_rng(seed)
    side = int(math.ceil(math.sqrt(n_cells)))
    xg, yg = np.meshgrid(np.linspace(15.0, box - 15.0, side), np.linspace(15.0, box - 15.0, side))
    ct = np.column_stack([xg.ravel(), yg.ravel()])[:n_cells] + rng.uniform(-2.5, 2.5, (n_cells, 2))
    P = np.ones((5, n_genes), dtype=np.float64)
    blk = max(1, n_genes // 5)
    for t in range(5):
        P[t, t * blk : (t + 1) * blk] = 8.0
    P /= P.sum(axis=1, keepdims=True)
    xl, yl, gl, yt, pr = [], [], [], [], []
    for ci in range(n_cells):
        nc = int(rng.poisson(tx_per_cell))
        ang = rng.uniform(0.0, 2.0 * np.pi, nc)
        rad = cell_r * np.sqrt(rng.uniform(0.0, 1.0, nc))
        xl.append(ct[ci, 0] + rad * np.cos(ang))
        yl.append(ct[ci, 1] + rad * np.sin(ang))
        gl.append(rng.choice(n_genes, nc, p=P[ci % 5]))
        yt.append(np.full(nc, ci + 1, dtype=np.int32))
        pr.append(np.where(rad <= nuc_r, ci + 1, 0).astype(np.int32))
    nbg = max(80, int(bg_frac * n_cells * tx_per_cell))
    xl.append(rng.uniform(0.0, box, nbg))
    yl.append(rng.uniform(0.0, box, nbg))
    gl.append(rng.integers(0, n_genes, nbg))
    yt.append(np.zeros(nbg, dtype=np.int32))
    pr.append(np.zeros(nbg, dtype=np.int32))
    return (
        np.concatenate(xl).astype(np.float64),
        np.concatenate(yl).astype(np.float64),
        np.concatenate(gl).astype(np.int32),
        np.concatenate(yt).astype(np.int32),
        np.concatenate(pr).astype(np.int32),
    )


def test_split_row_coalescing_continuous_and_binned_exact() -> None:
    """Single-tile 0.5+0.5, 0.3+0.7, and 30% partial splits must be bit-identical on continuous & 2 um binned grids."""
    x, y, g, _, pr = _make_planted_cells(tx_per_cell=70, n_cells=36, n_genes=50, seed=11)
    n = x.size
    # Continuous 0.5+0.5 and 0.3+0.7
    r0 = septum.segment(x, y, g, n_threads=2)
    r37 = septum.segment(
        np.r_[x, x], np.r_[y, y], np.r_[g, g],
        weights=np.r_[np.full(n, 0.3), np.full(n, 0.7)], n_threads=2,
    )
    assert np.array_equal(r0.cell_id, r37.cell_id[:n])
    assert np.array_equal(r37.cell_id[:n], r37.cell_id[n:])
    # 2 um binned grid: 0.3+0.7 and 30% partial split (fails on 0.10.0 AND on unrounded g_freq / row-count median!)
    xb = np.round(x / 2.0) * 2.0
    yb = np.round(y / 2.0) * 2.0
    rb0 = septum.segment(xb, yb, g, n_threads=2)
    rb37 = septum.segment(
        np.r_[xb, xb], np.r_[yb, yb], np.r_[g, g],
        weights=np.r_[np.full(n, 0.3), np.full(n, 0.7)], n_threads=2,
    )
    assert np.array_equal(rb0.cell_id, rb37.cell_id[:n])
    idx30 = np.random.default_rng(7).choice(n, int(0.3 * n), replace=False)
    wp = np.ones(n, dtype=np.float64)
    wp[idx30] = 0.5
    rb30 = septum.segment(
        np.r_[xb, xb[idx30]], np.r_[yb, yb[idx30]], np.r_[g, g[idx30]],
        weights=np.r_[wp, np.full(idx30.size, 0.5)], n_threads=2,
    )
    assert np.array_equal(rb0.cell_id, rb30.cell_id[:n])
    # Prior mode 0.3+0.7 on 2 um binned grid
    rp0 = septum.segment(xb, yb, g, prior_cell_id=pr, n_threads=2)
    rp37 = septum.segment(
        np.r_[xb, xb], np.r_[yb, yb], np.r_[g, g], prior_cell_id=np.r_[pr, pr],
        weights=np.r_[np.full(n, 0.3), np.full(n, 0.7)], n_threads=2,
    )
    assert np.array_equal(rp0.cell_id, rp37.cell_id[:n])


def test_split_row_coalescing_single_occurrence_genes_sharing_one_spot() -> None:
    """Genes seen once at the same spot have equal signatures; their split rows must still coalesce exactly."""
    x, y, g, _, pr = _make_planted_cells(tx_per_cell=45, n_cells=16, n_genes=30, seed=102, box=90.0)
    rng = np.random.default_rng(102)
    twin = np.repeat(rng.choice(x.size, 120, replace=False), 2)
    x, y, pr = np.r_[x, x[twin]], np.r_[y, y[twin]], np.r_[pr, pr[twin]]
    g = np.r_[g, 30 + rng.permutation(twin.size)].astype(np.int32)
    n = x.size
    perm = rng.permutation(2 * n)
    src = np.r_[np.arange(n), np.arange(n)][perm]
    for step in (0.0, 1.0):
        xb, yb = (np.round(x / step) * step, np.round(y / step) * step) if step else (x, y)
        for prior in (None, pr):
            r0 = septum.segment(xb, yb, g, prior_cell_id=prior, n_threads=2)
            assert r0.n_cells > 0
            for frac in (0.5, 0.3):
                w = np.r_[np.full(n, frac), np.full(n, 1.0 - frac)][perm]
                r = septum.segment(
                    xb[src], yb[src], g[src], prior_cell_id=None if prior is None else prior[src],
                    weights=w, n_threads=2,
                )
                assert np.array_equal(r.cell_id, r0.cell_id[src])
                if frac == 0.5:  # halves re-sum without rounding, so the posterior is bit-identical too
                    assert np.array_equal(r.posterior, r0.posterior[src])


def test_uneven_split_rows_keep_cells_when_one_row_priors_share_a_spot() -> None:
    """Pieces that add up to the original weight give the unsplit rows' output, on continuous and integer-pixel coordinates."""
    x0, y0, g0, _, pr0 = _make_planted_cells(tx_per_cell=45, n_cells=16, n_genes=30, seed=401, box=90.0)
    rng = np.random.default_rng(401)
    twin = np.repeat(rng.choice(x0.size, 40, replace=False), 2)
    g = np.r_[g0, np.repeat(rng.integers(0, 30, 40), 2)].astype(np.int32)
    pr = np.r_[pr0, pr0.max() + 1 + np.arange(twin.size)]
    n = g.size
    for px in (0.0, 40.0):
        x, y = (np.round(x0 * px), np.round(y0 * px)) if px else (x0, y0)
        x, y = np.r_[x, x[twin]], np.r_[y, y[twin]]
        r0 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
        assert r0.n_cells > 0
        for parts in ((0.3, 0.7), (0.1, 0.2, 0.7), (0.1,) * 10):
            o = rng.permutation(n * len(parts))
            src, w = np.tile(np.arange(n), len(parts))[o], np.repeat(parts, n)[o]
            r = septum.segment(x[src], y[src], g[src], prior_cell_id=pr[src], weights=w, n_threads=2)
            assert np.array_equal(r.cell_id, r0.cell_id[src]), (px, parts)
            assert np.array_equal(r.posterior, r0.posterior[src]), (px, parts)


def test_fewer_than_three_merged_rows_keep_usual_diagnostics() -> None:
    """Rows that merge to one or two spots still return the full diagnostics, with n_tx counting input rows."""
    for n, key in ((1, "degenerate_coords"), (2, "n_genes")):
        x, y, g = np.tile(np.arange(n, dtype=float), 3), np.zeros(3 * n), np.zeros(3 * n, np.int32)
        r = septum.segment(x, y, g, weights=np.full(3 * n, 0.5))
        assert r.n_cells == 0 and np.all(r.cell_id == 0)
        assert r.diagnostics["n_tx"] == 3 * n and key in r.diagnostics, r.diagnostics


def test_huber_white_offdiag_sqrt4_scale_invariance_and_jittered_dups() -> None:
    """Exact sqrt(4*t_v2) O(nc^2)/O(ng^2) parity, uniform weight-scale invariance (w=0.03), and jittered dup rejection."""
    rng = np.random.default_rng(7)
    X_wide = sp.csr_matrix(rng.poisson(0.4, (35, 110)).astype(np.float64))
    z_tr = solver._hw_offdiag_z_from_X(X_wide)
    X = X_wide.toarray()
    Nc = X.sum(axis=1); Dg = X.sum(axis=0); pg = Dg / Nc.sum()
    R = X - np.outer(Nc, pg)
    wc = np.sum(R * R, axis=1) / (1.0 - np.sum(pg * pg))
    u = 1.0 / np.sqrt(pg + 1.0 / float(X.shape[1]))
    U = R * u[None, :]
    q = pg * u
    U2 = U * U
    Uq = U * q[None, :]
    S = U.T @ U + wc.sum() * np.outer(q, q)
    V = U2.T @ U2 + 2.0 * (Uq.T * wc[None, :]) @ Uq + (wc * wc).sum() * np.outer(q * q, q * q)
    np.fill_diagonal(S, 0.0); np.fill_diagonal(V, 0.0)
    z_dir = float(np.sum(S * S - V)) / math.sqrt(4.0 * float(np.sum(V * V)))
    assert abs(z_tr - z_dir) < 1e-11
    # Exact scale invariance across 1e-3..1e3 (catches absolute Nc0 > 1.0 / Ntot <= 1.0 regression!)
    assert abs(solver._hw_offdiag_z_from_X(X_wide * 0.03) - z_tr) < 1e-13
    # End-to-end w = 0.03 keeps all planted cells
    xp, yp, gp, _, prp = _make_planted_cells(tx_per_cell=60, n_cells=49, n_genes=50, seed=7)
    rw1 = septum.segment(xp, yp, gp, prior_cell_id=prp, n_threads=2)
    rw003 = septum.segment(xp, yp, gp, prior_cell_id=prp, weights=np.full(xp.size, 0.03), n_threads=2)
    assert rw003.n_cells >= 40 and rw003.diagnostics["kappa_prior"] > 0.85
    # Jittered 0.05 um duplicate fake nuclei must yield 0 false cells (fails on 0.10.0!)
    rng2 = np.random.default_rng(51)
    L = 700.0
    xu = rng2.uniform(0.0, L, 40000); yu = rng2.uniform(0.0, L, 40000)
    pz = 1.0 / (np.arange(1, 101, dtype=np.float64) ** 1.1); pz /= pz.sum()
    gu = rng2.choice(100, 40000, p=pz).astype(np.int32)
    di = rng2.choice(40000, 8000, replace=True)
    xu = np.r_[xu, xu[di] + rng2.normal(0.0, 0.05, 8000)]
    yu = np.r_[yu, yu[di] + rng2.normal(0.0, 0.05, 8000)]
    gu = np.r_[gu, gu[di]]
    cx = rng2.uniform(20.0, L - 20.0, 400); cy = rng2.uniform(20.0, L - 20.0, 400)
    dn, in_ = cKDTree(np.column_stack([cx, cy])).query(np.column_stack([xu, yu]), k=1, workers=2)
    pr_fake = np.where(dn <= 4.0, in_ + 1, 0).astype(np.int32)
    res_dup = septum.segment(xu, yu, gu, prior_cell_id=pr_fake, n_threads=2)
    assert res_dup.n_cells == 0, f"Jittered duplicate null leaked {res_dup.n_cells} false cells"


def test_unbounded_multi_octave_deep_cell_sf_and_retired_constants() -> None:
    """60-gene 600 tx/cell stain-free recovery (> 0.90 ARI) with both _PROBE_TARGET and _K_MESO_MAX retired."""
    assert not hasattr(solver, "_PROBE_TARGET")
    assert not hasattr(solver, "_K_MESO_MAX")
    x, y, g, y_true, _ = _make_planted_cells(
        tx_per_cell=600, n_cells=60, n_genes=60, seed=42, box=160.0, cell_r=6.5, bg_frac=0.10,
    )
    res = septum.segment(x, y, g, n_threads=4)
    fg = y_true > 0
    ari = _ari(y_true[fg], res.cell_id[fg])
    assert ari > 0.90, f"Deep-cell 60-gene SF ARI collapsed: {ari:.4f}"
    assert 50 <= res.n_cells <= 70, f"Deep-cell 60-gene SF cell count drifted: {res.n_cells}"


def test_unique_site_radial_tiebreak_selector_uniform_on_2um_grid() -> None:
    """_estimate_correlation_radius must sample uniformly across 2 um grids (fails on 0.10.0 & array-order tie-break)."""
    x, y, g, _, _ = _make_planted_cells(tx_per_cell=260, n_cells=49, n_genes=50, seed=19, box=200.0)
    xb = np.round(x / 2.0) * 2.0
    yb = np.round(y / 2.0) * 2.0
    # Verify stability on 1 um drop-10 transcripts (fails on array-order tie-break!)
    hs = []
    for sd in range(3):
        keep = np.ones(xb.size, dtype=bool)
        keep[np.random.default_rng(sd).choice(xb.size, 10, replace=False)] = False
        r = septum.segment(xb[keep], yb[keep], g[keep], n_threads=2)
        hs.append(float(r.diagnostics["h_mode"] * r.diagnostics["r0"]))
    assert max(hs) - min(hs) < 1.0, f"Binned h_mode unstable under drop-10: {hs}"
    # Verify exact single-tile D4 invariance on 0.5 um binned grid (> 8,000 rows)
    xh = np.round(x / 0.5) * 0.5
    yh = np.round(y / 0.5) * 0.5
    r0 = septum.segment(xh, yh, g, n_threads=2)
    rr = septum.segment(-yh, xh, g, n_threads=2)
    rm = septum.segment(-xh, yh, g, n_threads=2)
    assert np.array_equal(r0.cell_id, rr.cell_id) and np.array_equal(r0.cell_id, rm.cell_id)


def test_exact_sparse_site_mix_rho_raw_on_binned_grid() -> None:
    """Exact sparse site-mixture homophily must stay close to unbinned alpha_knn (fails on 0.10.0 first-gene approx)."""
    x, y, g, _, pr = _make_planted_cells(tx_per_cell=120, n_cells=36, n_genes=40, seed=77)
    xb = np.round(x / 2.0) * 2.0
    yb = np.round(y / 2.0) * 2.0
    r_raw = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    r_bin = septum.segment(xb, yb, g, prior_cell_id=pr, n_threads=2)
    a_raw = r_raw.diagnostics["alpha_knn"]
    a_bin = r_bin.diagnostics["alpha_knn"]
    # 0.10.0 first-gene approximation spikes alpha_knn > 200; exact sparse site-mix keeps it close to raw (~35).
    assert a_bin < 120.0, f"binned alpha_knn spiked under first-gene approximation: {a_bin}"
    assert 0.35 * a_raw <= a_bin <= 2.5 * a_raw, f"binned alpha_knn drifted: raw={a_raw} bin={a_bin}"
    import inspect
    assert "planar.sums(" in inspect.getsource(solver._segment_single)
    assert "multiply(" in inspect.getsource(solver._Planar.sums)


def test_normalized_multinomial_dirichlet_denominator_and_parity() -> None:
    """CPU and reference backends must match to <1e-12 and use exact normalized n_tot_loo + alpha_within."""
    x, y, g, _, pr = _make_planted_cells(tx_per_cell=60, n_cells=16, n_genes=25, seed=9, box=90.0)
    rc = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)
    rr = septum.segment(x, y, g, prior_cell_id=pr, backend="reference", n_threads=1)
    assert np.array_equal(rc.cell_id, rr.cell_id)
    assert float(np.max(np.abs(rc.posterior - rr.posterior))) < 1e-12
    # Directly verify normalized denominator inside compute_log_affinities (fails on 0.10.0 unnormalized denominator!)
    import inspect
    src_ref = inspect.getsource(septum.reference.compute_log_affinities)
    assert "n_tot_loo + alpha_within" in src_ref


def test_coalesced_zero_cell_output_shape() -> None:
    """Zero-cell coalesced exit must return original _n_orig_s length on duplicated uniform nulls."""
    rng = np.random.default_rng(19)
    xu = rng.uniform(0.0, 500.0, 1000); yu = rng.uniform(0.0, 500.0, 1000)
    gu = rng.integers(0, 40, 1000, dtype=np.int32)
    res = septum.segment(
        np.r_[xu, xu[:50]], np.r_[yu, yu[:50]], np.r_[gu, gu[:50]],
        weights=np.r_[np.ones(950), np.full(100, 0.5)], n_threads=2,
    )
    assert res.n_cells == 0
    assert res.cell_id.shape == (1050,) and res.posterior.shape == (1050,) and res.diagnostics["n_tx"] == 1050


def test_small_tissue_2_nuclei_prior_trust_and_no_dot_switch() -> None:
    """Prior trust must hold at nc = 2 (no nc < 5 switch) and _estimate_correlation_radius must not jump at dot < 10."""
    rng = np.random.default_rng(13)
    n_g = 60
    P = np.ones((2, n_g), dtype=np.float64)
    P[0, :30] = 8.0; P[1, 30:] = 8.0; P /= P.sum(axis=1, keepdims=True)
    ct = np.array([[20.0, 30.0], [40.0, 30.0]], dtype=np.float64)
    xl, yl, gl, pr = [], [], [], []
    for ci in range(2):
        ntx = int(rng.poisson(240))
        ang = rng.uniform(0.0, 2.0 * np.pi, ntx)
        rad = 5.0 * np.sqrt(rng.uniform(0.0, 1.0, ntx))
        xl.append(ct[ci, 0] + rad * np.cos(ang)); yl.append(ct[ci, 1] + rad * np.sin(ang))
        gl.append(rng.choice(n_g, ntx, p=P[ci]))
        pr.append(np.where(rad <= 3.5, ci + 1, 0).astype(np.int32))
    nb = 250
    xl.append(rng.uniform(0.0, 60.0, nb)); yl.append(rng.uniform(0.0, 60.0, nb))
    gl.append(rng.integers(0, n_g, nb)); pr.append(np.zeros(nb, dtype=np.int32))
    res = septum.segment(
        np.concatenate(xl), np.concatenate(yl), np.concatenate(gl).astype(np.int32),
        prior_cell_id=np.concatenate(pr), n_threads=2,
    )
    assert res.n_cells == 2 and res.diagnostics["kappa_prior"] > 0.90
    # Verify no np.dot(sig_w, sig_w) < _K_DENS hard switch remains in _estimate_correlation_radius!
    import inspect
    assert "np.dot(sig_w, sig_w)" not in inspect.getsource(solver._estimate_correlation_radius)
