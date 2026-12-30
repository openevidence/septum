"""Regression, parity, symmetry, and adversarial null tests for SEPTUM v0.21.0:
  1. Two-phase nuclear-gene whole-cell scale & contrast weighting (stain-free)
  2. L=40 (> zside=32) multi-z-brick two_phases CPU == reference.py exact parity & 1t == 8t
  3. Multi-width _apart() deep hollow-cell recovery (0 on v0.20.0 -> recovered on v0.21.0)
  4. Satellite of lower density kept + 0/200 fake nuclei on 40 um noise box
  5. B2_bridge_rms packed multi-foci guided reach rescue (fails on v0.20.0)
  6. 40 um smoothed separated-tissue null (0 false cells SF & FP)."""
from __future__ import annotations

import math
import numpy as np
import septum
from septum import _core as K, reference as R, solver as sv
from conftest import adjusted_rand_score


def test_v0210_two_phases_nuclear_gene_whole_cell_rescue():
    """Two-phase nuclear-core + broad flat cytoplasmic disc must recover exact 36 whole cells (fails on v0.20.0)."""
    rng = np.random.default_rng(2101)
    xs, ys, gs, truth = [], [], [], []
    cid = 1
    for i in range(6):
        for j in range(6):
            cx, cy = (i + 0.5) * 14.0, (j + 0.5) * 14.0
            pn = rng.normal(0.0, 1.8, (150, 2))
            ang = rng.uniform(0.0, 2.0 * math.pi, 600)
            rad = np.sqrt(rng.uniform(0.0, 7.2 ** 2, 600))
            pc = np.column_stack([rad * np.cos(ang), rad * np.sin(ang)])
            pts = np.vstack([pn, pc])
            xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1])
            gs.append(np.concatenate([rng.integers(0, 20, 150, np.int32), rng.integers(20, 60, 600, np.int32)]))
            truth.append(np.full(750, cid, np.int64))
            cid += 1
    x, y, g, tr = map(np.concatenate, (xs, ys, gs, truth))
    res = septum.segment(x, y, g, n_threads=4)
    ari = adjusted_rand_score(tr, res.cell_id)
    assert res.diagnostics.get("phases", {}).get("spread", 0.0) > 0.5
    assert res.n_cells == 36, f"expected exact 36 whole cells, got {res.n_cells}"
    assert ari >= 0.95, f"expected whole-cell ARI >= 0.95, got {ari:.4f} (n_cells={res.n_cells})"


def test_v0210_two_phases_3d_zbrick_multiband_reference_parity():
    """L=40 (> zside=32 multi-brick seam) two_phases must match reference.py bit-for-bit (0.0 diff) and 1t == 8t."""
    rng = np.random.default_rng(444)
    n, L, G, H = 600, 40, 12, 6
    X = rng.uniform(2.0, 22.0, n).astype(np.float32)
    Y = rng.uniform(2.0, 22.0, n).astype(np.float32)
    Zl = rng.integers(0, L, n, np.int32)
    half = rng.integers(0, 2, n, np.uint8)
    Wq = np.empty(0, np.int64)
    gene = rng.integers(0, G, n, np.int32)
    hill = rng.integers(0, H, n, np.int32)
    side = 4.0
    nx = int(24.0 / side) + 1
    ny = nx
    start, order = K.cell_sort(X, Y, side, nx, ny)
    X, Y, Zl, half, gene, hill = X[order], Y[order], Zl[order], half[order], gene[order], hill[order]
    k = sv._kernel(1.5)
    kz = sv._kernel(1.2)
    r1 = K.two_phases(X, Y, Zl, half, Wq, gene, hill, start, side, nx, ny, 1.0, 26, 26, L, k, kz, G, H, 50.0, 1.0, 1e-3, 100, 16, 1)
    r8 = K.two_phases(X, Y, Zl, half, Wq, gene, hill, start, side, nx, ny, 1.0, 26, 26, L, k, kz, G, H, 50.0, 1.0, 1e-3, 100, 16, 8)
    rr = R.two_phases(X, Y, Zl, half, Wq, gene, hill, start, side, nx, ny, 1.0, 26, 26, L, k, kz, G, H, 50.0, 1.0, 1e-3, 100, 16, 1)
    assert np.array_equal(r1[0], r8[0]) and r1[1:] == r8[1:]
    assert np.array_equal(r1[0], rr[0]) and r1[1:] == rr[1:]


def test_v0210_deep_hollow_cells_multiwidth_apart_recovery():
    """Deep hollow ring cells (10,000 tx/cell) must recover nonzero cells under multi-width _apart() (0 on v0.20.0)."""
    rng = np.random.default_rng(777)
    xs, ys, gs = [], [], []
    for i in range(6):
        for j in range(6):
            ang = rng.uniform(0.0, 2.0 * math.pi, 10_000)
            rad = rng.uniform(4.0, 7.0, 10_000)
            xs.append((i + 0.5) * 20.0 + rad * np.cos(ang))
            ys.append((j + 0.5) * 20.0 + rad * np.sin(ang))
            gs.append(rng.integers(0, 100, 10_000, np.int32))
    res = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), n_threads=4)
    assert res.n_cells >= 36, f"expected deep hollow cells recovered, got {res.n_cells}"


def test_v0210_patch_vote_satellite_rescue_and_fake_noise_box_safety():
    """A separate satellite of lower density is kept (fails on v0.20.0), and none of 200 fake nuclei on noise.

    The cells have genes that lean to the nucleus or away from it, as in every tissue: since 0.27.0 that is what tells true nuclei."""
    kept = []

    def genes(rng, inside):
        """60 of 120 genes prevail in the nucleus, two to one."""
        return (rng.integers(0, 60, inside.size) + 60 * (rng.random(inside.size) > np.where(inside, 2 / 3, 1 / 3))).astype(np.int32)

    for seed in range(881, 889):
        # Whether a patch this thin counts as tissue depends a little on where the pixels fall, so eight draws are asked.
        rng = np.random.default_rng(seed)
        xs, ys, gs, prs = [], [], [], []
        cid = 1
        for i in range(26):
            for j in range(26):
                cx, cy = (i + 0.5) * 12.0 + rng.uniform(-1.5, 1.5), (j + 0.5) * 12.0 + rng.uniform(-1.5, 1.5)
                pts = rng.normal(0.0, 2.3, (250, 2)); inside = np.hypot(pts[:, 0], pts[:, 1]) <= 2.0
                xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1]); gs.append(genes(rng, inside))
                prs.append(np.where(inside, cid, 0).astype(np.int64)); cid += 1
        for i in range(14):
            for j in range(7):
                cx, cy = 400.0 + (i + 0.5) * 8.2, 100.0 + (j + 0.5) * 9.5
                pts = rng.normal(0.0, 2.2, (40, 2)); inside = np.hypot(pts[:, 0], pts[:, 1]) <= 2.0
                xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1]); gs.append(genes(rng, inside))
                prs.append(np.where(inside, cid, 0).astype(np.int64)); cid += 1
        n_c = sum(a.size for a in xs); n_amb = n_c // 20
        xs.append(rng.uniform(0, 520, n_amb)); ys.append(rng.uniform(0, 320, n_amb))
        gs.append(rng.integers(0, 120, n_amb, np.int32)); prs.append(np.zeros(n_amb, np.int64))
        res = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), prior_cell_id=np.concatenate(prs), n_threads=4)
        kept.append(res.diagnostics.get("nuclei_kept", 0.0))
    assert sum(k >= 0.95 for k in kept) >= 5, f"expected the satellite in most draws, got {kept}"  # v0.20.0: 1 of 8

    # Adversarial 40 um separated uniform noise box painted with 200 fake nuclei -> exact 0 fake nuclei admitted!
    rng_n = np.random.default_rng(971)
    xn, yn, gn, pn = [], [], [], []
    cid_n = 1
    for i in range(14):
        for j in range(14):
            cx, cy = (i + 0.5) * 14.0, (j + 0.5) * 14.0
            pts = rng_n.normal(0.0, 2.5, (200, 2))
            xn.append(cx + pts[:, 0]); yn.append(cy + pts[:, 1]); gn.append(rng_n.integers(0, 100, 200, np.int32))
            pn.append(np.where(np.hypot(pts[:, 0], pts[:, 1]) <= 2.2, cid_n, 0).astype(np.int64)); cid_n += 1
    bx = rng_n.uniform(240.0, 440.0, 39_200); by = rng_n.uniform(0.0, 200.0, 39_200)
    bg = rng_n.integers(0, 100, 39_200, np.int32); bp = np.zeros(39_200, np.int64)
    for _ in range(200):
        fx, fy = rng_n.uniform(245.0, 435.0), rng_n.uniform(5.0, 195.0)
        m = (bx - fx) ** 2 + (by - fy) ** 2 <= 2.2 ** 2
        bp[m & (bp == 0)] = cid_n; cid_n += 1
    res_n = septum.segment(
        np.concatenate(xn + [bx]), np.concatenate(yn + [by]), np.concatenate(gn + [bg]),
        prior_cell_id=np.concatenate(pn + [bp]), n_threads=4,
    )
    box_cid = res_n.cell_id[-39_200:]
    assert int((box_cid > 0).sum()) == 0, f"fake nuclei leaked into uniform noise box: {(box_cid > 0).sum()} tx"


def test_v0210_nuclear_bridge_packed_multifoci_rescue():
    """B2_bridge_rms must rescue cytoplasmic reach on packed large multi-foci cells (fails on v0.20.0)."""
    rng = np.random.default_rng(712)
    xs, ys, gs, tr, pr = [], [], [], [], []
    cid = 1
    for i in range(12):
        for j in range(12):
            cx, cy = (i + 0.5) * 19.0 + rng.uniform(-1.0, 1.0), (j + 0.5) * 19.0 + rng.uniform(-1.0, 1.0)
            pn = rng.normal(0.0, 1.8, (100, 2))
            xs.append(cx + pn[:, 0]); ys.append(cy + pn[:, 1]); gs.append(rng.integers(0, 80, 100, np.int32))
            tr.append(np.full(100, cid, np.int64)); pr.append(np.full(100, cid, np.int64))
            for k_f in range(5):
                ang = 2.0 * math.pi * k_f / 5.0 + rng.uniform(-0.2, 0.2)
                fx, fy = cx + 6.5 * math.cos(ang), cy + 6.5 * math.sin(ang)
                pf = rng.normal(0.0, 0.9, (50, 2))
                xs.append(fx + pf[:, 0]); ys.append(fy + pf[:, 1]); gs.append(rng.integers(0, 80, 50, np.int32))
                tr.append(np.full(50, cid, np.int64)); pr.append(np.zeros(50, np.int64))
            cid += 1
    x, y, g, tr_a, pr_a = map(np.concatenate, (xs, ys, gs, tr, pr))
    res = septum.segment(x, y, g, prior_cell_id=pr_a, n_threads=4)
    ari = adjusted_rand_score(tr_a, res.cell_id)
    assert ari >= 0.88, f"expected packed multi-foci ARI >= 0.88 via B2_bridge_rms, got {ari:.4f}"


def test_v0210_40um_smoothed_separated_tissue_null_zero_cells():
    """40 um Gaussian-blurred separated tissue must return exact 0 cells (both SF and fake-prior)."""
    rng = np.random.default_rng(2107)
    xs, ys, gs, pr = [], [], [], []
    cid = 1
    for i in range(12):
        for j in range(12):
            pts = rng.normal(0.0, 3.0, (200, 2))
            xs.append(i * 22.0 + pts[:, 0]); ys.append(j * 22.0 + pts[:, 1])
            gs.append(rng.integers(0, 100, 200, np.int32))
            pr.append(np.where(np.hypot(pts[:, 0], pts[:, 1]) <= 2.0, cid, 0).astype(np.int64)); cid += 1
    x = np.concatenate(xs) + rng.normal(0.0, 40.0, 28_800)
    y = np.concatenate(ys) + rng.normal(0.0, 40.0, 28_800)
    g = np.concatenate(gs); pr_a = np.concatenate(pr)
    assert septum.segment(x, y, g, n_threads=4).n_cells == 0
    assert septum.segment(x, y, g, prior_cell_id=pr_a, n_threads=4).n_cells == 0


def test_v0210_two_phases_3d_multitile_seam_parity():
    """Multi-tile 3D (L=40, h=w=26, tile=16 vs tile=64 vs reference.py) must match bit-for-bit across halo seams."""
    rng = np.random.default_rng(909)
    L, G, H_h = 40, 8, 2
    X = np.concatenate([rng.uniform(4.0, 12.0, 1200), rng.uniform(4.0, 12.0, 1200), rng.uniform(0.5, 25.5, 2400)]).astype(np.float32)
    Y = np.concatenate([rng.uniform(15.0, 15.99, 1200), rng.uniform(24.0, 24.99, 1200), rng.uniform(0.5, 25.5, 2400)]).astype(np.float32)
    Zl = rng.integers(0, L, X.size, np.int32)
    half = rng.integers(0, 2, X.size, np.uint8)
    gene = np.concatenate([rng.integers(0, 4, 1200, np.int32), rng.integers(0, 4, 1200, np.int32), rng.integers(4, 8, 2400, np.int32)])
    hill = np.zeros(X.size, np.int32)
    side = 4.0; nx = ny = int(26.0 / side) + 1
    st, order = K.cell_sort(X, Y, side, nx, ny)
    X, Y, Zl, half, gene, hill = X[order], Y[order], Zl[order], half[order], gene[order], hill[order]
    k, kz = sv._kernel(1.5), sv._kernel(1.2)
    r16 = K.two_phases(X, Y, Zl, half, np.empty(0, np.int64), gene, hill, st, side, nx, ny, 1.0, 26, 26, L, k, kz, G, H_h, 50.0, 1.0, 1e-3, 100, 16, 4)
    r64 = K.two_phases(X, Y, Zl, half, np.empty(0, np.int64), gene, hill, st, side, nx, ny, 1.0, 26, 26, L, k, kz, G, H_h, 50.0, 1.0, 1e-3, 100, 64, 4)
    rref = R.two_phases(X, Y, Zl, half, np.empty(0, np.int64), gene, hill, st, side, nx, ny, 1.0, 26, 26, L, k, kz, G, H_h, 50.0, 1.0, 1e-3, 100, 16, 1)
    assert np.array_equal(r16[0], r64[0]) and r16[1:] == r64[1:]
    assert np.array_equal(r16[0], rref[0]) and r16[1:] == rref[1:]


def test_v0210_nuclear_bridge_invalid_args_raises():
    """Mismatched array lengths or threads < 1 in nuclear_bridge_half must raise ValueError cleanly (zero OOB)."""
    import pytest
    with pytest.raises(ValueError):
        K.nuclear_bridge_half(np.arange(10, dtype=float), np.arange(2, dtype=float), np.empty(0, dtype=float), np.ones(10, dtype=float), 1)
    with pytest.raises(ValueError):
        K.nuclear_bridge_half(np.arange(4, dtype=float), np.arange(4, dtype=float), np.empty(0, dtype=float), np.ones(2, dtype=float), 1)
    with pytest.raises(ValueError):
        K.nuclear_bridge_half(np.arange(4, dtype=float), np.arange(4, dtype=float), np.ones(3, dtype=float), np.ones(4, dtype=float), 1)
    with pytest.raises(ValueError):
        K.nuclear_bridge_half(np.arange(4, dtype=float), np.arange(4, dtype=float), np.empty(0, dtype=float), np.ones(4, dtype=float), 0)


def test_v0210_two_phases_invalid_kernel_and_most_raises():
    """Empty kernels or most < 1 in two_phases must raise ValueError cleanly (zero null dereference)."""
    import pytest
    X = np.array([1.0, 2.0], np.float32); Y = np.array([1.0, 2.0], np.float32)
    Zl = np.zeros(2, np.int32); half = np.array([0, 1], np.uint8)
    Wq = np.empty(0, np.int64); gene = np.array([0, 1], np.int32); hill = np.zeros(2, np.int32)
    st, _ = K.cell_sort(X, Y, 4.0, 2, 2)
    k_ok = sv._kernel(1.0)
    with pytest.raises(ValueError):
        K.two_phases(X, Y, Zl, half, Wq, gene, hill, st, 4.0, 2, 2, 1.0, 4, 4, 1, np.empty(0, np.float64), k_ok, 2, 1, 50.0, 1.0, 1e-3, 10, 16, 1)
    with pytest.raises(ValueError):
        K.two_phases(X, Y, Zl, half, Wq, gene, hill, st, 4.0, 2, 2, 1.0, 4, 4, 1, k_ok, np.empty(0, np.float64), 2, 1, 50.0, 1.0, 1e-3, 10, 16, 1)
    with pytest.raises(ValueError):
        K.two_phases(X, Y, Zl, half, Wq, gene, hill, st, 4.0, 2, 2, 1.0, 4, 4, 1, k_ok, k_ok, 2, 1, 50.0, 1.0, 1e-3, 0, 16, 1)


def test_v0210_two_phases_high_weight_no_int64_overflow():
    """Clustered max-weight (Wq = 1<<24) molecules in two_phases must never trigger signed int64 overflow (2D & 3D)."""
    rng = np.random.default_rng(2109)
    n0, n1 = 5000, 15000
    X = np.concatenate([np.full(n0, 10.0), rng.uniform(1.0, 20.0, n1)]).astype(np.float32)
    Y = np.concatenate([np.full(n0, 10.0), rng.uniform(1.0, 20.0, n1)]).astype(np.float32)
    half = rng.integers(0, 2, n0 + n1, np.uint8)
    Wq = np.full(n0 + n1, 1 << 24, np.int64)
    gene = np.concatenate([np.zeros(n0, np.int32), np.ones(n1, np.int32)])
    hill = np.zeros(n0 + n1, np.int32)
    st, order = K.cell_sort(X, Y, 4.0, 6, 6)
    X, Y, half, Wq, gene, hill = X[order], Y[order], half[order], Wq[order], gene[order], hill[order]
    k = sv._kernel(1.5)
    r2d = K.two_phases(X, Y, np.zeros(X.size, np.int32), half, Wq, gene, hill, st, 4.0, 6, 6, 1.0, 22, 22, 1, k, np.ones(1, np.float64), 2, 1, 50.0, 1.0, 1e-3, 10, 16, 2)
    assert np.all(np.isfinite(r2d[0])) and all(math.isfinite(float(v)) for v in r2d[2:])
    Zl3 = np.concatenate([np.full(n0, 2, np.int32), rng.integers(0, 5, n1, np.int32)])[order]
    r3d = K.two_phases(X, Y, Zl3, half, Wq, gene, hill, st, 4.0, 6, 6, 1.0, 22, 22, 5, k, sv._kernel(1.0), 2, 1, 50.0, 1.0, 1e-3, 10, 16, 2)
    assert np.all(np.isfinite(r3d[0])) and all(math.isfinite(float(v)) for v in r3d[2:])


def test_v0210_sparse_2d_patch_vote_satellite_cpu_eq_ref():
    """Sparse 2D diagonal slide (n_sites >> 4 * f.n forcing volume_sample) must run P2_patch_logK identically to reference.py."""
    import importlib.util
    rng = np.random.default_rng(882)
    xs, ys, gs, prs = [], [], [], []
    cid = 1
    for i in range(12):
        for j in range(12):
            cx, cy = (i + 0.5) * 12.0, (j + 0.5) * 12.0
            pts = rng.normal(0.0, 2.2, (240, 2))
            xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1]); gs.append(rng.integers(0, 120, 240, np.int32))
            prs.append(np.where(np.hypot(pts[:, 0], pts[:, 1]) <= 2.0, cid, 0).astype(np.int64)); cid += 1
    for k_d in range(1, 25):
        bx = by = 140.0 + k_d * 110.0
        for dx in (0.0, 11.0, 22.0):
            for dy in (0.0, 11.0, 22.0):
                pts = rng.normal(0.0, 2.2, (160, 2))
                xs.append(bx + dx + pts[:, 0]); ys.append(by + dy + pts[:, 1]); gs.append(rng.integers(0, 120, 160, np.int32))
                prs.append(np.where(np.hypot(pts[:, 0], pts[:, 1]) <= 2.0, cid, 0).astype(np.int64)); cid += 1
    for i in range(9):
        for j in range(6):
            cx, cy = 2900.0 + (i + 0.5) * 8.2, 2900.0 + (j + 0.5) * 8.5
            pts = rng.normal(0.0, 2.2, (36, 2))
            xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1]); gs.append(rng.integers(0, 120, 36, np.int32))
            prs.append(np.where(np.hypot(pts[:, 0], pts[:, 1]) <= 2.0, cid, 0).astype(np.int64)); cid += 1
    x, y, g, p = map(np.concatenate, (xs, ys, gs, prs))
    r_cpu = septum.segment(x, y, g, prior_cell_id=p, backend="cpu", n_threads=4)
    # R1 (02717d3a) bypassed P2_patch_logK under volume_sample (0.7391); R2 rescues to 0.8696 matching dense 2D!
    assert r_cpu.diagnostics.get("nuclei_kept", 0.0) >= 0.79, f"sparse 2D P2_patch_logK bypassed: {r_cpu.diagnostics.get('nuclei_kept')}"
    if importlib.util.find_spec("scipy") is not None:
        # Also verify exact bit-parity against dense reference.py on a fast compact sparse-2D case (n_sites > 4 * f.n)!
        rng2 = np.random.default_rng(883)
        x2, y2, g2, p2 = [], [], [], []
        c2 = 1
        for bx, by, n_m in [(0.0, 0.0, 120), (100.0, 100.0, 120), (200.0, 200.0, 120), (300.0, 300.0, 120), (400.0, 400.0, 120), (500.0, 500.0, 120), (600.0, 600.0, 36)]:
            for ii in range(3):
                for jj in range(3):
                    pts = rng2.normal(0.0, 2.0, (n_m, 2))
                    x2.append(bx + ii * 10.0 + pts[:, 0]); y2.append(by + jj * 10.0 + pts[:, 1])
                    g2.append(rng2.integers(0, 60, n_m, np.int32))
                    p2.append(np.where(np.hypot(pts[:, 0], pts[:, 1]) <= 1.8, c2, 0).astype(np.int64)); c2 += 1
        xa, ya, ga, pa = map(np.concatenate, (x2, y2, g2, p2))
        rc2 = septum.segment(xa, ya, ga, prior_cell_id=pa, backend="cpu", n_threads=4)
        rr2 = septum.segment(xa, ya, ga, prior_cell_id=pa, backend="reference", n_threads=1)
        assert np.array_equal(rc2.cell_id, rr2.cell_id), "sparse 2D P2_patch_logK diverged from reference.py"
        assert np.allclose(rc2.posterior, rr2.posterior, atol=1e-6)
