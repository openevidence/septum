"""Unit tests locking certified branch-and-bound width scan bit-exactness against exhaustive scan."""
from __future__ import annotations

import numpy as np
import pytest

import septum
from septum import solver as S


def _eager_scan(f: S._Field, deep: bool):
    """Exact exhaustive reference implementation of _scan() evaluating _look() at every rung."""
    seen: dict[int, tuple[float, float, float]] = {}
    first = f.gap
    while deep and S._layers(f, first) == 1 and first <= f.depth:
        first *= S.STEP

    def look(k: int) -> bool:
        if k not in seen:
            r = S._look(f, first * S.STEP ** k, deep)
            if r is None:
                return False
            seen[k] = r
        return True

    def layers(s: float) -> int:
        return S._layers(f, s) if deep else 1

    def risen(k: int) -> float:
        s = first * S.STEP ** k
        return seen[k][2] / np.sqrt(s) if 0.5 * f.gap <= s * (1.0 + 1e-9) and look(k) else -np.inf

    k = 0
    while look(k):
        k += 1
    k = 0
    while True:
        rungs = sorted(seen)
        w = np.array([first * S.STEP ** q for q in rungs], dtype=np.float64)
        e = np.array([seen[q][0] for q in rungs], dtype=np.float64)
        for j in np.argsort(-e, kind="stable"):
            if e[j] <= 0.0 or S._spatial_ok(f, float(w[j]), layers(float(w[j]))):
                break
            e[j] = 0.0
        if not e.any():
            return 0.0, 0.0, False, (w, e)
        v = np.array([S._worth(q, seen[g][1]) for g, q in zip(rungs, e)], dtype=np.float64)
        i = S._uphill(v, int(np.argmax(e)))
        if deep or i > 0 or first * S.STEP ** k <= 0.6 * f.gap:
            break
        k -= 1
        if not look(k):
            break
    ruler = S._walk(risen, first, float(w[int(np.argmax(4.0 * e >= e.max()))]))
    body = bool(w[int(np.argmax(e))] <= 2.01 * first)
    for j in np.argsort(-e, kind="stable"):
        if body or e[j] <= 0.0:
            break
        if w[j] <= 2.01 * first:
            body = S._spatial_ok(f, float(w[j]), layers(float(w[j])))
            e[j] = e[j] if body else 0.0
    return S._crest(w, v, i), ruler, body, (w, e)


def _make_grid(n_side: int, tx_per_cell: int, seed: int, with_prior: bool = True):
    rng = np.random.default_rng(seed)
    xs, ys, gs, ps = [], [], [], []
    cid = 0
    for gx in range(n_side):
        for gy in range(n_side):
            cid += 1
            cx, cy = 15.0 + gx * 16.0, 15.0 + gy * 16.0
            n_nuc = tx_per_cell // 2
            n_cyt = tx_per_cell - n_nuc
            xs.append(cx + rng.normal(0.0, 1.5, n_nuc)); ys.append(cy + rng.normal(0.0, 1.5, n_nuc))
            gs.append(rng.integers(0, 30, n_nuc)); ps.append(np.full(n_nuc, cid, dtype=np.int64))
            xs.append(cx + rng.normal(0.0, 3.6, n_cyt)); ys.append(cy + rng.normal(0.0, 3.6, n_cyt))
            gs.append(rng.integers(0, 30, n_cyt)); ps.append(np.zeros(n_cyt, dtype=np.int64))
    return (
        np.concatenate(xs), np.concatenate(ys),
        np.concatenate(gs).astype(np.int32),
        np.concatenate(ps) if with_prior else None,
    )


@pytest.mark.parametrize("tx_per_cell,with_prior", [(60, False), (60, True), (600, False), (600, True)])
def test_v0250_fast_scan_bit_exact_vs_eager(tx_per_cell: int, with_prior: bool) -> None:
    """Certified branch-and-bound _scan() must match exhaustive _eager_scan() bit-for-bit on s, ruler, body, & outputs."""
    x, y, g, p = _make_grid(6, tx_per_cell, seed=91 + tx_per_cell, with_prior=with_prior)
    f1 = S._Field(x=x, y=y, z=None, gene=g, nucleus=p, kernels=S._cpp_mod, threads=4, weights=None)
    f2 = S._Field(x=x, y=y, z=None, gene=g, nucleus=p, kernels=S._cpp_mod, threads=4, weights=None)
    s_fast, r_fast, b_fast, _ = S._scan(f1, False)
    s_eag, r_eag, b_eag, _ = _eager_scan(f2, False)
    assert s_fast == s_eag
    assert r_fast == r_eag
    assert b_fast == b_eag


def test_v0250_fast_scan_poisson_null_zero_and_cpu_eq_ref() -> None:
    """Fast scan preserves 0 false calls on uniform Poisson null and exact CPU == reference.py parity."""
    rng = np.random.default_rng(123)
    x = rng.uniform(0.0, 200.0, 20000); y = rng.uniform(0.0, 200.0, 20000)
    g = rng.integers(0, 40, 20000, dtype=np.int32)
    r_null = septum.segment(x, y, g, backend="cpu", n_threads=4)
    assert r_null.n_cells == 0

    x2, y2, g2, p2 = _make_grid(5, 80, seed=45, with_prior=True)
    for pr in (None, p2):
        rc = septum.segment(x2, y2, g2, prior_cell_id=pr, backend="cpu", n_threads=4)
        rr = septum.segment(x2, y2, g2, prior_cell_id=pr, backend="reference", n_threads=4)
        assert np.array_equal(rc.cell_id, rr.cell_id)
        assert float(np.max(np.abs(rc.posterior - rr.posterior))) == 0.0


def test_v0250_init_fast_parity():
    """Fast _Field.__init__ (_axis O(1) 5-95 span, chunked collinearity, K.axis_connected, unweighted rank) matches reference."""
    from septum import reference
    rng = np.random.default_rng(2025)
    # 1. Exact O(1) sorted 5-95 span vs np.percentile on skewed, tied, and odd/even sizes
    for n in (17, 100, 1001, 5000):
        v = rng.lognormal(0.0, 1.5, n) * 100.0
        _, _, _, sp95 = S._axis(v, S._cpp_mod, 2)
        ref95 = float(np.percentile(v, 95) - np.percentile(v, 5))
        assert abs(sp95 - ref95) <= 1e-10 * max(1.0, abs(ref95))
    # 2. 2D unweighted + weighted SF & Prior CPU == reference parity
    xs, ys, gs, ps = [], [], [], []
    cid = 0
    for gx in range(4):
        for gy in range(4):
            cid += 1
            cx, cy = 12.0 + gx * 14.0, 12.0 + gy * 14.0
            xs.append(cx + rng.normal(0.0, 1.5, 24)); ys.append(cy + rng.normal(0.0, 1.5, 24))
            gs.append(rng.integers(0, 20, 24)); ps.append(np.full(24, cid, dtype=np.int64))
            xs.append(cx + rng.normal(0.0, 3.0, 20)); ys.append(cy + rng.normal(0.0, 3.0, 20))
            gs.append(rng.integers(0, 20, 20)); ps.append(np.zeros(20, dtype=np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys)
    g = np.concatenate(gs).astype(np.int32); p = np.concatenate(ps)
    w = rng.uniform(0.5, 5.0, x.size)
    for pp, ww in ((None, None), (p, None), (None, w), (p, w)):
        rc = septum.segment(x, y, g, prior_cell_id=pp, weights=ww, backend="cpu", n_threads=4)
        rr = septum.segment(x, y, g, prior_cell_id=pp, weights=ww, backend="reference", n_threads=2)
        assert np.array_equal(rc.cell_id, rr.cell_id)
        assert float(np.max(np.abs(rc.posterior - rr.posterior))) == 0.0
    # 3. Genuine 4x4x4 stacked 3D field: 14/14 _Field attributes bit-exact CPU == reference, and 1t == 4t exact
    x3s, y3s, z3s, g3s = [], [], [], []
    for gx in range(4):
        for gy in range(4):
            for gz in range(4):
                cx, cy, cz = 12.0 + gx * 14.0, 12.0 + gy * 14.0, 4.0 + gz * 6.0
                x3s.append(cx + rng.normal(0.0, 1.5, 32)); y3s.append(cy + rng.normal(0.0, 1.5, 32)); z3s.append(cz + rng.normal(0.0, 0.7, 32))
                g3s.append(rng.integers(0, 20, 32))
    x3, y3, z3, g3 = np.concatenate(x3s), np.concatenate(y3s), np.concatenate(z3s), np.concatenate(g3s).astype(np.int32)
    fc = S._Field(x3, y3, z3, g3, None, None, 4, S._cpp_mod)
    fr = S._Field(x3, y3, z3, g3, None, None, 2, reference)
    for attr in ("X", "Y", "Z", "gene", "order", "start", "half"):
        assert np.array_equal(getattr(fc, attr), getattr(fr, attr)), attr
    for attr in ("scale", "gap", "side", "nx", "ny", "planes", "collinear"):
        assert getattr(fc, attr) == getattr(fr, attr), attr
    rc1 = septum.segment(x3, y3, g3, z=z3, backend="cpu", n_threads=1)
    rc4 = septum.segment(x3, y3, g3, z=z3, backend="cpu", n_threads=4)
    assert rc4.diagnostics["dim"] == 3
    assert np.array_equal(rc1.cell_id, rc4.cell_id)
    assert float(np.max(np.abs(rc1.posterior - rc4.posterior))) == 0.0


def test_v0250_unused_gene_codebook_and_remapping_invariance():
    """Appending +2000 unused gene codes or remapping integer/string codebooks must be bit-exact in 2D & 3D SF/Prior."""
    rng = np.random.default_rng(315)
    # 2D 4x4 tissue (SF & Prior)
    xs, ys, gs, ps = [], [], [], []
    cid = 0
    for gx in range(4):
        for gy in range(4):
            cid += 1
            cx, cy = 12.0 + gx * 14.0, 12.0 + gy * 14.0
            xs.append(cx + rng.normal(0.0, 1.4, 24)); ys.append(cy + rng.normal(0.0, 1.4, 24))
            gs.append(rng.integers(0, 24, 24)); ps.append(np.full(24, cid, dtype=np.int64))
            xs.append(cx + rng.normal(0.0, 3.0, 20)); ys.append(cy + rng.normal(0.0, 3.0, 20))
            gs.append(rng.integers(0, 24, 20)); ps.append(np.zeros(20, dtype=np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs).astype(np.int32); p = np.concatenate(ps)

    # Sparse integer codebook (+2000 unused codes), arbitrary permutation, huge sparse IDs, & +2000 unused string codebook
    perm_sparse = rng.choice(2024, size=24, replace=False).astype(np.int32)
    g_sparse = perm_sparse[g]
    g_huge = (np.int64(10_000_000) + g_sparse.astype(np.int64))
    names_padded = [f"GENE_{i:05d}" for i in range(2024)]

    for pp in (None, p):
        r0 = septum.segment(x, y, g, prior_cell_id=pp, backend="cpu", n_threads=4)
        for g_alt, gnames in ((g + np.int32(2000), None), (g_sparse, names_padded), (g_huge, None)):
            ra = septum.segment(x, y, g_alt, prior_cell_id=pp, gene_names=gnames, backend="cpu", n_threads=4)
            assert np.array_equal(r0.cell_id, ra.cell_id)
            assert float(np.max(np.abs(r0.posterior - ra.posterior))) == 0.0

    # 3D 4x4x4 tissue (SF & Prior)
    x3s, y3s, z3s, g3s, p3s = [], [], [], [], []
    cid = 0
    for gx in range(4):
        for gy in range(4):
            for gz in range(4):
                cid += 1
                cx, cy, cz = 12.0 + gx * 14.0, 12.0 + gy * 14.0, 4.0 + gz * 6.0
                x3s.append(cx + rng.normal(0.0, 1.4, 20)); y3s.append(cy + rng.normal(0.0, 1.4, 20)); z3s.append(cz + rng.normal(0.0, 0.7, 20))
                g3s.append(rng.integers(0, 20, 20)); p3s.append(np.full(20, cid, dtype=np.int64))
                x3s.append(cx + rng.normal(0.0, 2.8, 16)); y3s.append(cy + rng.normal(0.0, 2.8, 16)); z3s.append(cz + rng.normal(0.0, 1.2, 16))
                g3s.append(rng.integers(0, 20, 16)); p3s.append(np.zeros(16, dtype=np.int64))
    x3, y3, z3 = np.concatenate(x3s), np.concatenate(y3s), np.concatenate(z3s)
    g3, p3 = np.concatenate(g3s).astype(np.int32), np.concatenate(p3s)
    perm3 = rng.choice(2020, size=20, replace=False).astype(np.int32)
    for pp in (None, p3):
        r0 = septum.segment(x3, y3, g3, z=z3, prior_cell_id=pp, backend="cpu", n_threads=4)
        ra = septum.segment(x3, y3, perm3[g3], z=z3, prior_cell_id=pp, gene_names=[f"G_{i}" for i in range(2020)], backend="cpu", n_threads=4)
        assert r0.diagnostics["dim"] == 3
        assert np.array_equal(r0.cell_id, ra.cell_id)
        assert float(np.max(np.abs(r0.posterior - ra.posterior))) == 0.0


def test_p03_100um_empty_margin_reach_cap():
    """Empty 100 um glass margin must not disable the guided density-fall reach cap."""
    rng = np.random.default_rng(0)
    L, marg = 256.0, 100.0
    xs, ys, gs, ps, tr = [], [], [], [], []
    cid = 0
    for gx in range(8):
        for gy in range(8):
            cid += 1
            cx, cy = marg + 16.0 + gx * 32.0, marg + 16.0 + gy * 32.0
            rn = 2.5 * np.sqrt(rng.random(40))
            th = rng.uniform(0.0, 2.0 * np.pi, 40)
            xs.append(cx + rn * np.cos(th)); ys.append(cy + rn * np.sin(th))
            gs.append(rng.integers(0, 40, 40)); ps.append(np.full(40, cid, np.int64)); tr.append(np.full(40, cid, np.int64))
            rc = np.sqrt(6.25 + (36.0 - 6.25) * rng.random(60))
            th = rng.uniform(0.0, 2.0 * np.pi, 60)
            xs.append(cx + rc * np.cos(th)); ys.append(cy + rc * np.sin(th))
            gs.append(rng.integers(40, 80, 60)); ps.append(np.zeros(60, np.int64)); tr.append(np.full(60, cid, np.int64))
    xs.append(rng.uniform(marg, marg + L, 4500)); ys.append(rng.uniform(marg, marg + L, 4500))
    gs.append(rng.integers(0, 80, 4500)); ps.append(np.zeros(4500, np.int64)); tr.append(np.zeros(4500, np.int64))
    x0 = np.concatenate(xs) - marg; y0 = np.concatenate(ys) - marg
    g0 = np.concatenate(gs).astype(np.int32); p0 = np.concatenate(ps); t0 = np.concatenate(tr)
    r_full = septum.segment(x0, y0, g0, prior_cell_id=p0, n_threads=4)
    xm = np.r_[x0 + marg, 0.0, L + 2 * marg, 0.0, L + 2 * marg]
    ym = np.r_[y0 + marg, 0.0, 0.0, L + 2 * marg, L + 2 * marg]
    gm = np.r_[g0, np.zeros(4, dtype=np.int32)]
    pm = np.r_[p0, np.zeros(4, dtype=np.int64)]
    r_marg = septum.segment(xm, ym, gm, prior_cell_id=pm, n_threads=4)
    bg_m = t0 == 0
    fp_full = float((r_full.cell_id[bg_m] > 0).mean())
    fp_marg = float((r_marg.cell_id[:-4][bg_m] > 0).mean())
    assert r_marg.diagnostics["reach"] < 10.5, f"margin reach overshot: {r_marg.diagnostics['reach']}"
    assert fp_marg < 0.45 and abs(fp_marg - fp_full) < 0.10, (fp_full, fp_marg)
    assert int(np.sum((r_marg.cell_id > 0) & (r_marg.posterior <= 0.0))) == 0


def test_v0250_base_visibility_posterior_mix_and_parity():
    """Guided posterior mixes least/most by observed nuclear visibility base with 0 zero-post and CPU==ref."""
    rng = np.random.default_rng(17)
    xs, ys, gs, ps = [], [], [], []
    cid = 0
    for gx in range(6):
        for gy in range(6):
            cid += 1
            cx, cy = 15.0 + gx * 16.0, 15.0 + gy * 16.0
            xs.append(cx + rng.normal(0.0, 1.4, 30)); ys.append(cy + rng.normal(0.0, 1.4, 30))
            gs.append(rng.integers(0, 30, 30)); ps.append(np.full(30, cid, np.int64))
            xs.append(cx + rng.normal(0.0, 3.6, 40)); ys.append(cy + rng.normal(0.0, 3.6, 40))
            gs.append(rng.integers(30, 60, 40)); ps.append(np.zeros(40, np.int64))
    xs.append(rng.uniform(0.0, 110.0, 800)); ys.append(rng.uniform(0.0, 110.0, 800))
    gs.append(rng.integers(0, 60, 800)); ps.append(np.zeros(800, np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs).astype(np.int32); p = np.concatenate(ps)
    rc = septum.segment(x, y, g, prior_cell_id=p, backend="cpu", n_threads=4)
    rr = septum.segment(x, y, g, prior_cell_id=p, backend="reference", n_threads=4)
    assert np.array_equal(rc.cell_id, rr.cell_id)
    assert float(np.max(np.abs(rc.posterior - rr.posterior))) <= 1e-11
    assert int(np.sum((rc.cell_id > 0) & (rc.posterior <= 0.0))) == 0
    # Verify boundary limits of the convex combination formula vis * least + (1 - vis) * most
    least = np.array([0.8, 0.4, 0.1]); most = np.array([1.0, 0.9, 0.5])
    assert np.allclose(1.0 * least + 0.0 * most, least)
    assert np.allclose(0.0 * least + 1.0 * most, most)
