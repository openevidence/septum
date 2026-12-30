"""Regression, invariant, and parity tests for SEPTUM v0.12.0 blind 2D nuclear-stain registration."""
from __future__ import annotations

import math

import numpy as np
import pytest
import pytest
pytest.importorskip('scipy')
import scipy.sparse as sp
from scipy.integrate import quad
from scipy.sparse.csgraph import maximum_flow
from scipy.spatial import cKDTree

import septum
from septum import stainmap


def _tissue(side: float = 300.0, per: int = 120, pitch: float = 12.5, genes: int = 60, seed: int = 3):
    """Planted tissue: cells of radius 7.5 um, nuclei of radius 4.5 um, compartment-biased genes."""
    r = np.random.default_rng(seed)
    grid = np.arange(pitch / 2, side, pitch)
    C = np.stack(np.meshgrid(grid, grid), -1).reshape(-1, 2)
    C = C + r.normal(0, 2.5, C.shape)
    C = C[r.random(len(C)) < 0.8]
    cell = np.repeat(np.arange(len(C)), r.poisson(per, len(C)))
    angle, far = r.uniform(0, 2 * np.pi, len(cell)), 7.5 * np.sqrt(r.random(len(cell)))
    X = C[cell] + np.c_[np.cos(angle), np.sin(angle)] * far[:, None]
    d, j = cKDTree(C).query(X)
    nucleus = np.where(d < 4.5, j + 1, 0)
    p = r.dirichlet(np.full(genes, 0.5))
    bias = np.where(r.random(genes) < 0.15, 3.0, np.where(r.random(genes) < 0.5, 0.6, 1.0))
    gene = np.zeros(len(X), np.int64)
    for w, k in ((p * bias, nucleus > 0), (p / bias, nucleus == 0)):
        gene[k] = r.choice(genes, int(k.sum()), p=w / w.sum())
    k = ((X > 0) & (X < side)).all(1)
    return X[k], gene[k], nucleus[k]


def _misplaced(X: np.ndarray, nucleus: np.ndarray, s) -> np.ndarray:
    d, j = cKDTree(X).query(X + s)
    return np.where(d < 3.0, nucleus[j], 0)


def _right(u: np.ndarray, s, tolerance: float = 2.0) -> float:
    return float(np.mean(np.hypot(*(u - s).T) < tolerance))


X_BASE, GENE_BASE, NUC_BASE = _tissue()
SHIFT_BASE = np.array([9.0, -6.0])
GIVEN_BASE = _misplaced(X_BASE, NUC_BASE, SHIFT_BASE)


def test_top_level_exports_and_sound_zero_move():
    assert hasattr(septum, "locate_stain") and hasattr(septum, "relabel_stain")
    u, facts = septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, NUC_BASE, n_threads=2)
    assert u.shape == (len(X_BASE), 2)
    assert (u == 0.0).all()
    assert facts["verdict"] == "sound"
    assert facts["moved"] == 0.0
    assert facts["heard"] > 0.9


def test_displaced_found_repaired_and_segments_cleanly():
    u, facts = septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, GIVEN_BASE, n_threads=2)
    assert _right(u, SHIFT_BASE) > 0.995
    assert facts["verdict"] == "moved"
    repaired = septum.relabel_stain(X_BASE[:, 0], X_BASE[:, 1], GIVEN_BASE, u, facts["radius"], n_threads=2)
    inside = ((X_BASE > 15.0) & (X_BASE < 285.0)).all(1)
    assert np.mean((GIVEN_BASE == NUC_BASE)[inside]) < 0.4
    assert np.mean((repaired == NUC_BASE)[inside]) > 0.85
    # Verify 3D z pass-through to segment() after 2D stain registration
    z_arr = np.linspace(0.0, 4.0, len(X_BASE))
    with pytest.warns(UserWarning, match="using 2D segmentation"):
        res = septum.segment(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, z=z_arr, prior_cell_id=repaired, n_threads=2)
    assert res.n_cells > 50 and res.diagnostics["nan_count"] == 0


def test_two_halves_moved_differently():
    Y, gene, nucleus = _tissue(500.0)
    s = np.where(Y[:, :1] < 250.0, [12.0, -7.0], [-5.0, 9.0])
    u, facts = septum.locate_stain(Y[:, 0], Y[:, 1], gene, _misplaced(Y, nucleus, s), n_threads=2)
    assert facts["verdict"] == "moved"
    assert _right(u, s, 2.5) > 0.9


@pytest.mark.parametrize("kind", ["mirrored", "random nuclei", "random transcripts", "genes dealt"])
def test_adversarial_nulls_zero_false_moves(kind):
    r = np.random.default_rng(1)
    x, gene, nucleus = X_BASE, GENE_BASE, NUC_BASE
    if kind == "mirrored":
        nucleus = nucleus[cKDTree(X_BASE).query(np.c_[300.0 - X_BASE[:, 0], X_BASE[:, 1]])[1]]
    elif kind == "random nuclei":
        d, j = cKDTree(r.uniform(0, 300, (int(nucleus.max()), 2))).query(X_BASE)
        nucleus = np.where(d < 4.5, j + 1, 0)
    elif kind == "random transcripts":
        x = r.uniform(0, 300, X_BASE.shape)
        nucleus = nucleus[cKDTree(X_BASE).query(x)[1]]
    else:
        gene = r.permutation(gene)
    u, facts = septum.locate_stain(x[:, 0], x[:, 1], gene, nucleus, n_threads=2)
    assert (u == 0.0).all()
    assert kind == "genes dealt" or facts["verdict"] == "cannot tell"


def test_thread_row_gene_o2_and_scale_invariances():
    u1, f1 = septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, GIVEN_BASE, n_threads=1)
    u4, f4 = septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, GIVEN_BASE, n_threads=4)
    assert f1["verdict"] == f4["verdict"]
    assert np.allclose(u1, u4, atol=1e-6, rtol=0.0)
    rep1 = septum.relabel_stain(X_BASE[:, 0], X_BASE[:, 1], GIVEN_BASE, u1, f1["radius"], n_threads=1)
    rep4 = septum.relabel_stain(X_BASE[:, 0], X_BASE[:, 1], GIVEN_BASE, u4, f4["radius"], n_threads=4)
    assert np.array_equal(rep1, rep4)

    # Row shuffle + gene rename
    rng = np.random.default_rng(2)
    o = rng.permutation(len(X_BASE))
    names = rng.permutation(int(GENE_BASE.max()) + 1)
    v_perm, _ = septum.locate_stain(X_BASE[o, 0], X_BASE[o, 1], names[GENE_BASE[o]], GIVEN_BASE[o], n_threads=2)
    assert np.abs(v_perm - u1[o]).max() < 1e-3

    # Exact scale invariance across 0.001x, 0.1*x, x/10, 10x, 1000x + large translation
    for label, x_s, y_s, fac in [
        ("0.001x", X_BASE[:, 0] * 1e-3, X_BASE[:, 1] * 1e-3, 1e-3),
        ("0.1x_mul", X_BASE[:, 0] * 0.1, X_BASE[:, 1] * 0.1, 0.1),
        ("0.1x_div", X_BASE[:, 0] / 10.0, X_BASE[:, 1] / 10.0, 0.1),
        ("10x_shift", 10.0 * X_BASE[:, 0] + 1e5, 10.0 * X_BASE[:, 1] - 2e5, 10.0),
        ("1000x", X_BASE[:, 0] * 1e3, X_BASE[:, 1] * 1e3, 1e3),
    ]:
        vs, _ = septum.locate_stain(x_s, y_s, GENE_BASE, GIVEN_BASE, n_threads=2)
        assert np.abs(vs / fac - u1).max() < 1e-2, f"scale drift on {label}"

    # O(2) symmetries: axis swap, 90-degree rotation, reflection
    v_swap, _ = septum.locate_stain(X_BASE[:, 1], X_BASE[:, 0], GENE_BASE, GIVEN_BASE, n_threads=2)
    assert np.abs(v_swap[:, ::-1] - u1).max() < 0.5
    v_rot90, _ = septum.locate_stain(-X_BASE[:, 1], X_BASE[:, 0], GENE_BASE, GIVEN_BASE, n_threads=2)
    u_rot90_back = np.c_[v_rot90[:, 1], -v_rot90[:, 0]]
    assert np.abs(u_rot90_back - u1).max() < 0.5
    v_flipx, _ = septum.locate_stain(-X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, GIVEN_BASE, n_threads=2)
    assert np.abs(np.c_[-v_flipx[:, 0], v_flipx[:, 1]] - u1).max() < 0.5


def test_fix_s1_quantized_binned_grids_and_duplicates():
    # Unjittered 2 um Visium HD and 1 um integer pixel grids must keep finite radius & full recovery
    for step in (2.0, 1.0):
        Xq = np.round(X_BASE / step) * step
        uq, fq = septum.locate_stain(Xq[:, 0], Xq[:, 1], GENE_BASE, GIVEN_BASE, n_threads=2)
        assert fq["verdict"] == "moved"
        assert fq["radius"] > 3.0
        assert _right(uq, SHIFT_BASE) > 0.99
        us, fs = septum.locate_stain(Xq[:, 0], Xq[:, 1], GENE_BASE, NUC_BASE, n_threads=2)
        assert fs["verdict"] == "sound" and (us == 0.0).all()

    # Every row duplicated twice
    X2 = np.r_[X_BASE, X_BASE]
    G2 = np.r_[GENE_BASE, GENE_BASE]
    N2 = np.r_[GIVEN_BASE, GIVEN_BASE]
    u2, f2 = septum.locate_stain(X2[:, 0], X2[:, 1], G2, N2, n_threads=2)
    assert f2["verdict"] == "moved" and f2["radius"] > 3.0 and _right(u2, SHIFT_BASE) > 0.99


@pytest.mark.parametrize("far", [5e3, 2e5])
def test_fix_s2_empty_glass_locate_and_relabel_no_oom(far):
    """Two sections up to 20 cm apart: neither locate_stain nor relabel_stain allocates dense extent."""
    Y = np.r_[X_BASE, X_BASE + [far, far]]
    G = np.r_[GENE_BASE, GENE_BASE]
    N_far = np.r_[NUC_BASE, np.where(GIVEN_BASE > 0, GIVEN_BASE + 10**6, 0)]
    u, facts = septum.locate_stain(Y[:, 0], Y[:, 1], G, N_far, n_threads=2)
    assert _right(u[: len(X_BASE)], np.zeros(2)) > 0.99
    assert _right(u[len(X_BASE) :], SHIFT_BASE) > 0.99
    rep = septum.relabel_stain(Y[:, 0], Y[:, 1], N_far, u, facts["radius"], n_threads=2)
    assert np.array_equal(rep[: len(X_BASE)], NUC_BASE)
    inside = ((X_BASE > 15.0) & (X_BASE < 285.0)).all(1)
    expected_disp = np.where(NUC_BASE > 0, NUC_BASE + 10**6, 0)
    assert np.mean((rep[len(X_BASE) :] == expected_disp)[inside]) > 0.85


def test_fix_s3_displaced_tissue_beside_large_random_nuclei_box():
    """Displaced tissue beside >4 random-nuclei noise tiles must still be found and repaired."""
    rng = np.random.default_rng(101)
    n_noise = 4 * len(X_BASE)
    W_t, H_t = 300.0, 300.0
    gap = 200.0
    Xn = np.c_[rng.uniform(W_t + gap, W_t + gap + 2.0 * W_t, n_noise), rng.uniform(0.0, 2.0 * H_t, n_noise)]
    G_cnt = int(GENE_BASE.max()) + 1
    p_g = np.bincount(GENE_BASE, minlength=G_cnt) / len(GENE_BASE)
    gn = rng.choice(G_cnt, n_noise, p=p_g)
    n_rc = 4 * int(len(np.unique(NUC_BASE[NUC_BASE > 0])))
    Cr = np.c_[rng.uniform(W_t + gap, W_t + gap + 2.0 * W_t, n_rc), rng.uniform(0.0, 2.0 * H_t, n_rc)]
    dr, jr = cKDTree(Cr).query(Xn)
    nn_rand = np.where(dr < 4.5, jr + int(NUC_BASE.max()) + 10, 0)
    Xm = np.r_[X_BASE, Xn]
    gm = np.r_[GENE_BASE, gn]
    nm = np.r_[GIVEN_BASE, nn_rand]
    um, fm = septum.locate_stain(Xm[:, 0], Xm[:, 1], gm, nm, n_threads=2)
    assert fm["verdict"] == "moved"
    assert _right(um[: len(X_BASE)], SHIFT_BASE, 2.25) > 0.99
    assert float((um[len(X_BASE) :] != 0.0).any(1).mean()) == 0.0


def test_fix_s4_large_nuclear_radius_scale_and_input_validation():
    # >20,000 nuclear transcripts triggers quasi-random subsampling in nuclear_radius
    Y, _, N = _tissue(side=600.0, per=120, seed=7)
    assert int((N > 0).sum()) > 20000
    r0 = stainmap.nuclear_radius(Y, N)
    assert 3.5 < r0 < 5.5
    for fac in (1e-4, 1e-3, 0.1, 10.0, 1e3):
        rf = stainmap.nuclear_radius(Y * fac, N)
        assert abs(rf / fac - r0) / r0 < 1e-12
    assert stainmap.nuclear_radius(Y, np.zeros(len(Y), np.int64)) == 0.0

    # Empty, degenerate, binary mask, bad inputs
    u_empty, f_empty = septum.locate_stain([], [], [], [])
    assert u_empty.shape == (0, 2) and f_empty["verdict"] == "cannot tell"
    for n in (1, 2, 50):
        u_sm, _ = septum.locate_stain(X_BASE[:n, 0], X_BASE[:n, 1], GENE_BASE[:n], NUC_BASE[:n], n_threads=2)
        assert u_sm.shape == (n, 2) and (u_sm == 0.0).all()
    for nuc_bad in (
        np.zeros(len(X_BASE), np.int64),
        np.ones(len(X_BASE), np.int64),
        (GIVEN_BASE > 0).astype(np.int64),
        GIVEN_BASE > 0,
        np.where(GIVEN_BASE > 0, np.arange(len(X_BASE)) + 1, 0),
    ):
        u_b, f_b = septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, nuc_bad, n_threads=2)
        assert (u_b == 0.0).all() and f_b["verdict"] == "cannot tell" and f_b["why"]

    with pytest.raises(ValueError):
        septum.locate_stain(np.where(np.arange(len(X_BASE)) == 5, np.nan, X_BASE[:, 0]), X_BASE[:, 1], GENE_BASE, NUC_BASE)
    with pytest.raises(ValueError):
        septum.locate_stain(np.where(np.arange(len(X_BASE)) == 5, np.inf, X_BASE[:, 0]), X_BASE[:, 1], GENE_BASE, NUC_BASE)
    with pytest.raises(ValueError):
        septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE[:-1], NUC_BASE)
    with pytest.raises(ValueError):
        septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, np.array(["a"] * len(X_BASE)))
    with pytest.raises(ValueError):
        septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, NUC_BASE, n_threads=-1)
    # relabel_stain with radius <= 0 returns untouched copy
    rep0 = septum.relabel_stain(X_BASE[:, 0], X_BASE[:, 1], GIVEN_BASE, np.ones_like(X_BASE), 0.0)
    assert np.array_equal(rep0, GIVEN_BASE)


@pytest.mark.parametrize("told", [False, True])
def test_field_restarting_and_shared_nucleus_ids(told):
    Y = np.concatenate([X_BASE + [300.0 * i, 0.0] for i in range(4)])
    field = np.repeat(np.arange(4), len(X_BASE)) if told else None
    u, facts = septum.locate_stain(Y[:, 0], Y[:, 1], np.tile(GENE_BASE, 4), np.tile(GIVEN_BASE, 4), field=field, n_threads=2)
    assert 3.5 < facts["radius"] < 5.5 and _right(u, SHIFT_BASE) > 0.99


@pytest.mark.parametrize("share", [0.002, 0.03, 0.1])
def test_shared_nucleus_ids_and_stray_transcripts(share):
    r = np.random.default_rng(5)
    names = np.unique(GIVEN_BASE[GIVEN_BASE > 0])
    a, b = r.permutation(names)[: 2 * max(int(share * len(names)), 1)].reshape(2, -1)
    new = np.arange(int(GIVEN_BASE.max()) + 1)
    new[a] = b
    u, facts = septum.locate_stain(X_BASE[:, 0], X_BASE[:, 1], GENE_BASE, new[GIVEN_BASE], n_threads=2)
    assert 3.5 < facts["radius"] < 5.5 and _right(u, SHIFT_BASE) > 0.99


def test_minimum_cut_100_graphs_against_scipy_maximum_flow():
    for h in (6, 12, 20, 24):
        k = np.arange(h * h).reshape(h, h)
        pairs = np.concatenate([np.c_[k[1:].ravel(), k[:-1].ravel()], np.c_[k[:, 1:].ravel(), k[:, :-1].ravel()]])
        near, back = stainmap._beside(pairs, h * h)
        for seed in range(25):
            r = np.random.default_rng([h, seed])
            cap = np.zeros((h * h, 4), np.int64)
            for p_i, q_i in pairs:
                cap[p_i, np.flatnonzero(near[p_i] == q_i)[0]] = r.integers(0, 1500)
                cap[q_i, np.flatnonzero(near[q_i] == p_i)[0]] = r.integers(0, 1500)
            end = np.rint(r.normal(0, 1200, h * h)).astype(np.int64)
            sink_side = stainmap._flow(end.copy(), cap.copy(), near, back)
            i, e = np.nonzero(near >= 0)
            cut = end[(end > 0) & sink_side].sum() - end[(end < 0) & ~sink_side].sum()
            cut += cap[i, e][~sink_side[i] & sink_side[near[i, e]]].sum()
            n, up, down = h * h, np.flatnonzero(end > 0), np.flatnonzero(end < 0)
            graph = sp.csr_matrix(
                (
                    np.r_[cap[i, e], end[up], -end[down]].astype(np.int32),
                    (np.r_[i, np.full(len(up), n), down], np.r_[near[i, e], up, np.full(len(down), n + 1)]),
                ),
                shape=(n + 2, n + 2),
            )
            assert int(cut) == int(maximum_flow(graph, n, n + 1).flow_value)


def test_evidence_120_cases_against_quadrature():
    assert stainmap._evidence(5.0, 0.0) == 0.0
    for a in (-500, -300, -40, -4.1, -0.4, 0, 0.3, 4, 40, 300, 500, 1.5):
        for b in (1e-5, 0.01, 0.3, 1, 5, 30, 200, 400, 0.05, 10.0):
            at = min(max(a / b, 0.0), 1.0)
            top = at * a - at * at * b / 2.0
            points = sorted({
                0.0, 1.0, at,
                max(0.0, at - 3.0 / math.sqrt(b)),
                min(1.0, at + 3.0 / math.sqrt(b)),
                min(1.0, 1.0 / max(abs(a), 1.0)),
                max(0.0, 1.0 - 1.0 / max(abs(a), 1.0)),
            })
            area = sum(
                quad(lambda s: math.exp(s * a - s * s * b / 2.0 - top), u_i, v_i, epsabs=0, epsrel=1e-10)[0]
                for u_i, v_i in zip(points, points[1:])
            )
            assert abs(stainmap._evidence(float(a), float(b)) - (top + math.log(area))) < 1e-8


def test_facts_places_and_first_are_scale_equivariant():
    """Reported places (move/box) and initial scan coordinates scale equivariantly across 0.0001x..1000x."""
    X, g, nuc = _tissue(side=260, seed=11)
    s = np.array([12.0, -7.0])
    m = _misplaced(X, nuc, s)
    u_ref, f_ref = septum.locate_stain(X[:, 0], X[:, 1], g, m, n_threads=2)
    assert f_ref["verdict"] == "moved"
    assert len(f_ref["places"]) >= 1
    ref_move = np.array(f_ref["places"][0]["move"], dtype=np.float64)
    ref_box = np.array(f_ref["places"][0]["box"], dtype=np.float64)
    assert np.hypot(*(ref_move - s)) < 1.5

    for scale in (1e-4, 1e-3, 1e3):
        u_sc, f_sc = septum.locate_stain(X[:, 0] * scale, X[:, 1] * scale, g, m, n_threads=2)
        assert f_sc["verdict"] == "moved"
        sc_move = np.array(f_sc["places"][0]["move"], dtype=np.float64)
        sc_box = np.array(f_sc["places"][0]["box"], dtype=np.float64)
        assert np.allclose(sc_move / scale, ref_move, rtol=1e-4, atol=1e-3), f"scale={scale}: {sc_move/scale} vs {ref_move}"
        assert np.allclose(sc_box / scale, ref_box, rtol=1e-4, atol=1e-3), f"scale={scale}: {sc_box/scale} vs {ref_box}"
        assert len(f_sc["first"]) == len(f_ref["first"]) and len(f_ref["first"]) >= 1
        ref_f0 = np.array(f_ref["first"][0][:2], dtype=np.float64)
        sc_f0 = np.array(f_sc["first"][0][:2], dtype=np.float64)
        assert np.allclose(sc_f0 / scale, ref_f0, rtol=1e-6, atol=1e-6)
        assert np.allclose(u_sc / scale, u_ref, atol=1e-4)


def _tissue_with_64x_noise(seed: int = 31, shift: np.ndarray | None = None):
    X_t, g_t, nuc_t = _tissue(side=300.0, seed=seed)
    m_t = _misplaced(X_t, nuc_t, shift) if shift is not None else nuc_t.copy()
    rng = np.random.default_rng([seed, 101])
    W = 300.0
    mult = 64
    side_n = W * math.sqrt(mult)
    nn = int(mult * len(X_t))
    X_n = np.c_[rng.uniform(W + 200.0, W + 200.0 + side_n, nn), rng.uniform(0.0, side_n, nn)]
    G = int(g_t.max()) + 1
    g_n = rng.choice(G, nn, p=np.bincount(g_t, minlength=G) / len(g_t))
    m_nuc = int(mult * len(np.unique(nuc_t[nuc_t > 0])))
    C_n = np.c_[rng.uniform(W + 200.0, W + 200.0 + side_n, m_nuc), rng.uniform(0.0, side_n, m_nuc)]
    d_n, j_n = cKDTree(C_n).query(X_n)
    m_n = np.where(d_n < 4.5, j_n + int(nuc_t.max()) + 10, 0)
    return np.r_[X_t, X_n], np.r_[g_t, g_n], np.r_[m_t, m_n], len(X_t)


def test_displaced_tissue_beside_64x_random_nuclei(monkeypatch):
    """Displaced tissue beside 64x real-radius random nuclei recovers >95% tissue, moves 0% noise, and requires >8 scanned tiles."""
    s = np.array([9.0, -6.0])
    X, g, m, n_t = _tissue_with_64x_noise(seed=31, shift=s)

    u, fa = septum.locate_stain(X[:, 0], X[:, 1], g, m, n_threads=4)
    assert fa["verdict"] == "moved", f"failed on 64x noise: {fa}"
    assert _right(u[:n_t], s, 2.25) > 0.95
    assert float(np.mean(np.hypot(*u[n_t:].T) > 0.0)) == 0.0
    assert len(fa["first"]) > 8, f"expected >8 scanned tiles on 64x noise, got {len(fa['first'])}"

    # Truncating the scan cap to 8 fails on this fixture, verifying the 16-tile scan budget is exercised.
    orig_split = stainmap._Tissue.split
    monkeypatch.setattr(stainmap._Tissue, "split", lambda self, use, size: orig_split(self, use, size)[:8])
    u_cap, fa_cap = septum.locate_stain(X[:, 0], X[:, 1], g, m, n_threads=4)
    assert fa_cap["verdict"] == "cannot tell" or _right(u_cap[:n_t], s, 2.25) < 0.5


def test_sound_requires_clear_zero_shift_tile_and_allows_64x_noise(monkeypatch):
    """'sound' requires at least one clear first-scan tile within 0.5 nuclear radius of zero, while allowing sound tissue beside 64x noise."""
    # 1. Sound tissue beside 64x random-nuclei noise (heard < 2%) still has clear zero-shift tiles -> must return "sound".
    X, g, m, _ = _tissue_with_64x_noise(seed=31, shift=None)
    u_s, f_s = septum.locate_stain(X[:, 0], X[:, 1], g, m, n_threads=4)
    assert f_s["verdict"] == "sound", f"expected 'sound' beside 64x noise, got {f_s}"
    assert (u_s == 0.0).all()

    # 2. Off-zero first-scan peak when _settle resolves to moved == 0 has no clear zero-shift tile -> must return "cannot tell".
    X_t, g_t, nuc_t = _tissue(side=240.0, seed=19)
    orig_settle = stainmap._settle

    def _spurious_off_zero(t, size, facts, workers):
        return [(np.array([12, -8], dtype=np.int64), float(math.log(stainmap.S) + 5.0), np.arange(len(t.g)))]

    def _settle_returns_zero_move(t, known, facts, tick, workers):
        return orig_settle(
            t,
            [(np.array([0, 0], dtype=np.int64), float(math.log(stainmap.S) + 5.0), np.arange(len(t.g)))],
            facts,
            tick,
            workers,
        )

    monkeypatch.setattr(stainmap, "_first_places", _spurious_off_zero)
    monkeypatch.setattr(stainmap, "_settle", _settle_returns_zero_move)
    u_n, f_n = septum.locate_stain(X_t[:, 0], X_t[:, 1], g_t, nuc_t, n_threads=2)
    assert (u_n == 0.0).all()
    assert len(f_n.get("places", [])) >= 1  # confirms _settle reached the final verdict check!
    assert f_n["verdict"] == "cannot tell", f"off-zero peak with moved==0 falsely returned {f_n['verdict']}"


def test_rim_exclusion_blocks_edge_pinned_peaks(monkeypatch):
    """Discrete search-box rim peaks (|dx| or |dy| >= REACH - 1) are rejected in both _stands_out and _settle."""
    # 1. Direct _stands_out check on interior vs rim maxima
    rng = np.random.default_rng(5)
    base = rng.standard_normal((stainmap.WIDE, stainmap.WIDE))
    for edge in (0, 1, stainmap.WIDE - 2, stainmap.WIDE - 1):
        T_rim = base.copy()
        T_rim[edge, stainmap.REACH] = 40.0
        _, odds_rim = stainmap._stands_out(T_rim)
        assert odds_rim == -np.inf, f"rim index {edge} was not rejected: odds={odds_rim}"
    T_in = base.copy()
    T_in[2, stainmap.REACH] = 40.0
    _, odds_in = stainmap._stands_out(T_in)
    assert math.isfinite(odds_in) and odds_in > math.log(stainmap.S)

    # 2. Direct _settle rim-filter check: an edge-pinned candidate from stain_listen at (REACH - 1, 0) is never adopted
    X_t, g_t, nuc_t = _tissue(side=300.0, seed=29)
    rad = stainmap.nuclear_radius(X_t - X_t.min(0), nuc_t)
    rim_shift = np.array([(stainmap.REACH - 1) * (rad / stainmap.FINE), 0.0])
    m_rim = _misplaced(X_t, nuc_t, rim_shift)

    # Seed _first_places with one valid interior tile so _settle runs stain_listen
    def _seed_one(t, size, facts, workers):
        return [(np.array([0, 0], dtype=np.int64), float(math.log(stainmap.S) + 5.0), np.arange(len(t.g)))]

    orig_listen = stainmap._require_core().stain_listen

    def _listen_with_rim_peak(*args, **kwargs):
        here, A, B, ear, found, spread = orig_listen(*args, **kwargs)
        found = np.array(found, copy=True)
        if found.shape[0] > 0:
            found[0, 0, 0] = float(stainmap.REACH - 1)
            found[0, 0, 1] = 0.0
            found[0, 0, 2] = 0.6
            found[0, 0, 3] = 500.0
        return (here, A, B, ear, found, spread)

    class _ProxyCore:
        def __init__(self, real):
            self._real = real
        def __getattr__(self, name):
            return _listen_with_rim_peak if name == "stain_listen" else getattr(self._real, name)

    monkeypatch.setattr(stainmap, "_first_places", _seed_one)
    monkeypatch.setattr(stainmap, "_require_core", lambda: _ProxyCore(stainmap._cpp_mod))
    u_r, f_r = septum.locate_stain(X_t[:, 0], X_t[:, 1], g_t, m_rim, n_threads=2)
    assert (u_r == 0.0).all(), f"edge-pinned stain_listen candidate should be filtered out, got {f_r}"


def test_fewest_nan_and_inf_costs_terminate():
    """NaN in col 0 (exercising both NaN loop guards) and NaN/+inf/-inf in other cols must terminate cleanly."""
    pairs = np.array([[0, 1], [1, 2], [2, 3]], dtype=np.int64)
    price = np.array([0.0, 2.0, 2.0], dtype=np.float64)
    C_col0_nan = np.array(
        [
            [np.nan, -1.0, 1.0],
            [0.0, -5.0, 1.0],
            [0.0, 1.0, -4.0],
            [0.0, 2.0, 2.0],
        ],
        dtype=np.float64,
    )
    lab0, e0 = stainmap._fewest(C_col0_nan, pairs, price, spot=1.0, base=[0])
    assert lab0.shape == (4,) and isinstance(e0, float)

    for bad_val in (np.nan, np.inf, -np.inf):
        C = np.array(
            [
                [0.0, bad_val, 1.0],
                [0.0, -5.0, bad_val],
                [0.0, 1.0, -4.0],
                [0.0, 2.0, 2.0],
            ],
            dtype=np.float64,
        )
        lab, energy = stainmap._fewest(C, pairs, price, spot=1.0, base=[0])
        assert lab.shape == (4,)
        assert isinstance(energy, float)


def test_one_transcript_per_gene_strict_json_no_warning():
    """One transcript per gene emits zero RuntimeWarning and returns strict finite RFC 8259 JSON facts."""
    import json
    rng = np.random.default_rng(7)
    n = 1500
    x = rng.uniform(0.0, 300.0, n)
    y = rng.uniform(0.0, 300.0, n)
    g = np.arange(n, dtype=np.int64)
    nuc = np.where(rng.random(n) < 0.4, rng.integers(1, 80, n), 0)
    u, fa = septum.locate_stain(x, y, g, nuc, n_threads=2)
    assert fa["verdict"] == "cannot tell"
    assert float(np.max(np.abs(u))) == 0.0
    dumped = json.dumps(fa, allow_nan=False)
    assert "Infinity" not in dumped and "NaN" not in dumped


def test_relabel_huge_displacement_no_signed_overflow_ub():
    """Extreme displacements (~1e300) return 0 cleanly without signed-integer overflow."""
    X, g, nuc = _tissue(side=200, seed=5)
    u = np.zeros_like(X)
    u[:10] = 1e300
    u[10:20] = -1e300
    out = septum.relabel_stain(X[:, 0], X[:, 1], nuc, u, radius=4.5, n_threads=2)
    assert out.shape == nuc.shape
    assert np.all(out[:20] == 0)
    assert np.array_equal(out[20:], nuc[20:])


def test_unblurred_second_moment_prevents_5000_gene_zero_shift_bias():
    """Exact unblurred K^2 and K^4 null moments prevent zero-shift self-overlap inflation on 5,000-gene panels."""
    X, _, _ = _tissue(side=240.0, per=120, pitch=12.5, genes=60, seed=41)
    rng = np.random.default_rng(5000)
    g5k = rng.integers(0, 5000, size=len(X), dtype=np.int64)
    Cr = rng.uniform(0.0, 240.0, (220, 2))
    dr, jr = cKDTree(Cr).query(X)
    nr = np.where(dr < 4.5, jr + 1, 0)
    t = stainmap._Tissue(X, g5k, 5000, nr > 0, 4.5 / stainmap.FINE, None, 2)
    T_map, _ = stainmap._every_gene(t.nuclei, t.ij, t.g, t.G, None, workers=2)
    c = stainmap.REACH
    z_zero = float(T_map[c, c])
    fin = T_map[np.isfinite(T_map)]
    q99 = float(np.quantile(fin, 0.99))
    assert z_zero < q99, f"Zero-shift map value {z_zero:.2f} inflated above 99th percentile {q99:.2f}"
    _, facts = septum.locate_stain(X[:, 0], X[:, 1], g5k, nr, n_threads=2)
    assert facts["verdict"] == "cannot tell"




def test_stands_out_unit_normal_quantile_gap_floor_rejects_flat_sparse_maps():
    """A nearly discrete sparse score map with equal 90th/99th percentiles must not explode past ln(S)."""
    T = np.full((stainmap.WIDE, stainmap.WIDE), 0.81, dtype=np.float64)
    T[0, 0] = 0.0
    T[stainmap.REACH, stainmap.REACH] = 1.13
    s, odds = stainmap._stands_out(T)
    assert np.array_equal(s, [0, 0])
    assert odds < math.log(stainmap.S)


def test_unblurred_fourth_moment_prevents_kurtosis_underestimation():
    """Unblurred K^4 null fourth moment matches exact zero-shift self-overlap variance on high-panel sparse maps."""
    from scipy.fft import irfft2, next_fast_len, rfft2

    rng = np.random.default_rng(606)
    shape = (96, 96)
    M = np.zeros(shape, dtype=np.float64)
    for cx, cy in rng.integers(12, 84, size=(40, 2)):
        M[cx - 2 : cx + 3, cy - 2 : cy + 3] = 1.0
    nz = np.argwhere(M > 0)
    pick = nz[rng.integers(0, len(nz), size=12000)]
    g = rng.integers(0, 1500, size=len(pick), dtype=np.int64)
    T, power = stainmap._every_gene(M, pick.astype(np.int64), g, 1500, None, workers=2)
    z0 = float(T[stainmap.REACH, stainmap.REACH])

    n = stainmap._count(pick[:, 0] * shape[1] + pick[:, 1], None, shape)
    see = stainmap._covered(n, 2)
    full = tuple(next_fast_len(s + stainmap.WIDE - 1) for s in shape)
    F = lambda a: rfft2(a, full, workers=2)
    K, _ = stainmap._even(stainmap._whiten(F(M - M.mean()), full, power, 2)[: shape[0], : shape[1]], see, 2)
    m2_ex = np.roll(irfft2(np.conj(F(np.where(see, K * K, 0.0))) * F(n), full, workers=2), (stainmap.REACH, stainmap.REACH), (0, 1))[: stainmap.WIDE, : stainmap.WIDE] / n.sum()
    m4_ex = np.roll(irfft2(np.conj(F(np.where(see, K**4, 0.0))) * F(n), full, workers=2), (stainmap.REACH, stainmap.REACH), (0, 1))[: stainmap.WIDE, : stainmap.WIDE] / n.sum()
    m4_bl = np.roll(irfft2(np.conj(F(np.where(see, stainmap._blur(K**4, stainmap.SIDE, 2), 0.0))) * F(n), full, workers=2), (stainmap.REACH, stainmap.REACH), (0, 1))[: stainmap.WIDE, : stainmap.WIDE] / n.sum()
    assert float(m4_ex[stainmap.REACH, stainmap.REACH]) > float(m4_bl[stainmap.REACH, stainmap.REACH]) * 1.15

    core = stainmap._require_core()
    order = np.argsort(g, kind="stable")
    N = np.bincount(g, minlength=1500)
    genes = np.flatnonzero(N > 1)
    keep = N[g[order]] > 1
    ord_k = order[keep]
    I_k, J_k = pick[ord_k, 0].astype(np.int64), pick[ord_k, 1].astype(np.int64)
    s_grp = np.concatenate([[0], np.cumsum(N[genes])]).astype(np.int64)
    K_pad = np.ascontiguousarray(np.pad(K, stainmap.REACH), dtype=np.float32)
    T_raw = core.stain_all_places(K_pad, I_k, J_k, s_grp, stainmap.REACH, 2)[::-1].reshape(stainmap.WIDE, stainmap.WIDE)
    inv_sum = float((1.0 / N[genes]).sum())
    z0_exact = float((T_raw[stainmap.REACH, stainmap.REACH] / m2_ex[stainmap.REACH, stainmap.REACH] - len(genes)) / math.sqrt(2.0 * len(genes) + (max(float(m4_ex[stainmap.REACH, stainmap.REACH] / m2_ex[stainmap.REACH, stainmap.REACH] ** 2), 1.0) - 3.0) * inv_sum))
    z0_blur4 = float((T_raw[stainmap.REACH, stainmap.REACH] / m2_ex[stainmap.REACH, stainmap.REACH] - len(genes)) / math.sqrt(2.0 * len(genes) + (max(float(m4_bl[stainmap.REACH, stainmap.REACH] / m2_ex[stainmap.REACH, stainmap.REACH] ** 2), 1.0) - 3.0) * inv_sum))
    assert abs(z0 - z0_exact) < 5e-3
    assert abs(z0 - z0_blur4) > 2e-2
    assert abs(z0 - z0_exact) < 0.1 * abs(z0 - z0_blur4)
