"""Cells whose nuclei are not given: whole kinds that were never stained, nuclei missing at random, and none missing."""
import numpy as np
import pytest

import septum
from septum import _core as K
from septum import reference as R
from septum import solver as S


def tissue(seed, side=16, spacing=24.0, per=80, kinds=4, thin=1.0):
    """Cells on a jittered grid, each of one kind with nuclear genes and cytoplasmic genes of its own."""
    rng = np.random.default_rng(seed)
    G = 120
    Pn, Pc = (rng.dirichlet(np.full(G // 2, 0.3), kinds) for _ in (0, 1))
    out = []
    for cell in range(side * side):
        cx, cy = (np.array([cell // side, cell % side]) + 0.5) * spacing + rng.normal(0.0, 1.0, 2)
        kind, m = int(rng.integers(0, kinds)), max(12, int(rng.poisson(per * rng.gamma(6.0, 1.0 / 6.0))))
        inner = rng.random(m) < 0.4
        turn, far = rng.uniform(0.0, 2.0 * np.pi, m), min(10.0, 0.42 * spacing)
        d = np.where(inner, 3.0 * np.sqrt(rng.random(m)), np.sqrt(9.0 + (far**2 - 9.0) * rng.random(m)))
        g = np.where(inner, rng.choice(G // 2, m, p=Pn[kind]), G // 2 + rng.choice(G // 2, m, p=Pc[kind]))
        out.append(np.column_stack([cx + d * np.cos(turn), cy + d * np.sin(turn), g, np.full(m, cell + 1), inner, np.full(m, kind)]))
    t = np.concatenate(out)
    t = t[rng.random(len(t)) < thin]
    return t[:, 0], t[:, 1], t[:, 2].astype(np.int64), t[:, 3].astype(np.int64), t[:, 4] > 0, t[:, 5].astype(np.int64)


def found(cell_id, true, asked):
    """Of the cells asked for, the share that some called cell matches with an overlap of a half or more."""
    n_true, n_got = np.bincount(true), np.bincount(cell_id)
    pair, both = np.unique(np.column_stack([true, cell_id])[cell_id > 0], axis=0, return_counts=True)
    good = pair[both >= 0.5 * (n_true[pair[:, 0]] + n_got[pair[:, 1]] - both), 0]
    return float(np.isin(asked, good).mean())


@pytest.mark.parametrize("spacing", [24.0, 16.0])
def test_a_kind_whose_nuclei_were_never_stained_is_found(spacing):
    x, y, g, true, inner, kind = tissue(2501, spacing=spacing)
    given = np.where(inner & (kind != 0), true, 0)
    r = septum.segment(x, y, g, prior_cell_id=given, n_threads=4)
    unstained, stained = np.unique(true[kind == 0]), np.unique(true[kind != 0])
    assert found(r.cell_id, true, unstained) > 0.8
    assert found(r.cell_id, true, stained) > 0.9
    assert abs(r.diagnostics["cells_without_nucleus"] - unstained.size) <= 0.2 * unstained.size


@pytest.mark.parametrize("keep", [0.5, 0.25])
def test_nuclei_missing_at_random_are_counted_and_their_cells_found(keep):
    x, y, g, true, inner, _ = tissue(2502, spacing=20.0)
    has = np.r_[False, np.random.default_rng(1).random(true.max()) < keep]
    r = septum.segment(x, y, g, prior_cell_id=np.where(inner & has[true], true, 0), n_threads=4)
    assert abs(r.diagnostics["nuclei_given"] - has[1:].mean()) < 0.1
    assert found(r.cell_id, true, np.nonzero(~has)[0][1:]) > 0.8


@pytest.mark.parametrize("thin", [1.0, 0.3])
@pytest.mark.parametrize("ground", [0.0, 0.3])
def test_complete_nuclei_leave_nothing_to_find(ground, thin):
    x, y, g, true, inner, _ = tissue(2503, spacing=18.0, thin=thin)
    rng = np.random.default_rng(3)
    m = int(ground * x.size)
    xs, ys = np.r_[x, rng.uniform(x.min(), x.max(), m)], np.r_[y, rng.uniform(y.min(), y.max(), m)]
    gs, given = np.r_[g, rng.choice(g, m)], np.r_[np.where(inner, true, 0), np.zeros(m, np.int64)]
    r = septum.segment(xs, ys, gs, prior_cell_id=given, n_threads=4)
    assert r.diagnostics["cells_without_nucleus"] == 0


def apart(seed, side=10, gap=30.0, per=100, spread=0.0, ground=0.07, kinds=3):
    """Cells apart from each other on an even background that holds the genes of nuclei as well."""
    rng = np.random.default_rng(seed)
    Pn, Pc = (rng.dirichlet(np.full(40, 0.3), kinds) for _ in (0, 1))
    out, wide = [], side * gap
    for cell in range(side * side):
        kind, size = int(rng.integers(0, kinds)), float(np.exp(rng.normal(0.0, spread) - spread**2 / 2.0))
        m, far = max(4, int(rng.poisson(per * size))), 6.0 * np.sqrt(max(size, 0.3))
        near = min(2.5, 0.6 * far)
        inner, turn = rng.random(m) < 0.4, rng.uniform(0.0, 2.0 * np.pi, m)
        d = np.where(inner, near * np.sqrt(rng.random(m)), np.sqrt(near**2 + (far**2 - near**2) * rng.random(m)))
        cx, cy = (np.array([cell // side, cell % side]) + 0.5) * gap + rng.normal(0.0, 1.0, 2)
        g = np.where(inner, rng.choice(40, m, p=Pn[kind]), 40 + rng.choice(40, m, p=Pc[kind]))
        out.append(np.column_stack([cx + d * np.cos(turn), cy + d * np.sin(turn), g, np.full(m, cell + 1), inner, np.full(m, kind)]))
    m = int(ground * wide * wide)
    mix = np.r_[Pn.mean(0), Pc.mean(0)] / 2.0
    out.append(np.column_stack([rng.uniform(0.0, wide, (m, 2)), rng.choice(80, m, p=mix), np.zeros((m, 2)), np.full(m, -1)]))
    t = np.concatenate(out)
    return t[:, 0], t[:, 1], t[:, 2].astype(np.int64), t[:, 3].astype(np.int64), t[:, 4] > 0, t[:, 5].astype(np.int64)


@pytest.mark.parametrize("per, spread, ground", [(100, 0.0, 0.07), (100, 0.8, 0.07), (400, 0.0, 0.07), (400, 0.6, 0.25)])
def test_background_with_genes_of_nuclei_is_no_cell(per, spread, ground):
    for seed in (2508, 2509):
        x, y, g, true, inner, _ = apart(seed, per=per, spread=spread, ground=ground)
        r = septum.segment(x, y, g, prior_cell_id=np.where(inner, true, 0), n_threads=4)
        assert r.diagnostics["cells_without_nucleus"] == 0


def test_a_kind_never_stained_is_found_beside_background():
    x, y, g, true, inner, kind = apart(2510)
    r = septum.segment(x, y, g, prior_cell_id=np.where(inner & (kind != 0), true, 0), n_threads=4)
    lost = np.unique(true[kind == 0])
    new = np.isin(r.cell_id, np.setdiff1d(r.cell_id, true[inner & (kind != 0)])) & (r.cell_id > 0)
    held = np.bincount(true[new & (kind == 0)], minlength=true.max() + 1)[lost] / np.bincount(true)[lost]
    assert np.mean(held > 0.5) > 0.8
    assert r.diagnostics["cells_without_nucleus"] <= 1.1 * lost.size


def test_unstained_kind_is_the_same_on_any_number_of_threads_and_in_the_reference():
    x, y, g, true, inner, kind = tissue(2504, side=10)
    given = np.where(inner & (kind != 1), true, 0)
    a, b, c = (septum.segment(x, y, g, prior_cell_id=given, n_threads=t, backend=k) for t, k in ((1, "cpu"), (5, "cpu"), (1, "reference")))
    assert a.diagnostics["cells_without_nucleus"] > 0
    assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)
    assert np.array_equal(a.cell_id, c.cell_id) and np.allclose(a.posterior, c.posterior, atol=1e-9)


@pytest.mark.parametrize("weighted", [False, True])
def test_hill_genes_equals_reference(weighted):
    rng = np.random.default_rng(2505)
    for n in (0, 1, 50, 5000):
        gene, hill, inner = rng.integers(0, 90, n).astype(np.int32), rng.integers(-1, 200, n).astype(np.int32), rng.random(n) < 0.4
        mass = rng.gamma(1.0, 1.0, n) if weighted else np.empty(0)
        want = R.hill_genes(gene, hill, inner, mass, 200, 1)
        for threads in (1, 3, 8):
            got = K.hill_genes(gene, hill, inner, mass, 200, threads)
            assert all(a.dtype == b.dtype and np.array_equal(a, b) for a, b in zip(got, want))
        assert np.isclose(want[2].sum(), (mass if weighted else np.ones(n))[hill >= 0].sum())


@pytest.mark.parametrize("bad", [dict(hill=[2]), dict(gene=[-1]), dict(mass=np.ones(3)), dict(threads=0), dict(nh=-1), dict(inner=[True, False])])
def test_hill_genes_refuses_what_does_not_fit(bad):
    q = dict(gene=[0], hill=[0], inner=[True], mass=np.empty(0), nh=2, threads=1) | bad
    args = np.array(q["gene"], np.int32), np.array(q["hill"], np.int32), np.array(q["inner"]), q["mass"], q["nh"], q["threads"]
    for M in (K, R):
        with pytest.raises(ValueError):
            M.hill_genes(*args)


def test_cells_are_compared_with_the_given_cells_around_them():
    """One side of the tissue is read five times as deeply as the other."""
    x, y, g, true, inner, kind = tissue(2513, side=16, per=200)
    keep = (x < np.median(x)) | (np.random.default_rng(1).random(x.size) < 0.2)
    x, y, g, true, inner, kind = (v[keep] for v in (x, y, g, true, inner, kind))
    r = septum.segment(x, y, g, prior_cell_id=np.where(inner, true, 0), n_threads=4)
    assert r.diagnostics["cells_without_nucleus"] <= 0.02 * 256
    given = np.where(inner & (kind != 0), true, 0)
    r = septum.segment(x, y, g, prior_cell_id=given, n_threads=4)
    new = np.isin(r.cell_id, np.setdiff1d(r.cell_id, given)) & (r.cell_id > 0)
    middle = np.bincount(true, weights=x) / np.maximum(np.bincount(true), 1)
    lost = np.unique(true[kind == 0])
    held = np.bincount(true[new & (kind == 0)], minlength=true.max() + 1)[lost] / np.bincount(true)[lost]
    for side in (middle[lost] < np.median(x), middle[lost] >= np.median(x)):
        assert np.mean(held[side] > 0.5) > 0.7


def test_genes_that_given_cells_do_not_show_say_nothing():
    """No gene marks a nucleus, and every kind has genes of its own.  Those of the unstained kind lie outside of all nuclei,
    but that tells about the nuclei that are given, not about its own."""
    for seed in (2513, 2516):
        x, y, g, true, inner, kind = tissue(seed, side=16, spacing=16.0, per=300)
        g = kind * 12 + np.random.default_rng(seed).integers(0, 12, x.size)
        given = np.where(inner & (kind != 0), true, 0)
        r = septum.segment(x, y, g, prior_cell_id=given, n_threads=4)
        lost = np.unique(true[kind == 0])
        assert found(r.cell_id, true, lost) > 0.6
        assert septum.segment(x, y, g, prior_cell_id=np.where(inner, true, 0), n_threads=4).diagnostics["cells_without_nucleus"] <= 2


def test_evidence_of_genes_is_a_finite_positive_ratio():
    """However many molecules speak for or against a nucleus, and without a warning.  A hill of genes that given cells do
    not show is left undecided."""
    class Field:
        mass, threads = None, 1
    f, rng = Field(), np.random.default_rng(2518)
    f.K = K
    given = np.array([True] * 6 + [False] * 2)
    hill = np.repeat(np.arange(8), [40_000] * 6 + [4000] * 2).astype(np.int32)
    inner = (rng.random(hill.size) < 0.5) & (hill < 6)
    f.gene = np.where(inner, 0, 1).astype(np.int32)
    f.gene[hill == 7] = 2
    like = S._by_genes(f, np.ones(hill.size), hill, np.ones(hill.size, bool), inner, given, given)
    assert np.all(np.isfinite(like)) and np.all(like > 0.0)
    assert like[:6].min() > 1e6 and like[6] < 0.05
    assert abs(like[7] - 1.0) < 0.01


def test_a_trifle_of_width_does_not_redraw_the_hills(monkeypatch):
    """The pixels stay where they are when the width that suits the nuclei changes a little, so nearly all molecules stay on
    their hill."""
    x, y, g, true, inner, kind = tissue(2519, side=20, per=40, spacing=12.0)
    plain, same = S._hills, []

    def twice(f, s, L, **how):
        a = plain(f, s, L, **how)
        b = plain(f, s, L, **dict(how, wide=1.002 * how["wide"]))
        both = np.unique(np.column_stack([a["hill"], b["hill"]]), axis=0, return_counts=True)
        most = np.zeros(int(a["hill"].max()) + 1)
        np.maximum.at(most, both[0][:, 0], both[1])
        same.append(most.sum() / x.size)
        return a

    monkeypatch.setattr(S, "_hills", twice)
    septum.segment(x, y, g, prior_cell_id=np.where(inner & (kind != 0), true, 0), n_threads=4)
    assert len(same) >= 1 and min(same) > 0.999


def test_order_of_molecules_does_not_matter():
    x, y, g, true, inner, kind = tissue(2517, side=12)
    x, y = np.round(x), np.round(y)                                             # many molecules at one place
    given = np.where(inner & (kind != 0), true, 0)
    a = septum.segment(x, y, g, prior_cell_id=given, n_threads=4)
    for seed in range(3):
        q = np.random.default_rng(seed).permutation(x.size)
        b = septum.segment(x[q], y[q], g[q], prior_cell_id=given[q], n_threads=4)
        assert a.diagnostics["cells_without_nucleus"] == b.diagnostics["cells_without_nucleus"] > 0
        pairs = np.unique(np.column_stack([a.cell_id[q], b.cell_id]), axis=0)
        assert len(pairs) == np.unique(a.cell_id).size == np.unique(b.cell_id).size


def test_near_mean_cpu_equals_reference():
    rng = np.random.default_rng(2514)
    for trial in range(120):
        n = int(rng.integers(1, 200))
        at = rng.random((n, 3)) * [90.0, 50.0, 0.0 if trial % 3 else 20.0]
        at = np.round(at) if trial % 4 == 0 else at                           # many places equally far
        value, point = rng.gamma(2.0, 50.0, (n, int(rng.integers(1, 4)))), rng.random(n) < rng.choice([0.0, 0.1, 0.6, 1.0])
        ask, k = rng.permutation(n)[: int(rng.integers(0, n + 1))], int(rng.integers(1, 40))
        want = R.near_mean(at, value, point, ask, k, 1)
        for threads in (1, 4):
            assert np.array_equal(K.near_mean(at, value, point, ask, k, threads), want)


def test_near_mean_by_hand_and_wrong_input():
    at = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [3.0, 0.0, 0.0], [10.0, 0.0, 0.0]])
    value = np.array([[1.0], [2.0], [4.0], [8.0]])
    all_, one = np.ones(4, bool), np.array([False, False, True, False])
    for M in (K, R):
        assert M.near_mean(at, value, all_, np.arange(4), 2, 1).ravel().tolist() == [3.0, 2.5, 1.5, 3.0]
        assert M.near_mean(at, value, one, np.arange(4), 2, 1).ravel().tolist() == [4.0, 4.0, 4.0, 4.0]   # alone: itself
        for bad in ((at[:3], value, all_, np.arange(4), 2, 1), (at, value, all_, np.array([4]), 2, 1), (at, value, all_, np.arange(4), 0, 1)):
            with pytest.raises((ValueError, IndexError)):
                M.near_mean(*bad)


@pytest.mark.parametrize("many", [4.0, 60.0, 1000.0])
def test_how_many_molecules_of_one_cell_are_independent_witnesses(many):
    """Signs drawn from a law whose log odds are sign / (1 + n / many)."""
    rng = np.random.default_rng(2506)
    n = np.exp(rng.uniform(np.log(5.0), np.log(5000.0), 40_000))
    each = 0.05                                                               # mean log likelihood ratio of one molecule
    whole, bare = (n * (s * each + np.sqrt(2.0 * each * (1.0 / n + 1.0 / many)) * rng.normal(size=n.size)) for s in (1.0, -1.0))
    assert 0.5 * many <= S._witnesses(whole, bare, n, n) <= 2.0 * many


def test_number_of_witnesses_is_the_likeliest_one():
    """No step of a ladder: two data sets that differ by a trifle must not get numbers that differ by a step."""
    rng = np.random.default_rng(2520)
    n = np.exp(rng.uniform(np.log(5.0), np.log(500.0), 400))
    for many in (3.0, 20.0, 70.0):
        whole, bare = (n * (s * 0.05 + np.sqrt(0.1 * (1.0 / n + 1.0 / many)) * rng.normal(size=n.size)) for s in (1.0, -1.0))
        tries = np.exp(np.linspace(np.log(0.05), np.log(5000.0), 4001))
        v, all_ = np.r_[whole, -bare], np.r_[n, n]
        best = tries[int(np.argmin([np.logaddexp(0.0, -v / (1.0 + all_ / m)).sum() for m in tries]))]
        assert abs(np.log(S._witnesses(whole, bare, n, n) / best)) < 0.02


def test_signs_without_meaning_count_for_nothing():
    rng = np.random.default_rng(2511)
    n = np.full(5000, 200.0)
    whole, bare = rng.normal(0.0, 5.0, 5000), rng.normal(0.0, 5.0, 5000)
    assert np.abs(whole / (1.0 + n / S._witnesses(whole, bare, n, n))).max() < 0.5
    assert np.isfinite(S._witnesses(np.empty(0), np.empty(0), np.empty(0), np.empty(0)))


def test_laws_that_fall_are_laws_and_their_sums_are_right():
    n, rng = 40, np.random.default_rng(2512)
    rank, v = rng.integers(0, n + 1, 300), rng.random(300)
    every = np.array([S._falls(np.arange(n + 1), n, k) for k in range(1, n + 2)])
    assert np.allclose(every.mean(1), 1.0) and np.all(np.diff(every, axis=1) <= 0.0)
    assert np.allclose(S._more(rank, n, v), every[:, rank] @ v)


@pytest.mark.parametrize("third", [False, True])
def test_mixture_is_the_likeliest(third):
    """As likely as what the plain EM rule finds after many rounds."""
    rng = np.random.default_rng(2507)
    n, size = 60, 500
    for share in (0.0, 0.3, 1.0):
        cell, drift = rng.random(size) < share, rng.random(size) < 0.4
        low = (rng.beta(1.0, 6.0, size) * (n + 1)).astype(np.int64)
        rank = np.where(cell, rng.integers(0, n + 1, size), low)
        like = np.exp(np.where(cell | (third & drift), 1.0, -1.0) + rng.normal(0.0, 1.0, size))
        others = [like * S._falls(low, n, 20)] if third else []
        p, f, _ = S._mixed(rank, like, n, others)
        assert p.min() >= 0.0 and p.max() <= 1.0 + 1e-12
        A = np.column_stack([like, *others] + [S._falls(rank, n, k) for k in range(1, n + 2)])
        w = np.full(A.shape[1], 1.0 / A.shape[1])
        for _ in range(20_000):
            w = w * (A / (A @ w)[:, None]).mean(0)
        assert np.log(f).sum() >= np.log(A @ w).sum() - 0.05
        assert abs(p.sum() - w[0] * size) < 0.03 * size
    ones = np.ones(n + 1)
    assert S._mixed(np.zeros(n + 1, np.int64), ones, n, [])[0].sum() < 5.0                # all at the bottom: pieces
    assert S._mixed(np.arange(n + 1), ones, n, [])[0].sum() > 0.7 * n                     # evenly spread: cells


def test_near_mean_empty_and_far_query_no_ub():
    """Regression: m == 0 and far-away queries ((x - lo) / side >= 2^63) must never trigger float-cast-overflow UB."""
    from septum import _core as K, reference as R

    # Case 1: m == 0 (all point == False) -> returns self values cleanly without casting -inf
    at0 = np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]], dtype=np.float64)
    val0 = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float64)
    pt0 = np.array([False, False], dtype=np.bool_)
    ask0 = np.array([0, 1], dtype=np.int64)
    out0_cpu = K.near_mean(at0, val0, pt0, ask0, 4, 1)
    out0_ref = R.near_mean(at0, val0, pt0, ask0, 4, 1)
    np.testing.assert_allclose(out0_cpu, out0_ref, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(out0_cpu, val0, rtol=0.0, atol=0.0)

    # Case 2: tightly clustered reference points + far query ((x - lo) / side >= 2^63)
    at1 = np.array([[0.0, 0.0, 0.0], [1e-10, 0.0, 0.0], [1e20, -1e20, 0.0]], dtype=np.float64)
    val1 = np.array([[2.0, 6.0], [4.0, 8.0], [99.0, 99.0]], dtype=np.float64)
    pt1 = np.array([True, True, False], dtype=np.bool_)
    ask1 = np.array([2], dtype=np.int64)
    out1_cpu = K.near_mean(at1, val1, pt1, ask1, 2, 1)
    out1_ref = R.near_mean(at1, val1, pt1, ask1, 2, 1)
    np.testing.assert_allclose(out1_cpu, out1_ref, rtol=0.0, atol=1e-12)
    np.testing.assert_allclose(out1_cpu, np.array([[3.0, 7.0]]), rtol=0.0, atol=1e-12)
