"""How far a cell reaches around its nucleus, and the chance told for its molecules (v0.24.0)."""
import math

import numpy as np
import pytest

import septum
import septum.solver as sv


def _rings(rng, density, area):
    return rng.poisson(density * area).astype(np.float64)


def test_density_f1_reach_caps_isolated_cells_with_0_and_100um_margin():
    """Zero-constant density-F1 reach caps isolated cells on even background at both 0 um and 100 um margin."""
    rng = np.random.default_rng(7)
    xs, ys, gs, prs = [], [], [], []
    cid = 0
    for ix in range(6):
        for iy in range(6):
            cid += 1
            cx, cy = 20.0 + ix * 26.0, 20.0 + iy * 26.0
            a = rng.uniform(0, 2 * math.pi, 50)
            r = 2.0 * np.sqrt(rng.random(50))
            xs.append(cx + r * np.cos(a)); ys.append(cy + r * np.sin(a))
            gs.append(rng.integers(0, 30, 50)); prs.append(np.full(50, cid, np.int64))
            a2 = rng.uniform(0, 2 * math.pi, 80)
            r2 = np.sqrt(rng.uniform(4.0, 36.0, 80))
            xs.append(cx + r2 * np.cos(a2)); ys.append(cy + r2 * np.sin(a2))
            gs.append(rng.integers(0, 30, 80)); prs.append(np.zeros(80, np.int64))
    xs.append(rng.uniform(0, 180, 3000)); ys.append(rng.uniform(0, 180, 3000))
    gs.append(rng.integers(0, 30, 3000)); prs.append(np.zeros(3000, np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs).astype(np.int32); p = np.concatenate(prs)

    r0 = septum.segment(x, y, g, prior_cell_id=p, n_threads=2)
    assert float(r0.diagnostics["reach"]) <= 9.5
    assert int(np.sum((r0.cell_id > 0) & (r0.posterior <= 0.0))) == 0

    xm = np.concatenate([x, [x.min() - 100.0, x.max() + 100.0]])
    ym = np.concatenate([y, [y.min() - 100.0, y.max() + 100.0]])
    gm = np.concatenate([g, np.array([0, 0], dtype=np.int32)])
    pm = np.concatenate([p, np.array([0, 0], dtype=np.int64)])
    r100 = septum.segment(xm, ym, gm, prior_cell_id=pm, n_threads=2)
    assert float(r100.diagnostics["reach"]) <= 9.5
    assert int(np.sum((r100.cell_id > 0) & (r100.posterior <= 0.0))) == 0


@pytest.mark.parametrize("deep", [False, True])
def test_places_against_brute_force_and_reference(deep):
    rng = np.random.default_rng(5)
    n = 1500
    x, y, g = rng.uniform(0, 60, n), rng.uniform(0, 40, n), rng.integers(0, 20, n)
    z = rng.uniform(0, 30, n) if deep else None
    prior = np.where((x % 12 < 3) & (y % 10 < 3), 1 + (x // 12).astype(np.int64) * 10 + (y // 10).astype(np.int64), 0)
    out = []
    for backend in ("cpu", "reference"):
        K, _ = sv._get_kernels(backend)
        f = sv._Field(x, y, z, sv._codes(g.astype(np.int32)), prior, None, 2, K)
        zz = f.Z.astype(np.float32) if deep else np.empty(0, np.float32)
        out.append(sv._places(f, f.nuc, zz, f.gap / 8.0))
    assert np.array_equal(*out)
    assert 0.4 * n <= out[0].sum() <= n
    if not deep:
        step = f.gap / 8.0
        pitch = max(4.0 * step, math.sqrt(f.Lx * f.Ly / f.n))
        rows, cols = max(1, int(f.Ly / pitch)), max(1, int(f.Lx / pitch))
        py, px = (v.ravel() for v in np.meshgrid((np.arange(rows) + 0.5) * f.Ly / rows, (np.arange(cols) + 0.5) * f.Lx / cols, indexing="ij"))
        on = f.nuc >= 0
        d = np.sqrt(((px[:, None] - f.X[on].astype(np.float64)) ** 2 + (py[:, None] - f.Y[on].astype(np.float64)) ** 2).min(1))
        brute = np.bincount(np.minimum(d / step, sv.FAR).astype(np.int64), minlength=sv.FAR + 1)
        assert np.abs(np.cumsum(brute) - np.cumsum(out[0])).max() <= 2  # single precision at the edge of a bin


def test_far_places_stand_for_more():
    """Two nuclei in the corner of a large field: the coarser grids far away cover the same area as the finest one."""
    rng = np.random.default_rng(6)
    x, y = rng.uniform(0, 600, 40000), rng.uniform(0, 600, 40000)
    prior = np.where(np.hypot(x - 9, y - 9) < 7, 1, np.where(np.hypot(x - 40, y - 40) < 7, 2, 0))
    K, _ = sv._get_kernels("cpu")
    f = sv._Field(x, y, None, sv._codes(rng.integers(0, 20, x.size).astype(np.int32)), prior, None, 4, K)
    step = f.gap / 4.0
    got = np.cumsum(sv._places(f, f.nuc, np.empty(0, np.float32), step))
    pitch = max(4.0 * step, math.sqrt(f.Lx * f.Ly / f.n))
    k = int(f.Lx / pitch)
    px, py = (v.ravel() for v in np.meshgrid((np.arange(k) + 0.5) * f.Lx / k, (np.arange(k) + 0.5) * f.Ly / k))
    on = f.nuc >= 0
    d = np.full(px.size, np.inf)
    for a, b in zip(f.X[on].astype(np.float64), f.Y[on].astype(np.float64)):
        np.minimum(d, np.hypot(px - a, py - b), out=d)
    want = np.cumsum(np.bincount(np.minimum(d / step, sv.FAR).astype(np.int64), minlength=sv.FAR + 1))
    assert abs(got[-1] / want[-1] - 1.0) < 0.05
    far = want > 400
    assert np.abs(got[far] / want[far] - 1.0).max() < 0.1


def test_falling_is_the_nearest_function_that_never_rises():
    v, w = np.zeros(sv.FAR + 1), np.zeros(sv.FAR + 1)
    v[[2, 5, 9, 20]], w[[2, 5, 9, 20]] = (9.0, 2.0, 16.0, 1.0), (10.0, 10.0, 20.0, 10.0)
    got = sv._falling(v, w)
    assert np.all(np.diff(got) <= 0.0)
    assert np.allclose(got[[0, 2, 5, 9, 20, 4000]], [0.9, 0.9, 0.6, 0.6, 0.1, 0.1])  # 2 of 10 and 16 of 20 are pooled
    assert np.all(sv._falling(v, np.zeros(sv.FAR + 1)) == 1.0)


def test_two_claims():
    p, q = (v.ravel() for v in np.meshgrid(np.linspace(0.0, 1.0, 41), np.linspace(0.0, 1.0, 41), indexing="ij"))
    left, other = sv._claimed(p, q), sv._claimed(q, p)
    sure = (p == 1.0) & (q == 1.0)
    assert np.all(left[sure] == 0.5) and np.all((left >= 0.0) & (left <= p + 1e-15))
    assert np.array_equal(left[q == 0.0], p[q == 0.0])
    nobody = (1.0 - p) * (1.0 - q) / np.where(sure, 1.0, 1.0 - p * q)
    assert np.allclose((left + other + nobody)[~sure], 1.0)


def _cells(rng, cells, spacing, inner, outer, radius, core, ground, x0=0.0, first=1):
    x, y, truth, prior = [], [], [], []
    for k in range(cells * cells):
        cx, cy = ((k % cells) + 0.5 + rng.uniform(-0.1, 0.1)) * spacing, ((k // cells) + 0.5 + rng.uniform(-0.1, 0.1)) * spacing
        for n, a, b, seen in ((inner, 0.0, core, True), (outer, core, radius, False)):
            t, r = rng.uniform(0, 2 * np.pi, n), np.sqrt(rng.uniform(a * a, b * b, n))
            x.append(x0 + cx + r * np.cos(t)); y.append(cy + r * np.sin(t))
            truth.append(np.full(n, first + k)); prior.append(np.full(n, first + k if seen else 0))
    side = cells * spacing
    x.append(x0 + rng.uniform(0, side, ground)); y.append(rng.uniform(0, side, ground))
    truth.append(np.zeros(ground, np.int64)); prior.append(np.zeros(ground, np.int64))
    x, y, truth, prior = (np.concatenate(v) for v in (x, y, truth, prior))
    return x, y, rng.integers(0, 30, x.size), truth, prior


def test_reach_ends_where_an_even_ground_begins():
    """Round cells of radius 6 on an even ground, 26 apart: the ground between them stays free."""
    for seed in range(3):
        x, y, g, truth, prior = _cells(np.random.default_rng(seed), 10, 26.0, 50, 80, 6.0, 2.5, 3000)
        r = septum.segment(x, y, g, prior_cell_id=prior, n_threads=2)
        assert 3.5 <= r.diagnostics["reach"] <= 9.5
        assert (r.cell_id[truth > 0] == truth[truth > 0]).mean() > 0.97
        assert (r.cell_id[truth == 0] > 0).mean() < 0.65
        assert r.posterior[r.cell_id > 0].min() > 0.0


def test_reach_without_any_ground_loses_nothing():
    x, y, g, truth, prior = _cells(np.random.default_rng(3), 8, 20.0, 40, 60, 6.0, 2.5, 0)
    r = septum.segment(x, y, g, prior_cell_id=prior, n_threads=2)
    assert (r.cell_id == truth).mean() > 0.99


def test_packed_cells_are_not_cut_at_their_nuclei():
    """Cells of one even density that fill the whole field, with nuclei only a little denser: density stops falling at the
    nuclei, but the cells go on."""
    rng = np.random.default_rng(8)
    side, k, n = 12.0, 12, 24000
    x, y = rng.uniform(0, side * k, n), rng.uniform(0, side * k, n)
    truth = (y // side).astype(np.int64) * k + (x // side).astype(np.int64) + 1
    middle = np.hypot(x % side - side / 2, y % side - side / 2) < 3.0
    more = rng.random(n) < 0.6
    a, r = rng.uniform(0, 2 * np.pi, n), 3.0 * np.sqrt(rng.random(n))
    at = rng.integers(0, k * k, n)
    x = np.r_[x, ((at % k + 0.5) * side + r * np.cos(a))[more]]
    y = np.r_[y, ((at // k + 0.5) * side + r * np.sin(a))[more]]
    truth, prior = np.r_[truth, at[more] + 1], np.r_[np.where(middle, truth, 0), at[more] + 1]
    s = septum.segment(x, y, rng.integers(0, 40, x.size), prior_cell_id=prior, n_threads=2)
    outside = prior == 0
    assert (s.cell_id[outside] == truth[outside]).mean() > 0.8
    assert s.posterior[s.cell_id > 0].min() > 0.0


def test_cells_are_not_cut_at_dense_spots_inside():
    """Most molecules outside of the nuclei stand on small dense spots, each a hill of its own."""
    rng = np.random.default_rng(9)
    x, y, truth, prior = [], [], [], []
    for c in range(49):
        cx, cy = (c % 7 + 0.5) * 34.0, (c // 7 + 0.5) * 34.0
        x.append(cx + rng.normal(0, 1.2, 80)); y.append(cy + rng.normal(0, 1.2, 80)); prior.append(np.full(80, c + 1))
        for t in np.linspace(0, 2 * np.pi, 9)[:-1]:
            x.append(cx + 6.0 * np.cos(t) + rng.normal(0, 0.5, 40)); y.append(cy + 6.0 * np.sin(t) + rng.normal(0, 0.5, 40)); prior.append(np.zeros(40, np.int64))
        truth.append(np.full(400, c + 1))
    x, y, truth, prior = (np.concatenate(v) for v in (x, y, truth, prior))
    s = septum.segment(x, y, rng.integers(0, 40, x.size), prior_cell_id=prior, n_threads=2)
    assert (s.cell_id == truth).mean() > 0.95


def test_outer_molecules_of_large_cells_rank_above_errors_among_small_ones():
    """Small cells beside large ones: the chance is told by what the density around each kind of nuclei says, not by
    distance alone, and it is near the truth for the thin outer part of the large cells."""
    for seed in range(2):
        rng = np.random.default_rng(seed)
        a = _cells(rng, 12, 10.0, 35, 45, 4.2, 2.2, 1200)
        b = _cells(rng, 8, 40.0, 50, 150, 16.0, 4.5, 400, x0=140.0, first=1000)
        x, y, g, truth, prior = (np.concatenate(v) for v in zip(a, b))
        r = septum.segment(x, y, g, prior_cell_id=prior, n_threads=2)
        large = np.arange(x.size) >= a[0].size
        outer = large & (truth > 0) & (prior == 0) & (r.cell_id == truth)
        wrong = ~large & (r.cell_id > 0) & (r.cell_id != truth)
        assert (r.cell_id[large & (prior > 0)] > 0).mean() > 0.99
        assert np.median(r.posterior[outer]) > 0.8
        assert np.median(r.posterior[outer]) > np.median(r.posterior[wrong])


@pytest.mark.parametrize("weighted", [False, True])
def test_posterior_backends_agree(weighted):
    rng = np.random.default_rng(4)
    x, y, g, _, prior = _cells(rng, 5, 14.0, 30, 40, 6.0, 2.5, 150)
    w = rng.integers(1, 4, x.size).astype(float) if weighted else None
    a = septum.segment(x, y, g, prior_cell_id=prior, weights=w, n_threads=1, backend="cpu")
    b = septum.segment(x, y, g, prior_cell_id=prior, weights=w, n_threads=8, backend="cpu")
    c = septum.segment(x, y, g, prior_cell_id=prior, weights=w, n_threads=1, backend="reference")
    for r in (b, c):
        assert np.array_equal(a.cell_id, r.cell_id) and np.array_equal(a.posterior, r.posterior)
    if weighted:
        d = septum.segment(x, y, g, prior_cell_id=prior, weights=8.0 * w, n_threads=1, backend="cpu")
        assert np.array_equal(a.cell_id, d.cell_id) and np.array_equal(a.posterior, d.posterior)
