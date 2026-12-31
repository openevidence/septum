"""Nuclei may be given in one part of a field only, or for some of the cells.  The others are found by what the given ones teach."""
from __future__ import annotations

import math
import sys

import numpy as np
import pytest

import septum
from septum import _core, reference
from septum import solver as S


def stained(seed: int, per: int, side: int = 16, genes: int = 60, kinds: int = 1):
    """Cells twelve apart that hold `per` molecules on the average.  In the nucleus in the middle its genes are met four times as
    often as beside it.  With several `kinds` of cells, half of the RNA that is not nuclear is of genes that one kind alone has:
    where cells hold so few molecules that the votes are silent, this is what tells them from random clumps (since 0.28.1).
    Returns x, y, gene, cell and nucleus."""
    rng = np.random.default_rng(seed)
    row, col = np.divmod(np.arange(side * side), side)
    mx, my = 12.0 * col + rng.normal(0.0, 1.5, row.size), 12.0 * row + rng.normal(0.0, 1.5, row.size)
    cell = np.repeat(np.arange(row.size), rng.poisson(per * rng.gamma(4.0, 0.25, row.size)))
    turn, far = rng.uniform(0.0, 2.0 * np.pi, cell.size), 6.0 * np.sqrt(rng.random(cell.size))
    nuclear = rng.random(cell.size) < np.where(far < 3.0, 0.6, 0.15)
    gene = np.where(nuclear, rng.integers(0, genes // 3, cell.size), rng.integers(genes // 3, genes, cell.size))
    if kinds > 1:
        kind, own = rng.integers(0, kinds, row.size), (genes - genes // 3) // 2 // kinds
        mark = ~nuclear & (rng.random(cell.size) < 0.5)
        gene = np.where(mark, genes // 3 + kind[cell] * own + rng.integers(0, own, cell.size), gene)
    return mx[cell] + far * np.cos(turn), my[cell] + far * np.sin(turn), gene, cell + 1, np.where(far < 3.0, cell + 1, 0)


def agreement(called: np.ndarray, true: np.ndarray) -> float:
    """F1 over the molecules; every called cell goes with one true cell."""
    both = (called > 0) & (true > 0)
    pair, many = np.unique(np.stack([called[both], true[both]]), axis=1, return_counts=True)
    seen, right = (set(), set()), 0
    for k in np.argsort(-many, kind="stable"):
        if pair[0, k] not in seen[0] and pair[1, k] not in seen[1]:
            seen[0].add(pair[0, k]), seen[1].add(pair[1, k])
            right += many[k]
    return 2.0 * right / ((called > 0).sum() + (true > 0).sum())


def noise_beside(seed: int, per: int, kinds: int = 1):
    """The same tissue, but on the right even noise with the same genes."""
    x, y, gene, cell, nucleus = stained(seed, per, kinds=kinds)
    rng, right = np.random.default_rng(100 + seed), x > np.median(x)
    x[right], y[right] = rng.uniform(np.median(x), x.max(), right.sum()), rng.uniform(y.min(), y.max(), right.sum())
    gene[right] = rng.permutation(gene[right])
    return x, y, gene, np.where(right, 0, nucleus), right


@pytest.mark.parametrize("per", [40, 12, 5])
def test_one_side_without_nuclei(per):
    """Down to five molecules in a cell, the cells beside the stain are found, too, if there are several kinds and enough of them."""
    x, y, gene, cell, nucleus = stained(0, per, side=32 if per == 5 else 16, kinds=4)
    right, middle = x > np.median(x), x > np.median(x) + 12.0
    r = septum.segment(x, y, gene, prior_cell_id=np.where(right, 0, nucleus), n_threads=4)
    assert agreement(np.where(middle, r.cell_id, 0), np.where(middle, cell, 0)) > 0.55
    told = r.diagnostics["without_nuclei"]
    assert 0.35 < told["hills"] < 0.65 and told["cells"] > 0.95 and told["alike"]
    assert r.diagnostics["nuclei_given"] > 0.85      # of the cells where nuclei are given, all have one


@pytest.mark.parametrize("per", [40, 12, 5])
def test_noise_without_nuclei_holds_no_cells(per, monkeypatch):
    called = lambda r, right: np.unique(r.cell_id[right & (r.cell_id > 0)]).size
    x, y, gene, nucleus, right = noise_beside(0, per, kinds=4)
    far = right & (x > np.median(x) + 12.0)
    assert called(septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=4), far) <= 2
    if per == 12:                                  # it is the votes there that say so
        monkeypatch.setattr(S, "_beyond", lambda *_: True)
        assert called(septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=4), far) > 20


def test_tissue_and_noise_without_nuclei():
    """Where noise prevails beside the stain, the votes there are not alike as a whole.  Only the tissue in it holds cells."""
    x, y, gene, cell, nucleus = stained(3, 40, side=20)
    rng = np.random.default_rng(3)
    wide, n = x.max(), 3 * x.size
    x, y = np.r_[x, rng.uniform(wide + 20.0, 4.0 * wide, n)], np.r_[y, rng.uniform(0.0, y.max(), n)]
    gene, cell = np.r_[gene, rng.permutation(np.resize(gene, n))], np.r_[cell, np.zeros(n, dtype=np.int64)]
    stain = np.r_[nucleus, np.zeros(n, dtype=np.int64)] * (x < 0.6 * wide)
    r = septum.segment(x, y, gene, prior_cell_id=stain, n_threads=4)
    beside, glass = (x > 0.6 * wide + 12.0) & (x < wide + 6.0), x > wide + 30.0
    assert agreement(np.where(beside, r.cell_id, 0), np.where(beside, cell, 0)) > 0.5
    assert np.unique(r.cell_id[glass & (r.cell_id > 0)]).size <= 2
    assert not r.diagnostics["without_nuclei"]["alike"]


@pytest.mark.parametrize("per, least", [(40, 0.45), (12, 0.35)])
def test_one_nucleus_in_ten(per, least):
    got = []
    for seed in range(3):
        x, y, gene, cell, nucleus = stained(seed, per, kinds=4)
        r = septum.segment(x, y, gene, prior_cell_id=np.where(nucleus % 10 == 1, nucleus, 0), n_threads=4)
        got.append(agreement(r.cell_id, cell))
        assert "without_nuclei" not in r.diagnostics
    assert np.mean(got) > least


def test_half_of_the_nuclei():
    """The count of the cells without a given nucleus is about right, and so are the cells."""
    for per in (40, 8):
        x, y, gene, cell, nucleus = stained(1, per, kinds=4)
        some = np.random.default_rng(0).permutation(np.arange(1, 257))[:128]
        r = septum.segment(x, y, gene, prior_cell_id=np.where(np.isin(nucleus, some), nucleus, 0), n_threads=4)
        assert 0.3 < r.diagnostics["nuclei_given"] < 0.6
        assert agreement(r.cell_id, cell) > 0.65


def test_how_far_flat_cells_go():
    """RNA that thins out towards the border, and genes that are met in the nucleus: hills that rise where these genes are end where the
    nucleus does.  How far the cell goes is read from the hills of density."""
    for seed in range(2):
        rng = np.random.default_rng(seed)
        row, col = np.divmod(np.arange(81), 9)
        mx, my = 30.0 * col + rng.normal(0.0, 3.0, 81), 30.0 * row + rng.normal(0.0, 3.0, 81)
        cell = np.repeat(np.arange(81), rng.poisson(600.0 * rng.gamma(9.0, 1.0 / 9.0, 81)))
        dx, dy = rng.normal(0.0, 9.0, (2, cell.size))
        inside = np.hypot(dx, dy) < 5.0
        gene = np.where(rng.random(cell.size) < np.where(inside, 0.6, 0.1), rng.integers(0, 20, cell.size), rng.integers(20, 60, cell.size))
        r = septum.segment(mx[cell] + dx, my[cell] + dy, gene, prior_cell_id=np.where(inside, cell + 1, 0), n_threads=4)
        assert (r.cell_id == cell + 1)[~inside].mean() > 0.75 and r.diagnostics["reach"] > 13.0


def test_nuclei_of_single_molecules():
    """Nuclei that hold one molecule each tell no width.  The RNA does, if it shows any cells."""
    x, y, gene, cell, nucleus = stained(0, 8, kinds=4)
    single = np.zeros_like(nucleus)
    first = np.unique(nucleus, return_index=True)[1]
    single[first] = nucleus[first]
    r = septum.segment(x, y, gene, prior_cell_id=single, n_threads=4)
    assert r.n_cells > 180 and agreement(r.cell_id, cell) > 0.7
    x, y, gene, _, nucleus = stained(0, 3)
    first = np.unique(nucleus, return_index=True)[1]
    assert septum.segment(x[first], y[first], gene[first], prior_cell_id=nucleus[first], n_threads=4).n_cells == 0


def test_parts_do_not_matter(monkeypatch):
    """Long columns are read part by part, to save memory.  How they are cut changes no last bit."""
    x, y, gene, _, nucleus = stained(6, 25)
    nucleus = np.where((nucleus % 2 == 1) & (x < np.median(x) + 30.0), nucleus, 0)
    weight = np.random.default_rng(6).choice([0.5, 1.0, 2.0], x.size)
    for w in (None, weight):
        a = septum.segment(x, y, gene, prior_cell_id=nucleus, weights=w, n_threads=3)
        with monkeypatch.context() as patch:
            patch.setattr(S, "_parts", lambda n: [slice(i, min(i + 397, n)) for i in range(0, n, 397)])
            b = septum.segment(x, y, gene, prior_cell_id=nucleus, weights=w, n_threads=3)
        assert a.n_cells > 100 and np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)
        assert a.diagnostics["nuclei_given"] == b.diagnostics["nuclei_given"]


def test_unit_order_and_kernels_do_not_matter():
    x, y, gene, _, nucleus = stained(2, 30, side=10)
    nucleus = np.where(x > np.median(x), 0, nucleus)
    a, any_ = septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=4), np.random.default_rng(0).permutation(x.size)
    b = septum.segment(0.001 * x[any_], 0.001 * y[any_], gene[any_], prior_cell_id=nucleus[any_], n_threads=1)
    assert a.n_cells > 80 and a.n_cells == b.n_cells and np.array_equal(a.cell_id[any_] > 0, b.cell_id > 0)
    assert np.unique(np.stack([a.cell_id[any_], b.cell_id]), axis=1).shape[1] == np.unique(b.cell_id).size
    c = septum.segment(x, y, gene, prior_cell_id=nucleus, backend="reference")
    assert np.array_equal(a.cell_id, c.cell_id) and np.array_equal(a.posterior, c.posterior)


@pytest.mark.filterwarnings("ignore:Axial .* using 2D segmentation:UserWarning")   # both say so where the depth has no layers
@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
@pytest.mark.parametrize("case", ["left", "left, deep", "tenth", "noise", "weights"])
def test_disk_says_the_same(tmp_path, case):
    x, y, gene, _, nucleus = stained(4, 12, kinds=4)
    if case == "noise":
        x, y, gene, nucleus, _ = noise_beside(4, 12)
    elif case == "tenth":
        nucleus = np.where(nucleus % 10 == 1, nucleus, 0)
    else:
        nucleus = np.where(x > np.median(x), 0, nucleus)
    z = np.random.default_rng(0).uniform(0.0, 10.0, x.size) if case == "left, deep" else None
    w = np.random.default_rng(1).integers(1, 4, x.size).astype(np.float64) if case == "weights" else None
    a = septum.segment(x, y, gene, z=z, weights=w, prior_cell_id=nucleus, n_threads=4)
    columns = {}
    for name, v in dict(x=x, y=y, gene=gene, z=z, weights=w, prior=nucleus).items():
        if v is not None:
            v.tofile(tmp_path / name)
            columns[name] = septum.Column(tmp_path / name, v.dtype)
    b = septum.segment_stream(columns["x"], columns["y"], columns["gene"], z=columns.get("z"), weights=columns.get("weights"),
                              prior_cell_id=columns["prior"], output=tmp_path / "out", n_threads=4)
    assert a.n_cells > 50 and np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)
    for name in ("nuclei_given", "without_nuclei", "reach", "width"):
        assert a.diagnostics.get(name) == b.diagnostics.get(name)


@pytest.mark.parametrize("share", [0.9, 0.3, 0.05])
def test_places_without_nuclei(share):
    """Hardly any is found where chance alone leaves nuclei out, and all of it where a whole side has none."""
    by_chance, beside = [], []
    for seed in range(8):
        rng = np.random.default_rng(seed)
        top = np.column_stack([rng.uniform(0.0, 40.0, (1600, 2)), np.zeros(1600)])
        alive, right, given = rng.random(1600) < 0.9, top[:, 0] > 20.0, rng.random(1600) < share
        by_chance.append(S._unlit(_core, 2, top, alive, alive & given).mean())
        dark = S._unlit(_core, 2, top, alive, alive & given & ~right)
        beside.append(dark[top[:, 0] < 12.0].mean())
        assert dark[right & alive].mean() > 0.97 and not dark[~alive].any()
        if seed == 0:
            assert np.array_equal(dark, S._unlit(reference, 1, top, alive, alive & given & ~right))
            assert not S._unlit(_core, 2, top, alive, np.zeros(1600, dtype=np.bool_)).any()
    assert np.mean(by_chance) < 0.03 and np.mean(beside) < 0.03


@pytest.mark.parametrize("share", [0.05, 0.3, 0.8])
def test_how_often_a_nucleus_is_seen(share):
    """The likeliest share is found, although cells without a molecule in the nucleus are not among those given."""
    rng = np.random.default_rng(6)
    held = 1 + rng.poisson(4.0 * rng.gamma(2.0, 0.5, 20000))
    nuclear = rng.binomial(held, share)
    nuclear, held = nuclear[nuclear > 0].astype(np.float64), held[nuclear > 0].astype(np.float64)
    seen = S._seen(nuclear, held)
    found = 1.0 - (1.0 - seen[0]) ** (1.0 / held[0])
    assert found == pytest.approx(share, rel=0.05) and np.allclose(seen, 1.0 - (1.0 - found) ** held)
    worth = lambda s: float((nuclear * np.log(s) + (held - nuclear) * np.log1p(-s) - np.log1p(-((1.0 - s) ** held))).sum())
    assert worth(found) >= max(worth(0.98 * found), worth(min(1.02 * found, 1.0 - 1e-9)))


def test_how_often_a_nucleus_is_seen_at_the_ends():
    with np.errstate(all="raise", under="ignore"):
        for nuclear, held in (([1.0], [1.0]), ([3.0, 2.0], [3.0, 2.0]), ([1.0, 1.0, 1.0], [1.0, 5.0, 50.0]), ([0.2, 0.0], [0.4, 0.1]), ([1e7], [3e7])):
            seen = S._seen(np.array(nuclear), np.array(held))
            assert np.all((seen > 0.0) & (seen <= 1.0))


def test_genes_that_the_nuclei_teach():
    rng = np.random.default_rng(7)
    inside, beside = rng.poisson(200.0, 300), rng.poisson(200.0, 300)
    assert np.abs(S._taught(inside, beside, inside + beside)).max() < 0.05        # no gene is nuclear: nothing is taught
    inside[:100] = rng.poisson(600.0, 100)
    far = np.where(np.arange(300) >= 290, 10**6, 0)                              # ten genes that other cells hold
    lean = S._taught(inside, beside, inside + beside + far)
    assert lean[:100].min() > 0.3 and lean[100:].max() < 0.1 and np.abs(lean[290:]).max() < 0.03


@pytest.mark.parametrize("case", range(30))
def test_near_count_and_near_mean_equal_their_reference(case):
    rng = np.random.default_rng(case)
    n = int(rng.integers(1, 250))
    at = np.column_stack([rng.uniform(0.0, rng.choice([1.0, 40.0, 1000.0]), n), rng.uniform(0.0, rng.choice([1e-9, 6.0, 1000.0]), n), rng.uniform(0.0, 3.0, n) * (case % 3 == 0)])
    if case % 4 == 0:
        at = np.floor(at)                                 # many at the same distance
    at[: n // 2] += rng.choice([0.0, 1e3, 1e6])           # far apart, with nothing in between
    point, ask, value = rng.random(n) < rng.choice([0.05, 0.4, 1.0]), rng.permutation(n)[: n // 2 + 1], rng.normal(size=(n, 2))
    k, most, far = int(rng.choice([1, 2, 16])), int(rng.choice([1, 6, 10**9])), rng.choice([0.0, 1e-3, 1.0, 9.0, 1e4, 1e13, math.inf], ask.size)
    assert np.array_equal(_core.near_mean(at, value, point, ask, k, 3), reference.near_mean(at, value, point, ask, k, 1))
    assert np.array_equal(_core.near_count(at, point, ask, far, most, 3), reference.near_count(at, point, ask, far, most, 1))


def test_near_count_refuses_what_is_wrong():
    at, on = np.zeros((4, 3)), np.ones(4, dtype=np.bool_)
    for K in (_core, reference):
        for bad in ((at[:, :2], on, np.arange(4), np.ones(4), 1, 1), (at, on[:3], np.arange(4), np.ones(4), 1, 1), (at, on, np.arange(4), np.ones(3), 1, 1),
                    (at, on, np.array([4]), np.ones(1), 1, 1), (at, on, np.array([-1]), np.ones(1), 1, 1), (at, on, np.arange(4), np.ones(4), 0, 1), (at, on, np.arange(4), np.ones(4), 1, 0)):
            with pytest.raises((ValueError, TypeError)):
                K.near_count(*bad)
