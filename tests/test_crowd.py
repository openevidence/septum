"""Where the density alone is silent, molecules of different genes that lie closer together than those around them tell of cells."""
from __future__ import annotations

import itertools
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from test_rna_between_cells import tissue

import septum
from septum import _core, reference, solver


def thin(seed, side=14, per=6):
    """Six molecules in every cell: too few for the density to tell."""
    return tissue(seed, 0.1, per=per, side=side)


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_thin_tissue_is_found(seed):
    x, y, gene, cell = thin(seed)
    r = septum.segment(x, y, gene, n_threads=4)
    told, size = r.diagnostics["evidence"], int(cell.max())
    assert told["crowd"] > told["need"] + 10.0 and told["log_e"] == pytest.approx(told["crowd"] - told["need"])
    assert size <= r.n_cells < 1.5 * size
    assert (r.cell_id > 0)[cell > 0].mean() > 0.75
    both = np.zeros((r.n_cells + 1, size + 1), dtype=np.int64)
    np.add.at(both, (r.cell_id, cell), 1)
    assert both[1:, 1:].max(axis=1).sum() > 0.9 * both[1:, 1:].sum()  # what shares a cell came from one cell


@pytest.mark.parametrize("seed", range(6))
def test_no_cells_in_noise(seed):
    """Even noise; molecules that were read three times under other names; and tissue in a blurred image."""
    rng = np.random.default_rng(seed)
    x, y, gene, _ = thin(seed, side=30)
    a, b, g = rng.uniform(0.0, 400.0, x.size), rng.uniform(0.0, 300.0, x.size), rng.permutation(gene)
    assert septum.segment(a, b, g, n_threads=4).n_cells == 0
    more = np.repeat(rng.choice(x.size, x.size // 10, replace=False), 2)
    near = rng.normal(0.0, 0.2, (2, more.size))
    assert septum.segment(np.r_[a, a[more] + near[0]], np.r_[b, b[more] + near[1]], np.r_[g, rng.choice(gene, more.size)], n_threads=4).n_cells == 0
    assert septum.segment(*np.stack([x, y]) + rng.normal(0.0, 6.0, (2, x.size)), gene, n_threads=4).n_cells == 0


def test_one_gene_is_no_witness():
    x, y, gene, _ = thin(0)
    assert septum.segment(x, y, np.zeros_like(gene), n_threads=4).n_cells == 0


def test_unit_and_order_do_not_matter():
    x, y, gene, _ = thin(1)
    a, any_ = septum.segment(x, y, gene, n_threads=4), np.random.default_rng(0).permutation(x.size)
    b = septum.segment(1000.0 * x[any_], 1000.0 * y[any_], gene[any_], n_threads=1)
    assert a.n_cells == b.n_cells > 0
    assert np.array_equal(a.cell_id[any_] > 0, b.cell_id > 0)
    assert np.unique(np.stack([a.cell_id[any_], b.cell_id]), axis=1).shape[1] == np.unique(b.cell_id).size


def test_strips_and_the_reference_say_the_same(monkeypatch):
    """The field is read from disk in strips.  However they are cut, nothing changes, and the plain kernels agree."""
    x, y, gene, _ = thin(2, side=10)
    a = septum.segment(x, y, gene, n_threads=4)
    whole = solver._Field.blocks
    monkeypatch.setattr(solver._Field, "blocks", lambda f: (tuple(None if v is None else v[i:i + 61] for v in rows) for rows in whole(f) for i in range(0, f.n, 61)))
    b = septum.segment(x, y, gene, n_threads=4)
    c = septum.segment(x, y, gene, backend="reference")
    assert a.n_cells > 50
    for other in (b, c):
        assert np.array_equal(a.cell_id, other.cell_id) and np.array_equal(a.posterior, other.posterior)


@pytest.mark.filterwarnings("ignore:Axial .* using 2D segmentation:UserWarning")   # both say so where the depth has no layers
@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
@pytest.mark.parametrize("deep", [False, True])
def test_disk_says_the_same(tmp_path, deep):
    x, y, gene, _ = thin(3)
    z = np.random.default_rng(0).uniform(0.0, 10.0, x.size) if deep else None
    a = septum.segment(x, y, gene, z=z, n_threads=4)
    columns = {}
    for name, v in dict(x=x, y=y, gene=gene, z=z).items():
        if v is not None:
            v.tofile(tmp_path / name)
            columns[name] = septum.Column(tmp_path / name, v.dtype)
    b = septum.segment_stream(columns["x"], columns["y"], columns["gene"], z=columns.get("z"), output=tmp_path / "out", n_threads=4)
    assert a.n_cells > 100 and a.diagnostics["evidence"] == b.diagnostics["evidence"]
    assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)


@pytest.mark.parametrize("case", range(24))
def test_neighbors_equals_its_reference(case):
    rng = np.random.default_rng(case)
    n, k, lanes, step = int(rng.integers(5, 500)), int(rng.integers(1, 60)), int(rng.integers(1, 12)), 4
    x, y = (rng.uniform(0.0, rng.uniform(5.0, 40.0), n).astype(np.float32) for _ in range(2))
    if case % 3 == 0:                                     # bins: many places at the same distance
        x, y = np.floor(x), np.floor(y)
    if case % 5 == 0:                                     # places with several molecules
        x[:n // 3], y[:n // 3] = x[n // 3:2 * (n // 3)], y[n // 3:2 * (n // 3)]
    x, y, gene = x - x.min(), y - y.min(), rng.integers(0, 8, n).astype(np.int32)
    wide, high = float(x.max()), float(y.max())
    gap = math.sqrt(max(wide * high, 1.0) / n)
    px, reach = gap / 2.0, float(rng.choice([4.0, 8.0, 16.0])) * gap if case % 4 else float(rng.integers(3, 12))
    rows, cols = (-(-(int((v + px) / px) + 1) // step) for v in (high, wide))
    table = rng.integers(-60000, 700000, (64, lanes)).astype(np.int32)
    gain, seen = np.zeros((2, rows, cols, lanes), dtype=np.int16), np.zeros((2, 64), dtype=np.int64)
    told = reference.neighbors(x, y, gene, wide, high, gap, reach, px, step, 0, rows, k, table, 709, gain[0], seen[0], 1)
    cuts, any_, asked = np.unique(np.r_[0, rng.integers(0, rows + 1, 2), rows]), rng.permutation(n), 0
    for first, last in zip(cuts[:-1], cuts[1:]):          # in strips, each with the molecules in reach, in any order
        near = any_[(y[any_] > first * step * px - px - reach) & (y[any_] < last * step * px + reach)]
        asked += _core.neighbors(x[near], y[near], gene[near], wide, high, gap, reach, px, step, first, last, k, table, 709, gain[1], seen[1], 1 + case % 5)
    assert asked == told and np.array_equal(gain[0], gain[1]) and np.array_equal(seen[0], seen[1])


@pytest.mark.parametrize("case", range(16))
def test_pairs_equals_its_reference(case):
    rng = np.random.default_rng(case)
    n, k, step, G = int(rng.integers(20, 1500)), int(rng.integers(1, 60)), 4, int(rng.integers(6, 30))
    x, y = (rng.uniform(0.0, rng.uniform(5.0, 60.0), n).astype(np.float32) for _ in range(2))
    if case % 3 == 0:
        x, y = np.floor(x), np.floor(y)
    x, y, gene = x - x.min(), y - y.min(), np.minimum(rng.geometric(0.1, n), G).astype(np.int32) - 1
    wide, high = float(x.max()), float(y.max())
    gap = math.sqrt(max(wide * high, 1.0) / n) * float(rng.choice([0.5, 1.0]))
    px, reach, names = gap / 2.0, 16.0 * gap, G - case % 2 * 2
    rows, cols = (-(-(int((v + px) / px) + 1) // step) for v in (high, wide))
    law = np.rint(1024.0 * np.exp(-9.0 * (np.arange(64) / 64.0) ** 2)).astype(np.int32)
    root, axes, score, none, no = rng.random(names), rng.normal(size=(2, names)), rng.normal(size=(names, names)), np.empty(0), np.empty(0, dtype=np.int64)
    near, more, told = np.zeros((2, names, names), dtype=np.int64), np.zeros((2, names), dtype=np.int64), np.zeros((2, (rows + 7) // 8, (cols + 7) // 8, 2))
    reference.pairs(x, y, gene, wide, high, gap, reach, px, step, 0, rows, k, rows, cols, law, names, near[0], more[0], none, none, none, none, 1)
    reference.pairs(x, y, gene, wide, high, gap, reach, px, step, 0, rows, k, rows, cols, law, names, no, no, score, root, axes, told[0], 1)
    cuts, any_ = np.unique(np.r_[0, 8 * rng.integers(0, rows // 8 + 1, 2), rows]), rng.permutation(n)
    for first, last in zip(cuts[:-1], cuts[1:]):          # in strips, each with the molecules in reach, in any order
        at = any_[(y[any_] > first * step * px - px - reach) & (y[any_] < last * step * px + reach)]
        rest = x[at], y[at], gene[at], wide, high, gap, reach, px, step, first, last, k, rows, cols, law, names
        _core.pairs(*rest, near[1], more[1], none, none, none, none, 1 + case % 5)
        _core.pairs(*rest, no, no, score, root, axes, told[1], 1 + case % 5)
    assert near[0].any() and np.array_equal(near[0], near[1]) and np.array_equal(more[0], more[1]) and np.array_equal(told[0], told[1])


def _laws(rng, labels, ways):
    prior = rng.random(labels) + 0.01
    return np.exp(np.arange(1 << 15) / -1024.0), prior / prior.sum(), 2.0 ** -rng.integers(1, 9, ways).astype(np.float64)


@pytest.mark.parametrize("case", range(16))
def test_regions_equals_its_reference(case):
    rng = np.random.default_rng(case)
    rows, cols, lanes = (int(v) for v in rng.integers(1, (60, 60, 7)))
    gain = np.minimum(rng.normal(rng.uniform(-30.0, 30.0), rng.uniform(1.0, 400.0), (rows, cols, lanes)), 709.0).astype(np.int16)
    first = int(rng.integers(0, lanes))
    strengths = int(rng.integers(1, lanes - first + 1))
    fall, prior, change = _laws(rng, strengths + 1, 3)
    shift = np.array([0, 21, 42], dtype=np.int64)
    for weight in (np.empty(0), rng.random(9) * (rng.random(9) < 0.7)):
        noise = np.ones((2, rows, cols))
        a = _core.regions(gain, first, strengths, fall, prior, change, shift, weight, noise[0], 1 + case % 6)
        b = reference.regions(gain, first, strengths, fall, prior, change, shift, weight, noise[1], 1)
        assert all(np.array_equal(u, v) for u, v in zip(a, b)) and np.array_equal(noise[0], noise[1])


@pytest.mark.parametrize("shift", [0, 1, 3])
def test_regions_sums_over_all_divisions(shift):
    """Against a list of all ways to give noise or tissue to every square, to their parents, and so on."""
    rng = np.random.default_rng(shift)
    gain = rng.integers(-1500, 700, (2, 3, 1)).astype(np.int16)
    fall, prior, change = _laws(rng, 2, 1)
    noise = np.empty((2, 3))
    nats, twos, rest = _core.regions(gain, 0, 1, fall, prior, change, np.array([shift], dtype=np.int64), np.ones(1), noise, 1)
    nodes, parent, below = [], {}, [(i + shift, j + shift) for i in range(2) for j in range(3)]
    leaves = [(0, c) for c in below]
    nodes += leaves
    floor = 0
    while floor < 3 or len(below) > 1:
        above = sorted({(i >> 1, j >> 1) for i, j in below})
        parent.update({(floor, (i, j)): (floor + 1, (i >> 1, j >> 1)) for i, j in below})
        nodes += [(floor + 1, c) for c in above]
        below, floor = above, floor + 1
    total, silent = 0.0, np.zeros(6)
    for labels in itertools.product((0, 1), repeat=len(nodes)):
        label = dict(zip(nodes, labels))
        p = prior[label[nodes[-1]]]
        for node, up in parent.items():
            p *= change[0] * prior[label[node]] + (1.0 - change[0]) * (label[node] == label[up])
        p *= math.exp(sum(int(g) for g, node in zip(gain.ravel(), leaves) if label[node]) / 1024.0)
        total += p
        silent += p * np.array([label[node] == 0 for node in leaves])
    assert nats[0] / 1024.0 + twos[0] * math.log(2.0) + math.log(rest[0]) == pytest.approx(math.log(total), abs=1e-9)
    assert noise.ravel() == pytest.approx(silent / total, abs=1e-9)


def test_wrong_support_is_refused():
    v, g, table = np.zeros(4, dtype=np.float32), np.zeros(4, dtype=np.int32), np.zeros((8, 2), dtype=np.int32)
    for K in (_core, reference):
        gain, seen = np.zeros((2, 2, 2), dtype=np.int16), np.zeros(8, dtype=np.int64)
        for bad in (dict(k=0), dict(gap=0.0), dict(last=3), dict(seen=seen[:4]), dict(gene=g[:2])):
            told = dict(X=v, Y=v, gene=g, Lx=1.0, Ly=1.0, gap=1.0, reach=4.0, px=0.5, step=4, first=0, last=2, k=2, table=table, most=709, gain=gain, seen=seen, threads=1) | bad
            with pytest.raises(ValueError):
                K.neighbors(*told.values())
        fall, half = np.ones(4), np.full(3, 1.0 / 3.0)
        for bad in (dict(strengths=3), dict(prior=half[:2]), dict(weight=half), dict(weight=half[:1])):
            told = dict(gain=gain, first=0, strengths=2, fall=fall, prior=half, change=np.full(1, 0.25), shift=np.zeros(1, dtype=np.int64), weight=np.empty(0), noise=np.empty((0, 0)), threads=1) | bad
            with pytest.raises(ValueError):
                K.regions(*told.values())


def test_the_number_of_cells_lies_in_the_middle_of_two():
    """Hills fall in number with the square of their width.  Two rulers foretell two numbers; the cells are cut so that theirs lies between."""
    number = lambda width: width ** -2.0
    for a, b in ((1.0, 1.0), (1.0, 3.0), (3.0, 1.0), (1e-30, 1e-28), (2.0, 1e9)):
        width = solver._between_rulers(a, b)
        assert number(width) == pytest.approx((number(a) + number(b)) / 2.0)
        assert min(a, b) * (1.0 - 1e-12) <= width <= min(a, b) * math.sqrt(2.0) * (1.0 + 1e-12)
    assert solver._between_rulers(0.0, 1.0) == solver._between_rulers(1.0, 0.0) == 0.0


def test_what_only_the_ruler_looked_at_finds_no_cells(monkeypatch):
    """The ruler looks for its crest far below the spacing.  What evidence it meets there does not make a landscape a tissue."""
    looked = []

    def entry(f, width, deep, defer=True):
        k = round(math.log(width / f.gap) / math.log(solver.STEP))
        looked.append(k)
        if k > 14:
            return None
        evidence = 30.0 if k < 0 else {9: 50.0, 10: 100.0, 11: 40.0}.get(k, 0.0)
        return [evidence, 1.0, 1.0 / width, evidence, None]

    monkeypatch.setattr(solver, "_open_scan_entry", entry)
    monkeypatch.setattr(solver, "_scan_envelope", lambda f, s: 1e9 if s < 20.0 * f.gap else 0.0)
    monkeypatch.setattr(solver, "_spatial_ok", lambda f, s, layers: True)
    s, ruler, body, _ = solver._scan(SimpleNamespace(gap=1.0), False)
    assert min(looked) < 0 and s > 4.0 and ruler < 1.0
    assert not body
