"""Without a stain, RNA between the cells is left out as far as the genes tell that it is not theirs."""
from __future__ import annotations

import sys

import numpy as np
import pytest

import septum
from septum import _core, reference, solver


def tissue(seed, sea, alike=False, per=150, side=14, pitch=14.0, radius=4.5):
    """Round cells of six kinds on a jittered lattice.  RNA of all their genes lies evenly over the field, `sea` times as dense
    as RNA in the cells.  Returns x, y, gene, and the cell of every molecule (0: none)."""
    rng = np.random.default_rng(seed)
    row, col = (v.ravel() for v in np.meshgrid(np.arange(side), np.arange(side)))
    centre = np.c_[row, col] * pitch + rng.normal(0.0, 0.08 * pitch, (side * side, 2))
    cell = np.repeat(np.arange(side * side), per)
    d, turn = radius * np.sqrt(rng.random(cell.size)), rng.uniform(0.0, 2.0 * np.pi, cell.size)
    often = rng.gamma(0.4, 1.0, (6, 60))
    often /= often.sum(axis=1, keepdims=True)
    if alike:
        often[:] = often.mean(axis=0)
    kind = rng.integers(0, 6, side * side)[cell]
    gene = np.minimum((rng.random(cell.size)[:, None] > np.cumsum(often, axis=1)[kind]).sum(axis=1), 59)
    wide = (side + 1) * pitch
    more = int(sea * per / (np.pi * radius ** 2) * wide ** 2)
    x = np.r_[centre[cell, 0] + d * np.cos(turn), rng.uniform(-pitch, wide - pitch, more)]
    y = np.r_[centre[cell, 1] + d * np.sin(turn), rng.uniform(-pitch, wide - pitch, more)]
    gene = np.r_[gene, rng.choice(60, more, p=often.mean(axis=0) / often.mean(axis=0).sum())]
    any_ = rng.permutation(x.size)
    return x[any_], y[any_], gene[any_].astype(np.int32), np.r_[cell + 1, np.zeros(more, dtype=np.int64)][any_]


@pytest.mark.parametrize("per", [40, 150, 600])
def test_rna_between_the_cells_is_left_out(per):
    x, y, gene, cell = tissue(1, 0.3, per=per)
    r = septum.segment(x, y, gene, n_threads=4)
    called = r.cell_id > 0
    assert called[cell > 0].mean() > 0.9 and called[cell == 0].mean() < 0.87
    told = r.diagnostics["between_cells"]
    assert told["confirmed"] > 0.9 and abs(told["left_out"] - (~called).mean()) < 0.02
    assert np.all(r.posterior[~called] == 0.0) and np.all(r.posterior[called] > 0.0)


@pytest.mark.parametrize("sea, alike, least, most", [(0.0, False, 0.0, 0.45), (0.3, True, 0.35, 0.65)])
def test_nothing_is_left_out_without_evidence(sea, alike, least, most):
    """All RNA is the cells' own; or there is RNA between them, but all cells have the same genes, so that nothing can tell."""
    x, y, gene, cell = tissue(1, sea, alike)
    r = septum.segment(x, y, gene, n_threads=4)
    told = r.diagnostics["between_cells"]
    assert told["left_out"] == 0.0 and least <= told["confirmed"] <= most
    assert (r.cell_id > 0)[cell > 0].all()


def test_unit_and_order_do_not_matter():
    x, y, gene, _ = tissue(2, 0.3)
    a = septum.segment(x, y, gene, n_threads=4)
    b = septum.segment(1000.0 * x, 1000.0 * y, gene, n_threads=1)
    assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)
    any_ = np.random.default_rng(0).permutation(x.size)
    c = septum.segment(x[any_], y[any_], gene[any_], n_threads=4)
    assert np.array_equal(a.cell_id[any_] > 0, c.cell_id > 0)
    for other in (b, c):
        assert a.diagnostics["between_cells"]["confirmed"] == other.diagnostics["between_cells"]["confirmed"]


def test_how_much_is_confirmed():
    rng = np.random.default_rng(0)
    most = rng.lognormal(0.0, 1.0, 400)
    noise = rng.normal(0.0, 0.2, 400) * most
    for truth in (0.0, 0.25, 0.5, 1.0, 1.9):
        # More than all that was suspected is all of it, however sure the genes are.
        share, spread = solver._confirmed(truth * most + noise, most)
        assert abs(share - min(truth, 1.0)) < 0.04 and spread < 0.05
    share, spread = solver._confirmed(rng.normal(0.0, 1.0, 400), rng.normal(0.0, 1.0, 400))
    assert 0.2 < share < 0.8 and spread > 0.2
    for none in (np.zeros(0), np.zeros(5), np.ones(1), -most):
        assert solver._confirmed(none, none)[0] == pytest.approx(0.5)


def test_what_is_called_gives_the_greatest_f1_to_be_expected():
    rng = np.random.default_rng(0)
    for _ in range(200):
        own, mass = rng.beta(*rng.uniform(0.3, 4.0, 2), 50), rng.exponential(1.0, 50)
        f1 = lambda bar: 2.0 * (own * mass)[own >= bar].sum() / (mass[own >= bar].sum() + (own * mass).sum())
        bar = solver._least(own, mass)
        assert bar <= 0.5 and f1(bar) == pytest.approx(max(f1(b) for b in own))


def some_hills(seed):
    rng = np.random.default_rng(seed)
    n, hills, genes = int(rng.integers(5, 1200)), int(rng.integers(1, 40)), int(rng.integers(1, 30))
    top = np.round(rng.uniform(0.0, 30.0, (hills, 3)), 1) * [1.0, 1.0, seed % 3 == 0]
    alive = rng.random(hills) < 0.9
    hill = rng.integers(0, hills, n).astype(np.int32)
    hill[~alive[hill] | (rng.random(n) < 0.1)] = -1
    gene, mark = rng.integers(0, genes, n).astype(np.int32), rng.integers(0, 8, n).astype(np.uint8)
    low = rng.integers(0, solver.GRAIN + 1, n).astype(np.int32)
    mass = np.empty(0) if seed % 2 else np.clip(np.rint(rng.lognormal(0.0, 1.5, n) * 256.0), 1.0, 2.0 ** 24) / 256.0
    held = np.bincount(gene, weights=mass if mass.size else None, minlength=genes).astype(np.float64)
    return top, alive, (gene, hill, mark, low, mass), held


@pytest.mark.parametrize("seed", range(12))
def test_kernels_equal_the_reference_in_any_order(seed):
    top, alive, rows, held = some_hills(seed)
    near = _core.near_points(top, alive, solver.AROUND, 3)
    assert np.array_equal(near, reference.near_points(top, alive, solver.AROUND, 1))
    ask = np.nonzero(near[:, 0] >= 0)[0]
    rest = (near, ask, held, solver.GRAIN, 256.0 if rows[-1].size else 1.0)
    want = reference.foreign_rna(*rows, *rest, 1)
    any_ = np.random.default_rng(seed).permutation(rows[0].size)
    for part, threads in ((rows, 1), (rows, 5), ([v[any_] if v.size else v for v in rows], 3)):
        for a, b in zip(_core.foreign_rna(*part, *rest, threads), want):
            assert np.array_equal(a, b)


@pytest.mark.parametrize("K", [_core, reference])
def test_kernels_refuse_what_does_not_fit(K):
    top, alive, rows, held = some_hills(2)
    near = K.near_points(top, alive, 6, 1)
    ask = np.nonzero(near[:, 0] >= 0)[0]
    good = [*rows, near, ask, held, solver.GRAIN, 256.0, 1]
    K.foreign_rna(*good)
    gene, hill, mark, low, mass = rows
    for at, bad in ((0, gene[:-1]), (0, gene + held.size), (1, hill + alive.size), (2, mark + 8), (3, low + solver.GRAIN + 1), (3, low - solver.GRAIN - 1),
                    (4, mass[:-1]), (5, near + alive.size), (6, ask + alive.size), (6, ask - alive.size), (8, 0), (9, 0.0), (10, 0)):
        with pytest.raises(ValueError):
            K.foreign_rna(*good[:at], bad, *good[at + 1:])
    for bad in ((top[:, :2].copy(), alive, 6, 1), (top, alive[:-1], 6, 1), (top, alive, 0, 1), (top, alive, 6, 0)):
        with pytest.raises(ValueError):
            K.near_points(*bad)


def test_stretches_hold_what_is_needed_once():
    rng = np.random.default_rng(0)
    for _ in range(60):
        n, hills = int(rng.integers(20, 3000)), int(rng.integers(2, 60))
        begin, wide = rng.integers(0, n, hills), rng.integers(1, max(n // int(rng.integers(3, 40)), 2), hills)
        hill = np.full(n, -1)
        for h in range(hills):
            free = np.nonzero(hill[begin[h]:begin[h] + wide[h]] < 0)[0]
            hill[begin[h] + rng.choice(free, min(free.size, 30), replace=False)] = h
        on = np.nonzero(hill >= 0)[0]
        first, last = np.full(hills, n), np.full(hills, -1)
        np.minimum.at(first, hill[on], on)
        np.maximum.at(last, hill[on], on)
        near = _core.near_points(np.c_[rng.uniform(0.0, 9.0, (hills, 2)), np.zeros(hills)], last >= 0, 6, 1)
        ask, seen = np.nonzero(near[:, 0] >= 0)[0], []
        for parts, some in solver._stretches(n, int(rng.integers(1, n + 1)), (first, last), near, ask):
            rows = np.concatenate([np.arange(i, j) for i, j in parts])
            assert np.all(np.diff(rows) > 0) and np.isin(np.nonzero(np.isin(hill, np.r_[some, near[some].ravel()]) & (hill >= 0))[0], rows).all()
            seen.append(some)
        assert np.array_equal(np.sort(np.concatenate(seen)), ask) if seen else not ask.size


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
@pytest.mark.parametrize("counted", [False, True])
def test_from_disk_the_same(tmp_path, counted):
    """With a few cells far away, whose neighbors lie at the other end of the file."""
    x, y, gene, _ = tissue(3, 0.3)
    far = (x < 25.0) & (y < 25.0)
    x, y, gene = np.r_[x, x[far] + 900.0], np.r_[y, y[far] + 700.0], np.r_[gene, gene[far]]
    values = dict(x=x, y=y, gene=gene)
    if counted:
        values["count"] = np.random.default_rng(0).integers(1, 5, x.size).astype(np.float64)
    for name, v in values.items():
        v.tofile(tmp_path / name)
    column = {name: septum.Column(tmp_path / name, v.dtype) for name, v in values.items()}
    a = septum.segment(x, y, gene, weights=values.get("count"), n_threads=2)
    b = septum.segment_stream(column["x"], column["y"], column["gene"], weights=column.get("count"), output=tmp_path / "out", n_threads=3)
    assert a.diagnostics["between_cells"]["left_out"] > 0.05
    assert a.diagnostics["between_cells"] == b.diagnostics["between_cells"]
    assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)
