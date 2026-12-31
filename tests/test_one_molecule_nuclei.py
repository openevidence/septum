"""Nuclei given by a single molecule each, long ways to the top along the depth, and sums that do not depend on the threads."""
from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import septum
from septum import _core, reference, solver as S


def cells(n_given: int, n_bare: int, rna: int, seed: int = 0):
    """Round cells on a grid with about `rna` molecules each; of the first, one molecule in the middle is the nucleus."""
    rng = np.random.default_rng(seed)
    x, y, gene, nucleus = [], [], [], []
    for k in range(n_given + n_bare):
        cx, cy = 14.0 * (k % 6), 14.0 * (k // 6)
        m = rng.poisson(rna)
        r, a = 5.0 * np.sqrt(rng.random(m)), rng.uniform(0.0, 2.0 * np.pi, m)
        x.append(np.r_[cx, cx + r * np.cos(a)])
        y.append(np.r_[cy, cy + r * np.sin(a)])
        gene.append(rng.integers(0, 60, m + 1))
        nucleus.append(np.r_[k + 1 if k < n_given else 0, np.zeros(m, dtype=np.int64)])
    return np.concatenate(x), np.concatenate(y), np.concatenate(gene).astype(np.int32), np.concatenate(nucleus).astype(np.int64)


def test_large_cells_with_one_molecule_as_nucleus_come_to_an_end():
    """The likeliest share of the RNA in the nucleus is then zero, which the search for it can come near to but never reach."""
    code = f"import sys; sys.path.insert(0, {str(__import__('pathlib').Path(__file__).parent)!r}); from test_one_molecule_nuclei import cells; import septum; " \
           "x, y, g, p = cells(20, 4, 2500); print(septum.segment(x, y, g, prior_cell_id=p, n_threads=2).n_cells)"
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert done.returncode == 0, done.stderr
    assert int(done.stdout) == 24


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
def test_one_molecule_nuclei_are_the_same_in_every_engine(tmp_path):
    x, y, gene, nucleus = cells(17, 1, 2200)
    a = septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=2)
    b = septum.segment(x, y, gene, prior_cell_id=nucleus, backend="reference")
    columns = {}
    for name, v in dict(x=x, y=y, gene=gene, prior=nucleus).items():
        v.tofile(tmp_path / name)
        columns[name] = septum.Column(tmp_path / name, v.dtype)
    c = septum.segment_stream(columns["x"], columns["y"], columns["gene"], prior_cell_id=columns["prior"], output=tmp_path / "out", n_threads=2)
    for other in (b, c):
        assert np.array_equal(a.cell_id, other.cell_id) and np.array_equal(a.posterior, other.posterior)


@pytest.mark.parametrize("held", [1.0, 2.0, 1000.0, 2002.0, 5000.0, 1e6])
def test_how_often_a_nucleus_is_seen(held):
    """If every nucleus holds one molecule, larger cells show theirs more often, in proportion to what they hold."""
    sizes = held * np.array([1.0, 1.5, 2.0])
    seen = S._seen(np.array([1.0, 0.5, 1.0]), sizes)
    assert np.isfinite(seen).all() and (seen > 0.0).all() and (seen <= 1.0).all()
    if held >= 1000.0:
        assert np.allclose(seen / seen[0], sizes / sizes[0], rtol=2e-3)


def test_a_long_way_to_the_top_along_the_depth():
    """However far from the middle a molecule lies, it is the cell's as long as the way from it to the middle only goes up."""
    n = 129
    hill = np.maximum(200.0 - 3.0 * np.abs(np.arange(n) - n // 2), 0.0)
    assert np.array_equal(np.nonzero(S._sheet_z_keep_rz(hill, hill, 0.5, n // 2))[0], np.arange(n // 2 + 1))


def test_a_stretch_needs_two_ends():
    one = np.zeros(4, dtype=np.int32), np.ones(4, dtype=np.bool_), np.arange(4.0)
    with pytest.raises(ValueError):
        _core.owner_depths(*one, 1, 1, 1, 1)
    a, b = (S._middles(K, *one[:2], one[2], 1, 2, 2, 1) for K in (_core, reference))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
def test_weights_add_up_alike_with_any_number_of_threads(tmp_path):
    """More molecules than one part of the sums holds, with weights, and cells without a nucleus to decide about."""
    x, y, gene, nucleus = cells(80, 40, 2400, seed=3)
    of = np.cumsum(np.hypot(x % 14.0, y % 14.0) == 0.0)          # every cell begins with the molecule in its middle
    middle = np.hypot((x + 7.0) % 14.0 - 7.0, (y + 7.0) % 14.0 - 7.0) < 2.0
    nucleus = np.where(middle & (of <= 80), of, 0)
    w = np.random.default_rng(4).choice([0.3, 1.0, 1.7, 2.9], x.size)
    assert x.size > 1 << 18
    columns = {}
    for name, v in dict(x=x, y=y, gene=gene, prior=nucleus, weights=w).items():
        v.tofile(tmp_path / name)
        columns[name] = septum.Column(tmp_path / name, v.dtype)
    a = septum.segment(x, y, gene, prior_cell_id=nucleus, weights=w, n_threads=4)
    assert a.diagnostics["cells_without_nucleus"] > 0
    for threads in (1, 4):
        b = septum.segment_stream(columns["x"], columns["y"], columns["gene"], prior_cell_id=columns["prior"], weights=columns["weights"],
                                  output=tmp_path / str(threads), n_threads=threads)
        assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)
