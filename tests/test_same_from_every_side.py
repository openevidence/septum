"""The same field gives the same cells to the last bit: mirrored, turned, from disk, and with every kernel."""
from __future__ import annotations

import numpy as np
import pytest
from test_partial_nuclei import stained

import septum
from septum import _core
from septum import solver as S
from septum.stream import Column, segment_stream


def same_cells(a, b) -> bool:
    """Whether two labellings differ in the numbers of the cells only."""
    pairs = np.unique(np.stack([a, b]), axis=1).shape[1]
    return pairs == np.unique(a).size == np.unique(b).size


@pytest.mark.parametrize("K", [_core, None])
def test_the_extent_of_an_axis_is_the_same_from_either_end(K):
    """The coordinates are divided by it, so a last bit there redraws the borders of all cells."""
    for seed in range(300):
        rng = np.random.default_rng(seed)
        v = rng.lognormal(3.0, 1.0, int(rng.integers(3, 500))) + rng.uniform(-1e4, 1e4)
        there, back = S._axis(v, K), S._axis(-v, K)
        assert np.array_equal(there[0], back[0]) and there[1:] == back[1:]


@pytest.mark.parametrize("nuclei", [False, True])
def test_mirrored_and_turned_fields(nuclei):
    for seed in range(4):
        x, y, gene, _, nucleus = stained(seed, 25, side=12)
        nucleus = np.where(nucleus % 3 > 0, nucleus, 0) if nuclei else None
        r = septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=4)
        assert r.n_cells > 50
        for u, v in ((-x, y), (x, -y), (-y, x), (y, x)):
            q = septum.segment(u, v, gene, prior_cell_id=nucleus, n_threads=4)
            assert same_cells(r.cell_id, q.cell_id) and np.array_equal(r.posterior, q.posterior)


def test_a_molecule_on_the_reach(monkeypatch, tmp_path):
    """How far a molecule lies is known in single precision, so the reach is compared in single precision, too, by every kernel."""
    x, y, gene, _, nucleus = stained(5, 40)
    nucleus = np.where(nucleus % 2 == 1, nucleus, 0)
    around, radial, far = S._around, S._radial, []

    def note(*a):
        far.append(around(*a))
        return far[-1]

    monkeypatch.setattr(S, "_around", note)
    reach = septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=4).diagnostics["reach"]
    monkeypatch.setattr(S, "_around", around)
    last = far[-1]["far"][far[-1]["live"]]
    step = [r for r in np.unique(last[last > 1.0])]
    edge = float(step[len(step) // 2])                       # a molecule lies exactly there, in single precision
    monkeypatch.setattr(S, "_radial", lambda *a: dict(radial(*a), reach=edge * (1.0 + 1e-9), doubtful=edge * (1.0 + 1e-9)))
    assert np.float32(edge * (1.0 + 1e-9)) == np.float32(edge) and reach > 0.0
    a, b = (septum.segment(x, y, gene, prior_cell_id=nucleus, n_threads=2, backend=backend) for backend in ("cpu", "reference"))
    assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)

    def column(name, v):
        v.tofile(tmp_path / name)
        return Column(tmp_path / name, v.dtype)

    c = segment_stream(column("x", x), column("y", y), column("gene", gene), prior_cell_id=column("nucleus", nucleus), output=tmp_path / "out", n_threads=2)
    assert np.array_equal(a.cell_id, c.cell_id) and np.array_equal(a.posterior, c.posterior)
