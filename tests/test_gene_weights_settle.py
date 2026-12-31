"""With thousands of genes and few molecules, the weights of the genes used to swing between two states for ever."""
from __future__ import annotations

import numpy as np
from test_partial_nuclei import stained

import septum
from septum.stream import Column, segment_stream


def test_the_weights_settle():
    """Each gene half learns from the other, so nothing keeps the weights from turning back at every round.  Where they do, they go
    half the way."""
    rounds = []
    for seed in range(4):
        x, y, gene, _, _ = stained(seed, 20, side=24, genes=3000)
        rounds.append(septum.segment(x, y, gene, n_threads=4).diagnostics["phases"]["rounds"])
    assert max(rounds) < 400 and np.median(rounds) < 200


def test_kernels_and_disk_go_the_same_way(tmp_path):
    x, y, gene, _, _ = stained(2, 20, side=16, genes=3000)
    a = septum.segment(x, y, gene, n_threads=3)
    assert 20 < a.diagnostics["phases"]["rounds"] < 400
    b = septum.segment(x, y, gene, n_threads=1, backend="reference")
    assert b.diagnostics["phases"] == a.diagnostics["phases"] and np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)

    def column(name, v):
        v.tofile(tmp_path / name)
        return Column(tmp_path / name, v.dtype)

    c = segment_stream(column("x", x), column("y", y), column("gene", gene), output=tmp_path / "out", n_threads=2)
    assert c.diagnostics["phases"]["rounds"] == a.diagnostics["phases"]["rounds"]
    assert np.array_equal(a.cell_id, c.cell_id) and np.array_equal(a.posterior, c.posterior)
