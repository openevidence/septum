"""Molecules that are read several times under other names, and other clumps of random genes, are no cells.

They crowd just as the molecules of small cells do.  In 0.28.0 the question about crowds took them for cells and filled whole
fields of noise with them.  Since 0.28.1 the genes in the crowds have to go together all over the field."""
from __future__ import annotations

import math

import numpy as np
import pytest

import septum


def bursts(seed: int, n: int, density: float, share: float, times: int, apart: float, deep: float = 0.0, genes: int = 300):
    """Even noise; a `share` of its molecules is read `times` over, under random names and about `apart` away."""
    rng = np.random.default_rng(seed)
    side = math.sqrt(n / density)
    at = np.column_stack([rng.uniform(0.0, side, (n, 2)), rng.uniform(0.0, deep, n)])
    again = np.repeat(rng.choice(n, round(share * n), replace=False), times - 1)
    at = np.concatenate([at, at[again] + rng.normal(0.0, apart, (again.size, 3))])
    return at[:, 0], at[:, 1], rng.integers(0, genes, len(at)), at[:, 2] if deep else None


def on_disk(folder, x, y, gene, z=None, nuclei=None):
    columns = {}
    for name, v in dict(x=x, y=y, gene_id=gene, z=z, prior_cell_id=nuclei).items():
        if v is not None:
            v.tofile(folder / name)
            columns[name] = septum.Column(folder / name, v.dtype)
    return septum.segment_stream(**columns, output=folder / "out", n_threads=3)


@pytest.mark.parametrize("deep", [0.0, 40.0])
@pytest.mark.parametrize("seed", range(3))
def test_triplets_of_random_genes(tmp_path, seed, deep):
    x, y, gene, z = bursts(seed, 100000, 5.0 if deep else 0.5, 0.1, 3, 0.17 if deep else 0.4, deep)
    assert septum.segment(x, y, gene, z=z, n_threads=4).n_cells == 0
    assert on_disk(tmp_path, x, y, gene, z).n_cells == 0


@pytest.mark.parametrize("share, times, apart", [(0.2, 2, 0.4), (0.2, 5, 0.2), (0.05, 5, 0.4), (0.2, 3, 0.45)])
def test_other_bursts(share, times, apart):
    for seed in range(2):
        x, y, gene, _ = bursts(seed, 50000, 1.0, share, times, apart)
        assert septum.segment(x, y, gene, n_threads=4).n_cells == 0


def test_bursts_beside_painted_nuclei(tmp_path):
    x, y, gene, _ = bursts(5, 60000, 1.0, 0.1, 3, 0.3)
    row, col = np.floor(y / 20.0).astype(np.int64), np.floor(x / 20.0).astype(np.int64)
    painted = np.where(np.hypot(x % 20.0 - 10.0, y % 20.0 - 10.0) < 4.0, np.maximum(row * 1000 + col, 0) + 1, 0)
    assert septum.segment(x, y, gene, prior_cell_id=painted, n_threads=4).n_cells == 0
    assert on_disk(tmp_path, x, y, gene, nuclei=painted).n_cells == 0


def test_the_same_in_all_three(tmp_path):
    """Small enough for the plain reference: a field of bursts, and thin tissue of four kinds of cells, where the crowds decide."""
    x, y, gene, _ = bursts(1, 6000, 1.0, 0.1, 3, 0.4)
    from test_partial_nuclei import stained

    tissue = stained(0, 12, kinds=4)
    for k, (field, cells) in enumerate((((x, y, gene), False), (tissue[:3], True))):
        folder = tmp_path / str(k)
        folder.mkdir()
        a, b, c = septum.segment(*field, n_threads=4), septum.segment(*field, backend="reference"), on_disk(folder, *field)
        assert (a.n_cells > 150) if cells else (a.n_cells == 0)
        assert (a.diagnostics["evidence"].get("kinship", 0.0) > a.diagnostics["evidence"]["need"]) == cells
        for other in (b, c):
            assert np.array_equal(a.cell_id, other.cell_id) and np.array_equal(a.posterior, other.posterior)
