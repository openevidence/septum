"""A cell without a nucleus is called only where the RNA itself shows cells."""

import numpy as np
import pytest

import septum


def even_tissue_beside_noise(seed, wide=220.0, spacing=11.0, radius=3.5):
    """RNA spread evenly over a square.  In its left half nuclei are given, and other genes prevail in them than around
    them; its right half holds the same genes without any order."""
    rng = np.random.default_rng(seed)
    n = int(wide * wide)
    x, y = rng.uniform(0, wide, (2, n))
    i, j = (x // spacing).astype(int), (y // spacing).astype(int)
    near = np.hypot(x - (i + 0.5) * spacing, y - (j + 0.5) * spacing) < radius
    gene = np.where(rng.random(n) < np.where(near, 0.7, 0.3), rng.integers(0, 40, n), rng.integers(40, 100, n))
    noise = x > wide / 2
    return x, y, np.where(noise, rng.permutation(gene), gene), np.where(near & ~noise, i * 1000 + j + 1, 0)


@pytest.mark.parametrize("seed", range(3))
def test_nuclei_vouch_only_for_themselves(seed):
    x, y, gene, nuclei = even_tissue_beside_noise(seed)
    assert septum.segment(x, y, gene).n_cells == 0  # the RNA alone shows no cell
    cells = np.asarray(septum.segment(x, y, gene, prior_cell_id=nuclei).cell_id)
    given, called = np.unique(nuclei[nuclei > 0]), np.unique(cells[cells > 0])
    assert np.isin(given, called).all()
    assert np.isin(called, given).all()
