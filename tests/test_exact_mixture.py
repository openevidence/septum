"""The judge of cells without a nucleus: its mixture is the likeliest one, whatever the order of the hills."""

import numpy as np
import pytest

from septum.solver import _falls, _mixed, _more


def _hills(seed: int, n: int, many: int):
    """Ranks among n given cells and likelihood ratios of `many` hills: a third cells, the rest pieces."""
    rng = np.random.default_rng(seed)
    cell = rng.random(many) < 1.0 / 3.0
    rank = np.where(cell, rng.integers(0, n + 1, many), np.floor((n + 1) * rng.beta(1.0, 4.0, many))).astype(np.int64)
    return rank, np.exp(rng.normal(np.where(cell, 0.7, -0.7), 1.0))


@pytest.mark.parametrize("n, many, seed", [(1, 3, 0), (5, 40, 1), (300, 900, 2), (4000, 20000, 3), (30000, 80000, 6)])
def test_no_law_can_add_to_the_mixture(n, many, seed):
    rank, like = _hills(seed, n, many)
    for others in ([], [like * _falls(rank, n, max(n // 3, 1))]):
        chance, fit, found = _mixed(rank, like, n, others)
        assert np.all(np.isfinite(fit)) and fit.min() > 0.0
        assert chance.min() >= 0.0 and chance.max() <= 1.0 + 1e-9
        # At the likeliest mixture the mean of (law / mixture) over the hills is one at most, for every law there is.
        assert _more(rank, n, 1.0 / fit).max() / many <= 1.0 + 1e-8
        for law in (like, *others):
            assert (law / fit).mean() <= 1.0 + 1e-8
        # It is found from any other mixture as well, be it one that cannot make some of the hills at all.
        for start in (found, (np.array([1, n + 1]), np.full(len(others) + 3, 0.2)), (np.array([1]), np.r_[np.zeros(len(others) + 1), 1.0])):
            assert np.log(_mixed(rank, like, n, others, start)[1]).sum() == pytest.approx(np.log(fit).sum(), abs=1e-6 * many)


def test_the_order_of_the_hills_does_not_matter():
    rank, like = _hills(4, 2000, 9000)
    order = np.random.default_rng(5).permutation(rank.size)
    a, b = _mixed(rank, like, 2000, [])[0], _mixed(rank[order], like[order], 2000, [])[0]
    assert np.abs(a[order] - b).max() < 1e-7
