"""Depth decisions compare exact local and profile-scaled extrema."""
import numpy as np
import pytest

from septum import reference
from septum.solver import segment_field


def _trial(left, right):
    # One sampled point. Molecules at (0,0) contribute to the depth profile
    # only, those at (2,2) also contribute to the local density. The central
    # and flanking ratios have determinant (n+1)(2n+1)-n(2n+3) = 1, below
    # one rounded ulp of either product. Doubling both counts gives a tie.
    n = 1 << 29
    lo = n, 2 * n + 1
    rows = []
    for rail, sign in enumerate((left, right)):
        hi = (n + 1, 2 * n + 3) if sign else (2 * n, 4 * n + 2)
        for layer in (0, 3, 6):
            local, total = hi if (layer == 3) == (sign >= 0) else lo
            for position, mass in ((2, local), (0, total - local)):
                # Keep individual integer weights in the supported quantization.
                while mass:
                    part = min(mass, 1 << 24)
                    rows.append((position, layer, rail, part))
                    mass -= part
    x, z, g, weight = (np.array(a, dtype=d) for a, d in
                        zip(zip(*rows), (np.float32, np.int32, np.uint8, np.int64)))
    return x, x, z, g, weight, np.array([0, len(x)], dtype=np.int64), 4., 1, 1, 1., 3, 3, 7, np.ones(1), np.ones(1), 4, 3, 1, 2


@pytest.mark.parametrize("backend", ["cpu", "reference"])
def test_strict_cross_products(backend):
    kernel = pytest.importorskip("septum._core") if backend == "cpu" else reference
    for signs, expected in [((1, 1), (1, 0, 0, 0)), ((-1, -1), (0, 1, 0, 0)),
                            ((1, -1), (0, 0, 1, 0)), ((-1, 1), (0, 0, 1, 0)),
                            ((0, 0), (0, 0, 0, 0)), ((0, -1), (0, 0, 0, 0))]:
        assert kernel.depth_votes(*_trial(*signs)) == expected


def test_repeated_exposures_do_not_create_new_cells():
    pytest.importorskip("septum._core")
    rng = np.random.default_rng(432)
    site = np.repeat(np.arange(36), 120)
    rng.normal(size=(36, 2))  # fixed acquisition stream
    xy = 14.0 * np.c_[site % 6, site // 6] + 1.8 * rng.normal(size=(len(site), 2))
    xy -= xy.min(axis=0)
    x, y = np.tile(np.repeat(xy, 2, axis=0), (28, 1)).T.copy()
    gene = np.arange(x.size, dtype=np.int64) % 2
    z = np.repeat(np.linspace(0.0, 1.0, 28), 2 * site.size)
    z[0] = -0.0
    planar = segment_field(x, y, gene, n_threads=2, backend="cpu")
    with pytest.warns(UserWarning):
        actual = segment_field(x, y, gene, z, n_threads=2, backend="cpu")
    assert actual[2]["dim"] == planar[2]["dim"] == 2
    assert actual[2]["n_cells"] == planar[2]["n_cells"] == 36
    np.testing.assert_array_equal(actual[0], planar[0])
    np.testing.assert_array_equal(actual[1], planar[1])
