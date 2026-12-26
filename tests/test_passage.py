"""Equivalence of ordered density passes under tiling, ties and a large address space."""
from __future__ import annotations

import numpy as np

from septum import _core, reference
from septum.solver import _kernel


def _args(x, y, z, h, w, levels, weights):
    side = 64.0
    nx, ny = 1 + w // 64, 1 + h // 64
    start, idx = _core.cell_sort(x, y, side, nx, ny)
    return (
        x[idx], y[idx], z[idx], (idx % 2).astype(np.uint8), weights[idx] if weights.size else weights,
        start, side, nx, ny, 1.0, h, w, levels, _kernel(2.0), _kernel(1.0), 2.0, 256.0 if weights.size else 1.0,
    )


def test_passes_with_large_separation():
    # Translating four disjoint corners apart inserts only zero pixels.
    # The relative order of the contributing raster positions is unchanged.
    rng = np.random.default_rng(31)
    n = 8000
    a, b = np.arange(n) % 2, np.arange(n) // 2 % 2
    x, y = rng.integers(0, 64, (2, n)) / 4.0 + 4.0
    z = rng.integers(3, size=n, dtype=np.int32)
    weights = rng.integers(1, 512, n, dtype=np.int64)

    def corners(h, w):
        return _args((x + a * (w - 24)).astype('f'), (y + b * (h - 24)).astype('f'), z, h, w, 3, weights)

    expected = reference.passes(*corners(97, 83))
    assert expected[0] > 0
    # 2,459,791,593 sites; the direct raster would overflow a signed int32.
    assert _core.passes(*corners(30011, 27321), threads=3) == expected


def test_passes_weight_order_and_ties():
    rng = np.random.default_rng(193)
    n = 2**17 + 561
    x, y = np.full((2, n), 58.0, dtype=np.float32)
    x[-561:], y[-561:] = rng.integers(0, 128, (2, 561)) / 64.0 + 57.0
    z = np.zeros(n, dtype=np.int32)
    weights = np.full(n, 2**24, dtype=np.int64)
    weights[-561:] = rng.integers(1, 24, 561)
    args = _args(x, y, z, 113, 121, 1, weights)
    assert _core.passes(*args) == reference.passes(*args)

    # Equal height, equal distance, many local optima. Neighbor order matters.
    y, x = np.mgrid[:33, :531].astype('f')
    z = np.zeros(x.size, dtype=np.int32)
    args = _args(x.ravel(), y.ravel(), z, 33, 531, 1, np.empty(0, np.int64))
    expected = reference.passes(*args)
    assert _core.passes(*args) == _core.passes(*args, threads=2) == expected


def test_passes_multiband_rolling_frontier():
    # L = 48 exceeds rolling_depth so multi-band rolling sweep and vertical
    # z-seam contact stitching are exercised directly against reference.passes.
    rng = np.random.default_rng(2026)
    h, w, levels = 18, 20, 48
    xs, ys, zs = [], [], []
    for iz in (6, 15, 23, 25, 34, 42):
        for iy in (5, 12):
            for ix in (5, 14):
                pts = rng.normal(0.0, [1.2, 1.2, 1.5], (25, 3))
                xs.append(np.clip(ix + pts[:, 0], 0.5, w - 0.5))
                ys.append(np.clip(iy + pts[:, 1], 0.5, h - 0.5))
                zs.append(np.clip(np.rint(iz + pts[:, 2]), 0, levels - 1))
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.float32)
    z = np.concatenate(zs).astype(np.int32)
    args = _args(x, y, z, h, w, levels, np.empty(0, np.int64))
    expected = reference.passes(*args)
    assert expected[0] > 0
    assert _core.passes(*args, threads=1) == _core.passes(*args, threads=4) == expected
