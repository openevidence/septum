"""Regression test for v0.28.0 batched-slab replay in beam::Sites::through() on deep 3D stacks."""
from __future__ import annotations

import time
import warnings
from pathlib import Path

import numpy as np

import septum


def test_tall_3d_deep_stack_batched_replay_bit_exact_and_fast(tmp_path: Path):
    """Deep 3D stack (5x5x64 = 1,600 cells, 160k tx > 87,381 max_stamps in 1 XY tile -> Sites::replay == True).

    Verifies segment_stream() stays 100% bit-exact with segment() (cell_id & posterior)
    and completes cleanly within bounded time instead of O(L*N) per-plane disk rescanning.
    """
    rng = np.random.default_rng(5564)
    xs, ys, zs, gs = [], [], [], []
    for ix in range(5):
        for iy in range(5):
            cx, cy = 20.0 + ix * 18.0, 20.0 + iy * 18.0
            for iz in range(64):
                cz = 10.0 + iz * 14.0
                xs.append(cx + rng.normal(0.0, 2.5, 100))
                ys.append(cy + rng.normal(0.0, 2.5, 100))
                zs.append(cz + rng.normal(0.0, 2.0, 100))
                gs.append(rng.integers(0, 25, 100, dtype=np.int32))
    x = np.ascontiguousarray(np.concatenate(xs), dtype=np.float64)
    y = np.ascontiguousarray(np.concatenate(ys), dtype=np.float64)
    z = np.ascontiguousarray(np.concatenate(zs), dtype=np.float64)
    g = np.ascontiguousarray(np.concatenate(gs), dtype=np.int32)
    assert x.size == 160_000  # > 87,381 (2 MiB / 24 B) so Sites::replay triggers!

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rm = septum.segment(x, y, g, z=z, n_threads=4)
    assert rm.n_cells >= 1400, f"Expected >= 1400 cells, got {rm.n_cells}"
    assert int(rm.diagnostics.get("layers", 1)) >= 64

    in_d = tmp_path / "in"; in_d.mkdir()
    x.tofile(in_d / "x.f64"); y.tofile(in_d / "y.f64")
    z.tofile(in_d / "z.f64"); g.tofile(in_d / "g.i32")

    t0 = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rs = septum.segment_stream(
            septum.Column(in_d / "x.f64", np.float64),
            septum.Column(in_d / "y.f64", np.float64),
            septum.Column(in_d / "g.i32", np.int32),
            z=septum.Column(in_d / "z.f64", np.float64),
            output=tmp_path / "out",
            scratch=tmp_path / "scr",
            n_threads=4,
        )
    dt = time.perf_counter() - t0
    assert np.array_equal(rm.cell_id, rs.cell_id), "tall-3D stream cell_id drifted from in-memory!"
    assert np.array_equal(rm.posterior, rs.posterior), "tall-3D stream posterior drifted from in-memory!"
    assert dt < 60.0, f"tall-3D stream regressed to {dt:.2f}s (>= 60.0s)"
