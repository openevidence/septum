from __future__ import annotations

import numpy as np
import pytest
import septum
from conftest import make_two_type_fixture


def _make_3d_stack(seed: int = 7, nx: int = 5, ny: int = 5, n_layers: int = 4, m_tx: int = 60):
    rng = np.random.default_rng(seed)
    xs, ys, zs, gs, pr = [], [], [], [], []
    cid = 1
    for i in range(nx):
        for j in range(ny):
            for l in range(n_layers):
                cx, cy, cz = i * 20.0, j * 20.0, l * 10.0
                pts = rng.normal(0.0, 2.5, size=(m_tx, 2))
                zz = cz + rng.normal(0.0, 1.2, size=m_tx)
                xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1]); zs.append(zz)
                ct = (i + j + l) % 4
                gs.append(rng.integers(ct * 8, (ct + 1) * 8, size=m_tx, dtype=np.int32))
                rad = np.hypot(pts[:, 0], pts[:, 1])
                pr.append(np.where((rad < 2.2) & (np.abs(zz - cz) < 1.8), cid, 0).astype(np.int64))
                cid += 1
    return [np.concatenate(v) for v in (xs, ys, zs, gs, pr)]


def test_3d_axial_scale_and_reflection_invariance_prior_and_sf():
    x, y, z, g, pr = _make_3d_stack(seed=7)
    for prior_arg in (pr, None):
        r1 = septum.segment(x, y, g, z=z, prior_cell_id=prior_arg, n_threads=4)
        assert r1.n_cells >= 50
        for z_mult in (0.01, 100.0, -1.0):
            r2 = septum.segment(x, y, g, z=z * z_mult + 50.0, prior_cell_id=prior_arg, n_threads=4)
            assert np.array_equal(r1.cell_id, r2.cell_id)
            assert np.allclose(r1.posterior, r2.posterior, atol=1e-12)


def test_constant_non_dyadic_z_matches_2d_exactly():
    x, y, g, pr, _, _ = make_two_type_fixture(seed=19, n_cells=25, tx_per_cell=70)
    r2d = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    with pytest.warns(UserWarning, match="using 2D segmentation"):
        rcz = septum.segment(x, y, g, z=np.full_like(x, 3.1415926535), prior_cell_id=pr, n_threads=2)
    assert np.array_equal(r2d.cell_id, rcz.cell_id)
    assert np.array_equal(r2d.posterior, rcz.posterior)
    assert rcz.diagnostics["dim"] == 2
