"""Regression, invariance, and CPU/reference parity tests for the v0.19.0
zero-constant valley-margin scale law J(w) = E(w) * (w / w_Emax)^max(0, 2*low/pairs - 1)."""
from __future__ import annotations

import numpy as np
import septum
from conftest import adjusted_rand_score


def _make_subcellular_foci_colony(nx: int = 6, ny: int = 6, seed: int = 1901):
    """Build separated large cells (spaced 42 um apart) where each cell contains 4 tight
    sub-cellular RNA granules (sigma=0.65 um at +/-5.2 um) plus diffuse cytoplasm (sigma=4.5 um).
    Raw E(w) peaks at the sub-cellular granule scale (~2.95 um -> 144 cells, ARI 0.39 on v0.18.0),
    whereas valley-margin scale compensation locks onto the whole-cell scale (~6.3 um -> 36 cells, ARI 1.00)."""
    rng = np.random.default_rng(seed)
    xs, ys, gs, truth = [], [], [], []
    offsets = np.array([[-5.2, -5.2], [5.2, -5.2], [-5.2, 5.2], [5.2, 5.2]], dtype=np.float64)
    cid = 1
    for i in range(nx):
        for j in range(ny):
            cx, cy = i * 42.0, j * 42.0
            for ox, oy in offsets:
                pts = rng.normal(0.0, 0.65, size=(140, 2))
                xs.append(cx + ox + pts[:, 0])
                ys.append(cy + oy + pts[:, 1])
                gs.append(rng.integers(0, 60, size=140, dtype=np.int32))
                truth.append(np.full(140, cid, dtype=np.int64))
            pts_c = rng.normal(0.0, 4.5, size=(140, 2))
            xs.append(cx + pts_c[:, 0])
            ys.append(cy + pts_c[:, 1])
            gs.append(rng.integers(0, 60, size=140, dtype=np.int32))
            truth.append(np.full(140, cid, dtype=np.int64))
            cid += 1
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), np.concatenate(truth)


def test_v0190_subcellular_foci_whole_cell_scale_rescue():
    """Sub-cellular RNA foci inside separated cells must coalesce to whole cells (fails on v0.18.0)."""
    x, y, g, truth = _make_subcellular_foci_colony(nx=6, ny=6, seed=1901)
    res = septum.segment(x, y, g, n_threads=2)
    ari = adjusted_rand_score(truth, res.cell_id)
    assert 30 <= res.n_cells <= 44, f"expected ~36 whole cells, got {res.n_cells} (width={res.diagnostics.get('width')})"
    assert ari >= 0.95, f"expected whole-cell ARI >= 0.95, got {ari:.4f} (n_cells={res.n_cells})"


def test_v0190_scale_law_exact_symmetries_and_reference_parity():
    """Exact rot90, mirror_x, shift invariances AND CPU == reference.py bit-parity on standing-apart cells."""
    x, y, g, _ = _make_subcellular_foci_colony(nx=5, ny=5, seed=1902)
    r0 = septum.segment(x, y, g, backend="cpu", n_threads=2)
    r_ref = septum.segment(x, y, g, backend="reference", n_threads=1)
    assert np.array_equal(r0.cell_id, r_ref.cell_id)
    assert np.allclose(r0.posterior, r_ref.posterior, atol=1e-6)

    r_rot = septum.segment(-y, x, g, n_threads=2)
    r_mx = septum.segment(x.max() - x, y, g, n_threads=2)
    r_sh = septum.segment(x + 41.3, y - 27.9, g, n_threads=2)
    assert adjusted_rand_score(r0.cell_id, r_rot.cell_id) == 1.0
    assert adjusted_rand_score(r0.cell_id, r_mx.cell_id) == 1.0
    assert adjusted_rand_score(r0.cell_id, r_sh.cell_id) == 1.0
