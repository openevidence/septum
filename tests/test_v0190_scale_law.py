"""Regression, invariance, and CPU/reference parity tests for the v0.19.0
zero-constant valley-margin scale law J(w) = E(w) * (w / w_Emax)^max(0, 2*low/pairs - 1)
(preserved in guided mode via _l5b_border_width in v0.21.0+)."""
from __future__ import annotations

import numpy as np
import septum
from conftest import adjusted_rand_score


def _make_subcellular_foci_colony(nx: int = 6, ny: int = 6, seed: int = 1901):
    """Build separated large cells (spaced 42 um apart) where each cell contains 4 tight
    sub-cellular RNA granules (sigma=0.65 um at +/-5.2 um), diffuse cytoplasm (sigma=4.5 um),
    and a central nuclear seed (r <= 3.5 um)."""
    rng = np.random.default_rng(seed)
    xs, ys, gs, truth, prior = [], [], [], [], []
    offsets = np.array([[-5.2, -5.2], [5.2, -5.2], [-5.2, 5.2], [5.2, 5.2]], dtype=np.float64)
    cid = 1
    for i in range(nx):
        for j in range(ny):
            cx, cy = i * 42.0, j * 42.0
            pts_n = rng.normal(0.0, 1.4, size=(80, 2))
            xs.append(cx + pts_n[:, 0]); ys.append(cy + pts_n[:, 1])
            gs.append(rng.integers(0, 60, size=80, dtype=np.int32))
            truth.append(np.full(80, cid, dtype=np.int64))
            prior.append(np.full(80, cid, dtype=np.int64))
            for ox, oy in offsets:
                pts = rng.normal(0.0, 0.65, size=(120, 2))
                xs.append(cx + ox + pts[:, 0]); ys.append(cy + oy + pts[:, 1])
                gs.append(rng.integers(0, 60, size=120, dtype=np.int32))
                truth.append(np.full(120, cid, dtype=np.int64))
                prior.append(np.zeros(120, dtype=np.int64))
            pts_c = rng.normal(0.0, 4.5, size=(120, 2))
            xs.append(cx + pts_c[:, 0]); ys.append(cy + pts_c[:, 1])
            gs.append(rng.integers(0, 60, size=120, dtype=np.int32))
            truth.append(np.full(120, cid, dtype=np.int64))
            prior.append(np.zeros(120, dtype=np.int64))
            cid += 1
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(gs),
        np.concatenate(truth),
        np.concatenate(prior),
    )


def test_v0190_subcellular_foci_whole_cell_scale_rescue():
    """Guided L5b valley-margin scale must preserve whole-cell reach across sub-cellular RNA foci."""
    x, y, g, truth, prior = _make_subcellular_foci_colony(nx=6, ny=6, seed=1901)
    res = septum.segment(x, y, g, prior_cell_id=prior, n_threads=2)
    ari = adjusted_rand_score(truth, res.cell_id)
    assert res.n_cells == 36, f"expected 36 whole cells, got {res.n_cells} (width={res.diagnostics.get('width')})"
    assert ari >= 0.95, f"expected whole-cell ARI >= 0.95, got {ari:.4f} (n_cells={res.n_cells})"


def test_v0190_scale_law_exact_symmetries_and_reference_parity():
    """Exact rot90, mirror_x, shift invariances AND CPU == reference.py bit-parity on standing-apart cells."""
    x, y, g, _, prior = _make_subcellular_foci_colony(nx=5, ny=5, seed=1902)
    r0 = septum.segment(x, y, g, prior_cell_id=prior, backend="cpu", n_threads=2)
    r_ref = septum.segment(x, y, g, prior_cell_id=prior, backend="reference", n_threads=1)
    assert np.array_equal(r0.cell_id, r_ref.cell_id)
    assert np.allclose(r0.posterior, r_ref.posterior, atol=1e-6)

    r_rot = septum.segment(-y, x, g, prior_cell_id=prior, n_threads=2)
    r_mx = septum.segment(x.max() - x, y, g, prior_cell_id=prior, n_threads=2)
    r_sh = septum.segment(x + 41.3, y - 27.9, g, prior_cell_id=prior, n_threads=2)
    assert adjusted_rand_score(r0.cell_id, r_rot.cell_id) == 1.0
    assert adjusted_rand_score(r0.cell_id, r_mx.cell_id) == 1.0
    assert adjusted_rand_score(r0.cell_id, r_sh.cell_id) == 1.0
