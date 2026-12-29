from __future__ import annotations

import numpy as np
import pytest
import septum
from septum import _core as K
from septum import reference as R


def test_v0230_half_nuclei_unseeded_recovery_cpu_eq_ref():
    rng = np.random.default_rng(2312)
    G = 120
    Pn = rng.dirichlet(np.full(G // 2, 0.3), 4)
    Pc = rng.dirichlet(np.full(G // 2, 0.3), 4)
    xs, ys, gs, prs = [], [], [], []
    cid = 1
    for ix in range(12):
        for iy in range(12):
            cx = (ix + 0.5) * 24.0 + rng.normal(0.0, 1.0)
            cy = (iy + 0.5) * 24.0 + rng.normal(0.0, 1.0)
            ty = int(rng.integers(0, 4))
            m = max(12, int(rng.poisson(55.0 * rng.gamma(6.0, 1.0 / 6.0))))
            in_n = rng.random(m) < 0.4
            th = rng.uniform(0.0, 2.0 * np.pi, m)
            d = np.where(in_n, 3.0 * np.sqrt(rng.random(m)), np.sqrt(9.0 + (100.0 - 9.0) * rng.random(m)))
            xs.append(cx + d * np.cos(th))
            ys.append(cy + d * np.sin(th))
            gs.append(np.where(in_n, rng.choice(G // 2, m, p=Pn[ty]), G // 2 + rng.choice(G // 2, m, p=Pc[ty])).astype(np.int32))
            give = cid if ((ix + iy) % 2 == 0) else 0
            prs.append(np.where(in_n, give, 0).astype(np.int64))
            cid += 1
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs); pr = np.concatenate(prs)
    r1 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=1, backend="cpu")
    r4 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4, backend="cpu")
    rr = septum.segment(x, y, g, prior_cell_id=pr, n_threads=1, backend="reference")
    assert r1.diagnostics.get("cells_without_nucleus", 0) >= 50
    assert np.array_equal(r1.cell_id, r4.cell_id)
    assert np.array_equal(r1.cell_id, rr.cell_id)
    assert np.allclose(r1.posterior, rr.posterior, atol=1e-6, rtol=1e-6)
