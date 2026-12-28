from __future__ import annotations

import numpy as np
import pytest
import septum
from septum import _core as K
from septum import reference as R


def test_v0230_nuclear_tops_cpu_eq_ref_and_edge_cases():
    rng = np.random.default_rng(2310)
    n, nh, G = 4000, 60, 45
    gene = rng.integers(0, G, n, dtype=np.int32)
    hill = rng.integers(0, nh, n, dtype=np.int32)
    nuclear = rng.random(n) < 0.35
    top = rng.random(n) < 0.45
    mass = rng.uniform(0.5, 2.5, n).astype(np.float64)

    for m_arr in (np.empty(0, dtype=np.float64), mass):
        c1 = K.nuclear_tops(gene, hill, nuclear, top, m_arr, nh, 1)
        c4 = K.nuclear_tops(gene, hill, nuclear, top, m_arr, nh, 4)
        rf = R.nuclear_tops(gene, hill, nuclear, top, m_arr, nh, 1)
        assert np.array_equal(c1, c4)
        assert np.allclose(c1, rf, atol=1e-11, rtol=1e-11)

    # Empty top & zero-weight gene edge cases
    z_top = np.zeros(n, dtype=np.bool_)
    assert np.all(K.nuclear_tops(gene, hill, nuclear, z_top, np.empty(0, dtype=np.float64), nh, 2) == 0.0)
    zero_m = np.where(gene == 0, 0.0, 1.0).astype(np.float64)
    c0 = K.nuclear_tops(gene, hill, nuclear, top, zero_m, nh, 2)
    r0 = R.nuclear_tops(gene, hill, nuclear, top, zero_m, nh, 1)
    assert np.all(np.isfinite(c0)) and np.allclose(c0, r0, atol=1e-11, rtol=1e-11)

    # Invalid arguments raise ValueError cleanly (zero UB under ASan+UBSan)
    with pytest.raises(ValueError):
        K.nuclear_tops(gene, hill, nuclear, top, np.empty(0, dtype=np.float64), nh, 0)
    with pytest.raises(ValueError):
        K.nuclear_tops(np.array([-1], np.int32), np.array([0], np.int32), np.array([True]), np.array([True]), np.empty(0, np.float64), 2, 1)
    with pytest.raises(ValueError):
        K.nuclear_tops(np.array([0], np.int32), np.array([5], np.int32), np.array([True]), np.array([True]), np.empty(0, np.float64), 2, 1)


def test_v0230_missed_fit_cpu_eq_ref_and_singular_edges():
    rng = np.random.default_rng(2311)
    nh = 400
    look = rng.normal(0.0, 1.0, (nh, 3))
    spread = look.std(0)
    X = np.ascontiguousarray(np.column_stack([np.ones(nh), (look - look.mean(0)) / spread]), dtype=np.float64)
    p_cell = 1.0 / (1.0 + np.exp(-(1.2 * look[:, 0] + 0.8 * look[:, 1] + 0.6 * look[:, 2])))
    has = rng.random(nh) < 0.5 * p_cell
    count = np.maximum(1.0, rng.poisson(0.25, int(has.sum())) + 1.0).astype(np.float64)

    c1, q1 = K.missed_fit(X, has, count, 1)
    c4, q4 = K.missed_fit(X, has, count, 4)
    rf, qr = R.missed_fit(X, has, count, 1)
    assert np.array_equal(c1, c4) and q1 == q4
    assert abs(q1 - qr) < 1e-6
    assert np.allclose(c1, rf, atol=1e-6, rtol=1e-6)

    # Constant-look singular matrix, all-has, and zero-has edge cases
    X_sing = np.column_stack([np.ones(40), np.zeros((40, 3))]).astype(np.float64)
    has_s = np.arange(40) < 20
    cs, qs = K.missed_fit(X_sing, has_s, np.ones(20, dtype=np.float64), 2)
    assert np.all(np.isfinite(cs)) and 0.0 < qs <= 1.0
    ca, qa = K.missed_fit(X_sing, np.ones(40, dtype=np.bool_), np.ones(40, dtype=np.float64), 2)
    assert np.all(ca == 0.0) and qa == 1.0
    cz, qz = K.missed_fit(X_sing, np.zeros(40, dtype=np.bool_), np.empty(0, dtype=np.float64), 2)
    assert np.all(cz == 0.0) and qz == 1.0

    with pytest.raises(ValueError):
        K.missed_fit(X, has, count, 0)
    with pytest.raises(ValueError):
        K.missed_fit(X, has, np.ones(1, dtype=np.float64), 1)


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
