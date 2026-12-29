from __future__ import annotations
import warnings

import numpy as np
import pytest
from conftest import adjusted_rand_score

import septum
from conftest import canonicalize


def _make_sym_tissue(seed: int = 11, nx: int = 6, ny: int = 6, m_tx: int = 90, G: int = 24):
    rng = np.random.default_rng(seed)
    xs, ys, gs, pr = [], [], [], []
    cid = 1
    for i in range(nx):
        for j in range(ny):
            cx, cy = i * 16.0 + rng.uniform(-1.0, 1.0), j * 16.0 + rng.uniform(-1.0, 1.0)
            pts = rng.normal(0.0, 2.4, size=(m_tx, 2))
            xs.append(cx + pts[:, 0]); ys.append(cy + pts[:, 1])
            ct = (i + j) % 4
            p_g = np.full(G, 0.2); p_g[ct * (G // 4) : (ct + 1) * (G // 4)] = 3.0
            p_g /= p_g.sum()
            gs.append(rng.choice(G, size=m_tx, p=p_g).astype(np.int32))
            rad = np.hypot(pts[:, 0], pts[:, 1])
            pr.append(np.where(rad < 2.2, cid, 0).astype(np.int64))
            cid += 1
    x = np.concatenate(xs); y = np.concatenate(ys); g = np.concatenate(gs); p = np.concatenate(pr)
    perm = rng.permutation(x.size)
    return x[perm], y[perm], g[perm], p[perm], G


def test_exact_symmetries_and_thread_determinism():
    x, y, g, pr, G = _make_sym_tissue(seed=11)
    rng = np.random.default_rng(12)

    r1 = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=1)
    r4 = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
    assert np.array_equal(r1.cell_id, r4.cell_id)
    assert np.allclose(r1.posterior, r4.posterior, atol=1e-15)
    base = canonicalize(r1.cell_id)
    assert r1.assigned_fraction > 0.7

    # Translation
    rt = septum.segment(x + 1.23e5, y - 4.56e4, g, prior_cell_id=pr, backend="cpu")
    assert np.array_equal(base, canonicalize(rt.cell_id))

    # Scale 100x and 0.01x
    for sf in (100.0, 0.01):
        rs = septum.segment(x * sf, y * sf, g, prior_cell_id=pr, backend="cpu")
        assert np.array_equal(base, canonicalize(rs.cell_id))

    # 37 deg rotation (grid discretization may flip <1% border transcripts; ARI >= 0.97)
    ang = np.deg2rad(37.0)
    rx = x * np.cos(ang) - y * np.sin(ang)
    ry = x * np.sin(ang) + y * np.cos(ang)
    rr = septum.segment(rx, ry, g, prior_cell_id=pr, backend="cpu")
    assert float(adjusted_rand_score(base, rr.cell_id)) >= 0.97

    # Row permutation (exact)
    perm = rng.permutation(len(x))
    inv = np.argsort(perm)
    rp = septum.segment(x[perm], y[perm], g[perm], prior_cell_id=pr[perm], backend="cpu")
    assert np.array_equal(base, canonicalize(rp.cell_id[inv]))

    # Gene-ID permutation (exact)
    gperm = rng.permutation(G).astype(np.int32)
    rg = septum.segment(x, y, gperm[g], prior_cell_id=pr, backend="cpu")
    assert np.array_equal(base, canonicalize(rg.cell_id))

    # Prior-ID relabeling (exact)
    up = np.unique(pr[pr > 0])
    lut = np.zeros(int(pr.max()) + 1, dtype=np.int32)
    lut[up] = rng.permutation(up) + 1000
    rpr = septum.segment(x, y, g, prior_cell_id=lut[pr], backend="cpu")
    assert np.array_equal(base, canonicalize(rpr.cell_id))

    # All-zero prior equals None prior (exact)
    sf_none = septum.segment(x, y, g, prior_cell_id=None, backend="cpu")
    sf_zero = septum.segment(x, y, g, prior_cell_id=np.zeros_like(pr), backend="cpu")
    assert np.array_equal(sf_none.cell_id, sf_zero.cell_id)
    assert np.array_equal(sf_none.posterior, sf_zero.posterior)


@pytest.mark.parametrize("pitch", [0.1, 0.5], ids=["pixel", "bin"])
@pytest.mark.parametrize("mode", ["prior", "stain_free", "weighted_3d"])
def test_axis_flips_and_quarter_turns_exact_on_tied_grid(mode, pitch):
    x, y, g, pr, _ = _make_sym_tissue(seed=11)
    x, y = np.round(x / pitch), np.round(y / pitch)
    kw = {"backend": "cpu"}
    if mode != "stain_free":
        kw["prior_cell_id"] = pr
    if mode == "weighted_3d":
        rng = np.random.default_rng(12)
        kw["z"] = rng.integers(0, 5, size=len(x)).astype(np.float64)
        kw["weights"] = rng.integers(1, 4, size=len(x)).astype(np.float64)
    with warnings.catch_warnings():
        if mode == "weighted_3d":
            warnings.filterwarnings("ignore", message="Axial \\(z\\) layers did not separate", category=UserWarning)
        base = septum.segment(x, y, g, **kw)
    assert base.diagnostics["n_cells"] > 0
    for a, b in ((x, y), (y, x)):
        for sa in (1.0, -1.0):
            for sb in (1.0, -1.0):
                with warnings.catch_warnings():
                    if mode == "weighted_3d":
                        warnings.filterwarnings("ignore", message="Axial \\(z\\) layers did not separate", category=UserWarning)
                    r = septum.segment(sa * a, sb * b, g, **kw)
                assert np.array_equal(base.cell_id, r.cell_id), (a is y, sa, sb)
                assert np.array_equal(base.posterior, r.posterior), (a is y, sa, sb)


def test_large_float64_coordinate_shift_invariance_1e12():
    """Whole-slide +1e12 float64 translation must produce zero cell flips (origin subtracted in float64)."""
    rng = np.random.default_rng(314)
    xs, ys, gs, prs = [], [], [], []
    cid = 0
    for ix in range(5):
        for iy in range(4):
            cid += 1
            cx, cy = 10.0 + ix * 14.0, 10.0 + iy * 14.0
            n_nuc = 35
            a = rng.uniform(0, 2 * np.pi, n_nuc)
            r = 2.0 * np.sqrt(rng.random(n_nuc))
            xs.append(cx + r * np.cos(a)); ys.append(cy + r * np.sin(a))
            base_g = (cid % 4) * 10
            gs.append(rng.integers(base_g, base_g + 10, n_nuc))
            prs.append(np.full(n_nuc, cid, dtype=np.int64))
            n_cy = 55
            a2 = rng.uniform(0, 2 * np.pi, n_cy)
            r2 = np.sqrt(rng.uniform(4.0, 25.0, n_cy))
            xs.append(cx + r2 * np.cos(a2)); ys.append(cy + r2 * np.sin(a2))
            gs.append(rng.integers(base_g, base_g + 10, n_cy))
            prs.append(np.zeros(n_cy, dtype=np.int64))
    x = np.concatenate(xs).astype(np.float64)
    y = np.concatenate(ys).astype(np.float64)
    g = np.concatenate(gs).astype(np.int32)
    pr = np.concatenate(prs).astype(np.int64)
    shift = 1e12

    # Note: float64 ULP at 1e12 is ~1.2e-4 um, so round-tripping (x + shift) - shift is exact at grid scale;
    # compare shifted coordinates vs exact back-shifted float64 representation to test origin subtraction cleanly!
    x_sh = x + shift
    y_sh = y + shift
    x_rt = x_sh - shift
    y_rt = y_sh - shift

    r_sf0 = septum.segment(x_rt, y_rt, g, n_threads=2)
    r_sf1 = septum.segment(x_sh, y_sh, g, n_threads=2)
    assert np.array_equal(r_sf0.cell_id, r_sf1.cell_id), f"SF +1e12 flips: {int(np.sum(r_sf0.cell_id != r_sf1.cell_id))}"
    assert float(np.max(np.abs(r_sf0.posterior - r_sf1.posterior))) == 0.0

    r_pr0 = septum.segment(x_rt, y_rt, g, prior_cell_id=pr, n_threads=2)
    r_pr1 = septum.segment(x_sh, y_sh, g, prior_cell_id=pr, n_threads=2)
    assert np.array_equal(r_pr0.cell_id, r_pr1.cell_id), f"PR +1e12 flips: {int(np.sum(r_pr0.cell_id != r_pr1.cell_id))}"
    assert float(np.max(np.abs(r_pr0.posterior - r_pr1.posterior))) == 0.0
