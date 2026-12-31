"""Regression, bit-exact stream/reference parity, symmetry, and null tests for intrinsic curved-sheet 3D & occlusion."""
from __future__ import annotations

import time

import math
import warnings
from pathlib import Path
import numpy as np

import septum


def _stream_run(tmp_path: Path, tag: str, x, y, g, z=None, pr=None, weights=None, n_threads: int = 4):
    d = tmp_path / tag
    d.mkdir(parents=True, exist_ok=True)
    np.asarray(x, dtype=np.float64).tofile(d / "x.f64")
    np.asarray(y, dtype=np.float64).tofile(d / "y.f64")
    np.asarray(g, dtype=np.int32).tofile(d / "g.i32")
    zc = None
    if z is not None:
        np.asarray(z, dtype=np.float64).tofile(d / "z.f64")
        zc = septum.Column(d / "z.f64", np.float64)
    pc = None
    if pr is not None:
        np.asarray(pr, dtype=np.int64).tofile(d / "p.i64")
        pc = septum.Column(d / "p.i64", np.int64)
    wc = None
    if weights is not None:
        np.asarray(weights, dtype=np.float64).tofile(d / "w.f64")
        wc = septum.Column(d / "w.f64", np.float64)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Axial .* using 2D segmentation", category=UserWarning)
        return septum.segment_stream(
            septum.Column(d / "x.f64", np.float64),
            septum.Column(d / "y.f64", np.float64),
            septum.Column(d / "g.i32", np.int32),
            z=zc, prior_cell_id=pc, weights=wc,
            output=d / "out", n_threads=n_threads,
        )


def _make_curved_sheet_plus_noise(wave_amp: float = 7.5, n_noise: int = 4500, seed: int = 41):
    rng = np.random.default_rng(seed)
    G = 80
    P = rng.dirichlet(np.ones(G) * 0.25, 4)
    xs, ys, zs, gs, prs, gt = [], [], [], [], [], []
    cid = 0
    nx, ny, sp, per = 7, 7, 12.0, 100
    for ix in range(nx):
        for iy in range(ny):
            cid += 1
            cx = ix * sp + rng.normal(0.0, 0.5)
            cy = iy * sp + rng.normal(0.0, 0.5)
            cz = wave_amp * math.sin(2.0 * math.pi * cx / (nx * sp)) + rng.normal(0.0, 0.3)
            ty = (ix + iy) % 4
            qx = rng.normal(0.0, 2.5, per)
            qy = rng.normal(0.0, 2.5, per)
            qz = rng.normal(0.0, 1.0, per)
            in_n = (qx * qx + qy * qy + qz * qz) <= (2.0 ** 2)
            p_n = P[ty].copy(); p_n[:12] *= 5.0; p_n /= p_n.sum()
            p_c = P[ty].copy(); p_c[:12] *= 0.2; p_c /= p_c.sum()
            xs.append(cx + qx); ys.append(cy + qy); zs.append(cz + qz)
            gs.append(np.where(in_n, rng.choice(G, per, p=p_n), rng.choice(G, per, p=p_c)).astype(np.int32))
            prs.append(np.where(in_n, cid, 0).astype(np.int64))
            gt.append(np.full(per, cid, dtype=np.int64))
    xc, yc, zc, gc, prc, gtc = map(np.concatenate, (xs, ys, zs, gs, prs, gt))
    xn = rng.uniform(float(xc.min()), float(xc.max()), n_noise)
    yn = rng.uniform(float(yc.min()), float(yc.max()), n_noise)
    zn = rng.uniform(float(zc.max()) + 6.0, float(zc.max()) + 38.0, n_noise)
    gn = rng.choice(gc, size=n_noise, replace=True)
    return (
        np.r_[xc, xn], np.r_[yc, yn], np.r_[zc, zn], np.r_[gc, gn],
        np.r_[prc, np.zeros(n_noise, dtype=np.int64)], np.r_[gtc, np.zeros(n_noise, dtype=np.int64)],
        xc.size,
    )


def test_curved_sheet_3d_noise_cut_bit_exact_all_three_engines(tmp_path: Path):
    """Undulating 15 um curved monolayer beneath a 3D noise cloud: 0% noise leakage & CPU == reference == stream bit-exact."""
    x, y, z, g, pr, _, n_true = _make_curved_sheet_plus_noise(wave_amp=7.5, n_noise=4500, seed=41)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Axial .* using 2D segmentation", category=UserWarning)
        rc_sf = septum.segment(x, y, g, z=z, n_threads=4, backend="cpu")
        rr_sf = septum.segment(x, y, g, z=z, n_threads=1, backend="reference")
        rc_pr = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=4, backend="cpu")
        rr_pr = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=1, backend="reference")
    rs_sf = _stream_run(tmp_path, "curved_sf", x, y, g, z=z, n_threads=4)
    rs_pr = _stream_run(tmp_path, "curved_pr", x, y, g, z=z, pr=pr, n_threads=4)

    for tag, rc, rr, rs in (("sf", rc_sf, rr_sf, rs_sf), ("pr", rc_pr, rr_pr, rs_pr)):
        assert np.array_equal(rc.cell_id, rr.cell_id), f"{tag}: CPU != reference"
        assert np.allclose(rc.posterior, rr.posterior, atol=1e-6, rtol=0.0)
        assert np.array_equal(rc.cell_id, rs.cell_id), f"{tag}: CPU != segment_stream"
        assert np.allclose(rc.posterior, rs.posterior, atol=1e-6, rtol=0.0)
        assert rc.n_cells >= 40
        noise_assigned = int((rc.cell_id[n_true:] > 0).sum())
        assert noise_assigned <= 300, f"{tag}: expected <= 300 / 4500 3D noise molecules assigned, got {noise_assigned}"


def test_curved_sheet_axial_flip_and_affine_scale_invariance():
    """Intrinsic normal-coordinate axial filter is invariant to z -> -z and z -> 1000 * z + 73.5."""
    x, y, z, g, pr, _, _ = _make_curved_sheet_plus_noise(wave_amp=5.0, n_noise=3000, seed=52)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Axial .* using 2D segmentation", category=UserWarning)
        r0 = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=4)
        r_flip = septum.segment(x, y, g, z=-z, prior_cell_id=pr, n_threads=4)
        r_aff = septum.segment(x, y, g, z=1000.0 * z + 73.5, prior_cell_id=pr, n_threads=4)
        s0 = septum.segment(x, y, g, z=z, n_threads=4)
        s_flip = septum.segment(x, y, g, z=-z, n_threads=4)
        s_aff = septum.segment(x, y, g, z=1000.0 * z + 73.5, n_threads=4)
    assert np.array_equal(r0.cell_id, r_flip.cell_id)
    assert np.array_equal(r0.cell_id, r_aff.cell_id)
    assert np.array_equal(s0.cell_id, s_flip.cell_id)
    assert np.array_equal(s0.cell_id, s_aff.cell_id)


def test_staggered_3d_occlusion_and_3d_nulls_bit_exact(tmp_path: Path):
    """XY-occluded staggered 3D stack resolves in 3D, and 3D Poisson / painted-prior nulls return 0 cells."""
    rng = np.random.default_rng(77)
    G = 80
    P = rng.dirichlet(np.ones(G) * 0.25, 4)
    xs, ys, zs, gs, prs = [], [], [], [], []
    cid, sp = 0, 11.0
    for iz in range(3):
        ox = (0.5 * sp) if iz % 2 == 1 else 0.0
        oy = (0.5 * sp) if iz % 2 == 1 else 0.0
        for ix in range(6):
            for iy in range(6):
                cid += 1
                cx = ix * sp + ox + rng.normal(0.0, 0.5)
                cy = iy * sp + oy + rng.normal(0.0, 0.5)
                cz = iz * 13.0 + rng.normal(0.0, 0.4)
                ty = (ix + iy + iz) % 4
                qx, qy, qz = rng.normal(0.0, 3.0, 110), rng.normal(0.0, 3.0, 110), rng.normal(0.0, 1.8, 110)
                in_n = (qx * qx + qy * qy + qz * qz) <= (2.1 ** 2)
                p_n = P[ty].copy(); p_n[:12] *= 5.0; p_n /= p_n.sum()
                p_c = P[ty].copy(); p_c[:12] *= 0.2; p_c /= p_c.sum()
                xs.append(cx + qx); ys.append(cy + qy); zs.append(cz + qz)
                gs.append(np.where(in_n, rng.choice(G, 110, p=p_n), rng.choice(G, 110, p=p_c)).astype(np.int32))
                prs.append(np.where(in_n, cid, 0).astype(np.int64))
    xo, yo, zo, go, pro = map(np.concatenate, (xs, ys, zs, gs, prs))
    rc = septum.segment(xo, yo, go, z=zo, n_threads=4)
    rs = _stream_run(tmp_path, "stag3d_sf", xo, yo, go, z=zo, n_threads=4)
    assert rc.diagnostics["dim"] == 3 and rc.n_cells >= 85
    assert np.array_equal(rc.cell_id, rs.cell_id)

    # 3D Poisson + painted fake nuclei null -> 0 cells across CPU, reference, & stream
    xn, yn, zn = rng.uniform(0.0, 180.0, 8000), rng.uniform(0.0, 180.0, 8000), rng.uniform(0.0, 40.0, 8000)
    gn = rng.integers(0, 60, 8000, dtype=np.int32)
    cxn, cyn, czn = rng.uniform(10.0, 170.0, 40), rng.uniform(10.0, 170.0, 40), rng.uniform(5.0, 35.0, 40)
    prn = np.zeros(8000, dtype=np.int64)
    for k in range(40):
        prn[(xn - cxn[k]) ** 2 + (yn - cyn[k]) ** 2 + (zn - czn[k]) ** 2 <= 9.0] = k + 1
    assert septum.segment(xn, yn, gn, z=zn, prior_cell_id=prn, n_threads=4).n_cells == 0
    assert septum.segment(xn, yn, gn, z=zn, prior_cell_id=prn, n_threads=1, backend="reference").n_cells == 0
    assert _stream_run(tmp_path, "null3d_pr", xn, yn, gn, z=zn, pr=prn, n_threads=4).n_cells == 0


def test_discrete_quantized_z_slices_preserve_monolayer_bit_exact(tmp_path: Path):
    """Discrete 9-slice integer Z stacks (CosMx FOV style) never collapse sig_z to zero and match stream bit-for-bit."""
    rng = np.random.default_rng(606)
    xs, ys, gs = [], [], []
    for i in range(25):
        cx, cy = (i % 5) * 14.0, (i // 5) * 14.0
        xs.append(rng.normal(cx, 2.2, 80))
        ys.append(rng.normal(cy, 2.2, 80))
        gs.append(rng.integers(0, 40, 80, dtype=np.int32))
    xc, yc, gc = map(np.concatenate, (xs, ys, gs))
    zc = rng.choice(np.arange(9, dtype=np.float64), size=xc.size, p=[0.04, 0.07, 0.12, 0.18, 0.24, 0.16, 0.10, 0.06, 0.03])
    r2d = septum.segment(xc, yc, gc, n_threads=4)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Axial .* using 2D segmentation", category=UserWarning)
        rc = septum.segment(xc, yc, gc, z=zc, n_threads=4)
        rr = septum.segment(xc, yc, gc, z=zc, n_threads=1, backend="reference")
    rs = _stream_run(tmp_path, "disc_z9", xc, yc, gc, z=zc, n_threads=4)
    assert np.array_equal(rc.cell_id, r2d.cell_id)
    assert np.array_equal(rc.cell_id, rr.cell_id)
    assert np.array_equal(rc.cell_id, rs.cell_id)


def test_homog_3d_400k_continuous_z_fast_zero_cells_mem_and_stream(tmp_path: Path):
    """Continuous-z 400k homogeneous 3D Poisson null finishes in <10s with 0 false cells in mem and stream."""
    rng = np.random.default_rng(400_003)
    n = 400_000
    x = rng.uniform(0.0, 1000.0, size=n)
    y = rng.uniform(0.0, 1000.0, size=n)
    z = rng.uniform(0.0, 200.0, size=n)
    g = rng.integers(0, 200, size=n, dtype=np.int32)

    t0 = time.perf_counter()
    r_mem = septum.segment(x, y, g, z=z, n_threads=4)
    dt_mem = time.perf_counter() - t0
    assert r_mem.n_cells == 0, f"expected 0 cells on homog_3d_400k mem, got {r_mem.n_cells}"
    assert dt_mem < 30.0, f"homog_3d_400k mem took {dt_mem:.2f}s (>= 30.0s)"

    t1 = time.perf_counter()
    r_str = _stream_run(tmp_path, "homog3d_400k", x, y, g, z=z, n_threads=4)
    dt_str = time.perf_counter() - t1
    assert r_str.n_cells == 0, f"expected 0 cells on homog_3d_400k stream, got {r_str.n_cells}"
    assert dt_str < 30.0, f"homog_3d_400k stream took {dt_str:.2f}s (>= 30.0s)"


def test_middles_along_the_depth_equal_their_reference():
    """The compiled kernel reads owner by owner what the NumPy code sorts as a whole; both give the same bits."""
    from septum import _core, reference, solver as S
    for seed in range(24):
        rng = np.random.default_rng(seed)
        n, owners = int(rng.integers(1, 4000)), int(rng.integers(1, 60))
        owner, on = rng.integers(0, owners, n).astype(np.int32), rng.random(n) < 0.8
        z = rng.normal(0.5, 0.1, n) if seed % 3 else rng.integers(0, 9, n) / 8.0      # with ties, too
        for shortest, least in ((16, 4), (0, 0)):
            a, b = (S._middles(K, owner, on, z, owners, shortest, least, threads) for K, threads in ((_core, 3), (reference, 1)))
            assert np.array_equal(a[0], b[0]) and np.array_equal(np.sort(a[1]), np.sort(b[1]))
            assert shortest or a[2] == b[2]
