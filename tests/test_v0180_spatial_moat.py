"""Regression, symmetry, 3D, and reference-parity tests for SEPTUM v0.18.0
1D Axis-Aligned Moat Stripes spatial-extension dual witness (sep_f2 cure)."""
from __future__ import annotations
import sys
import numpy as np
from conftest import adjusted_rand_score
import septum


def _make_random_triplets_2d(n_base: int, frac: float, seed: int, box: float = 1000.0, r_lo: float = 0.1, r_hi: float = 0.4):
    rng = np.random.default_rng(seed)
    x0 = rng.uniform(0.0, box, size=n_base)
    y0 = rng.uniform(0.0, box, size=n_base)
    g0 = rng.integers(0, 100, size=n_base, dtype=np.int32)
    k = int(round(frac * n_base))
    pick = rng.choice(n_base, size=k, replace=False)
    xs, ys, gs = [x0], [y0], [g0]
    for _ in range(2):
        r = rng.uniform(r_lo, r_hi, size=k)
        th = rng.uniform(0.0, 2.0 * np.pi, size=k)
        xs.append(np.clip(x0[pick] + r * np.cos(th), 0.0, box))
        ys.append(np.clip(y0[pick] + r * np.sin(th), 0.0, box))
        gs.append(rng.integers(0, 100, size=k, dtype=np.int32))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)


def test_v0180_random_label_submicron_triplets_zero_cells_sf_and_fakeprior():
    """Random-label 0.1-0.4 um triplets on uniform Poisson must return 0 cells (fails on v0.17.0!)."""
    x, y, g = _make_random_triplets_2d(40_000, 0.10, seed=42, box=1000.0)
    res_sf = septum.segment(x, y, g, n_threads=2)
    assert res_sf.n_cells == 0
    import subprocess
    p_sc = subprocess.run([sys.executable, "-c", "import sys, numpy as np, septum; r=septum.segment(np.arange(100,dtype=float),np.arange(100,dtype=float),np.zeros(100,np.int32)); assert 'scipy' not in sys.modules"], capture_output=True, text=True)
    assert p_sc.returncode == 0, p_sc.stderr

    step = 20.0
    gx = np.floor(x / step).astype(np.int64)
    gy = np.floor(y / step).astype(np.int64)
    dx = x - (gx + 0.5) * step
    dy = y - (gy + 0.5) * step
    pr = np.where(dx * dx + dy * dy <= 49.0, gx * 60 + gy + 1, 0).astype(np.int64)
    res_pr = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    assert res_pr.n_cells == 0


def test_v0180_random_label_triplets_3d_zero_cells():
    """Random-label sub-micron 3D triplets on uniform 3D Poisson must return 0 cells."""
    rng = np.random.default_rng(55)
    n_base = 20_000
    x0 = rng.uniform(0.0, 200.0, n_base)
    y0 = rng.uniform(0.0, 200.0, n_base)
    z0 = rng.uniform(0.0, 100.0, n_base)
    g0 = rng.integers(0, 80, n_base, dtype=np.int32)
    k = n_base // 10
    pk = rng.choice(n_base, k, replace=False)
    xs, ys, zs, gs = [x0], [y0], [z0], [g0]
    for _ in range(2):
        u = rng.normal(0.0, 1.0, (k, 3))
        u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
        r = rng.uniform(0.1, 0.4, (k, 1))
        xs.append(np.clip(x0[pk] + (u[:, 0:1] * r).ravel(), 0.0, 200.0))
        ys.append(np.clip(y0[pk] + (u[:, 1:2] * r).ravel(), 0.0, 200.0))
        zs.append(np.clip(z0[pk] + (u[:, 2:3] * r).ravel(), 0.0, 100.0))
        gs.append(rng.integers(0, 80, k, dtype=np.int32))
    res = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), z=np.concatenate(zs), n_threads=2)
    assert res.n_cells == 0


def test_v0180_spatial_moat_exact_symmetries_and_reference_parity():
    """Exact rot90, mirror_x, mirror_y, half-cell shift invariance and CPU == reference.py bit-parity."""
    rng = np.random.default_rng(18)
    xs, ys, gs = [], [], []
    for i in range(6):
        for j in range(6):
            pts = rng.normal(0.0, 2.2, (90, 2))
            xs.append(i * 16.0 + pts[:, 0])
            ys.append(j * 16.0 + pts[:, 1])
            gs.append(rng.integers(0, 30, 90, dtype=np.int32))
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)

    r_cpu = septum.segment(x, y, g, n_threads=2, backend="cpu")
    r_ref = septum.segment(x, y, g, n_threads=2, backend="reference")
    assert r_cpu.n_cells == 36
    assert np.array_equal(r_cpu.cell_id, r_ref.cell_id)
    assert np.allclose(r_cpu.posterior, r_ref.posterior)

    a = float(r_cpu.diagnostics["width"]) / 2.0
    for tx, ty in [(-y, x), (-x, y), (x, -y), (x + a, y), (x, y + a)]:
        rt = septum.segment(tx, ty, g, n_threads=2, backend="cpu")
        assert rt.n_cells == r_cpu.n_cells
        assert adjusted_rand_score(r_cpu.cell_id, rt.cell_id) == 1.0

    # Also verify reference.py rejects sub-micron random-label triplets identically to CPU!
    bx, by, bg = _make_random_triplets_2d(12_000, 0.10, seed=9, box=500.0)
    assert septum.segment(bx, by, bg, n_threads=2, backend="cpu").n_cells == 0
    assert septum.segment(bx, by, bg, n_threads=2, backend="reference").n_cells == 0


def test_v0180_r2_blurred_tissue_plus_triplets_zero_cells():
    """Smooth cell-free tissue landscape + 10% sub-micron random-label triplets must return 0 cells
    (both SF and fake-prior; catches unvalidated first-octave burst scales bypassing _apart())."""
    rng = np.random.default_rng(1802)
    # Build a smooth cell-free multi-lobe macro-tissue (blurred sigma=25 um, no cell-scale peaks)
    # that yields strong broad-scale spatial evidence alongside 10% 0.1-0.4 um random-label triplets!
    centers = np.array([[150.0, 150.0], [350.0, 150.0], [150.0, 350.0], [350.0, 350.0]])
    n_base = 60_000
    pick_c = rng.integers(0, len(centers), size=n_base)
    x0 = centers[pick_c, 0] + rng.normal(0.0, 38.0, size=n_base)
    y0 = centers[pick_c, 1] + rng.normal(0.0, 38.0, size=n_base)
    g0 = rng.integers(0, 100, size=n_base, dtype=np.int32)
    k = n_base // 10
    pk = rng.choice(n_base, size=k, replace=False)
    xs, ys, gs = [x0], [y0], [g0]
    for _ in range(2):
        r = rng.uniform(0.1, 0.4, size=k)
        th = rng.uniform(0.0, 2.0 * np.pi, size=k)
        xs.append(x0[pk] + r * np.cos(th))
        ys.append(y0[pk] + r * np.sin(th))
        gs.append(rng.integers(0, 100, size=k, dtype=np.int32))
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)

    res_sf = septum.segment(x, y, g, n_threads=2)
    assert res_sf.n_cells == 0

    step = 20.0
    gx = np.floor((x - x.min()) / step).astype(np.int64)
    gy = np.floor((y - y.min()) / step).astype(np.int64)
    dx = (x - x.min()) - (gx + 0.5) * step
    dy = (y - y.min()) - (gy + 0.5) * step
    nx_g = int(gx.max()) + 3
    pr = np.where(dx * dx + dy * dy <= 49.0, gx * nx_g + gy + 1, 0).astype(np.int64)
    res_pr = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    assert res_pr.n_cells == 0
