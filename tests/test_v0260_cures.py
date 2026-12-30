"""Regression tests for v0.26.0 cures + sep_f2 dup-painted null guard (segment == segment_stream)."""
from pathlib import Path
import numpy as np
import septum
from septum import solver as S

def _stream_run(tmp_path: Path, x, y, g, pr=None, z=None, w=None, n_threads: int = 2):
    d = tmp_path / "in"; d.mkdir(parents=True, exist_ok=True)
    def col(nm, arr):
        if arr is None: return None
        p = d / f"{nm}.bin"
        np.ascontiguousarray(arr).tofile(p)
        return septum.Column(p, np.asarray(arr).dtype)
    return septum.segment_stream(
        col("x", x), col("y", y), col("g", g),
        z=col("z", z), prior_cell_id=col("pr", pr), weights=col("w", w),
        output=tmp_path / "out", scratch=tmp_path / "sc", n_threads=n_threads,
    )

def test_b1_multitx_core_nonzero_when_majority_single_tx():
    """Single-tx nuclei have undefined radius (spread=0); f.core must use multi-tx nuclei so >50% 1-tx doesn't zero f.core."""
    rng = np.random.default_rng(13)
    xs, ys, gs, prs = [], [], [], []
    for cid in range(1, 101):
        cx, cy = (cid % 10) * 14.0, (cid // 10) * 14.0
        n_nuc = 1 if cid <= 65 else 2  # 65% single-tx nuclei!
        for _ in range(n_nuc):
            xs.append(cx + rng.normal(0.0, 1.5)); ys.append(cy + rng.normal(0.0, 1.5))
            gs.append(int(rng.integers(0, 20))); prs.append(cid)
    K, _ = S._get_kernels("cpu")
    f = S._Field(np.array(xs), np.array(ys), None, S._codes(np.array(gs, np.int32)), np.array(prs, np.int64), None, 2, K)
    assert f.core > 0.0

def test_dup_painted_triplets_zero_cells_both_paths(tmp_path: Path):
    """Homogeneous Poisson + 10% random-label 0.1-0.4 um triplets + painted fake nuclei must return 0 cells (sep_f2 guard)."""
    rng = np.random.default_rng(42)
    n, box = 40_000, 1000.0
    x0, y0, g0 = rng.uniform(0, box, n), rng.uniform(0, box, n), rng.integers(0, 100, n, dtype=np.int32)
    k = n // 10; pick = rng.choice(n, k, replace=False)
    xs, ys, gs = [x0], [y0], [g0]
    for _ in range(2):
        r, t = rng.uniform(0.1, 0.4, k), rng.uniform(0, 2 * np.pi, k)
        xs.append(np.clip(x0[pick] + r * np.cos(t), 0, box))
        ys.append(np.clip(y0[pick] + r * np.sin(t), 0, box))
        gs.append(rng.integers(0, 100, k, dtype=np.int32))
    x, y, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(gs)
    a, b = np.floor((x - x.min()) / 20).astype(np.int64), np.floor((y - y.min()) / 20).astype(np.int64)
    d = (x - x.min() - (a + 0.5) * 20) ** 2 + (y - y.min() - (b + 0.5) * 20) ** 2
    pr = np.where(d <= 25.0, a * 1000003 + b + 1, 0).astype(np.int64)
    r_mem = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    r_str = _stream_run(tmp_path, x, y, g, pr=pr, n_threads=2)
    assert r_mem.n_cells == 0
    assert r_str.n_cells == 0

def test_cure3_even_tissue_beside_noise_stream_parity(tmp_path: Path):
    from test_cells_need_rna import even_tissue_beside_noise
    x, y, g, pr = even_tissue_beside_noise(0)
    r_mem = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    r_str = _stream_run(tmp_path, x, y, g, pr=pr, n_threads=2)
    given = np.unique(pr[pr > 0])
    called = np.unique(r_mem.cell_id[r_mem.cell_id > 0])
    assert np.isin(given, called).all() and np.isin(called, given).all()
    assert np.array_equal(r_mem.cell_id, r_str.cell_id)
    assert np.array_equal(r_mem.posterior, r_str.posterior)

def test_big_bet8_nuclear_map_stream_parity(tmp_path: Path):
    from test_map_of_nuclei import packed
    for idx, nuc in enumerate((0.4, 1.0, 2.0)):
        x, y, g, _ = packed(1, nuc)
        r_mem = septum.segment(x, y, g, n_threads=2)
        r_str = _stream_run(tmp_path / f"m{idx}", x, y, g, n_threads=2)
        assert np.array_equal(r_mem.cell_id, r_str.cell_id)
        assert np.array_equal(r_mem.posterior, r_str.posterior)
        assert r_mem.diagnostics["phases"] == r_str.diagnostics["phases"]
