"""Regression tests for SEPTUM v0.13.0: OpenBLAS concurrency guard (incl. threadpoolctl 3.8.0), thread-count restoration, and parity."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

import septum
from septum import _blas_guard


def _make_tissue(seed: int = 11, n_side: int = 8):
    rng = np.random.default_rng(seed)
    xs, ys, gs, prs = [], [], [], []
    n_genes = 48
    cid = 1
    for ix in range(n_side):
        for iy in range(n_side):
            cx = ix * 14.0 + rng.normal(0.0, 1.0)
            cy = iy * 14.0 + rng.normal(0.0, 1.0)
            ctype = (ix + iy) % 4
            p = np.full(n_genes, 0.2)
            p[ctype * 10 : (ctype + 1) * 10] = 5.0
            p /= p.sum()
            ang = rng.uniform(0.0, 2.0 * np.pi, 110)
            rad = 5.5 * np.sqrt(rng.uniform(0.0, 1.0, 110))
            xs.append(cx + rad * np.cos(ang))
            ys.append(cy + rad * np.sin(ang))
            gs.append(rng.choice(n_genes, size=110, p=p))
            prs.append(np.where(rad < 2.8, cid, 0))
            cid += 1
    return (
        np.concatenate(xs),
        np.concatenate(ys),
        np.concatenate(gs).astype(np.int64),
        np.concatenate(prs).astype(np.int64),
    )


def test_blas_guard_sets_one_and_restores_across_overlapping_thread_pool():
    """Even after a main-thread call (which breaks threadpoolctl 3.8.0), worker threads must enforce 1 BLAS thread and restore the exact prior count."""
    before = _blas_guard.current_blas_threads()
    x, y, g, pr = _make_tissue(seed=13, n_side=4)
    # 1. Warm up in main thread first (triggers threadpoolctl 3.8.0 controlling-thread lock!)
    r_main = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)
    assert r_main.n_cells > 0
    assert _blas_guard.current_blas_threads() == before, "Main-thread segment() failed to restore BLAS thread count" 
    inside_seen: list[list[tuple[str, int]]] = []
    barrier = threading.Barrier(2)

    def _worker():
        with _blas_guard.single_thread_blas():
            inside_seen.append(_blas_guard.current_blas_threads())
            barrier.wait(timeout=5.0)
            time.sleep(0.02)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(_worker)
        f2 = pool.submit(_worker)
        f1.result()
        f2.result()

    after = _blas_guard.current_blas_threads()
    assert after == before, f"BLAS thread count not restored after overlapping pool: {before} -> {after}"
    for snap in inside_seen:
        for name, val in snap:
            assert val == 1, f"Expected 1 BLAS thread inside guard for {name}, got {val}"


def test_openblas_concurrent_segment_after_main_thread_with_external_blas():
    """Concurrent worker segment() calls after a main-thread call plus a heavy outside X@Q BLAS thread must match sequential bit-for-bit."""
    x, y, g, pr = _make_tissue(seed=17, n_side=7)
    # Main-thread call first so threadpoolctl 3.8.0 would have trapped control here!
    ref = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)

    rng = np.random.default_rng(77)
    X_ext = np.ascontiguousarray(rng.standard_normal((120_000, 2)), dtype=np.float64)
    Q_ext = np.array([[0.6, -0.8], [0.8, 0.6]], dtype=np.float64)
    ref_ext = X_ext @ Q_ext

    stop = threading.Event()
    ext_errors: list[float] = []

    def _blas_hammer():
        while not stop.is_set():
            got = X_ext @ Q_ext
            if not np.array_equal(got, ref_ext):
                ext_errors.append(float(np.max(np.abs(got - ref_ext))))

    t_ext = threading.Thread(target=_blas_hammer, daemon=True)
    t_ext.start()
    try:
        def _run(_):
            return septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)

        with ThreadPoolExecutor(max_workers=3) as pool:
            results = list(pool.map(_run, range(6)))
    finally:
        stop.set()
        t_ext.join(timeout=5.0)

    assert not ext_errors, f"Outside OpenBLAS thread saw {len(ext_errors)} corruptions (max err={max(ext_errors)})"
    for idx, res in enumerate(results):
        assert np.array_equal(res.cell_id, ref.cell_id), f"Worker {idx} cell_id mismatch"
        assert np.array_equal(res.posterior, ref.posterior), f"Worker {idx} posterior mismatch"


def test_segment_enforces_single_blas_thread_in_worker_after_main(monkeypatch):
    """Removing single_thread_blas() from segment() must fail this test deterministically even under threadpoolctl >= 3.8.0."""
    x, y, g, pr = _make_tissue(seed=23, n_side=4)
    # Main-thread call first (would lock threadpoolctl 3.8.0 controlling thread!)
    septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)

    observed: list[list[tuple[str, int]]] = []
    orig_single = septum.segment_field

    def _spy(*args, **kwargs):
        observed.append(_blas_guard.current_blas_threads())
        return orig_single(*args, **kwargs)

    monkeypatch.setattr(septum, "segment_field", _spy)
    before = _blas_guard.current_blas_threads()
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(septum.segment, x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)
        f2 = pool.submit(septum.segment, x, y, g, prior_cell_id=pr, backend="cpu", n_threads=2)
        f1.result(); f2.result()
    after = _blas_guard.current_blas_threads()
    assert after == before
    assert len(observed) == 2
    for snap in observed:
        for name, val in snap:
            assert val == 1, f"segment() ran worker with {name}={val} != 1"


def test_cpu_thread_determinism_and_reference_parity():
    x, y, g, pr = _make_tissue(seed=19, n_side=6)
    r1 = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=1)
    r4 = septum.segment(x, y, g, prior_cell_id=pr, backend="cpu", n_threads=4)
    rr = septum.segment(x, y, g, prior_cell_id=pr, backend="reference", n_threads=1)
    assert np.array_equal(r1.cell_id, r4.cell_id)
    assert np.array_equal(r1.posterior, r4.posterior)
    assert np.array_equal(r1.cell_id, rr.cell_id)
    assert np.allclose(r1.posterior, rr.posterior, rtol=1e-12, atol=1e-12)



def test_locate_stain_enforces_single_blas_thread_and_restores(monkeypatch):
    """Removing single_thread_blas() from locate_stain() must fail this test deterministically."""
    from septum import stainmap

    before = _blas_guard.current_blas_threads()
    x, y, g, pr = _make_tissue(seed=29, n_side=5)
    observed: list[list[tuple[str, int]]] = []
    orig_impl = stainmap._locate_stain_impl

    def _spy(*args, **kwargs):
        observed.append(_blas_guard.current_blas_threads())
        return orig_impl(*args, **kwargs)

    monkeypatch.setattr(stainmap, "_locate_stain_impl", _spy)
    with ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(septum.locate_stain, x, y, g, pr, n_threads=2)
        f2 = pool.submit(septum.locate_stain, x, y, g, pr, n_threads=2)
        f1.result(); f2.result()
    after = _blas_guard.current_blas_threads()
    assert after == before
    assert len(observed) == 2
    for snap in observed:
        for name, val in snap:
            assert val == 1, f"locate_stain() ran worker with {name}={val} != 1"


def test_stray_100mm_point_planar_tree_fast_and_exact():
    """A stray transcript 100 mm away on duplicate-(x,y) input must stay O(N log N) and match reference."""
    x, y, g, pr = _make_tissue(seed=31, n_side=6)
    x_s = np.r_[x, x[0], x.max() + 100_000.0]
    y_s = np.r_[y, y[0], y.max() + 100_000.0]
    g_s = np.r_[g, g[0], 0]
    pr_s = np.r_[pr, pr[0], 0]
    t0 = time.perf_counter()
    r_cpp = septum.segment(x_s, y_s, g_s, prior_cell_id=pr_s, backend="cpu", n_threads=4)
    dt = time.perf_counter() - t0
    r_ref = septum.segment(x_s, y_s, g_s, prior_cell_id=pr_s, backend="reference", n_threads=4)
    assert dt < 15.0, f"100 mm stray-point segmentation regressed to {dt:.2f} s"
    assert np.array_equal(r_cpp.cell_id, r_ref.cell_id)
    assert np.allclose(r_cpp.posterior, r_ref.posterior, rtol=1e-12, atol=1e-12)


def test_mkl_fortran_abi_no_sigsegv_and_local_global_restore(tmp_path):
    """Reproduces the d59c2b46 MKL SIGSEGV (calling Fortran mkl_set_num_threads(const int*) by value)
    and verifies exact save/restore of both global MKL_Set_Num_Threads and per-thread MKL_Set_Num_Threads_Local.
    Fails with SIGSEGV on d59c2b46; passes cleanly when only C-ABI MKL symbols are invoked."""
    import ctypes
    import shutil
    import subprocess
    from pathlib import Path
    import sys

    cc = shutil.which("gcc") or shutil.which("cc") or shutil.which("clang")
    if cc is None:
        pytest.skip("C compiler unavailable for MKL ABI mock shared library")

    c_src = tmp_path / "mock_mkl.c"
    so_path = tmp_path / "libmock_mkl_abi.so"
    c_src.write_text(
        r"""
#include <stdint.h>
static int g_global_threads = 6;
static _Thread_local int t_local_threads = 0;

void MKL_Set_Num_Threads(int n) {
    if (n > 0) g_global_threads = n;
}
int MKL_Set_Num_Threads_Local(int n) {
    int prev = t_local_threads;
    t_local_threads = n;
    return prev;
}
int MKL_Get_Max_Threads(void) {
    return t_local_threads > 0 ? t_local_threads : g_global_threads;
}
int mock_get_global_threads(void) { return g_global_threads; }
int mock_get_local_threads(void) { return t_local_threads; }

/* Exact Fortran ABI: takes pointer to int! Dereferencing a small int passed by value triggers SIGSEGV. */
void mkl_set_num_threads(const int *n) {
    volatile int v = *n;
    if (v > 0) g_global_threads = v;
}
int mkl_get_max_threads(void) {
    return MKL_Get_Max_Threads();
}
""",
        encoding="utf-8",
    )
    subprocess.run([cc, "-shared", "-fPIC", "-O2", str(c_src), "-o", str(so_path)], check=True)

    # Run in an isolated child process so a SIGSEGV in a regressed build fails cleanly instead of killing pytest!
    probe = f"""
import ctypes, sys
sys.path.insert(0, {str(Path(__file__).resolve().parents[1] / 'src')!r})
from septum import _blas_guard

lib = ctypes.CDLL({str(so_path)!r})
lib.MKL_Set_Num_Threads_Local.argtypes = [ctypes.c_int]
lib.MKL_Set_Num_Threads_Local.restype = ctypes.c_int
lib.MKL_Get_Max_Threads.argtypes = []
lib.MKL_Get_Max_Threads.restype = ctypes.c_int
lib.mock_get_global_threads.argtypes = []
lib.mock_get_global_threads.restype = ctypes.c_int
lib.mock_get_local_threads.argtypes = []
lib.mock_get_local_threads.restype = ctypes.c_int

# Simulate torch.set_num_threads(4) / mkl.set_num_threads_local(4) with global=6
lib.MKL_Set_Num_Threads_Local(4)
assert lib.MKL_Get_Max_Threads() == 4
assert lib.mock_get_global_threads() == 6

# Force _blas_guard to discover our mock MKL library
_blas_guard._LIBS_CACHE = None
orig_paths = _blas_guard._candidate_lib_paths
_blas_guard._candidate_lib_paths = lambda: [{str(so_path)!r}]
try:
    with _blas_guard.single_thread_blas():
        assert lib.MKL_Get_Max_Threads() == 1, f"Expected effective 1 inside guard, got {{lib.MKL_Get_Max_Threads()}}"
        assert lib.mock_get_global_threads() == 1, f"Expected global 1 inside guard, got {{lib.mock_get_global_threads()}}"
        assert lib.mock_get_local_threads() == 1, f"Expected local 1 inside guard, got {{lib.mock_get_local_threads()}}"
    assert lib.mock_get_local_threads() == 4, f"Local MKL count lost: got {{lib.mock_get_local_threads()}}"
    assert lib.mock_get_global_threads() == 6, f"Global MKL count lost: got {{lib.mock_get_global_threads()}}"
    assert lib.MKL_Get_Max_Threads() == 4
finally:
    _blas_guard._candidate_lib_paths = orig_paths
    _blas_guard._LIBS_CACHE = None
print("MOCK_MKL_OK")
"""
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, f"MKL ABI guard failed (rc={proc.returncode}): stdout={proc.stdout} stderr={proc.stderr}"
    assert "MOCK_MKL_OK" in proc.stdout


def test_uint64_overflow_raises_accurate_value_error():
    x = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    y = np.array([0.0, 1.0, 2.0], dtype=np.float64)
    g_over = np.array([0, 1, np.uint64(2**63 + 5)], dtype=np.uint64)
    with pytest.raises(ValueError, match="signed int64"):
        septum.segment(x, y, g_over)
    g_ok = np.array([0, 1, 2], dtype=np.int64)
    pr_over = np.array([0, 1, np.uint64(2**63 + 7)], dtype=np.uint64)
    with pytest.raises(ValueError, match="signed int64"):
        septum.segment(x, y, g_ok, prior_cell_id=pr_over)


def test_locate_stain_docstring_and_zero_lingering_threads(tmp_path):
    """locate_stain must expose its full public docstring and leave zero lingering detached pool threads."""
    assert septum.locate_stain.__doc__ and "nuclear-stain misregistration" in septum.locate_stain.__doc__
    if not os.path.isfile("/proc/self/status"):
        pytest.skip("threads are counted in /proc")
    # In a process of its own.  Before 1.18, scipy.fft starts one thread per core when it is first asked for more than one worker, and
    # keeps them: they are SciPy's, so they are started before the count.  The first call of ours, on one thread, loads what is loaded
    # late.  The kernel may count a joined thread for a moment longer, so the count has time to fall.
    probe = """
import sys, time
import numpy as np
import scipy.fft
import septum


def threads():
    with open("/proc/self/status", encoding="utf-8") as fh:
        return next(int(line.split()[1]) for line in fh if line.startswith("Threads:"))


x, y, g, pr = np.load(sys.argv[1])
g, pr = g.astype(np.int64), pr.astype(np.int64)
scipy.fft.rfft2(np.ones((64, 64)), workers=2)
septum.locate_stain(x, y, g, pr, n_threads=1)
time.sleep(0.5)
before = threads()
for _ in range(2):
    septum.locate_stain(x, y, g, pr, n_threads=4)
until = time.monotonic() + 5.0
while threads() > before and time.monotonic() < until:
    time.sleep(0.001)
print("THREADS", before, threads())
"""
    np.save(tmp_path / "tissue.npy", np.stack([np.asarray(v, dtype=np.float64) for v in _make_tissue(seed=37, n_side=5)]))
    one = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
    proc = subprocess.run([sys.executable, "-c", probe, str(tmp_path / "tissue.npy")], capture_output=True, text=True, timeout=120, env={**os.environ, **one})
    assert proc.returncode == 0, proc.stderr
    before, after = (int(v) for v in proc.stdout.split("THREADS")[1].split())
    assert after <= before, f"locate_stain left threads behind: {before} -> {after}"
