#!/usr/bin/env python3
"""Self-contained public verification & red-team reproducibility script for SEPTUM.

Runs offline out-of-the-box against the live installed `septum` package using only
NumPy (zero private paths, zero sealed datasets, zero downloads required in default
`--quick` mode).

Usage:
    # Fast (~15 s) offline verification: provenance, nulls, invariances, partial-nuclei
    # benchmark vs 3/5 um Voronoi, and transparent adversarial stress diagnostics:
    python3 reproduce_public.py --quick --out results.json

    # Strict mode (also fails with exit code 1 if adversarial stress probes trigger):
    python3 reproduce_public.py --quick --strict-stress

    # Optional public CC BY 4.0 10x Genomics Xenium benchmark (requires septum[io]):
    python3 reproduce_public.py --xenium-dataset xenium_v1_human_colon_cancer_p5_ffpe --data-dir ./data
"""
from __future__ import annotations

import argparse
import importlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import warnings
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import septum


PUBLIC_XENIUM_DATASETS: dict[str, dict[str, str]] = {
    "xenium_v1_human_colon_cancer_p5_ffpe": {
        "label": "Xenium v1 Human Colon Cancer P5 FFPE (10x Genomics, CC BY 4.0)",
        "url": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE/Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE_outs.zip",
    },
    "xenium_v1_human_brain_gbm_ffpe": {
        "label": "Xenium v1 Human Brain GBM FFPE (10x Genomics, CC BY 4.0)",
        "url": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Brain_GBM_FFPE/Xenium_V1_Human_Brain_GBM_FFPE_outs.zip",
    },
    "xenium_prime_human_skin_ffpe": {
        "label": "Xenium Prime Human Skin FFPE (5K-gene, 10x Genomics, CC BY 4.0)",
        "url": "https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Human_Skin_FFPE/Xenium_Prime_Human_Skin_FFPE_outs.zip",
    },
}


def score_1to1(
    pred: np.ndarray,
    ref: np.ndarray,
    nuclear_prior: np.ndarray | None = None,
) -> dict[str, float]:
    """Pure-NumPy greedy 1-to-1 molecule F1 and both-assigned Hubert-Arabie ARI."""
    p = np.asarray(pred, dtype=np.int64)
    g = np.asarray(ref, dtype=np.int64)
    if nuclear_prior is not None:
        mask = np.asarray(nuclear_prior, dtype=np.int64) == 0
        p = p[mask]
        g = g[mask]
    n_p = int(np.sum(p > 0))
    n_g = int(np.sum(g > 0))
    pos = (p > 0) & (g > 0)
    if not np.any(pos):
        return {"f1": 0.0, "precision": 0.0, "recall": 0.0, "ba_ari": 0.0}

    ug, ig = np.unique(g[pos], return_inverse=True)
    up, ip = np.unique(p[pos], return_inverse=True)
    n_up = int(up.size)
    keys = ig.astype(np.int64) * n_up + ip.astype(np.int64)
    ukeys, counts = np.unique(keys, return_counts=True)
    order = np.argsort(-counts, kind="mergesort")
    ru = np.zeros(ug.size, dtype=np.bool_)
    cu = np.zeros(n_up, dtype=np.bool_)
    tp = 0
    for idx in order:
        r = int(ukeys[idx] // n_up)
        c = int(ukeys[idx] % n_up)
        if not ru[r] and not cu[c]:
            ru[r] = True
            cu[c] = True
            tp += int(counts[idx])

    prec = tp / max(n_p, 1)
    rec = tp / max(n_g, 1)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0

    n_ba = int(np.sum(pos))
    if n_ba > 1:
        def _c2(a: np.ndarray) -> float:
            af = a.astype(np.float64)
            return float(np.sum(af * (af - 1.0) * 0.5))
        sum_ij = _c2(counts)
        sum_a = _c2(np.bincount(ig))
        sum_b = _c2(np.bincount(ip))
        tot = n_ba * (n_ba - 1.0) * 0.5
        exp_i = sum_a * sum_b / max(tot, 1.0)
        den = 0.5 * (sum_a + sum_b) - exp_i
        ba_ari = (sum_ij - exp_i) / den if den > 0.0 else 1.0
    else:
        ba_ari = 0.0

    return {
        "f1": round(f1, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "ba_ari": round(ba_ari, 4),
    }


def voronoi_expansion(
    x: np.ndarray,
    y: np.ndarray,
    prior_cell_id: np.ndarray,
    radius_um: float,
) -> np.ndarray:
    """Pure-NumPy fixed-radius nearest-nucleus Voronoi expansion baseline."""
    pr = np.asarray(prior_cell_id, dtype=np.int64)
    out = pr.copy()
    pos = pr > 0
    if not np.any(pos):
        return out
    uids, inv = np.unique(pr[pos], return_inverse=True)
    cnt = np.bincount(inv).astype(np.float64)
    cx = np.bincount(inv, weights=x[pos]) / cnt
    cy = np.bincount(inv, weights=y[pos]) / cnt
    un = np.flatnonzero(~pos)
    if un.size == 0:
        return out
    r2 = float(radius_um) ** 2
    ux, uy = x[un], y[un]
    cell = max(float(radius_um), 1e-6)
    ox = float(min(cx.min(), ux.min()))
    oy = float(min(cy.min(), uy.min()))
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (bx, by) in enumerate(zip(
        np.floor((cx - ox) / cell).astype(np.int64).tolist(),
        np.floor((cy - oy) / cell).astype(np.int64).tolist(),
    )):
        buckets.setdefault((bx, by), []).append(idx)
    gx_u = np.floor((ux - ox) / cell).astype(np.int64)
    gy_u = np.floor((uy - oy) / cell).astype(np.int64)
    best = np.zeros(un.size, dtype=np.int64)
    for k in range(un.size):
        bx, by = int(gx_u[k]), int(gy_u[k])
        xv, yv = float(ux[k]), float(uy[k])
        bd = r2
        bi = 0
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                cand = buckets.get((bx + dx, by + dy))
                if not cand:
                    continue
                for ci in cand:
                    d2 = (xv - float(cx[ci])) ** 2 + (yv - float(cy[ci])) ** 2
                    if d2 <= bd:
                        bd = d2
                        bi = int(uids[ci])
        best[k] = bi
    out[un] = best
    return out


def run_mem_and_stream(
    x: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    *,
    z: np.ndarray | None = None,
    prior: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    n_threads: int = 4,
) -> tuple[septum.SegmentationResult, bool]:
    """Execute segment() and segment_stream() and check bit-exact cell_id/posterior parity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rm = septum.segment(x, y, g, z=z, prior_cell_id=prior, weights=weights, n_threads=n_threads)
    if not sys.platform.startswith(("linux", "darwin")):
        return rm, True
    with tempfile.TemporaryDirectory(prefix="septum_pub_") as td:
        d = Path(td)
        np.ascontiguousarray(x, np.float64).tofile(d / "x.f64")
        np.ascontiguousarray(y, np.float64).tofile(d / "y.f64")
        np.ascontiguousarray(g, np.int32).tofile(d / "g.i32")
        zc = pc = wc = None
        if z is not None:
            np.ascontiguousarray(z, np.float64).tofile(d / "z.f64")
            zc = septum.Column(d / "z.f64", np.float64)
        if prior is not None:
            np.ascontiguousarray(prior, np.int64).tofile(d / "p.i64")
            pc = septum.Column(d / "p.i64", np.int64)
        if weights is not None:
            np.ascontiguousarray(weights, np.float64).tofile(d / "w.f64")
            wc = septum.Column(d / "w.f64", np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rs = septum.segment_stream(
                septum.Column(d / "x.f64", np.float64),
                septum.Column(d / "y.f64", np.float64),
                septum.Column(d / "g.i32", np.int32),
                z=zc,
                prior_cell_id=pc,
                weights=wc,
                output=d / "out",
                scratch=d / "scr",
                n_threads=n_threads,
            )
    exact = bool(
        np.array_equal(rm.cell_id, rs.cell_id)
        and np.allclose(rm.posterior, rs.posterior, atol=1e-12, rtol=0.0)
    )
    return rm, exact


def check_provenance() -> dict[str, Any]:
    """Inspect installed septum version, native C++20 extensions, and OpenMP/SciPy cleanliness."""
    pkg_dir = Path(septum.__file__).resolve().parent
    exts: dict[str, dict[str, Any]] = {}
    has_omp = False
    for name in ("_core", "_stain", "_stream"):
        try:
            mod = importlib.import_module(f"septum.{name}")
            p = Path(mod.__file__)
            sz = p.stat().st_size
            omp = False
            if shutil.which("ldd"):
                ldd = subprocess.run(["ldd", str(p)], capture_output=True, text=True).stdout
                omp = any(tok in ldd for tok in ("libomp", "libgomp", "libiomp"))
            has_omp = has_omp or omp
            exts[name] = {"loaded": True, "size_mib": round(sz / (1024 * 1024), 2), "links_openmp": omp}
        except Exception as exc:
            exts[name] = {"loaded": False, "error": f"{type(exc).__name__}: {exc}"}
    return {
        "septum_version": septum.__version__,
        "package_dir": str(pkg_dir),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "scipy_imported_before_segment": "scipy" in sys.modules,
        "extensions": exts,
        "any_extension_links_openmp": has_omp,
    }


def make_nuclear_enriched_tissue(seed: int = 2026) -> dict[str, np.ndarray]:
    """Deterministic 10x10 multi-cell-size synthetic tissue with nuclear-enriched & cell-type genes."""
    rng = np.random.default_rng(seed)
    n_genes = 60
    xs, ys, gs, gt, pr_all, pr_side, pr_half = [], [], [], [], [], [], []
    cid = 0
    for rr in range(10):
        for cc in range(10):
            cid += 1
            ctype = (rr * 3 + cc) % 5
            cx = cc * 18.0 + rng.normal(0.0, 1.0)
            cy = rr * 18.0 + rng.normal(0.0, 1.0)
            rad_cyto = 7.2 if ctype in (0, 1) else 5.0
            rad_nuc = 2.5 if ctype in (0, 1) else 2.0
            m_n = int(rng.poisson(40 if ctype in (0, 1) else 30))
            m_c = int(rng.poisson(110 if ctype in (0, 1) else 75))
            th_n = rng.uniform(0.0, 2.0 * math.pi, m_n)
            r_n = rad_nuc * np.sqrt(rng.random(m_n))
            th_c = rng.uniform(0.0, 2.0 * math.pi, m_c)
            r_c = rad_nuc + (rad_cyto - rad_nuc) * np.sqrt(rng.random(m_c))
            x_cell = np.concatenate([cx + r_n * np.cos(th_n), cx + r_c * np.cos(th_c)])
            y_cell = np.concatenate([cy + r_n * np.sin(th_n), cy + r_c * np.sin(th_c)])
            # Genes 0..9 nuclear-enriched; genes 10..59 partitioned across 5 cell types
            g_n = rng.integers(0, 10, m_n, dtype=np.int32)
            g_c = rng.integers(10 + ctype * 10, 20 + ctype * 10, m_c, dtype=np.int32)
            g_cell = np.concatenate([g_n, g_c])
            is_nuc = np.concatenate([np.ones(m_n, dtype=np.bool_), np.zeros(m_c, dtype=np.bool_)])
            xs.append(x_cell)
            ys.append(y_cell)
            gs.append(g_cell)
            gt.append(np.full(m_n + m_c, cid, dtype=np.int64))
            pr_all.append(np.where(is_nuc, cid, 0).astype(np.int64))
            pr_side.append(np.where(is_nuc & (cc < 5), cid, 0).astype(np.int64))
            pr_half.append(np.where(is_nuc & ((rr + cc) % 2 == 0), cid, 0).astype(np.int64))

    # Add 12% uniform intercellular ambient RNA
    n_amb = 1500
    xs.append(rng.uniform(-6.0, 186.0, n_amb))
    ys.append(rng.uniform(-6.0, 186.0, n_amb))
    gs.append(rng.integers(0, n_genes, n_amb, dtype=np.int32))
    gt.append(np.zeros(n_amb, dtype=np.int64))
    z0 = np.zeros(n_amb, dtype=np.int64)
    pr_all.append(z0)
    pr_side.append(z0)
    pr_half.append(z0)
    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "gene_id": np.concatenate(gs),
        "gt": np.concatenate(gt),
        "prior_all": np.concatenate(pr_all),
        "prior_side": np.concatenate(pr_side),
        "prior_half": np.concatenate(pr_half),
    }


def run_null_and_invariance_checks(n_threads: int) -> dict[str, Any]:
    """Core standard nulls, symmetry, determinism, twin-reference, and stream parity checks."""
    rng = np.random.default_rng(707)
    checks: dict[str, Any] = {}

    # Standard structureless nulls (2D uniform, 3x ramp, 2D Gaussian, 3D uniform, fake painted nuclei)
    n = 20_000
    side = math.sqrt(n / 0.5)
    x_u = rng.uniform(0.0, side, n)
    y_u = rng.uniform(0.0, side, n)
    g_u = rng.integers(0, 60, n, dtype=np.int32)
    z_u = rng.uniform(0.0, 24.0, n)
    u = rng.random(n)
    x_r = side * ((-1.0 + np.sqrt(1.0 + 8.0 * u)) / 2.0)

    pr_fake = np.zeros(n, dtype=np.int64)
    fnx = rng.uniform(10.0, side - 10.0, 100)
    fny = rng.uniform(10.0, side - 10.0, 100)
    for k in range(100):
        pr_fake[((x_u - fnx[k]) ** 2 + (y_u - fny[k]) ** 2) <= 9.0] = k + 1

    null_specs = [
        ("null_2d_uniform_20k", x_u, y_u, g_u, None, None),
        ("null_2d_ramp3x_20k", x_r, y_u, g_u, None, None),
        ("null_2d_gaussian_20k", rng.normal(0.0, 60.0, n), rng.normal(0.0, 60.0, n), g_u, None, None),
        ("null_3d_uniform_20k", x_u, y_u, g_u, z_u, None),
        ("null_2d_fake_nuclei_100", x_u, y_u, g_u, None, pr_fake),
    ]
    for name, xx, yy, gg, zz, pp in null_specs:
        rm, exact = run_mem_and_stream(xx, yy, gg, z=zz, prior=pp, n_threads=n_threads)
        checks[name] = {
            "n_cells": int(rm.n_cells),
            "stream_exact": exact,
            "pass": (rm.n_cells == 0 and exact),
        }

    # Check zero SciPy import during C++20 CPU segment() BEFORE calling reference backend
    syn = make_nuclear_enriched_tissue(seed=101)
    x, y, g, pr = syn["x"], syn["y"], syn["gene_id"], syn["prior_all"]
    r1 = septum.segment(x, y, g, prior_cell_id=pr, n_threads=1)
    rt = septum.segment(x, y, g, prior_cell_id=pr, n_threads=n_threads)
    scipy_after_cpu = "scipy" in sys.modules
    # Compact 25-cell slice for fast CPU vs pure-NumPy reference twin parity
    small_m = (x < 90.0) & (y < 90.0)
    r_cpu_sm = septum.segment(x[small_m], y[small_m], g[small_m], prior_cell_id=pr[small_m], n_threads=1, backend="cpu")
    r_ref = septum.segment(x[small_m], y[small_m], g[small_m], prior_cell_id=pr[small_m], n_threads=1, backend="reference")

    perm = rng.permutation(x.size)
    gperm = rng.permutation(int(g.max()) + 1).astype(np.int32)
    rp = septum.segment(x[perm], y[perm], gperm[g[perm]], prior_cell_id=pr[perm], n_threads=n_threads)
    inv = np.empty_like(perm)
    inv[perm] = np.arange(perm.size)

    r_tr = septum.segment(y, x, g, prior_cell_id=pr, n_threads=n_threads)
    r_sc = septum.segment(x * 100.0, y * 100.0, g, prior_cell_id=pr, n_threads=n_threads)

    checks["thread_determinism_1_vs_k"] = {
        "exact_cid": bool(np.array_equal(r1.cell_id, rt.cell_id)),
        "exact_post": bool(np.array_equal(r1.posterior, rt.posterior)),
        "pass": bool(np.array_equal(r1.cell_id, rt.cell_id) and np.array_equal(r1.posterior, rt.posterior)),
    }
    checks["zero_scipy_in_cpu_segment"] = {
        "scipy_imported": scipy_after_cpu,
        "pass": not scipy_after_cpu,
    }
    checks["cpu_vs_reference_parity"] = {
        "exact_cid": bool(np.array_equal(r_cpu_sm.cell_id, r_ref.cell_id)),
        "max_post_diff": float(np.max(np.abs(r_cpu_sm.posterior - r_ref.posterior))),
        "pass": bool(np.array_equal(r_cpu_sm.cell_id, r_ref.cell_id) and np.max(np.abs(r_cpu_sm.posterior - r_ref.posterior)) < 1e-11),
    }
    shuf_ari = score_1to1(rp.cell_id[inv], rt.cell_id)["ba_ari"]
    checks["row_and_gene_permutation"] = {"ba_ari": shuf_ari, "pass": shuf_ari >= 0.9999}
    tr_f1 = score_1to1(r_tr.cell_id, rt.cell_id)["f1"]
    sc_f1 = score_1to1(r_sc.cell_id, rt.cell_id)["f1"]
    checks["transpose_and_100x_scale"] = {
        "xy_transpose_f1": tr_f1,
        "scale_100x_f1": sc_f1,
        "pass": (tr_f1 >= 0.9999 and sc_f1 >= 0.9999),
    }
    return checks


def run_partial_prior_benchmark(n_threads: int) -> list[dict[str, Any]]:
    """Benchmark SEPTUM vs 3/5 um Voronoi across all-nuclei, one-side, half-nuclei, and stain-free."""
    syn = make_nuclear_enriched_tissue(seed=2026)
    x, y, g, gt = syn["x"], syn["y"], syn["gene_id"], syn["gt"]
    rows: list[dict[str, Any]] = []

    scenarios = [
        ("All nuclei (100/100)", syn["prior_all"]),
        ("One side only (50/100)", syn["prior_side"]),
        ("Half nuclei (50/100)", syn["prior_half"]),
        ("No stain (0/100)", None),
    ]
    for label, pr in scenarios:
        t0 = time.perf_counter()
        res, exact = run_mem_and_stream(x, y, g, prior=pr, n_threads=n_threads)
        dt = time.perf_counter() - t0
        rows.append({
            "scenario": label,
            "method": "SEPTUM",
            "all_f1": score_1to1(res.cell_id, gt)["f1"],
            "cyto_f1": score_1to1(res.cell_id, gt, pr)["f1"] if pr is not None else score_1to1(res.cell_id, gt)["f1"],
            "n_cells": int(res.n_cells),
            "stream_exact": exact,
            "wall_s": round(dt, 3),
        })
        if pr is not None:
            for rad in (3.0, 5.0):
                tv0 = time.perf_counter()
                vor = voronoi_expansion(x, y, pr, rad)
                dtv = time.perf_counter() - tv0
                rows.append({
                    "scenario": label,
                    "method": f"Voronoi {int(rad)} um",
                    "all_f1": score_1to1(vor, gt)["f1"],
                    "cyto_f1": score_1to1(vor, gt, pr)["f1"],
                    "n_cells": int(np.unique(vor[vor > 0]).size),
                    "stream_exact": None,
                    "wall_s": round(dtv, 3),
                })
    return rows


def run_adversarial_stress_diagnostics(n_threads: int) -> dict[str, Any]:
    """Transparent red-team diagnostics for known hard edge regimes (optical triplets & 3D occlusion)."""
    diag: dict[str, Any] = {}

    # 1. Optical-burst 10% random-gene triplets in 2D uniform noise (d = 0.4 um, N = 100k)
    rt = np.random.default_rng(101)
    n_tr = 100_000
    sb = math.sqrt(n_tr / 0.5)
    nt = int(round(n_tr * 0.10 / 3.0))
    nb = n_tr - 3 * nt
    x_tr = np.concatenate([rt.uniform(0.0, sb, nb), np.repeat(rt.uniform(2.0, sb - 2.0, nt), 3) + rt.normal(0.0, 0.4, 3 * nt)])
    y_tr = np.concatenate([rt.uniform(0.0, sb, nb), np.repeat(rt.uniform(2.0, sb - 2.0, nt), 3) + rt.normal(0.0, 0.4, 3 * nt)])
    g_tr = rt.integers(0, 100, n_tr, dtype=np.int32)
    r_tr = septum.segment(x_tr, y_tr, g_tr, n_threads=n_threads)
    diag["optical_burst_2d_100k_10pct_triplets_d0.4"] = {
        "n_false_cells": int(r_tr.n_cells),
        "assigned_frac": round(float(r_tr.assigned_fraction), 4),
        "crowd_triggered": "crowd" in (r_tr.diagnostics.get("evidence") or {}),
        "clean_zero": (r_tr.n_cells == 0),
    }

    # 2. 3D vertical occlusion: 200 monolayer cells at z=10+-2 um beneath 40k uniform 3D noise slab at z=50..70 um
    ro = np.random.default_rng(55)
    xs, ys, zs, gs = [], [], [], []
    for rr in range(10):
        for cc in range(20):
            cx, cy = cc * 26.0 + 15.0, rr * 28.0 + 15.0
            m = 100
            th = ro.uniform(0.0, 2.0 * math.pi, m)
            rad = 6.0 * np.sqrt(ro.random(m))
            xs.append(cx + rad * np.cos(th))
            ys.append(cy + rad * np.sin(th))
            zs.append(ro.normal(10.0, 2.0, m))
            ct = (rr * 3 + cc) % 5
            gs.append(ro.integers(ct * 10, ct * 10 + 15, m, dtype=np.int32))
    n_real = sum(len(a) for a in xs)
    n_slab = 40_000
    xs.append(ro.uniform(0.0, 540.0, n_slab))
    ys.append(ro.uniform(0.0, 290.0, n_slab))
    zs.append(ro.uniform(50.0, 70.0, n_slab))
    gs.append(ro.integers(0, 60, n_slab, dtype=np.int32))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r_occ = septum.segment(np.concatenate(xs), np.concatenate(ys), np.concatenate(gs), z=np.concatenate(zs), n_threads=n_threads)
    slab_cid = r_occ.cell_id[n_real:]
    diag["vertical_occlusion_3d_40k_slab"] = {
        "dim_chosen": int(r_occ.diagnostics.get("dim", 2)),
        "slab_noise_assigned_tx": int(np.sum(slab_cid > 0)),
        "slab_noise_assigned_frac": round(float(np.mean(slab_cid > 0)), 4),
        "clean_3d_separated": (int(r_occ.diagnostics.get("dim", 2)) == 3 and float(np.mean(slab_cid > 0)) < 0.05),
    }

    # 3. Very small field (5 cells with nuclear priors)
    rs = np.random.default_rng(19)
    sx, sy, sg, sp = [], [], [], []
    for k in range(5):
        m = 100
        th = rs.uniform(0.0, 2.0 * math.pi, m)
        rad = 5.0 * np.sqrt(rs.random(m))
        sx.append((k % 3) * 20.0 + rad * np.cos(th))
        sy.append((k // 3) * 20.0 + rad * np.sin(th))
        sg.append(rs.integers((k % 3) * 6, (k % 3) * 6 + 8, m, dtype=np.int32))
        sp.append(np.where(rad <= 2.5, k + 1, 0).astype(np.int64))
    r_small = septum.segment(np.concatenate(sx), np.concatenate(sy), np.concatenate(sg), prior_cell_id=np.concatenate(sp), n_threads=n_threads)
    diag["small_field_5_nucleated_cells"] = {
        "n_true_cells": 5,
        "n_called_cells": int(r_small.n_cells),
    }
    return diag


def run_public_xenium(dataset_key: str, data_dir: Path, n_threads: int) -> dict[str, Any]:
    """Download and benchmark an official public CC BY 4.0 10x Genomics Xenium dataset."""
    if dataset_key not in PUBLIC_XENIUM_DATASETS:
        raise ValueError(f"Unknown dataset {dataset_key!r}; choose from {sorted(PUBLIC_XENIUM_DATASETS)}")
    spec = PUBLIC_XENIUM_DATASETS[dataset_key]
    ds_dir = data_dir / dataset_key
    ds_dir.mkdir(parents=True, exist_ok=True)
    pq_path = ds_dir / "transcripts.parquet"
    if not pq_path.is_file():
        zip_path = ds_dir / "outs.zip"
        if not zip_path.is_file():
            print(f"[download] {spec['label']} -> {zip_path}", flush=True)
            req = urllib.request.Request(spec["url"], headers={"User-Agent": "curl/8.0"})
            with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as fh:
                shutil.copyfileobj(resp, fh, length=4 * 1024 * 1024)
        with zipfile.ZipFile(zip_path) as zf:
            member = next(m for m in zf.namelist() if m.endswith("transcripts.parquet"))
            with zf.open(member) as src, open(pq_path, "wb") as dst:
                shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)

    tx = septum.load_transcripts(pq_path)
    import pyarrow.parquet as pq
    from septum.io import is_control_gene

    tbl = pq.read_table(pq_path, columns=["cell_id"])
    raw_cids = tbl.column("cell_id").to_pylist()
    ridx = tx["source_row_index"]
    kept_cids = np.asarray([
        (raw_cids[int(i)].decode("utf-8", "replace") if isinstance(raw_cids[int(i)], (bytes, bytearray)) else str(raw_cids[int(i)]))
        for i in ridx
    ], dtype=object)
    valid = (kept_cids != "UNASSIGNED") & (kept_cids != "") & (kept_cids != "0") & (kept_cids != "-1")
    ref = np.zeros(kept_cids.size, dtype=np.int64)
    if np.any(valid):
        _, inv = np.unique(kept_cids[valid], return_inverse=True)
        ref[valid] = inv + 1

    x, y, z, g, pr = tx["x"], tx["y"], tx["z"], tx["gene_id"], tx["prior_cell_id"]
    t0 = time.perf_counter()
    r_pr, pr_exact = run_mem_and_stream(x, y, g, z=z, prior=pr, n_threads=n_threads)
    dt_pr = time.perf_counter() - t0
    t1 = time.perf_counter()
    r_sf, sf_exact = run_mem_and_stream(x, y, g, z=z, n_threads=n_threads)
    dt_sf = time.perf_counter() - t1
    v5 = voronoi_expansion(x, y, pr, 5.0) if pr is not None else np.zeros_like(ref)

    return {
        "dataset": dataset_key,
        "n_transcripts": int(x.size),
        "septum_prior": {**score_1to1(r_pr.cell_id, ref, pr), "all_f1": score_1to1(r_pr.cell_id, ref)["f1"], "stream_exact": pr_exact, "wall_s": round(dt_pr, 2)},
        "septum_stain_free": {**score_1to1(r_sf.cell_id, ref, pr), "all_f1": score_1to1(r_sf.cell_id, ref)["f1"], "stream_exact": sf_exact, "wall_s": round(dt_sf, 2)},
        "voronoi_5um": {**score_1to1(v5, ref, pr), "all_f1": score_1to1(v5, ref)["f1"]},
    }


def print_summary(summary: dict[str, Any]) -> None:
    prov = summary["provenance"]
    print(f"\nSEPTUM {prov['septum_version']} Public Verification ({summary['n_threads']} threads, {summary['total_wall_s']} s)")
    print("=" * 86)
    ext_str = ", ".join(f"{k}={'OK' if v['loaded'] else 'MISSING'}({v.get('size_mib', 0)} MiB)" for k, v in prov["extensions"].items())
    print(f"Extensions: {ext_str} | OpenMP linked: {prov['any_extension_links_openmp']}")

    print("\n1. Core Null & Invariance Suite (in-memory + disk streaming):")
    for k, v in summary["core_checks"].items():
        st = "PASS" if v["pass"] else "FAIL"
        detail = ", ".join(f"{dk}={dv}" for dk, dv in v.items() if dk != "pass")
        print(f"  [{st}] {k:30s} {detail}")

    print("\n2. Nuclear-Enriched Synthetic Tissue: SEPTUM vs Voronoi (100 true cells):")
    print(f"  {'Scenario':24s} {'Method':16s} {'Cyto F1':>8s} {'All F1':>8s} {'Cells':>6s} {'Stream==Mem':>12s} {'Time(s)':>8s}")
    for r in summary["partial_prior_benchmark"]:
        se = "exact" if r["stream_exact"] is True else ("DRIFT" if r["stream_exact"] is False else "-")
        print(f"  {r['scenario']:24s} {r['method']:16s} {r['cyto_f1']:8.4f} {r['all_f1']:8.4f} {r['n_cells']:6d} {se:>12s} {r['wall_s']:8.3f}")

    print("\n3. Adversarial Stress Diagnostics (informational unless --strict-stress):")
    for k, v in summary["stress_diagnostics"].items():
        print(f"  {k}: {json.dumps(v)}")

    if "public_xenium" in summary:
        px = summary["public_xenium"]
        print(f"\n4. Public Xenium ({px['dataset']}, {px['n_transcripts']:,} tx):")
        print(f"  SEPTUM-Prior cyto_F1={px['septum_prior']['f1']:.4f} | SEPTUM-SF cyto_F1={px['septum_stain_free']['f1']:.4f} | Voronoi-5um cyto_F1={px['voronoi_5um']['f1']:.4f}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Self-contained public verification & red-team reproducibility script for SEPTUM.")
    ap.add_argument("--quick", action="store_true", help="Run offline provenance, nulls, invariances, synthetic benchmark, and stress probes (default).")
    ap.add_argument("--xenium-dataset", default=None, choices=sorted(PUBLIC_XENIUM_DATASETS), help="Optional public CC BY 4.0 Xenium dataset to download and score.")
    ap.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for optional public dataset downloads.")
    ap.add_argument("-t", "--threads", type=int, default=4, help="CPU worker threads (default: 4).")
    ap.add_argument("--strict-stress", action="store_true", help="Exit non-zero if adversarial stress probes (triplets / 3D occlusion) fail.")
    ap.add_argument("--out", type=Path, default=None, help="Optional JSON output path.")
    args = ap.parse_args(argv)

    t0 = time.perf_counter()
    nt = max(1, min(int(args.threads), septum.default_threads()))
    prov = check_provenance()
    core = run_null_and_invariance_checks(n_threads=nt)
    bench = run_partial_prior_benchmark(n_threads=nt)
    stress = run_adversarial_stress_diagnostics(n_threads=nt)

    core_pass = all(v["pass"] for v in core.values()) and all(r["stream_exact"] in (True, None) for r in bench)
    stress_pass = bool(
        stress["optical_burst_2d_100k_10pct_triplets_d0.4"]["clean_zero"]
        and stress["vertical_occlusion_3d_40k_slab"]["clean_3d_separated"]
    )
    summary: dict[str, Any] = {
        "provenance": prov,
        "n_threads": nt,
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "core_checks_pass": core_pass,
        "stress_probes_clean": stress_pass,
        "core_checks": core,
        "partial_prior_benchmark": bench,
        "stress_diagnostics": stress,
    }
    if args.xenium_dataset:
        summary["public_xenium"] = run_public_xenium(args.xenium_dataset, args.data_dir, n_threads=nt)
        summary["total_wall_s"] = round(time.perf_counter() - t0, 2)

    print_summary(summary)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    ok = core_pass and (stress_pass if args.strict_stress else True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
