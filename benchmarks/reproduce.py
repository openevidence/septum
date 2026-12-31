#!/usr/bin/env python3
"""Self-contained benchmark and null-calibration reproduction script for SEPTUM.

Usage:
    # Fast (< 30 s) offline check: all 5 null classes + synthetic multi-size & unstained-type benchmark
    # Works in a minimal base install (`pip install septum`, numpy only).
    python3 benchmarks/reproduce.py --quick

    # Full public real-tissue reproduction (downloads CC BY 4.0 10x Genomics Xenium datasets):
    python3 benchmarks/reproduce.py --all --data-dir ./data
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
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


# Official public CC BY 4.0 10x Genomics Xenium multimodal datasets
PUBLIC_DATASETS: dict[str, dict[str, str]] = {
    "xenium_prime_human_skin_ffpe": {
        "label": "Xenium Prime Human Skin FFPE (5K-gene, multimodal)",
        "url": "https://cf.10xgenomics.com/samples/xenium/3.0.0/Xenium_Prime_Human_Skin_FFPE/Xenium_Prime_Human_Skin_FFPE_outs.zip",
        "license": "CC BY 4.0 (10x Genomics)",
    },
    "xenium_v1_human_colon_cancer_p5_ffpe": {
        "label": "Xenium v1 Human Colon Cancer P5 FFPE (multimodal)",
        "url": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE/Xenium_V1_Human_Colon_Cancer_P5_CRC_Add_on_FFPE_outs.zip",
        "license": "CC BY 4.0 (10x Genomics)",
    },
    "xenium_v1_human_brain_gbm_ffpe": {
        "label": "Xenium v1 Human Brain GBM FFPE (multimodal)",
        "url": "https://cf.10xgenomics.com/samples/xenium/2.0.0/Xenium_V1_Human_Brain_GBM_FFPE/Xenium_V1_Human_Brain_GBM_FFPE_outs.zip",
        "license": "CC BY 4.0 (10x Genomics)",
    },
}


def _score_1to1_f1(
    pred: np.ndarray,
    ref: np.ndarray,
    nuclear_prior: np.ndarray | None = None,
) -> dict[str, float]:
    """Pure-NumPy greedy one-to-one transcript F1 and assigned-molecule ARI."""
    p = np.asarray(pred, dtype=np.int64)
    g = np.asarray(ref, dtype=np.int64)
    if nuclear_prior is not None:
        m = np.asarray(nuclear_prior, dtype=np.int64) == 0
        p = p[m]
        g = g[m]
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

    # Exact Hubert-Arabie ARI on molecules assigned by both pred and ref
    n_ba = int(np.sum(pos))
    if n_ba > 1:
        def _comb2(arr: np.ndarray) -> float:
            a = arr.astype(np.float64)
            return float(np.sum(a * (a - 1.0) * 0.5))
        sum_ij = _comb2(counts)
        sum_a = _comb2(np.bincount(ig))
        sum_b = _comb2(np.bincount(ip))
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


def _voronoi_radius_baseline(
    x: np.ndarray,
    y: np.ndarray,
    prior_cell_id: np.ndarray,
    radius_um: float,
) -> np.ndarray:
    """Pure-NumPy fixed-radius Voronoi nuclear expansion baseline (no SciPy required)."""
    pr = np.asarray(prior_cell_id, dtype=np.int64)
    out = pr.copy()
    pos = pr > 0
    if not np.any(pos):
        return out
    uids, inv = np.unique(pr[pos], return_inverse=True)
    counts = np.bincount(inv).astype(np.float64)
    cx = np.bincount(inv, weights=x[pos]) / counts
    cy = np.bincount(inv, weights=y[pos]) / counts

    un = np.flatnonzero(~pos)
    if un.size == 0:
        return out
    r2 = float(radius_um) ** 2
    ux, uy = x[un], y[un]
    # Grid-hashed nearest centroid search for O(N) runtime on both quick and whole-slide runs
    cell = max(float(radius_um), 1e-6)
    ox, oy = float(min(cx.min(), ux.min())), float(min(cy.min(), uy.min()))
    gx_c = np.floor((cx - ox) / cell).astype(np.int64)
    gy_c = np.floor((cy - oy) / cell).astype(np.int64)
    buckets: dict[tuple[int, int], list[int]] = {}
    for idx, (bx, by) in enumerate(zip(gx_c.tolist(), gy_c.tolist())):
        buckets.setdefault((bx, by), []).append(idx)
    gx_u = np.floor((ux - ox) / cell).astype(np.int64)
    gy_u = np.floor((uy - oy) / cell).astype(np.int64)
    best_id = np.zeros(un.size, dtype=np.int64)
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
        best_id[k] = bi
    out[un] = best_id
    return out


def _run_stream_parity(
    x: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    *,
    z: np.ndarray | None = None,
    prior: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    n_threads: int = 0,
) -> tuple[septum.SegmentationResult, bool]:
    """Run in-memory segment() and disk segment_stream() and verify bit-exact parity."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rm = septum.segment(x, y, g, z=z, prior_cell_id=prior, weights=weights, n_threads=n_threads)
    with tempfile.TemporaryDirectory(prefix="septum_repro_") as td:
        d = Path(td)
        xa = np.ascontiguousarray(x, np.float64); xa.tofile(d / "x.f64")
        ya = np.ascontiguousarray(y, np.float64); ya.tofile(d / "y.f64")
        ga = np.ascontiguousarray(g, np.int32); ga.tofile(d / "g.i32")
        zc = pc = wc = None
        if z is not None:
            za = np.ascontiguousarray(z, np.float64); za.tofile(d / "z.f64")
            zc = septum.Column(d / "z.f64", np.float64)
        if prior is not None:
            pa_arr = np.ascontiguousarray(prior, np.int64); pa_arr.tofile(d / "p.i64")
            pc = septum.Column(d / "p.i64", np.int64)
        if weights is not None:
            wa = np.ascontiguousarray(weights, np.float64); wa.tofile(d / "w.f64")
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


def _make_synthetic_tissue(seed: int = 2026) -> dict[str, np.ndarray]:
    """Deterministic multi-cell-size tissue with two cell sizes, 6 gene types, ambient RNA, and one unstained type."""
    rng = np.random.default_rng(seed)
    n_genes = 60
    n_types = 6
    # Genes 0..14 are nuclear-enriched across cell types; genes 15..59 are cell-type-specific cytoplasmic markers
    nuc_prof = rng.dirichlet(np.concatenate([np.full(15, 2.0), np.full(45, 0.04)]), size=n_types)
    cyto_prof = rng.dirichlet(np.concatenate([np.full(15, 0.04), np.full(45, 0.35)]), size=n_types)
    xs, ys, gs, gt, pr = [], [], [], [], []
    cid = 0
    # 10x10 grid of cells with two distinct physical cell radii (4.8 um and 8.0 um)
    for row in range(10):
        for col in range(10):
            cid += 1
            ctype = (row * 3 + col) % n_types
            cx = col * 20.0 + rng.normal(0.0, 1.2)
            cy = row * 20.0 + rng.normal(0.0, 1.2)
            rad = 8.0 if ctype in (0, 1) else 4.8
            nuc_rad = 2.6 if ctype in (0, 1) else 2.0
            m = int(rng.poisson(150 if ctype in (0, 1) else 100))
            th = rng.uniform(0.0, 2.0 * math.pi, m)
            r = rad * np.sqrt(rng.random(m))
            x = cx + r * np.cos(th)
            y = cy + r * np.sin(th)
            phys_nuc = r <= nuc_rad
            g = np.empty(m, dtype=np.int32)
            n_in = int(phys_nuc.sum())
            if n_in:
                g[phys_nuc] = rng.choice(n_genes, size=n_in, p=nuc_prof[ctype])
            if m - n_in:
                g[~phys_nuc] = rng.choice(n_genes, size=m - n_in, p=cyto_prof[ctype])
            # Leave type 5 completely unstained to test partial-prior discovery
            in_nuc = phys_nuc & (ctype != 5)
            xs.append(x); ys.append(y); gs.append(g)
            gt.append(np.full(m, cid, dtype=np.int64))
            pr.append(np.where(in_nuc, cid, 0).astype(np.int64))
    # Add 12% uniform intercellular ambient RNA
    n_amb = 1400
    xs.append(rng.uniform(-5.0, 185.0, n_amb))
    ys.append(rng.uniform(-5.0, 185.0, n_amb))
    gs.append(rng.integers(0, n_genes, n_amb, dtype=np.int32))
    gt.append(np.zeros(n_amb, dtype=np.int64))
    pr.append(np.zeros(n_amb, dtype=np.int64))
    return {
        "x": np.concatenate(xs),
        "y": np.concatenate(ys),
        "gene_id": np.concatenate(gs),
        "gt": np.concatenate(gt),
        "prior": np.concatenate(pr),
    }


def run_null_suite(n_threads: int = 0) -> dict[str, Any]:
    """Run all 5 mandatory null & invariance classes (both in-memory and streamed)."""
    rng = np.random.default_rng(707)
    res: dict[str, Any] = {}

    # Class 1: depth-preserving Poisson + 3x depth gradient + float32 log1p weights
    for nm, kind in (("depth_poisson_20k", "homog"), ("depth_ramp3x_20k", "ramp3"), ("depth_log1p_f32_20k", "log1p")):
        n = 20_000
        side = math.sqrt(n / 0.5)
        y = rng.uniform(0.0, side, n)
        g = rng.integers(0, 60, n, dtype=np.int32)
        w = None
        if kind == "homog":
            x = rng.uniform(0.0, side, n)
        elif kind == "ramp3":
            u = rng.random(n)
            x = side * ((-1.0 + np.sqrt(1.0 + 8.0 * u)) / 2.0)
        else:
            x = rng.uniform(0.0, side, n)
            w = np.log1p(rng.poisson(1.5, n).astype(np.float32) + 1.0).astype(np.float64)
        rm, exact = _run_stream_parity(x, y, g, weights=w, n_threads=n_threads)
        res[nm] = {"n_cells": int(rm.n_cells), "stream_exact": exact, "pass": (rm.n_cells == 0 and exact)}

    # Class 5: structureless inputs across 3 constant-density sizes (2D + 3D)
    for nm, n, is_3d in (("struct_2d_5k", 5_000, False), ("struct_2d_25k", 25_000, False), ("struct_3d_20k", 20_000, True)):
        side = math.sqrt(n / 0.5)
        x = rng.uniform(0.0, side, n)
        y = rng.uniform(0.0, side, n)
        z = rng.uniform(0.0, 24.0, n) if is_3d else None
        g = rng.integers(0, 60, n, dtype=np.int32)
        rm, exact = _run_stream_parity(x, y, g, z=z, n_threads=n_threads)
        res[nm] = {"n_cells": int(rm.n_cells), "stream_exact": exact, "pass": (rm.n_cells == 0 and exact)}

    # Class 2 (row/gene shuffle), Class 3 (5-seed determinism), & Class 4-equivalent (XY transpose + 100x scale invariance)
    syn = _make_synthetic_tissue(seed=101)
    x, y, g = syn["x"], syn["y"], syn["gene_id"]
    r0 = septum.segment(x, y, g, n_threads=n_threads)
    perm = rng.permutation(x.size)
    gperm = rng.permutation(int(g.max()) + 1).astype(np.int32)
    rp = septum.segment(x[perm], y[perm], gperm[g[perm]], n_threads=n_threads)
    inv = np.empty_like(perm); inv[perm] = np.arange(perm.size)
    shuf_ari = _score_1to1_f1(rp.cell_id[inv], r0.cell_id)["ba_ari"]
    res["shuffle_invariance"] = {"ba_ari": shuf_ari, "pass": shuf_ari >= 0.9999}

    flips = [float(np.mean(r0.cell_id != septum.segment(x, y, g, n_threads=n_threads).cell_id)) for _ in range(5)]
    res["determinism_5runs"] = {"max_flip_share": round(max(flips), 6), "pass": max(flips) == 0.0}

    r_tr = septum.segment(y, x, g, n_threads=n_threads)
    tr_f1 = _score_1to1_f1(r_tr.cell_id, r0.cell_id)["f1"]
    r_sc = septum.segment(x * 100.0, y * 100.0, g, n_threads=n_threads)
    sc_f1 = _score_1to1_f1(r_sc.cell_id, r0.cell_id)["f1"]
    res["transpose_and_100x_scale_invariance"] = {
        "xy_transpose_f1": tr_f1,
        "scale_100x_f1": sc_f1,
        "pass": (tr_f1 >= 0.9999 and sc_f1 >= 0.9999),
    }
    return res


def run_quick(n_threads: int = 0) -> dict[str, Any]:
    """Fast offline verification (< 30 s, zero downloads, numpy-only)."""
    t0 = time.perf_counter()
    nulls = run_null_suite(n_threads=n_threads)

    syn = _make_synthetic_tissue(seed=2026)
    x, y, g, gt, pr = syn["x"], syn["y"], syn["gene_id"], syn["gt"], syn["prior"]

    t_sf = time.perf_counter()
    r_sf, sf_exact = _run_stream_parity(x, y, g, n_threads=n_threads)
    dt_sf = time.perf_counter() - t_sf

    t_pr = time.perf_counter()
    r_pr, pr_exact = _run_stream_parity(x, y, g, prior=pr, n_threads=n_threads)
    dt_pr = time.perf_counter() - t_pr

    t_v5 = time.perf_counter()
    v5 = _voronoi_radius_baseline(x, y, pr, radius_um=5.0)
    dt_v5 = time.perf_counter() - t_v5

    rows = [
        {"method": "SEPTUM (prior-guided, mem==stream)", "all_f1": _score_1to1_f1(r_pr.cell_id, gt)["f1"], "cyto_f1": _score_1to1_f1(r_pr.cell_id, gt, pr)["f1"], "n_cells": int(r_pr.n_cells), "stream_exact": pr_exact, "wall_s": round(dt_pr, 3)},
        {"method": "SEPTUM (stain-free, mem==stream)",   "all_f1": _score_1to1_f1(r_sf.cell_id, gt)["f1"], "cyto_f1": _score_1to1_f1(r_sf.cell_id, gt, pr)["f1"], "n_cells": int(r_sf.n_cells), "stream_exact": sf_exact, "wall_s": round(dt_sf, 3)},
        {"method": "5 um Voronoi expansion (baseline)",  "all_f1": _score_1to1_f1(v5, gt)["f1"],           "cyto_f1": _score_1to1_f1(v5, gt, pr)["f1"],           "n_cells": int(np.unique(v5[v5 > 0]).size), "stream_exact": None, "wall_s": round(dt_v5, 3)},
    ]

    all_pass = all(v["pass"] for v in nulls.values()) and sf_exact and pr_exact
    summary = {
        "mode": "quick",
        "septum_version": septum.__version__,
        "n_threads": int(n_threads or septum.default_threads()),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "all_checks_pass": all_pass,
        "nulls": nulls,
        "synthetic_multi_size_and_unstained": rows,
    }
    return summary


def _download_xenium_transcripts(name: str, spec: dict[str, str], data_dir: Path) -> Path:
    """Download an official CC BY 4.0 10x Genomics Xenium bundle and extract transcripts.parquet."""
    ds_dir = data_dir / name
    ds_dir.mkdir(parents=True, exist_ok=True)
    pq_path = ds_dir / "transcripts.parquet"
    if pq_path.is_file() and pq_path.stat().st_size > 0:
        return pq_path
    zip_path = ds_dir / "outs.zip"
    if not zip_path.is_file():
        print(f"[download] {spec['label']} ({spec['license']}) -> {zip_path}", flush=True)
        req = urllib.request.Request(spec["url"], headers={"User-Agent": "curl/8.0"})
        with urllib.request.urlopen(req) as resp, open(zip_path, "wb") as fh:
            shutil.copyfileobj(resp, fh, length=4 * 1024 * 1024)
    print(f"[extract] transcripts.parquet from {zip_path}", flush=True)
    with zipfile.ZipFile(zip_path) as zf:
        member = next(m for m in zf.namelist() if m.endswith("transcripts.parquet"))
        with zf.open(member) as src, open(pq_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=4 * 1024 * 1024)
    return pq_path


def run_all(data_dir: Path, datasets: list[str] | None, n_threads: int = 0) -> dict[str, Any]:
    """Download official CC BY 4.0 Xenium multimodal slides and benchmark SEPTUM against 5 um Voronoi nuclear expansion."""
    t0 = time.perf_counter()
    nulls = run_null_suite(n_threads=n_threads)
    selected = datasets or list(PUBLIC_DATASETS.keys())

    # Report optional external incumbents on PATH without requiring them
    print("[info] Benchmarking SEPTUM (prior-guided and stain-free) against 5 um Voronoi nuclear expansion.", flush=True)

    results: dict[str, Any] = {}
    for name in selected:
        if name not in PUBLIC_DATASETS:
            raise ValueError(f"Unknown dataset {name!r}; choose from {sorted(PUBLIC_DATASETS)}")
        pq_path = _download_xenium_transcripts(name, PUBLIC_DATASETS[name], data_dir)
        tx = septum.load_transcripts(pq_path)
        x, y, z, g, pr = tx["x"], tx["y"], tx["z"], tx["gene_id"], tx["prior_cell_id"]
        # Load reference multimodal cell_id directly from the same Parquet file for scoring
        import pyarrow.parquet as pq
        tbl = pq.read_table(pq_path, columns=["cell_id", "qv", "feature_name"])
        qv = tbl.column("qv").to_numpy(zero_copy_only=False).astype(np.float64)
        fnames = [v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v) for v in tbl.column("feature_name").to_pylist()]
        from septum.io import is_control_gene
        keep = np.isfinite(qv) & (qv >= 20.0) & np.array([not is_control_gene(s) for s in fnames], dtype=np.bool_)
        craw = np.asarray([v.decode("utf-8", "replace") if isinstance(v, (bytes, bytearray)) else str(v) for v in tbl.column("cell_id").to_pylist()], dtype=object)[keep]
        valid = (craw != "UNASSIGNED") & (craw != "") & (craw != "0") & (craw != "-1")
        ref = np.zeros(craw.size, dtype=np.int64)
        if np.any(valid):
            _, inv = np.unique(craw[valid], return_inverse=True)
            ref[valid] = inv + 1

        t_pr = time.perf_counter()
        r_pr, pr_exact = _run_stream_parity(x, y, g, z=z, prior=pr, n_threads=n_threads)
        dt_pr = time.perf_counter() - t_pr

        t_sf = time.perf_counter()
        r_sf, sf_exact = _run_stream_parity(x, y, g, z=z, n_threads=n_threads)
        dt_sf = time.perf_counter() - t_sf

        v3 = _voronoi_radius_baseline(x, y, pr, 3.0) if pr is not None else np.zeros_like(ref)
        v5 = _voronoi_radius_baseline(x, y, pr, 5.0) if pr is not None else np.zeros_like(ref)

        results[name] = {
            "n_transcripts": int(x.size),
            "septum_prior": {**_score_1to1_f1(r_pr.cell_id, ref, pr), "all_f1": _score_1to1_f1(r_pr.cell_id, ref)["f1"], "stream_exact": pr_exact, "wall_s": round(dt_pr, 2)},
            "septum_stain_free": {**_score_1to1_f1(r_sf.cell_id, ref, pr), "all_f1": _score_1to1_f1(r_sf.cell_id, ref)["f1"], "stream_exact": sf_exact, "wall_s": round(dt_sf, 2)},
            "voronoi_3um": {**_score_1to1_f1(v3, ref, pr), "all_f1": _score_1to1_f1(v3, ref)["f1"]},
            "voronoi_5um": {**_score_1to1_f1(v5, ref, pr), "all_f1": _score_1to1_f1(v5, ref)["f1"]},
        }

    summary = {
        "mode": "all",
        "septum_version": septum.__version__,
        "n_threads": int(n_threads or septum.default_threads()),
        "total_wall_s": round(time.perf_counter() - t0, 2),
        "optional_incumbents_found": {k: bool(v) for k, v in incumbents.items()},
        "nulls": nulls,
        "datasets": results,
    }
    out_p = data_dir / "reproduce_summary.json"
    out_p.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _print_table(summary: dict[str, Any]) -> None:
    print(f"\nSEPTUM {summary['septum_version']} reproduction ({summary['mode']} mode, {summary['n_threads']} threads, {summary['total_wall_s']} s)")
    print("-" * 82)
    print("Null & Invariance Suite (in-memory & streamed):")
    for k, v in summary["nulls"].items():
        status = "PASS" if v["pass"] else "FAIL"
        detail = ", ".join(f"{dk}={dv}" for dk, dv in v.items() if dk != "pass")
        print(f"  [{status}] {k:36s} {detail}")
    if "synthetic_multi_size_and_unstained" in summary:
        print("\nMulti-Cell-Size & Unstained-Type Micro-Benchmark:")
        print(f"  {'Method':38s} {'All F1':>8s} {'Cyto F1':>8s} {'Cells':>7s} {'Stream==Mem':>12s} {'Time(s)':>8s}")
        for r in summary["synthetic_multi_size_and_unstained"]:
            se = "exact" if r["stream_exact"] is True else ("DRIFT" if r["stream_exact"] is False else "-")
            print(f"  {r['method']:38s} {r['all_f1']:8.4f} {r['cyto_f1']:8.4f} {r['n_cells']:7d} {se:>12s} {r['wall_s']:8.3f}")
    if "datasets" in summary:
        print("\nPublic CC BY 4.0 Xenium Benchmarks (cyto F1 / all F1):")
        for ds, d in summary["datasets"].items():
            print(
                f"  {ds} ({d['n_transcripts']:,} tx): "
                f"SEPTUM-Prior={d['septum_prior']['f1']:.4f}/{d['septum_prior']['all_f1']:.4f} | "
                f"SEPTUM-SF={d['septum_stain_free']['f1']:.4f}/{d['septum_stain_free']['all_f1']:.4f} | "
                f"Voronoi-3um={d['voronoi_3um']['f1']:.4f} | Voronoi-5um={d['voronoi_5um']['f1']:.4f}"
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Reproduce SEPTUM null calibration and spatial segmentation benchmarks.")
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--quick", action="store_true", help="Fast (<30 s) offline null suite + synthetic micro-benchmark (no downloads).")
    grp.add_argument("--all", action="store_true", help="Download public CC BY 4.0 Xenium datasets and run full benchmark suite.")
    ap.add_argument("--data-dir", type=Path, default=Path("./data"), help="Directory for downloaded public datasets and summary JSON.")
    ap.add_argument("--dataset", action="append", default=None, help="Specific dataset key(s) for --all (repeatable).")
    ap.add_argument("-t", "--threads", type=int, default=0, help="Worker threads (0 = auto CPU affinity).")
    ap.add_argument("--out", type=Path, default=None, help="Optional path to write JSON results.")
    args = ap.parse_args(argv)

    if args.quick:
        summary = run_quick(n_threads=args.threads)
    else:
        summary = run_all(args.data_dir, args.dataset, n_threads=args.threads)

    _print_table(summary)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0 if summary.get("all_checks_pass", True) else 1


if __name__ == "__main__":
    raise SystemExit(main())
