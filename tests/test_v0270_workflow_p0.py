"""Comprehensive expert-workflow P0/P1 regression tests (SP-01..SP-09)."""
from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

import septum
from septum.cli import main as cli_main
from septum.io import load_transcripts
from septum.result import SegmentationResult


def _ring_area(ring: list[list[float]]) -> float:
    return 0.5 * sum(ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1] for i in range(len(ring) - 1))


def test_sp01_xenium_qv_and_control_probe_filtering_mem_and_stream(tmp_path: Path):
    """SP-01: load_transcripts() and segment_stream() filter qv < 20 and control/blank codewords by default."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    genes = [
        "ACTB", "GAPDH", "MALAT1", "ACTB",
        "NegControlProbe_0001", "NegControlCodeword_0500", "UnassignedCodeword_0012",
        "DeprecatedCodeword_0003", "BLANK_0042", "Blank-9", "NegPrb17", "SystemControl_1",
        "GAPDH", "MALAT1",
    ]
    qvs = [35.0, 28.0, 20.0, 19.9, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0, 5.0, 45.0]
    n = len(genes)
    tbl = pa.table({
        "transcript_id": pa.array(np.arange(100, 100 + n, dtype=np.int64)),
        "x_location": pa.array(np.linspace(1.0, 50.0, n, dtype=np.float64)),
        "y_location": pa.array(np.linspace(2.0, 60.0, n, dtype=np.float64)),
        "feature_name": pa.array(genes, type=pa.string()),
        "qv": pa.array(qvs, type=pa.float64()),
    })
    fp = tmp_path / "xenium_raw.parquet"
    pq.write_table(tbl, fp)

    from septum.io import is_control_gene
    d = load_transcripts(fp)
    assert d["x"].size == 4
    assert d["n_dropped_qv"] == 2
    assert d["n_dropped_controls"] == 8
    assert not any(is_control_gene(g) for g in d["gene_names"])
    assert set(d["gene_names"]) == {"ACTB", "GAPDH", "MALAT1"}
    assert "transcript_id" in d and d["transcript_id"].size == 4

    # Opt-out returns all 14 raw rows
    d_raw = load_transcripts(fp, min_qv=None, filter_controls=False)
    assert d_raw["x"].size == n

    # Streaming path applies identical filtering!
    rs = septum.segment_stream(fp, tmp_path / "st_out", n_threads=1)
    assert rs.n_transcripts == 4
    assert not any(is_control_gene(g) for g in (rs.gene_names or ()))


def test_sp02_single_polygon_no_dropped_small_cells_xenium_ranger_and_spatialdata(tmp_path: Path):
    """SP-02: Every cell_id > 0 (incl. 1-pt, 2-pt, collinear, and disjoint clusters) gets ONE valid CCW Polygon, plus XR & SpatialData bundles."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("anndata")
    pytest.importorskip("shapely")
    import pandas as pd

    rng = np.random.default_rng(7)
    xs, ys, zs, gs, cids = [], [], [], [], []
    # 5 regular cells + 1 two-point cell + 1 single-point cell + 1 collinear 4-point cell + 1 disjoint bimodal cell + 5 noise rows
    for c in range(1, 6):
        th = rng.uniform(0, 2 * np.pi, 25)
        r = 4.0 * np.sqrt(rng.random(25))
        xs.append(30.0 * c + r * np.cos(th)); ys.append(20.0 + r * np.sin(th)); zs.append(rng.uniform(0, 6, 25))
        gs.append(rng.integers(0, 6, 25, dtype=np.int32)); cids.append(np.full(25, c, np.int64))
    # 2-pt cell (id=6), 1-pt cell (id=7), collinear cell (id=8), disjoint 2-cluster cell (id=9)
    xs.extend([np.array([1.0, 2.0]), np.array([5.0]), np.array([10.0, 11.0, 12.0, 13.0]), np.array([200., 201., 200., 201., 240., 241., 240., 241.]), np.array([90., 91., 92., 93., 94.])])
    ys.extend([np.array([1.0, 1.5]), np.array([5.0]), np.array([10.0, 10.0, 10.0, 10.0]), np.array([200., 200., 201., 201., 240., 240., 241., 241.]), np.array([90., 91., 92., 93., 94.])])
    zs.extend([np.array([1.0, 2.0]), np.array([1.0]), np.array([1.0, 1.5, 2.0, 2.5]), np.linspace(0, 5, 8), np.zeros(5)])
    gs.extend([np.array([0, 1], np.int32), np.array([2], np.int32), np.array([0, 1, 2, 3], np.int32), np.arange(8, dtype=np.int32) % 6, np.zeros(5, np.int32)])
    cids.extend([np.array([6, 6], np.int64), np.array([7], np.int64), np.array([8, 8, 8, 8], np.int64), np.full(8, 9, np.int64), np.zeros(5, np.int64)])

    x, y, z, g, cid = map(np.concatenate, (xs, ys, zs, gs, cids))
    post = np.where(cid > 0, 0.92, 0.12)
    gnames = [f"G{i}" for i in range(6)]
    tx_ids = np.arange(1000, 1000 + x.size, dtype=np.int64)
    res = SegmentationResult(cell_id=cid, posterior=post, diagnostics={"n_cells": 9, "dim": 3}, gene_names=tuple(gnames))

    # 1. GeoJSON: exact 1-to-1 match for ALL 9 positive cells, strictly single valid CCW Polygon (ZERO MultiPolygon!)
    gj = tmp_path / "cells.geojson"
    res.save_geojson(gj, x=x, y=y, n_threads=2)
    fc = json.loads(gj.read_text(encoding="utf-8"))
    feat_ids = [int(f["properties"]["cell_id"]) for f in fc["features"]]
    assert feat_ids == list(range(1, 10))
    for feat in fc["features"]:
        assert feat["geometry"]["type"] == "Polygon"
        ring = feat["geometry"]["coordinates"][0]
        assert ring[0] == ring[-1] and len(ring) >= 4
        assert _ring_area(ring) > 0.0

    # 2. Xenium Ranger export bundle
    xr_dir = res.save_xenium_ranger(tmp_path / "xr", x=x, y=y, gene_id=g, z=z, gene_names=gnames, transcript_id=tx_ids)
    xr_df = pd.read_csv(xr_dir / "segmentation.csv")
    assert list(xr_df.columns) == ["transcript_id", "cell", "x", "y", "z", "gene", "assignment_confidence", "is_noise"]
    assert len(xr_df) == x.size
    assert int(xr_df["is_noise"].sum()) == 5
    xr_fc = json.loads((xr_dir / "segmentation_polygons_2d.json").read_text(encoding="utf-8"))
    assert {int(f["properties"]["cell"]) for f in xr_fc["features"]} == set(range(1, 10))
    assert all(f["geometry"]["type"] == "Polygon" for f in xr_fc["features"])

    # 3. SpatialData OME-Zarr export bundle
    sd_dir = res.save_spatialdata(tmp_path / "sd.zarr", x=x, y=y, gene_id=g, z=z, gene_names=gnames)
    assert (sd_dir / "zarr.json").is_file() or ((sd_dir / ".zgroup").is_file() and (sd_dir / ".zattrs").is_file())
    sh_tbl = pq.read_table(sd_dir / "shapes/cell_boundaries/shapes.parquet")
    assert sh_tbl.num_rows == 9
    assert b"geo" in (sh_tbl.schema.metadata or {})
    pt_tbl = pq.read_table(sd_dir / "points/transcripts/points.parquet")
    assert pt_tbl.num_rows == x.size
    assert (sd_dir / "tables/table").exists() or (sd_dir / "tables/table.h5ad").is_file()


def test_sp03_sp09_auto_threads_and_sched_getaffinity_clamping():
    """SP-03 & SP-09: default_threads() respects sched_getaffinity, n_threads=0 auto-detects, and negative raises."""
    dt = septum.default_threads()
    assert isinstance(dt, int) and dt >= 1
    if hasattr(os, "sched_getaffinity"):
        assert dt == len(os.sched_getaffinity(0))
    rng = np.random.default_rng(13)
    x = rng.uniform(0, 40, 200); y = rng.uniform(0, 40, 200); g = rng.integers(0, 10, 200, dtype=np.int32)
    r_auto = septum.segment(x, y, g)
    r_one = septum.segment(x, y, g, n_threads=1)
    assert np.array_equal(r_auto.cell_id, r_one.cell_id)
    with pytest.raises(ValueError):
        septum.segment(x, y, g, n_threads=-1)


def test_sp04_parquet_column_projection(tmp_path: Path, monkeypatch):
    """SP-04: load_transcripts() must pass columns=[...] projection to pq.read_table(), never reading unused columns."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    n = 500
    cols = {
        "x_location": np.linspace(0.0, 50.0, n),
        "y_location": np.linspace(0.0, 50.0, n),
        "feature_name": ["ACTB"] * n,
        "qv": np.full(n, 30.0),
    }
    for k in range(16):
        cols[f"unused_col_{k}"] = np.full(n, f"payload_{k}" * 10)
    fp = tmp_path / "wide20.parquet"
    pq.write_table(pa.table(cols), fp)

    seen_cols: list[list[str] | None] = []
    real_read = pq.read_table
    def _spy_read(source, columns=None, **kw):
        seen_cols.append(list(columns) if columns is not None else None)
        return real_read(source, columns=columns, **kw)
    monkeypatch.setattr(pq, "read_table", _spy_read)
    d = load_transcripts(fp)
    assert d["x"].size == n
    assert seen_cols and seen_cols[0] is not None
    assert len(seen_cols[0]) <= 5
    assert not any(c.startswith("unused_col_") for c in seen_cols[0])


def test_sp05_cosmx_pixel_vs_z_unit_guard(tmp_path: Path):
    pytest.importorskip('pandas')
    """SP-05: CosMx x_global_px/y_global_px alongside z warns without pixel_size_um and scales cleanly when given."""
    p = tmp_path / "cosmx_tx.csv"
    p.write_text("x_global_px,y_global_px,z,target\n100,200,1,ACTB\n110,210,2,GAPDH\n", encoding="utf-8")
    with pytest.warns(UserWarning, match="pixel_size_um"):
        d_raw = load_transcripts(p)
    assert np.allclose(d_raw["x"], [100.0, 110.0])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        d_um = load_transcripts(p, pixel_size_um=0.12028, z_step_um=0.8)
    assert np.allclose(d_um["x"], [12.028, 13.2308])
    assert np.allclose(d_um["z"], [0.8, 1.6])


def test_sp06_anndata_int32_csr_and_morphology_columns(tmp_path: Path):
    """SP-06: to_anndata() produces int32 CSR counts for integer transcripts and standard morphology obs + spatialdata_attrs."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(19)
    n = 150
    x = np.concatenate([rng.normal(10, 2, 50), rng.normal(40, 2, 50), rng.normal(70, 2, 50)])
    y = np.concatenate([rng.normal(10, 2, 50), rng.normal(40, 2, 50), rng.normal(70, 2, 50)])
    z = rng.uniform(0, 8, n)
    g = rng.integers(0, 12, n, dtype=np.int32)
    cid = np.repeat(np.array([1, 2, 3], dtype=np.int64), 50)
    res = SegmentationResult(cell_id=cid, posterior=np.full(n, 0.9), diagnostics={"n_cells": 3, "dim": 3})

    adata = res.to_anndata(x, y, g, z=z)
    assert adata.X.dtype == np.int32
    for col in ("n_transcripts", "n_genes_by_counts", "cell_area", "volume", "region"):
        assert col in adata.obs.columns
    assert np.all(adata.obs["cell_area"].to_numpy() > 0.0)
    assert np.all(adata.obs["volume"].to_numpy() > 0.0)
    assert adata.uns["spatialdata_attrs"] == {"region": "cell_boundaries", "region_key": "region", "instance_key": "cell_id"}

    # Fractional weights fall back cleanly to float64
    adata_f = res.to_anndata(x, y, g, weights=np.full(n, 0.5))
    assert adata_f.X.dtype == np.float64


def test_sp07_stereoseq_gem_gz_and_visium_hd_loaders(tmp_path: Path):
    """SP-07: load_transcripts() loads Stereo-seq .gem.gz (with # comments) and Visium HD square_002um directory."""
    h5py = pytest.importorskip("h5py")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    # 1. Stereo-seq .gem.gz with # comment header!
    gem_p = tmp_path / "sample.gem.gz"
    with gzip.open(gem_p, "wt", encoding="utf-8") as fh:
        fh.write("#FileFormat=GEM0.1\n#SortedBy=None\ngeneID\tx\ty\tMIDCount\nACTB\t10\t20\t3\nGAPDH\t12\t22\t2\nBLANK_01\t15\t25\t5\n")
    dg = load_transcripts(gem_p)
    assert dg["x"].size == 2
    assert np.allclose(dg["weights"], [3.0, 2.0])
    assert dg["n_dropped_controls"] == 1

    # 2. Visium HD square_002um directory!
    vhd = tmp_path / "square_002um"
    (vhd / "spatial").mkdir(parents=True)
    pq.write_table(pa.table({
        "barcode": ["s_002um_00001_00001-1", "s_002um_00001_00002-1"],
        "in_tissue": [1, 1],
        "array_row": [1, 1],
        "array_col": [1, 2],
        "pxl_row_in_fullres": [100.0, 100.0],
        "pxl_col_in_fullres": [200.0, 208.0],
    }), vhd / "spatial/tissue_positions.parquet")
    (vhd / "spatial/scalefactors_json.json").write_text(json.dumps({"microns_per_pixel": 0.25}), encoding="utf-8")
    with h5py.File(vhd / "filtered_feature_bc_matrix.h5", "w") as hf:
        m = hf.create_group("matrix")
        m.create_dataset("barcodes", data=np.array([b"s_002um_00001_00001-1", b"s_002um_00001_00002-1"]))
        m.create_dataset("data", data=np.array([4, 2, 1], dtype=np.int32))
        m.create_dataset("indices", data=np.array([0, 1, 2], dtype=np.int32))
        m.create_dataset("indptr", data=np.array([0, 2, 3], dtype=np.int64))
        f = m.create_group("features")
        f.create_dataset("name", data=np.array([b"ACTB", b"GAPDH", b"NegControlProbe_1"]))
    dv = load_transcripts(vhd)
    assert dv["x"].size == 2
    assert np.allclose(dv["x"], [50.0, 50.0])
    assert np.allclose(dv["weights"], [4.0, 2.0])
    assert dv["n_dropped_controls"] == 1


def test_sp08_cli_flags_enriched_assignments_xenium_ranger_spatialdata_and_locate_stain(tmp_path: Path):
    """SP-08: CLI exposes --min-qv, --locate-stain, --xenium-ranger, --spatialdata and writes enriched assignments.parquet."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    pytest.importorskip("anndata")
    pytest.importorskip("shapely")

    rng = np.random.default_rng(29)
    xs, ys, gs, prs = [], [], [], []
    cid = 0
    for ix in range(4):
        for iy in range(4):
            cid += 1
            cx, cy = ix * 14.0 + 10.0, iy * 14.0 + 10.0
            qx = rng.normal(0, 2.2, 60); qy = rng.normal(0, 2.2, 60)
            xs.append(cx + qx); ys.append(cy + qy)
            gs.append(rng.integers(0, 8, 60, dtype=np.int32))
            prs.append(np.where(qx * qx + qy * qy <= 4.0, cid, 0).astype(np.int64))
    x, y, g, pr = map(np.concatenate, (xs, ys, gs, prs))
    gnames = [f"GENE_{i}" for i in range(8)]
    # Add 4 low-qv + 4 NegControlCodeword rows!
    x_all = np.concatenate([x, np.full(8, 25.0)])
    y_all = np.concatenate([y, np.full(8, 25.0)])
    feat_all = [gnames[int(i)] for i in g] + ["GENE_0"] * 4 + ["NegControlCodeword_9"] * 4
    pr_all = np.concatenate([pr, np.zeros(8, dtype=np.int64)])
    qv_all = np.concatenate([np.full(x.size, 35.0), np.full(4, 10.0), np.full(4, 35.0)])
    inp = tmp_path / "slide.parquet"
    pq.write_table(pa.table({
        "transcript_id": np.arange(x_all.size, dtype=np.int64),
        "x_location": x_all,
        "y_location": y_all,
        "feature_name": feat_all,
        "prior_cell_id": pr_all,
        "qv": qv_all,
    }), inp)

    out_dir = tmp_path / "out"
    rc = cli_main([
        str(inp), "-o", str(out_dir), "--min-qv", "20", "--locate-stain",
        "--anndata", "--polygons", "--xenium-ranger", "--spatialdata",
    ])
    assert rc == 0
    summ = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summ["n_dropped_qv"] == 4 and summ["n_dropped_controls"] == 4
    assert summ["n_transcripts"] == x.size
    asgn = pq.read_table(out_dir / "assignments.parquet")
    for col in ("row_index", "transcript_id", "x", "y", "gene", "cell_id", "posterior", "is_noise"):
        assert col in asgn.column_names
    assert (out_dir / "cells.h5ad").is_file()
    assert (out_dir / "cell_polygons.geojson").is_file()
    assert (out_dir / "xenium_ranger/segmentation.csv").is_file()
    assert (out_dir / "xenium_ranger/segmentation_polygons_2d.json").is_file()
    assert (out_dir / "spatialdata.zarr/shapes/cell_boundaries/shapes.parquet").is_file()

def test_sp02_large_int64_cell_id_geojson_no_overflow(tmp_path):
    """Regression for R1 Blocker #1: int64 cell_id >= 10**18 must serialize valid GeoJSON with zero stack overflow."""
    import json
    from septum import _core
    from septum.result import SegmentationResult

    rng = np.random.default_rng(702)
    base_id = 10**18
    xs, ys, cids = [], [], []
    for k in range(5):
        cx, cy = 20.0 * k, 15.0 * k
        th = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
        xs.append(cx + 4.0 * np.cos(th))
        ys.append(cy + 4.0 * np.sin(th))
        cids.append(np.full(16, base_id + k, dtype=np.int64))
    x = np.concatenate(xs); y = np.concatenate(ys); cid = np.concatenate(cids)
    res = SegmentationResult(cell_id=cid, posterior=np.full(cid.size, 0.95), diagnostics={"n_cells": 5, "dim": 2})
    gj = tmp_path / "large_ids.geojson"
    res.save_geojson(gj, x=x, y=y, n_threads=2)
    raw = gj.read_bytes()
    assert b"\x00" not in raw
    doc = json.loads(raw.decode("utf-8"))
    assert len(doc["features"]) == 5
    got_ids = sorted(int(f["properties"]["cell_id"]) for f in doc["features"])
    assert got_ids == [base_id + k for k in range(5)]

    # Verify explicit FFI bounds validation raises ValueError on mismatched/OOB spans
    with pytest.raises(ValueError):
        _core.geojson_bytes(x, y, np.array([0], np.int64), np.array([x.size + 1], np.int64), np.array([base_id], np.int64), 0.5, 1)
    with pytest.raises(ValueError):
        _core.cell_hulls(x, y[:10], np.array([0], np.int64), np.array([5], np.int64), 0.5, 1)


def test_sp05_stream_cosmx_pixel_parquet_with_z_warns_cleanly(tmp_path: Path):
    """Streaming CosMx pixel-coordinate Parquet with Z and no pixel_size_um emits UserWarning instead of NameError."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    rng = np.random.default_rng(2805)
    n = 120
    inp = tmp_path / "cosmx_px_z.parquet"
    pq.write_table(pa.table({
        "x_global_px": pa.array(rng.uniform(0.0, 500.0, n)),
        "y_global_px": pa.array(rng.uniform(0.0, 500.0, n)),
        "z": pa.array(rng.uniform(0.0, 5.0, n)),
        "target": pa.array([f"G{i % 6}" for i in range(n)], type=pa.string()),
    }), inp)
    import warnings as _w
    with _w.catch_warnings(record=True) as caught:
        _w.simplefilter("always")
        res = septum.segment_stream(inp, output=tmp_path / "out", scratch=tmp_path / "scr", n_threads=2)
    assert any("pixel coordinates" in str(w.message) for w in caught), f"Expected pixel coordinates warning, got {[str(w.message) for w in caught]}"
    assert res.n_transcripts == n
