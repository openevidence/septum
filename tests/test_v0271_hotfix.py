"""Regression tests for SEPTUM v0.27.1 hotfixes (Bug #1 row_index/transcript_id join & Bug #2 SpatialData Zarr)."""
from __future__ import annotations

import builtins
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import septum
from septum.cli import main as cli_main


def _make_xenium_like_dataset(rng: np.random.Generator):
    """Create 12 cells interleaved with low-qv (qv < 20) and NegControlProbe_* rows + unique transcript_id."""
    xs, ys, genes, qvs, tx_ids, priors = [], [], [], [], [], []
    tx_counter = 500_000
    for cid in range(1, 13):
        cx = 20.0 + ((cid - 1) % 4) * 28.0
        cy = 20.0 + ((cid - 1) // 4) * 28.0
        for j in range(45):
            # Interleave low-QV and control rows throughout every cell!
            if j % 7 == 0:
                xs.append(cx + float(rng.normal(0, 1.5)))
                ys.append(cy + float(rng.normal(0, 1.5)))
                genes.append("NegControlProbe_001")
                qvs.append(35.0)
                tx_ids.append(tx_counter); tx_counter += 1
                priors.append(cid)
            elif j % 11 == 0:
                xs.append(cx + float(rng.normal(0, 1.5)))
                ys.append(cy + float(rng.normal(0, 1.5)))
                genes.append(f"Gene_{j % 6}")
                qvs.append(12.5)  # dropped by default min_qv=20.0
                tx_ids.append(tx_counter); tx_counter += 1
                priors.append(cid)
            else:
                dx = float(rng.normal(0, 2.2))
                dy = float(rng.normal(0, 2.2))
                xs.append(cx + dx)
                ys.append(cy + dy)
                genes.append(f"Gene_{j % 6}")
                qvs.append(38.0)
                tx_ids.append(tx_counter); tx_counter += 1
                priors.append(cid if (dx * dx + dy * dy) <= 4.0 else 0)
    return {
        "x_location": np.array(xs, dtype=np.float64),
        "y_location": np.array(ys, dtype=np.float64),
        "feature_name": np.array(genes, dtype=object),
        "qv": np.array(qvs, dtype=np.float64),
        "transcript_id": np.array(tx_ids, dtype=np.int64),
        "prior_cell_id": np.array(priors, dtype=np.int64),
    }


def test_bug1_filtered_row_index_and_transcript_id_join_parquet_mem_and_stream(tmp_path: Path):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    raw = _make_xenium_like_dataset(np.random.default_rng(271))
    inp = tmp_path / "xenium_interleaved.parquet"
    pq.write_table(pa.table({
        "transcript_id": pa.array(raw["transcript_id"]),
        "x_location": pa.array(raw["x_location"]),
        "y_location": pa.array(raw["y_location"]),
        "feature_name": pa.array(raw["feature_name"].tolist(), type=pa.string()),
        "qv": pa.array(raw["qv"]),
        "prior_cell_id": pa.array(raw["prior_cell_id"]),
    }), inp)
    n_raw = len(raw["transcript_id"])
    expected_keep = np.flatnonzero(
        (raw["qv"] >= 20.0) & (~np.char.startswith(raw["feature_name"].astype(str), "NegControl"))
    ).astype(np.int64)
    assert 0 < expected_keep.size < n_raw

    # 1. Default filtering (min_qv=20, filter_controls=True): BOTH normal AND --stream!
    for mode, extra in (("mem", []), ("stream", ["--stream"])):
        od = tmp_path / f"out_{mode}_default"
        rc = cli_main([str(inp), "-o", str(od), "-t", "2", *extra])
        assert rc == 0
        tbl = pq.read_table(od / "assignments.parquet")
        assert "row_index" in tbl.column_names
        assert "transcript_id" in tbl.column_names
        ridx = tbl.column("row_index").to_numpy(zero_copy_only=False)
        txid = tbl.column("transcript_id").to_numpy(zero_copy_only=False)
        assert np.array_equal(ridx, expected_keep), f"{mode}: row_index must match exact unfiltered 0-based indices!"
        assert np.array_equal(txid, raw["transcript_id"][ridx])
        if mode == "mem":
            assert np.max(np.abs(tbl.column("x").to_numpy(zero_copy_only=False) - raw["x_location"][ridx])) == 0.0
            assert np.max(np.abs(tbl.column("y").to_numpy(zero_copy_only=False) - raw["y_location"][ridx])) == 0.0
            assert tbl.column("gene").to_pylist() == raw["feature_name"][ridx].tolist()
        summ = json.loads((od / "summary.json").read_text(encoding="utf-8"))
        assert summ["n_dropped_qv"] > 0 and summ["n_dropped_controls"] > 0

    # Verify mem and --stream produce bit-exact assignments + row_index + transcript_id!
    tm = pq.read_table(tmp_path / "out_mem_default/assignments.parquet")
    ts = pq.read_table(tmp_path / "out_stream_default/assignments.parquet")
    assert np.array_equal(tm.column("row_index").to_numpy(), ts.column("row_index").to_numpy())
    assert np.array_equal(tm.column("transcript_id").to_numpy(), ts.column("transcript_id").to_numpy())
    assert np.array_equal(tm.column("cell_id").to_numpy(), ts.column("cell_id").to_numpy())

    # 2. Unfiltered (--no-filter-controls --min-qv 0): row_index == 0..n_raw-1!
    for mode, extra in (("mem", []), ("stream", ["--stream"])):
        od = tmp_path / f"out_{mode}_raw"
        rc = cli_main([str(inp), "-o", str(od), "--no-filter-controls", "--min-qv", "0", "-t", "2", *extra])
        assert rc == 0
        tbl = pq.read_table(od / "assignments.parquet")
        assert np.array_equal(tbl.column("row_index").to_numpy(), np.arange(n_raw, dtype=np.int64))
        assert np.array_equal(tbl.column("transcript_id").to_numpy(), raw["transcript_id"])


def test_bug1_filtered_row_index_and_transcript_id_csv_no_pyarrow_fallback(tmp_path: Path, monkeypatch):
    pd = pytest.importorskip("pandas")
    raw = _make_xenium_like_dataset(np.random.default_rng(272))
    inp = tmp_path / "xenium_interleaved.csv"
    pd.DataFrame(raw).to_csv(inp, index=False)
    expected_keep = np.flatnonzero(
        (raw["qv"] >= 20.0) & (~np.char.startswith(raw["feature_name"].astype(str), "NegControl"))
    ).astype(np.int64)

    real_import = builtins.__import__
    def block_pyarrow(name, *a, **kw):
        if name == "pyarrow.parquet" or name.startswith("pyarrow.parquet."):
            raise ImportError("blocked pyarrow for CSV fallback test")
        return real_import(name, *a, **kw)
    monkeypatch.setattr(builtins, "__import__", block_pyarrow)

    for mode, extra in (("mem", []), ("stream", ["--stream"])):
        od = tmp_path / f"csv_{mode}"
        rc = cli_main([str(inp), "-o", str(od), "-t", "2", *extra])
        assert rc == 0
        df_out = pd.read_csv(od / "assignments.csv")
        assert [c for c in df_out.columns if c != "z"] == ["row_index", "transcript_id", "x", "y", "gene", "cell_id", "posterior", "is_noise"]
        ridx = df_out["row_index"].to_numpy(dtype=np.int64)
        assert np.array_equal(ridx, expected_keep)
        assert np.array_equal(df_out["transcript_id"].to_numpy(dtype=np.int64), raw["transcript_id"][ridx])


def test_bug2_spatialdata_uniform_zarr_metadata_and_live_read_zarr(tmp_path: Path):
    pytest.importorskip("pyarrow")
    pytest.importorskip("zarr")               # refused without it (tests/test_v0281_io.py)
    rng = np.random.default_rng(273)
    xs, ys, zs, gs = [], [], [], []
    for ix in range(3):
        for iy in range(3):
            cx, cy = 15.0 + ix * 18.0, 15.0 + iy * 18.0
            xs.append(cx + rng.normal(0, 2.2, 80))
            ys.append(cy + rng.normal(0, 2.2, 80))
            zs.append(5.0 + rng.normal(0, 0.8, 80))
            gs.append(rng.integers(0, 8, 80, dtype=np.int32))
    x, y, z, g = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs), np.concatenate(gs)
    gnames = [f"G{i}" for i in range(8)]
    res = septum.segment(x, y, g, gene_names=gnames, n_threads=2)

    for label, z_arg in (("2d", None), ("3d", z)):
        sd_dir = res.save_spatialdata(tmp_path / f"sd_{label}.zarr", x=x, y=y, gene_id=g, z=z_arg, gene_names=gnames, n_threads=2)
        v3_files = list(sd_dir.rglob("zarr.json"))
        v2_files = list(sd_dir.rglob(".zgroup")) + list(sd_dir.rglob(".zattrs")) + list(sd_dir.rglob(".zarray"))
        # NEVER mix Zarr v2 and Zarr v3 metadata files inside the same SpatialData store!
        assert (len(v3_files) > 0) ^ (len(v2_files) > 0), f"Mixed Zarr metadata: v3={len(v3_files)} v2={len(v2_files)}"
        assert (sd_dir / "shapes/cell_boundaries/shapes.parquet").is_file()
        assert (sd_dir / "points/transcripts/points.parquet/part.0.parquet").is_file()

        try:
            import spatialdata
        except ImportError:
            spatialdata = None
        if spatialdata is not None:
            sd = spatialdata.read_zarr(sd_dir)
            assert "cell_boundaries" in sd.shapes
            assert "transcripts" in sd.points
            assert "table" in sd.tables
            sh = sd.shapes["cell_boundaries"]
            pts = sd.points["transcripts"].compute()
            tbl = sd.tables["table"]
            assert len(sh) == res.n_cells
            assert len(pts) == x.size
            assert tbl.n_obs == res.n_cells
            assert set(sh.index.astype(np.int64).tolist()) == set(tbl.obs["cell_id"].astype(np.int64).tolist())


def test_bug2_spatialdata_zero_cells_and_empty_transcripts_live_read_zarr(tmp_path: Path):
    pytest.importorskip("zarr")
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")

    # 1. Pure Poisson noise slide (N > 0, n_cells == 0) in 2D and 3D + end-to-end CLI --spatialdata!
    rng = np.random.default_rng(2710)
    n_noise = 3000
    xn = rng.uniform(0.0, 200.0, n_noise)
    yn = rng.uniform(0.0, 200.0, n_noise)
    zn = rng.uniform(0.0, 10.0, n_noise)
    gn = rng.integers(0, 6, n_noise, dtype=np.int32)
    gnames = [f"G{i}" for i in range(6)]
    res_noise = septum.segment(xn, yn, gn, gene_names=gnames, n_threads=2)
    assert res_noise.n_cells == 0

    # 2. Empty transcripts (N == 0, n_cells == 0) in 2D and 3D!
    xe = np.empty(0, dtype=np.float64)
    ye = np.empty(0, dtype=np.float64)
    ze = np.empty(0, dtype=np.float64)
    ge = np.empty(0, dtype=np.int32)
    res_empty = septum.segment(xe, ye, ge, gene_names=[], n_threads=2)
    assert res_empty.n_cells == 0

    cases = [
        ("zero_cells_2d", res_noise, xn, yn, gn, None, gnames, n_noise),
        ("zero_cells_3d", res_noise, xn, yn, gn, zn, gnames, n_noise),
        ("zero_tx_2d", res_empty, xe, ye, ge, None, [], 0),
        ("zero_tx_3d", res_empty, xe, ye, ge, ze, [], 0),
    ]
    try:
        import spatialdata
    except ImportError:
        spatialdata = None

    for label, res_obj, xv, yv, gv, zv, gn_list, exp_n in cases:
        sd_dir = res_obj.save_spatialdata(tmp_path / f"sd_{label}.zarr", x=xv, y=yv, gene_id=gv, z=zv, gene_names=gn_list, n_threads=2)
        v3_files = list(sd_dir.rglob("zarr.json"))
        v2_files = list(sd_dir.rglob(".zgroup")) + list(sd_dir.rglob(".zattrs")) + list(sd_dir.rglob(".zarray"))
        assert (len(v3_files) > 0) ^ (len(v2_files) > 0), f"{label}: mixed Zarr metadata v3={len(v3_files)} v2={len(v2_files)}"
        assert not (sd_dir / "shapes/cell_boundaries").exists(), f"{label}: 0-cell store must omit empty shapes/cell_boundaries"
        assert (sd_dir / "points/transcripts/points.parquet/part.0.parquet").is_file()
        if spatialdata is not None:
            sd = spatialdata.read_zarr(sd_dir)
            assert dict(sd.shapes) == {}, f"{label}: expected empty sd.shapes"
            assert "transcripts" in sd.points
            assert "table" in sd.tables
            assert len(sd.points["transcripts"].compute()) == exp_n
            assert sd.tables["table"].n_obs == 0

    # 3. End-to-end CLI --spatialdata on pure-noise Parquet slide!
    inp = tmp_path / "noise_zero_cells.parquet"
    pq.write_table(pa.table({
        "x_location": pa.array(xn),
        "y_location": pa.array(yn),
        "feature_name": pa.array([gnames[int(i)] for i in gn], type=pa.string()),
    }), inp)
    od = tmp_path / "out_cli_noise"
    assert cli_main([str(inp), "-o", str(od), "--spatialdata", "-t", "2"]) == 0
    cli_sd = od / "spatialdata.zarr"
    assert not (cli_sd / "shapes/cell_boundaries").exists()
    if spatialdata is not None:
        sd_cli = spatialdata.read_zarr(cli_sd)
        assert dict(sd_cli.shapes) == {}
        assert len(sd_cli.points["transcripts"].compute()) == n_noise
        assert sd_cli.tables["table"].n_obs == 0
