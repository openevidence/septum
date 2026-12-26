from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

import septum
from septum.cli import main as cli_main
from conftest import make_two_type_fixture


def test_count_matrix_and_geojson_atomic_and_symlink_refusal(tmp_path: Path):
    x, y, g, pr, _, G = make_two_type_fixture(seed=55, n_cells=25, tx_per_cell=60, G=16)
    gnames = [f"G{i}" for i in range(G)]
    r = septum.segment(x, y, g, prior_cell_id=pr, gene_names=gnames, compute_polygons=True, backend="cpu")
    X, uc = r.to_count_matrix(g, n_genes=G)
    assert X.shape == (len(uc), G)
    assert int(X.sum()) == int(np.sum(r.cell_id > 0))
    assert r.polygons is not None
    assert r.polygons["type"] == "FeatureCollection"
    assert len(r.polygons["features"]) >= 4

    geo_p = tmp_path / "cells.geojson"
    r.save_geojson(geo_p)
    loaded = json.loads(geo_p.read_text())
    assert loaded["type"] == "FeatureCollection"

    # Symlink destination must be refused
    target = tmp_path / "real.txt"
    target.write_text("keep")
    link = tmp_path / "link.geojson"
    os.symlink(target, link)
    with pytest.raises(ValueError):
        r.save_geojson(link)
    assert target.read_text() == "keep"


def test_cli_exit_codes_and_outputs(tmp_path: Path):
    # Missing file -> exit 2
    assert cli_main([str(tmp_path / "nope.csv"), "-o", str(tmp_path / "out")]) == 2

    # Valid CSV -> exit 0 (if pyarrow & pandas available)
    pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    x, y, g, pr, _, G = make_two_type_fixture(seed=56, n_cells=25, tx_per_cell=50, G=12)
    csv_p = tmp_path / "tx.csv"
    lines = ["x,y,gene,prior_cell_id"]
    for xi, yi, gi, pi in zip(x, y, g, pr):
        lines.append(f"{xi:.4f},{yi:.4f},G{gi},{pi}")
    csv_p.write_text("\n".join(lines) + "\n")

    out_dir = tmp_path / "seg_out"
    rc = cli_main([str(csv_p), "-o", str(out_dir), "--backend", "cpu", "-t", "2", "--polygons"])
    assert rc == 0
    assert (out_dir / "assignments.parquet").is_file()
    assert (out_dir / "summary.json").is_file()
    assert (out_dir / "cell_polygons.geojson").is_file()
    summary = json.loads((out_dir / "summary.json").read_text())
    import septum as _septum_mod
    assert summary["version"] == _septum_mod.__version__
    assert summary["n_transcripts"] == len(x)
    assert summary["n_cells"] >= 3
