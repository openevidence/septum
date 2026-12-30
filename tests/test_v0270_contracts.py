"""Downstream scverse / Squidpy / RFC-7946 GeoJSON format contract tests (TD-400)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from septum.result import SegmentationResult


def _ring_signed_area(ring: list[list[float]]) -> float:
    s = 0.0
    for i in range(len(ring) - 1):
        s += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
    return 0.5 * s


def test_save_anndata_roundtrip_multipop_and_guided_provenance(tmp_path: Path):
    """save_anndata() must serialize multi-population diagnostics (list[dict] + None) and preserve guided prior_cell_id provenance."""
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(11)
    n = 400
    x = rng.uniform(0.0, 100.0, n)
    y = rng.uniform(0.0, 100.0, n)
    z = rng.uniform(0.0, 10.0, n)
    g = rng.integers(0, 8, n, dtype=np.int32)
    cid = np.where(np.arange(n) < 300, (np.arange(n) % 6) + 1, 0).astype(np.int64)
    pr = np.where(np.arange(n) < 120, (np.arange(n) % 6) + 1, 0).astype(np.int64)
    post = np.where(cid > 0, 0.9, 0.1).astype(np.float64)
    diag = {
        "n_tx": n, "n_cells": 6, "dim": 3, "backend": "cpu", "has_prior": True, "n_prior": 6,
        "reach": None,
        "populations": [
            {"width": 2.1, "cells": 4, "reach": 5.4, "rate": 0.72, "nuclei": 4, "new_cells": 0},
            {"width": 6.5, "cells": 2, "reach": None, "rate": 0.68, "nuclei": 2, "new_cells": 0},
        ],
    }
    res = SegmentationResult(cell_id=cid, posterior=post, diagnostics=diag)
    h5 = tmp_path / "multipop.h5ad"
    res.save_anndata(h5, x=x, y=y, gene_id=g, z=z, prior_cell_id=pr)
    got = ad.read_h5ad(h5)
    assert got.shape == (6, 8)
    assert got.obsm["spatial"].shape == (6, 3)
    assert float(got.X.sum()) == 300.0
    assert got.uns["septum_provenance"]["mode"] == "prior_guided"
    direct_prov = res.provenance(x=x, y=y, gene_id=g, z=z, prior_cell_id=pr)
    assert got.uns["septum_provenance"]["merkle_sha256"] == direct_prov["merkle_sha256"]


def test_to_anndata_duplicate_and_empty_gene_names_clean_under_werror(tmp_path: Path):
    """Duplicate gene_names must deduplicate cleanly without warnings, preserve raw gene_name, and handle 0-cell results."""
    ad = pytest.importorskip("anndata")
    x = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    y = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float64)
    g = np.array([0, 1, 2, 0], dtype=np.int32)

    res = SegmentationResult(cell_id=np.array([1, 1, 2, 2], dtype=np.int64), posterior=np.ones(4), diagnostics={"n_cells": 2, "dim": 2})
    adata = res.to_anndata(x, y, g, gene_names=["GAPDH", "GAPDH", "ACTB"])
    assert adata.var_names.is_unique
    assert list(adata.var["gene_name"]) == ["GAPDH", "GAPDH", "ACTB"]
    assert float(adata.X.sum()) == 4.0

    with pytest.raises(ValueError, match="gene_names length"):
        res.to_anndata(x, y, g, gene_names=["G0", "G1"])

    empty = SegmentationResult(cell_id=np.zeros(4, dtype=np.int64), posterior=np.zeros(4), diagnostics={"n_cells": 0, "dim": 2})
    h5_e = tmp_path / "empty.h5ad"
    empty.save_anndata(h5_e, x, y, g, gene_names=["G0", "G1", "G2"])
    ge = ad.read_h5ad(h5_e)
    assert ge.shape == (0, 3)
    assert ge.obsm["spatial"].shape == (0, 2)


def test_geojson_rfc7946_closed_ccw_and_positive_area(tmp_path: Path):
    """save_geojson() must emit RFC-7946 valid closed CCW exterior rings with positive area and matching cell_id properties."""
    rng = np.random.default_rng(42)
    xs, ys, cids = [], [], []
    for c in range(1, 7):
        cx, cy = 20.0 * c, 20.0 * (c % 3)
        th = rng.uniform(0.0, 2.0 * np.pi, 30)
        r = 5.0 * np.sqrt(rng.random(30))
        xs.append(cx + r * np.cos(th)); ys.append(cy + r * np.sin(th))
        cids.append(np.full(30, c, dtype=np.int64))
    xs.append(np.array([0.0, 1.0])); ys.append(np.array([0.0, 1.0])); cids.append(np.array([99, 99], dtype=np.int64))
    x, y, cid = np.concatenate(xs), np.concatenate(ys), np.concatenate(cids)
    res = SegmentationResult(cell_id=cid, posterior=np.ones(x.size), diagnostics={"n_cells": 7, "dim": 2})
    gj = tmp_path / "cells.geojson"
    res.save_geojson(gj, x=x, y=y)
    fc = json.loads(gj.read_text(encoding="utf-8"))
    assert fc["type"] == "FeatureCollection"
    assert len(fc["features"]) == 7
    for feat in fc["features"]:
        assert feat["type"] == "Feature"
        assert feat["id"] == feat["properties"]["cell_id"]
        geom = feat["geometry"]
        assert geom["type"] in ("Polygon", "MultiPolygon")
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            ext = poly[0]
            assert len(ext) >= 4
            assert ext[0] == ext[-1], "GeoJSON linear ring must be closed"
            assert _ring_signed_area(ext) > 0.0, f"RFC-7946 requires CCW exterior ring, got {_ring_signed_area(ext)}"

    empty = SegmentationResult(cell_id=np.zeros(10, dtype=np.int64), posterior=np.zeros(10))
    gj_e = tmp_path / "empty.geojson"
    empty.save_geojson(gj_e, x=x[:10], y=y[:10])
    assert json.loads(gj_e.read_text(encoding="utf-8")) == {"type": "FeatureCollection", "features": []}
