"""Segmentation result container with AnnData and GeoJSON export helpers."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def _refuse_symlink(path: Path) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink destination: {path}")


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _cell_polygons_geojson(
    x: np.ndarray,
    y: np.ndarray,
    cell_id: np.ndarray,
    min_points: int = 3,
) -> dict[str, Any]:
    """Build deterministic 2D GeoJSON polygons (concave hull when shapely supports it, else convex hull)."""
    from scipy.spatial import ConvexHull

    try:
        import shapely
        from shapely.geometry import MultiPoint, mapping
        has_shapely = hasattr(shapely, "concave_hull")
    except Exception:
        has_shapely = False

    cid = np.asarray(cell_id, dtype=np.int64)
    pos = np.flatnonzero(cid > 0)
    features: list[dict[str, Any]] = []
    if pos.size == 0:
        return {"type": "FeatureCollection", "features": features}

    order = np.argsort(cid[pos], kind="mergesort")
    sorted_idx = pos[order]
    sorted_cid = cid[sorted_idx]
    splits = np.flatnonzero(np.diff(sorted_cid)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(sorted_cid)]))

    for s, e in zip(starts, ends):
        c = int(sorted_cid[s])
        idxs = sorted_idx[s:e]
        if idxs.size < min_points:
            continue
        pts = np.column_stack([x[idxs], y[idxs]])
        uniq = np.unique(pts, axis=0)
        if len(uniq) < 3:
            continue
        geom = None
        if has_shapely and len(uniq) >= 6:
            try:
                mp = MultiPoint(uniq)
                poly = shapely.concave_hull(mp, ratio=0.35, allow_holes=False)
                if not poly.is_empty and poly.geom_type in ("Polygon", "MultiPolygon") and poly.area > 0:
                    geom = mapping(poly)
            except Exception:
                geom = None
        if geom is None:
            try:
                hull = ConvexHull(uniq)
                ring = uniq[hull.vertices].tolist()
                ring.append(ring[0])
                geom = {"type": "Polygon", "coordinates": [ring]}
            except Exception:
                continue
        features.append({
            "type": "Feature",
            "id": c,
            "properties": {
                "cell_id": c,
                "n_transcripts": int(idxs.size),
                "x_centroid": float(np.mean(pts[:, 0])),
                "y_centroid": float(np.mean(pts[:, 1])),
            },
            "geometry": geom,
        })
    return {"type": "FeatureCollection", "features": features}




def _sha256_array(arr: np.ndarray | None, dtype: np.dtype) -> str:
    """Deterministic little-endian SHA-256 leaf digest for a numeric array (normalizing -0.0 -> +0.0)."""
    h = hashlib.sha256()
    if arr is None:
        h.update(b"none")
        return h.hexdigest()
    a = np.ascontiguousarray(np.asarray(arr, dtype=dtype))
    if a.dtype.kind == "f":
        a = np.ascontiguousarray(a + 0.0, dtype=dtype)
    le = a.astype(a.dtype.newbyteorder("<"), copy=False)
    h.update(str(le.shape).encode("ascii"))
    h.update(le.dtype.str.encode("ascii"))
    h.update(memoryview(le).cast("B"))
    return h.hexdigest()


def build_provenance(
    result: "SegmentationResult",
    x: np.ndarray,
    y: np.ndarray,
    gene_id: np.ndarray,
    z: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    prior_cell_id: np.ndarray | None = None,
) -> dict[str, Any]:
    """Build a lightweight, deterministic HDF5-safe provenance record with SHA-256 Merkle digest."""
    from . import __version__

    diag = result.diagnostics
    has_pr = bool(diag.get("has_prior", diag.get("n_prior", 0))) or (
        prior_cell_id is not None and bool(np.any(np.asarray(prior_cell_id) > 0))
    )
    mode = "prior_guided" if has_pr else "stain_free"
    dim = int(diag.get("dim", 3 if z is not None else 2))
    leaves = {
        "x_sha256": _sha256_array(x, np.dtype("<f8")),
        "y_sha256": _sha256_array(y, np.dtype("<f8")),
        "z_sha256": _sha256_array(z, np.dtype("<f8")),
        "gene_id_sha256": _sha256_array(gene_id, np.dtype("<i8")),
        "weights_sha256": _sha256_array(weights, np.dtype("<f8")),
        "prior_cell_id_sha256": _sha256_array(prior_cell_id, np.dtype("<i8")),
        "cell_id_sha256": _sha256_array(result.cell_id, np.dtype("<i8")),
        "posterior_sha256": _sha256_array(result.posterior, np.dtype("<f8")),
    }
    in_hash = hashlib.sha256(
        "|".join([leaves["x_sha256"], leaves["y_sha256"], leaves["z_sha256"],
                  leaves["gene_id_sha256"], leaves["weights_sha256"],
                  leaves["prior_cell_id_sha256"]]).encode("ascii")
    ).hexdigest()
    out_hash = hashlib.sha256(
        f"{leaves['cell_id_sha256']}|{leaves['posterior_sha256']}".encode("ascii")
    ).hexdigest()
    merkle = hashlib.sha256(
        f"septum_provenance:v1|{__version__}|{mode}|{dim}|{result.n_cells}|{result.n_transcripts}|{in_hash}|{out_hash}".encode("ascii")
    ).hexdigest()
    return {
        "schema": "septum_provenance/v1",
        "version": str(__version__),
        "mode": mode,
        "dim": dim,
        "backend": str(diag.get("backend", "cpu")),
        "n_cells": int(result.n_cells),
        "n_molecules": int(result.n_transcripts),
        "input_sha256": in_hash,
        "output_sha256": out_hash,
        "merkle_sha256": merkle,
    }


@dataclass(frozen=True)
class SegmentationResult:
    """Output of :func:`septum.segment`.

    Attributes
    ----------
    cell_id:
        1D ``int64`` array of length ``N``. ``0`` denotes extracellular background;
        positive integers denote segmented cell IDs.
    posterior:
        1D ``float64`` array of length ``N`` in ``[0.0, 1.0]`` giving each molecule's
        posterior assignment probability for its assigned label (or background).
    diagnostics:
        Dictionary of finite JSON-serializable runtime and model diagnostics.
    polygons:
        Optional GeoJSON ``FeatureCollection`` mapping cells to 2D boundary polygons.
    gene_names:
        Optional tuple of gene names indexed by ``gene_id``.
    """

    cell_id: np.ndarray
    posterior: np.ndarray
    diagnostics: dict[str, Any] = field(default_factory=dict)
    polygons: dict[str, Any] | None = None
    gene_names: tuple[str, ...] | None = None

    @property
    def n_transcripts(self) -> int:
        return int(self.cell_id.shape[0])

    @property
    def n_cells(self) -> int:
        if isinstance(self.cell_id, np.memmap) and "n_cells" in self.diagnostics:
            return int(self.diagnostics["n_cells"])
        pos = self.cell_id > 0
        if not np.any(pos):
            return 0
        return int(np.unique(self.cell_id[pos]).size)

    @property
    def assigned_fraction(self) -> float:
        if isinstance(self.cell_id, np.memmap) and "assigned_fraction" in self.diagnostics:
            return float(self.diagnostics["assigned_fraction"])
        if self.cell_id.size == 0:
            return 0.0
        return float(np.mean(self.cell_id > 0))

    def provenance(
        self,
        x: np.ndarray,
        y: np.ndarray,
        gene_id: np.ndarray,
        z: np.ndarray | None = None,
        weights: np.ndarray | None = None,
        prior_cell_id: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Return deterministic SHA-256 provenance metadata for this segmentation."""
        return build_provenance(
            self, x=x, y=y, gene_id=gene_id, z=z, weights=weights, prior_cell_id=prior_cell_id
        )

    def to_count_matrix(
        self,
        gene_id: np.ndarray,
        n_genes: int | None = None,
        weights: np.ndarray | None = None,
        prior_cell_id: np.ndarray | None = None,
    ):
        """Return ``(counts_csr, unique_cell_ids)`` for positive cell IDs."""
        import scipy.sparse as sp
        gid = np.asarray(gene_id, dtype=np.int64)
        cid = self.cell_id
        if gid.shape != cid.shape:
            raise ValueError("gene_id length must match cell_id length")
        pos = cid > 0
        G = int(n_genes) if n_genes is not None else (int(gid.max()) + 1 if gid.size > 0 else 0)
        if not np.any(pos) or G == 0:
            return sp.csr_matrix((0, G), dtype=np.float64), np.array([], dtype=np.int64)
        uc, ic = np.unique(cid[pos], return_inverse=True)
        w = np.ones(int(np.sum(pos)), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[pos]
        mat = sp.coo_matrix((w, (ic, gid[pos])), shape=(len(uc), G), dtype=np.float64).tocsr()
        return mat, uc.astype(np.int64)

    def to_anndata(
        self,
        x: np.ndarray,
        y: np.ndarray,
        gene_id: np.ndarray,
        z: np.ndarray | None = None,
        gene_names: Sequence[str] | None = None,
        weights: np.ndarray | None = None,
        prior_cell_id: np.ndarray | None = None,
    ):
        """Construct a standard ``anndata.AnnData`` with ``obsm['spatial']``."""
        import anndata as ad
        import pandas as pd

        gnames = list(gene_names) if gene_names is not None else (list(self.gene_names) if self.gene_names is not None else None)
        gid = np.asarray(gene_id, dtype=np.int64)
        G = len(gnames) if gnames is not None else (int(gid.max()) + 1 if gid.size > 0 else 0)
        if gnames is None:
            gnames = [f"gene_{i}" for i in range(G)]
        X, uc = self.to_count_matrix(gid, n_genes=G, weights=weights)
        xv = np.asarray(x, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        pos = self.cell_id > 0
        if len(uc) > 0:
            _, ic = np.unique(self.cell_id[pos], return_inverse=True)
            w = np.ones(int(np.sum(pos)), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[pos]
            wsum = np.bincount(ic, weights=w, minlength=len(uc))
            cx = np.bincount(ic, weights=w * xv[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
            cy = np.bincount(ic, weights=w * yv[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
            pmean = np.bincount(ic, weights=w * self.posterior[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
            obs = pd.DataFrame({
                "cell_id": uc,
                "x_centroid": cx,
                "y_centroid": cy,
                "total_counts": wsum,
                "mean_posterior": pmean,
            }, index=[f"cell_{int(c)}" for c in uc])
            if z is not None:
                zv = np.asarray(z, dtype=np.float64)
                cz = np.bincount(ic, weights=w * zv[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
                obs["z_centroid"] = cz
                spatial = np.column_stack([cx, cy, cz])
            else:
                spatial = np.column_stack([cx, cy])
        else:
            obs_data: dict[str, Any] = {
                "cell_id": np.empty(0, dtype=np.int64),
                "x_centroid": np.empty(0, dtype=np.float64),
                "y_centroid": np.empty(0, dtype=np.float64),
            }
            if z is not None:
                obs_data["z_centroid"] = np.empty(0, dtype=np.float64)
            obs_data["total_counts"] = np.empty(0, dtype=np.float64)
            obs_data["mean_posterior"] = np.empty(0, dtype=np.float64)
            obs = pd.DataFrame(obs_data, index=pd.Index([], dtype=str))
            spatial = np.zeros((0, 3 if z is not None else 2), dtype=np.float64)
        var = pd.DataFrame(index=pd.Index([str(g) for g in gnames], name="gene"))
        adata = ad.AnnData(X=X, obs=obs, var=var)
        adata.obsm["spatial"] = spatial
        adata.uns["septum_diagnostics"] = dict(self.diagnostics)
        adata.uns["septum_provenance"] = build_provenance(self, x=xv, y=yv, gene_id=gid, z=z, weights=weights, prior_cell_id=prior_cell_id)
        return adata

    def save_geojson(self, path: str | os.PathLike[str], x: np.ndarray | None = None, y: np.ndarray | None = None) -> Path:
        """Atomically write cell boundary polygons as GeoJSON."""
        out = Path(path)
        _refuse_symlink(out)
        fc = self.polygons
        if fc is None:
            if x is None or y is None:
                raise ValueError("Pass x and y or set compute_polygons=True when calling segment()")
            fc = _cell_polygons_geojson(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), self.cell_id)
        _atomic_write_bytes(out, (json.dumps(fc, allow_nan=False) + "\n").encode("utf-8"))
        return out

    def save_anndata(
        self,
        path: str | os.PathLike[str],
        x: np.ndarray,
        y: np.ndarray,
        gene_id: np.ndarray,
        z: np.ndarray | None = None,
        gene_names: Sequence[str] | None = None,
        weights: np.ndarray | None = None,
    ) -> Path:
        """Atomically write an ``.h5ad`` AnnData file."""
        out = Path(path)
        _refuse_symlink(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        adata = self.to_anndata(x=x, y=y, gene_id=gene_id, z=z, gene_names=gene_names, weights=weights)
        fd, tmp = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".tmp.h5ad", dir=str(out.parent))
        os.close(fd)
        try:
            adata.write_h5ad(tmp)
            os.replace(tmp, out)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return out
