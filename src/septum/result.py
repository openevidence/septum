"""Segmentation result container with AnnData, GeoJSON, Xenium Ranger, and SpatialData export helpers."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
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


def _ring_signed_area(ring: list[list[float]]) -> float:
    a2 = 0.0
    for i in range(len(ring) - 1):
        a2 += ring[i][0] * ring[i + 1][1] - ring[i + 1][0] * ring[i][1]
    return 0.5 * a2


def _ensure_ccw_ring(pts_list: list[list[float]]) -> list[list[float]]:
    ring = [[float(p[0]), float(p[1])] for p in pts_list]
    if ring[0] != ring[-1]:
        ring.append(ring[0])
    if _ring_signed_area(ring) < 0.0:
        ring.reverse()
    return ring


def _regular_circle_ring(cx: float, cy: float, radius: float, n_verts: int = 12) -> list[list[float]]:
    r = max(float(radius), 0.25)
    ring = [
        [float(cx + r * math.cos(2.0 * math.pi * k / n_verts)),
         float(cy + r * math.sin(2.0 * math.pi * k / n_verts))]
        for k in range(n_verts)
    ]
    ring.append(ring[0])
    return ring


def _single_cell_polygon(
    c: int,
    px: np.ndarray,
    py: np.ndarray,
    has_shapely: bool,
    fallback_radius: float,
) -> dict[str, Any]:
    """Build ONE guaranteed valid, closed, CCW single GeoJSON Polygon for any cell (>= 1 transcript)."""
    n_tx = int(px.size)
    cx = float(np.mean(px))
    cy = float(np.mean(py))
    pts = np.column_stack([px, py])
    uniq = np.unique(pts, axis=0)
    ring: list[list[float]] | None = None

    if has_shapely:
        import shapely
        from shapely.geometry import MultiPoint

        if len(uniq) >= 3:
            poly = None
            if len(uniq) >= 6:
                try:
                    p_cand = shapely.concave_hull(MultiPoint(uniq), ratio=0.35, allow_holes=False)
                    if not p_cand.is_empty and not p_cand.is_valid:
                        p_cand = shapely.make_valid(p_cand)
                    if not p_cand.is_empty and p_cand.geom_type == "Polygon" and p_cand.area > 0.0:
                        poly = p_cand
                    elif not p_cand.is_empty:
                        ch = p_cand.convex_hull
                        if ch.geom_type == "Polygon" and ch.area > 0.0:
                            poly = ch
                except Exception:
                    poly = None
            if poly is None:
                try:
                    ch = MultiPoint(uniq).convex_hull
                    if ch.geom_type == "Polygon" and ch.area > 0.0:
                        poly = ch
                except Exception:
                    poly = None
            if poly is not None:
                poly = shapely.geometry.polygon.orient(poly, sign=1.0)
                ring = _ensure_ccw_ring(list(poly.exterior.coords))
        if ring is None:
            try:
                geom_b = MultiPoint(uniq).convex_hull.buffer(max(fallback_radius, 0.25), quad_segs=4)
                if geom_b.geom_type == "Polygon" and geom_b.area > 0.0:
                    geom_b = shapely.geometry.polygon.orient(geom_b, sign=1.0)
                    ring = _ensure_ccw_ring(list(geom_b.exterior.coords))
            except Exception:
                ring = None

    if ring is None and len(uniq) >= 3:
        try:
            from scipy.spatial import ConvexHull
            hull = ConvexHull(uniq)
            ring = _ensure_ccw_ring(uniq[hull.vertices].tolist())
            if _ring_signed_area(ring) <= 0.0:
                ring = None
        except Exception:
            ring = None

    if ring is None:
        span = float(np.hypot(np.ptp(px), np.ptp(py))) * 0.5 if n_tx > 1 else 0.0
        ring = _regular_circle_ring(cx, cy, max(fallback_radius, span, 0.25))

    area = abs(_ring_signed_area(ring))
    return {
        "type": "Feature",
        "id": c,
        "properties": {
            "cell_id": c,
            "cell": c,
            "n_transcripts": n_tx,
            "area": float(area),
            "x_centroid": cx,
            "y_centroid": cy,
        },
        "geometry": {"type": "Polygon", "coordinates": [ring]},
    }


def _prep_sorted_cells(x: np.ndarray, y: np.ndarray, cell_id: np.ndarray):
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    cid = np.asarray(cell_id, dtype=np.int64)
    pos = np.flatnonzero(cid > 0)
    if pos.size == 0:
        e64 = np.empty(0, dtype=np.float64); ei = np.empty(0, dtype=np.int64)
        return e64, e64, ei, ei, ei
    order = np.argsort(cid[pos], kind="mergesort")
    s_idx = pos[order]
    s_cid = cid[s_idx]
    splits = np.flatnonzero(np.diff(s_cid)) + 1
    starts = np.require(np.concatenate(([0], splits)), dtype=np.int64, requirements=("C", "A"))
    ends = np.require(np.concatenate((splits, [len(s_cid)])), dtype=np.int64, requirements=("C", "A"))
    sx = np.require(xv[s_idx], dtype=np.float64, requirements=("C", "A"))
    sy = np.require(yv[s_idx], dtype=np.float64, requirements=("C", "A"))
    cell_ids = np.require(s_cid[starts], dtype=np.int64, requirements=("C", "A"))
    return sx, sy, starts, ends, cell_ids


def _cell_hulls_fast(x: np.ndarray, y: np.ndarray, cell_id: np.ndarray, n_threads: int = 0):
    """Compute guaranteed valid, closed, CCW single-Polygon hulls + areas in pure C++20 (zero GIL, zero Shapely/SciPy)."""
    from . import resolve_threads
    workers = resolve_threads(n_threads)
    sx, sy, starts, ends, cell_ids = _prep_sorted_cells(x, y, cell_id)
    if cell_ids.size == 0:
        e64 = np.empty(0, dtype=np.float64); ei = np.empty(0, dtype=np.int64)
        return np.zeros(1, dtype=np.int64), e64, e64, e64, e64, e64, cell_ids, ei
    from . import _core
    offsets, vx, vy, areas, cxs, cys = _core.cell_hulls(sx, sy, starts, ends, 0.5, workers)
    return offsets, vx, vy, areas, cxs, cys, cell_ids, (ends - starts)


def _cell_geojson_bytes_fast(x: np.ndarray, y: np.ndarray, cell_id: np.ndarray, n_threads: int = 0) -> bytes:
    """Serialize RFC-7946 single-Polygon GeoJSON bytes directly in parallel C++20 across all cores (zero GIL)."""
    from . import resolve_threads
    workers = resolve_threads(n_threads)
    sx, sy, starts, ends, cell_ids = _prep_sorted_cells(x, y, cell_id)
    if cell_ids.size == 0:
        return b'{"type":"FeatureCollection","features":[]}\n'
    from . import _core
    return bytes(_core.geojson_bytes(sx, sy, starts, ends, cell_ids, 0.5, workers))


def _ring_to_wkb_polygon(rx: np.ndarray, ry: np.ndarray) -> bytes:
    """Encode one closed 2D ring directly as ISO little-endian WKB Polygon bytes (zero Shapely needed)."""
    import struct
    n = int(rx.size)
    pts = np.empty((n, 2), dtype="<f8")
    pts[:, 0] = rx
    pts[:, 1] = ry
    return struct.pack("<BIII", 1, 3, 1, n) + pts.tobytes()


def _cell_polygons_geojson(
    x: np.ndarray,
    y: np.ndarray,
    cell_id: np.ndarray,
    min_points: int = 1,
    n_threads: int = 0,
) -> dict[str, Any]:
    """Build deterministic 2D RFC-7946 single-Polygon GeoJSON for EVERY positive cell_id (parallel C++20 across all cores)."""
    try:
        offsets, vx, vy, areas, cxs, cys, cell_ids, ntxs = _cell_hulls_fast(x, y, cell_id, n_threads=n_threads)
        if cell_ids.size == 0:
            return {"type": "FeatureCollection", "features": []}
        # Build Python FeatureCollection cleanly from contiguous C++20 arrays
        coords_xy = np.column_stack([vx, vy]).tolist()
        features: list[dict[str, Any]] = []
        for k in range(int(cell_ids.size)):
            ntx = int(ntxs[k])
            if ntx < min_points:
                continue
            c = int(cell_ids[k])
            a, b = int(offsets[k]), int(offsets[k + 1])
            features.append({
                "type": "Feature",
                "id": c,
                "properties": {
                    "cell_id": c,
                    "cell": c,
                    "n_transcripts": ntx,
                    "area": float(areas[k]),
                    "x_centroid": float(cxs[k]),
                    "y_centroid": float(cys[k]),
                },
                "geometry": {"type": "Polygon", "coordinates": [coords_xy[a:b]]},
            })
        return {"type": "FeatureCollection", "features": features}
    except Exception:
        pass

    from . import resolve_threads
    try:
        import shapely
        has_shapely = hasattr(shapely, "concave_hull")
    except Exception:
        has_shapely = False
    sx, sy, starts, ends, cell_ids = _prep_sorted_cells(x, y, cell_id)
    if cell_ids.size == 0:
        return {"type": "FeatureCollection", "features": []}
    features = []
    for k in range(int(cell_ids.size)):
        s, e = int(starts[k]), int(ends[k])
        if (e - s) < min_points:
            continue
        features.append(_single_cell_polygon(int(cell_ids[k]), sx[s:e], sy[s:e], has_shapely, 0.5))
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


def _h5ad_safe(obj: Any) -> Any:
    """Recursively convert diagnostics into HDF5/AnnData-writable types (preserving all values without None/list-of-dict crashes)."""
    if obj is None:
        return "none"
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        return float(obj)
    if isinstance(obj, str):
        return obj
    if isinstance(obj, Mapping):
        return {str(k): _h5ad_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        if any(isinstance(v, (Mapping, list, tuple)) or v is None for v in obj):
            return {str(i): _h5ad_safe(v) for i, v in enumerate(obj)}
        return list(obj)
    return str(obj)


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


def _polygon_areas_by_cell(fc: dict[str, Any], uc: np.ndarray) -> np.ndarray:
    by_id = {int(f["properties"]["cell_id"]): float(f["properties"].get("area", 0.0)) for f in fc.get("features", [])}
    return np.array([by_id.get(int(c), 0.0) for c in uc], dtype=np.float64)


def _cell_volumes_3d(x: np.ndarray, y: np.ndarray, z: np.ndarray, cell_id: np.ndarray, uc: np.ndarray, areas: np.ndarray) -> np.ndarray:
    """Compute per-cell 3D volumes (3D ConvexHull when >= 4 non-coplanar points, else area * z_span)."""
    pos = np.flatnonzero(cell_id > 0)
    if pos.size == 0 or uc.size == 0:
        return np.empty(0, dtype=np.float64)
    order = np.argsort(cell_id[pos], kind="mergesort")
    s_idx = pos[order]
    s_cid = cell_id[s_idx]
    splits = np.flatnonzero(np.diff(s_cid)) + 1
    starts = np.concatenate(([0], splits))
    ends = np.concatenate((splits, [len(s_cid)]))
    try:
        from scipy.spatial import ConvexHull
    except Exception:
        ConvexHull = None
    vols = np.zeros(len(uc), dtype=np.float64)
    for k, (s, e) in enumerate(zip(starts, ends)):
        idxs = s_idx[s:e]
        zk = z[idxs]
        z_span = max(float(np.ptp(zk)), 0.5)
        vol = float(areas[k]) * z_span
        if ConvexHull is not None and idxs.size >= 4 and np.ptp(zk) > 1e-9:
            pts3 = np.column_stack([x[idxs], y[idxs], zk])
            try:
                h3 = ConvexHull(pts3)
                if h3.volume > 0.0:
                    vol = float(h3.volume)
            except Exception:
                pass
        vols[k] = vol
    return vols


@dataclass(frozen=True)
class SegmentationResult:
    """Output of :func:`septum.segment`."""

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
        """Return ``(counts_csr, unique_cell_ids)`` for positive cell IDs (int32 CSR for integer counts, float64 for fractional weights)."""
        import scipy.sparse as sp

        gid = np.asarray(gene_id, dtype=np.int64)
        cid = self.cell_id
        if gid.shape != cid.shape:
            raise ValueError("gene_id length must match cell_id length")
        pos = cid > 0
        G = int(n_genes) if n_genes is not None else (int(gid.max()) + 1 if gid.size > 0 else 0)
        if not np.any(pos) or G == 0:
            empty_dt = np.int32 if weights is None else np.float64
            return sp.csr_matrix((0, G), dtype=empty_dt), np.array([], dtype=np.int64)
        uc, ic = np.unique(cid[pos], return_inverse=True)
        g_pos = gid[pos]
        if weights is None:
            ones = np.ones(int(g_pos.size), dtype=np.int64)
            mat64 = sp.coo_matrix((ones, (ic, g_pos)), shape=(len(uc), G), dtype=np.int64).tocsr()
            if mat64.nnz == 0 or int(mat64.data.max()) <= np.iinfo(np.int32).max:
                mat = sp.csr_matrix(
                    (mat64.data.astype(np.int32), mat64.indices.astype(np.int32, copy=False), mat64.indptr.astype(np.int32, copy=False) if mat64.nnz <= np.iinfo(np.int32).max else mat64.indptr),
                    shape=mat64.shape,
                )
            else:
                mat = mat64
            return mat, uc.astype(np.int64)

        w_pos = np.asarray(weights, dtype=np.float64)[pos]
        is_int_w = bool(w_pos.size == 0 or (np.all(w_pos >= 0.0) and np.all(np.floor(w_pos) == w_pos) and float(w_pos.max()) <= float(np.iinfo(np.int32).max)))
        if is_int_w:
            mat64 = sp.coo_matrix((w_pos.astype(np.int64), (ic, g_pos)), shape=(len(uc), G), dtype=np.int64).tocsr()
            if mat64.nnz == 0 or int(mat64.data.max()) <= np.iinfo(np.int32).max:
                mat = sp.csr_matrix(
                    (mat64.data.astype(np.int32), mat64.indices.astype(np.int32, copy=False), mat64.indptr.astype(np.int32, copy=False) if mat64.nnz <= np.iinfo(np.int32).max else mat64.indptr),
                    shape=mat64.shape,
                )
                return mat, uc.astype(np.int64)
            return mat64, uc.astype(np.int64)
        mat = sp.coo_matrix((w_pos, (ic, g_pos)), shape=(len(uc), G), dtype=np.float64).tocsr()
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
        n_threads: int = 0,
    ):
        """Construct a standard ``anndata.AnnData`` with int32 counts, morphology columns, ``obsm['spatial']``, and ``spatialdata_attrs``."""
        import anndata as ad
        import pandas as pd

        gnames = list(gene_names) if gene_names is not None else (list(self.gene_names) if self.gene_names is not None else None)
        gid = np.asarray(gene_id, dtype=np.int64)
        min_G = (int(gid.max()) + 1) if gid.size > 0 else 0
        if gnames is not None and len(gnames) < min_G:
            raise ValueError(f"gene_names length ({len(gnames)}) is smaller than required by gene_id max ({min_G - 1}).")
        G = len(gnames) if gnames is not None else min_G
        if gnames is None:
            gnames = [f"gene_{i}" for i in range(G)]
        X, uc = self.to_count_matrix(gid, n_genes=G, weights=weights)
        xv = np.asarray(x, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        pos = self.cell_id > 0
        if len(uc) > 0:
            _, ic = np.unique(self.cell_id[pos], return_inverse=True)
            n_tx = np.bincount(ic, minlength=len(uc)).astype(np.int64)
            n_genes_by = np.diff(X.indptr).astype(np.int32)
            w = np.ones(int(np.sum(pos)), dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)[pos]
            wsum = np.bincount(ic, weights=w, minlength=len(uc))
            cx = np.bincount(ic, weights=w * xv[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
            cy = np.bincount(ic, weights=w * yv[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
            pmean = np.bincount(ic, weights=w * self.posterior[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
            if self.polygons is not None:
                areas = _polygon_areas_by_cell(self.polygons, uc)
            else:
                try:
                    _, _, _, h_areas, _, _, h_cids, _ = _cell_hulls_fast(xv, yv, self.cell_id, n_threads=n_threads)
                    by_id = {int(c): float(a) for c, a in zip(h_cids, h_areas)}
                    areas = np.array([by_id.get(int(c), 0.0) for c in uc], dtype=np.float64)
                except Exception:
                    fc = _cell_polygons_geojson(xv, yv, self.cell_id, n_threads=n_threads)
                    areas = _polygon_areas_by_cell(fc, uc)
            obs_dict: dict[str, Any] = {
                "cell_id": uc,
                "region": pd.Categorical(["cell_boundaries"] * len(uc)),
                "x_centroid": cx,
                "y_centroid": cy,
                "n_transcripts": n_tx,
                "n_genes_by_counts": n_genes_by,
                "total_counts": wsum,
                "cell_area": areas,
                "mean_posterior": pmean,
            }
            if z is not None:
                zv = np.asarray(z, dtype=np.float64)
                cz = np.bincount(ic, weights=w * zv[pos], minlength=len(uc)) / np.maximum(wsum, 1e-30)
                obs_dict["z_centroid"] = cz
                obs_dict["volume"] = _cell_volumes_3d(xv, yv, zv, self.cell_id, uc, areas)
                spatial = np.column_stack([cx, cy, cz])
            else:
                spatial = np.column_stack([cx, cy])
            obs = pd.DataFrame(obs_dict, index=[f"cell_{int(c)}" for c in uc])
        else:
            obs_data: dict[str, Any] = {
                "cell_id": np.empty(0, dtype=np.int64),
                "region": pd.Categorical([], categories=["cell_boundaries"]),
                "x_centroid": np.empty(0, dtype=np.float64),
                "y_centroid": np.empty(0, dtype=np.float64),
                "n_transcripts": np.empty(0, dtype=np.int64),
                "n_genes_by_counts": np.empty(0, dtype=np.int32),
                "total_counts": np.empty(0, dtype=np.float64),
                "cell_area": np.empty(0, dtype=np.float64),
                "mean_posterior": np.empty(0, dtype=np.float64),
            }
            if z is not None:
                obs_data["z_centroid"] = np.empty(0, dtype=np.float64)
                obs_data["volume"] = np.empty(0, dtype=np.float64)
            obs = pd.DataFrame(obs_data, index=pd.Index([], dtype=str))
            spatial = np.zeros((0, 3 if z is not None else 2), dtype=np.float64)

        raw_gnames = [str(g) for g in gnames]
        idx_g = pd.Index(raw_gnames, name="gene")
        if idx_g.has_duplicates:
            seen_g: dict[str, int] = {}
            uniq_g: list[str] = []
            for gn in raw_gnames:
                c_g = seen_g.get(gn, 0)
                seen_g[gn] = c_g + 1
                uniq_g.append(gn if c_g == 0 else f"{gn}-{c_g}")
            var = pd.DataFrame({"gene_name": raw_gnames}, index=pd.Index(uniq_g, name="gene"))
        else:
            var = pd.DataFrame(index=idx_g)
        adata = ad.AnnData(X=X, obs=obs, var=var)
        adata.obsm["spatial"] = spatial
        adata.uns["spatialdata_attrs"] = {
            "region": "cell_boundaries",
            "region_key": "region",
            "instance_key": "cell_id",
        }
        adata.uns["septum_diagnostics"] = _h5ad_safe(dict(self.diagnostics))
        adata.uns["septum_provenance"] = build_provenance(self, x=xv, y=yv, gene_id=gid, z=z, weights=weights, prior_cell_id=prior_cell_id)
        return adata

    def save_geojson(
        self,
        path: str | os.PathLike[str],
        x: np.ndarray | None = None,
        y: np.ndarray | None = None,
        *,
        n_threads: int = 0,
    ) -> Path:
        """Atomically write single-Polygon RFC-7946 cell boundary GeoJSON for every segmented cell (packed if the name ends in ``.gz``)."""
        out = Path(path)
        _refuse_symlink(out)

        def pack(raw: bytes) -> bytes:
            return gzip.compress(raw, mtime=0) if out.suffix.lower() == ".gz" else raw

        fc = self.polygons
        if fc is None:
            if x is None or y is None:
                raise ValueError("Pass x and y or set compute_polygons=True when calling segment()")
            try:
                raw_bytes = _cell_geojson_bytes_fast(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), self.cell_id, n_threads=n_threads)
                _atomic_write_bytes(out, pack(raw_bytes))
                return out
            except Exception:
                fc = _cell_polygons_geojson(np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64), self.cell_id, n_threads=n_threads)
        _atomic_write_bytes(out, pack((json.dumps(fc, allow_nan=False) + "\n").encode("utf-8")))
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
        prior_cell_id: np.ndarray | None = None,
        n_threads: int = 0,
    ) -> Path:
        """Atomically write an ``.h5ad`` AnnData file."""
        out = Path(path)
        _refuse_symlink(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        adata = self.to_anndata(
            x=x, y=y, gene_id=gene_id, z=z, gene_names=gene_names, weights=weights,
            prior_cell_id=prior_cell_id, n_threads=n_threads,
        )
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

    def save_xenium_ranger(
        self,
        out_dir: str | os.PathLike[str],
        x: np.ndarray,
        y: np.ndarray,
        gene_id: np.ndarray,
        z: np.ndarray | None = None,
        gene_names: Sequence[str] | None = None,
        transcript_id: np.ndarray | None = None,
        n_threads: int = 0,
    ) -> Path:
        """Export a Xenium Ranger 2.0/3.0 ``import-segmentation`` compatible bundle (Baysor-schema CSV + single-Polygon GeoJSON)."""
        import pandas as pd

        dst = Path(out_dir)
        dst.mkdir(parents=True, exist_ok=True)
        xv = np.asarray(x, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        zv = np.zeros(xv.size, dtype=np.float64) if z is None else np.asarray(z, dtype=np.float64)
        gid = np.asarray(gene_id, dtype=np.int64)
        gnames = list(gene_names) if gene_names is not None else (list(self.gene_names) if self.gene_names is not None else [f"gene_{i}" for i in range(int(gid.max()) + 1 if gid.size else 0)])
        gene_col = np.array([gnames[int(i)] for i in gid], dtype=object) if gid.size else np.empty(0, dtype=object)
        tx_col = np.arange(xv.size, dtype=np.int64) if transcript_id is None else np.asarray(transcript_id)
        cid = np.asarray(self.cell_id, dtype=np.int64)
        post = np.asarray(self.posterior, dtype=np.float64)
        is_noise = cid <= 0

        df = pd.DataFrame({
            "transcript_id": tx_col,
            "cell": cid,
            "x": xv,
            "y": yv,
            "z": zv,
            "gene": gene_col,
            "assignment_confidence": post,
            "is_noise": is_noise,
        })
        csv_path = dst / "segmentation.csv"
        _refuse_symlink(csv_path)
        fd, tmp = tempfile.mkstemp(prefix=".segmentation.", suffix=".tmp.csv", dir=str(dst))
        os.close(fd)
        try:
            df.to_csv(tmp, index=False)
            os.replace(tmp, csv_path)
        except Exception:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise

        self.save_geojson(dst / "segmentation_polygons_2d.json", x=xv, y=yv, n_threads=n_threads)
        return dst

    def save_spatialdata(
        self,
        out_dir: str | os.PathLike[str],
        x: np.ndarray,
        y: np.ndarray,
        gene_id: np.ndarray,
        z: np.ndarray | None = None,
        gene_names: Sequence[str] | None = None,
        weights: np.ndarray | None = None,
        prior_cell_id: np.ndarray | None = None,
        n_threads: int = 0,
    ) -> Path:
        """Export a standards-compliant SpatialData OME-Zarr directory, all of it in the Zarr format (2 or 3) that the installed anndata writes.

        The directory is written beside ``out_dir`` and takes its place when it is whole; if anything fails, what was there stays."""
        import shutil

        final = Path(out_dir)
        _refuse_symlink(final)
        if final.exists() and not final.is_dir():
            raise ValueError(f"{final} is a file; save_spatialdata() writes a directory")
        for name in ("zarr", "anndata", "pyarrow"):
            try:
                __import__(name)
            except ImportError as exc:
                raise ImportError(f'save_spatialdata() needs the package {name}. Run: pip install "septum[io]"', name=name) from exc
        final.parent.mkdir(parents=True, exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix=f".{final.name}.", suffix=".tmp", dir=str(final.parent)))
        try:
            new, old = stage / "new", stage / "old"
            new.mkdir()
            self._write_spatialdata(new, x, y, gene_id, z, gene_names, weights, prior_cell_id, n_threads)
            if final.exists():
                os.replace(final, old)
            try:
                os.replace(new, final)
            except OSError:
                if old.exists():
                    os.replace(old, final)
                raise
        finally:
            shutil.rmtree(stage, ignore_errors=True)
        return final

    def _write_spatialdata(self, dst: Path, x, y, gene_id, z, gene_names, weights, prior_cell_id, n_threads: int) -> None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        xv = np.asarray(x, dtype=np.float64)
        yv = np.asarray(y, dtype=np.float64)
        zv = None if z is None else np.asarray(z, dtype=np.float64)
        gid = np.asarray(gene_id, dtype=np.int64)
        gnames = (
            list(gene_names) if gene_names is not None
            else (list(self.gene_names) if self.gene_names is not None else [f"gene_{i}" for i in range(int(gid.max()) + 1 if gid.size else 0)])
        )

        # 1. Table.  It comes first, since anndata alone decides in which Zarr format it is written (anndata 0.12 writes format 2 with
        # zarr 3, 0.13 writes format 3, and a user may set it): everything else follows what lies there, so that no store mixes the two.
        offsets, vx, vy, h_areas, _, _, h_cids, _ = _cell_hulls_fast(xv, yv, self.cell_id, n_threads=n_threads)
        c_ids = [int(c) for c in h_cids]
        has_shapes = len(c_ids) > 0
        adata = self.to_anndata(
            x=xv, y=yv, gene_id=gid, z=zv, gene_names=gnames, weights=weights,
            prior_cell_id=prior_cell_id, n_threads=n_threads,
        )
        if not has_shapes:
            adata.uns.pop("spatialdata_attrs", None)
        tbl_root = dst / "tables"
        tbl_dir = tbl_root / "table"
        tbl_root.mkdir()
        adata.write_zarr(tbl_dir)
        del adata
        use_zarr_v3 = (tbl_dir / "zarr.json").is_file()

        def _write_group(gdir: Path, attrs: dict[str, Any]) -> None:
            gdir.mkdir(parents=True, exist_ok=True)
            if use_zarr_v3:
                _atomic_write_bytes(
                    gdir / "zarr.json",
                    (json.dumps({"zarr_format": 3, "node_type": "group", "attributes": attrs}, indent=2) + "\n").encode("utf-8"),
                )
            else:
                _atomic_write_bytes(gdir / ".zgroup", b'{"zarr_format": 2}\n')
                if attrs:
                    _atomic_write_bytes(gdir / ".zattrs", (json.dumps(attrs, indent=2) + "\n").encode("utf-8"))

        def _identity_transform(axes_names: list[str]) -> list[dict[str, Any]]:
            ax_objs = [{"name": a, "type": "space", "unit": "unit"} for a in axes_names]
            return [{
                "type": "identity",
                "input": {"name": "".join(axes_names), "axes": ax_objs},
                "output": {"name": "global", "axes": ax_objs},
            }]

        _write_group(dst, {
            "spatialdata_attrs": {
                "version": "0.2" if use_zarr_v3 else "0.1",
                "spatialdata_software_version": "septum",
            }
        })

        # 2. Shapes (GeoParquet WKB with int64 cell_id pandas index matching table.obs['cell_id'])
        # When 0 cells are segmented, omit shapes/cell_boundaries (spatialdata ShapesModel forbids empty geometry).
        shapes_root = dst / "shapes"
        _write_group(shapes_root, {})
        if has_shapes:
            shapes_dir = shapes_root / "cell_boundaries"
            _write_group(shapes_dir, {
                "encoding-type": "ngff:shapes",
                "axes": ["x", "y"],
                "coordinateTransformations": _identity_transform(["x", "y"]),
                "spatialdata_attrs": {"version": "0.3" if use_zarr_v3 else "0.2"},
            })
            areas = [float(a) for a in h_areas]
            wkbs = [
                _ring_to_wkb_polygon(vx[int(offsets[k]):int(offsets[k + 1])], vy[int(offsets[k]):int(offsets[k + 1])])
                for k in range(len(c_ids))
            ]
            bbox = [float(vx.min()), float(vy.min()), float(vx.max()), float(vy.max())] if vx.size else [0.0, 0.0, 0.0, 0.0]
            geo_meta = {
                "version": "1.1.0",
                "primary_column": "geometry",
                "columns": {
                    "geometry": {
                        "encoding": "WKB",
                        "crs": None,
                        "geometry_types": ["Polygon"],
                        "bbox": bbox,
                    }
                },
            }
            pandas_shapes_meta = {
                "index_columns": ["cell_id"],
                "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode", "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}],
                "columns": [
                    {"name": "area", "field_name": "area", "pandas_type": "float64", "numpy_type": "float64", "metadata": None},
                    {"name": "geometry", "field_name": "geometry", "pandas_type": "empty", "numpy_type": "object", "metadata": None},
                    {"name": "cell_id", "field_name": "cell_id", "pandas_type": "int64", "numpy_type": "int64", "metadata": None},
                ],
                "attributes": {},
            }
            sh_schema = pa.schema(
                [
                    pa.field("area", pa.float64()),
                    pa.field("geometry", pa.binary(), metadata={b"ARROW:extension:name": b"geoarrow.wkb", b"ARROW:extension:metadata": b"{}"}),
                    pa.field("cell_id", pa.int64()),
                ],
                metadata={
                    b"geo": json.dumps(geo_meta).encode("utf-8"),
                    b"pandas": json.dumps(pandas_shapes_meta).encode("utf-8"),
                },
            )
            sh_tbl = pa.table({
                "area": pa.array(areas, type=pa.float64()),
                "geometry": pa.array(wkbs, type=pa.binary()),
                "cell_id": pa.array(c_ids, type=pa.int64()),
            }, schema=sh_schema)
            pq.write_table(sh_tbl, shapes_dir / "shapes.parquet", compression="zstd")

        # 3. Points (Dask-compatible points.parquet/part.0.parquet with NGFF axes + coordinateTransformations)
        pts_root = dst / "points"
        pts_dir = pts_root / "transcripts"
        pt_axes = ["x", "y", "z"] if zv is not None else ["x", "y"]
        _write_group(pts_root, {})
        _write_group(pts_dir, {
            "encoding-type": "ngff:points",
            "axes": pt_axes,
            "coordinateTransformations": _identity_transform(pt_axes),
            "spatialdata_attrs": {"feature_key": "gene", "version": "0.2" if use_zarr_v3 else "0.1"},
        })
        gene_dict = pa.DictionaryArray.from_arrays(
            pa.array(gid.astype(np.int32), type=pa.int32()),
            pa.array([str(g) for g in gnames], type=pa.string()),
        )
        pt_cols: dict[str, Any] = {
            "x": pa.array(xv, type=pa.float64()),
            "y": pa.array(yv, type=pa.float64()),
        }
        pt_pd_cols = [
            {"name": "x", "field_name": "x", "pandas_type": "float64", "numpy_type": "float64", "metadata": None},
            {"name": "y", "field_name": "y", "pandas_type": "float64", "numpy_type": "float64", "metadata": None},
        ]
        if zv is not None:
            pt_cols["z"] = pa.array(zv, type=pa.float64())
            pt_pd_cols.append({"name": "z", "field_name": "z", "pandas_type": "float64", "numpy_type": "float64", "metadata": None})
        pt_cols["gene"] = gene_dict
        pt_cols["cell_id"] = pa.array(np.asarray(self.cell_id, dtype=np.int64), type=pa.int64())
        pt_cols["posterior"] = pa.array(np.asarray(self.posterior, dtype=np.float64), type=pa.float64())
        pt_cols["__null_dask_index__"] = pa.array(np.arange(xv.size, dtype=np.int64), type=pa.int64())
        pt_pd_cols.extend([
            {"name": "gene", "field_name": "gene", "pandas_type": "categorical", "numpy_type": "int32", "metadata": {"num_categories": len(gnames), "ordered": False}},
            {"name": "cell_id", "field_name": "cell_id", "pandas_type": "int64", "numpy_type": "int64", "metadata": None},
            {"name": "posterior", "field_name": "posterior", "pandas_type": "float64", "numpy_type": "float64", "metadata": None},
            {"name": "__null_dask_index__", "field_name": "__null_dask_index__", "pandas_type": "int64", "numpy_type": "int64", "metadata": None},
        ])
        pt_tbl = pa.table(pt_cols).replace_schema_metadata({
            b"pandas": json.dumps({
                "index_columns": ["__null_dask_index__"],
                "column_indexes": [{"name": None, "field_name": None, "pandas_type": "unicode", "numpy_type": "object", "metadata": {"encoding": "UTF-8"}}],
                "columns": pt_pd_cols,
                "attributes": {},
            }).encode("utf-8"),
        })
        pts_pq_dir = pts_dir / "points.parquet"
        pts_pq_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(pt_tbl, pts_pq_dir / "part.0.parquet", compression="zstd")

        # 4. What the table is about
        _write_group(tbl_root, {})
        reg_attrs: dict[str, Any] = {
            "spatialdata-encoding-type": "ngff:regions_table",
            "version": "0.2" if use_zarr_v3 else "0.1",
        }
        if has_shapes:
            reg_attrs.update({
                "region": "cell_boundaries",
                "region_key": "region",
                "instance_key": "cell_id",
            })
        if use_zarr_v3:
            zj = json.loads((tbl_dir / "zarr.json").read_text(encoding="utf-8"))
            zj.setdefault("attributes", {}).update(reg_attrs)
            _atomic_write_bytes(tbl_dir / "zarr.json", (json.dumps(zj, indent=2) + "\n").encode("utf-8"))
        elif (tbl_dir / ".zattrs").is_file():
            za = json.loads((tbl_dir / ".zattrs").read_text(encoding="utf-8"))
            za.update(reg_attrs)
            _atomic_write_bytes(tbl_dir / ".zattrs", (json.dumps(za, indent=2) + "\n").encode("utf-8"))
