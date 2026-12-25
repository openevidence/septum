"""SEPTUM: Zero-tuning spatial transcript-to-cell segmentation."""
from __future__ import annotations

from typing import Sequence

import numpy as np

from .io import load_transcripts
from .result import SegmentationResult, _cell_polygons_geojson
from .solver import _VALID_BACKENDS, _segment_single
from .stainmap import locate_stain, relabel_stain
from .tiling import TILE_TRIGGER_N, segment_tiled

__version__ = "0.12.0"
__all__ = [
    "__version__",
    "SegmentationResult",
    "load_transcripts",
    "locate_stain",
    "relabel_stain",
    "segment",
]


def segment(
    x,
    y,
    gene_id,
    z=None,
    prior_cell_id=None,
    weights=None,
    backend: str = "auto",
    n_threads: int = 1,
    gene_names: Sequence[str] | None = None,
    compute_polygons: bool = False,
) -> SegmentationResult:
    """Segment 2D or 3D spatial transcripts into cells with zero tuning knobs.

    Parameters
    ----------
    x, y:
        1D finite float arrays of transcript coordinates, shape ``(N,)``.
    gene_id:
        1D non-negative integer array of gene indices, shape ``(N,)``.
    z:
        Optional 1D finite float array of axial coordinates, shape ``(N,)``.
        When omitted or constant, inference runs in 2D.
    prior_cell_id:
        Optional 1D non-negative integer array of nuclear or stain prior labels
        (``0`` = unassigned, ``> 0`` = prior cell ID). When omitted or all zeros,
        SEPTUM performs stain-free segmentation directly from the transcript cloud.
    weights:
        Optional 1D strictly positive float array of per-entry counts/weights
        (e.g., UMI counts for 2-micron binned Visium HD).
    backend:
        Execution backend selector: ``"auto"``, ``"cpu"``, ``"cuda"``, or
        ``"reference"``.
    n_threads:
        Number of CPU worker threads (``>= 1``). CPU results are bit-identical
        across thread counts.
    gene_names:
        Optional metadata labels attached to :class:`SegmentationResult`.
    compute_polygons:
        When ``True``, build 2D GeoJSON boundary polygons for each segmented cell.

    Returns
    -------
    SegmentationResult
        Contains ``cell_id`` (``int64[N]``, ``0`` = background), ``posterior``
        (``float64[N]`` in ``[0, 1]``), ``diagnostics``, and optional ``polygons``.
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'; choose from {_VALID_BACKENDS}.")
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
        raise ValueError("n_threads must be a positive integer.")

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    g_raw = np.asarray(gene_id)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or g_raw.ndim != 1:
        raise ValueError("x, y, and gene_id must be 1D arrays.")
    n = x_arr.shape[0]
    if y_arr.shape[0] != n or g_raw.shape[0] != n:
        raise ValueError("x, y, and gene_id must have identical lengths.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("x and y must contain only finite values.")
    if n > 0:
        if not np.issubdtype(g_raw.dtype, np.integer):
            raise ValueError("gene_id must have an integer dtype.")
        g_arr = g_raw.astype(np.int64, copy=False)
        if np.any(g_arr < 0):
            raise ValueError("gene_id must be non-negative.")
    else:
        g_arr = np.empty(0, dtype=np.int64)

    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim != 1 or z_arr.shape[0] != n:
            raise ValueError("z must be a 1D array matching the length of x.")
        if not np.all(np.isfinite(z_arr)):
            raise ValueError("z must contain only finite values.")
    else:
        z_arr = None

    if prior_cell_id is not None:
        pr_raw = np.asarray(prior_cell_id)
        if pr_raw.ndim != 1 or pr_raw.shape[0] != n:
            raise ValueError("prior_cell_id must be a 1D array matching the length of x.")
        if n > 0:
            if not np.issubdtype(pr_raw.dtype, np.integer):
                raise ValueError("prior_cell_id must have an integer dtype.")
            pr_arr = pr_raw.astype(np.int64, copy=False)
            if np.any(pr_arr < 0):
                raise ValueError("prior_cell_id must be non-negative.")
        else:
            pr_arr = np.empty(0, dtype=np.int64)
    else:
        pr_arr = None

    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape[0] != n:
            raise ValueError("weights must be a 1D array matching the length of x.")
        if not np.all(np.isfinite(w_arr)):
            raise ValueError("weights must contain only finite values.")
        if np.any(w_arr <= 0.0):
            raise ValueError("weights must be strictly positive.")
    else:
        w_arr = np.ones(n, dtype=np.float64)

    if gene_names is not None:
        gnames_tup = tuple(str(g) for g in gene_names)
        if n > 0 and int(g_arr.max()) >= len(gnames_tup):
            raise ValueError("gene_id contains an index >= len(gene_names).")
    else:
        gnames_tup = None

    nt = int(n_threads)
    if n == 0:
        cid = np.empty(0, dtype=np.int64)
        post = np.empty(0, dtype=np.float64)
        diag = {"n_tx": 0, "n_cells": 0, "backend": backend, "converged": True, "nan_count": 0}
    elif n > TILE_TRIGGER_N and backend != "reference":
        cid, post, diag = segment_tiled(x_arr, y_arr, g_arr, z_arr, pr_arr, w_arr, backend, nt)
    else:
        cid, post, diag = _segment_single(x_arr, y_arr, g_arr, z_arr, pr_arr, w_arr, backend, nt)

    polys = _cell_polygons_geojson(x_arr, y_arr, cid) if compute_polygons else None
    return SegmentationResult(
        cell_id=cid,
        posterior=post,
        diagnostics=diag,
        polygons=polys,
        gene_names=gnames_tup,
    )
