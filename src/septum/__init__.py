"""SEPTUM: Zero-tuning spatial transcript-to-cell segmentation."""
from __future__ import annotations

import os
from typing import Sequence

import numpy as np

from ._blas_guard import single_thread_blas
from .result import SegmentationResult, _cell_polygons_geojson
from .solver import segment_field

__version__ = "0.27.1"
__all__ = [
    "__version__",
    "SegmentationResult",
    "default_threads",
    "is_pbx_source",
    "load_pbx", "segment_stream", "Column",
    "load_transcripts",
    "locate_stain",
    "relabel_stain",
    "segment",
]

_VALID_BACKENDS = {"auto", "cpu", "reference"}


def default_threads() -> int:
    """Return available CPU worker count, respecting Linux sched_getaffinity cgroup/taskset limits."""
    try:
        aff = os.sched_getaffinity(0)
        if aff:
            return max(1, len(aff))
    except (AttributeError, OSError):
        pass
    return max(1, int(os.cpu_count() or 1))


def resolve_threads(n_threads: int) -> int:
    """Resolve n_threads (0 = auto-detect available cores; >= 1 clamped to sched_getaffinity; < 0 invalid)."""
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)):
        raise ValueError(f"n_threads must be a non-negative integer (0 = auto), got {n_threads!r}")
    nt = int(n_threads)
    if nt < 0:
        raise ValueError(f"n_threads must be >= 0 (0 = auto), got {n_threads!r}")
    avail = default_threads()
    return avail if nt == 0 else min(nt, avail)


def segment(
    x,
    y,
    gene_id,
    z=None,
    prior_cell_id=None,
    weights=None,
    backend: str = "auto",
    n_threads: int = 0,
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
        Depth is activated automatically when cells stack vertically across z.
    prior_cell_id:
        Optional 1D non-negative integer array of nuclear or stain prior labels
        (``0`` = unassigned, ``> 0`` = prior cell ID). When omitted or all zeros,
        SEPTUM performs stain-free segmentation directly from the transcript cloud.
    weights:
        Optional 1D strictly positive float array of per-entry counts/weights
        (e.g., UMI counts for 2-micron binned Visium HD).
    backend:
        Execution backend selector: ``"auto"``, ``"cpu"``, or ``"reference"``.
    n_threads:
        Number of CPU worker threads (``>= 1``). CPU results are bit-identical
        across thread counts.
    gene_names:
        Optional sequence of gene names indexed by ``gene_id`` for AnnData export.
    compute_polygons:
        If True, compute deterministic 2D GeoJSON cell boundary polygons.
    """
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported backend {backend!r}; expected one of {sorted(_VALID_BACKENDS)}")
    workers = resolve_threads(n_threads)

    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.ndim != 1 or y_arr.ndim != 1 or x_arr.shape != y_arr.shape:
        raise ValueError("x and y must be 1D arrays of equal length.")
    if not (np.all(np.isfinite(x_arr)) and np.all(np.isfinite(y_arr))):
        raise ValueError("x and y must contain only finite values.")
    n = int(x_arr.size)

    g_raw = np.asarray(gene_id)
    if g_raw.ndim != 1 or g_raw.shape != (n,):
        raise ValueError("gene_id must be a 1D array of the same length as x.")
    if n == 0:
        g_arr = np.empty(0, dtype=np.int64)
    else:
        if g_raw.dtype.kind not in ("i", "u"):
            raise ValueError("gene_id must be an integer array.")
        if g_raw.dtype.kind == "u" and int(g_raw.max()) > np.iinfo(np.int64).max:
            raise ValueError("gene_id values must fit in signed int64.")
        if int(g_raw.min()) < 0:
            raise ValueError("gene_id must be non-negative.")
        g_arr = g_raw.astype(np.int64, copy=False)

    z_arr = None
    if z is not None:
        z_arr = np.asarray(z, dtype=np.float64)
        if z_arr.ndim != 1 or z_arr.shape != (n,) or not np.all(np.isfinite(z_arr)):
            raise ValueError("z must be a 1D finite float array of the same length as x.")

    pr_arr = None
    if prior_cell_id is not None:
        pr_raw = np.asarray(prior_cell_id)
        if pr_raw.ndim != 1 or pr_raw.shape != (n,):
            raise ValueError("prior_cell_id must be a 1D array of the same length as x.")
        if n == 0:
            pr_arr = np.empty(0, dtype=np.int64)
        else:
            if pr_raw.dtype.kind not in ("i", "u"):
                raise ValueError("prior_cell_id must be a non-negative integer array.")
            if pr_raw.dtype.kind == "u" and int(pr_raw.max()) > np.iinfo(np.int64).max:
                raise ValueError("prior_cell_id values must fit in signed int64.")
            if int(pr_raw.min()) < 0:
                raise ValueError("prior_cell_id must be non-negative.")
            pr_arr = pr_raw.astype(np.int64, copy=False)

    w_arr = None
    if weights is not None:
        w_arr = np.asarray(weights, dtype=np.float64)
        if w_arr.ndim != 1 or w_arr.shape != (n,) or not np.all(np.isfinite(w_arr)) or (n > 0 and float(w_arr.min()) <= 0.0):
            raise ValueError("weights must be a 1D strictly positive finite array.")

    gnames_tup = tuple(str(s) for s in gene_names) if gene_names is not None else None
    if gnames_tup is not None and n > 0 and int(g_arr.max()) >= len(gnames_tup):
        raise ValueError("gene_id contains an index >= len(gene_names).")

    with single_thread_blas():
        if n == 0:
            cid = np.empty(0, dtype=np.int64)
            post = np.empty(0, dtype=np.float64)
            diag = {"n_tx": 0, "n_cells": 0, "dim": 2, "backend": ("reference" if backend == "reference" else "cpu"), "converged": True, "nan_count": 0}
        else:
            cid, post, diag = segment_field(x_arr, y_arr, g_arr, z_arr, pr_arr, w_arr, workers, backend=backend)

    polys = _cell_polygons_geojson(x_arr, y_arr, cid, n_threads=workers) if compute_polygons else None
    return SegmentationResult(
        cell_id=cid,
        posterior=post,
        diagnostics=diag,
        polygons=polys,
        gene_names=gnames_tup,
    )


def __getattr__(name: str):
    if name in ("segment_stream", "Column"):
        from . import stream
        return getattr(stream, name)
    if name in ("load_transcripts", "load_pbx"):
        from . import io as _io
        fn = getattr(_io, name)
        globals()[name] = fn
        return fn
    if name == "is_pbx_source":
        from ._pbx import is_pbx_source
        globals()[name] = is_pbx_source
        return is_pbx_source
    if name in ("locate_stain", "relabel_stain"):
        from . import stainmap
        fn = getattr(stainmap, name)
        globals()[name] = fn
        return fn
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
