"""Command-line interface for SEPTUM."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__, segment
from .io import load_transcripts
from .result import _atomic_write_bytes, _refuse_symlink


def _write_assignments_csv(path: Path, cell_id: np.ndarray, posterior: np.ndarray, chunk_size: int = 2_000_000) -> None:
    """Atomic bounded-RAM CSV fallback when optional pyarrow is not installed."""
    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.csv", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
            f.write("row_index,cell_id,posterior\n")
            n = int(len(cell_id))
            for off in range(0, n, chunk_size):
                end = min(n, off + chunk_size)
                cids = np.asarray(cell_id[off:end], dtype=np.int64)
                posts = np.asarray(posterior[off:end], dtype=np.float64)
                f.writelines(
                    f"{off + i},{int(c)},{float(p):.17g}\n"
                    for i, (c, p) in enumerate(zip(cids.tolist(), posts.tolist()))
                )
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_assignments_parquet_stream(path: Path, cell_id: np.ndarray, posterior: np.ndarray, chunk_size: int = 2_000_000) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = pa.schema([
        ("row_index", pa.int64()),
        ("cell_id", pa.int64()),
        ("posterior", pa.float64()),
        ("is_noise", pa.bool_()),
    ])
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.parquet", dir=str(path.parent))
    os.close(fd)
    try:
        n = int(len(cell_id))
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            if n == 0:
                writer.write_table(pa.table({
                    "row_index": pa.array([], type=pa.int64()),
                    "cell_id": pa.array([], type=pa.int64()),
                    "posterior": pa.array([], type=pa.float64()),
                    "is_noise": pa.array([], type=pa.bool_()),
                }, schema=schema))
            else:
                for off in range(0, n, chunk_size):
                    end = min(n, off + chunk_size)
                    cid_c = np.asarray(cell_id[off:end], dtype=np.int64)
                    writer.write_table(pa.table({
                        "row_index": pa.array(np.arange(off, end, dtype=np.int64)),
                        "cell_id": pa.array(cid_c),
                        "posterior": pa.array(np.asarray(posterior[off:end], dtype=np.float64)),
                        "is_noise": pa.array(cid_c <= 0),
                    }, schema=schema))
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_assignments_parquet(
    path: Path,
    cell_id: np.ndarray,
    posterior: np.ndarray,
    data: dict[str, Any] | None = None,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cid = np.asarray(cell_id, dtype=np.int64)
    post = np.asarray(posterior, dtype=np.float64)
    cols: dict[str, Any] = {
        "row_index": pa.array(np.arange(len(cid), dtype=np.int64)),
    }
    if data is not None:
        if "transcript_id" in data and data["transcript_id"] is not None:
            cols["transcript_id"] = pa.array(data["transcript_id"])
        cols["x"] = pa.array(np.asarray(data["x"], dtype=np.float64))
        cols["y"] = pa.array(np.asarray(data["y"], dtype=np.float64))
        if data.get("z") is not None:
            cols["z"] = pa.array(np.asarray(data["z"], dtype=np.float64))
        gnames = data.get("gene_names") or []
        gid = np.asarray(data["gene_id"], dtype=np.int64)
        if gnames and gid.size:
            cols["gene"] = pa.array([gnames[int(i)] for i in gid], type=pa.string())
        elif gid.size:
            cols["gene"] = pa.array([f"gene_{int(i)}" for i in gid], type=pa.string())
        else:
            cols["gene"] = pa.array([], type=pa.string())
    cols["cell_id"] = pa.array(cid)
    cols["posterior"] = pa.array(post)
    cols["is_noise"] = pa.array(cid <= 0)
    tbl = pa.table(cols)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.parquet", dir=str(path.parent))
    os.close(fd)
    try:
        pq.write_table(tbl, tmp, compression="zstd")
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _parse_min_qv(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("none", "off", "false", ""):
        return None
    v = float(s)
    return None if v < 0.0 else v


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="septum",
        description="Zero-tuning spatial transcript-to-cell segmentation.",
    )
    ap.add_argument("--version", action="version", version=f"septum {__version__}")
    ap.add_argument("input", help="Input transcript Parquet, CSV/TSV, Stereo-seq .gem(.gz), Visium HD dir, or .pbx file/URL.")
    ap.add_argument("-o", "--output-dir", required=True, help="Output directory for assignments and summary.")
    ap.add_argument("--x-col", default=None)
    ap.add_argument("--y-col", default=None)
    ap.add_argument("--z-col", default=None)
    ap.add_argument("--gene-col", default=None)
    ap.add_argument("--prior-col", default=None)
    ap.add_argument("--no-prior", action="store_true", help="Ignore any prior nuclear column and run stain-free.")
    ap.add_argument("--weight-col", default=None)
    ap.add_argument("--min-qv", default="20.0", help="Minimum Xenium qv quality score (default: 20.0; pass 'none' or -1 to disable).")
    ap.add_argument("--no-filter-controls", action="store_true", help="Disable filtering of NegControl/Blank/Unassigned control probes.")
    ap.add_argument("--pixel-size-um", type=float, default=None, help="Optional XY pixel-to-micron scale factor (e.g., 0.12028 for CosMx).")
    ap.add_argument("--z-step-um", type=float, default=None, help="Optional Z slice-to-micron scale factor (e.g., 0.8 for CosMx).")
    ap.add_argument("--locate-stain", action="store_true", help="Detect and correct nuclear stain-to-RNA shift before segmentation.")
    ap.add_argument("--backend", choices=["auto", "cpu", "reference"], default="auto")
    ap.add_argument("-t", "--threads", type=int, default=0, help="CPU worker threads (default: 0 = auto-detect available cores).")
    ap.add_argument("--anndata", action="store_true", help="Write cells.h5ad AnnData count matrix.")
    ap.add_argument("--polygons", action="store_true", help="Write single-Polygon cell_polygons.geojson.")
    ap.add_argument("--xenium-ranger", action="store_true", help="Write Xenium Ranger import-segmentation bundle (xenium_ranger/).")
    ap.add_argument("--spatialdata", action="store_true", help="Write SpatialData OME-Zarr bundle (spatialdata.zarr/).")
    ap.add_argument("--stream", action="store_true", help="Use external-memory disk-streaming solver (< 500 MiB RAM for 50M-1B+ slides).")
    ap.add_argument("--scratch-dir", default=None, help="Optional scratch directory for --stream temporary files.")
    args = ap.parse_args(argv)

    try:
        min_qv = _parse_min_qv(args.min_qv)
        filter_controls = not args.no_filter_controls
        if args.stream:
            unsupported = [
                flag for flag, enabled in (
                    ("--anndata", args.anndata),
                    ("--polygons", args.polygons),
                    ("--xenium-ranger", args.xenium_ranger),
                    ("--spatialdata", args.spatialdata),
                    ("--locate-stain", args.locate_stain),
                    ("--backend reference", args.backend == "reference"),
                ) if enabled
            ]
            if unsupported:
                raise ValueError(f"{', '.join(unsupported)} cannot be used with --stream")
            from . import segment_stream
            out_dir = Path(args.output_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            stream_out = out_dir / "stream_columns"
            if stream_out.exists():
                import shutil
                shutil.rmtree(stream_out)
            res = segment_stream(
                args.input,
                stream_out,
                x_col=args.x_col,
                y_col=args.y_col,
                z_col=args.z_col,
                gene_col=args.gene_col,
                prior_col=args.prior_col,
                weight_col=args.weight_col,
                use_prior=not args.no_prior,
                min_qv=min_qv,
                filter_controls=filter_controls,
                pixel_size_um=args.pixel_size_um,
                z_step_um=args.z_step_um,
                scratch=args.scratch_dir,
                n_threads=args.threads,
            )
            try:
                _write_assignments_parquet_stream(out_dir / "assignments.parquet", res.cell_id, res.posterior)
                assignments_file = "assignments.parquet"
            except ImportError:
                _write_assignments_csv(out_dir / "assignments.csv", res.cell_id, res.posterior)
                assignments_file = "assignments.csv"
            summary = {
                "version": __version__,
                "mode": "stream",
                "assignments_file": assignments_file,
                "n_transcripts": res.n_transcripts,
                "n_cells": res.n_cells,
                "assigned_fraction": res.assigned_fraction,
                "provenance": res.diagnostics.get("provenance"),
                "diagnostics": res.diagnostics,
            }
            _atomic_write_bytes(
                out_dir / "summary.json",
                (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8"),
            )
            return 0

        data = load_transcripts(
            args.input,
            x_col=args.x_col,
            y_col=args.y_col,
            z_col=args.z_col,
            gene_col=args.gene_col,
            prior_col=args.prior_col,
            weight_col=args.weight_col,
            min_qv=min_qv,
            filter_controls=filter_controls,
            pixel_size_um=args.pixel_size_um,
            z_step_um=args.z_step_um,
        )
        prior = None if args.no_prior else data["prior_cell_id"]
        stain_info = None
        if args.locate_stain and prior is not None and np.any(prior > 0):
            from . import locate_stain, relabel_stain
            disp, facts = locate_stain(data["x"], data["y"], data["gene_id"], prior, n_threads=args.threads)
            rad = float(facts.get("radius", 0.0))
            if facts.get("verdict") == "moved" and rad > 0.0:
                prior = relabel_stain(data["x"], data["y"], prior, disp, rad, n_threads=args.threads)
            stain_info = {k: v for k, v in facts.items() if isinstance(v, (bool, int, float, str))}

        need_polys = args.polygons or args.xenium_ranger or args.spatialdata or args.anndata
        res = segment(
            x=data["x"],
            y=data["y"],
            gene_id=data["gene_id"],
            z=data["z"],
            prior_cell_id=prior,
            weights=data["weights"],
            backend=args.backend,
            n_threads=args.threads,
            gene_names=data["gene_names"],
            compute_polygons=need_polys,
        )
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            _write_assignments_parquet(out_dir / "assignments.parquet", res.cell_id, res.posterior, data=data)
            assignments_file = "assignments.parquet"
        except ImportError:
            _write_assignments_csv(out_dir / "assignments.csv", res.cell_id, res.posterior)
            assignments_file = "assignments.csv"
        summary: dict[str, Any] = {
            "version": __version__,
            "assignments_file": assignments_file,
            "n_transcripts": res.n_transcripts,
            "n_cells": res.n_cells,
            "assigned_fraction": res.assigned_fraction,
            "n_dropped_qv": int(data.get("n_dropped_qv", 0)),
            "n_dropped_controls": int(data.get("n_dropped_controls", 0)),
            "diagnostics": res.diagnostics,
        }
        if stain_info is not None:
            summary["stain_map"] = stain_info
        _atomic_write_bytes(out_dir / "summary.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        if args.anndata:
            res.save_anndata(
                out_dir / "cells.h5ad",
                x=data["x"], y=data["y"], gene_id=data["gene_id"],
                z=data["z"], gene_names=data["gene_names"], weights=data["weights"],
                prior_cell_id=prior, n_threads=args.threads,
            )
        if args.polygons:
            res.save_geojson(out_dir / "cell_polygons.geojson", x=data["x"], y=data["y"], n_threads=args.threads)
        if args.xenium_ranger:
            res.save_xenium_ranger(
                out_dir / "xenium_ranger",
                x=data["x"], y=data["y"], gene_id=data["gene_id"], z=data["z"],
                gene_names=data["gene_names"], transcript_id=data.get("transcript_id"),
                n_threads=args.threads,
            )
        if args.spatialdata:
            res.save_spatialdata(
                out_dir / "spatialdata.zarr",
                x=data["x"], y=data["y"], gene_id=data["gene_id"], z=data["z"],
                gene_names=data["gene_names"], weights=data["weights"],
                prior_cell_id=prior, n_threads=args.threads,
            )
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"runtime error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
