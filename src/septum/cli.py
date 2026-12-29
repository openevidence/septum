"""Command-line interface for SEPTUM."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import __version__, segment
from .io import load_transcripts
from .result import _atomic_write_bytes, _refuse_symlink


def _write_assignments_parquet(path: Path, cell_id: np.ndarray, posterior: np.ndarray) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tbl = pa.table({
        "row_index": pa.array(np.arange(len(cell_id), dtype=np.int64)),
        "cell_id": pa.array(cell_id.astype(np.int64)),
        "posterior": pa.array(posterior.astype(np.float64)),
    })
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="septum",
        description="Zero-tuning spatial transcript-to-cell segmentation.",
    )
    ap.add_argument("--version", action="version", version=f"septum {__version__}")
    ap.add_argument("input", help="Input transcript Parquet, CSV/TSV, or .pbx file (or HTTP(S) .pbx URL).")
    ap.add_argument("-o", "--output-dir", required=True, help="Output directory for assignments and summary.")
    ap.add_argument("--x-col", default=None)
    ap.add_argument("--y-col", default=None)
    ap.add_argument("--z-col", default=None)
    ap.add_argument("--gene-col", default=None)
    ap.add_argument("--prior-col", default=None)
    ap.add_argument("--no-prior", action="store_true", help="Ignore any prior nuclear column and run stain-free.")
    ap.add_argument("--weight-col", default=None)
    ap.add_argument("--backend", choices=["auto", "cpu", "reference"], default="auto")
    ap.add_argument("-t", "--threads", type=int, default=1)
    ap.add_argument("--anndata", action="store_true", help="Write cells.h5ad AnnData count matrix.")
    ap.add_argument("--polygons", action="store_true", help="Write cell_polygons.geojson.")
    args = ap.parse_args(argv)

    try:
        data = load_transcripts(
            args.input,
            x_col=args.x_col,
            y_col=args.y_col,
            z_col=args.z_col,
            gene_col=args.gene_col,
            prior_col=args.prior_col,
            weight_col=args.weight_col,
        )
        prior = None if args.no_prior else data["prior_cell_id"]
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
            compute_polygons=args.polygons,
        )
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        _write_assignments_parquet(out_dir / "assignments.parquet", res.cell_id, res.posterior)
        summary = {
            "version": __version__,
            "n_transcripts": res.n_transcripts,
            "n_cells": res.n_cells,
            "assigned_fraction": res.assigned_fraction,
            "diagnostics": res.diagnostics,
        }
        _atomic_write_bytes(out_dir / "summary.json", (json.dumps(summary, indent=2, allow_nan=False) + "\n").encode("utf-8"))
        if args.anndata:
            res.save_anndata(
                out_dir / "cells.h5ad",
                x=data["x"], y=data["y"], gene_id=data["gene_id"],
                z=data["z"], gene_names=data["gene_names"], weights=data["weights"],
            )
        if args.polygons:
            res.save_geojson(out_dir / "cell_polygons.geojson", x=data["x"], y=data["y"])
        return 0
    except (ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"runtime error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
