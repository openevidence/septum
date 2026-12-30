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


def _csv_escape(v: Any) -> str:
    s = str(v)
    if any(ch in s for ch in (",", '"', "\n", "\r")):
        return '"' + s.replace('"', '""') + '"'
    return s


def _write_assignments_csv(
    path: Path,
    cell_id: np.ndarray,
    posterior: np.ndarray,
    chunk_size: int = 2_000_000,
    row_index: np.ndarray | None = None,
    transcript_id: Any = None,
    transcript_id_path: Path | None = None,
) -> None:
    """Atomic bounded-RAM CSV fallback when optional pyarrow is not installed."""
    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    has_tx_arr = transcript_id is not None
    has_tx_txt = (not has_tx_arr) and (transcript_id_path is not None) and transcript_id_path.is_file() and transcript_id_path.suffix == ".txt"
    has_tx = has_tx_arr or has_tx_txt
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.csv", dir=str(path.parent))
    try:
        tx_fh = transcript_id_path.open("r", encoding="utf-8") if has_tx_txt else None
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
                f.write("row_index,transcript_id,cell_id,posterior\n" if has_tx else "row_index,cell_id,posterior\n")
                n = int(len(cell_id))
                for off in range(0, n, chunk_size):
                    end = min(n, off + chunk_size)
                    ridx = np.asarray(row_index[off:end], dtype=np.int64).tolist() if row_index is not None else list(range(off, end))
                    cids = np.asarray(cell_id[off:end], dtype=np.int64).tolist()
                    posts = np.asarray(posterior[off:end], dtype=np.float64).tolist()
                    if has_tx_arr:
                        txs = np.asarray(transcript_id[off:end]).tolist()
                        f.writelines(
                            f"{int(ri)},{_csv_escape(tx)},{int(c)},{float(p):.17g}\n"
                            for ri, tx, c, p in zip(ridx, txs, cids, posts)
                        )
                    elif tx_fh is not None:
                        txs = [tx_fh.readline().rstrip("\r\n") for _ in range(end - off)]
                        f.writelines(
                            f"{int(ri)},{_csv_escape(tx)},{int(c)},{float(p):.17g}\n"
                            for ri, tx, c, p in zip(ridx, txs, cids, posts)
                        )
                    else:
                        f.writelines(
                            f"{int(ri)},{int(c)},{float(p):.17g}\n"
                            for ri, c, p in zip(ridx, cids, posts)
                        )
                f.flush()
                os.fsync(f.fileno())
        finally:
            if tx_fh is not None:
                tx_fh.close()
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_assignments_parquet_stream(
    path: Path,
    cell_id: np.ndarray,
    posterior: np.ndarray,
    chunk_size: int = 2_000_000,
    row_index: np.ndarray | None = None,
    transcript_id_path: Path | None = None,
) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tx_pf = None
    fields: list[tuple[str, Any]] = [("row_index", pa.int64())]
    if transcript_id_path is not None and transcript_id_path.is_file() and transcript_id_path.suffix == ".parquet":
        tx_pf = pq.ParquetFile(transcript_id_path)
        fields.append(("transcript_id", tx_pf.schema_arrow.field("transcript_id").type))
    fields.extend([
        ("cell_id", pa.int64()),
        ("posterior", pa.float64()),
        ("is_noise", pa.bool_()),
    ])
    schema = pa.schema(fields)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp.parquet", dir=str(path.parent))
    os.close(fd)
    try:
        n = int(len(cell_id))
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            if n == 0:
                empty_cols: dict[str, Any] = {"row_index": pa.array([], type=pa.int64())}
                if tx_pf is not None:
                    empty_cols["transcript_id"] = pa.array([], type=schema.field("transcript_id").type)
                empty_cols["cell_id"] = pa.array([], type=pa.int64())
                empty_cols["posterior"] = pa.array([], type=pa.float64())
                empty_cols["is_noise"] = pa.array([], type=pa.bool_())
                writer.write_table(pa.table(empty_cols, schema=schema))
            elif tx_pf is not None:
                off = 0
                for tx_batch in tx_pf.iter_batches(batch_size=chunk_size, columns=["transcript_id"]):
                    k = int(tx_batch.num_rows)
                    if k == 0:
                        continue
                    end = off + k
                    ridx_c = np.asarray(row_index[off:end], dtype=np.int64) if row_index is not None else np.arange(off, end, dtype=np.int64)
                    cid_c = np.asarray(cell_id[off:end], dtype=np.int64)
                    writer.write_table(pa.table({
                        "row_index": pa.array(ridx_c),
                        "transcript_id": tx_batch.column("transcript_id"),
                        "cell_id": pa.array(cid_c),
                        "posterior": pa.array(np.asarray(posterior[off:end], dtype=np.float64)),
                        "is_noise": pa.array(cid_c <= 0),
                    }, schema=schema))
                    off = end
                if off != n:
                    raise RuntimeError(f"transcript_id sidecar row count ({off}) != n_transcripts ({n})")
            else:
                for off in range(0, n, chunk_size):
                    end = min(n, off + chunk_size)
                    ridx_c = np.asarray(row_index[off:end], dtype=np.int64) if row_index is not None else np.arange(off, end, dtype=np.int64)
                    cid_c = np.asarray(cell_id[off:end], dtype=np.int64)
                    writer.write_table(pa.table({
                        "row_index": pa.array(ridx_c),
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
    ridx = (
        np.asarray(data["source_row_index"], dtype=np.int64)
        if (data is not None and data.get("source_row_index") is not None)
        else np.arange(len(cid), dtype=np.int64)
    )
    cols: dict[str, Any] = {
        "row_index": pa.array(ridx),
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
            sri_path = res.diagnostics.get("source_row_index_file")
            sri_mm = (
                np.memmap(sri_path, dtype=np.int64, mode="r")
                if (sri_path and Path(sri_path).is_file() and res.n_transcripts > 0)
                else (np.empty(0, dtype=np.int64) if sri_path else None)
            )
            tx_path_s = res.diagnostics.get("transcript_id_file")
            tx_path = Path(tx_path_s) if tx_path_s else None
            try:
                _write_assignments_parquet_stream(
                    out_dir / "assignments.parquet", res.cell_id, res.posterior,
                    row_index=sri_mm, transcript_id_path=tx_path,
                )
                assignments_file = "assignments.parquet"
            except ImportError:
                _write_assignments_csv(
                    out_dir / "assignments.csv", res.cell_id, res.posterior,
                    row_index=sri_mm, transcript_id_path=tx_path,
                )
                assignments_file = "assignments.csv"
            summary = {
                "version": __version__,
                "mode": "stream",
                "assignments_file": assignments_file,
                "n_transcripts": res.n_transcripts,
                "n_cells": res.n_cells,
                "assigned_fraction": res.assigned_fraction,
                "n_dropped_qv": int(res.diagnostics.get("n_dropped_qv", 0)),
                "n_dropped_controls": int(res.diagnostics.get("n_dropped_controls", 0)),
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
            _write_assignments_csv(
                out_dir / "assignments.csv", res.cell_id, res.posterior,
                row_index=data.get("source_row_index"), transcript_id=data.get("transcript_id"),
            )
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
                gene_names=data["gene_names"], transcript_id=(data.get("transcript_id") if data.get("transcript_id") is not None else data.get("source_row_index")),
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
