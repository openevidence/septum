"""Command-line interface for SEPTUM."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from . import __version__, segment
from .io import _check_scales, load_transcripts
from .result import _atomic_write_bytes, _refuse_symlink


def _csv_escape(v: Any) -> str:
    s = str(v)
    if any(ch in s for ch in (",", '"', "\n", "\r")):
        return '"' + s.replace('"', '""') + '"'
    return s


class _Table:
    """What is told of every molecule, some rows at a time: always the same columns in the same order, wherever it comes from.

    row_index, transcript_id, x, y, z, gene, cell_id, posterior, is_noise; what the input does not have is left out."""

    def __init__(self, cell_id: np.ndarray, posterior: np.ndarray, *, row_index: np.ndarray | None = None, transcript_id: Any = None,
                 x: Any = None, y: Any = None, z: Any = None, gene_id: Any = None, gene_names: Any = None) -> None:
        self.n = int(len(cell_id))
        self.cell_id, self.posterior, self.row_index = cell_id, posterior, row_index
        self.transcript_id = transcript_id
        self.place = [(k, v) for k, v in (("x", x), ("y", y), ("z", z)) if v is not None]
        self.gene_id = gene_id
        self.genes = None if gene_id is None else np.array([str(g) for g in (gene_names or [])], dtype=object)

    @classmethod
    def of_stream(cls, res: Any) -> "_Table":
        """The table of a result on disk, with the columns that were read from the input."""
        told = res.diagnostics

        def column(name: str, dtype: Any) -> np.ndarray | None:
            path = told.get(name)
            if not path or not Path(path).is_file():
                return None
            return np.memmap(path, dtype=dtype, mode="r") if res.n_transcripts else np.empty(0, dtype=dtype)

        path = told.get("transcript_id_file")
        return cls(
            res.cell_id, res.posterior, row_index=column("source_row_index_file", np.int64), transcript_id=Path(path) if path else None,
            x=column("x_file", np.float64), y=column("y_file", np.float64), z=column("z_file", np.float64),
            gene_id=column("gene_id_file", np.int32), gene_names=res.gene_names,
        )

    def columns(self) -> list[str]:
        return [
            "row_index", *(["transcript_id"] if self.transcript_id is not None else []), *(k for k, _ in self.place),
            *(["gene"] if self.gene_id is not None else []), "cell_id", "posterior", "is_noise",
        ]

    def rows(self, at: int, end: int, names: Any) -> dict[str, Any]:
        """Rows `at` to `end`; `names` holds their transcript_id."""
        cell = np.asarray(self.cell_id[at:end], dtype=np.int64)
        out: dict[str, Any] = {"row_index": np.arange(at, end, dtype=np.int64) if self.row_index is None else np.asarray(self.row_index[at:end], dtype=np.int64)}
        if self.transcript_id is not None:
            out["transcript_id"] = names
        for k, v in self.place:
            out[k] = np.asarray(v[at:end], dtype=np.float64)
        if self.gene_id is not None:
            g = np.asarray(self.gene_id[at:end], dtype=np.int64)
            out["gene"] = self.genes[g] if self.genes.size else np.array([f"gene_{i}" for i in g.tolist()], dtype=object)
        out.update(cell_id=cell, posterior=np.asarray(self.posterior[at:end], dtype=np.float64), is_noise=cell <= 0)
        return out


def _replace_with(path: Path, suffix: str, write: Any) -> None:
    """Writes beside `path` first, and puts the file in its place when it is whole."""
    _refuse_symlink(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp" + suffix, dir=str(path.parent))
    os.close(fd)
    try:
        write(tmp)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _write_assignments_csv(path: Path, table: _Table, chunk_size: int = 1 << 19) -> None:
    """Atomic bounded-RAM CSV fallback when optional pyarrow is not installed."""
    def write(tmp: str) -> None:
        names = table.transcript_id
        lines = names.open("r", encoding="utf-8") if isinstance(names, Path) else None
        try:
            with open(tmp, "w", encoding="utf-8", newline="") as f:
                f.write(",".join(table.columns()) + "\n")
                for at in range(0, table.n, chunk_size):
                    end = min(table.n, at + chunk_size)
                    ids = None if names is None else [lines.readline().rstrip("\r\n") for _ in range(end - at)] if lines else np.asarray(names[at:end]).tolist()
                    text = []
                    for name, v in table.rows(at, end, ids).items():
                        v = v if isinstance(v, list) else v.tolist()
                        text.append([f"{p:.17g}" for p in v] if name in ("x", "y", "z", "posterior") else [_csv_escape(p) for p in v])
                    f.writelines(",".join(row) + "\n" for row in zip(*text))
                f.flush()
                os.fsync(f.fileno())
        finally:
            if lines is not None:
                lines.close()

    _replace_with(path, ".csv", write)


def _write_assignments_parquet(path: Path, table: _Table, chunk_size: int = 2_000_000) -> None:
    import pyarrow as pa
    import pyarrow.parquet as pq

    kinds = dict(row_index=pa.int64(), x=pa.float64(), y=pa.float64(), z=pa.float64(), gene=pa.string(), cell_id=pa.int64(), posterior=pa.float64(), is_noise=pa.bool_())
    names = table.transcript_id
    stored = pq.ParquetFile(names) if isinstance(names, Path) else None
    if stored is not None:
        kinds["transcript_id"] = stored.schema_arrow.field("transcript_id").type
    elif names is not None:
        kinds["transcript_id"] = pa.array(names).type
    schema = pa.schema([(c, kinds[c]) for c in table.columns()])

    def parts() -> Any:
        """The rows, a few million at a time, with the names of their molecules."""
        if stored is None:
            for at in range(0, table.n, chunk_size):
                yield at, min(table.n, at + chunk_size), None if names is None else names[at:at + chunk_size]
            return
        at = 0
        for batch in stored.iter_batches(batch_size=chunk_size, columns=["transcript_id"]):
            if batch.num_rows:
                yield at, at + batch.num_rows, batch.column("transcript_id")
                at += batch.num_rows
        if at != table.n:
            raise RuntimeError(f"transcript_id sidecar row count ({at}) != n_transcripts ({table.n})")

    def write(tmp: str) -> None:
        with pq.ParquetWriter(tmp, schema, compression="zstd") as writer:
            written = False
            for at, end, ids in parts():
                writer.write_table(pa.table({c: v if isinstance(v, pa.Array) else pa.array(v, type=kinds[c]) for c, v in table.rows(at, end, ids).items()}, schema=schema))
                written = True
            if not written:
                writer.write_table(schema.empty_table())

    _replace_with(path, ".parquet", write)


def _write_assignments(folder: Path, table: _Table) -> str:
    """Writes assignments.parquet, or assignments.csv where pyarrow is not installed, and returns the name."""
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        _write_assignments_csv(folder / "assignments.csv", table)
        return "assignments.csv"
    _write_assignments_parquet(folder / "assignments.parquet", table)
    return "assignments.parquet"


def _parse_min_qv(val: str | None) -> float | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("none", "off", "false", ""):
        return None
    v = float(s)
    if not math.isfinite(v):
        raise ValueError(f"--min-qv must be a finite number (or 'none'), got {val!r}")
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
        _check_scales(min_qv, args.pixel_size_um, args.z_step_um)
        if args.output_dir == "-":
            raise ValueError("-o needs the path of a folder; results cannot be written to standard output")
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
            assignments_file = _write_assignments(out_dir, _Table.of_stream(res))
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
        assignments_file = _write_assignments(out_dir, _Table(
            res.cell_id, res.posterior, row_index=data.get("source_row_index"), transcript_id=data.get("transcript_id"),
            x=data["x"], y=data["y"], z=data["z"], gene_id=data["gene_id"], gene_names=data["gene_names"],
        ))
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
    except ModuleNotFoundError as exc:
        if exc.name is None or exc.name.split(".")[0] in ("septum", "numpy"):
            print(f"runtime error: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        print(f'error: this needs the package {exc.name.split(".")[0]}, which is not installed. Run: pip install "septum[io]"', file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"runtime error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
