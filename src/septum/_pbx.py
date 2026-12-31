"""Zero-dependency reader for Panbiota PBX v1 (.pbx) spatial cell files.

Implements the PBX v1 binary specification using only Python's standard library
(``zlib``, ``struct``, ``json``, ``base64``, ``urllib.request``) and ``numpy``
(with optional ``panbiota_atlas`` or ``zstandard``/``compression.zstd`` when
installed, falling back transparently to deflate-raw gene shards via stdlib
``zlib``).

Supports both local filesystem paths and HTTP(S) Range URLs while verifying
header, directory, and block CRC-32 checksums on every read.
"""
from __future__ import annotations

import base64
import json
import math
import os
import sys
from pathlib import Path
import struct
import urllib.request
import zlib
from typing import Any, Iterator

import numpy as np

HELD_BACK_BLOCKS = frozenset({
    "cell/pseudotime", "flow", "branch", "fates",
    "fate_entropy", "cyclic_phase", "growth_rate",
})
_HELD_BACK_PREFIXES = ("rheon_", "X_rheon_")

MAGIC = b"PBX1\x00\x00\x00\x00"
VERSION = 1
HEADER = struct.Struct("<8sHHIQIIIIIIQII")
HEADER_LENGTH = 64
CODEC_NONE, CODEC_ZSTD, CODEC_DEFLATE = 0, 1, 2
ESCAPE = 255
FRONT_READ = 256 * 1024

DTYPES = {
    "f32": "<f4",
    "f64": "<f8",
    "u8": "|u1",
    "i8": "|i1",
    "u16": "<u2",
    "u32": "<u4",
    "i32": "<i4",
}


class PbxError(ValueError):
    """Raised when a .pbx file is invalid, truncated, or fails CRC-32 verification."""


def is_pbx_source(obj: Any) -> bool:
    """Return True when ``obj`` is a ``.pbx`` path, ``.pbx`` HTTP(S) URL, or has PBX1 magic."""
    if isinstance(obj, PbxReader):
        return True
    if isinstance(obj, (str, os.PathLike)):
        s = os.fspath(obj)
        low = s.split("?", 1)[0].lower()
        if low.endswith(".pbx"):
            return True
        if not low.startswith(("http://", "https://")) and os.path.isfile(s):
            try:
                with open(s, "rb") as fh:
                    return fh.read(8) == MAGIC
            except OSError:
                return False
    return False


def _has_zstd() -> bool:
    try:
        from compression import zstd as _  # noqa: F401
        return True
    except Exception:
        pass
    try:
        import zstandard as _  # noqa: F401
        return True
    except Exception:
        return False


# Exact theoretical maximum compression ratio of RFC-1951 deflate (258-byte match / 2-bit symbol = 1032:1).
_RFC1951_MAX_RATIO = 1032


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if raw_size < 0:
        raise PbxError(f"Invalid negative unpacked block size {raw_size}")
    if codec == CODEC_NONE:
        if len(data) != raw_size:
            raise PbxError(f"Uncompressed block length {len(data)} != directory size {raw_size}")
        return bytes(data)
    if codec == CODEC_DEFLATE:
        max_possible = _RFC1951_MAX_RATIO * max(len(data), 1)
        if raw_size > max_possible:
            raise PbxError(
                f"PBX deflate block declares raw size {raw_size} exceeding RFC-1951 maximum "
                f"{_RFC1951_MAX_RATIO}x compressed size ({len(data)} bytes)"
            )
        try:
            dobj = zlib.decompressobj(-15)
            # Use raw_size + 1 because Python treats max_length == 0 as unlimited.
            out = dobj.decompress(data, raw_size + 1)
            if len(out) > raw_size or dobj.unconsumed_tail:
                raise PbxError(f"Unpacked deflate block exceeds directory size {raw_size}")
            tail = dobj.flush(1)
            if tail or not dobj.eof:
                raise PbxError(f"Unpacked deflate block truncated or exceeds directory size {raw_size}")
        except (zlib.error, MemoryError) as exc:
            raise PbxError(f"Invalid or oversized deflate block: {exc}") from exc
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            try:
                zd = _py_zstd.ZstdDecompressor()
                out = zd.decompress(data, max_length=raw_size + 1)
                if len(out) > raw_size or not zd.eof:
                    raise PbxError(f"Unpacked zstd block exceeds directory size {raw_size}")
            except PbxError:
                raise
            except Exception as exc:
                raise PbxError(f"Invalid zstd block: {exc}") from exc
        except ImportError:
            pass
        if out is None:
            try:
                import zstandard
            except ImportError as exc:
                raise PbxError(
                    "Reading Zstandard-compressed .pbx cell chunks directly requires "
                    "`zstandard` (or Python 3.14 `compression.zstd`); install `zstandard` "
                    "or use deflate-raw gene-shard fallback."
                ) from exc
            try:
                out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
            except (Exception, MemoryError) as exc:
                raise PbxError(f"Invalid or oversized zstd block: {exc}") from exc
    else:
        raise PbxError(f"Unsupported .pbx codec {codec}")
    if len(out) != raw_size:
        raise PbxError(f"Unpacked block length {len(out)} != directory size {raw_size}")
    return out


def _unshuffle(buf: np.ndarray, dtype: np.dtype) -> np.ndarray:
    w = dtype.itemsize
    if w == 1:
        return buf.view(dtype)
    n = buf.size // w
    if w == 2:
        return buf[:n].astype(np.uint16).__ior__(buf[n:].astype(np.uint16) << np.uint16(8)).view(dtype)
    return np.ascontiguousarray(buf.reshape(w, n).T).reshape(-1).view(dtype)


def _decode_array(raw: bytes, spec: dict[str, Any]) -> Any:
    at, size = int(spec["at"]), int(spec["bytes"])
    if at < 0 or size < 0 or at + size > len(raw):
        raise PbxError(f"{spec.get('name', '?')}: slice [{at}:{at + size}] out of bounds for {len(raw)} bytes")
    raw_shape = spec.get("shape")
    if not isinstance(raw_shape, list) or any(int(d) < 0 for d in raw_shape):
        raise PbxError(f"{spec.get('name', '?')}: invalid array shape {raw_shape!r}")
    shape = [int(d) for d in raw_shape]
    if spec["dtype"] == "utf8":
        if len(shape) != 1:
            raise PbxError(f"{spec.get('name', '?')}: utf8 array must be 1D, got {shape}")
        n = shape[0]
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    if spec["dtype"] not in DTYPES:
        raise PbxError(f"{spec.get('name', '?')}: unsupported dtype {spec['dtype']!r}")
    dt = np.dtype(DTYPES[spec["dtype"]])
    expected_bytes = math.prod(shape) * dt.itemsize
    if expected_bytes != size:
        raise PbxError(
            f"{spec.get('name', '?')}: shape {shape} * {dt.itemsize}B = {expected_bytes}B != {size}B"
        )
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(shape).copy()


def _decode_shard(
    raw: bytes, rows: int, nnz: int, width: int, lut: np.ndarray, index_limit: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if rows < 0 or nnz < 0 or width not in (2, 4):
        raise PbxError(f"Invalid PBX shard parameters: rows={rows}, nnz={nnz}, width={width}")
    b = np.frombuffer(raw, np.uint8)
    p = 4 * rows
    q = p + width * nnz
    if b.size < q + nnz:
        raise PbxError(f"Truncated PBX shard payload: got {b.size} bytes, need at least {q + nnz}")
    sizes = _unshuffle(b[:p], np.dtype("<u4"))
    if int(sizes.sum(dtype=np.int64)) != nnz:
        raise PbxError(f"PBX shard sizes sum {int(sizes.sum(dtype=np.int64))} != nnz {nnz}")
    dt = np.dtype("<u2") if width == 2 else np.dtype("<u4")
    gaps = _unshuffle(b[p:q], dt)
    # PBX v1 encodes cross-row transitions modulo 2^(8*width), so global cumsum uses dt;
    # within each row, indices must be strictly increasing with no modular wraparound.
    index = np.cumsum(gaps, dtype=dt)
    if index.size:
        mx = int(index.max())
        if mx >= index_limit or mx >= (1 << 31):
            raise PbxError(f"PBX shard index {mx} out of bounds (limit={index_limit})")
        if rows > 0:
            row_starts = np.empty(rows, dtype=np.int64)
            row_starts[0] = 0
            if rows > 1:
                np.cumsum(sizes[:-1], dtype=np.int64, out=row_starts[1:])
            in_row = np.ones(nnz, dtype=bool)
            non_empty = sizes > 0
            if np.any(non_empty):
                in_row[row_starts[non_empty]] = False
            if np.any(in_row):
                g_in = gaps[in_row].astype(np.int64, copy=False)
                if int(g_in.min()) <= 0 or int(g_in.max()) >= index_limit or int(g_in.max()) >= (1 << 31):
                    raise PbxError("PBX shard contains hostile/wrapped within-row CSR gap")
                prev_idx = index[:-1][in_row[1:]].astype(np.int64, copy=False)
                curr_idx = index[1:][in_row[1:]].astype(np.int64, copy=False)
                if np.any(curr_idx <= prev_idx):
                    raise PbxError("PBX shard contains non-monotonic within-row CSR indices")
    codes = b[q : q + nnz]
    values = lut[codes].copy()
    n_esc = int(np.count_nonzero(codes == ESCAPE))
    rem = b.size - (q + nnz)
    if rem != 4 * n_esc:
        raise PbxError(f"PBX shard escape payload length {rem} != {4 * n_esc}")
    if n_esc:
        values[codes == ESCAPE] = _unshuffle(b[q + nnz :], np.dtype("<f4"))
    return sizes, index, values


def _validate_counts_table(t: dict[str, Any], expected_total: int, label: str) -> tuple[list[int], int, int]:
    starts = t.get("start")
    if not isinstance(starts, list) or len(starts) < 1:
        raise PbxError(f"Invalid PBX {label} starts table")
    n_chunks = len(starts) - 1
    for key in ("offset", "size", "raw", "values", "crc"):
        col = t.get(key)
        if not isinstance(col, list) or len(col) != n_chunks:
            raise PbxError(f"PBX {label} table field {key!r} length mismatch (expected {n_chunks})")
    s_int = [int(v) for v in starts]
    if s_int[0] != 0 or s_int[-1] != expected_total:
        raise PbxError(f"PBX {label} starts endpoints [{s_int[0]}..{s_int[-1]}] != [0..{expected_total}]")
    width = int(t["index_width"])
    if width not in (2, 4):
        raise PbxError(f"Invalid PBX {label} index_width {width}")
    codec = int(t["codec"])
    if codec not in (CODEC_NONE, CODEC_DEFLATE, CODEC_ZSTD):
        raise PbxError(f"Unsupported PBX {label} codec {codec}")
    for i in range(n_chunks):
        if s_int[i + 1] < s_int[i]:
            raise PbxError(f"PBX {label} starts not monotonic at chunk {i}: {s_int[i]} > {s_int[i + 1]}")
        off_i, size_i, raw_i, nnz_i = int(t["offset"][i]), int(t["size"][i]), int(t["raw"][i]), int(t["values"][i])
        if off_i < 0 or size_i < 0 or raw_i < 0 or nnz_i < 0:
            raise PbxError(f"PBX {label} chunk {i} has negative length/offset")
        rows_i = s_int[i + 1] - s_int[i]
        # Exact pre-decompression shard wire lower bound: 4 bytes/row for sizes + (width + 1) bytes/nnz for indices & codes.
        min_raw_i = 4 * rows_i + nnz_i * (width + 1)
        if raw_i < min_raw_i:
            raise PbxError(
                f"PBX {label} chunk {i} raw size {raw_i} < minimum shard wire size {min_raw_i} "
                f"(rows={rows_i}, nnz={nnz_i}, width={width})"
            )
        if codec == CODEC_NONE and size_i != raw_i:
            raise PbxError(f"PBX {label} uncompressed chunk {i} size {size_i} != raw {raw_i}")
        if codec == CODEC_DEFLATE and raw_i > _RFC1951_MAX_RATIO * max(size_i, 1):
            raise PbxError(
                f"PBX {label} chunk {i} raw size {raw_i} exceeds RFC-1951 maximum "
                f"{_RFC1951_MAX_RATIO}x compressed size ({size_i} bytes)"
            )
    return s_int, width, codec


class _FileSource:
    def __init__(self, path: str | os.PathLike[str]):
        self.path = os.fspath(path)
        self._fh = open(self.path, "rb")

    def read(self, offset: int, length: int) -> bytes:
        self._fh.seek(offset)
        return self._fh.read(length)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


class _HttpRangeSource:
    def __init__(self, url: str, timeout: float = 60.0):
        self.url = url
        self.timeout = timeout

    def read(self, offset: int, length: int) -> bytes:
        if length <= 0:
            return b""
        req = urllib.request.Request(
            self.url,
            headers={"Range": f"bytes={offset}-{offset + length - 1}"},
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            return resp.read()

    def close(self) -> None:
        pass


class PbxReader:
    """Zero-dependency reader for PBX v1 (.pbx) files and HTTP(S) Range URLs."""

    def __init__(self, source: str | os.PathLike[str]):
        s = os.fspath(source)
        self.path = s
        self._source = _HttpRangeSource(s) if s.lower().startswith(("http://", "https://")) else _FileSource(s)
        try:
            self._front = self._source.read(0, FRONT_READ)
            if len(self._front) < HEADER_LENGTH or self._front[:8] != MAGIC:
                raise PbxError(f"Not a PBX v1 file: {s}")
            h = HEADER.unpack(self._front[:HEADER_LENGTH])
            if (zlib.crc32(self._front[: HEADER_LENGTH - 4]) & 0xFFFFFFFF) != h[13]:
                raise PbxError("PBX header CRC-32 mismatch")
            self.version, self.flags, self.n_cells, self.n_genes = int(h[1]), int(h[3]), int(h[4]), int(h[5])
            if self.version != VERSION:
                raise PbxError(f"Unsupported PBX version {self.version} (expected {VERSION})")
            dir_offset, dir_length, dir_raw, dir_crc = int(h[6]), int(h[7]), int(h[8]), int(h[9])
            self.data_offset, self.file_length, self.front_length = int(h[10]), int(h[11]), int(h[12])
            packed = self._fetch(dir_offset, dir_length)
            if (zlib.crc32(packed) & 0xFFFFFFFF) != dir_crc:
                raise PbxError("PBX directory CRC-32 mismatch")
            self.directory: dict[str, Any] = json.loads(_decompress(packed, CODEC_DEFLATE, dir_raw))
            self.meta: dict[str, Any] = dict(self.directory.get("meta", {}))
            if isinstance(self.meta.get("flow"), dict):
                self.meta.pop("flow", None)
            self.blocks: dict[str, dict[str, Any]] = {
                b["name"]: b
                for b in self.directory.get("blocks", [])
                if b["name"] not in HELD_BACK_BLOCKS and not str(b.get("source", "")).startswith(_HELD_BACK_PREFIXES)
            }
            self._lut = np.zeros(256, np.float32)
            c = self.directory.get("counts")
            if c:
                d = np.frombuffer(base64.b64decode(c["dictionary"]), "<f4")
                self._lut[: d.size] = d
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        self._source.close()

    def __enter__(self) -> "PbxReader":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    def _fetch(self, offset: int, size: int) -> bytes:
        if offset < 0 or size < 0:
            raise PbxError(f"Negative PBX fetch offset/size: offset={offset}, size={size}")
        if offset + size <= len(self._front):
            return self._front[offset : offset + size]
        out = self._source.read(offset, size)
        if len(out) != size:
            raise PbxError(f"Truncated PBX read at {offset}: wanted {size} bytes, got {len(out)}")
        return out

    def _read_block(self, name: str) -> dict[str, Any]:
        b = self.blocks[name]
        packed = self._fetch(self.data_offset + int(b["offset"]), int(b["size"]))
        if (zlib.crc32(packed) & 0xFFFFFFFF) != int(b["crc"]):
            raise PbxError(f"CRC-32 mismatch on block {name!r}")
        raw = _decompress(packed, int(b["codec"]), int(b["raw"]))
        return {a["name"]: _decode_array(raw, a) for a in b["arrays"]}

    @property
    def cell_columns(self) -> list[str]:
        return [n[5:] for n in self.blocks if n.startswith("cell/")]

    def gene_names(self) -> list[str]:
        if "gene/name" in self.blocks:
            return list(next(iter(self._read_block("gene/name").values())))
        if "gene/id" in self.blocks:
            return self.gene_ids()
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            ids = list(next(iter(self._read_block("gene/id").values())))
            if len(ids) != self.n_genes:
                raise PbxError(f"PBX gene/id count {len(ids)} != n_genes {self.n_genes}")
            if len(set(ids)) != len(ids):
                raise PbxError("PBX contains duplicate gene/id entries")
            return ids
        return self.gene_names()

    def xy(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/xy").values())) if "cell/xy" in self.blocks else None

    def spatial(self) -> np.ndarray | None:
        return next(iter(self._read_block("cell/spatial").values())) if "cell/spatial" in self.blocks else None

    def cell_column(self, name: str) -> Any:
        key = name if name.startswith("cell/") else f"cell/{name}"
        if key not in self.blocks:
            raise ValueError(f"PBX cell column {name!r} not found; available: {sorted(self.cell_columns)}")
        b = self.blocks[key]
        arr = next(iter(self._read_block(b["name"]).values()))
        if "categories" in b:
            cats = np.asarray(b["categories"], dtype=object)
            return cats[arr]
        return arr

    def iter_cell_chunks(self) -> Iterator[tuple[int, int, np.ndarray, np.ndarray, np.ndarray]]:
        """Yield ``(row_start, row_end, sizes, indices, values)`` over cell chunks."""
        c = self.directory.get("counts")
        if not c or "cells" not in c:
            return
        t = c["cells"]
        starts, width, codec = _validate_counts_table(t, self.n_cells, "cell")
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t["offset"][i]), int(t["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on cell chunk {i}")
            raw = _decompress(packed, codec, int(t["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t["values"][i]), width, self._lut, self.n_genes)
            yield a, b, sizes, idx.astype(np.int32, copy=False), vals

    def read_counts_coo(
        self, *, force_gene_fallback: bool = False
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return ``(cell_idx, gene_idx, values)`` in pure NumPy (zero SciPy dependency).

        Uses cell chunks natively when readable, falling back transparently to
        deflate-raw gene shards (pure stdlib ``zlib``) when Zstandard is unavailable.
        Entries are always returned in deterministic row-major ``(cell_idx, gene_idx)`` order.
        """
        c = self.directory.get("counts")
        if not c:
            return (
                np.empty(0, dtype=np.int64),
                np.empty(0, dtype=np.int32),
                np.empty(0, dtype=np.float64),
            )

        t_cells = c.get("cells")
        can_use_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
        if can_use_cells:
            _validate_counts_table(t_cells, self.n_cells, "cell")
            total_nnz = int(sum(int(v) for v in t_cells["values"]))
            cell_idx = np.empty(total_nnz, dtype=np.int64)
            gene_idx = np.empty(total_nnz, dtype=np.int32)
            values = np.empty(total_nnz, dtype=np.float64)
            pos = 0
            for a, b, sizes, sub_idx, sub_val in self.iter_cell_chunks():
                nnz = int(sub_val.size)
                if nnz == 0:
                    continue
                cell_idx[pos : pos + nnz] = np.repeat(np.arange(a, b, dtype=np.int64), sizes.astype(np.int64, copy=False))
                gene_idx[pos : pos + nnz] = sub_idx
                values[pos : pos + nnz] = sub_val.astype(np.float64, copy=False)
                pos += nnz
            return cell_idx[:pos], gene_idx[:pos], values[:pos]

        t_genes = c.get("genes")
        if t_genes is None:
            raise PbxError("PBX counts directory has neither readable cell chunks nor gene shards")
        starts, width, codec = _validate_counts_table(t_genes, self.n_genes, "gene")
        total_nnz = int(sum(int(v) for v in t_genes["values"]))
        cell_idx = np.empty(total_nnz, dtype=np.int64)
        gene_idx = np.empty(total_nnz, dtype=np.int32)
        values = np.empty(total_nnz, dtype=np.float64)
        pos = 0
        for i in range(len(starts) - 1):
            a, b = starts[i], starts[i + 1]
            packed = self._fetch(self.data_offset + int(t_genes["offset"][i]), int(t_genes["size"][i]))
            if (zlib.crc32(packed) & 0xFFFFFFFF) != int(t_genes["crc"][i]):
                raise PbxError(f"CRC-32 mismatch on gene shard {i}")
            raw = _decompress(packed, codec, int(t_genes["raw"][i]))
            sizes, idx, vals = _decode_shard(raw, b - a, int(t_genes["values"][i]), width, self._lut, self.n_cells)
            nnz = int(vals.size)
            if nnz == 0:
                continue
            gene_idx[pos : pos + nnz] = np.repeat(np.arange(a, b, dtype=np.int32), sizes.astype(np.int64, copy=False))
            cell_idx[pos : pos + nnz] = idx.astype(np.int64, copy=False)
            values[pos : pos + nnz] = vals.astype(np.float64, copy=False)
            pos += nnz
        cell_idx, gene_idx, values = cell_idx[:pos], gene_idx[:pos], values[:pos]
        if pos > 1:
            # Canonical row-major (cell_idx, gene_idx) ordering matching cell-chunk stream bit-for-bit
            order = np.lexsort((gene_idx, cell_idx))
            cell_idx = cell_idx[order]
            gene_idx = gene_idx[order]
            values = values[order]
        return cell_idx, gene_idx, values


def _try_panbiota_atlas_open(source: str | os.PathLike[str]):
    """Return an open ``panbiota_atlas.PbxFile`` if installed, else None."""
    try:
        import panbiota_atlas  # type: ignore
        cls = getattr(panbiota_atlas, "PbxFile", None)
        if cls is not None:
            return cls(source)
    except Exception:
        return None
    return None


def iter_pbx_chunks(
    source: str | os.PathLike[str],
    prior_col: str | None = None,
    *,
    force_gene_fallback: bool = False,
):
    """Stream weighted spatial transcript chunks from a local or HTTP(S) ``.pbx`` file.

    Returns ``(meta, chunk_iterator)`` where ``meta`` holds ``{"gene_names", "has_z", "has_prior"}``
    and ``chunk_iterator`` yields ``(x, y, z_or_None, gene_id, prior_or_None, weights)`` per cell
    chunk without materializing the full sparse matrix in RAM (zero SciPy dependency).
    """
    from .io import _encode_pbx_prior_column

    src = os.fspath(source)
    if not src.lower().startswith(("http://", "https://")) and not Path(src).is_file():
        raise FileNotFoundError(f"PBX file not found: {src}")

    reader = PbxReader(src)
    try:
        coords = reader.spatial()
        if coords is None:
            raise PbxError(
                f"PBX file {src!r} lacks physical spatial coordinates (cell/spatial); "
                "dissociated embedding-only cell/xy files cannot be segmented."
            )
        print(
            "septum: note — reading physical cell/spatial coordinates from .pbx; "
            "SEPTUM expects sub-cellular transcripts or spatial bins (e.g. 2 um Visium HD), "
            "not already-segmented single-cell matrices.",
            file=sys.stderr,
        )
        coords = np.asarray(coords, dtype=np.float64)
        if coords.ndim != 2 or coords.shape[0] != reader.n_cells or coords.shape[1] < 2:
            raise ValueError(
                f"PBX spatial coordinates must have shape ({reader.n_cells}, >=2), got {coords.shape}."
            )
        if not np.all(np.isfinite(coords[:, : min(3, coords.shape[1])])):
            raise ValueError("PBX spatial coordinates contain non-finite values.")
        has_z = coords.shape[1] >= 3
        gnames = [str(g) for g in (reader.gene_names() or [])]
        prior_cell = None
        if prior_col is not None:
            cname = prior_col[5:] if prior_col.startswith("cell/") else prior_col
            if cname in reader.cell_columns:
                prior_cell = _encode_pbx_prior_column(reader.cell_column(cname), reader.n_cells, prior_col)
            elif cname.lower() in ("cell", "cell_index", "cell_id"):
                prior_cell = np.arange(1, reader.n_cells + 1, dtype=np.int64)
            else:
                raise ValueError(
                    f"PBX prior column {prior_col!r} not found; available: {sorted(reader.cell_columns)}"
                )
        c = reader.directory.get("counts")
        t_cells = c.get("cells") if c else None
        can_stream_cells = (
            not force_gene_fallback
            and t_cells is not None
            and (int(t_cells["codec"]) != CODEC_ZSTD or _has_zstd())
        )
    except Exception:
        reader.close()
        raise

    meta = {
        "gene_names": gnames,
        "has_z": has_z,
        "has_prior": prior_cell is not None,
        "n_genes": int(reader.n_genes),
    }

    def _gen():
        try:
            if not c:
                return
            if can_stream_cells:
                for a, b, sizes, sub_idx, sub_val in reader.iter_cell_chunks():
                    if sub_val.size == 0:
                        continue
                    vals = sub_val.astype(np.float64, copy=False)
                    if not np.all(np.isfinite(vals)) or float(vals.min()) < 0.0:
                        raise ValueError("PBX counts contain negative or non-finite values.")
                    cidx = np.repeat(np.arange(a, b, dtype=np.int64), sizes.astype(np.int64, copy=False))
                    gidx = sub_idx.astype(np.int32, copy=False)
                    pos = vals > 0.0
                    if not np.all(pos):
                        cidx = cidx[pos]
                        gidx = gidx[pos]
                        vals = vals[pos]
                    if cidx.size == 0:
                        continue
                    xc = np.ascontiguousarray(coords[cidx, 0], dtype=np.float64)
                    yc = np.ascontiguousarray(coords[cidx, 1], dtype=np.float64)
                    zc = np.ascontiguousarray(coords[cidx, 2], dtype=np.float64) if has_z else None
                    pc = np.ascontiguousarray(prior_cell[cidx], dtype=np.int64) if prior_cell is not None else None
                    yield xc, yc, zc, np.ascontiguousarray(gidx, dtype=np.int32), pc, np.ascontiguousarray(vals, dtype=np.float64)
            else:
                cell_idx, gene_idx, vals = reader.read_counts_coo(force_gene_fallback=force_gene_fallback)
                if vals.size:
                    if not np.all(np.isfinite(vals)) or float(vals.min()) < 0.0:
                        raise ValueError("PBX counts contain negative or non-finite values.")
                    pos = vals > 0.0
                    if not np.all(pos):
                        cell_idx, gene_idx, vals = cell_idx[pos], gene_idx[pos], vals[pos]
                step = 2_000_000
                for off in range(0, cell_idx.size, step):
                    cidx = cell_idx[off : off + step]
                    gidx = gene_idx[off : off + step]
                    vc = vals[off : off + step]
                    xc = np.ascontiguousarray(coords[cidx, 0], dtype=np.float64)
                    yc = np.ascontiguousarray(coords[cidx, 1], dtype=np.float64)
                    zc = np.ascontiguousarray(coords[cidx, 2], dtype=np.float64) if has_z else None
                    pc = np.ascontiguousarray(prior_cell[cidx], dtype=np.int64) if prior_cell is not None else None
                    yield xc, yc, zc, np.ascontiguousarray(gidx, dtype=np.int32), pc, np.ascontiguousarray(vc, dtype=np.float64)
        finally:
            reader.close()

    return meta, _gen()
