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
import os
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


def _decompress(data: bytes, codec: int, raw_size: int) -> bytes:
    if codec == CODEC_NONE:
        out = bytes(data)
    elif codec == CODEC_DEFLATE:
        out = zlib.decompress(data, -15, raw_size or 1)
    elif codec == CODEC_ZSTD:
        out = None
        try:
            from compression import zstd as _py_zstd
            out = _py_zstd.decompress(data)
        except Exception:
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
            out = zstandard.ZstdDecompressor().decompress(data, max_output_size=raw_size)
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
    if spec["dtype"] == "utf8":
        n = int(spec["shape"][0])
        out = raw[at : at + size].decode("utf-8").split("\n") if n else []
        if len(out) != n:
            raise PbxError(f"{spec['name']}: decoded {len(out)} strings, expected {n}")
        return out
    dt = np.dtype(DTYPES[spec["dtype"]])
    buf = np.frombuffer(raw, np.uint8, size, at)
    arr = _unshuffle(buf, dt) if spec.get("filter") == "shuffle" else buf.view(dt)
    return arr.reshape(spec["shape"]).copy()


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
    index = np.cumsum(gaps, dtype=dt)
    if index.size:
        mx = int(index.max())
        if mx >= index_limit or mx >= (1 << 31):
            raise PbxError(f"PBX shard index {mx} out of bounds (limit={index_limit})")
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
    for i in range(n_chunks):
        if s_int[i + 1] < s_int[i]:
            raise PbxError(f"PBX {label} starts not monotonic at chunk {i}: {s_int[i]} > {s_int[i + 1]}")
        if int(t["offset"][i]) < 0 or int(t["size"][i]) < 0 or int(t["raw"][i]) < 0 or int(t["values"][i]) < 0:
            raise PbxError(f"PBX {label} chunk {i} has negative length/offset")
    width = int(t["index_width"])
    if width not in (2, 4):
        raise PbxError(f"Invalid PBX {label} index_width {width}")
    return s_int, width, int(t["codec"])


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
            return list(next(iter(self._read_block("gene/id").values())))
        return [f"gene_{i}" for i in range(self.n_genes)]

    def gene_ids(self) -> list[str]:
        if "gene/id" in self.blocks:
            return list(next(iter(self._read_block("gene/id").values())))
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
