"""Self-contained tests for Panbiota PBX v1 (.pbx) ingestion and CLI integration."""
from __future__ import annotations

import base64
import json
import struct
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pytest

from septum import is_pbx_source, load_pbx, load_transcripts, segment
from septum._pbx import CODEC_DEFLATE, CODEC_NONE, HEADER, HEADER_LENGTH, MAGIC, PbxError, PbxReader
from septum.cli import main as cli_main


def _align8(n: int) -> int:
    return (n + 7) & ~7


def _pack_deflate_raw(raw: bytes) -> bytes:
    co = zlib.compressobj(level=6, method=zlib.DEFLATED, wbits=-15)
    return co.compress(raw) + co.flush()


def _encode_shard_plain(rows_indices: list[np.ndarray], rows_vals: list[np.ndarray], lut_list: list[float]) -> bytes:
    """Encode a PBX sparse shard (width=4, plain float32/LUT values) matching _decode_shard."""
    sizes = np.array([int(idx.size) for idx in rows_indices], dtype="<u4")
    all_idx = np.concatenate(rows_indices).astype("<u4") if any(a.size for a in rows_indices) else np.empty(0, dtype="<u4")
    all_val = np.concatenate(rows_vals).astype("<f4") if any(a.size for a in rows_vals) else np.empty(0, dtype="<f4")
    if all_idx.size > 0:
        gaps = np.empty_like(all_idx)
        gaps[0] = all_idx[0]
        if all_idx.size > 1:
            gaps[1:] = all_idx[1:] - all_idx[:-1]
    else:
        gaps = np.empty(0, dtype="<u4")
    lut_map = {float(v): i for i, v in enumerate(lut_list)}
    codes = np.empty(all_val.size, dtype=np.uint8)
    esc_vals = []
    for i, v in enumerate(all_val.tolist()):
        c = lut_map.get(float(v), 255)
        codes[i] = c
        if c == 255:
            esc_vals.append(v)

    def shuffle_u4(arr: np.ndarray) -> bytes:
        if arr.size == 0:
            return b""
        b = arr.view(np.uint8).reshape(-1, 4)
        return np.ascontiguousarray(b.T).tobytes()

    out = bytearray()
    out.extend(shuffle_u4(sizes))
    out.extend(shuffle_u4(gaps))
    out.extend(codes.tobytes())
    if esc_vals:
        out.extend(shuffle_u4(np.array(esc_vals, dtype="<f4")))
    return bytes(out)


def _write_synthetic_pbx(
    path: Path,
    coords: np.ndarray,
    counts: np.ndarray,
    gene_names: list[str],
    clusters: list[str] | None = None,
) -> Path:
    """Build a valid CRC-32-checked PBX v1 file with both cell chunks and deflate-raw gene shards."""
    n_cells, n_genes = counts.shape
    lut_vals = [1.0, 2.0, 3.0, 4.0, 5.0]
    lut_b64 = base64.b64encode(np.array(lut_vals, dtype="<f4").tobytes()).decode("ascii")

    data_buf = bytearray()
    blocks_meta = []

    def add_block(name: str, raw_payload: bytes, arrays_meta: list[dict], extra: dict | None = None):
        pad = _align8(len(data_buf)) - len(data_buf)
        data_buf.extend(b"\x00" * pad)
        off = len(data_buf)
        packed = _pack_deflate_raw(raw_payload)
        crc = zlib.crc32(packed) & 0xFFFFFFFF
        data_buf.extend(packed)
        entry = {
            "name": name,
            "offset": off,
            "size": len(packed),
            "raw": len(raw_payload),
            "codec": CODEC_DEFLATE,
            "crc": crc,
            "arrays": arrays_meta,
        }
        if extra:
            entry.update(extra)
        blocks_meta.append(entry)

    # cell/spatial
    sp_arr = np.ascontiguousarray(coords, dtype="<f4")
    add_block(
        "cell/spatial",
        sp_arr.tobytes(),
        [{"name": "spatial", "dtype": "f32", "shape": list(sp_arr.shape), "at": 0, "bytes": sp_arr.nbytes}],
    )
    # gene/name
    gn_bytes = "\n".join(gene_names).encode("utf-8")
    add_block(
        "gene/name",
        gn_bytes,
        [{"name": "name", "dtype": "utf8", "shape": [n_genes], "at": 0, "bytes": len(gn_bytes)}],
    )
    # optional cell/cluster categorical block
    if clusters is not None:
        cats, codes = np.unique(clusters, return_inverse=True)
        code_arr = np.ascontiguousarray(codes, dtype="<u2")
        add_block(
            "cell/cluster",
            code_arr.tobytes(),
            [{"name": "cluster", "dtype": "u16", "shape": [n_cells], "at": 0, "bytes": code_arr.nbytes}],
            extra={"categories": [str(c) for c in cats.tolist()]},
        )

    # Cell chunk (CODEC_NONE for zero-zstd cell-chunk testing)
    c_rows_idx = [np.nonzero(counts[i] > 0)[0].astype(np.uint32) for i in range(n_cells)]
    c_rows_val = [counts[i, c_rows_idx[i]].astype(np.float32) for i in range(n_cells)]
    c_raw = _encode_shard_plain(c_rows_idx, c_rows_val, lut_vals)
    pad = _align8(len(data_buf)) - len(data_buf)
    data_buf.extend(b"\x00" * pad)
    c_off = len(data_buf)
    c_crc = zlib.crc32(c_raw) & 0xFFFFFFFF
    data_buf.extend(c_raw)
    c_nnz = int(sum(a.size for a in c_rows_idx))

    # Deflate-raw gene shard
    g_rows_idx = [np.nonzero(counts[:, j] > 0)[0].astype(np.uint32) for j in range(n_genes)]
    g_rows_val = [counts[g_rows_idx[j], j].astype(np.float32) for j in range(n_genes)]
    g_raw = _encode_shard_plain(g_rows_idx, g_rows_val, lut_vals)
    g_packed = _pack_deflate_raw(g_raw)
    pad = _align8(len(data_buf)) - len(data_buf)
    data_buf.extend(b"\x00" * pad)
    g_off = len(data_buf)
    g_crc = zlib.crc32(g_packed) & 0xFFFFFFFF
    data_buf.extend(g_packed)
    g_nnz = int(sum(a.size for a in g_rows_idx))

    directory = {
        "meta": {"title": "synthetic_test"},
        "blocks": blocks_meta,
        "counts": {
            "dictionary": lut_b64,
            "cells": {
                "start": [0, n_cells],
                "offset": [c_off],
                "size": [len(c_raw)],
                "raw": [len(c_raw)],
                "values": [c_nnz],
                "crc": [c_crc],
                "index_width": 4,
                "codec": CODEC_NONE,
            },
            "genes": {
                "start": [0, n_genes],
                "offset": [g_off],
                "size": [len(g_packed)],
                "raw": [len(g_raw)],
                "values": [g_nnz],
                "crc": [g_crc],
                "index_width": 4,
                "codec": CODEC_DEFLATE,
            },
        },
    }
    dir_raw = json.dumps(directory).encode("utf-8")
    dir_packed = _pack_deflate_raw(dir_raw)
    dir_crc = zlib.crc32(dir_packed) & 0xFFFFFFFF
    dir_offset = HEADER_LENGTH
    data_offset = _align8(dir_offset + len(dir_packed))
    file_length = data_offset + len(data_buf)
    front_length = data_offset

    hdr_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI",
        MAGIC,
        1,
        HEADER_LENGTH,
        0,
        n_cells,
        n_genes,
        dir_offset,
        len(dir_packed),
        len(dir_raw),
        dir_crc,
        data_offset,
        file_length,
        front_length,
    )
    hdr_crc = zlib.crc32(hdr_wo_crc) & 0xFFFFFFFF
    hdr = hdr_wo_crc + struct.pack("<I", hdr_crc)
    assert len(hdr) == HEADER_LENGTH

    blob = bytearray(hdr)
    blob.extend(dir_packed)
    blob.extend(b"\x00" * (data_offset - len(blob)))
    blob.extend(data_buf)
    path.write_bytes(bytes(blob))
    return path


def _make_clustered_spatial_pbx(path: Path, dim: int = 2) -> Path:
    rng = np.random.default_rng(123)
    # 20 crisp spatial cells (grid 5x4) with 24 genes & distinct gene profiles
    n_cells, n_genes = 20, 24
    coords = np.zeros((n_cells, dim), dtype=np.float32)
    counts = np.zeros((n_cells, n_genes), dtype=np.float32)
    clusters = []
    for i in range(n_cells):
        coords[i, 0] = (i % 5) * 20.0 + float(rng.normal(0.0, 0.5))
        coords[i, 1] = (i // 5) * 20.0 + float(rng.normal(0.0, 0.5))
        if dim == 3:
            coords[i, 2] = (i % 2) * 10.0
        grp = i % 3
        clusters.append(f"type_{grp}" if i != 0 else "UNASSIGNED")
        base_g = grp * 8
        counts[i, base_g : base_g + 6] = rng.integers(2, 8, size=6)
    gene_names = [f"G{j:02d}" for j in range(n_genes)]
    return _write_synthetic_pbx(path, coords, counts, gene_names, clusters=clusters)


def test_is_pbx_source_paths_urls_and_magic(tmp_path: Path):
    pbx = _make_clustered_spatial_pbx(tmp_path / "sample.pbx", dim=2)
    assert is_pbx_source(pbx)
    assert is_pbx_source(str(pbx))
    assert is_pbx_source("https://example.org/data/atlas.pbx?sig=abc")
    assert not is_pbx_source("https://example.org/data/atlas.parquet")
    # Magic-byte detection without .pbx extension
    raw_copy = tmp_path / "magic_only.bin"
    raw_copy.write_bytes(pbx.read_bytes())
    assert is_pbx_source(raw_copy)
    plain = tmp_path / "plain.csv"
    plain.write_text("x,y,gene\n0,0,A\n", encoding="utf-8")
    assert not is_pbx_source(plain)


def test_load_pbx_2d_3d_gene_fallback_and_prior(tmp_path: Path):
    pbx2 = _make_clustered_spatial_pbx(tmp_path / "s2d.pbx", dim=2)
    d_cell = load_transcripts(pbx2)
    d_gene = load_pbx(pbx2, force_gene_fallback=True)
    assert d_cell["z"] is None
    assert d_cell["prior_cell_id"] is None
    assert len(d_cell["gene_names"]) == 24
    assert d_cell["x"].size == 120
    assert float(d_cell["weights"].min()) > 0.0
    np.testing.assert_array_equal(d_cell["x"], d_gene["x"])
    np.testing.assert_array_equal(d_cell["y"], d_gene["y"])
    np.testing.assert_array_equal(d_cell["gene_id"], d_gene["gene_id"])
    np.testing.assert_array_equal(d_cell["weights"], d_gene["weights"])

    # Prior column ("cluster" and "cell/cluster" equivalent; cell 0 was UNASSIGNED -> 0)
    d_pr1 = load_transcripts(pbx2, prior_col="cluster")
    d_pr2 = load_transcripts(pbx2, prior_col="cell/cluster")
    np.testing.assert_array_equal(d_pr1["prior_cell_id"], d_pr2["prior_cell_id"])
    assert int(np.sum(d_pr1["prior_cell_id"] == 0)) == 6
    assert int(np.sum(d_pr1["prior_cell_id"] > 0)) == 114

    # 1-based cell index prior ("cell")
    d_cell_pr = load_transcripts(pbx2, prior_col="cell")
    assert int(d_cell_pr["prior_cell_id"].min()) == 1
    assert int(d_cell_pr["prior_cell_id"].max()) == 20

    # Invalid prior column raises ValueError
    with pytest.raises(ValueError, match="not found"):
        load_transcripts(pbx2, prior_col="nonexistent_col")

    # 3D spatial block
    pbx3 = _make_clustered_spatial_pbx(tmp_path / "s3d.pbx", dim=3)
    d3 = load_transcripts(pbx3)
    assert d3["z"] is not None
    assert d3["z"].shape == d3["x"].shape
    assert np.all(np.isfinite(d3["z"]))


def test_pbx_crc32_corruption_rejected(tmp_path: Path):
    pbx = _make_clustered_spatial_pbx(tmp_path / "corrupt.pbx", dim=2)
    raw = bytearray(pbx.read_bytes())

    # 1) Corrupt header byte
    bad_hdr = tmp_path / "bad_hdr.pbx"
    b1 = bytearray(raw)
    b1[20] ^= 0xFF
    bad_hdr.write_bytes(bytes(b1))
    with pytest.raises(PbxError, match="header CRC-32"):
        load_transcripts(bad_hdr)

    # 2) Corrupt directory byte
    bad_dir = tmp_path / "bad_dir.pbx"
    b2 = bytearray(raw)
    b2[HEADER_LENGTH + 4] ^= 0xFF
    bad_dir.write_bytes(bytes(b2))
    with pytest.raises(PbxError, match="directory CRC-32"):
        load_transcripts(bad_dir)

    # 3) Corrupt data payload byte (cell/spatial block)
    with PbxReader(pbx) as r:
        sp_off = r.data_offset + int(r.blocks["cell/spatial"]["offset"])
    bad_blk = tmp_path / "bad_blk.pbx"
    b3 = bytearray(raw)
    b3[sp_off + 2] ^= 0xFF
    bad_blk.write_bytes(bytes(b3))
    with pytest.raises(PbxError, match="CRC-32 mismatch"):
        load_transcripts(bad_blk)


def test_pbx_end_to_end_segment_and_cli_zero_scipy(tmp_path: Path):
    pbx = _make_clustered_spatial_pbx(tmp_path / "e2e.pbx", dim=2)
    # Run in a fresh Python subprocess to guarantee zero SciPy import across load + segment!
    code = f"""
import sys, septum
data = septum.load_transcripts({str(pbx)!r}, prior_col="cell")
res = septum.segment(
    data["x"], data["y"], data["gene_id"],
    z=data["z"], prior_cell_id=data["prior_cell_id"], weights=data["weights"],
    gene_names=data["gene_names"], backend="cpu", n_threads=1,
)
assert "scipy" not in sys.modules, "SciPy must NOT be imported during PBX load or CPU segment!"
assert res.n_transcripts == data["x"].size
assert res.cell_id.shape == data["x"].shape
assert res.posterior.shape == data["x"].shape
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, f"Subprocess failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"



def test_pbx_cli_end_to_end(tmp_path: Path):
    pytest.importorskip("pyarrow")
    pbx = _make_clustered_spatial_pbx(tmp_path / "cli_e2e.pbx", dim=2)
    out1 = tmp_path / "cli_out_sf"
    rc1 = cli_main([str(pbx), "-o", str(out1), "--no-prior", "--backend", "cpu"])
    assert rc1 == 0
    assert (out1 / "assignments.parquet").is_file()
    assert (out1 / "summary.json").is_file()

    out2 = tmp_path / "cli_out_pr"
    rc2 = cli_main([str(pbx), "-o", str(out2), "--prior-col", "cluster", "--backend", "cpu"])
    assert rc2 == 0
    summary = json.loads((out2 / "summary.json").read_text(encoding="utf-8"))
    assert summary["n_transcripts"] == 120


def _write_custom_pbx(
    path: Path,
    *,
    n_cells: int = 2,
    n_genes: int = 5,
    cell_sizes: np.ndarray | None = None,
    cell_gaps: np.ndarray | None = None,
    cell_starts: list[int] | None = None,
    gene_sizes: np.ndarray | None = None,
    gene_gaps: np.ndarray | None = None,
    gene_starts: list[int] | None = None,
) -> Path:
    import base64, json, struct, zlib
    from septum._pbx import CODEC_DEFLATE, HEADER, HEADER_LENGTH, MAGIC, VERSION

    def _shuf(arr: np.ndarray) -> bytes:
        raw = np.ascontiguousarray(arr).view(np.uint8)
        w = arr.dtype.itemsize
        return raw.tobytes() if w == 1 else np.ascontiguousarray(raw.reshape(-1, w).T).tobytes()

    def _pack_deflate(raw: bytes) -> bytes:
        co = zlib.compressobj(level=6, wbits=-15)
        return co.compress(raw) + co.flush()

    lut = np.array([1.0, 2.0], dtype="<f4")
    payload = bytearray()
    blocks = []

    xy = np.array([[0.0, 0.0], [10.0, 0.0]], dtype="<f4")[:n_cells]
    raw_xy = _shuf(xy)
    p_xy = _pack_deflate(raw_xy)
    blocks.append({
        "name": "cell/spatial", "codec": CODEC_DEFLATE, "offset": len(payload),
        "size": len(p_xy), "raw": len(raw_xy), "crc": zlib.crc32(p_xy) & 0xFFFFFFFF,
        "arrays": [{"name": "spatial", "dtype": "f32", "shape": [n_cells, 2], "at": 0, "bytes": len(raw_xy), "filter": "shuffle"}],
    })
    payload.extend(p_xy)

    counts: dict[str, object] = {"dictionary": base64.b64encode(lut.tobytes()).decode("ascii")}
    if cell_sizes is not None and cell_gaps is not None:
        nnz = int(cell_gaps.size)
        raw_c = _shuf(cell_sizes.astype("<u4")) + _shuf(cell_gaps.astype("<u4")) + np.zeros(nnz, dtype=np.uint8).tobytes()
        p_c = _pack_deflate(raw_c)
        off_c = len(payload); payload.extend(p_c)
        counts["cells"] = {
            "start": cell_starts if cell_starts is not None else [0, n_cells],
            "index_width": 4, "codec": CODEC_DEFLATE,
            "offset": [off_c], "size": [len(p_c)], "raw": [len(raw_c)], "values": [nnz],
            "crc": [zlib.crc32(p_c) & 0xFFFFFFFF],
        }
    if gene_sizes is not None and gene_gaps is not None:
        nnz = int(gene_gaps.size)
        raw_g = _shuf(gene_sizes.astype("<u4")) + _shuf(gene_gaps.astype("<u4")) + np.zeros(nnz, dtype=np.uint8).tobytes()
        p_g = _pack_deflate(raw_g)
        off_g = len(payload); payload.extend(p_g)
        counts["genes"] = {
            "start": gene_starts if gene_starts is not None else [0, n_genes],
            "index_width": 4, "codec": CODEC_DEFLATE,
            "offset": [off_g], "size": [len(p_g)], "raw": [len(raw_g)], "values": [nnz],
            "crc": [zlib.crc32(p_g) & 0xFFFFFFFF],
        }

    dir_raw = json.dumps({"meta": {}, "blocks": blocks, "counts": counts}).encode("utf-8")
    dir_packed = _pack_deflate(dir_raw)
    dir_offset = HEADER_LENGTH
    data_offset = dir_offset + len(dir_packed)
    file_len = data_offset + len(payload)
    h_wo_crc = struct.pack(
        "<8sHHIQIIIIIIQI", MAGIC, VERSION, 0, 0, n_cells, n_genes,
        dir_offset, len(dir_packed), len(dir_raw), zlib.crc32(dir_packed) & 0xFFFFFFFF,
        data_offset, file_len, data_offset,
    )
    header = h_wo_crc + struct.pack("<I", zlib.crc32(h_wo_crc) & 0xFFFFFFFF)
    path.write_bytes(header + dir_packed + bytes(payload))
    return path


def test_pbx_rejects_malformed_indices_starts_and_sizes(tmp_path: Path):
    """Valid-CRC32 .pbx files with OOB/uint32-overflow indices, bad starts, or mismatched sizes must raise PbxError."""
    import septum
    from septum._pbx import PbxError, PbxReader

    # 1. cell chunk uint32 >= 2^31 (must NOT wrap to negative int32)
    p1 = _write_custom_pbx(tmp_path / "u32_cell.pbx", cell_sizes=np.array([1, 1]), cell_gaps=np.array([0, 1 << 31], dtype="<u4"))
    with pytest.raises(PbxError):
        septum.load_pbx(p1)

    # 2. cell chunk gene_id == n_genes (OOB)
    p2 = _write_custom_pbx(tmp_path / "oob_cell.pbx", cell_sizes=np.array([1, 1]), cell_gaps=np.array([0, 5], dtype="<u4"))
    with pytest.raises(PbxError):
        septum.load_pbx(p2)

    # 3. gene shard uint32 >= 2^31 (gene fallback)
    p3 = _write_custom_pbx(tmp_path / "u32_gene.pbx", gene_sizes=np.array([2, 0, 0, 0, 0]), gene_gaps=np.array([0, 1 << 31], dtype="<u4"))
    with pytest.raises(PbxError):
        with PbxReader(p3) as r:
            r.read_counts_coo(force_gene_fallback=True)

    # 4. gene shard cell_id == n_cells (OOB)
    p4 = _write_custom_pbx(tmp_path / "oob_gene.pbx", gene_sizes=np.array([2, 0, 0, 0, 0]), gene_gaps=np.array([0, 2], dtype="<u4"))
    with pytest.raises(PbxError):
        with PbxReader(p4) as r:
            r.read_counts_coo(force_gene_fallback=True)

    # 5. bad starts endpoint (starts[-1] != n_cells)
    p5 = _write_custom_pbx(tmp_path / "bad_end.pbx", cell_sizes=np.array([1, 1]), cell_gaps=np.array([0, 1], dtype="<u4"), cell_starts=[0, 9])
    with pytest.raises(PbxError):
        septum.load_pbx(p5)

    # 6. non-monotonic starts
    p6 = _write_custom_pbx(tmp_path / "nonmono.pbx", cell_sizes=np.array([1, 1]), cell_gaps=np.array([0, 1], dtype="<u4"), cell_starts=[0, 2, 1])
    with pytest.raises(PbxError):
        septum.load_pbx(p6)

    # 7. sizes.sum() != nnz
    p7 = _write_custom_pbx(tmp_path / "bad_sizes.pbx", cell_sizes=np.array([5, 5]), cell_gaps=np.array([0, 1], dtype="<u4"))
    with pytest.raises(PbxError):
        septum.load_pbx(p7)

    # 8. negative _fetch offset/size
    p_ok = _write_custom_pbx(tmp_path / "ok.pbx", cell_sizes=np.array([1, 1]), cell_gaps=np.array([0, 1], dtype="<u4"))
    with PbxReader(p_ok) as r:
        with pytest.raises(PbxError):
            r._fetch(-1, 4)
        with pytest.raises(PbxError):
            r._fetch(0, -1)


def test_pbx_rejects_negative_cell_chunk_values_before_alloc(tmp_path):
    """Negative t_cells['values'] must raise PbxError before np.empty(total_nnz) raises ValueError."""
    from septum._pbx import PbxError, PbxReader
    p = _make_clustered_spatial_pbx(tmp_path / "neg_cells.pbx")
    with PbxReader(str(p)) as rdr:
        rdr.directory["counts"]["cells"]["values"] = [-5]
        with pytest.raises(PbxError):
            rdr.read_counts_coo()


def test_pbx_zip_bomb_deflate_ratio_and_oversized_stream_raises_pbx_error():
    """RFC-1951 1032x pre-check and streaming cap reject hostile deflate bombs as PbxError without MemoryError."""
    import zlib
    from septum._pbx import CODEC_DEFLATE, PbxError, _decompress

    # 1. Hostile directory declaring raw_size > 1032x compressed bytes (zero decompression work!)
    co = zlib.compressobj(level=9, wbits=-15)
    tiny = co.compress(b"\x00" * 1024) + co.flush()
    with pytest.raises(PbxError, match="RFC-1951"):
        _decompress(tiny, CODEC_DEFLATE, 10**12)

    # 2. Real zip-bomb payload (512 KiB of zeros compressed to ~520 B) declaring small raw_size=64
    co2 = zlib.compressobj(level=9, wbits=-15)
    bomb = co2.compress(b"\x00" * (512 * 1024)) + co2.flush()
    with pytest.raises(PbxError, match="exceeds directory size"):
        _decompress(bomb, CODEC_DEFLATE, 64)

    # 3. Also guard raw_size == 0 (Python zlib max_length=0 footgun!)
    with pytest.raises(PbxError, match="exceeds directory size"):
        _decompress(bomb, CODEC_DEFLATE, 0)


def test_pbx_bogus_nnz_exceeding_wire_bound_raises_pbx_error_without_alloc():
    """Bogus huge nnz exceeding pre-decompression shard wire bound raises PbxError before np.empty(total_nnz)."""
    from septum._pbx import CODEC_DEFLATE, PbxError, _validate_counts_table

    bad_table = {
        "start": [0, 10],
        "offset": [0],
        "size": [64],
        "raw": [256],
        "values": [10**12],  # would attempt a 20 TB allocation if unchecked!
        "crc": [0],
        "index_width": 2,
        "codec": CODEC_DEFLATE,
    }
    with pytest.raises(PbxError, match="minimum shard wire size"):
        _validate_counts_table(bad_table, 10, "cell")


def test_pbx_duplicate_gene_ids_raises_pbx_error(tmp_path: Path):
    """Duplicate gene/id entries in a PBX file must raise PbxError rather than silently overwriting."""
    import json, struct, zlib
    from septum._pbx import CODEC_DEFLATE, HEADER, HEADER_LENGTH, PbxError, PbxReader

    p = _make_clustered_spatial_pbx(tmp_path / "dup_gid.pbx")
    with PbxReader(p) as r0:
        directory = json.loads(json.dumps(r0.directory))
        n_g = int(r0.n_genes)
    data = bytearray(p.read_bytes())
    h = list(struct.unpack_from(HEADER.format, data, 0))
    dup_ids = ["ENSG_DUP", "ENSG_DUP"] + [f"ENSG_{i}" for i in range(2, n_g)]
    raw_ids = "\n".join(dup_ids).encode("utf-8")
    co = zlib.compressobj(level=6, wbits=-15)
    packed_ids = co.compress(raw_ids) + co.flush()
    blk_off = len(data)
    data.extend(packed_ids)
    directory["blocks"] = [b for b in directory["blocks"] if b["name"] != "gene/id"] + [{
        "name": "gene/id",
        "offset": blk_off - int(h[10]),
        "size": len(packed_ids),
        "raw": len(raw_ids),
        "crc": zlib.crc32(packed_ids) & 0xFFFFFFFF,
        "codec": CODEC_DEFLATE,
        "arrays": [{"name": "id", "dtype": "utf8", "shape": [n_g], "at": 0, "bytes": len(raw_ids)}],
    }]
    new_dir_raw = json.dumps(directory).encode("utf-8")
    co2 = zlib.compressobj(level=6, wbits=-15)
    new_dir_packed = co2.compress(new_dir_raw) + co2.flush()
    new_dir_off = len(data)
    data.extend(new_dir_packed)
    h[6], h[7], h[8], h[9] = new_dir_off, len(new_dir_packed), len(new_dir_raw), zlib.crc32(new_dir_packed) & 0xFFFFFFFF
    body = struct.pack(HEADER.format, *h)[: HEADER_LENGTH - 4]
    h[13] = zlib.crc32(body) & 0xFFFFFFFF
    data[:HEADER_LENGTH] = struct.pack(HEADER.format, *h)
    out_p = tmp_path / "dup_gid_bad.pbx"
    out_p.write_bytes(bytes(data))
    with PbxReader(out_p) as r:
        with pytest.raises(PbxError, match="duplicate gene/id"):
            r.gene_ids()
    # When gene/name is absent, gene_names() & load_pbx() must still delegate to gene_ids() and reject duplicates!
    directory["blocks"] = [b for b in directory["blocks"] if b["name"] != "gene/name"]
    raw_dir3 = json.dumps(directory).encode("utf-8")
    co3 = zlib.compressobj(level=6, wbits=-15)
    packed_dir3 = co3.compress(raw_dir3) + co3.flush()
    data3 = bytearray(bytes(data))
    dir3_off = len(data3)
    data3.extend(packed_dir3)
    h3 = list(h)
    h3[6], h3[7], h3[8], h3[9] = dir3_off, len(packed_dir3), len(raw_dir3), zlib.crc32(packed_dir3) & 0xFFFFFFFF
    h3[13] = zlib.crc32(struct.pack(HEADER.format, *h3)[: HEADER_LENGTH - 4]) & 0xFFFFFFFF
    data3[:HEADER_LENGTH] = struct.pack(HEADER.format, *h3)
    out_noname = tmp_path / "dup_gid_noname.pbx"
    out_noname.write_bytes(bytes(data3))
    with PbxReader(out_noname) as r2:
        with pytest.raises(PbxError, match="duplicate gene/id"):
            r2.gene_names()
    with pytest.raises(PbxError, match="duplicate gene/id"):
        load_pbx(out_noname)


def test_readonly_0555_installed_package_dir_runs_cleanly(tmp_path: Path):
    """Importing and running segment() + segment_stream() from a 0555 read-only site-packages tree must succeed."""
    import os, shutil, subprocess, sys
    import septum

    src_pkg = Path(septum.__file__).resolve().parent
    ro_site = tmp_path / "ro_site"
    ro_pkg = ro_site / "septum"
    shutil.copytree(src_pkg, ro_pkg, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    # Lock all files 0444 and all directories 0555!
    for root, dirs, files in os.walk(ro_site, topdown=False):
        for fn in files:
            os.chmod(Path(root) / fn, 0o444)
        for dn in dirs:
            os.chmod(Path(root) / dn, 0o555)
    os.chmod(ro_site, 0o555)
    try:
        code = (
            "import sys, tempfile, numpy as np\n"
            f"sys.path.insert(0, {str(ro_site)!r})\n"
            "import septum\n"
            f"assert str(septum.__file__).startswith({str(ro_pkg)!r}), septum.__file__\n"
            "rng = np.random.default_rng(7)\n"
            "x = rng.uniform(0, 60, 400); y = rng.uniform(0, 60, 400); g = rng.integers(0, 10, 400, dtype=np.int32)\n"
            "r1 = septum.segment(x, y, g, n_threads=1)\n"
            "assert r1.n_cells == 0\n"
            "with tempfile.TemporaryDirectory() as td:\n"
            "    from pathlib import Path\n"
            "    td = Path(td); (td/'in').mkdir()\n"
            "    def col(n, a):\n"
            "        p = td/'in'/f'{n}.bin'; np.ascontiguousarray(a).tofile(p); return septum.Column(p, a.dtype)\n"
            "    r2 = septum.segment_stream(col('x', x), col('y', y), col('g', g), output=td/'o', scratch=td/'s', n_threads=1)\n"
            "    assert r2.n_cells == 0\n"
        )
        env = dict(os.environ)
        env.pop("PYTHONPATH", None)
        p = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)
        assert p.returncode == 0, f"RC={p.returncode}\nSTDOUT:{p.stdout}\nSTDERR:{p.stderr}"
    finally:
        for root, dirs, files in os.walk(ro_site, topdown=True):
            os.chmod(root, 0o755)
            for fn in files:
                os.chmod(Path(root) / fn, 0o644)


def test_pbx_embedding_only_cell_xy_without_spatial_raises_pbx_error(tmp_path: Path):
    """Dissociated scRNA-seq .pbx files with only embedding cell/xy (no cell/spatial) must be rejected."""
    import json, struct, zlib
    import septum
    from septum._pbx import HEADER, HEADER_LENGTH, PbxError, PbxReader, iter_pbx_chunks
    from septum.cli import main as cli_main
    from septum.io import load_pbx

    p = _make_clustered_spatial_pbx(tmp_path / "src_spatial.pbx", dim=2)
    with PbxReader(p) as r0:
        directory = json.loads(json.dumps(r0.directory))
    for blk in directory["blocks"]:
        if blk["name"] == "cell/spatial":
            blk["name"] = "cell/xy"
            blk["arrays"][0]["name"] = "xy"
    directory["meta"] = {"modality": "rna"}
    data = bytearray(p.read_bytes())
    h = list(struct.unpack_from(HEADER.format, data, 0))
    new_dir_raw = json.dumps(directory).encode("utf-8")
    co = zlib.compressobj(level=6, wbits=-15)
    new_dir_packed = co.compress(new_dir_raw) + co.flush()
    new_dir_off = len(data)
    data.extend(new_dir_packed)
    h[6], h[7], h[8], h[9] = new_dir_off, len(new_dir_packed), len(new_dir_raw), zlib.crc32(new_dir_packed) & 0xFFFFFFFF
    body = struct.pack(HEADER.format, *h)[: HEADER_LENGTH - 4]
    h[13] = zlib.crc32(body) & 0xFFFFFFFF
    data[:HEADER_LENGTH] = struct.pack(HEADER.format, *h)
    pbx_path = tmp_path / "dissociated_umap_only.pbx"
    pbx_path.write_bytes(bytes(data))

    with pytest.raises(PbxError, match="cell/spatial"):
        next(iter_pbx_chunks(pbx_path))
    with pytest.raises(PbxError, match="cell/spatial"):
        load_pbx(pbx_path)
    with pytest.raises(PbxError, match="cell/spatial"):
        septum.load_transcripts(pbx_path)
    with pytest.raises(PbxError, match="cell/spatial"):
        septum.segment_stream(pbx_path, tmp_path / "st_out", n_threads=1)
    assert cli_main([str(pbx_path), "-o", str(tmp_path / "cli_out"), "-t", "1"]) == 2
    assert cli_main([str(pbx_path), "-o", str(tmp_path / "cli_st_out"), "--stream", "-t", "1"]) == 2
