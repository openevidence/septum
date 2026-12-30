"""Regression tests for 1-byte-unaligned NumPy views across all C++20 FFI entry points (T-451)."""
from __future__ import annotations

import warnings

import numpy as np
import pytest

import septum


def _unalign(arr: np.ndarray, pad: int = 1) -> np.ndarray:
    """Return a C-contiguous view shifted by `pad` bytes so its pointer is misaligned for dtype.alignment."""
    src = np.ascontiguousarray(arr)
    raw = np.empty(src.nbytes + pad, dtype=np.uint8)
    raw[pad:] = src.view(np.uint8).ravel()
    view = raw[pad:].view(src.dtype).reshape(src.shape)
    assert view.flags["C_CONTIGUOUS"]
    if src.dtype.alignment > 1:
        assert not view.flags["ALIGNED"]
        assert (view.ctypes.data % src.dtype.alignment) != 0
    return view


def _make_aligned_tissue():
    rng = np.random.default_rng(2027)
    xs, ys, zs, gs, prs, ws = [], [], [], [], [], []
    cid = 0
    for ix in range(4):
        for iy in range(4):
            cid += 1
            cx, cy = 20.0 + ix * 22.0, 20.0 + iy * 22.0
            a = rng.uniform(0.0, 2.0 * np.pi, 35)
            r = 2.5 * np.sqrt(rng.random(35))
            xs.append(cx + r * np.cos(a))
            ys.append(cy + r * np.sin(a))
            zs.append(rng.uniform(0.0, 4.0, 35))
            gs.append(rng.integers(0, 12, 35, dtype=np.int32))
            prs.append(np.full(35, cid, dtype=np.int64))
            ws.append(rng.uniform(1.0, 3.0, 35))
            a2 = rng.uniform(0.0, 2.0 * np.pi, 65)
            r2 = np.sqrt(rng.uniform(9.0, 49.0, 65))
            xs.append(cx + r2 * np.cos(a2))
            ys.append(cy + r2 * np.sin(a2))
            zs.append(rng.uniform(0.0, 4.0, 65))
            gs.append(rng.integers(12, 24, 65, dtype=np.int32))
            prs.append(np.zeros(65, dtype=np.int64))
            ws.append(rng.uniform(1.0, 3.0, 65))
    return (
        np.concatenate(xs).astype(np.float64),
        np.concatenate(ys).astype(np.float64),
        np.concatenate(zs).astype(np.float64),
        np.concatenate(gs).astype(np.int32),
        np.concatenate(prs).astype(np.int64),
        np.concatenate(ws).astype(np.float64),
    )


def test_segment_unaligned_1byte_views_match_aligned_bit_exact():
    """segment() must handle 1-byte-unaligned float64/int32/int64 views identically to aligned arrays (SF, guided, weighted, 3D)."""
    x, y, z, g, pr, w = _make_aligned_tissue()
    xu, yu, zu, gu, pru, wu = (_unalign(a) for a in (x, y, z, g, pr, w))

    r_sf = septum.segment(x, y, g, n_threads=2)
    r_sf_u = septum.segment(xu, yu, gu, n_threads=2)
    assert np.array_equal(r_sf.cell_id, r_sf_u.cell_id)
    assert np.array_equal(r_sf.posterior, r_sf_u.posterior)

    with warnings.catch_warnings(record=True) as warn_a:
        warnings.simplefilter("always")
        r_pr = septum.segment(x, y, g, z=z, prior_cell_id=pr, weights=w, n_threads=2)
    with warnings.catch_warnings(record=True) as warn_u:
        warnings.simplefilter("always")
        r_pr_u = septum.segment(xu, yu, gu, z=zu, prior_cell_id=pru, weights=wu, n_threads=2)
    assert len(warn_a) == len(warn_u)
    assert np.array_equal(r_pr.cell_id, r_pr_u.cell_id)
    assert np.array_equal(r_pr.posterior, r_pr_u.posterior)


def test_stain_unaligned_1byte_views_match_aligned_bit_exact():
    import pytest
    pytest.importorskip('scipy')
    """locate_stain() and relabel_stain() must handle 1-byte-unaligned float64/int32/int64 views identically to aligned arrays."""
    x, y, _z, g, pr, _w = _make_aligned_tissue()
    xu, yu, gu, pru = (_unalign(a) for a in (x, y, g, pr))

    u_al, f_al = septum.locate_stain(x, y, g, pr, n_threads=2)
    u_un, f_un = septum.locate_stain(xu, yu, gu, pru, n_threads=2)
    assert np.array_equal(u_al, u_un)
    assert f_al["verdict"] == f_un["verdict"]

    disp = np.column_stack([np.full(x.size, 0.5, dtype=np.float64), np.full(x.size, -0.5, dtype=np.float64)])
    disp_u = _unalign(disp)
    lab_al = septum.relabel_stain(x, y, pr, disp, radius=2.0, n_threads=2)
    lab_un = septum.relabel_stain(xu, yu, pru, disp_u, radius=2.0, n_threads=2)
    assert np.array_equal(lab_al, lab_un)


def test_segment_stream_from_unaligned_npz_and_columns(tmp_path):
    """segment_stream() must produce bit-identical results from unaligned-origin NPZ/Column inputs."""
    x, y, _z, g, pr, _w = _make_aligned_tissue()
    xu, yu, gu, pru = (_unalign(a) for a in (x, y, g, pr))
    npz_p = tmp_path / "unaligned.npz"
    np.savez(npz_p, x=xu, y=yu, gene_id=gu, prior_cell_id=pru)

    rm = septum.segment(x, y, g, prior_cell_id=pr, n_threads=2)
    rs = septum.segment_stream(npz_p, tmp_path / "out", scratch=tmp_path / "scr", n_threads=2)
    assert np.array_equal(rm.cell_id, rs.cell_id)
    assert np.array_equal(rm.posterior, rs.posterior)
