"""Bit-exact parity tests for disk-backed septum.segment_stream() against in-memory septum.segment()."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest

import septum


def _make_tissue(seed: int = 1, nx: int = 6, ny: int = 6, nz: int = 1,
                 n_genes: int = 24, tx_per: int = 80, drop_half: bool = False):
    rng = np.random.default_rng(seed)
    xs, ys, zs, gs, prs = [], [], [], [], []
    cid = 1
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                cx, cy, cz = ix * 14.0 + 10.0, iy * 14.0 + 10.0, iz * 10.0 + 5.0
                ctype = (ix + iy) % 2
                probs = np.full(n_genes, 0.2)
                probs[ctype * (n_genes // 2):(ctype + 1) * (n_genes // 2)] = 3.0
                probs /= probs.sum()
                p_nuc = probs.copy(); p_nuc[:4] *= 6.0; p_nuc /= p_nuc.sum()
                p_cyt = probs.copy(); p_cyt[:4] *= 0.2; p_cyt /= p_cyt.sum()
                n_nuc = tx_per // 3
                n_cyt = tx_per - n_nuc
                xs.append(np.concatenate([rng.normal(cx, 1.2, n_nuc), rng.normal(cx, 3.2, n_cyt)]))
                ys.append(np.concatenate([rng.normal(cy, 1.2, n_nuc), rng.normal(cy, 3.2, n_cyt)]))
                zs.append(np.concatenate([rng.normal(cz, 0.8, n_nuc), rng.normal(cz, 1.4, n_cyt)]))
                gs.append(np.concatenate([rng.choice(n_genes, n_nuc, p=p_nuc), rng.choice(n_genes, n_cyt, p=p_cyt)]).astype(np.int32))
                pr = np.zeros(tx_per, dtype=np.int64)
                if not (drop_half and ctype == 1):
                    pr[:n_nuc] = cid
                prs.append(pr)
                cid += 1
    nbg = 400 * nz
    xs.append(rng.uniform(0, nx * 14.0 + 10.0, nbg))
    ys.append(rng.uniform(0, ny * 14.0 + 10.0, nbg))
    zs.append(rng.uniform(0, nz * 10.0 + 5.0, nbg))
    gs.append(rng.integers(0, n_genes, nbg, dtype=np.int32))
    prs.append(np.zeros(nbg, dtype=np.int64))
    return (
        np.concatenate(xs).astype(np.float64),
        np.concatenate(ys).astype(np.float64),
        np.concatenate(zs).astype(np.float64),
        np.concatenate(gs).astype(np.int32),
        np.concatenate(prs).astype(np.int64),
    )


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
@pytest.mark.parametrize("mode", ["2d_sf", "2d_prior_full", "2d_prior_unstained", "3d_sf", "3d_prior_full"])
def test_segment_stream_bit_exact_parity(tmp_path: Path, mode: str):
    if mode.startswith("3d"):
        x, y, z, g, pr = _make_tissue(seed=3, nx=5, ny=5, nz=8, tx_per=60, drop_half=False)
    else:
        x, y, z, g, pr = _make_tissue(seed=2 if "unstained" in mode else 1, nx=6, ny=6, nz=1, tx_per=80, drop_half=("unstained" in mode))
        z = None
    if mode.endswith("_sf"):
        pr = None

    ref = septum.segment(x, y, g, z=z, prior_cell_id=pr, n_threads=4)
    x.tofile(tmp_path / "x.f64")
    y.tofile(tmp_path / "y.f64")
    g.tofile(tmp_path / "g.i32")
    zc = septum.Column(tmp_path / "z.f64", np.float64) if z is not None else None
    pc = septum.Column(tmp_path / "p.i64", np.int64) if pr is not None else None
    if z is not None: z.tofile(tmp_path / "z.f64")
    if pr is not None: pr.tofile(tmp_path / "p.i64")

    st = septum.segment_stream(
        septum.Column(tmp_path / "x.f64", np.float64),
        septum.Column(tmp_path / "y.f64", np.float64),
        septum.Column(tmp_path / "g.i32", np.int32),
        z=zc,
        prior_cell_id=pc,
        output=tmp_path / f"out_{mode}",
        n_threads=4,
    )
    assert np.array_equal(ref.cell_id, st.cell_id), f"{mode}: cell_id diffs = {int(np.count_nonzero(ref.cell_id != st.cell_id))}"
    assert float(np.max(np.abs(ref.posterior - st.posterior))) == 0.0
    if mode == "2d_prior_unstained":
        assert st.diagnostics.get("cells_without_nucleus", 0) >= 1
        assert st.diagnostics.get("cells_without_nucleus", 0) == ref.diagnostics.get("cells_without_nucleus", 0)


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
def test_segment_stream_file_npz_and_unused_gene_invariance(tmp_path: Path):
    x, y, _, g, pr = _make_tissue(seed=1, nx=6, ny=6, nz=1, tx_per=80, drop_half=False)
    ref = septum.segment(x, y, g, prior_cell_id=pr, n_threads=4)
    np.savez(tmp_path / "slide.npz", x=x, y=y, gene_id=(g + 2000).astype(np.int32), prior_cell_id=pr)
    st = septum.segment_stream(tmp_path / "slide.npz", tmp_path / "out_npz", n_threads=4)
    assert np.array_equal(ref.cell_id, st.cell_id)
    assert float(np.max(np.abs(ref.posterior - st.posterior))) == 0.0
    # Other tests exercise the SciPy reference backend in this process.
    clean = """
import sys
import septum
septum.segment_stream(sys.argv[1], sys.argv[2], n_threads=4)
assert "scipy" not in sys.modules
"""
    subprocess.run([sys.executable, "-c", clean, tmp_path / "slide.npz", tmp_path / "fresh"], check=True)


def test_stream_pbx_provenance_and_cli(tmp_path, monkeypatch):
    """Verify chunked .pbx streaming parity, exact Merkle provenance match, and CLI --stream."""
    import csv
    import json
    from septum.cli import main as cli_main
    from test_pbx_ingest import _make_clustered_spatial_pbx

    pbx_path = _make_clustered_spatial_pbx(tmp_path / "mini_spatial.pbx", dim=2)

    loaded = septum.load_transcripts(pbx_path)
    ref = septum.segment(
        loaded["x"], loaded["y"], loaded["gene_id"],
        z=loaded["z"], weights=loaded["weights"], n_threads=2,
    )
    st = septum.segment_stream(pbx_path, tmp_path / "st_pbx", n_threads=2)
    assert np.array_equal(np.asarray(st.cell_id), ref.cell_id)
    assert float(np.max(np.abs(np.asarray(st.posterior) - ref.posterior))) == 0.0

    ref_prov = ref.provenance(loaded["x"], loaded["y"], loaded["gene_id"], z=loaded["z"], weights=loaded["weights"], prior_cell_id=loaded["prior_cell_id"])
    st_prov = st.diagnostics["provenance"]
    assert st_prov["schema"] == "septum_provenance/v1"
    assert st_prov["output_sha256"] == ref_prov["output_sha256"]
    assert st_prov["n_cells"] == ref_prov["n_cells"]
    assert st_prov["n_molecules"] == ref_prov["n_molecules"]
    # Also verify exact input_sha256 and merkle_sha256 when all genes are active
    assert st_prov["input_sha256"] == ref_prov["input_sha256"]
    assert st_prov["merkle_sha256"] == ref_prov["merkle_sha256"]

    cli_out = tmp_path / "cli_stream_out"
    scratch = tmp_path / "cli_scratch"
    scratch.mkdir()
    rc = cli_main([str(pbx_path), "-o", str(cli_out), "--stream", "--scratch-dir", str(scratch), "-t", "2"])
    assert rc == 0
    summary = json.loads((cli_out / "summary.json").read_text())
    assert summary["mode"] == "stream"
    assert summary["n_cells"] == ref.n_cells
    assert summary["provenance"]["merkle_sha256"] == st_prov["merkle_sha256"]
    assert summary["assignments_file"] in ("assignments.parquet", "assignments.csv")
    assert (cli_out / summary["assignments_file"]).is_file()

    # Verify zero-optional-deps CLI --stream works without pyarrow via atomic CSV fallback!
    import importlib.util, sys as _sys
    if importlib.util.find_spec("pyarrow") is not None:
        assert summary["assignments_file"] == "assignments.parquet"
    else:
        assert summary["assignments_file"] == "assignments.csv"
    monkeypatch.setitem(_sys.modules, "pyarrow", None)
    monkeypatch.setitem(_sys.modules, "pyarrow.parquet", None)
    cli_csv = tmp_path / "cli_stream_csv"
    rc_csv = cli_main([str(pbx_path), "-o", str(cli_csv), "--stream", "--scratch-dir", str(scratch), "-t", "2"])
    assert rc_csv == 0
    s_csv = json.loads((cli_csv / "summary.json").read_text())
    assert s_csv["assignments_file"] == "assignments.csv"
    with (cli_csv / "assignments.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert list(rows[0]) == ["row_index", "x", "y", "gene", "cell_id", "posterior", "is_noise"]      # as in memory (0.28.1)
    assert len(rows) == ref.n_transcripts
    got_cid = np.array([int(r["cell_id"]) for r in rows], dtype=np.int64)
    got_post = np.array([float(r["posterior"]) for r in rows], dtype=np.float64)
    assert np.array_equal(got_cid, ref.cell_id)
    assert np.allclose(got_post, ref.posterior, atol=1e-12, rtol=0.0)


def test_stream_guided_provenance_and_counted_nuclei_parity(tmp_path):
    """Guided provenance reports prior_guided + distinct input digest, and counted/binned streaming matches segment() bit-exact."""
    rng = np.random.default_rng(31)
    x, y, _, g, pr = _make_tissue(seed=31, nx=4, ny=4, nz=1, tx_per=55, drop_half=False)
    wt = rng.integers(1, 5, x.size).astype(np.float64)
    # Inject a faint off-home bleed record (< median weight) to test exact v0.25.1 rule!
    wt[0] = 0.05
    pr[0] = int(pr[pr > 0][-1])

    ref_sf = septum.segment(x, y, g, weights=wt, n_threads=4)
    ref_pr = septum.segment(x, y, g, prior_cell_id=pr, weights=wt, n_threads=4)
    p_sf = ref_sf.provenance(x, y, g, weights=wt)
    p_pr = ref_pr.provenance(x, y, g, weights=wt, prior_cell_id=pr)
    assert p_sf["mode"] == "stain_free"
    assert p_pr["mode"] == "prior_guided"
    assert ref_pr.diagnostics["has_prior"] is True and ref_pr.diagnostics["n_prior"] > 0
    assert p_pr["input_sha256"] != p_sf["input_sha256"]

    in_dir = tmp_path / "in_w"; in_dir.mkdir()
    x.astype(np.float64).tofile(in_dir / "x"); y.astype(np.float64).tofile(in_dir / "y")
    g.astype(np.int32).tofile(in_dir / "g"); pr.astype(np.int64).tofile(in_dir / "p")
    wt.astype(np.float64).tofile(in_dir / "w")
    st_pr = septum.segment_stream(
        septum.Column(in_dir / "x", np.float64),
        septum.Column(in_dir / "y", np.float64),
        septum.Column(in_dir / "g", np.int32),
        prior_cell_id=septum.Column(in_dir / "p", np.int64),
        weights=septum.Column(in_dir / "w", np.float64),
        output=tmp_path / "out_w",
        scratch=tmp_path / "scr_w",
        n_threads=4,
    )
    assert np.array_equal(np.asarray(st_pr.cell_id), ref_pr.cell_id)
    assert np.array_equal(np.asarray(st_pr.posterior), ref_pr.posterior)
    st_prov = st_pr.diagnostics["provenance"]
    assert st_prov["mode"] == "prior_guided"
    assert st_prov["input_sha256"] == p_pr["input_sha256"]
    assert st_prov["output_sha256"] == p_pr["output_sha256"]
    assert st_prov["merkle_sha256"] == p_pr["merkle_sha256"]


def _make_xenium_parquet(path, *, binary_cols=True, include_cell_id=True):
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    rng = np.random.default_rng(2026)
    xs, ys, genes, cids, ovs = [], [], [], [], []
    n_cells = 25
    for c in range(n_cells):
        cx = 20.0 + (c % 5) * 24.0
        cy = 20.0 + (c // 5) * 24.0
        g_nuc = rng.integers(0, 12, size=25)
        g_cyto = rng.integers(12, 24, size=75)
        r_nuc = np.sqrt(rng.uniform(0.0, 1.0, 25)) * 3.0
        th_nuc = rng.uniform(0.0, 2.0 * np.pi, 25)
        r_cyto = 3.5 + np.sqrt(rng.uniform(0.0, 1.0, 75)) * 4.5
        th_cyto = rng.uniform(0.0, 2.0 * np.pi, 75)
        xs.extend([cx + r_nuc * np.cos(th_nuc), cx + r_cyto * np.cos(th_cyto)])
        ys.extend([cy + r_nuc * np.sin(th_nuc), cy + r_cyto * np.sin(th_cyto)])
        genes.extend([[f"G{int(g)}" for g in g_nuc], [f"G{int(g)}" for g in g_cyto]])
        cid_s = f"cell_{c + 1:04d}"
        cids.extend([[cid_s] * 25, [cid_s] * 75])
        ovs.extend([np.ones(25, dtype=np.int8), np.zeros(75, dtype=np.int8)])
    # Ambient UNASSIGNED transcripts
    xs.append(rng.uniform(0.0, 140.0, 300))
    ys.append(rng.uniform(0.0, 140.0, 300))
    genes.append([f"G{int(g)}" for g in rng.integers(0, 24, size=300)])
    cids.append(["UNASSIGNED"] * 300)
    ovs.append(np.zeros(300, dtype=np.int8))

    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    g_all = [g for sub in genes for g in sub]
    c_all = [c for sub in cids for c in sub]
    o_all = np.concatenate(ovs)
    cols = {
        "x_location": pa.array(x_all, type=pa.float64()),
        "y_location": pa.array(y_all, type=pa.float64()),
        "feature_name": pa.array([s.encode("utf-8") for s in g_all], type=pa.binary()) if binary_cols else pa.array(g_all, type=pa.string()),
        "overlaps_nucleus": pa.array(o_all, type=pa.int8()),
    }
    if include_cell_id:
        cols["cell_id"] = pa.array([s.encode("utf-8") for s in c_all], type=pa.binary()) if binary_cols else pa.array(c_all, type=pa.string())
    pq.write_table(pa.table(cols), path)


@pytest.mark.parametrize("binary_cols", [True, False])
def test_stream_xenium_parquet_overlaps_nucleus_parity(tmp_path, binary_cols):
    """Standard 10x Xenium Parquet (binary or string) must mask cell_id by overlaps_nucleus identically to load_transcripts + segment."""
    pytest.importorskip("pandas")
    pq_path = tmp_path / f"xenium_{'bin' if binary_cols else 'str'}.parquet"
    _make_xenium_parquet(pq_path, binary_cols=binary_cols, include_cell_id=True)
    tx = septum.load_transcripts(pq_path)
    rm = septum.segment(tx["x"], tx["y"], tx["gene_id"], prior_cell_id=tx["prior_cell_id"], n_threads=2)
    rs = septum.segment_stream(pq_path, tmp_path / f"out_{'bin' if binary_cols else 'str'}", n_threads=2)
    assert rs.n_cells == rm.n_cells == 25
    assert np.array_equal(rs.cell_id, rm.cell_id)
    assert np.array_equal(rs.posterior, rm.posterior)
    # Cytoplasmic transcripts must never be forced to posterior 1.0 as fixed nuclear priors
    cyto_mask = (tx["prior_cell_id"] == 0)
    assert int(np.sum(rs.posterior[cyto_mask] == 1.0)) == int(np.sum(rm.posterior[cyto_mask] == 1.0))


def test_stream_parquet_bare_overlaps_nucleus_is_stain_free(tmp_path):
    """A Parquet with overlaps_nucleus but no cell_id must stay stain-free, never using binary 0/1 as cell ID 1."""
    pytest.importorskip("pandas")
    pq_path = tmp_path / "xenium_no_cid.parquet"
    _make_xenium_parquet(pq_path, binary_cols=False, include_cell_id=False)
    tx = septum.load_transcripts(pq_path)
    assert tx["prior_cell_id"] is None
    rm = septum.segment(tx["x"], tx["y"], tx["gene_id"], n_threads=2)
    rs = septum.segment_stream(pq_path, tmp_path / "out_no_cid", n_threads=2)
    assert rs.n_cells == rm.n_cells > 1
    assert np.array_equal(rs.cell_id, rm.cell_id)
    assert np.array_equal(rs.posterior, rm.posterior)


def test_cli_stream_forwards_column_overrides_and_rejects_unsupported_flags(tmp_path):
    """CLI --stream forwards custom column names and fails clearly on --anndata / --polygons / --backend reference."""
    pa = pytest.importorskip("pyarrow")
    pq = pytest.importorskip("pyarrow.parquet")
    from septum.cli import main as cli_main

    pq_path = tmp_path / "custom.parquet"
    rng = np.random.default_rng(7)
    n = 600
    pq.write_table(
        pa.table({
            "px": pa.array(rng.uniform(0, 60, n), type=pa.float64()),
            "py": pa.array(rng.uniform(0, 60, n), type=pa.float64()),
            "gname": pa.array([f"G{i % 10}" for i in range(n)], type=pa.string()),
        }),
        pq_path,
    )
    assert cli_main([str(pq_path), "-o", str(tmp_path / "ok"), "--stream", "--x-col", "px", "--y-col", "py", "--gene-col", "gname"]) == 0
    assert cli_main([str(pq_path), "-o", str(tmp_path / "bad_ad"), "--stream", "--x-col", "px", "--y-col", "py", "--gene-col", "gname", "--anndata"]) == 2
    assert cli_main([str(pq_path), "-o", str(tmp_path / "bad_pg"), "--stream", "--x-col", "px", "--y-col", "py", "--gene-col", "gname", "--polygons"]) == 2
    assert cli_main([str(pq_path), "-o", str(tmp_path / "bad_bk"), "--stream", "--x-col", "px", "--y-col", "py", "--gene-col", "gname", "--backend", "reference"]) == 2


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="POSIX pread/pwrite required")
def test_genes_that_occur_beside_the_small_cells_only(tmp_path):
    """Small cells, and large ones apart from them where the rarest genes do not occur: two populations, each with its own genes."""
    rng = np.random.default_rng(0)
    parts = []
    for side, pitch, radius, per, off in ((18, 8.0, 3.2, 120, 0.0), (9, 34.0, 13.0, 900, 260.0)):
        a, b = np.meshgrid(np.arange(side), np.arange(side))
        centre = np.c_[a.ravel(), b.ravel()] * pitch + rng.normal(0.0, 0.08 * pitch, (side * side, 2))
        cell = np.repeat(np.arange(side * side), per)
        d, t = radius * np.sqrt(rng.random(cell.size)), rng.uniform(0.0, 2.0 * np.pi, cell.size)
        nuclear = np.where(d < 0.45 * radius, rng.integers(0, 20, cell.size), rng.integers(20, 40, cell.size))
        gene = np.where(rng.random(cell.size) < 0.75, nuclear, rng.integers(0, 40, cell.size))
        parts.append((centre[cell, 0] + d * np.cos(t) + off, centre[cell, 1] + d * np.sin(t), gene))
    x, y, gene = (np.concatenate([p[i] for p in parts]) for i in range(3))
    gene = gene.astype(np.int32)
    gene[rng.choice(np.nonzero(x < 150.0)[0], 6, replace=False)] = np.arange(40, 46)
    mem = septum.segment(x, y, gene, n_threads=2)
    assert len(mem.diagnostics["populations"]) == 2 and mem.diagnostics["phases"]["spread"] > 0.0
    columns = []
    for name, values in (("x", x), ("y", y), ("gene", gene)):
        values.tofile(tmp_path / name)
        columns.append(septum.Column(tmp_path / name, values.dtype))
    disk = septum.segment_stream(*columns, output=tmp_path / "out", n_threads=2)
    np.testing.assert_array_equal(mem.cell_id, disk.cell_id)
    np.testing.assert_array_equal(mem.posterior, disk.posterior)