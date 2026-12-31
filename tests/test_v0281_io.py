"""What the program reads and writes, with and without the optional packages."""
from __future__ import annotations

import csv
import gzip
import json
import subprocess
import sys

import numpy as np
import pytest

import septum
from septum import cli, io


def table(folder, name="tx.csv", cells=36, tab=",", ids="cell_{}", extra=()):
    """Thirty-six cells with a nucleus each, control probes and molecules of low quality among them."""
    rng = np.random.default_rng(3)
    cell = np.repeat(np.arange(cells), 90)
    dx, dy = rng.normal(0.0, 3.0, (2, cell.size))
    x, y = 18.0 * (cell % 6) + dx, 18.0 * (cell // 6) + dy
    gene = [f"G{v}" for v in cell % 4 * 8 + rng.integers(0, 12, cell.size)]
    for k in range(0, cell.size, 50):
        gene[k] = "NegControlProbe_00001"
    quality = np.where(np.arange(cell.size) % 41 == 0, 5.0, 40.0)
    rows = [list(v) for v in zip(range(10 ** 9, 10 ** 9 + cell.size), x.tolist(), y.tolist(), gene, (ids.format(c + 1) for c in cell), (np.hypot(dx, dy) < 2.5).astype(int), quality)]
    path = folder / name
    opener = gzip.open if name.endswith(".gz") else open
    with opener(path, "wt", newline="") as f:
        f.writelines(extra)
        w = csv.writer(f, delimiter=tab)
        w.writerow(["transcript_id", "x_location", "y_location", "feature_name", "cell_id", "overlaps_nucleus", "qv"])
        w.writerows(rows)
    return path


@pytest.fixture
def bare(monkeypatch):
    """As if neither pandas nor pyarrow were installed."""
    for name in ("pandas", "pyarrow", "pyarrow.parquet"):
        monkeypatch.setitem(sys.modules, name, None)


def rows_of(folder):
    with (folder / "assignments.csv").open(newline="") as f:
        return list(csv.DictReader(f))


@pytest.mark.parametrize("name, tab, extra", [("a.csv", ",", ()), ("a.csv.gz", ",", ()), ("a.tsv", "\t", ()), ("a.gem.gz", "\t", ("#FileFormat=GEM\n", "#Offset=0\n"))])
def test_text_without_pandas(tmp_path, bare, name, tab, extra):
    path = table(tmp_path, name, tab=tab, extra=extra)
    assert cli.main([str(path), "-o", str(tmp_path / "mem"), "-t", "2"]) == 0
    assert cli.main([str(path), "-o", str(tmp_path / "disk"), "-t", "2", "--stream"]) == 0
    a, b = rows_of(tmp_path / "mem"), rows_of(tmp_path / "disk")
    assert a == b and list(a[0]) == ["row_index", "transcript_id", "x", "y", "gene", "cell_id", "posterior", "is_noise"]
    assert json.loads((tmp_path / "mem" / "summary.json").read_text())["n_cells"] >= 30


def test_plain_reader_equals_pandas(tmp_path, monkeypatch):
    pytest.importorskip("pandas")
    paths = [table(tmp_path, "a.csv"), table(tmp_path, "b.csv", ids="{}")]
    odd = tmp_path / "odd.csv"
    odd.write_text('x,y,z,gene,prior_cell_id,count\n1,2,0,"A,1",3,1\n2.5,3,1,7,,2\n4,1e1,2,B,0,1\n5,6,3,"C ""q""",12,3\n')
    numbers = tmp_path / "numbers.csv"
    numbers.write_text("x,y,gene,nucleus_id\n1,2,007,1.0\n2,3,8,\n3,4,9,-1\n")
    told = [septum.load_transcripts(p) for p in (*paths, odd, numbers)]
    monkeypatch.setitem(sys.modules, "pandas", None)
    for p, a in zip((*paths, odd, numbers), told):
        b = septum.load_transcripts(p)
        assert set(a) == set(b)
        for k, v in a.items():
            if isinstance(v, np.ndarray):
                assert np.array_equal(v, b[k]) and (k == "transcript_id" or v.dtype == b[k].dtype), (p.name, k)
            else:
                assert v == b[k], (p.name, k)


@pytest.mark.parametrize("text", ["", "x,y,gene\n1,2\n", "x,y,gene\n1,two,A\n", "x,y,gene\n1,nan,A\n", "x,y,gene\n1,2,\n", "x,y\n1,2\n", "x,y,gene,prior_cell_id\n1,2,A,true\n", "x,y,gene,prior_cell_id\n1,2,A,1.5\n"])
def test_broken_text_is_refused(tmp_path, bare, text, capsys):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    assert cli.main([str(path), "-o", str(tmp_path / "out")]) == 2
    assert capsys.readouterr().err.startswith("error:")


def test_parquet_without_pyarrow_says_what_to_install(tmp_path, bare, capsys):
    path = tmp_path / "tx.parquet"
    path.write_bytes(b"PAR1")
    for how in ([], ["--stream"]):
        assert cli.main([str(path), "-o", str(tmp_path / ("out" + "".join(how))), *how]) == 2
        assert 'pip install "septum[io]"' in capsys.readouterr().err


def test_cells_named_by_text_are_the_same_in_memory_and_from_disk(tmp_path):
    pa, pq = pytest.importorskip("pyarrow"), pytest.importorskip("pyarrow.parquet")
    with table(tmp_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    path = tmp_path / "tx.parquet"
    kinds = dict(transcript_id=int, x_location=float, y_location=float, feature_name=str, cell_id=str, overlaps_nucleus=int, qv=float)
    pq.write_table(pa.table({k: [cast(r[k]) for r in rows] for k, cast in kinds.items()}), path)
    for how in ([], ["--stream"]):
        assert cli.main([str(path), "-o", str(tmp_path / ("out" + "".join(how))), "-t", "2", *how]) == 0
    a, b = (pq.read_table(tmp_path / n / "assignments.parquet") for n in ("out", "out--stream"))
    assert a.schema.equals(b.schema) and a.equals(b)
    assert a.column_names == ["row_index", "transcript_id", "x", "y", "gene", "cell_id", "posterior", "is_noise"]


@pytest.mark.parametrize("flags", [("--min-qv", "nan"), ("--min-qv", "inf"), ("--pixel-size-um", "0"), ("--pixel-size-um", "-1"), ("--pixel-size-um", "nan"),
                                   ("--z-step-um", "0"), ("--z-step-um", "-2"), ("--z-step-um", "inf")])
def test_impossible_numbers_are_refused(tmp_path, flags):
    path = table(tmp_path)
    for how in ([], ["--stream"]):
        assert cli.main([str(path), "-o", str(tmp_path / "out"), f"{flags[0]}={flags[1]}", *how]) == 2
    name = {"--min-qv": "min_qv", "--pixel-size-um": "pixel_size_um", "--z-step-um": "z_step_um"}[flags[0]]
    with pytest.raises(ValueError, match=name):
        septum.load_transcripts(path, **{name: float(flags[1])})
    with pytest.raises(ValueError, match=name):
        septum.segment_stream(path, tmp_path / "s", **{name: float(flags[1])})


def test_standard_output_is_no_folder(tmp_path):
    path = table(tmp_path)
    run = subprocess.run([sys.executable, "-m", "septum.cli", str(path), "-o", "-"], cwd=tmp_path, capture_output=True, text=True)
    assert run.returncode == 2 and "folder" in run.stderr and not (tmp_path / "-").exists()


def result(folder):
    d = septum.load_transcripts(table(folder))
    return d, septum.segment(d["x"], d["y"], d["gene_id"], n_threads=2)


def test_packed_geojson_is_packed(tmp_path):
    d, r = result(tmp_path)
    plain, packed = r.save_geojson(tmp_path / "c.geojson", x=d["x"], y=d["y"]), r.save_geojson(tmp_path / "c.geojson.gz", x=d["x"], y=d["y"])
    assert packed.read_bytes()[:2] == b"\x1f\x8b" and gzip.decompress(packed.read_bytes()) == plain.read_bytes()


def test_spatialdata_keeps_what_was_there_if_it_fails(tmp_path, monkeypatch):
    for name in ("zarr", "anndata", "pyarrow"):
        pytest.importorskip(name)
    d, r = result(tmp_path)
    args = dict(x=d["x"], y=d["y"], gene_id=d["gene_id"], gene_names=d["gene_names"])
    out = r.save_spatialdata(tmp_path / "s.zarr", **args)
    assert (out / "tables" / "table").is_dir()
    before = sorted((str(p.relative_to(out)), p.read_bytes()) for p in out.rglob("*") if p.is_file())
    with monkeypatch.context() as patch:
        patch.setattr(septum.SegmentationResult, "to_anndata", lambda *_, **__: (_ for _ in ()).throw(RuntimeError("full disk")))
        with pytest.raises(RuntimeError, match="full disk"):
            r.save_spatialdata(out, **args)
    assert before == sorted((str(p.relative_to(out)), p.read_bytes()) for p in out.rglob("*") if p.is_file())
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
    plain = tmp_path / "file.zarr"
    plain.write_text("mine")
    with pytest.raises(ValueError, match="is a file"):
        r.save_spatialdata(plain, **args)
    assert plain.read_text() == "mine"
    monkeypatch.setitem(sys.modules, "zarr", None)
    with pytest.raises(ImportError, match="zarr"):
        r.save_spatialdata(tmp_path / "other.zarr", **args)
    assert not (tmp_path / "other.zarr").exists()


def test_pbx_options(tmp_path):
    from test_pbx_ingest import _make_clustered_spatial_pbx

    path = _make_clustered_spatial_pbx(tmp_path / "a.pbx", dim=2)
    a, b = septum.load_transcripts(path), septum.load_transcripts(path, pixel_size_um=0.5)
    assert np.array_equal(b["x"], 0.5 * a["x"]) and np.array_equal(b["y"], 0.5 * a["y"])
    assert np.array_equal(a["source_row_index"], np.arange(a["x"].size)) and a["n_dropped_controls"] == a["n_dropped_qv"] == 0
    c = septum.segment_stream(path, tmp_path / "s", pixel_size_um=0.5, n_threads=2)
    assert np.array_equal(np.fromfile(c.diagnostics["x_file"], dtype=np.float64), b["x"])
    for how in (lambda: septum.load_transcripts(path, x_col="x"), lambda: septum.segment_stream(path, tmp_path / "t", gene_col="g")):
        with pytest.raises(ValueError, match="cannot be chosen"):
            how()


def test_pbx_control_probes(tmp_path, monkeypatch):
    from test_pbx_ingest import _make_clustered_spatial_pbx

    path = _make_clustered_spatial_pbx(tmp_path / "a.pbx", dim=2)
    a = septum.load_transcripts(path)
    probe = a["gene_names"][int(a["gene_id"][0])]
    monkeypatch.setattr(io, "is_control_gene", lambda name: name == probe)
    b, all_ = septum.load_transcripts(path), septum.load_transcripts(path, filter_controls=False)
    kept = np.array(a["gene_names"], dtype=object)[a["gene_id"]] != probe
    assert np.array_equal(b["source_row_index"], np.nonzero(kept)[0]) and b["n_dropped_controls"] == int((~kept).sum()) > 0
    assert np.array_equal(b["x"], a["x"][kept]) and np.array_equal(all_["x"], a["x"])
    c = septum.segment_stream(path, tmp_path / "s", n_threads=2)
    assert c.n_transcripts == int(kept.sum()) and c.diagnostics["n_dropped_controls"] == b["n_dropped_controls"]
    assert np.array_equal(np.fromfile(c.diagnostics["source_row_index_file"], dtype=np.int64), b["source_row_index"])
