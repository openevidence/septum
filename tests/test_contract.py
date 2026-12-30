from __future__ import annotations

import inspect
import numpy as np
import pytest

import septum

ALLOWED_PARAMS = {
    "x", "y", "gene_id", "z", "prior_cell_id", "weights",
    "backend", "n_threads", "gene_names", "compute_polygons",
}


def test_zero_tuning_knob_signature():
    sig = inspect.signature(septum.segment)
    for name, p in sig.parameters.items():
        assert p.kind not in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD)
        assert name in ALLOWED_PARAMS, f"Unexpected parameter: {name}"
    assert {"x", "y", "gene_id"}.issubset(sig.parameters.keys())


def test_version_string():
    assert septum.__version__ == "0.27.1"


def test_empty_and_tiny_inputs():
    r0 = septum.segment([], [], [], backend="cpu")
    assert r0.cell_id.shape == (0,)
    assert r0.posterior.shape == (0,)
    assert r0.n_cells == 0
    assert r0.assigned_fraction == 0.0

    r1 = septum.segment([1.0], [2.0], [0], backend="cpu")
    assert np.array_equal(r1.cell_id, [0])
    assert r1.posterior[0] == 0.0

    r2 = septum.segment([0.0, 1.0], [0.0, 1.0], [0, 1], backend="cpu")
    assert np.array_equal(r2.cell_id, [0, 0])


def test_hostile_inputs_raise_value_error():
    with pytest.raises(ValueError):
        septum.segment([0.0, np.nan], [0.0, 1.0], [0, 0])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, np.inf], [0, 0])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], z=[0.0, -np.inf])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [-1, 0])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], prior_cell_id=[-2, 0])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0, 2.0], [0.0, 1.0], [0, 0, 0])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], weights=[1.0, 0.0])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], weights=[1.0, np.nan])
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], backend="nonexistent")
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], n_threads=-1)
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 5], gene_names=["A", "B"])


def test_degenerate_all_duplicate_and_single_gene():
    r = septum.segment(np.zeros(40), np.zeros(40), np.zeros(40, dtype=np.int32), backend="cpu")
    assert r.cell_id.shape == (40,)
    assert np.all(r.cell_id == 0)
    assert np.all(np.isfinite(r.posterior))


def test_extreme_finite_coordinates_and_immutability():
    rng = np.random.default_rng(7)
    x = rng.uniform(0.0, 100.0, 200)
    y = rng.uniform(0.0, 100.0, 200)
    g = rng.integers(0, 5, 200, dtype=np.int32)
    x_orig, y_orig, g_orig = x.copy(), y.copy(), g.copy()
    r = septum.segment(x * 1e6, y * 1e6, g, backend="cpu")
    assert np.all(np.isfinite(r.posterior))
    r_tiny = septum.segment(x * 1e-6, y * 1e-6, g, backend="cpu")
    assert np.all(np.isfinite(r_tiny.posterior))
    assert np.array_equal(x, x_orig) and np.array_equal(y, y_orig) and np.array_equal(g, g_orig)


def test_n_threads_rejects_non_int():
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], n_threads=1.5)
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], n_threads=None)
    with pytest.raises(ValueError):
        septum.segment([0.0, 1.0], [0.0, 1.0], [0, 0], n_threads=True)


def test_empty_anndata_includes_z_centroid():
    pytest.importorskip("anndata")
    pytest.importorskip("pandas")
    r = septum.segment([], [], [], z=[])
    ad = r.to_anndata([], [], [], z=[])
    assert "z_centroid" in ad.obs.columns
    assert ad.obsm["spatial"].shape == (0, 3)
