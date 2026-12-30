import warnings
"""Given nuclei vouch for tissue only where they and the RNA belong together."""

import sys

import numpy as np
import pytest

import septum
from septum import _core, reference, solver


def thin_tissue_beside_noise(seed, density, wide=330.0, spacing=11.0, radius=3.5):
    """RNA spread evenly and too thin to show cells by itself.  In the left half other genes prevail in the given nuclei than
    around them; in the right half the RNA holds no order, and nuclei are painted on it all the same."""
    rng = np.random.default_rng(seed)
    n = int(density * wide * wide)
    x, y = rng.uniform(0.0, wide, (2, n))
    i, j = (x // spacing).astype(int), (y // spacing).astype(int)
    near = np.hypot(x - (i + 0.5) * spacing, y - (j + 0.5) * spacing) < radius
    gene = np.where(rng.random(n) < np.where(near, 0.7, 0.3), rng.integers(0, 40, n), rng.integers(40, 100, n))
    noise = x > wide / 2
    gene[noise] = rng.permutation(gene[noise])
    return x, y, gene, np.where(near, i * 1000 + j + 1, 0), noise


@pytest.mark.parametrize("density", [0.1, 0.2])
@pytest.mark.parametrize("seed", range(4))
def test_nuclei_stay_in_thin_tissue_and_not_in_the_noise_beside_it(seed, density):
    x, y, gene, nucleus, noise = thin_tissue_beside_noise(seed, density)
    cell = np.asarray(septum.segment(x, y, gene, prior_cell_id=nucleus).cell_id)
    tissue = np.unique(nucleus[(nucleus > 0) & ~noise])
    painted = np.setdiff1d(nucleus[noise], np.r_[0, tissue])
    assert np.isin(tissue, cell).mean() > 0.85
    assert np.isin(painted, cell).mean() < 0.2  # those next to the tissue


@pytest.mark.parametrize("seed", range(5))
def test_half_of_the_nuclei_vouch_for_a_small_deep_field_without_gaps(seed):
    """144 cells, equally dense everywhere, whose nuclei show more or less clearly.  Only small squares are many enough to tell,
    and those without a given nucleus must not cut the tissue into islands."""
    rng = np.random.default_rng(seed)
    x, y = rng.uniform(0.0, 144.0, (2, 432000))
    i, j = (x // 12.0).astype(int), (y // 12.0).astype(int)
    near = np.hypot(x - (i + 0.5) * 12.0, y - (j + 0.5) * 12.0) < 4.0
    clear = rng.uniform(0.5, 0.7, 144)[i * 12 + j]
    gene = np.where(rng.random(x.size) < np.where(near, clear, 1.0 - clear), rng.integers(0, 150, x.size), rng.integers(150, 300, x.size))
    given = rng.permutation(144) < 72
    nucleus = np.where(near & given[i * 12 + j], i * 12 + j + 1, 0)
    cell = np.asarray(septum.segment(x, y, gene, prior_cell_id=nucleus).cell_id)
    assert np.isin(np.flatnonzero(given) + 1, cell).mean() > 0.95


def test_grids_of_false_nuclei_do_not_vouch_for_uneven_tissue():
    """Large cells that stand apart, dense in the middle, with other genes there.  Nuclei on a grid lie anywhere in them.

    A test in which nuclei count whole, but the RNA around them where it lies, leans in one direction here."""
    rng = np.random.default_rng(0)
    size = rng.poisson(rng.lognormal(np.log(370.0), 0.7, 2000))
    cell = np.repeat(np.arange(2000), size)
    mx, my = rng.uniform(0.0, 1732.0, (2, 2000))
    spread = np.where(rng.random(cell.size) < 0.5, 3.0, 8.0)
    x, y = mx[cell] + spread * rng.standard_normal(cell.size), my[cell] + spread * rng.standard_normal(cell.size)
    near = np.hypot(x - mx[cell], y - my[cell]) < 4.8
    gene = np.where(rng.random(cell.size) < np.where(near, 0.7, 0.3), rng.integers(0, 100, cell.size), rng.integers(100, 200, cell.size))
    keep = (x > 0.0) & (y > 0.0) & (x < 1732.0) & (y < 1732.0)
    x, y, gene, true = x[keep], y[keep], gene[keep], np.where(near, cell + 1, 0)[keep]
    evidence = lambda nucleus: solver._belong(solver._Field(x, y, None, solver._codes(gene), nucleus, None, 4, _core))[1]
    assert evidence(true) > 1000.0
    for step in (16.3, 17.9, 19.0, 20.0, 21.7, 23.1):
        i, j = np.floor(x / step).astype(np.int64), np.floor(y / step).astype(np.int64)
        inside = np.hypot(x - (i + 0.5) * step, y - (j + 0.5) * step) <= 0.25 * step
        assert evidence(np.where(inside, i * 1000 + j + 1, 0)) == 0.0


@pytest.mark.parametrize("n, seed", [(40000, 42), (40000, 43), (120000, 42)])
def test_molecules_read_three_times_do_not_vouch_for_painted_nuclei(n, seed):
    rng = np.random.default_rng(seed)
    x0, y0 = rng.uniform(0.0, 1000.0, (2, n))
    again = rng.choice(n, n // 10, replace=False)
    x, y = [x0], [y0]
    for _ in range(2):
        r, t = rng.uniform(0.1, 0.4, again.size), rng.uniform(0.0, 2.0 * np.pi, again.size)
        x.append(np.clip(x0[again] + r * np.cos(t), 0.0, 1000.0))
        y.append(np.clip(y0[again] + r * np.sin(t), 0.0, 1000.0))
    x, y = np.concatenate(x), np.concatenate(y)
    gene = rng.integers(0, 100, x.size)
    i, j = (x // 20.0).astype(int), (y // 20.0).astype(int)
    nucleus = np.where(np.hypot(x - (i + 0.5) * 20.0, y - (j + 0.5) * 20.0) < 5.0, i * 1000 + j + 1, 0)
    assert septum.segment(x, y, gene, prior_cell_id=nucleus).n_cells == 0


@pytest.mark.parametrize("seed", range(4))
def test_nuclei_drawn_on_the_peaks_of_noise_do_not_vouch(seed):
    """How dense the RNA is does not make nuclei true: these were drawn where it is densest."""
    rng = np.random.default_rng(seed)
    n, wide = 20000, 141.0
    x, y = rng.uniform(0.0, wide, (2, n))
    gene = rng.choice(100, n, p=rng.dirichlet(np.full(100, 0.3)))
    image = np.histogram2d(y, x, bins=[np.arange(0.0, wide + 1.0)] * 2)[0]
    smooth = np.stack([np.roll(image, (a, b), (0, 1)) * np.exp(-(a * a + b * b) / 8.0) for a in range(-6, 7) for b in range(-6, 7)]).sum(0)
    peak = smooth == np.stack([np.roll(smooth, (a, b), (0, 1)) for a in range(-5, 6) for b in range(-5, 6)]).max(0)
    top = np.argwhere(peak) + 0.5
    d2 = (x[:, None] - top[:, 1]) ** 2 + (y[:, None] - top[:, 0]) ** 2
    nucleus = np.where(d2.min(1) < 3.5**2, d2.argmin(1) + 1, 0)
    assert np.bincount(nucleus)[1:].mean() * top.shape[0] / n > 1.02 * top.shape[0] * np.pi * 3.5**2 / wide**2  # denser than around
    assert septum.segment(x, y, gene, prior_cell_id=nucleus).n_cells == 0


@pytest.mark.parametrize("seed", range(3))
def test_the_answer_does_not_depend_on_order_kernels_or_threads(seed):
    rng = np.random.default_rng(seed)
    x, y, gene, nucleus, _ = thin_tissue_beside_noise(seed, 0.1)
    counts = rng.integers(1, 4, x.size).astype(float) if seed else None
    seen = []
    for K, threads, order in ((_core, 1, np.arange(x.size)), (_core, 4, rng.permutation(x.size)), (reference, 1, np.arange(x.size))):
        f = solver._Field(x[order], y[order], None, solver._codes(gene[order]), nucleus[order], None if counts is None else counts[order], threads, K)
        kept, told = solver._belong(f)
        assert told > 0.0 and kept.any() and not kept.all()
        seen.append((sorted(f.names[kept]), told))
    assert seen[0] == seen[2]
    assert seen[0][0] == seen[1][0] and seen[1][1] == pytest.approx(seen[0][1], rel=1e-9)


@pytest.mark.skipif(not sys.platform.startswith(("linux", "darwin")), reason="works on files")
@pytest.mark.parametrize("extra", ["none", "counts", "depth"])
def test_the_answer_from_disk_is_the_same_where_nuclei_vouch(tmp_path, extra):
    """The RNA shows no cells here, so the nuclei decide, in memory and from disk alike."""
    x, y, gene, nucleus, _ = thin_tissue_beside_noise(0, 0.1)
    rng = np.random.default_rng(1)
    more = {}
    if extra == "counts":
        more["weights"] = rng.integers(1, 5, x.size).astype(np.float64)
    if extra == "depth":
        more["z"] = rng.uniform(0.0, 10.0, x.size)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        assert septum.segment(x, y, gene, **more).n_cells == 0
    with warnings.catch_warnings(record=True) as w_mem:
        warnings.simplefilter("always")
        memory = septum.segment(x, y, gene, prior_cell_id=nucleus, **more)
    assert 0 < memory.n_cells < np.unique(nucleus[nucleus > 0]).size

    def column(name, v):
        v.tofile(tmp_path / name)
        return septum.Column(tmp_path / name, v.dtype)

    with warnings.catch_warnings(record=True) as w_disk:
        warnings.simplefilter("always")
        disk = septum.segment_stream(
            column("x", x), column("y", y), column("gene", gene.astype(np.int32)), prior_cell_id=column("nucleus", nucleus.astype(np.int64)),
            output=tmp_path / "out", n_threads=2, **{k: column(k, v) for k, v in more.items()},
        )
    assert [str(w.message) for w in w_mem] == [str(w.message) for w in w_disk]
    assert np.array_equal(memory.cell_id, disk.cell_id) and np.array_equal(memory.posterior, disk.posterior)
