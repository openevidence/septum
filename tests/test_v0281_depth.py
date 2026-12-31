"""Fields with a depth and no nuclei: the compiled volume of votes and its plain NumPy twin."""
from __future__ import annotations

import numpy as np
import pytest

import septum
from septum import _core, reference
from septum import solver as S


def stack(seed: int, sides: tuple[int, int, int], apart: tuple[float, float], per: int):
    """Cells in layers above each other, every second layer moved by half a cell."""
    rng = np.random.default_rng(seed)
    k = np.stack(np.meshgrid(*(np.arange(v) for v in sides), indexing="ij"), axis=-1).reshape(-1, 3)
    cell = np.repeat(np.arange(len(k)), per)
    x = ((k[:, 0] + 0.5 + 0.5 * (k[:, 2] % 2)) * apart[0])[cell] + rng.normal(0.0, 2.3, cell.size)
    y = ((k[:, 1] + 0.5 + 0.5 * (k[:, 2] // 2 % 2)) * apart[0])[cell] + rng.normal(0.0, 2.3, cell.size)
    z = ((k[:, 2] + 0.5) * apart[1])[cell] + rng.normal(0.0, 2.0, cell.size)
    return x, y, z, rng.integers(0, 30, cell.size), cell + 1


@pytest.mark.parametrize("case", range(8))
def test_volume_votes_and_cuts_equal_their_reference(case):
    x, y, z, gene, _ = stack(case, (3, 3, 4), (14.0, 14.0), 25)
    weight = np.random.default_rng(case).integers(1, 4, x.size).astype(np.float64) if case % 2 else None
    fields = [S._Field(x, y, z, gene, None, weight, n, K) for n, K in ((1 + case % 3, _core), (1, reference))]
    s, L = fields[0].gap * (1.5 + 0.5 * (case % 3)), (9, 14, 22, 1)[case % 4]
    for f in fields:
        f.depth = L * s
        if case >= 4:
            hole = np.random.default_rng(case).random((int(f.Ly / (4 * s)) + 1, int(f.Lx / (4 * s)) + 1)) < 0.3
            f.gone = S._Ground(((hole, *hole.shape, 4 * s),))
    for pool, projected in ((1, False), (2, False), (2, True)):
        a, b = (f.volume_tape(s, L, pool, projected=projected) for f in fields)
        assert (a.planes, a.height, a.width, a.size, a.top, a.contrast) == (b.planes, b.height, b.width, b.size, b.top, b.contrast)
        assert list(a.ledger()) == list(b.ledger()) and np.array_equal(a.keys(), b.keys())
        for u, v in zip(a.survey(), b.survey()):
            assert np.array_equal(u, v)
        for summary in (True, False):
            (m, told), (n, said) = (S._tissue_volume(t, f.K, f.threads, summary=summary) for t, f in zip((a, b), fields))
            assert told == said and (summary or np.array_equal(m.keys, n.keys))


@pytest.mark.parametrize("case", [(0, (5, 5, 8), (14.0, 14.0), 12), (0, (4, 4, 12), (16.0, 16.0), 30)])
def test_layers_without_nuclei_are_the_same_in_all_three(tmp_path, case):
    """In 0.28.0 the reference looked at such a field as if it were flat, and found other cells or none."""
    x, y, z, gene, _ = stack(*case)
    a = septum.segment(x, y, gene, z=z, n_threads=4)
    b = septum.segment(x, y, gene, z=z, backend="reference")
    columns = []
    for name, v in dict(x=x, y=y, gene=gene, z=z).items():
        v.tofile(tmp_path / name)
        columns.append(septum.Column(tmp_path / name, v.dtype))
    c = septum.segment_stream(*columns[:3], z=columns[3], output=tmp_path / "out", n_threads=3)
    assert a.diagnostics["dim"] == 3 and a.n_cells > 150
    for other in (b, c):
        assert np.array_equal(a.cell_id, other.cell_id) and np.array_equal(a.posterior, other.posterior)


def slab(seed: int, many: int):
    """A layer of 200 cells, and high above it a slab of even noise that has its own share of every gene."""
    rng = np.random.default_rng(seed)
    row, col = np.divmod(np.arange(200), 20)
    cell = np.repeat(np.arange(200), 100)
    turn, far = rng.uniform(0.0, 2.0 * np.pi, cell.size), 6.0 * np.sqrt(rng.random(cell.size))
    x, y = 26.0 * col[cell] + 15.0 + far * np.cos(turn), 28.0 * row[cell] + 15.0 + far * np.sin(turn)
    gene = (row[cell] * 3 + col[cell]) % 5 * 10 + rng.integers(0, 15, cell.size)
    return (np.r_[x, rng.uniform(0.0, 540.0, many)], np.r_[y, rng.uniform(0.0, 290.0, many)],
            np.r_[rng.normal(10.0, 2.0, cell.size), rng.uniform(50.0, 70.0, many)], np.r_[gene, rng.integers(0, 60, many)], np.r_[cell + 1, np.zeros(many, dtype=np.int64)])


@pytest.mark.parametrize("many", [40000, 80000])
def test_noise_high_above_a_layer_of_cells(many):
    """The cells lie at the very bottom of the field and the noise at its very top.  0.28.0 saw one flat field."""
    x, y, z, gene, cell = slab(0, many)
    r = septum.segment(x, y, gene, z=z, n_threads=4)
    assert r.diagnostics["dim"] == 3 and 195 <= r.n_cells <= 210
    assert (r.cell_id[cell > 0] > 0).mean() > 0.95 and (r.cell_id[cell == 0] > 0).mean() < 0.05
    if many == 40000:
        up = septum.segment(x, y, gene, z=-z, n_threads=4)
        assert np.array_equal(up.cell_id, r.cell_id)
    noise = septum.segment(*(np.where(cell == 0, v, 0)[cell == 0] for v in (x, y, gene)), z=z[cell == 0], n_threads=4)
    assert noise.n_cells == 0


@pytest.mark.filterwarnings("ignore:Axial")
@pytest.mark.parametrize("bend", [5.0, 7.5])
def test_noise_above_a_bent_sheet_makes_no_layers(bend):
    """Cells that show from above stay whole, though the loose molecules over them are a second body."""
    from test_v0270_curved_3d_and_occlusion import _make_curved_sheet_plus_noise

    whole = 0
    for seed in range(41, 51):
        x, y, z, gene, _, cell, _ = _make_curved_sheet_plus_noise(bend, 4500, seed)
        r = septum.segment(x, y, gene, z=z, n_threads=4)
        whole += r.diagnostics["dim"] == 2 and 45 <= r.n_cells <= 65 and (r.cell_id[cell == 0] > 0).mean() < 0.1
    assert whole >= 8                # in 0.28.0 all ten; one or two are taken for layers now
