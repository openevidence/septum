"""Kernel parity of the new pieces: compiled against plain Python, dense against sparse, one thread against many."""
import math, numpy as np
import septum.solver as S, septum._core as C, septum.reference as R
def field(seed, n=2500, side=40.0, z=False):
    rng = np.random.default_rng(seed); c = rng.uniform(0, side, (60, 2)); k = rng.integers(0, 60, n); x, y = (c[k] + rng.normal(0, 1.2, (n, 2))).T; bg = rng.random(n) < .15; x[bg], y[bg] = rng.uniform(0, side, bg.sum()), rng.uniform(0, side, bg.sum()); g = rng.integers(0, 40, n); nuc = np.where(np.hypot(*(np.c_[x, y] - c[k]).T) < .9, k + 1, 0); nuc[bg] = 0
    return x, y, g, nuc
def test_votes_with_places_left_out():
    for seed in range(3):
        x, y, g, _ = field(seed); f = S._Field(x, y, None, S._codes(g.astype(np.int32)), None, None, 4, C); rng = np.random.default_rng(seed)
        for s in (f.gap * 1.5, f.gap * 3):
            side = 3.7 * s; m = rng.random((int(f.Ly / side) + 1, int(f.Lx / side) + 1)) < .4; side2 = 5.1 * s; h2, w2 = int(f.Ly / side2) + 1, int(f.Lx / side2) + 1; keys = np.sort(rng.choice(h2 * w2, h2 * w2 // 4, replace=False)).astype(np.int64)
            for sheets in ((), ((m, *m.shape, side),), ((m, *m.shape, side), (keys, h2, w2, side2))):
                f.gone = S._Ground(sheets); f.K = C; a = f.votes_pooled(s, 1, survey=True); b1 = f.votes(s, 1); f.threads = 1; a1 = f.votes_pooled(s, 1, survey=True); f.threads = 4; f.K = R; b = f.votes_pooled(s, 1, survey=True); b2 = f.votes(s, 1); f.K = C
                for u, v, t in zip(a, b, a1):
                    assert np.array_equal(np.asarray(u), np.asarray(t))
                    assert np.array_equal(np.asarray(u), np.asarray(v)), (seed, s, len(sheets))
                for u, v in zip(b1, b2): assert np.array_equal(np.asarray(u), np.asarray(v))
                tape = f.volume_tape(s, 1, S.BLOCK, projected=True); up, dn, no = tape.events(); key = tape.keys(); w = a[0].shape[1]
                assert a[0].sum() == up.sum() and a[1].sum() == dn.sum() and a[2].sum() == no.sum() and np.array_equal(a[0].reshape(-1)[key], up) and np.array_equal(np.nonzero(a[3].reshape(-1))[0], key)
                assert tape.contrast == a[5] or abs(tape.contrast / a[5] - 1) < 1e-12
                t_, sums, across = tape.survey(); assert across == a[7] and np.allclose(sums, a[6][t_], rtol=1e-12, atol=0) and np.array_equal(np.setdiff1d(np.nonzero(a[6].any(1))[0], t_), [])
                assert np.array_equal(f.gone.holds(f.Y, f.X)[:300], [R._left_out(sheets, float(p), float(q)) for p, q in zip(f.Y[:300], f.X[:300])])
def test_votes_in_depth_with_places_left_out():
    x, y, g, _ = field(5); z = np.random.default_rng(5).uniform(0, 12, x.size); f = S._Field(x, y, z, S._codes(g.astype(np.int32)), None, None, 4, C); s = f.gap * 3; f.depth = 14 * s; L = 14; side = 4 * s; m = np.random.default_rng(1).random((int(f.Ly / side) + 1, int(f.Lx / side) + 1)) < .4
    for sheets in ((), ((m, *m.shape, side),)):
        f.gone = S._Ground(sheets); a = f.votes_pooled(s, L, survey=True)
        for nt in (1, 4, 7):
            f.threads = nt; t = f.volume_tape(s, L, S.BLOCK, projected=True); up, dn, no = t.events(); assert (up.sum(), dn.sum(), no.sum()) == (a[0].sum(), a[1].sum(), a[2].sum()); u = t.survey(); first = u if nt == 1 else first
            assert np.array_equal(first[0], u[0]) and np.array_equal(first[1], u[1]); assert np.allclose(u[1], a[6][u[0]], rtol=1e-9, atol=1e-9 * a[6].max())
def test_whole_run_matches_reference():
    import septum
    for seed in range(3):
        x, y, g, nuc = field(seed, 1600, 30.0)
        for kw in ({}, dict(prior_cell_id=nuc)):
            a = septum.segment(x, y, g, n_threads=4, **kw); b = septum.segment(x, y, g, n_threads=1, backend="reference", **kw); assert np.array_equal(a.cell_id, b.cell_id), (seed, list(kw), a.n_cells, b.n_cells); assert np.allclose(a.posterior, b.posterior, atol=1e-9)


def test_ground_extreme_side_no_float_cast_overflow_ub() -> None:
    """Extreme finite Ground sheet side values (1e-300 and 1e300) must not trigger int64 cast overflow."""
    from septum import _core

    x = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    y = np.array([0.5, 1.5, 2.5, 3.5], dtype=np.float32)
    z = np.zeros(4, dtype=np.int32)
    half = np.array([0, 1, 0, 1], dtype=np.uint8)
    wq = np.empty(0, dtype=np.int64)
    start, order = _core.cell_sort(x, y, 4.0, 2, 2)
    k = np.array([0.5, 0.25], dtype=np.float64)
    kz = np.array([1.0], dtype=np.float64)
    mask = np.zeros((2, 2), dtype=np.bool_)
    for extreme_side in (1e-300, 1e300):
        res = _core.vote_map(
            x[order], y[order], z[order], half[order], wq, start,
            4.0, 2, 2, 1.0, 6, 6, 1, k, kz, 2, 1, 16, 1,
            gone=((mask, 2, 2, extreme_side),),
        )
        assert len(res) == 6
