"""SEPTUM v0.15.0 hardened field solver: split-gene contour-tangential voting, exact max-flow tissue
detection, first-octave or standing-apart cellular gate, and steepest-ascent density hills.

All coordinates are normalized in float64 before float32 storage, empty strips are closed across
X, Y, and Z, 2D non-isolated occupied-area spacing prevents TMA-core slide-halo inflation,
genes are dealt to the two voting halves so that both see every kind of cell (also in low-plex panels
of mutually exclusive markers), cells deeper or larger than the first octave can show are recognized by
standing apart at half height, and guided nuclear posteriors are strictly monotone.
"""
from __future__ import annotations

import copy
import math
import sys
import time
import warnings
from typing import Any, Callable

import numpy as np


def _c_aligned(a, dtype=None):
    return np.require(a, dtype=dtype, requirements=('C', 'A'))

from . import reference as _ref_mod
try:
    from . import _core as _cpp_mod
except ImportError:
    _cpp_mod = None

def _get_kernels(backend: str):
    if backend == 'reference':
        return _ref_mod, 'reference'
    if _cpp_mod is not None:
        return _cpp_mod, 'cpu'
    return _ref_mod, 'reference'

COARSE = 2         # pixels per smoothing width when votes are taken
FINE = 4           # pixels per smoothing width when molecules climb
STEP = 2 ** 0.25   # quarter-octave smoothing step
GRID = 2           # voting places are two widths apart
RING = 3           # contour comparison distance in widths
BLOCK = 2          # coarse max-flow block pooling (2x2 places)
MU = 2.63815853    # square-lattice self-avoiding walk connective constant
SHARED = 4.0 / 3.0 # neighboring-vote variance inflation in noise
RATES = tuple(0.5 + 0.05 * q for q in range(1, 10))
NAT = 1000         # integer fixed-point units per nat for exact max-flow
FAR = 4096         # distance bins in eighths of a width, up to 512 widths
DOUBT = 4.0        # how far a cell goes around its nucleus is known within this factor
POPULATION = 16    # fewer than sixteen equal bodies are no population of cells
_WEIGHT_SCALE = 256.0  # fixed-point sub-unit quantization for optional molecule weights
TILE = 32          # votes are counted, and kept for parts of a field, by squares this many places wide
TIGHT = 1e-3       # gene weights have settled once they move by less than a thousandth of their size
SCORE = 1024       # steps per nat in which the map of the nuclei counts the scores of genes
MOST = 3.0         # where genes say nothing, a place is this many spreads of the score above those without any nucleus
WIDER = 4.0        # what surrounds a place is seen through a window this many times as wide
AROUND = 6         # cells that lie side by side in a plane have six neighbors on the average (Euler)
GRAIN = 4096       # steps in which RNA is suspected to be foreign, so that sums do not depend on the order of the molecules


def _axis(v: np.ndarray, K=None, threads: int = 1) -> tuple[np.ndarray, float, int]:
    """Center a coordinate axis at its distinct-value median, orient tail positive, shift min to 0."""
    v = np.array(v, dtype=np.float64, copy=True)
    if K is not None and hasattr(K, "radix_sort_f64"):
        s = K.radix_sort_f64(v, threads)
        k, mid = K.distinct_median(s)
    else:
        s = np.sort(v)
        d = s[np.r_[True, s[1:] != s[:-1]]]
        k = int(d.size)
        mid = 0.5 * (float(d[(k - 1) // 2]) + float(d[k // 2]))
        del d
    s -= mid
    tail = 0.0
    spread = 0.0
    n_s = int(s.size)
    if n_s:
        p5 = (5 * (n_s - 1)) / float(5 + 95)
        l5 = int(p5)
        q5 = float(s[l5]) + (p5 - l5) * (float(s[min(l5 + 1, n_s - 1)]) - float(s[l5]))
        p95 = (95 * (n_s - 1)) / float(5 + 95)
        l95 = int(p95)
        q95 = float(s[l95]) + (p95 - l95) * (float(s[min(l95 + 1, n_s - 1)]) - float(s[l95]))
        span95 = q95 - q5
    else:
        span95 = 0.0
    for sl in _parts(n_s):
        a = s[sl]
        b = s[n_s - sl.stop : n_s - sl.start][::-1]
        tail += float((a + b).sum())
        spread += float((a * a + b * b).sum())
    del s
    v -= mid
    if tail < 0.0:
        np.negative(v, v)
    v -= float(v.min())
    return v, spread, int(k), span95


def _codes(v: np.ndarray) -> np.ndarray:
    if v.dtype.kind in "iub":
        low = int(v.min())
        hi = int(v.max())
        if hi - low < 4 * v.size + 1024:
            return (v - low).astype(np.int32)
    return np.unique(v, return_inverse=True)[1].astype(np.int32)


def _first(X: np.ndarray, Y: np.ndarray, code: np.ndarray, size: int) -> tuple[np.ndarray, np.ndarray]:
    a = np.full(size, np.inf, np.float32)
    b = np.full(size, np.inf, np.float32)
    np.minimum.at(a, code, X)
    np.minimum.at(b, code, Y)
    return a, b


def _frequent(X: np.ndarray, Y: np.ndarray, gene: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Genes from the most to the least frequent; ties broken by first spatial appearance, never by label."""
    count = np.bincount(gene) if w is None else np.bincount(gene, weights=w)
    a, b = _first(X, Y, gene, count.size)
    return np.lexsort((b, a, -count)).astype(np.int64)


def _nuclei(X: np.ndarray, Y: np.ndarray, label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    label = np.maximum(label, 0)
    mx = int(label.max())
    if mx < 4 * label.size + 1024:
        names = np.arange(mx + 1, dtype=np.int64)
        code = label.astype(np.int32)
    else:
        names, code = np.unique(np.r_[np.int64(0), label.astype(np.int64)], return_inverse=True)
        code = code[1:].astype(np.int32)
    a, b = _first(X, Y, code, names.size)
    order = np.lexsort((b, a))
    order = order[(names[order] > 0) & np.isfinite(a[order])]
    number = np.full(names.size, -1, np.int32)
    number[order] = np.arange(order.size, dtype=np.int32)
    return number[code], names[order]


def _hash_cells_f64(K, X: np.ndarray, Y: np.ndarray, side: float) -> tuple[np.ndarray, np.ndarray]:
    """Overflow-safe 2D cell hashing in float64 -> (unique_keys, cell_rank)."""
    iy = np.floor(Y / side).astype(np.int64)
    ix = np.floor(X / side).astype(np.int64)
    # Mix (iy, ix) into 64-bit keys safely without multiplying by unbounded nx
    keys = (iy.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15) ^ (ix.astype(np.uint64) + np.uint64(0xBF58476D1CE4E5B9))).view(np.int64)
    return K.distinct(keys)


def _spacing_and_dense_mask(K, X64: np.ndarray, Y64: np.ndarray, threads: int = 1) -> tuple[float, float, np.ndarray]:
    """Converged median inter-site spacing in float64 + occupied-area spacing + non-isolated mask."""
    n = int(X64.size)
    if n < 2:
        return 1.0, 1.0, np.ones(n, dtype=np.bool_)
    if hasattr(K, "first_unique_xy"):
        Xc = _c_aligned(X64, dtype=np.float64)
        Yc = _c_aligned(Y64, dtype=np.float64)
        uniq_m = K.first_unique_xy(Xc, Yc)
        nu = int(uniq_m.sum())
        if nu < 2:
            return 1.0, 1.0, np.ones(n, dtype=np.bool_)
        Xu = Xc if nu == n else Xc[uniq_m]
        Yu = Yc if nu == n else Yc[uniq_m]
        del uniq_m
    else:
        ord_xy = np.lexsort((Y64, X64))
        xs, ys = X64[ord_xy], Y64[ord_xy]
        uniq = np.r_[True, (xs[1:] != xs[:-1]) | (ys[1:] != ys[:-1])]
        Xu, Yu = xs[uniq], ys[uniq]
        nu = int(Xu.size)
        if nu < 2:
            return 1.0, 1.0, np.ones(n, dtype=np.bool_)

    px5, px95 = np.percentile(Xu, (5, 95)); span_x = float(px95 - px5)
    py5, py95 = np.percentile(Yu, (5, 95)); span_y = float(py95 - py5)
    if span_x <= 0.0:
        span_x = float(Xu.max() - Xu.min())
    if span_y <= 0.0:
        span_y = float(Yu.max() - Yu.min())
    gap = math.sqrt(max(span_x * span_y, 1e-30) / float(nu))
    if gap <= 0.0:
        gap = math.sqrt(max(float(Xu.max() - Xu.min()) * float(Yu.max() - Yu.min()), 1e-30) / float(nu))

    for _ in range(16):
        side = max(4.0 * gap, 1e-12)
        res = K.fast_occupancy_xy(Xu, Yu, side, False, threads) if hasattr(K, "fast_occupancy_xy") else None
        if res is not None:
            med_c = float(res[0])
        else:
            _, at = _hash_cells_f64(K, Xu, Yu, side)
            cnt = np.bincount(at)
            med_c = float(np.median(cnt[at]))
        gap_new = side / math.sqrt(max(med_c, 1.0))
        ratio = gap_new / max(gap, 1e-30)
        gap = gap_new
        if 0.95 <= ratio <= 1.05:
            break
    del Xu, Yu

    side_f = max(4.0 * gap, 1e-12)
    res_f = (
        K.fast_occupancy_xy(_c_aligned(X64, dtype=np.float64), _c_aligned(Y64, dtype=np.float64), side_f, True, threads)
        if hasattr(K, "fast_occupancy_xy")
        else None
    )
    if res_f is not None:
        _, n_occ_all, non_iso = res_f
        even_occ = math.sqrt(float(n_occ_all) * (side_f * side_f) / float(n))
    else:
        u_keys, all_at = _hash_cells_f64(K, X64, Y64, side_f)
        cell_cnt = np.bincount(all_at)
        even_occ = math.sqrt(float(u_keys.size) * (side_f * side_f) / float(n))
        non_iso = cell_cnt[all_at] >= 2
    if not np.any(non_iso):
        non_iso = np.ones(n, dtype=np.bool_)
    return float(gap), float(even_occ), non_iso


def _close_f64(v: np.ndarray, room: float, K=None) -> np.ndarray:
    if v.size >= 2 and room > 0.0 and K is not None and hasattr(K, 'axis_connected') and K.axis_connected(_c_aligned(v, dtype=np.float64), room):
        return v
    """Close empty 1D strips strictly wider than `room` in float64."""
    if room <= 0.0 or v.size < 2:
        return v
    s = np.sort(v)
    d = np.diff(s)
    wide = np.nonzero(d > room)[0]
    if wide.size == 0:
        return v
    shift = np.r_[0.0, np.cumsum(d[wide] - room)]
    return v - shift[np.searchsorted(s[wide], v)]


def _quant_weights(w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Scale-invariant, overflow- and underflow-safe fixed-point weight quantization in [1, 2^24]."""
    w_med = float(np.median(w))
    if w_med <= 0.0 or not math.isfinite(w_med):
        w_med = max(float(np.max(w)), 1e-300)
    w_cap = float(1 << 24) / _WEIGHT_SCALE
    w_max = float(np.max(w))
    w_lim = float(np.finfo(np.float64).max) / max(int(w.size), 1)
    w_norm = (np.minimum(w, w_med * w_cap) / w_med) if math.isfinite(w_med * w_cap) else (w / w_med)
    wq = np.clip(np.rint(w_norm * _WEIGHT_SCALE), 1.0, float(1 << 24)).astype(np.int64)
    w_freq = w_norm if (w_max > w_lim or (math.isfinite(w_med * w_cap) and w_max > w_med * w_cap)) else w
    return wq, wq.astype(np.float64) / _WEIGHT_SCALE, w_freq


class _Field:
    """Canonical coordinate frame: float64-scaled before float32 cast, empty strips closed in X/Y/Z."""

    def __init__(
        f,
        x: np.ndarray,
        y: np.ndarray,
        z: np.ndarray | None,
        gene: np.ndarray,
        nucleus: np.ndarray | None,
        weights: np.ndarray | None,
        threads: int,
        kernels,
    ):
        f.K = kernels
        f.gone = _Ground()                                # where tissue has been found already
        f.forget_nuclei()                                 # there is a map of the nuclei once their genes are known
        X64, ax, _, s_x = _axis(x, f.K, threads)
        Y64, ay, _, s_y = _axis(y, f.K, threads)
        if ay > ax:
            X64, Y64 = Y64, X64
            s_x, s_y = s_y, s_x
        scale = max(s_x, s_y)
        if scale <= 0.0 or not math.isfinite(scale):
            scale = max(float(X64.max()), float(Y64.max()), 1.0)
        X64 /= scale
        Y64 /= scale
        f.scale = float(scale)
        f.threads = int(threads)
        f.orig_n = int(X64.size)

        gap, even_occ, non_iso = _spacing_and_dense_mask(f.K, X64, Y64, threads)
        room = gap * math.sqrt(float(X64.size))

        # Close 100%-empty 1D strips (collapses single 1e7 stray points cleanly without moving tissue!)
        X64 = _close_f64(X64, room, f.K)
        Y64 = _close_f64(Y64, room, f.K)
        X64 -= float(X64.min())
        Y64 -= float(Y64.min())

        # If sparse ambient scatter across cm-wide empty glass leaves >99.6% empty bbox, frame the
        # working grid on the non-isolated support + `room` margin so vote_map/region_cut stay compact
        # and isolated >room ambient singletons cleanly receive cell_id = 0.
        bbox_area = float(X64.max()) * float(Y64.max())
        occ_area = float(X64.size) * gap * gap
        keep = np.ones(X64.size, dtype=np.bool_)
        if bbox_area > 256.0 * max(occ_area, 1e-30) and int(non_iso.sum()) >= 32:
            x0 = float(X64[non_iso].min()) - room
            x1 = float(X64[non_iso].max()) + room
            y0 = float(Y64[non_iso].min()) - room
            y1 = float(Y64[non_iso].max()) + room
            keep = (X64 >= x0) & (X64 <= x1) & (Y64 >= y0) & (Y64 <= y1)
            if int(keep.sum()) < 32:
                keep = np.ones(X64.size, dtype=np.bool_)
        f.keep_idx = slice(None) if keep.all() else np.flatnonzero(keep)
        if not isinstance(f.keep_idx, slice):
            X64 = X64[keep]
            Y64 = Y64[keep]
            X64 -= float(X64.min())
            Y64 -= float(Y64.min())
            gene = gene[keep]
            if z is not None:
                z = z[keep]
            if nucleus is not None:
                nucleus = nucleus[keep]
            if weights is not None:
                weights = weights[keep]
            gap, even_occ, _ = _spacing_and_dense_mask(f.K, X64, Y64)

        del keep, non_iso
        f.n = int(X64.size)
        X = X64.astype(np.float32)
        Y = Y64.astype(np.float32)
        # The normalized doubles are private copies. Reuse them for
        # centering and consume each projected axis before the next.
        dx64, dy64 = X64, Y64
        del X64, Y64
        dx64 -= float(np.mean(dx64))
        dy64 -= float(np.mean(dy64))
        sxx = float(np.dot(dx64, dx64))
        syy = float(np.dot(dy64, dy64))
        sxy = float(np.dot(dx64, dy64))
        th = 0.5 * math.atan2(2.0 * sxy, sxx - syy)
        c_th, s_th = math.cos(th), math.sin(th)
        p2 = 0.0
        q2 = 0.0
        for sl in _parts(f.n):
            ux, uy = dx64[sl], dy64[sl]
            pa = c_th * ux + s_th * uy
            p2 += float(np.dot(pa, pa))
            pe = -s_th * ux + c_th * uy
            q2 += float(np.dot(pe, pe))
        del dx64, dy64
        f.collinear = bool(p2 <= 0.0 or q2 * (float(f.n) * float(f.n)) <= p2)
        f.Lx = float(X.max())
        f.Ly = float(Y.max())
        even_box = math.sqrt(max(f.Lx * f.Ly, 1e-30) / float(f.n))
        # Use occupied-area even spacing (never inflated by empty glass corners), while guarding total pixel count
        f.gap = max(gap, even_occ / 16.0, even_box / 64.0)
        f.side = max(4.0 * f.gap, even_occ, even_box / 4.0)
        f.nx = int(f.Lx / f.side) + 1
        f.ny = int(f.Ly / f.side) + 1
        f.start, f.order = f.K.cell_sort(X, Y, f.side, f.nx, f.ny)

        # Genes are numbered from the most to the least frequent, so that no result can depend on their labels.
        w_init = None if weights is None else np.asarray(weights, dtype=np.float64)
        w_freq = None if (w_init is None or w_init.size == 0 or np.allclose(w_init, w_init[0], rtol=1e-12, atol=0.0)) else _quant_weights(w_init)[2]
        often = _frequent(X, Y, gene, w_freq)
        rank = np.empty(often.size, dtype=np.int32)
        rank[often] = np.arange(often.size, dtype=np.int32)
        f.gene = rank[gene[f.order]]
        f.nuc = None
        f.names = np.empty(0, dtype=np.int64)
        if nucleus is not None and (nucleus > 0).any():
            f.nuc, f.names = _nuclei(X, Y, nucleus)
            f.nuc = f.nuc[f.order]
        f.X = X[f.order]
        f.Y = Y[f.order]
        del X, Y
        f._unweighted_rank = bool(weights is None)
        # Optional per-molecule positive weights (Visium HD UMI counts; invariant to positive rescaling)
        f.weigh(None if weights is None else np.asarray(weights, dtype=np.float64)[f.order])
        f.mass = f.w_f64

        del gene, often
        f.Z: np.ndarray | None = None
        f.planes = 1
        f.depth = 0.0
        if z is not None and float(np.ptp(z)) > 0.0:
            Z64, _, f.planes, z_span_rob = _axis(z, f.K, threads)
            if z_span_rob <= 0.0:
                z_span_rob = float(Z64.max())
            z_room = max(z_span_rob, 1e-12)
            Z64 = _close_f64(Z64, z_room, f.K)
            Z64 -= float(Z64.min())
            zmax = float(Z64.max())
            if zmax > 0.0:
                Z64 /= zmax
                f.Z = Z64[f.order]
            del Z64

        f.core = 0.0
        if f.nuc is not None:
            _r_c = np.hypot(f.spread(f.X), f.spread(f.Y))
            f.core = float(math.sqrt(2.0) * np.median(_r_c[_r_c > 0.0])) if np.any(_r_c > 0.0) else 0.0

    def weigh(f, w: np.ndarray | None) -> None:
        """Let every molecule count w (None: one), and deal the genes into two halves that count alike."""
        f.w_f64: np.ndarray | None = None
        f.Wq = np.empty(0, dtype=np.int64)
        w_freq = None
        if w is not None and w.size > 0 and not np.allclose(w, w[0], rtol=1e-12, atol=0.0):
            f.Wq, f.w_f64, w_freq = _quant_weights(w)
        often = np.arange(int(f.gene.max()) + 1, dtype=np.int64) if (w is None and f._unweighted_rank and f.gene.size) else _frequent(f.X, f.Y, f.gene, w=w_freq)
        # Two halves of the molecules that both see every kind of cell; a duplicate stays in the half of its original.
        f.half = f.K.deal(f.gene, f.Wq, f.start, f.nx, f.ny, often)
        f.K.by_place(f.half, f.X, f.Y, f.gene, f.start, f.side, f.nx, f.ny, 4.0 * f.gap, f.threads)

    # Both in-memory and column-backed fields return the same physical
    # observations to the scan and to the population loop.
    def rest(f):
        pass

    @property
    def seeds(f) -> int:
        return int(f.names.size)

    def blocks(f):
        """The molecules in their order, a quarter of a million at a time: x, y, z, gene, nucleus and mass; z or mass may be None."""
        for i in range(0, f.n, 1 << 18):
            yield tuple(None if v is None else v[i:i + (1 << 18)] for v in (f.X, f.Y, f.Z, f.gene, f.nuc, f.mass))

    def summary(f, s, L, sparse, defer):
        return _array_summary(f, s, L, sparse, defer)

    def stripes(f, s, L, is_3d, pitch, sparse):
        return _array_stripes(f, s, L, is_3d, pitch, sparse)

    def passages(f, s, L):
        return _array_passages(f, s, L)

    def nuclear_depth(f):
        return _array_nuclear_depth(f)

    def nuclear_pairs(f):
        return _array_nuclear_pairs(f)

    def without(f, ground):
        return _without(f, ground)

    def trace(f, s, L, **kwargs):
        return _hills(f, s, L, **kwargs)

    def reweight(f, r, w: float):
        lean, phases = _lean(f, r, w)
        if phases["spread"] > 0.0:
            f._orig_weights = (f.Wq, f.w_f64, f.half)
            likely = np.exp(lean)[f.gene]
            f.weigh(likely if f.mass is None else likely * f.mass)
        return lean, phases

    def restore_weights(f) -> None:
        saved = getattr(f, "_orig_weights", None)
        if saved is not None:
            f.Wq, f.w_f64, f.half = saved
            f._orig_weights = None
        else:
            f.weigh(f.mass)

    def assign(f, r, s, L, width_at, note, cell, post, fresh):
        return _deal(f, r, s, L, width_at, note, cell, post, fresh)

    def spread(f, v: np.ndarray) -> np.ndarray:
        inside = f.nuc >= 0
        label = f.nuc[inside]
        vals = v[inside].astype(np.float64)
        if f.mass is None:
            m = np.bincount(label).astype(np.float64)
            s1 = np.bincount(label, weights=vals)
            s2 = np.bincount(label, weights=vals * vals)
        else:
            wi = f.mass[inside]
            m = np.bincount(label, weights=wi)
            s1 = np.bincount(label, weights=wi * vals)
            s2 = np.bincount(label, weights=wi * vals * vals)
        m = np.maximum(m, 1e-30)
        return np.sqrt(np.maximum(s2 / m - (s1 / m) ** 2, 0.0))

    def grid(f, s: float, pix: int, L: int, px: float = 0.0):
        px = px or s / float(pix)
        if L == 1:
            layer = np.zeros(1, dtype=np.int32)
        else:
            # On nonnegative normalized ordinates integer clipping and
            # truncation commute. Keep one scratch array instead of three.
            values = f.Z * float(L)
            values += 1e-6
            np.clip(values, 0, L - 1, out=values)
            layer = values.astype(np.int32)
        h = int((f.Ly + px) / px) + 1
        w = int((f.Lx + px) / px) + 1
        return layer, px, h, w, _kernel(s / px), (_kernel(1.0) if L > 1 else np.ones(1, dtype=np.float64))

    def votes(f, s: float, L: int):
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        return f.K.vote_map(
            f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny,
            px, h, w, L, k, kz, GRID * COARSE, RING * COARSE, TILE, f.threads, f.gone.sheets,
        )

    def votes_pooled(f, s: float, L: int, survey: bool = False):
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        return f.K.vote_map_pooled(
            f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny,
            px, h, w, L, k, kz, GRID * COARSE, RING * COARSE, TILE, f.threads, BLOCK, f.gone.sheets, survey,
        )

    def look_for_nuclei(f, lean: np.ndarray, s: float, L: int) -> tuple[int, int]:
        """The map of the nuclei at width s: where there is RNA, and where the genes of nuclei prevail in it."""
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        unit = _WEIGHT_SCALE if f.Wq.size else 1.0
        held = np.bincount(f.gene, weights=f.mass, minlength=lean.size).astype(np.float64)
        lean = lean - float(held @ lean) / float(held.sum())
        f.score = np.rint(lean * SCORE).astype(np.int64)[f.gene]
        if f.Wq.size:
            f.score *= f.Wq
        at = (f.X, f.Y, layer, f.half, f.Wq, f.score, f.start, f.side, f.nx, f.ny)
        by = (256 if L == 1 else 64, f.threads)
        count, area, square, chance = f.K.survey(*at, 1.0 / SCORE, unit, px, h, w, L, k, kz, *by)
        one = 4096.0 * unit * (k[0] ** 2 + 2.0 * float((k[1:] ** 2).sum())) ** 2 * (kz[0] ** 2 + 2.0 * float((kz[1:] ** 2).sum()))
        bulge, cave = f.K.corners(*at, one, px, h, w, L, k, _kernel(WIDER * s / px), kz, *by)
        var = float(held @ (lean * lean)) / float(held.sum())
        spread = (square - var * chance) / count
        if spread > 0.0:
            sure = math.erf(max(bulge - cave, 0) / math.sqrt(2.0 * max(bulge + cave, 1)))
            f.shape = (4096.0 * unit * count / area / px ** 2, MOST, sure / (math.sqrt(spread) * SCORE), var / spread * one / px ** 2)
        else:
            f.forget_nuclei()
        return int(bulge), int(cave)

    def forget_nuclei(f) -> None:
        f.score, f.shape = np.empty(0, dtype=np.int64), ()

    def height(f, px: float, share: float = 1.0) -> tuple[np.ndarray, list[float]]:
        """The scores and the shape of the map on pixels of this size, for all molecules or for a share of them."""
        if not f.score.size:
            return f.score, []
        usual, most, gain, trust = f.shape
        return f.score, [usual * px * px * share, most, gain, trust * px * px]

    def volume_tape(f, s: float, L: int, pool: int, projected: bool):
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        return f.K.volume_sample(
            f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny,
            px, h, w, L, k, kz, GRID * COARSE, RING * COARSE, TILE, f.threads, pool, projected, f.gone.sheets,
        )

    def depth_votes(f, s: float, L: int):
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        return f.K.depth_votes(
            f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny,
            px, h, w, L, k, kz, GRID * COARSE, RING, 16, f.threads,
        )

    def nearest(f, Z: np.ndarray, live: np.ndarray, nuc_override: np.ndarray | None = None, other: bool = False):
        nuc_arr = f.nuc if nuc_override is None else nuc_override
        return f.K.nearest(f.X, f.Y, Z, nuc_arr, live, f.start, f.side, f.nx, f.ny, other, f.threads)


def _kernel(sig: float) -> np.ndarray:
    m = int(math.ceil(5.0 * sig))
    k = np.exp(-0.5 * (np.arange(m + 1, dtype=np.float64) / sig) ** 2)
    return k / (k[0] + 2.0 * k[1:].sum())


def _box_morph(mask: np.ndarray, radius: int, erode: bool) -> np.ndarray:
    """Exact 2D (2*radius+1)x(2*radius+1) square-box erosion or dilation in pure NumPy (zero SciPy import)."""
    h, w = mask.shape
    r = int(radius)
    if h == 0 or w == 0:
        return mask.copy()
    pad_val = 1 if erode else 0
    a = np.pad(mask.astype(np.int32), r, mode="constant", constant_values=pad_val)
    cs = np.zeros((a.shape[0] + 1, a.shape[1] + 1), dtype=np.int32)
    np.cumsum(a, axis=0, out=cs[1:, 1:])
    np.cumsum(cs[1:, 1:], axis=1, out=cs[1:, 1:])
    k = 2 * r + 1
    s = cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]
    return (s == (k * k)) if erode else (s > 0)


def _tissue(K, up: np.ndarray, dn: np.ndarray, no: np.ndarray, seen: np.ndarray,
            threads: int = 1, save: bool = True, pooled: bool = False):
    """Exact max-flow tissue detection under the fair-coin null with dual rate-tournament pruning."""
    count = lambda v: int(v.sum(dtype=np.int64))
    M = count(up) + count(dn) + count(no)
    need = 2.0 * math.log(max(M, 2))
    info: dict[str, Any] = dict(votes=M, rate=1.0 - count(no) / max(M, 1), need=float(need), log_e=0.0, rate_tissue=0.5)
    if M == 0:
        return (np.zeros(up.shape, dtype=np.bool_) if save else None), info
    price = int(round(math.log(MU) * NAT))
    if pooled:
        U, D, N, some = up, dn, no, seen
    else:
        U, D, N = (K.pool(v, BLOCK) for v in (up, dn, no))
        some = K.pool(seen, BLOCK) > 0
    rates = [(math.log(2.0 * r) / SHARED, math.log(2.0 * (1.0 - r)) / SHARED) for r in RATES]
    log_mu = math.log(MU)

    def _solve_indices(idxs: list[int]):
        sub = [rates[i] for i in idxs]
        rows = K.rate_spectrum(U, D, N, some, price, sub, float(NAT), save, threads)
        out_r = []
        for idx_r, (triples, piece) in zip(idxs, rows):
            yes, nay = rates[idx_r]
            m0, m1, ol = triples[:, 0], triples[:, 1], triples[:, 2]
            gain = 2.0 * yes * m0 + nay * m1 - log_mu * ol - need
            gain[0] = -1.0
            val = float(gain[gain > 0.0].sum())
            sel = (gain > 0.0)[piece] if (save and val > 0.0) else None
            out_r.append((idx_r, val, sel))
        return out_r

    if save:
        found = _solve_indices(list(range(len(rates))))
    else:
        bounds = K.rate_bound(U, D, N, some, log_mu, rates, need, NAT, price, threads)
        i_best = int(np.argmax(bounds))
        if bounds[i_best] <= 0.0:
            found = []
        else:
            first_res = _solve_indices([i_best])[0]
            cands = [j for j, bv in enumerate(bounds) if j != i_best and bv > 0.0 and bv >= first_res[1]]
            found = [first_res]
            if cands:
                found.extend(_solve_indices(cands))
            found.sort(key=lambda item: item[0])

    best = None
    for idx_r, val, sel in found:
        if val > info["log_e"]:
            info.update(log_e=val, rate_tissue=RATES[idx_r])
            best = sel
    if not save:
        return None, info
    if best is None:
        return np.zeros(up.shape, dtype=np.bool_), info
    r = float(info["rate_tissue"])
    yes = math.log(2.0 * r) / SHARED
    nay = math.log(2.0 * (1.0 - r)) / SHARED
    region = np.repeat(np.repeat(best, BLOCK, 0), BLOCK, 1)[:up.shape[0], :up.shape[1]]
    value = np.rint((yes * (up.astype(np.int32) + dn) + nay * no) * NAT).astype(np.int32)
    value[_box_morph(region, BLOCK, erode=True)] = 1000 * NAT
    value[~_box_morph(region, BLOCK, erode=False)] = -1000 * NAT
    region = K.region_cut(value, seen, price)
    info["accepted"] = float((count(up[region]) + count(dn[region]) + count(no[region])) / max(M, 1))
    return region, info



class _VolumeMask:
    """Sparse sorted-key (z, row, col) volumetric tissue mask (L=1 reduces to 2D)."""

    def __init__(self, tape, active=None):
        self.planes = int(tape.planes)
        self.shape = (int(tape.height), int(tape.width))
        self.keys = np.empty(0, dtype=np.int64) if active is None else np.asarray(tape.keys(), dtype=np.int64)[active]

    def any(self) -> bool:
        return bool(self.keys.size)

    def lookup(self, plane: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
        if not self.keys.size:
            return np.zeros(np.asarray(row).shape, dtype=np.bool_)
        key = (np.asarray(plane, dtype=np.int64) * self.shape[0] + np.asarray(row, dtype=np.int64)) * self.shape[1] + np.asarray(col, dtype=np.int64)
        at = np.searchsorted(self.keys, key)
        return self.keys[np.minimum(at, self.keys.size - 1)] == key


def _tissue_volume(tape, K, threads: int, summary: bool):
    """Exact 6-face volumetric tissue detection over a sparse ordered VolumeTape."""
    up_s, dn_s, no_s = tape.ledger()
    M = int(up_s) + int(dn_s) + int(no_s)
    need = 2.0 * math.log(max(M, 2))
    info = dict(votes=M, rate=1.0 - int(no_s) / max(M, 1), need=float(need), log_e=0.0, rate_tissue=0.5)
    if M == 0:
        return (None if summary else _VolumeMask(tape)), info
    price = int(round(math.log(MU) * NAT))
    best = None
    book = None if summary else K.VolumeReduced(tape, BLOCK)
    pool = tape if summary else book.pooled
    rates = [(math.log(2.0 * r) / SHARED, math.log(2.0 * (1.0 - r)) / SHARED) for r in RATES]
    rows = pool.compete(price, rates, float(NAT), not summary, threads)
    for r, (yes, nay), (features, colors, _obj) in zip(RATES, rates, rows):
        m_c, n_c, outline = features.T
        gain = 2.0 * yes * m_c + nay * n_c - math.log(MU) * outline - need
        gain[0] = -1.0
        score = float(gain[gain > 0.0].sum())
        if score > info["log_e"]:
            info.update(log_e=score, rate_tissue=r)
            if not summary:
                best = ((gain > 0.0)[colors], (yes, nay))
    if summary:
        return None, info
    if best is None:
        return _VolumeMask(tape), info
    selected, rate = best
    active, hits, _obj, _unary = book.refine(selected, rate, price, NAT)
    info["accepted"] = float(int(hits) / max(M, 1))
    return _VolumeMask(tape, active), info

def _most(f: _Field, s: float) -> float:
    return min((2.0 * math.pi) ** 1.5 * (s / f.gap) ** 2, float(f.planes))


def _layers(f: _Field, s: float) -> int:
    L = int(f.depth / s + 0.5)
    lo = 2 if f.nuc is not None else 2 * RING + 1
    return L if (lo <= L <= _most(f, s)) else 1


def _array_nuclear_depth(f):
    sp_z = f.spread(f.Z)
    tall = float(np.median(sp_z[sp_z > 0.0])) if np.any(sp_z > 0.0) else 0.0

    def count(depth):
        inside = f.nuc >= 0
        if hasattr(f.K, "nearest_joint"):
            _, _, _, _, flat, deep = f.K.nearest_joint(
                f.X, f.Y, (f.Z * depth).astype(np.float32), f.nuc, inside,
                f.start, f.side, f.nx, f.ny, True, f.threads,
            )
            flat, deep = int(flat), int(deep)
        else:
            flat = int((f.nearest(np.zeros(0, np.float32), inside, other=True)[1][inside] == f.nuc[inside]).sum())
            deep = int((f.nearest((f.Z * depth).astype(np.float32), inside, other=True)[1][inside] == f.nuc[inside]).sum())
        return flat, deep

    return tall, count


def _depth(f: _Field, s: float) -> float:
    if f.nuc is not None:
        tall, count = f.nuclear_depth()
        if tall <= 0.0:
            return 0.0
        depth = f.core / (2.0 * tall)
        flat, deep = count(depth)
        return depth if deep > flat else 0.0
    best, depth, L = 0.0, 0.0, float(2 * RING + 1)
    lim = _most(f, s)
    while L <= lim:
        up, dn, no, paired = f.depth_votes(s, int(L))
        e = max(paired * math.log(2.0 * r) + no * math.log(2.0 * (1.0 - r)) for r in RATES)
        if e > best:
            best = e
            depth = int(L) * s if (2 * paired > up + dn + no) else 0.0
        L *= math.sqrt(2.0)
    return depth


def _lattice_shape(f, pitch):
    return int((f.Ly + pitch) / pitch) + 1, int((f.Lx + pitch) / pitch) + 1


def _spatial_ok(f: _Field, s: float, L: int) -> bool:
    """Axis-aligned moat-separated spatial-extension dual witness (pitch a = s / COARSE = s / 2).

    Partitions each spatial axis into disjoint width-a stripes separated by a width-a empty
    moat (50% active per phase, strict Euclidean separation >= s/2 between opposite halves)
    across P = 4 phases in 2D (x, y x 2) or P = 6 phases in 3D (x, y, z x 2), requiring
    at least one phase to exceed the exact Bonferroni union-bound offset log(P).
    """
    is_3d = L > 1 and f.Z is not None and f.depth > 0.0
    # Half of the molecules stand in the moats and are missed.  A vote is as certain as contrast times molecules in the disc
    # allow; in the smoothest of landscapes these grow as s^4 and s^2 (s^3 in depth), so this much wider a disc makes up
    # for them exactly there, and for less than them wherever anything is sharper.
    s *= 2.0 ** (1.0 / (7.0 if is_3d else 6.0))
    a = s / float(COARSE)
    bonf = math.log(float(2 * (2 + int(is_3d))))
    h_px, w_px = _lattice_shape(f, a)
    n_sites = ((h_px + GRID * COARSE - 1) // (GRID * COARSE)) * ((w_px + GRID * COARSE - 1) // (GRID * COARSE))
    sparse = hasattr(f.K, "volume_sample") and (L > 1 or n_sites > 4 * f.n)
    from contextlib import closing
    with closing(f.stripes(s, L, is_3d, a, sparse)) as evidence:
        return any(v > bonf for v in evidence)


def _array_stripes(f, s, L, is_3d, a, sparse):
    def axes():
        yield np.floor(f.X / a).astype(np.int64)
        yield np.floor(f.Y / a).astype(np.int64)
        if is_3d:
            yield np.floor((f.Z * f.depth) / a).astype(np.int64)
    old_half, old_wq = f.half, f.Wq
    try:
        for idx in axes():
            for p in (0, 1):
                keep = (idx & 1) == p
                if not keep.any():
                    continue
                f.half = (((idx - p) >> 1) & 1).astype(np.uint8)
                f.Wq = (old_wq * keep.astype(np.int64)) if old_wq.size else keep.astype(np.int64)
                if sparse:
                    tape_sp = f.volume_tape(s, L, BLOCK, projected=True)
                    ev_sp = (
                        0.0
                        if tape_sp.size == 0
                        else float(_tissue_volume(tape_sp, f.K, f.threads, summary=True)[1]["log_e"]) / float(L)
                    )
                else:
                    U, D, N, some = f.votes_pooled(s, L)[:4]
                    ev_sp = (
                        0.0
                        if not some.any()
                        else float(_tissue(f.K, U, D, N, some, threads=f.threads, save=False, pooled=True)[1]["log_e"]) / float(L)
                    )
                yield ev_sp
    finally:
        f.half, f.Wq = old_half, old_wq


def _look(f: _Field, s: float, deep: bool) -> tuple[float, float, float] | None:
    """Evidence at width s (per layer), contrast, and power; None where the field is too small or too poor for it.

    Evidence says how surely two gene halves tell tops from passes.  The more molecules a cell holds, the finer the
    structure that is certain, down to the inside of the cell.  Contrast says how strongly tops stand out of their
    surroundings and knows no depth, but nothing of certainty.  Power is how much two gene halves agree on the
    difference between a place and the places one width away, against the level."""
    entry = _open_scan_entry(f, s, deep, defer=False)
    return None if entry is None else (entry[0], entry[1], entry[2])


def _crest(w: np.ndarray, v: np.ndarray, i: int) -> float:
    """Width of the peak at i, between the widths looked at (parabola through three of them)."""
    u = 0.0
    if 0 < i < len(v) - 1 and min(v[i - 1], v[i + 1]) > 0.0:
        denom = float(v[i - 1] - 2.0 * v[i] + v[i + 1])
        if denom < -1e-12 * v[i]:
            u = float(np.clip(0.5 * (v[i - 1] - v[i + 1]) / denom, -0.5, 0.5))
    return float(w[i] * (STEP ** u))


def _worth(e: float, c: float) -> float:
    """What a width is worth as that of the cells: evidence times contrast (linear, zero exponents)."""
    return e * c


def _open_scan_entry(f: _Field, s: float, deep: bool, defer: bool = True):
    """One geometric support test for immediate and deferred evidence."""
    if not math.isfinite(s) or s <= 0.0 or s > max(f.Lx, f.Ly):
        return None
    L = _layers(f, s) if deep else 1
    if deep and L == 1:
        return None
    px = s / float(COARSE)
    h, w_px = _lattice_shape(f, px)
    if min(h, w_px) <= GRID * COARSE // 2:
        return None
    n_sites = ((h + GRID * COARSE - 1) // (GRID * COARSE)) * ((w_px + GRID * COARSE - 1) // (GRID * COARSE))
    sparse = hasattr(f.K, "volume_sample") and (L > 1 or n_sites > 4 * f.n)
    return f.summary(s, L, sparse, defer)


def _array_summary(f: _Field, s: float, L: int, sparse: bool, defer: bool):
    """Return evidence, contrast, power, a certified bound and the deferred solve."""
    # A deferred bound is defined on the pooled planar survey. Direct
    # observations and volume tapes use the requested physical layers.
    bounded = defer and not sparse and hasattr(f.K, "rate_bound")
    if sparse:
        tape = f.volume_tape(s, L, BLOCK, projected=True)
        if tape.size == 0:
            return None
        top, contrast = float(tape.top), float(tape.contrast)
        _, sums, _ = tape.survey()
    else:
        U, D, N, some, top, contrast, sums, _ = f.votes_pooled(s, 1 if bounded else L, survey=True)
        if not some.any():
            return None
    n_occ = int(tape.size) if sparse else int(some.sum())
    if n_occ * (BLOCK ** 2) < POPULATION:
        return None
    swell, stock = math.fsum(sums[:, 5]), math.fsum(sums[:, 6])
    power = swell / stock if stock > 0.0 else 0.0
    c_val = max(float(contrast), 0.0)
    if not bounded:
        if sparse:
            ev = _tissue_volume(tape, f.K, f.threads, summary=True)[1]
        else:
            ev = _tissue(f.K, U, D, N, some, threads=f.threads, save=False, pooled=True)[1]
        score = float(ev["log_e"]) / float(L)
        return [score, c_val, power, score, None]
    M = int(U.sum(dtype=np.int64)) + int(D.sum(dtype=np.int64)) + int(N.sum(dtype=np.int64))
    if M == 0:
        return [0.0, c_val, power, 0.0, None]
    need = 2.0 * math.log(max(M, 2))
    log_mu = math.log(MU)
    price = int(round(log_mu * NAT))
    rates = [(math.log(2.0 * r) / SHARED, math.log(2.0 * (1.0 - r)) / SHARED) for r in RATES]
    bounds = f.K.rate_bound(U, D, N, some, log_mu, rates, need, NAT, price, f.threads)
    ub = float(max(max(bounds), 0.0))
    if ub <= 0.0:
        return [0.0, c_val, power, 0.0, None]
    # Pack pooled votes (U+D+N <= 4) into 1 byte/site: 255 = unobserved, else U + 5*D + 25*N
    pack = (U + 5 * D + 25 * N).astype(np.uint8)
    pack[~some] = 255

    def _eval() -> float:
        m_some = pack != 255
        raw_p = np.where(m_some, pack, 0)
        u0 = (raw_p % 5).astype(np.int32)
        d0 = ((raw_p // 5) % 5).astype(np.int32)
        n0 = (raw_p // 25).astype(np.int32)
        return float(_tissue(f.K, u0, d0, n0, m_some, threads=f.threads, save=False, pooled=True)[1]["log_e"])

    return [None, c_val, power, ub, _eval]


def _scan_envelope(f: _Field, s: float) -> float:
    """Certified mathematical upper bound on dense 2D evidence at width s (max_r log(2r)/SHARED = 0.4814 < 0.5)."""
    if not math.isfinite(s) or s <= 0.0 or s > max(f.Lx, f.Ly):
        return 0.0
    px = s / float(COARSE)
    h = int((f.Ly + px) / px) + 1
    w_px = int((f.Lx + px) / px) + 1
    if min(h, w_px) <= GRID * COARSE // 2:
        return 0.0
    n_sites = ((h + GRID * COARSE - 1) // (GRID * COARSE)) * ((w_px + GRID * COARSE - 1) // (GRID * COARSE))
    return float("inf") if n_sites >= (1 << 31) else 0.5 * float(n_sites)


def _scan(f: _Field, deep: bool):
    """Certified branch-and-bound quarter-octave scan of widths (bit-exact to eager _scan; defers losing max-flow cuts)."""
    # entries[k] = [exact_e_or_None, contrast, power, upper_bound, eval_thunk_or_None]
    entries: dict[int, list] = {}
    first = f.gap
    while deep and _layers(f, first) == 1 and first <= f.depth:
        first *= STEP

    tail_open = True
    k_next = 0

    def open_k(k: int) -> bool:
        if k not in entries:
            ent = _open_scan_entry(f, first * STEP ** k, deep)
            if ent is None:
                return False
            entries[k] = ent
        return True

    def open_more() -> bool:
        nonlocal tail_open, k_next
        if not tail_open:
            return False
        if not open_k(k_next):
            tail_open = False
            return False
        k_next += 1
        return True

    def exact_e(k: int) -> float:
        ent = entries[k]
        if ent[0] is None:
            val = ent[4]()
            ent[0] = val
            ent[3] = val
            ent[4] = None
        return float(ent[0])

    def layers(s: float) -> int:
        return _layers(f, s) if deep else 1

    def risen(k: int) -> float:
        s = first * STEP ** k
        return entries[k][2] / math.sqrt(s) if 0.5 * f.gap <= s * (1.0 + 1e-9) and open_k(k) else -math.inf

    if deep:
        while open_more():
            pass

    def find_champion(max_k: int | None, rejected: set[int]) -> int | None:
        """Exact argmax of admissible evidence over all rungs with k <= max_k (ties broken toward smaller k)."""
        while True:
            best_k = None
            best_ub = -1.0
            for k_i in sorted(entries):
                if k_i in rejected:
                    continue
                if max_k is not None and k_i > max_k:
                    continue
                ub = entries[k_i][3]
                if ub > best_ub:
                    best_ub = ub
                    best_k = k_i
            cap = 0.0 if best_k is None else best_ub
            if tail_open and (max_k is None or k_next <= max_k) and _scan_envelope(f, first * STEP ** k_next) > cap:
                open_more()
                continue
            if best_k is None or cap <= 0.0:
                return None
            if entries[best_k][0] is None:
                exact_e(best_k)
                continue
            if entries[best_k][0] <= 0.0:
                return None
            s_k = first * STEP ** best_k
            if _spatial_ok(f, s_k, layers(s_k)):
                return best_k
            rejected.add(best_k)

    k_lo_ext = 0
    while True:
        rejected: set[int] = set()
        k_win = find_champion(None, rejected)
        if k_win is None:
            rungs = sorted(entries)
            w = np.array([first * STEP ** q for q in rungs], dtype=np.float64)
            return 0.0, 0.0, False, (w, np.zeros(w.size, dtype=np.float64))
        # Climb uphill in worth(e, c) from k_win — only materializing exact_e for visited neighbors!
        def worth_k(kq: int) -> float:
            if kq in rejected:
                return 0.0
            return _worth(exact_e(kq), entries[kq][1])

        cur = k_win
        while True:
            if cur + 1 == k_next and tail_open:
                open_more()
            cands = [q for q in (cur - 1, cur + 1) if q in entries]
            if not cands:
                break
            nxt = max(cands, key=worth_k)
            if worth_k(nxt) <= worth_k(cur):
                break
            cur = nxt
        # Ensure right neighbor of cur is opened if it exists so _crest parabola matches eager _scan bit-for-bit!
        if cur + 1 == k_next and tail_open:
            open_more()
        nb = [q for q in (cur - 1, cur, cur + 1) if q in entries]
        w_nb = np.array([first * STEP ** q for q in nb], dtype=np.float64)
        v_nb = np.array([worth_k(q) for q in nb], dtype=np.float64)
        s_crest = _crest(w_nb, v_nb, nb.index(cur))
        rungs = sorted(entries)
        if deep or cur > rungs[0] or first * STEP ** k_lo_ext <= 0.6 * f.gap:
            break
        k_lo_ext -= 1
        if not open_k(k_lo_ext):
            break

    # Exact ruler start: narrowest rung q with 4.0 * e[q] >= e[k_win] (only materialize rungs q <= k_win with 4.0 * ub[q] >= e_win!)
    e_win = exact_e(k_win)
    k_qtr = k_win
    for q in sorted(entries):
        if q >= k_win:
            k_qtr = k_win
            break
        if q in rejected:
            continue
        if 4.0 * entries[q][3] >= e_win:
            if 4.0 * exact_e(q) >= e_win:
                k_qtr = q
                break
    ruler = _walk(risen, first, float(first * STEP ** k_qtr))

    # Exact first-octave body check (STEP**4 == 2.0 exact octave -> integer rung k <= 4, preserving _spatial_ok moat check!)
    w_win = first * STEP ** k_win
    body = bool(k_win <= 4)
    if not body:
        body = find_champion(4, rejected) is not None

    # If body is still False, _scale() walks rungs in [w_win, s_crest] checking e > 0; materialize those rungs cleanly!
    if not body:
        while tail_open and first * STEP ** k_next <= s_crest:
            open_more()
        for q in sorted(entries):
            sq = first * STEP ** q
            if w_win <= sq <= s_crest and q not in rejected:
                exact_e(q)

    rungs = sorted(entries)
    w_out = np.array([first * STEP ** q for q in rungs], dtype=np.float64)
    e_out = np.array([0.0 if (q in rejected or entries[q][0] is None) else float(entries[q][0]) for q in rungs], dtype=np.float64)
    return s_crest, ruler, body, (w_out, e_out)

def _uphill(v: np.ndarray, i: int) -> int:
    """The peak reached from place i by always stepping to the higher neighbor."""
    while True:
        k = max((j for j in (i - 1, i + 1) if 0 <= j < len(v)), key=lambda j: v[j], default=i)
        if v[k] <= v[i]:
            return i
        i = k


def _rung(f: _Field, w: float) -> float:
    """The width of the ladder that is nearest to w."""
    return f.gap * STEP ** round(math.log(w / f.gap) / math.log(STEP))


def _walk(at: Callable[[int], float], unit: float, s: float) -> float:
    """From width s uphill to the nearest peak of at(k), on the ladder of widths unit * STEP ** k."""
    k = int(round(math.log(s / unit) / math.log(STEP)))
    while True:
        up = k - 1 if at(k - 1) >= at(k + 1) else k + 1
        if at(up) <= at(k):
            break
        k = up
    w = unit * STEP ** np.array([k - 1, k, k + 1], dtype=np.float64)
    return _crest(w, np.array([at(k - 1), at(k), at(k + 1)]), 1)


############################################################
def _retune(f: _Field, s: float, deep: bool) -> float:
    """From width s uphill to the nearest peak of worth, on the widths of the scan."""
    seen: dict[int, float] = {}

    def at(k: int) -> float:
        if k not in seen:
            r = _look(f, f.gap * STEP ** k, deep)
            seen[k] = 0.0 if r is None else _worth(*r[:2])
        return seen[k]

    return _walk(at, f.gap, s)


############################################################
def _array_passages(f: _Field, s: float, L: int):
    if f.gone.sheets:
        f = _part(f, ~f.gone.holds(f.Y, f.X))
    layer, px, h, w, k, kz = f.grid(s, COARSE, L)
    unit = _WEIGHT_SCALE if f.Wq.size else 1.0
    pairs, low, pieces = f.K.passes(
        f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny, px, h, w, L, k, kz, float(COARSE), unit, f.threads,
    )
    return pairs, low, pieces


def _apart(f: _Field, s: float, L: int) -> bool:
    """Do the hills seen at width s stand apart, as separate bodies do?

    A landscape, a density that rises and falls alike around a mean level, has no peak higher than twice that level,
    because density is never negative, and it hangs together at that level.  Separate bodies fall apart at half height.
    They are a population if the pieces left are as many as sixteen equal ones."""
    pairs, low, pieces = f.passages(s, L)
    return bool(2 * low > pairs and pieces >= POPULATION)


def _scale(f: _Field):
    """Width of the greatest evidence (0: no cells), the ruler, number of layers, and the scan.

    Cells show within the first octave, in discs of up to fifty molecules.  Where they hold so many molecules that the
    first octave looks inside them, they must stand apart instead, at some width where structure is certain."""
    s, ruler, body, scan = _scan(f, False)
    L = 1
    if f.Z is not None and s > 0.0:
        f.depth = _depth(f, s)
        if f.depth > 0.0:
            d, ruler_3d, body_3d, scan_3d = _scan(f, True)
            if d > 0.0:
                s, ruler, body, scan, L = d, ruler_3d, body_3d, scan_3d, _layers(f, d)
    if s > 0.0 and not body:
        w_sc, e_sc = scan
        w_lo = float(w_sc[int(np.argmax(e_sc))]) if e_sc.any() else s
        if _apart(f, s, L):
            body = True
        else:
            for q, eq in zip(w_sc, e_sc):
                qf = float(q)
                if eq > 0.0 and w_lo <= qf <= s:
                    nq = _layers(f, qf) if L > 1 else 1
                    if _spatial_ok(f, qf, nq) and _apart(f, qf, nq):
                        body = True
                        break
    return (s if body else 0.0), ruler, L, scan


def _parts(n: int) -> list[slice]:
    return [slice(i, min(i + (1 << 18), n)) for i in range(0, n, 1 << 18)]


def _decreasing(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    pool: list[list[float]] = []
    for a, b in zip(y, w):
        pool.append([float(a), float(b), 1.0])
        while len(pool) > 1 and pool[-2][0] < pool[-1][0]:
            a2, b2, n2 = pool.pop()
            a1, b1, n1 = pool.pop()
            pool.append([(a1 * b1 + a2 * b2) / (b1 + b2), b1 + b2, n1 + n2])
    return np.concatenate([np.full(int(cnt), val, dtype=np.float64) for val, _, cnt in pool])


def _fades(far: np.ndarray, hit: np.ndarray, w: np.ndarray | None = None):
    m = np.zeros(FAR + 1, dtype=np.float64)
    y = np.zeros(FAR + 1, dtype=np.float64)
    for c in _parts(far.size):
        fc = far[c] + 1
        if w is None:
            m += np.bincount(fc, minlength=FAR + 2)[1:]
            y += np.bincount(fc, weights=hit[c], minlength=FAR + 2)[1:]
        else:
            wc = w[c]
            m += np.bincount(fc, weights=wc, minlength=FAR + 2)[1:]
            y += np.bincount(fc, weights=hit[c] * wc, minlength=FAR + 2)[1:]
    used = np.nonzero(m > 0.0)[0]
    chance = np.zeros(FAR + 2, dtype=np.float64)
    if used.size:
        chance[used] = _decreasing(y[used] / m[used], m[used])
    return used, m[used], chance




def _array_nuclear_pairs(f):
    inside = f.nuc >= 0
    who = f.nuc[inside].astype(np.int64)
    mass = None if f.mass is None else f.mass[inside]
    alone = float(who.size) if mass is None else float(np.dot(mass, mass))

    def pairs(label: np.ndarray) -> float:
        held = np.bincount(label, weights=mass)
        return float(np.dot(held, held)) - alone

    def visit(w, L):
        layer, px, h, w_px, kn, kz = f.grid(w, FINE, L)
        top = ((f.Y[inside] + 0.5 * px) / px).astype(np.int64) * w_px
        top += ((f.X[inside] + 0.5 * px) / px).astype(np.int64)
        if L > 1:
            top += layer[inside].astype(np.int64) * (h * w_px)
        f.K.climb(
            top, 2, f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny, px, h, w_px, L, kn, kz,
            float(FINE), 256 if L == 1 else 64, 44, f.threads,
        )
        peak, hill = f.K.distinct(top)
        both = f.K.distinct(who * peak.size + hill)[1]
        return pairs(both), pairs(hill)

    return pairs(who), visit


def _nuclear_width(f: _Field, s: float, deep: bool, narrow: float) -> Callable[[float], float]:
    """The width at which hills agree best with the nuclei (s, if no nucleus holds two molecules), given the share q
    of all nuclei that is known.  It is looked for from `narrow` on.

    Two molecules of one nucleus should stand on one hill, and two that stand on one hill should be of one nucleus.
    Narrow hills break nuclei up and wide ones merge them.  Where both agreements are best together depends on the size
    of the nuclei and on how far they lie apart, but neither on the depth of the data nor on the genes.  Of the pairs
    that a hill merges only those are seen whose two nuclei are both given: one in q for every pair within a nucleus."""
    own, visit = f.nuclear_pairs()
    if own <= 0.0 or f.core <= 0.0:
        return lambda q: s
    seen: dict[int, tuple[float, float]] = {}

    def at(k: int, q: float) -> float:
        if k not in seen:
            w = f.gap * STEP ** k
            seen[k] = (0.0, 0.0)
            # Smoothed by less than half their spacing, single molecules are hills.
            if 0.5 * f.gap <= w <= max(f.Lx, f.Ly):
                L = _layers(f, w) if deep else 1
                seen[k] = visit(w, L)
        same, hills = seen[k]
        return 2.0 * same / (own + same + (hills - same) / q)

    return lambda q: _walk(lambda k: at(k, q), f.gap, narrow)


############################################################
def _own_share(peak: np.ndarray, hill: np.ndarray, level: np.ndarray, rims: tuple[np.ndarray, ...]) -> np.ndarray:
    """How much of the density around every molecule is its own hill's?

    A hill rises from the level at which it meets its neighbors.  What lies below that level is there without it."""
    at, seen, total = rims
    at = np.searchsorted(peak, at)
    seen = np.bincount(at, weights=seen, minlength=peak.size)
    low = np.bincount(at, weights=total, minlength=peak.size) / np.where(seen > 0.0, seen, 1.0)
    share = np.empty(hill.size, dtype=np.float32)
    for c in _parts(hill.size):
        # In steps of 2^-20 sums are exact, whatever the order of the molecules.
        lv = level[c].astype(np.float64)
        share[c] = np.where(lv > 0.0, np.rint(np.maximum(1.0 - low[hill[c]] / np.maximum(lv, 1e-30), 0.0) * 1048576.0) / 1048576.0, 0.0)
    return share


############################################################
def _places_of(peak: np.ndarray, layer: int, row: int, px: float, s: float) -> np.ndarray:
    """Where the tops of the hills lie, from the numbers of their pixels."""
    return np.column_stack([peak % layer // row * px, peak % row * px, peak // layer * s]).astype(np.float64)


def _suspected(level: np.ndarray, tall: np.ndarray, share: np.ndarray) -> np.ndarray:
    """How much of the RNA around a molecule may lie between the cells?  In steps of 1 / GRAIN.

    Seen through a blur, a cell fills at most as much of the surroundings of a place as its hill is high there.  RNA that lies
    between the cells fills the rest, and is no denser than the level at which the hill meets its neighbors."""
    return np.rint((1.0 - level.astype(np.float64) / tall) * (1.0 - share.astype(np.float64)) * GRAIN).astype(np.int32)


def _stretches(n: int, step: int, ends, near: np.ndarray, ask: np.ndarray):
    """The hills in parts, and with each part the stretches of molecules in which these hills and those around them lie."""
    if ends is None:
        yield [(0, n)], ask
        return
    first, last = ends
    ask = ask[np.argsort(first[ask], kind="stable")]
    for some in np.split(ask, np.nonzero(np.diff(first[ask] // step))[0] + 1):
        need = np.union1d(some, near[some])
        need = need[need >= 0]
        need = need[np.argsort(first[need], kind="stable")]
        start, stop = first[need], np.maximum.accumulate(last[need]) + 1
        apart = np.nonzero(start[1:] > stop[:-1])[0]
        yield list(zip(start[np.r_[0, apart + 1]].tolist(), stop[np.r_[apart, need.size - 1]].tolist())), some


def _confirmed(missing: np.ndarray, most: np.ndarray) -> tuple[float, float]:
    """How much of what is suspected to be foreign do the genes confirm?  The mean over all answers, and how far they spread.

    Before the genes are asked, every answer from nothing to all is as likely as any other.  All hills together give one, and
    how much they differ from it tells how sure it is (Student).  Where genes do not tell cells apart, one half remains."""
    t, likely, n, whole = np.arange(GRAIN + 1) / GRAIN, np.ones(GRAIN + 1), most.size, float(most.sum())
    if n > 1 and whole > 0.0:
        seen = float(missing.sum()) / whole
        error = max(math.sqrt(float(((missing - seen * most) ** 2).sum()) * n / (n - 1)) / whole, 1.0 / GRAIN)
        doubt = np.log1p(((t - seen) / error) ** 2 / (n - 1))
        likely = np.exp(-0.5 * n * (doubt - doubt.min()))
    likely /= likely.sum()
    share = round(float((likely * t).sum()) * GRAIN) / GRAIN  # the last bits of an exponential depend on the processor
    return share, math.sqrt(max(float((likely * (t - share) ** 2).sum()), 0.0))


def _least(own: np.ndarray, mass: np.ndarray) -> float:
    """The least chance to be the cell's with which a molecule is called: as long as that raises the F1 to be expected.

    One more molecule neither raises nor lowers it if its chance is half of the F1.  From all molecules on, the bar rises until
    it is half of the F1 it gives.  A chance of one half or more is never below it."""
    hit, bar = own * mass, 0.0
    whole = float(hit.sum())
    while True:
        on = own >= bar
        new = float(hit[on].sum()) / max(float(mass[on].sum()) + whole, 1e-300)
        if not new > bar:
            return bar
        bar = new


def _between(K, n: int, rows, ends, top: np.ndarray, alive: np.ndarray, held: np.ndarray, threads: int) -> tuple[np.ndarray, dict[str, float]]:
    """RNA that lies between the cells.  Returns for every step of suspicion the chance that a molecule is its cell's, or -1 where
    it is better left out, and what there is to tell.

    Low on a hill RNA is suspected to be foreign (`_suspected`), but no more than the genes confirm: it is the cell's as far as it
    is alike the core of its hill, and not that of the hills around.  Without genes that differ from cell to cell nothing is left
    out.  `rows` hands out molecules by their number, and `ends` tells the first and the last of every hill (None: take all)."""
    near = K.near_points(top, alive, AROUND, threads)
    ask = np.nonzero(near[:, 0] >= 0)[0]                  # one hill alone has none to be compared with
    missing, most = np.zeros((2, alive.size), dtype=np.float64)
    mass = np.zeros(GRAIN + 1, dtype=np.float64)
    for parts, some in _stretches(n, 1 << 21, ends, near, ask):
        here = [rows(i, j) for i, j in parts]
        here = here[0] if len(here) == 1 else [np.concatenate(v) for v in zip(*here)]
        missing[some], most[some], more = K.foreign_rna(*here, near, some, held, GRAIN, _WEIGHT_SCALE if here[-1].size else 1.0, threads)
        mass += more
    share, spread = _confirmed(missing[ask], most[ask])
    own = 1.0 - share * np.arange(GRAIN + 1) / GRAIN
    own[own < _least(own, mass)] = -1.0
    return own, dict(confirmed=share, spread=spread, left_out=float(mass[own < 0.0].sum() / max(float(mass.sum()), 1e-300)))


############################################################
def _tally(far: np.ndarray, v: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Sum of v over the molecules in every bin of distance (bin -1: not counted)."""
    out = np.zeros(FAR + 2, dtype=np.float64)
    for c in _parts(far.size):
        out += np.bincount(far[c] + 1, weights=v[c] if w is None else v[c] * w[c], minlength=FAR + 2)
    return out[1:]


############################################################
def _reach(used: np.ndarray, m: np.ndarray, chance: np.ndarray, doubt: float = DOUBT) -> tuple[float, float]:
    """Continuous distance (in s/8 units) around the nuclei to take, and the F1 to expect for cells with a nucleus.

    How far a cell goes is known within a factor only.  The reach is the continuous crossing where falling short and
    going too far by that factor cost the same, eliminating discrete bin-snapping under float32 rounding."""
    n = int(used[-1]) + 1
    hit = np.zeros(n + 1, dtype=np.float64)
    taken = np.zeros(n + 1, dtype=np.float64)
    hit[used + 1] = chance[used] * m
    taken[used + 1] = m
    hit, taken = np.cumsum(hit), np.cumsum(taken)
    if hit[-1] <= 0.0:
        return 0.0, 0.0
    F = 2.0 * hit / (taken + hit[-1])
    k = np.arange(n + 1, dtype=np.float64)
    glo = np.interp(k / doubt, k, F)
    ghi = np.interp(k * doubt, k, F)
    g = np.minimum(glo, ghi)
    best = int(np.argmax(g))
    r_cont = float(best)
    diff = glo - ghi
    for j in (best - 1, best):
        if 0 <= j < n and diff[j] <= 0.0 <= diff[j + 1] and diff[j + 1] > diff[j]:
            r_cont = float(j) + float(-diff[j] / (diff[j + 1] - diff[j]))
            break
    else:
        if 0 < best < n:
            denom = float(g[best - 1] - 2.0 * g[best] + g[best + 1])
            if denom < 0.0:
                r_cont = float(best) + float(np.clip(0.5 * (g[best - 1] - g[best + 1]) / denom, -0.5, 0.5))
    return r_cont, float(np.interp(r_cont, k, F))




############################################################
def _add_at(sums: np.ndarray, at: np.ndarray, v: np.ndarray | None = None) -> None:
    """Adds to `sums`, at the places `at`, what `v` holds, or else one for each."""
    if at.size:
        low = int(at.min())
        more = np.bincount(at - low, weights=v)
        sums[low:low + more.size] += more


def _square(x: np.ndarray, y: np.ndarray, side: float, rows: int, cols: int) -> np.ndarray:
    """In which square of a board places lie, counted row by row."""
    row, col = (np.minimum((v / side).astype(np.int64), m - 1) for v, m in ((y, rows), (x, cols)))
    return row * cols + col


def _lessons(lead: np.ndarray, know: np.ndarray) -> np.ndarray:
    """What genes teach about lying in a nucleus: log odds, for every place of a square in its block and every gene.

    `lead` tells how many more of a gene's molecules lie inside than their squares let expect, and `know` the variance of that.  A
    square learns from all places of the blocks but its own and those next to it, because tissue reaches across a border.  How far
    genes truly differ is told by pairs of molecules of one gene in different places, so chance does not add to it."""
    a = np.arange(8)
    beside = np.isin((a - a[:, None]) % 8, (0, 1, 7))
    far = 1.0 - np.kron(beside, beside)
    up, whole = far @ lead, far @ know
    pairs, most = ((s * s - far @ (v * v)).sum(axis=1) for s, v in ((up, lead), (whole, know)))
    doubt = np.where((pairs > 0.0) & (most > 0.0), most / np.where(pairs > 0.0, pairs, 1.0), np.inf)
    return np.rint(up / (whole + doubt[:, None]) * 4096.0) / 4096.0


def _foretold(f, side: float, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """How far do genes foretell who lies in a nucleus?  For every square: how far they do, the variance of that, and its mass.

    Every square is compared with itself only.  Nuclei are cut where squares end: then genes foretell nothing, on the average, of
    nuclei that lie anywhere, whatever the tissue looks like."""
    mass, within = np.zeros((2, rows * cols), dtype=np.float64)
    genes = 0
    for x, y, _, gene, nuc, w in f.blocks():
        at, k = _square(x, y, side, rows, cols), nuc >= 0
        genes = max(genes, int(gene.max()) + 1)
        _add_at(mass, at, w)
        _add_at(within, at[k], None if w is None else w[k])
    share = within
    share /= np.maximum(mass, 1e-300)                            # of the molecules of a square, inside of nuclei
    # Sums of whole 4096ths do not depend on their order.
    usual, loose = (np.rint(v * 4096.0).astype(np.float32) / np.float32(4096.0) for v in (share, share * (1.0 - share)))
    block = np.add.outer(*((np.arange(m) % 8 * k).astype(np.uint8) for m, k in ((rows, 8), (cols, 1)))).ravel()

    def entry(at: np.ndarray, gene: np.ndarray) -> np.ndarray:
        """The place of a square in its block of 8 by 8, and the gene, in one number."""
        return block[at].astype(np.int64) * genes + gene

    lead, know = np.zeros((2, 64 * genes), dtype=np.float64)
    for x, y, _, gene, nuc, w in f.blocks():
        at = _square(x, y, side, rows, cols)
        for sums, v in ((lead, (nuc >= 0) - usual[at]), (know, loose[at])):
            _add_at(sums, entry(at, gene), v if w is None else v * w)
    del usual, loose
    score = _lessons(lead.reshape(64, genes), know.reshape(64, genes)).ravel()

    inside, all_, squares = np.zeros((3, rows * cols), dtype=np.float64)
    for x, y, _, gene, nuc, w in f.blocks():
        at, k = _square(x, y, side, rows, cols), nuc >= 0
        s = score[entry(at, gene)]
        v = s if w is None else s * w
        _add_at(inside, at[k], v[k])
        _add_at(all_, at, v)
        _add_at(squares, at, v * s)
    inside -= share * all_
    all_ *= all_
    all_ /= np.maximum(mass, 1e-300)
    squares -= all_
    squares *= share * (1.0 - share)
    return inside, np.maximum(squares, 0.0, out=squares), mass


def _own_middle(f, middle: np.ndarray, live: np.ndarray, reach2: float) -> np.ndarray:
    """What lies in the middle of every nucleus: how much of it is its own, less all else."""
    own, reach = np.zeros(middle.shape[1], dtype=np.float64), math.sqrt(reach2)
    cell = max(2.0 * reach, f.gap, f.Lx / 2048.0, f.Ly / 2048.0)
    for x, y, z, _, nuc, w in f.blocks():
        space = [x, y] if len(middle) == 2 else [x, y, (z * f.depth).astype(np.float32)]
        near = live[np.all([(m[live] >= v.min() - reach) & (m[live] <= v.max() + reach) for m, v in zip(middle, space)], axis=0)]
        if not near.size:
            continue
        X, Y, *Z = (np.concatenate((m[near].astype(np.float32), v)) for m, v in zip(middle, space))
        ids = np.concatenate((near.astype(np.int32), np.full(x.size, -1, dtype=np.int32)))
        nx, ny = int(float(X.max()) / cell) + 1, int(float(Y.max()) / cell) + 1
        start, order = f.K.cell_sort(X, Y, cell, nx, ny)
        depth = Z[0][order] if Z else np.empty(0, dtype=np.float32)
        d2, who = f.K.nearest(X[order], Y[order], depth, ids[order], np.ones(ids.size, dtype=np.bool_), start, cell, nx, ny, False, f.threads)
        core = (d2 <= reach2) & (order >= near.size)
        whose, at = who[core], order[core] - near.size
        _add_at(own, whose, np.where(nuc[at] == whose, 1.0, -1.0) * (1.0 if w is None else w[at]))
    return own


def _where_true(K, told: np.ndarray, sure: np.ndarray, seen: np.ndarray, price: float, own) -> tuple[np.ndarray, float]:
    """The squares where the lesson holds, and the evidence for them beyond its price.

    Every square gets a likelihood ratio: the lesson holds there as strongly as in the whole region, or not at all.  The error of
    a sum is measured from the squares, each taken with those next to it, so neighbours that say the same count once; it is never
    less than if every molecule spoke for itself.  The likeliest region is found exactly, at the usual price for its border.  Every
    piece of it, and every piece left out, must be worth `price` more than its border, and in `own()`, asked only if needed, most
    of what lies in the middle of its nuclei must be their own.  Squares without a nucleus say nothing, but they connect; those
    that are not `seen` hold nothing at all."""
    shape, total = seen.shape, float(sure.sum())

    def around(v: np.ndarray) -> np.ndarray:
        """Sums over every square and the eight next to it."""
        for _ in range(2):
            v = np.pad(v, ((1, 1), (0, 0)))
            v = (v[:-2] + v[1:-1] + v[2:]).T
        return v

    def fit(region: np.ndarray) -> tuple[np.ndarray, float, float]:
        """What every square is worth if the lesson holds as strongly as in this region, the error of that, and as how many
        places the squares count."""
        k = max(float(told[region].sum()) / float(sure[region].sum()), 0.0)
        off = (told - k * region * sure).reshape(shape)
        alone = max(float((off * off).sum()), 1e-300)
        near = max(float((off * around(off)).sum()), alone)
        return k * told - 0.5 * k * k * sure, max(near / total, 1.0), total * total / float((sure * sure).sum()) * alone / near

    beta, region, before = math.log(MU), sure > 0.0, set()
    while region.tobytes() not in before:
        if not (sure[region] > 0.0).any():
            return np.zeros(shape, dtype=np.bool_), 0.0
        gain, error, _ = fit(region)
        nats = gain / (error if before else 1.0)                 # at first as if every molecule spoke for itself
        before.add(region.tobytes())
        nats = np.rint(np.clip(nats, -1000.0, 1000.0) * NAT).astype(np.int32).reshape(shape)
        region = K.region_cut(nats, seen, int(round(beta * NAT))).ravel()
    gain, error, places = fit(region)

    def worth(part: np.ndarray, sign: float) -> tuple[np.ndarray, np.ndarray]:
        """The connected pieces of a set of squares, and what each is worth beyond its price."""
        piece, parts = K.label_2d(part.reshape(shape))
        rim = np.zeros(parts + 1, dtype=np.float64)
        for a, b, c, d in ((piece[:, :-1], piece[:, 1:], seen[:, :-1], seen[:, 1:]), (piece[:-1], piece[1:], seen[:-1], seen[1:])):
            edge = ((a > 0) != (b > 0)) & c & d
            rim += np.bincount(np.maximum(a, b)[edge], minlength=parts + 1)
        piece = piece.ravel()
        nats = np.maximum(sign * np.bincount(piece, weights=gain / error, minlength=parts + 1), 0.0)
        nats = 0.5 * places * np.log1p(2.0 * nats / places) - beta * rim - price  # the error is known from so many places only
        nats[0] = 0.0
        return piece, np.maximum(nats, 0.0)

    piece, nats = worth(seen.ravel() & ~region, -1.0)
    region = region | ((piece > 0) & (nats[piece] == 0.0))
    piece, nats = worth(region, 1.0)
    if nats.any():
        nats[np.bincount(piece, weights=own(), minlength=nats.size) <= 0.0] = 0.0
    return (nats[piece] > 0.0).reshape(shape), float(nats.sum())


def _belong(f, deep: bool = False) -> tuple[np.ndarray, float]:
    """Which of the given nuclei belong together with the RNA, and the evidence for it.

    What genes teach in one part of the field about who lies in a nucleus has to come true elsewhere.  The field is a board of
    squares, and every square is tried with what squares farther away teach.  Nuclei that lie anywhere are told by no gene, however
    the RNA lies in clumps, is read twice or changes over the field.  How dense the RNA is does not count: it is no witness for
    nuclei drawn where it is dense.

    A square of three radii holds a nucleus with its surroundings.  Many small squares say more where data are deep, larger ones
    where they are thin or blurred, so boards of three sizes are tried.  The price is what chance brings, on any of the three,
    once in as many fields as there are molecules."""
    deep = deep and f.Z is not None
    space = lambda x, y, z: [x, y, (z * f.depth).astype(np.float32)] if deep else [x, y]
    many, middle, wide = np.zeros(f.seeds), np.zeros((3 if deep else 2, f.seeds)), np.zeros(3 if deep else 2)
    for x, y, z, _, nuc, _ in f.blocks():
        k = nuc >= 0
        _add_at(many, nuc[k])
        for m, v in zip(middle, space(x, y, z)):
            _add_at(m, nuc[k], v[k])
    middle /= np.maximum(many, 1.0)
    live = np.nonzero(many > 0.0)[0]
    for x, y, z, _, nuc, _ in f.blocks():
        k = nuc >= 0
        wide += [float(((v[k] - m[nuc[k]]) ** 2).sum()) for m, v in zip(middle, space(x, y, z))]
    wide /= max(float(many.sum()) - live.size, 1.0)
    radius = max(math.sqrt(2.0 * float(wide[0] + wide[1])), f.gap)  # of even discs, all nuclei together
    kept, best, core = np.zeros(f.seeds, dtype=np.bool_), 0.0, []

    def own() -> np.ndarray:
        if not core:                                             # nearer than their molecules are on the average
            core.append(_own_middle(f, middle, live, float(wide.sum())))
        return np.bincount(home, weights=core[0], minlength=rows * cols)

    for size in (3.0, 6.0, 12.0):
        side = float(size * radius)
        rows, cols = int(f.Ly / side) + 1, int(f.Lx / side) + 1
        if rows * cols > f.n:
            continue
        home = _square(middle[0], middle[1], side, rows, cols)
        told, sure, mass = _foretold(f, side, rows, cols)
        where, evidence = _where_true(f.K, told, sure, mass.reshape(rows, cols) > 0.0, math.log(3 * f.n), own)
        if evidence > best:
            kept, best = where.ravel()[home] & (many > 0.0), evidence
    return kept, best


def _vouched(f, rows: int, cols: int, step: int, px: float, deep: bool) -> tuple[np.ndarray, dict[str, Any]]:
    """The tissue where the RNA alone shows none: the given nuclei vouch for it, wherever they and the RNA belong together."""
    kept, told = _belong(f, deep)
    tissue = np.zeros((rows, cols), dtype=np.bool_)
    if told > 0.0:
        for x, y, _, _, nuc, _ in f.blocks():
            k = nuc >= 0
            k[k] = kept[nuc[k]]
            row, col = (np.minimum(((v[k] + 0.5 * px) / px).astype(np.int64) // step, m - 1) for v, m in ((y, rows), (x, cols)))
            tissue[row, col] = True
        tissue = _box_morph(tissue, 1, erode=False)
    return tissue, dict(votes=0, rate=0.5, need=math.log(3 * f.n), log_e=told, rate_tissue=0.5, nuclei=told)

############################################################
class _Ground:
    """Where tissue has been found: one sheet for every search, over even squares of its own side.

    A sheet is a mask over all squares, or the sorted numbers of those that hold tissue."""

    def __init__(self, sheets: tuple = ()) -> None:
        self.sheets: tuple[tuple[np.ndarray, int, int, float], ...] = tuple(sheets)

    def add(self, tissue, side: float) -> "_Ground":
        h, w = tissue.shape
        if isinstance(tissue, _VolumeMask):
            of = np.unique(tissue.keys % (h * w))
        else:
            of = _c_aligned(tissue, dtype=np.bool_)
        return _Ground(self.sheets + ((of, int(h), int(w), float(side)),))

    def holds(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.zeros(y.size, dtype=np.bool_)
        for c in _parts(y.size):
            yc, xc = y[c].astype(np.float64), x[c].astype(np.float64)
            for of, h, w, side in self.sheets:
                key = np.clip((yc / side).astype(np.int64), 0, h - 1) * w + np.clip((xc / side).astype(np.int64), 0, w - 1)
                if of.dtype == np.bool_:
                    out[c] |= of.reshape(-1)[key]
                elif of.size:
                    out[c] |= of[np.minimum(np.searchsorted(of, key), of.size - 1)] == key
        return out


def _part(f: _Field, keep: np.ndarray) -> _Field:
    """The field with some of its molecules only."""
    g = copy.copy(f)
    g.start, order = f.K.cell_sort(f.X[keep], f.Y[keep], f.side, f.nx, f.ny)
    g.X, g.Y, g.half = f.X[keep][order], f.Y[keep][order], f.half[keep][order]
    g.Z = None if f.Z is None else f.Z[keep][order]
    g.Wq = f.Wq[keep][order] if f.Wq.size else f.Wq
    g.w_f64 = None if f.w_f64 is None else f.w_f64[keep][order]
    g.n, g.gone = int(g.X.size), _Ground()
    return g


def _without(f: _Field, ground: _Ground) -> _Field | None:
    """The field without the places that `ground` holds, compacted to remaining molecules if a population remains."""
    gone = ground.holds(f.Y, f.X)
    keep = ~gone
    left = int(keep.sum())
    if left < 32:
        return None
    if f.nuc is not None:
        # A nucleus belongs to the part that holds most of its mass; fewer than POPULATION nuclei cannot form a new population.
        in_n = f.nuc >= 0
        w_in = None if f.mass is None else f.mass[in_n]
        held = np.bincount(f.nuc[in_n], weights=w_in, minlength=f.names.size)
        in_k = in_n & keep
        w_k = None if f.mass is None else f.mass[in_k]
        free = 2.0 * np.bincount(f.nuc[in_k], weights=w_k, minlength=f.names.size) > held
        if int(free.sum()) < POPULATION:
            return None
    g = copy.copy(f)
    g.gone, g.left = ground, left
    Xk, Yk = f.X[keep], f.Y[keep]
    g.gap = _spacing_and_dense_mask(f.K, Xk.astype(np.float64), Yk.astype(np.float64), f.threads)[0]
    g.start, ord_k = f.K.cell_sort(Xk, Yk, f.side, f.nx, f.ny)
    g.X, g.Y = Xk[ord_k], Yk[ord_k]
    g.order = f.order[keep][ord_k]
    g.gene = f.gene[keep][ord_k]
    g.half = f.half[keep][ord_k]
    g.Z = None if f.Z is None else f.Z[keep][ord_k]
    g.Wq = f.Wq[keep][ord_k] if f.Wq.size else f.Wq
    g.w_f64 = None if f.w_f64 is None else f.w_f64[keep][ord_k]
    g.mass = None if f.mass is None else f.mass[keep][ord_k]
    g.n = left
    if f.nuc is not None:
        number = np.where(free, np.cumsum(free) - 1, -1)
        nk = f.nuc[keep][ord_k]
        g.nuc = np.where(nk >= 0, number[np.maximum(nk, 0)], -1).astype(f.nuc.dtype)
        g.names = f.names[free]
        _r_g = np.hypot(g.spread(g.X), g.spread(g.Y))
        g.core = float(math.sqrt(2.0) * np.median(_r_g[_r_g > 0.0])) if np.any(_r_g > 0.0) else 0.0
    return g


def _support(f, s, L, nuclear):
    """Select the physical chart, without deciding how its values are stored."""
    r = dict(s=s, L=int(L), ev=None, hill=None)
    silent = s <= 0.0 and nuclear > 0.0 and f.nuc is not None
    if silent:
        s = r["s"] = nuclear
    if s <= 0.0:
        return r, None
    if nuclear > 0.0:
        s = r["s"] = _rung(f, s)
    pitch = s / float(COARSE)
    h, w = _lattice_shape(f, pitch)
    step = GRID * COARSE
    rows, cols = (h + step - 1) // step, (w + step - 1) // step
    if silent and rows * cols > 64 * max(f.n, 1):
        return r, None
    return r, (silent, rows, cols, step, pitch)


def _hills(f: _Field, s: float, L: int, nuclear: float = 0.0, wide: float = 0.0, need_rims: bool = False, lean: np.ndarray | None = None) -> dict[str, Any]:
    """The tissue at width s, and the hill every molecule climbs at the width of the cells: `wide`, or else the one that
    suits the given nuclei."""
    r, chart = _support(f, s, L, nuclear)
    if chart is None:
        return r
    silent_vouch, h_s, w_s, place_c, pitch = chart
    s = r["s"]
    rescue_nuc = nuclear > 0.0
    K = f.K
    n_sites = h_s * w_s
    if silent_vouch:
        tissue, r["ev"] = _vouched(f, h_s, w_s, place_c, pitch, L > 1)
    elif hasattr(K, "volume_sample") and (L > 1 or n_sites > 4 * f.n):
        tape_f = f.volume_tape(s, L, 1, projected=(L == 1))
        tissue, r["ev"] = _tissue_volume(tape_f, K, f.threads, summary=False)
        del tape_f
    else:
        up, dn, no, seen = f.votes(s, L)[:4]
        tissue, r["ev"] = _tissue(K, up, dn, no, seen, threads=f.threads, save=True, pooled=False)
        del up, dn, no, seen
    if not tissue.any():
        return r
    r["tissue"] = tissue

    planes = L

    def stand(wide: float) -> None:
        L = _layers(f, wide) if planes > 1 else 1
        # With nuclei, the pixels are those of the nearest width of the ladder: were they as exact as the width, a width that
        # differs by a trifle would redraw the borders of all hills.
        layer, px, h, w_px, k, kz = f.grid(wide, FINE, L, _rung(f, wide) / FINE if rescue_nuc else 0.0)
        hw = h * w_px

        def pixels() -> np.ndarray:
            at = ((f.Y + 0.5 * px) / px).astype(np.int64)
            at *= w_px
            at += ((f.X + 0.5 * px) / px).astype(np.int64)
            if L > 1:
                for c in _parts(f.n):
                    at[c] += layer[c].astype(np.int64) * hw
            return at

        def climb_map(at: np.ndarray, which: int) -> np.ndarray:
            K.climb(
                at, which, f.X, f.Y, layer, f.half, f.Wq, f.start,
                f.side, f.nx, f.ny, px, h, w_px, L, k, kz,
                wide / px, 256 if L == 1 else 64, 44, f.threads, *f.height(px, 1.0 if which == 2 else 0.5),
            )
            return at

        at = pixels()
        if nuclear > 0.0 or need_rims:
            r["rims"] = K.climb_rims(
                at, f.X, f.Y, layer, f.half, f.Wq, f.start,
                f.side, f.nx, f.ny, px, h, w_px, L, k, kz, wide / px, 256 if L == 1 else 64, f.threads, *f.height(px),
            )
        else:
            climb_map(at, 2)
        peak, hill = K.distinct(at)
        del at

        place = GRID * (s / px)
        row = ((peak % hw) // w_px / place).astype(np.int64)
        col = ((peak % hw) % w_px / place).astype(np.int64)
        if isinstance(tissue, _VolumeMask):
            if planes > 1:
                lo_z = ((planes - 1) // 2) % 2
                plane = np.minimum(((peak // hw + 0.5) * planes / L).astype(np.int64), planes - 1)
                plane = np.minimum((plane + 1 - lo_z) // 2, (planes - 1 - lo_z) // 2)
            else:
                plane = np.zeros_like(row)
            alive = tissue.lookup(plane, np.minimum(row, tissue.shape[0] - 1), np.minimum(col, tissue.shape[1] - 1))
        else:
            alive = tissue[np.minimum(row, tissue.shape[0] - 1), np.minimum(col, tissue.shape[1] - 1)]
        r.update(L=int(L), peak=peak, hill=hill, alive=alive, grid=(layer, px, h, w_px, k, kz), pixels=pixels, climb_map=climb_map)

    r["stand"] = stand
    if lean is not None:
        f.restore_weights()
        f.look_for_nuclei(lean, wide, _layers(f, wide) if planes > 1 else 1)
    stand(wide or nuclear or s)
    return r


def _lean(f: _Field, r: dict[str, Any], w: float) -> tuple[np.ndarray, dict[str, Any]]:
    """How much more often is every molecule's gene met inside a nucleus than around it?"""
    s, L = r["s"], r["L"]
    layer, px, h, w_px, k, kz = f.grid(s, COARSE, L)
    hill = np.where(r["alive"][r["hill"]], r["hill"], -1).astype(np.int32)
    n_hills = int(r["peak"].size)
    window = 4.0 * math.pi * COARSE ** 2 * (2.0 * math.sqrt(math.pi) if L > 1 else 1.0)
    lean, rounds, rise, share, spread = f.K.two_phases(
        f.X, f.Y, layer, f.half, f.Wq, f.gene, hill, f.start, f.side, f.nx, f.ny, px, h, w_px, L, k, kz,
        int(f.gene.max()) + 1, n_hills, window, (_WEIGHT_SCALE if f.Wq.size else 1.0), TIGHT, 1000, (256 if L == 1 else 64), f.threads,
    )
    info = dict(rounds=int(rounds), spread=float(spread), density_ratio=float(math.exp(rise)), share=float(share), bulge=0, cave=0)
    if spread <= 0.0:
        return lean, info
    bulge, cave = f.look_for_nuclei(lean, w, L)
    f.forget_nuclei()
    info.update(bulge=max(bulge, cave), cave=min(bulge, cave))
    if cave > bulge:
        lean, info["density_ratio"], info["share"] = -lean, 1.0 / info["density_ratio"], 1.0 - info["share"]
    return lean, info


def _places(f: _Field, nuc: np.ndarray, z: np.ndarray, step: float) -> np.ndarray:
    """How many places of an even grid lie at every distance from the nuclei, in steps.

    There are at most as many as molecules, half a width apart or more.  Far from all nuclei fewer are asked, and each one
    stands for more: where the distance doubles, so does the pitch of the grid, up to an eighth of the distance.  So the
    search for the nearest nucleus costs the same for every area."""
    deep = z.size == f.n
    zmin = float(z.min()) if deep and z.size else 0.0
    tall = float(np.ptp(z)) if deep and z.size else 0.0
    return f.K.places_rings(
        f.X, f.Y, z, nuc, f.start, f.side, f.nx, f.ny,
        f.Lx, f.Ly, zmin, tall, step, FAR, f.gone.sheets, f.threads,
    )

def _falling(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """v / w at every distance, or the nearest function to it that never rises."""
    on = np.nonzero(w > 0.0)[0]
    return np.interp(np.arange(FAR + 1), on, _decreasing(v[on] / w[on], w[on])) if on.size else np.ones(FAR + 1)


def _claimed(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """What is left of the chance p of a molecule to be of its nearest nucleus, if the next one claims it with chance q.

    Both cannot be right: p (1 - q) of p (1 - q) + q (1 - p) + (1 - p) (1 - q)."""
    both = 1.0 - p * q
    return np.where(both > 0.0, p * (1.0 - q) / np.maximum(both, 1e-300), 0.5)


def _nearest_two(f: _Field, hill: np.ndarray, home: np.ndarray, alive: np.ndarray, nuc: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, ...]:
    """The nearest and the next nucleus of every molecule with the squared distances to them, and the molecules that stand
    for the nuclei."""
    seed = nuc
    if f.mass is not None:
        # Less than one record of usual weight is no nucleus: it stands for none on a hill that is not the nucleus's home.
        at = np.nonzero(nuc >= 0)[0]
        if at.size:
            _, of = np.unique(nuc[at].astype(np.int64) * alive.size + hill[at], return_inverse=True)
            less = np.bincount(of, weights=f.mass[at])[of] < np.median(f.mass)
            seed = nuc.copy()
            seed[at[less & (hill[at] != home[nuc[at]])]] = -1
    d2, who = f.nearest(z, alive[hill], nuc_override=seed)
    return (d2, who, *f.K.next_nearest(f.X, f.Y, z, seed, alive[hill], who, f.start, f.nx, f.ny, f.threads), seed)


def _unexplained(f: _Field, step: float, hill: np.ndarray, home: np.ndarray, near: tuple[np.ndarray, ...], told: np.ndarray) -> np.ndarray:
    """How far every molecule is in doubt, by its distance, to be of the cell of the nearest nucleus of another hill."""
    d2, who, d2_next, after = near[:4]
    mine = (who >= 0) & (hill == home[np.maximum(who, 0)])
    there = np.where(mine, after, who) >= 0
    d = np.sqrt(np.where(there, np.where(mine, d2_next, d2), 0.0)) / step
    # In steps so fine that no sum depends on the order of the molecules.
    return np.concatenate([np.rint((1.0 - told) * 2.0**24) / 2.0**24, np.array([1.0], dtype=np.float64)])[np.where(there, np.minimum(d, float(FAR)), FAR + 1).astype(np.int16)]


def _by_genes(f: _Field, mass: np.ndarray, hill: np.ndarray, own: np.ndarray, inner: np.ndarray, given: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """How many times likelier a whole cell makes the genes of every hill than a cell without its nucleus.

    Both are learned within the given cells, so that kinds of cells do not matter, and for every given cell without
    itself.  A gene speaks only as far as given cells hold it.  And a hill of a kind that they do not show says nothing:
    the share of its molecules that given cells would hold is the chance that its kind is known."""
    nh = given.size
    h, g, all_, bare = f.K.hill_genes(f.gene, np.where(own, hill, -1).astype(np.int32), inner, mass, nh, f.threads)
    of_hill = lambda v: np.bincount(h, weights=v, minlength=nh)
    n, n_bare = of_hill(all_), of_hill(bare)
    b = bare * given[h]
    e = all_ * given[h] * (n_bare / np.maximum(n, 1e-300))[h]  # the whole cell, by as many molecules
    A, B, E, K = (np.bincount(g, weights=v) for v in (all_, b, e, all_ * given[h]))
    trust = np.minimum((K + 1.0) / (K.sum() + K.size) / ((A + 1.0) / (A.sum() + A.size)), 1.0)
    w = trust[g] * np.log((E[g] - e + 1.0) / (B[g] - b + 1.0))
    sign = of_hill(w * all_)
    sign /= 1.0 + n / _witnesses(sign[seen], of_hill(w * bare)[seen], n[seen], n_bare[seen])
    known = of_hill(trust[g] * all_) / np.maximum(n, 1e-300)
    return 1.0 - known + known * np.exp(np.clip(sign, -700.0, 700.0))


def _witnesses(whole: np.ndarray, bare: np.ndarray, n_whole: np.ndarray, n_bare: np.ndarray) -> float:
    """How many molecules of one cell are as good as independent witnesses.

    The sign of n independent molecules is their log likelihood ratio.  But every cell has a composition of its own, so
    beyond some number more molecules of the same cell tell nothing new: the evidence is sign / (1 + n / witnesses).  Whole
    cells against the same cells without their nuclei show which number is the likeliest."""
    v, n = np.r_[whole, -bare], np.r_[n_whole, n_bare]
    if not n.size:
        return 1.0
    some, seen = max(float(np.median(n)), 1e-300), {}

    def at(k: int) -> float:
        if k not in seen:
            seen[k] = float((math.log(2.0) - np.logaddexp(0.0, -v / (1.0 + n / (some * STEP ** k)))).sum())  # better than a coin
        return seen[k]

    return _walk(at, some, some)


def _falls(rank: np.ndarray, n: int, k: int) -> np.ndarray:
    """A law on the ranks 0 .. n that falls evenly and ends after the first k."""
    return np.maximum(2.0 * (n + 1) / k * (1.0 - (rank + 0.5) / k), 0.0)


def _more(rank: np.ndarray, n: int, v: np.ndarray) -> np.ndarray:
    """The sum of v times each of the laws `_falls` with k = 1 .. n + 1."""
    k = np.arange(1, n + 2, dtype=np.float64)
    few, far = (np.cumsum(np.bincount(rank, weights=q, minlength=n + 1)) for q in (v, (rank + 0.5) * v))
    return 2.0 * (n + 1) / k * (few - far / k)


def _mixed(rank: np.ndarray, like: np.ndarray, n: int, others: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Chance that each unseeded hill is a missing cell, and the mixture density at every hill.

    A cell takes each of the ranks 0 .. n among the given ones alike, and is `like` times likelier by its genes.  Pieces of
    cells are the rarer the higher the rank, less and less so, and none stand above all given cells: a mixture of laws that
    fall evenly (`_falls`).  `others` tell how likely further kinds make every hill.  In every round, all laws that would add
    most among their neighbours join those in use, and the shares of all are set anew (Newton's method, no share below
    zero), until nothing makes the mixture likelier (Wang 2007)."""
    S = np.column_stack([like, *others])
    m, many, top = S.shape[1], float(rank.size), 2.0 * (n + 1)
    ends, middle = np.arange(1, n + 2, dtype=np.float64), np.arange(n + 1) + 0.5
    upto = lambda v: np.cumsum(np.bincount(rank, weights=v, minlength=n + 1))

    def mixture(ks: np.ndarray, w: np.ndarray) -> np.ndarray:
        level, slope = (np.bincount(ks, weights=w[m:] / v, minlength=n + 2)[::-1].cumsum()[::-1][1:] for v in (ends[ks - 1], ends[ks - 1] ** 2))
        return top * np.maximum(level - middle * slope, 0.0)[rank] + S @ w[:m]

    worth = lambda f, w: float(np.log(f).sum()) - many * float(w.sum())
    ks, w = np.array([n + 1]), np.full(m + 1, 1.0 / (m + 1))
    f = mixture(ks, w)
    now, was, lack, blur = worth(f, w), -np.inf, np.inf, 1e-12 * many
    while True:
        u = 1.0 / f
        adds, more = _more(rank, n, u) - many, S.T @ u - many
        lack, last = max(float(adds.max()), float(more.max())), lack
        if lack <= blur or (lack >= last and now <= was + blur):  # as good as numbers of 64 bits can tell
            break
        was = now
        peak = np.nonzero((adds > 0.0) & (adds >= np.r_[-np.inf, adds[:-1]]) & (adds > np.r_[adds[1:], -np.inf]))[0] + 1
        new = np.r_[ks, peak[~np.isin(peak, ks)]]
        w = np.r_[w, np.zeros(new.size - ks.size)]
        # Second derivatives: of two laws, from sums over the ranks of the one that ends first.
        u2, inv, H = u * u, 1.0 / new, np.empty((w.size, w.size))
        few, far, far2 = (upto(u2 * v) for v in (1.0, rank + 0.5, (rank + 0.5) ** 2))
        first = np.minimum(new[:, None], new[None]) - 1
        H[m:, m:] = top * top * inv[:, None] * inv * (few[first] - (inv[:, None] + inv) * far[first] + inv[:, None] * inv * far2[first])
        for k in range(m):
            v = u2 * S[:, k]
            H[k, :m], H[k, m:] = S.T @ v, top * inv * (upto(v)[new - 1] - inv * upto(v * (rank + 0.5))[new - 1])
            H[m:, k] = H[k, m:]
        slope = np.r_[more, adds[new - 1]]
        go = _at_least_none(H, slope + H @ w, w) - w
        rise, t = float(np.dot(slope, go)), 1.0
        while True:
            to = np.maximum(w + t * go, 0.0)
            f_to = mixture(new, to)
            then = worth(f_to, to) if f_to.min() > 0.0 else -np.inf
            if then >= now + 0.1 * t * rise - blur or t < 1e-6:
                break
            t *= 0.5
        keep = to[m:] > 0.0
        ks, w, f, now = new[keep], np.r_[to[:m], to[m:][keep]], f_to, then
    return w[0] * like / f, f


def _at_least_none(H: np.ndarray, b: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The x without negative parts that makes x H x / 2 - b x least, from a start (Lawson and Hanson's active sets)."""
    size = 1.0 / np.sqrt(np.maximum(np.diag(H), 1e-300))
    H, b, x = H * size[:, None] * size + 1e-10 * np.eye(b.size), b * size, x / size
    on = x > 0.0
    for _ in range(20 * b.size + 20):
        if on.any():
            z = np.zeros(b.size)
            z[on] = np.linalg.solve(H[np.ix_(on, on)], b[on])
            low = on & (z <= 0.0)
            if low.any():
                t = x[low] / np.maximum(x[low] - z[low], 1e-300)
                x = x + float(t.min()) * (z - x)
                on[np.nonzero(low)[0][t <= t.min()]] = False
                x[~on] = 0.0
                continue
            x = z
        lack = np.where(on, -np.inf, b - H @ x)
        k = int(np.argmax(lack))
        if not lack[k] > 1e-9 * max(float(np.abs(b).max()), 1e-300):
            break
        on[k] = True
    return x * size


def _missing_probability(K, threads, top, mass_hill, tall, like, alone, free, chance):
    n = int(alone.sum())
    # Depth and tissue differ from place to place: what a hill holds and how high it is count against the given cells around.
    ids = np.r_[np.nonzero(alone)[0], free]
    v = np.column_stack([mass_hill, tall])
    v = v[ids] / np.maximum(K.near_mean(top, v, alone, ids, POPULATION, threads), 1e-300)
    place = lambda u: np.searchsorted(np.sort(u[:n]), u, side="left")
    light = place(v[:, 0])
    faint, light = place(np.maximum(light, place(v[:, 1])))[n:], light[n:]
    price = math.log(n + 1) + 0.5 * math.log(free.size)  # of one more law: how far it goes, and its share
    laws, answers, worth = [], [], []
    while len(worth) < 2 or worth[-1] > worth[-2]:
        told, f = _mixed(light, like, n, laws)
        answers.append(told)
        worth.append(float(np.log(f).sum()) - price * len(laws))
        laws.append(like * _falls(faint, n, int(np.argmax(_more(faint, n, like / f))) + 1))  # the one that would add most
    weight = np.exp(np.array(worth) - max(worth))
    chance[free] = np.average(answers, axis=0, weights=weight)
    return chance, n


def _unstained(f: _Field, step: float, top: np.ndarray, hill: np.ndarray, home: np.ndarray, living: np.ndarray, alive: np.ndarray, nuc: np.ndarray, near: tuple[np.ndarray, ...], told: np.ndarray, tall: np.ndarray) -> tuple[np.ndarray, int]:
    """The chance of every hill to be a cell whose nucleus is not given, and how many given cells have a hill of their own.

    A hill without a given nucleus is a cell, a piece of one, or background.  Cells are like the given ones around them: each
    is as likely to hold more than none of them, or more than all, of what no other nucleus explains; and their genes show a
    nucleus.  Pieces hold little of that and have the genes of a cell without its nucleus.  Background has genes of all
    kinds, those of nuclei too, but it is faint: light and thin at once.  Whether there is any, and how many laws describe
    it, is not known: all answers are weighed by their evidence (Schwarz)."""
    chance = np.zeros(alive.size, dtype=np.float64)
    many = np.bincount(home[living], minlength=alive.size)
    given, free = many > 0, np.nonzero(alive & (many == 0))[0]
    alone = many == 1 if np.count_nonzero(many == 1) > 1 else given
    n = int(alone.sum())
    if not free.size:
        return chance, n
    inside = nuc >= 0
    inner = inside & (hill == home[np.maximum(nuc, 0)])
    own = alive[hill] & (inner | ~inside)  # what lies in the nucleus of another hill's cell is of that cell
    seen = alone & (np.bincount(hill[inner], minlength=alive.size) > 0) & (np.bincount(hill[own & ~inside], minlength=alive.size) > 0)
    # Of every hill, only what no nucleus of another one explains tells whether it is a cell, by its mass and by its genes.
    mass = _unexplained(f, step, hill, home, near, told)
    mass = mass if f.mass is None else mass * f.mass
    like = _by_genes(f, mass, hill, own, inner, given, seen)[free]
    mass_hill = np.bincount(hill[own], weights=mass[own], minlength=alive.size)
    return _missing_probability(f.K, f.threads, top, mass_hill, tall, like, alone, free, chance)


def _bridge(f: _Field, nuc: np.ndarray, living: np.ndarray, z: np.ndarray) -> float:
    """Half the way over which nuclei hold together (`nuclear_bridge_half`)."""
    ids, on = np.nonzero(living)[0], nuc >= 0
    if ids.size < 2:
        return 0.0
    of, w = nuc[on], None if f.mass is None else f.mass[on]
    tally = lambda v: np.bincount(of, weights=v if w is None else w * v, minlength=living.size)
    many = np.maximum(np.bincount(of, weights=w, minlength=living.size).astype(np.float64), 1.0 if w is None else 1e-9)
    mid = [tally(v[on]) / many for v in (f.X, f.Y, z) if v.size]
    far = [(v[on] - m[of]) ** 2 for v, m in zip((f.X, f.Y, z), mid)]
    wide = tally(far[0] + far[1]) + (tally(far[2]) if z.size else 0.0)
    cx, cy, cz = (*(m[ids] for m in mid), np.empty(0, dtype=np.float64))[:3]
    return float(f.K.nuclear_bridge_half(cx, cy, cz, np.sqrt(wide[ids] / many[ids]), f.threads))


def _radial(step, bridge, missing, base, m, same, hits, mistaken, extra):
    """Infer reach and the entire distance posterior from measured histograms."""
    used = np.nonzero(m > 0.0)[0]
    m = m[used]
    # The nucleus itself tells how much of a cell's own density the hills show.
    own = np.minimum(same[used] / np.maximum(m, 1e-9) / max(base, 1e-9), 1.0)
    kept = np.clip(1.0 - missing * mistaken / np.maximum(hits, 1e-9), 0.0, 1.0)
    chance = np.zeros(FAR + 1, dtype=np.float64)
    told = chance.copy()
    reach, doubtful, best = 0.0, 0.0, 0.0
    places = None
    if used.size:
        chance[used] = _decreasing(own * kept[used], m)
        reach, best = _reach(used, m, chance)
        doubtful = max(reach, min(float(FAR), float(bridge / step)))
        # At least, cells hold what rises above the rims of their own hills.  At most, they hold all that does not rise above
        # the rims of other hills.
        at = np.arange(FAR + 1)
        least = np.interp(at, used, chance[used], right=0.0)
        other, places, around, against = extra()
        others = other[used]
        most = np.maximum(np.interp(at, used, _decreasing(1.0 - others / m, m)), least)
        # How far a cell goes is doubtful.  But it ends where nothing more is to be gained by any of three readings: by the
        # least, by the most, and by the density around the nuclei, of which that is the cell's which stands above the density
        # where the doubt ends.  Hills alone would end a cell at the first dense spot inside of it, and density alone would end
        # it at its nucleus where cells are packed.
        density = _falling(around, places)

        def above(end: float) -> np.ndarray:
            """How much of the density at every distance stands above the density just before the end."""
            return np.maximum(1.0 - density[min(FAR, max(int(math.ceil(end)), 1) - 1)] / np.maximum(density, 1e-300), 0.0)

        reach = min(doubtful, max(_reach(used, m, v, 1.0)[0] for v in (least, most, above(doubtful))))
        # The chance told is midway between least and most; or, if that is more, the part of the density that stands above
        # the density at the reach.  Of the most and of the density the nearest nucleus gets as much as it has of the hits on
        # the hills of given nuclei, without the hits that missing nuclei explain.  If the least ends before the reach, it is
        # drawn out to it.  Without any chance, nothing is taken.
        nearest = _falling(hits, hits + against) * _falling(hits * kept, hits)
        most = np.maximum(nearest * most, least)
        least = np.interp(at * min(np.count_nonzero(least > 0.0) / (reach + 1.0), 1.0), at, least)
        vis = min(max(base, 0.0), 1.0)
        told = np.minimum.accumulate(np.maximum(vis * least + (1.0 - vis) * most, nearest * above(reach)))
        reach = min(reach, float(np.count_nonzero(told > 0.0)))
    return dict(chance=chance, told=told, reach=reach, doubtful=doubtful, best=best, missing=missing, base=base, m=m, used=used, places=places)


def _around(f: _Field, s: float, hill, home, alive, held, share, nuc, living, z, bridge: float, near: tuple[np.ndarray, ...], apart=None, known=None, places=None) -> dict[str, Any]:
    """The nearest nucleus of every molecule, the chance to be of its cell by the distance, and how far to go.

    A molecule at some distance is of its nearest nucleus as often as it stands on that nucleus's hill, less what the
    hill holds of other things.  A law that is known already is taken over; only the nuclei are new."""
    live = alive[hill]
    inside = nuc >= 0
    step = s / 8.0
    # The next nucleus of every molecule: were its own missing, the molecule would seem to be of that cell.
    d2, who, d2_next, after, seed = near
    live = live & (who >= 0)
    far = np.where(live & ~inside, np.minimum(np.sqrt(np.where(live, d2, 0.0)) / step, float(FAR)), -1.0).astype(np.float32)
    far2 = np.where((after >= 0) & live & ~inside, np.minimum(np.sqrt(np.where(after >= 0, d2_next, 0.0)) / step, float(FAR)), -1.0).astype(np.float32)
    if known is not None:
        return dict(known, who=who, far=far, far2=far2, live=live, inside=inside)
    fooled = (after >= 0) & (hill == home[np.maximum(after, 0)])
    given = np.zeros(alive.size, dtype=np.bool_)
    given[home[living]] = True
    missing = float(np.sum(held[alive & ~given] ** 2) / max(float(np.sum(held[given] ** 2)), 1e-9))
    on_home = live & (hill == home[np.maximum(who, 0)])
    own_share = share * on_home
    count = live & ~inside
    if apart is not None:
        count &= ~apart
        fooled &= ~apart
    bins = np.where(count, far, -1.0).astype(np.int16)
    beyond = np.where(fooled, np.minimum(np.sqrt(np.where(fooled, d2_next, 0.0)) / step, float(FAR)), -1.0).astype(np.int16)
    sees = inside & live
    n_in = float(sees.sum() if f.mass is None else f.mass[sees].sum())
    base = float(own_share[sees].sum(dtype=np.float64) if f.mass is None else np.dot(own_share[sees], f.mass[sees])) / max(n_in, 1e-9)
    m = _tally(bins, live, f.mass)
    same = _tally(bins, own_share, f.mass)
    hits = _tally(bins, on_home, f.mass)
    mistaken = _tally(beyond, fooled, f.mass)

    def extra():
        other = _tally(bins, share * (live & ~on_home), f.mass)
        area = _places(f, seed, z, step) if places is None else places
        around = _tally(far.astype(np.int16), live, f.mass)
        around[0] += n_in
        against = _tally(bins, live & given[hill] & ~on_home, f.mass)
        return other, area, around, against

    law = _radial(step, bridge, missing, base, m, same, hits, mistaken, extra)
    return dict(law, who=who, far=far, far2=far2, live=live, inside=inside)


def _homes(f: _Field, hill: np.ndarray, n_hills: int) -> np.ndarray:
    """The hill that holds most molecule mass of every given nucleus."""
    inside = f.nuc >= 0
    keys = f.nuc[inside].astype(np.int64) * n_hills + hill[inside]
    if f.mass is None:
        u, cnt = np.unique(keys, return_counts=True)
    else:
        u, inv = np.unique(keys, return_inverse=True)
        cnt = np.bincount(inv, weights=f.mass[inside], minlength=u.size)
    a, b = u // n_hills, u % n_hills
    q = np.lexsort((-cnt, a))
    return b[q[np.r_[True, np.diff(a[q]) != 0]]].astype(np.int32)




############################################################
def _additional(law, precise, sure, measure):
    """Which proposed cells improve the joint expected F1?"""
    m, used, chance, reach = law["m"], law["used"], law["told"], law["doubtful"]
    # As many new cells as make the F1 to expect over all cells greatest.  A new cell takes its hill from the nearest
    # given ones: they lose what they would have been right about, were it none.  The given ones enter with their
    # whole doubt, as it is the hills of missing nuclei that shorten their reach; and what is taken because of the
    # doubt counts as if the doubt were true: the chance is drawn out to where they reach.
    ends = _reach(used, m, chance, 1.0)[0]
    chance = np.interp(np.arange(FAR + 1) * min(ends / max(reach, 1e-9), 1.0), np.arange(FAR + 1), chance)
    size, old, lost = measure(chance, reach)
    win, more = precise * sure * size - (1.0 - sure) * lost, size - old
    within = used < reach
    right, took = float(np.dot(m[within], chance[used[within]])), float(m[within].sum())
    all_of = float(np.dot(m, chance[used])) + precise * float(np.dot(sure, size))
    best, pick = 2.0 * right / max(took + all_of, 1e-9), np.empty(0, dtype=np.int64)
    while True:
        on = np.nonzero((size > 0.0) & (2.0 * win > best * more))[0]
        f1 = 2.0 * (right + float(win[on].sum())) / max(took + float(more[on].sum()) + all_of, 1e-9)
        if f1 <= best * (1.0 + 1e-12):
            break
        best, pick = f1, on
    return pick


def _record_law(info, law, n_new, width, scale):
    reach, told = law["reach"], law["told"]
    if law["used"].size:
        info.update(reach=float(reach * width * scale / 8.0), threshold=float(told[min(FAR, max(int(math.ceil(reach)) - 1, 0))]) if reach > 0.0 else 1.0, expected_f1=law["best"])
    info.update(cells_without_nucleus=n_new, nuclei_missing=law["missing"], own_share_nuclear=law["base"], same_hill_nuclear=law["base"])


def _deal(f: _Field, r: dict[str, Any], s: float, L: int, width_at, info: dict[str, Any], cell_sub: np.ndarray, post_sub: np.ndarray, fresh: int) -> tuple[int, int]:
    """Gives the molecules that have no cell yet to the cells of one population, numbered from `fresh` on where they have
    no name.  Returns the next free number and how many given nuclei have become cells."""
    K = f.K
    peak, hill, alive, pixels, climb_map = r["peak"], r["hill"], r["alive"], r["pixels"], r["climb_map"]
    layer, px, h, w_px, k, kz = r["grid"]
    hw = h * w_px
    if f.nuc is None:
        far = np.full(f.n, -1, dtype=np.int16)
        number = (np.cumsum(alive, dtype=np.int64) + fresh - 1) * alive.astype(np.int64)
        again = np.zeros(f.n, dtype=np.uint8)
        for q in (0, 1):
            if hasattr(K, "climb_pair"):
                at_q = pixels()
                top = peak.copy()
                K.climb_pair(
                    at_q, top, q, f.X, f.Y, layer, f.half, f.Wq, f.start,
                    f.side, f.nx, f.ny, px, h, w_px, L, k, kz, float(FINE), 256 if L == 1 else 64, f.threads, *f.height(px, 0.5),
                )
            else:
                top = climb_map(peak.copy(), q)
                at_q = climb_map(pixels(), q)
            for c in _parts(f.n):
                again[c] += (at_q[c] == top[hill[c]])
            del at_q, top
        at = pixels()
        if "rims" in r:
            lvl_sf, *rms_sf = r.pop("rims")
        else:
            at_rim = at.copy()
            lvl_sf, *rms_sf = K.climb_rims(
                at_rim, f.X, f.Y, layer, f.half, f.Wq, f.start,
                f.side, f.nx, f.ny, px, h, w_px, L, k, kz, float(FINE), 256 if L == 1 else 64, f.threads, *f.height(px),
            )
            del at_rim
        sh_sf = _own_share(peak, hill, lvl_sf, rms_sf)
        del rms_sf
        # The ordered image is no longer read. Release it before the
        # distance histogram and both returned arrays are populated.
        r = pixels = climb_map = None
        del f.X, f.Y, f.Z, f.half, f.Wq, f.start, layer
        _xy_step = 8.0 / float(FINE)
        tall = np.zeros(peak.size, dtype=np.float64)
        np.maximum.at(tall, hill, lvl_sf)
        tall[tall <= 0.0] = 1.0
        low, mark, on_hill = np.empty(f.n, dtype=np.int32), np.empty(f.n, dtype=np.uint8), np.empty(f.n, dtype=np.int32)
        for c in _parts(f.n):
            a, b = at[c], peak[hill[c]]
            dr = (a % hw) // w_px - (b % hw) // w_px
            dc = (a % w_px) - (b % w_px)
            dl = (a // hw) - (b // hw)
            d_bin = np.sqrt((dr * _xy_step) ** 2 + (dc * _xy_step) ** 2 + (dl * 8.0) ** 2)
            far[c] = np.where(alive[hill[c]], np.minimum(d_bin, float(FAR)), -1.0).astype(np.int16)
            low[c] = _suspected(lvl_sf[c], tall[hill[c]], sh_sf[c])
            mark[c] = 4 * (2.0 * lvl_sf[c] > tall[hill[c]]) + 2 * (dr > 0) + (dc > 0)
            on_hill[c] = np.where(alive[hill[c]], hill[c], -1)
        del at, a, b, dr, dc, dl, d_bin, lvl_sf
        chance = 0.5 * _fades(far, again, w=f.mass)[2]
        weight = np.empty(0, dtype=np.float64) if f.mass is None else f.mass
        own, info["between_cells"] = _between(K, f.n, lambda i, j: (f.gene, on_hill, mark, low, weight), None, _places_of(peak, hw, w_px, px, s), alive,
                                        np.bincount(f.gene, weights=f.mass).astype(np.float64), f.threads)
        del on_hill, mark
        for c in _parts(f.n):
            i = f.order[c]
            mine = own[low[c]]
            on = alive[hill[c]] & (cell_sub[i] == 0) & (mine >= 0.0)
            p_sf = np.clip(0.5 * (chance[np.maximum(far[c], 0)] + sh_sf[c]) * mine, 1e-6, 1.0)
            post_sub[i] = np.where(on, p_sf, post_sub[i])
            cell_sub[i] = np.where(on, number[hill[c]], cell_sub[i])
        return fresh + int(alive.sum()), 0
    else:
        inside = f.nuc >= 0
        w_all = np.ones(f.n) if f.mass is None else f.mass.astype(np.float64)
        # A wide hill hides a missing cell behind a given one; a narrow one breaks cells up, and that is seen.  So the cells
        # without a given nucleus are counted on narrow hills.  Then the hills get the width that fits that count, and are read.
        for turn in (1, 2):
            peak, hill, alive, pixels = r["peak"], r["hill"], r["alive"], r["pixels"]
            layer, px, h, w_px, k, kz = r["grid"]
            hw, L = h * w_px, r["L"]
            home = _homes(f, hill, peak.size)
            # A nucleus outside of the tissue must not stand between a molecule and the nuclei inside.
            nuc_alive = alive[home]
            nuc_live = np.where(inside, np.where(nuc_alive[np.maximum(f.nuc, 0)], f.nuc, -1), -1).astype(np.int32)
            inside_live = nuc_live >= 0
            if not np.any(inside_live):
                return fresh, 0
            z_nn = np.empty(0, dtype=np.float32) if L == 1 else (f.Z * f.depth).astype(np.float32)
            near = _nearest_two(f, hill, home, alive, nuc_live, z_nn)
            level, *rims = r.pop("rims")
            tall = np.zeros(peak.size, dtype=np.float64)
            np.maximum.at(tall, hill, level)
            share = _own_share(peak, hill, level, rims)
            del level, rims
            held = np.bincount(hill, weights=f.mass, minlength=peak.size).astype(np.float64)
            bridge = _bridge(f, nuc_live, nuc_alive, z_nn)
            law = _around(f, s, hill, home, alive, held, share, nuc_live, nuc_alive, z_nn, bridge, near)
            top = _places_of(peak, hw, w_px, px, s)
            # Where only the given nuclei vouch for tissue, the RNA shows no cells, and none is called without a nucleus.
            shown = alive if r["ev"]["rate_tissue"] > 0.5 else alive & (np.bincount(home[nuc_alive], minlength=alive.size) > 0)
            sure, n_alone = _unstained(f, s / 8.0, top, hill, home, nuc_alive, shown, nuc_live, near, law["told"], tall)
            q_given = n_alone / (n_alone + float(sure.sum()))
            if turn == 1:
                del near, share, law
                s = width_at(q_given)
                r["stand"](s)
        given = np.zeros(peak.size, dtype=np.bool_)
        given[home[nuc_alive]] = True
        info.update(nuclei_given=q_given, width=float(s * f.scale), layers=int(L), dim=(3 if int(L) > 1 else 2))
        r.pop("stand", None)
        width_at = None
        del f.half, f.Wq, f.Z, inside, f.nuc
        live = alive[hill]
        names, n_new = f.names, 0
        if np.any(sure > 0.0):
            beside = given[hill] & ~inside_live
            precise = min(float(np.dot(share[beside], w_all[beside]) / max(float(w_all[beside].sum()), 1e-9)) / max(law["base"], 1e-9), 1.0)
            del beside
            def measure(chance, reach):
                at = np.maximum(law["far"], 0.0).astype(np.int16)
                out = live & ~inside_live
                free = out & ~given[hill]
                gone = _tally(at, free * sure[hill], f.mass) / np.maximum(_tally(at, out, f.mass), 1e-9)
                theirs = np.minimum(chance / np.maximum(1.0 - gone, 1e-9), 1.0)
                taken = free & (at < reach)
                size, old, lost = (np.bincount(hill[on], weights=v[on], minlength=peak.size) for on, v in ((free, w_all), (taken, w_all), (taken, w_all * theirs[at])))
                return size, old, lost

            pick = _additional(law, precise, sure, measure)
            del measure
            if pick.size:
                n_new = pick.size
                seat = np.full(peak.size, -1, dtype=np.int64)
                seat[pick] = f.names.size + np.arange(n_new)
                new = (seat[hill] >= 0) & ~inside_live
                law = _around(f, s, hill, home, alive, held, share, nuc_live, nuc_alive, z_nn, bridge, near, apart=new, places=law["places"])
                # A new cell gets a nucleus, too: what stands around the top of its hill.
                at = pixels()
                for c in _parts(f.n):
                    a, b = at[c], peak[hill[c]]
                    dr, dc, dl = (a % hw) // w_px - (b % hw) // w_px, (a % w_px) - (b % w_px), (a // hw) - (b // hw)
                    top = new[c] & ((dr * dr + dc * dc) * px * px + (dl * s) ** 2 <= f.core**2)
                    nuc_live[c] = np.where(top, seat[hill[c]], nuc_live[c])
                del at, a, b, dr, dc, dl
                names = np.r_[f.names, fresh + np.arange(n_new)]
                home, nuc_alive = np.r_[home, pick], np.r_[nuc_alive, np.ones(n_new, dtype=np.bool_)]
                law = _around(f, s, hill, home, alive, held, share, nuc_live, nuc_alive, z_nn, bridge, _nearest_two(f, hill, home, alive, nuc_live, z_nn), known=law)
        r = pixels = climb_map = None
        told, reach, far, far2, who, live = (law[v] for v in ("told", "reach", "far", "far2", "who", "live"))
        _record_law(info, law, n_new, s, f.scale)
        for c in _parts(f.n):
            i = f.order[c]
            p, q = (np.where(v[c] >= 0.0, told[np.maximum(v[c], 0.0).astype(np.int64)], 0.0) for v in (far, far2))
            p = np.where(far[c] >= 0.0, _claimed(p, q), 1.0)  # nuclear molecules are given
            on = live[c] & (far[c] < reach) & (cell_sub[i] == 0)
            w_safe = np.maximum(who[c], 0)
            post_sub[i] = np.where(on, p * np.where(w_safe >= f.names.size, sure[home[w_safe]], 1.0), post_sub[i])
            cell_sub[i] = np.where(on, names[w_safe], cell_sub[i])
        return fresh + n_new, int(nuc_alive.sum()) - n_new



def _empty(n, active_backend):
    return dict(
        n_tx=n, n_cells=0, has_prior=False, n_prior=0, nan_count=0, converged=True, backend=active_backend,
        width=0.0, layers=1, dim=2,
        evidence=dict(votes=0, rate=0.5, need=0.0, log_e=0.0),
    )


def _populations(pending, cell_sub, post_sub, fresh, given, info, t0, supplied_z):
    """Read each population once, then preserve the untouched field for the remainder."""
    info["has_prior"] = bool(given > 0)
    info["n_prior"] = int(given)
    f = pending.pop()
    K = f.K
    # Population by population: what the tissue found so far leaves over is searched again as a field of its own.
    groups: list[dict[str, Any]] = []
    kept = 0
    todo = [(f, _scale(f))]
    K.trim_heap()
    while todo:
        field, (s, ruler, L, scan) = todo.pop(0)
        note = {} if groups else info
        f, r = copy.copy(field), None
        # Transfer a live optical index, never duplicate it.  The unweighted
        # parent is now needed only for the residual population.
        field.rest()
        deep, width_at = L > 1, None
        if f.nuc is not None:
            s_init = s
            if s <= 0.0 and f.Z is not None:
                if f.depth <= 0.0:
                    f.depth = _depth(f, 0.0)
                s3 = max(0.5 * f.core, f.gap)
                while f.depth > 0.0 and _layers(f, s3) == 1 and s3 <= f.depth:
                    s3 *= STEP
                deep = _layers(f, s3) > 1
                if deep:
                    s_init = s3
            narrow = max(s_init if deep else 0.0, 0.5 * f.core, f.gap)  # two nuclei that touch still have a hill each
            width_at = _nuclear_width(f, s_init, deep, narrow)
            w = width_at(1.0)
            if s <= 0.0 and deep and w > 0.0:
                L = _layers(f, w)
            K.trim_heap()
            narrow = min(narrow, w)
            r = f.trace(s, L, nuclear=w, wide=narrow)
            s, L = narrow, r["L"]
            K.trim_heap()
        else:
            # The width of most evidence is too great where molecules are few, and too small where they are many; the
            # ruler errs by the kind of tissue.  Neither is known to be the better one: the cells are cut in the middle.
            w = math.sqrt(s * ruler)
            r = f.trace(s, L, wide=w)
            if r["hill"] is not None:
                lean, note["phases"] = f.reweight(r, w)
                note["first_width"] = float(w * f.scale)
                if note["phases"]["spread"] > 0.0:
                    s = _retune(f, s, deep)
                    r = None
                    K.trim_heap()
                    L = _layers(f, s) if deep else 1
                    w = math.sqrt(s * ruler)
                    r = f.trace(s, L, wide=w, need_rims=True, lean=lean)
                K.trim_heap()
            note.update(tissue_width=float(s * f.scale), ruler=float(ruler * f.scale))
            s, L = w, r["L"]
        if supplied_z and s > 0.0 and int(L) == 1 and r.get("hill") is not None:
            warnings.warn(
                "Axial (z) layers did not separate; using 2D segmentation.",
                UserWarning,
                stacklevel=4,
            )
        note.update(
            width=float(s * f.scale),
            layers=int(L),
            dim=(3 if int(L) > 1 else 2),
            scan=[[round(float(a * f.scale), 4), round(float(b), 2)] for a, b in zip(*scan)],
            t_scale=round(time.time() - t0, 4),
        )
        f.rest()
        if r["ev"] is not None:
            note["evidence"] = r["ev"]
        if r["hill"] is not None and r["ev"].get("log_e", 0.0) > 0.0:
            left = field.without(field.gone.add(r["tissue"], GRID * r["s"]))
            if left is not None:
                scale = _scale(left)
                left.rest()
                if scale[0] > 0.0 or left.nuc is not None:
                    todo.append((left, scale))
        field = None
        if r["hill"] is not None:
            before = fresh
            fresh, n_kept = f.assign(r, s, L, width_at, note, cell_sub, post_sub, fresh)
            kept += n_kept
            groups.append(dict(width=note["width"], cells=(n_kept or fresh - before), reach=note.get("reach"), rate=(note.get("evidence") or {}).get("rate_tissue"), nuclei=n_kept, new_cells=fresh - before))
    if given:
        info["nuclei_kept"] = kept / given
    if len(groups) > 1:
        info["populations"] = groups



def segment_field(
    x: np.ndarray,
    y: np.ndarray,
    gene_id: np.ndarray,
    z: np.ndarray | None = None,
    prior_cell_id: np.ndarray | None = None,
    weights: np.ndarray | None = None,
    n_threads: int = 1,
    backend: str = 'auto',
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run the hardened v0.15.0 field segmentation core; returns (cell_id, posterior, diagnostics)."""
    t0 = time.time()
    K, active_backend = _get_kernels(backend)
    x = _c_aligned(x, dtype=np.float64)
    y = _c_aligned(y, dtype=np.float64)
    gene_id = _c_aligned(gene_id)
    if z is not None:
        z = _c_aligned(z, dtype=np.float64)
    if prior_cell_id is not None:
        prior_cell_id = _c_aligned(prior_cell_id, dtype=np.int64)
    if weights is not None:
        weights = _c_aligned(weights, dtype=np.float64)
    n = int(x.size)
    info = _empty(n, active_backend)
    cell = np.zeros(n, dtype=np.int64)
    post = np.zeros(n, dtype=np.float64)
    if n < 32 or float(np.ptp(x)) <= 0.0 or float(np.ptp(y)) <= 0.0:
        info["t"] = round(time.time() - t0, 4)
        return cell, post, info


    if prior_cell_id is not None and not (prior_cell_id > 0).any():
        prior_cell_id = None

    g_codes = _codes(gene_id)
    agg_inv: np.ndarray | None = None
    if weights is not None and n >= 32:
        w_in = np.asarray(weights, dtype=np.float64)
        # Aggregate duplicate weighted (x, y, [z], gene, [prior]) rows so splitting/merging weighted rows is 100% invariant.
        cols = [
            _c_aligned(x + 0.0, dtype=np.float64).view(np.uint64),
            _c_aligned(y + 0.0, dtype=np.float64).view(np.uint64),
            g_codes.astype(np.uint64),
        ]
        if z is not None:
            cols.append(_c_aligned(z + 0.0, dtype=np.float64).view(np.uint64))
        if prior_cell_id is not None:
            cols.append(_c_aligned(prior_cell_id, dtype=np.int64).view(np.uint64))
        key_arr = _c_aligned(np.column_stack(cols))
        key_view = key_arr.view(np.dtype((np.void, key_arr.shape[1] * 8))).ravel()
        _, first_idx, inv_idx = np.unique(key_view, return_index=True, return_inverse=True)
        if first_idx.size < n:
            if first_idx.size < 32:
                info["t"] = round(time.time() - t0, 4)
                return cell, post, info
            x = x[first_idx]
            y = y[first_idx]
            if z is not None:
                z = z[first_idx]
            g_codes = g_codes[first_idx]
            if prior_cell_id is not None:
                prior_cell_id = prior_cell_id[first_idx]
            w_max = float(np.max(w_in))
            w_lim = float(np.finfo(np.float64).max) / max(int(w_in.size), 1)
            w_scaled = (w_in / (w_max / w_lim)) if (w_max > w_lim and math.isfinite(w_max)) else w_in
            weights = np.bincount(inv_idx, weights=w_scaled, minlength=first_idx.size)
            agg_inv = inv_idx
    f = _Field(x, y, z, g_codes, prior_cell_id, weights, max(1, int(n_threads)), K)
    del g_codes
    if f.collinear:
        info["t"] = round(time.time() - t0, 4)
        return cell, post, info
    n_work = int(x.size)
    cell_work = cell if agg_inv is None else np.zeros(n_work, dtype=np.int64)
    post_work = post if agg_inv is None else np.zeros(n_work, dtype=np.float64)
    cell_sub = cell_work if f.n == n_work else np.zeros(f.n, dtype=np.int64)
    post_sub = post_work if f.n == n_work else np.zeros(f.n, dtype=np.float64)
    keep_idx, first, given = f.keep_idx, (1 if f.nuc is None else int(f.names.max()) + 1), int(f.names.size)
    pending = [f]
    del f
    _populations(pending, cell_sub, post_sub, first, given, info, t0, z is not None)

    if cell_sub is not cell_work:
        cell_work[keep_idx] = cell_sub
        post_work[keep_idx] = post_sub
    if agg_inv is not None:
        cell[:] = cell_work[agg_inv]
        post[:] = post_work[agg_inv]

    mx_c = int(cell.max()) if cell.size else 0
    info["n_cells"] = int((np.bincount(cell) > 0)[1:].sum()) if mx_c < 4 * n else int(np.unique(cell[cell > 0]).size)
    K.trim_heap()
    info["t"] = round(time.time() - t0, 4)
    return cell, post, info
