"""SEPTUM v0.15.0 hardened field solver: split-gene contour-tangential voting, exact max-flow tissue
detection, first-octave or standing-apart cellular gate, and steepest-ascent density hills.

All coordinates are normalized in float64 before float32 storage, empty strips are closed across
X, Y, and Z, 2D non-isolated occupied-area spacing prevents TMA-core slide-halo inflation,
genes are dealt to the two voting halves so that both see every kind of cell (also in low-plex panels
of mutually exclusive markers), cells deeper or larger than the first octave can show are recognized by
standing apart at half height, and guided nuclear posteriors are strictly monotone.
"""
from __future__ import annotations

import math
import sys
import time
import warnings
from typing import Any, Callable

import numpy as np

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
TIGHT = 1e-3       # gene weights have settled once they move by less than a thousandth of their size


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
    tail = float((s + s[::-1]).sum())
    s *= s
    spread = float((s + s[::-1]).sum())
    del s
    v -= mid
    if tail < 0.0:
        np.negative(v, v)
    v -= float(v.min())
    return v, spread, int(k)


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
        Xc = np.ascontiguousarray(X64, dtype=np.float64)
        Yc = np.ascontiguousarray(Y64, dtype=np.float64)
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

    span_x = float(np.percentile(Xu, 95) - np.percentile(Xu, 5))
    span_y = float(np.percentile(Yu, 95) - np.percentile(Yu, 5))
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
        K.fast_occupancy_xy(np.ascontiguousarray(X64, dtype=np.float64), np.ascontiguousarray(Y64, dtype=np.float64), side_f, True, threads)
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
    if v.size >= 2 and room > 0.0 and K is not None and hasattr(K, 'axis_connected') and K.axis_connected(np.ascontiguousarray(v, dtype=np.float64), room):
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
        X64, ax, _ = _axis(x, f.K, threads)
        Y64, ay, _ = _axis(y, f.K, threads)
        if ay > ax:
            X64, Y64 = Y64, X64

        # Isotropic float64 normalization BEFORE any float32 cast (cures 1e39 overflow & 1e-40 underflow)
        s_x = float(np.percentile(X64, 95) - np.percentile(X64, 5))
        s_y = float(np.percentile(Y64, 95) - np.percentile(Y64, 5))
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
        X64 = _close_f64(X64, room)
        Y64 = _close_f64(Y64, room)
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
        para = c_th * dx64 + s_th * dy64
        p2 = float(np.dot(para, para))
        del para
        perp = -s_th * dx64 + c_th * dy64
        q2 = float(np.dot(perp, perp))
        del perp, dx64, dy64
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
        often = _frequent(X, Y, gene, weights)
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
        # Optional per-molecule positive weights (Visium HD UMI counts; invariant to positive rescaling)
        f.weigh(None if weights is None else np.asarray(weights, dtype=np.float64)[f.order])
        f.mass = f.w_f64

        del gene, often
        f.Z: np.ndarray | None = None
        f.planes = 1
        f.depth = 0.0
        if z is not None and float(np.ptp(z)) > 0.0:
            Z64, _, f.planes = _axis(z)
            # Close empty axial strips (cures single z=80,000 outlier -> bad_alloc & int16 overflow!)
            z_span_rob = float(np.percentile(Z64, 95) - np.percentile(Z64, 5))
            if z_span_rob <= 0.0:
                z_span_rob = float(Z64.max())
            z_room = max(z_span_rob, 1e-12)
            Z64 = _close_f64(Z64, z_room)
            Z64 -= float(Z64.min())
            zmax = float(Z64.max())
            if zmax > 0.0:
                Z64 /= zmax
                f.Z = Z64[f.order]
            del Z64

        f.core = 0.0
        if f.nuc is not None:
            f.core = float(math.sqrt(2.0) * np.median(np.hypot(f.spread(f.X), f.spread(f.Y))))

    def weigh(f, w: np.ndarray | None) -> None:
        """Let every molecule count w (None: one), and deal the genes into two halves that count alike."""
        f.w_f64: np.ndarray | None = None
        f.Wq = np.empty(0, dtype=np.int64)
        if w is not None and not np.allclose(w, w[0], rtol=1e-12, atol=0.0):
            f.w_f64 = w / max(float(np.median(w)), 1e-30)
            # Cap quantized weight per molecule at 2^24 so 64-bit tile sums can never overflow
            f.Wq = np.clip(np.rint(f.w_f64 * _WEIGHT_SCALE), 1.0, float(1 << 24)).astype(np.int64)
        often = _frequent(f.X, f.Y, f.gene, w=(None if f.w_f64 is None else w))
        # Two halves of the molecules that both see every kind of cell; a duplicate stays in the half of its original.
        f.half = f.K.deal(f.gene, f.Wq, f.start, f.nx, f.ny, often)
        f.K.by_place(f.half, f.X, f.Y, f.gene, f.start, f.side, f.nx, f.ny, 4.0 * f.gap, f.threads)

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

    def grid(f, s: float, pix: int, L: int):
        px = s / float(pix)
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
        return layer, px, h, w, _kernel(float(pix)), (_kernel(1.0) if L > 1 else np.ones(1, dtype=np.float64))

    def votes(f, s: float, L: int):
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        return f.K.vote_map(
            f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny,
            px, h, w, L, k, kz, GRID * COARSE, RING * COARSE, 32, f.threads,
        )

    def votes_pooled(f, s: float, L: int):
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        return f.K.vote_map_pooled(
            f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny,
            px, h, w, L, k, kz, GRID * COARSE, RING * COARSE, 32, f.threads, BLOCK,
        )

    def tally(f, s: float, L: int, load: np.ndarray) -> tuple[int, int]:
        """Votes for tops and for passes over the whole field, with the molecules carrying `load` (of either sign)."""
        own, f.Wq = f.Wq, load
        try:
            _, _, h, w, _, _ = f.grid(s, COARSE, L)
            step = GRID * COARSE
            if hasattr(f.K, "volume_sample") and (L > 1 or ((h + step - 1) // step) * ((w + step - 1) // step) > 4 * f.n):
                up, dn, _ = f.volume_tape(s, L, BLOCK, projected=True).ledger()
            else:
                up, dn = (v.sum(dtype=np.int64) for v in f.votes_pooled(s, L)[:2])
            return int(up), int(dn)
        finally:
            f.Wq = own

    def volume_tape(f, s: float, L: int, pool: int, projected: bool):
        layer, px, h, w, k, kz = f.grid(s, COARSE, L)
        return f.K.volume_sample(
            f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny,
            px, h, w, L, k, kz, GRID * COARSE, RING * COARSE, 32, f.threads, pool, projected,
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
    return L if (2 * RING < L <= _most(f, s)) else 1


def _depth(f: _Field, s: float) -> float:
    if f.nuc is not None:
        inside = f.nuc >= 0
        tall = float(np.median(f.spread(f.Z)))
        if tall <= 0.0:
            return 0.0
        depth = f.core / (2.0 * tall)
        if hasattr(f.K, "nearest_joint"):
            _, _, _, _, flat, deep = f.K.nearest_joint(
                f.X, f.Y, (f.Z * depth).astype(np.float32), f.nuc, inside,
                f.start, f.side, f.nx, f.ny, True, f.threads,
            )
            flat, deep = int(flat), int(deep)
        else:
            flat = int((f.nearest(np.zeros(0, np.float32), inside, other=True)[1][inside] == f.nuc[inside]).sum())
            deep = int((f.nearest((f.Z * depth).astype(np.float32), inside, other=True)[1][inside] == f.nuc[inside]).sum())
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
    def axes():
        yield np.floor(f.X / a).astype(np.int64)
        yield np.floor(f.Y / a).astype(np.int64)
        if is_3d:
            yield np.floor((f.Z * f.depth) / a).astype(np.int64)
    bonf = math.log(float(2 * (2 + int(is_3d))))
    _, _, h_px, w_px, _, _ = f.grid(s, COARSE, L)
    n_sites = ((h_px + GRID * COARSE - 1) // (GRID * COARSE)) * ((w_px + GRID * COARSE - 1) // (GRID * COARSE))
    old_half, old_wq = f.half, f.Wq
    try:
        for idx in axes():
            for p in (0, 1):
                keep = (idx & 1) == p
                if not keep.any():
                    continue
                f.half = (((idx - p) >> 1) & 1).astype(np.uint8)
                f.Wq = (old_wq * keep.astype(np.int64)) if old_wq.size else keep.astype(np.int64)
                if hasattr(f.K, "volume_sample") and (L > 1 or n_sites > 4 * f.n):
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
                if ev_sp > bonf:
                    return True
        return False
    finally:
        f.half, f.Wq = old_half, old_wq


def _look(f: _Field, s: float, deep: bool) -> tuple[float, float] | None:
    """Evidence at width s (per layer), and contrast; None where the field is too small or too poor for it.

    Evidence says how surely two gene halves tell tops from passes.  The more molecules a cell holds, the finer the
    structure that is certain, down to the inside of the cell.  Contrast says how strongly tops stand out of their
    surroundings and knows no depth, but nothing of certainty."""
    if not math.isfinite(s) or s <= 0.0 or s > max(f.Lx, f.Ly):
        return None
    L = _layers(f, s) if deep else 1
    if deep and L == 1:
        return None
    px = s / float(COARSE)
    h = int((f.Ly + px) / px) + 1
    w_px = int((f.Lx + px) / px) + 1
    if min(h, w_px) <= GRID * COARSE // 2:
        return None
    n_sites = ((h + GRID * COARSE - 1) // (GRID * COARSE)) * ((w_px + GRID * COARSE - 1) // (GRID * COARSE))
    sparse = hasattr(f.K, "volume_sample") and (L > 1 or n_sites > 4 * f.n)
    if sparse:
        tape = f.volume_tape(s, L, BLOCK, projected=True)
        if tape.size == 0:
            return None
        top, contrast = float(tape.top), float(tape.contrast)
    else:
        U, D, N, some, top, contrast = f.votes_pooled(s, L)
        if not some.any():
            return None
    eff_top = top / (_WEIGHT_SCALE if f.Wq.size else 1.0)
    tot_w = float(f.w_f64.sum()) if f.w_f64 is not None else float(f.n)
    if 4.0 * math.pi * (COARSE ** 2) * eff_top * (2.0 * math.sqrt(math.pi) if L > 1 else 1.0) > tot_w / POPULATION:
        return None
    if sparse:
        ev = _tissue_volume(tape, f.K, f.threads, summary=True)[1]
    else:
        ev = _tissue(f.K, U, D, N, some, threads=f.threads, save=False, pooled=True)[1]
    return ev["log_e"] / float(L), max(float(contrast), 0.0)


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


def _scan(f: _Field, deep: bool):
    """Quarter-octave scan of widths, ending where the field is too narrow: the width uphill from the greatest evidence to
    the nearest peak of worth, and whether the first octave shows any evidence."""
    seen: dict[float, tuple[float, float]] = {}

    def look(s: float) -> bool:
        r = _look(f, s, deep)
        if r is not None:
            seen[s] = r
        return r is not None

    def layers(s: float) -> int:
        return _layers(f, s) if deep else 1

    s = f.gap
    while deep and _layers(f, s) == 1 and s <= f.depth:
        s *= STEP
    first = s
    while look(s):
        s *= STEP
    s = first
    while True:
        w = np.array(sorted(seen), dtype=np.float64)
        e = np.array([seen[q][0] for q in w], dtype=np.float64)
        for j in np.argsort(-e, kind="stable"):
            if e[j] <= 0.0 or _spatial_ok(f, float(w[j]), layers(float(w[j]))):
                break
            e[j] = 0.0
        if not e.any():
            return 0.0, False, (w, e)
        v = np.array([_worth(q, seen[k][1]) for k, q in zip(w, e)], dtype=np.float64)
        i = _uphill(v, int(np.argmax(e)))
        if deep or i > 0 or s <= 0.6 * f.gap:
            break
        s /= STEP
        if not look(s):
            break
    body = bool(w[int(np.argmax(e))] <= 2.01 * first)
    for j in np.argsort(-e, kind="stable"):
        if body or e[j] <= 0.0:
            break
        if w[j] <= 2.01 * first:
            body = _spatial_ok(f, float(w[j]), layers(float(w[j])))
            e[j] = e[j] if body else 0.0
    return _crest(w, v, i), body, (w, e)


def _uphill(v: np.ndarray, i: int) -> int:
    """The peak reached from place i by always stepping to the higher neighbor."""
    while True:
        k = max((j for j in (i - 1, i + 1) if 0 <= j < len(v)), key=lambda j: v[j], default=i)
        if v[k] <= v[i]:
            return i
        i = k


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
            seen[k] = 0.0 if r is None else _worth(*r)
        return seen[k]

    return _walk(at, f.gap, s)


############################################################
def _apart(f: _Field, s: float, L: int) -> bool:
    """Do the hills seen at width s stand apart, as separate bodies do?

    A landscape, a density that rises and falls alike around a mean level, has no peak higher than twice that level,
    because density is never negative, and it hangs together at that level.  Separate bodies fall apart at half height.
    They are a population if the pieces left are as many as sixteen equal ones."""
    layer, px, h, w, k, kz = f.grid(s, COARSE, L)
    unit = _WEIGHT_SCALE if f.Wq.size else 1.0
    pairs, low, pieces = f.K.passes(
        f.X, f.Y, layer, f.half, f.Wq, f.start, f.side, f.nx, f.ny, px, h, w, L, k, kz, float(COARSE), unit, f.threads,
    )
    return bool(2 * low > pairs and pieces >= POPULATION)


def _scale(f: _Field):
    """Width of the greatest evidence (0: no cells), number of layers, and the scan.

    Cells show within the first octave, in discs of up to fifty molecules.  Where they hold so many molecules that the
    first octave looks inside them, they must stand apart instead, at some width where structure is certain."""
    s, body, scan = _scan(f, False)
    L = 1
    if f.Z is not None and s > 0.0:
        f.depth = _depth(f, s)
        if f.depth > 0.0:
            d, body_3d, scan_3d = _scan(f, True)
            if d > 0.0:
                s, body, scan, L = d, body_3d, scan_3d, _layers(f, d)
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
    return (s if body else 0.0), L, scan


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




def _nuclear_width(f: _Field, s: float, deep: bool) -> Callable[[float], tuple[int, float]]:
    """The width at which hills agree best with the nuclei (s, if no nucleus holds two molecules), given the share q
    of all nuclei that is known.

    Two molecules of one nucleus should stand on one hill, and two that stand on one hill should be of one nucleus.
    Narrow hills break nuclei up and wide ones merge them.  Where both agreements are best together depends on the size
    of the nuclei and on how far they lie apart, but neither on the depth of the data nor on the genes.  Of the pairs
    that a hill merges only those are seen whose two nuclei are both given: one in q for every pair within a nucleus."""
    inside = f.nuc >= 0
    who = f.nuc[inside].astype(np.int64)
    mass = None if f.mass is None else f.mass[inside]
    alone = float(who.size) if mass is None else float(np.dot(mass, mass))

    def pairs(label: np.ndarray) -> float:
        held = np.bincount(label, weights=mass)
        return float(np.dot(held, held)) - alone

    own = pairs(who)
    if own <= 0.0 or f.core <= 0.0:
        return lambda q: (0, s)
    seen: dict[int, tuple[float, float]] = {}

    def at(k: int, q: float) -> float:
        if k not in seen:
            w = f.gap * STEP ** k
            seen[k] = (0.0, 0.0)
            # Smoothed by less than half their spacing, single molecules are hills.
            if 0.5 * f.gap <= w <= max(f.Lx, f.Ly):
                L = _layers(f, w) if deep else 1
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
                seen[k] = pairs(both), pairs(hill)
        same, hills = seen[k]
        return 2.0 * same / (own + same + (hills - same) / q)

    def best(q: float) -> tuple[int, float]:
        w = _walk(lambda k: at(k, q), f.gap, max(s if deep else 0.0, 0.5 * f.core, f.gap))
        return int(round(math.log(w / f.gap) / math.log(STEP))), w

    return best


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
def _tally(far: np.ndarray, v: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """Sum of v over the molecules in every bin of distance (bin -1: not counted)."""
    out = np.zeros(FAR + 2, dtype=np.float64)
    for c in _parts(far.size):
        out += np.bincount(far[c] + 1, weights=v[c] if w is None else v[c] * w[c], minlength=FAR + 2)
    return out[1:]


############################################################
def _reach(used: np.ndarray, m: np.ndarray, chance: np.ndarray) -> tuple[float, float]:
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
    glo = np.interp(k / DOUBT, k, F)
    ghi = np.interp(k * DOUBT, k, F)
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
def _spatial_disk_nuclear_votes(
    f: _Field, s_grid: float, deep: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Zero-SciPy, zero-empirical-constant spatial-disk split-gene nuclear vouching.

    Each nucleus u contributes only its centroid (cx, cy[, cz]) and exact uniform-ball squared radius
    R_u^2 = (2 in 2D, 5/3 in 3D) * E[r^2].  Molecule membership inside vs. immediately outside each
    nucleus's spatial disk is determined strictly by spatial nearest centroid via K.nearest (never by
    reading f.nuc tags), preventing blurred-molecule tag leakage.  Gene enrichment uses coarse-block
    leave-one-out counts and exact f.half == 0 vs. f.half == 1 split-gene symmetry.
    """
    inside_tag = f.nuc >= 0
    U = int(f.names.size)
    z0 = np.zeros(U, dtype=np.float64)
    zi = np.zeros(U, dtype=np.int64)
    if U < 4 or not np.any(inside_tag):
        return zi, zi, z0, z0

    tag_u = f.nuc[inside_tag].astype(np.int64)
    n_tag = np.bincount(tag_u, minlength=U)
    valid_u = n_tag >= 2
    if int(valid_u.sum()) < 4:
        return zi, zi, z0, z0

    cx = np.bincount(tag_u, weights=f.X[inside_tag], minlength=U) / np.maximum(n_tag, 1)
    cy = np.bincount(tag_u, weights=f.Y[inside_tag], minlength=U) / np.maximum(n_tag, 1)
    d2_tag = (f.X[inside_tag] - cx[tag_u]) ** 2 + (f.Y[inside_tag] - cy[tag_u]) ** 2
    use_3d = bool(deep and f.Z is not None)
    if use_3d:
        zm_all = (f.Z * f.depth).astype(np.float64)
        cz = np.bincount(tag_u, weights=zm_all[inside_tag], minlength=U) / np.maximum(n_tag, 1)
        d2_tag = d2_tag + (zm_all[inside_tag] - cz[tag_u]) ** 2
        ball_scale = 5.0 / 3.0
    else:
        cz = None
        zm_all = None
        ball_scale = 2.0
    r2_u = ball_scale * np.bincount(tag_u, weights=d2_tag, minlength=U) / np.maximum(n_tag, 1)

    _, px_c, h_g, w_g, _, _ = f.grid(s_grid, COARSE, 1)
    place_c = GRID * COARSE
    h_s = (h_g + place_c - 1) // place_c
    w_s = (w_g + place_c - 1) // place_c
    row_n = np.clip(((cy + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, max(h_s - 1, 0))
    col_n = np.clip(((cx + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, max(w_s - 1, 0))
    bw_s = max((w_s + BLOCK - 1) // BLOCK, 1)
    blk_u = (row_n // BLOCK) * bw_s + (col_n // BLOCK)

    # Zero-SciPy exact Euclidean nearest centroid via K.cell_sort + K.nearest (bit-exact CPU == reference.py!)
    cu_ids = np.flatnonzero(valid_u).astype(np.int32)
    m_u = int(cu_ids.size)
    Xa = np.concatenate((cx[cu_ids].astype(np.float32), f.X))
    Ya = np.concatenate((cy[cu_ids].astype(np.float32), f.Y))
    if use_3d and cz is not None and zm_all is not None:
        Za = np.concatenate((cz[cu_ids].astype(np.float32), zm_all.astype(np.float32)))
    else:
        Za = np.empty(0, dtype=np.float32)
    ids_a = np.concatenate((cu_ids, np.full(f.n, -1, dtype=np.int32)))
    live_a = np.ones(m_u + f.n, dtype=np.bool_)

    side_c = max(float(s_grid), float(f.Lx) / 256.0, float(f.Ly) / 256.0, 1e-6)
    nx_c = max(int(math.floor(float(Xa.max()) / side_c)) + 1, 1)
    ny_c = max(int(math.floor(float(Ya.max()) / side_c)) + 1, 1)
    st_c, ord_c = f.K.cell_sort(Xa, Ya, side_c, nx_c, ny_c)
    Za_o = Za[ord_c] if use_3d else Za
    d2_o, who_o = f.K.nearest(Xa[ord_c], Ya[ord_c], Za_o, ids_a[ord_c], live_a[ord_c], st_c, side_c, nx_c, ny_c, False, f.threads)
    inv_c = np.empty(ord_c.size, dtype=np.int64)
    inv_c[ord_c] = np.arange(ord_c.size, dtype=np.int64)
    mol_pos = inv_c[m_u:]
    d2_m = d2_o[mol_pos].astype(np.float64)
    who = who_o[mol_pos].astype(np.int64)
    del Xa, Ya, Za, Za_o, ids_a, live_a, st_c, ord_c, inv_c, mol_pos, d2_o, who_o

    valid_m = who >= 0
    sp_in = valid_m & (d2_m <= r2_u[np.maximum(who, 0)])
    sp_out = valid_m & (~sp_in)
    G = int(f.gene.max()) + 1

    def score_half(h_val: int) -> np.ndarray:
        hm = f.half == h_val
        m_in = sp_in & hm
        m_out = sp_out & hm
        a_who = who[m_in]
        b_who = who[m_out]
        if a_who.size == 0 or b_who.size == 0:
            return np.zeros(U, dtype=np.float64)
        a_gene = f.gene[m_in].astype(np.int64)
        b_gene = f.gene[m_out].astype(np.int64)
        n_in = np.bincount(a_who, minlength=U)
        n_out = np.bincount(b_who, minlength=U)
        even = np.minimum(n_in, n_out)
        if int((even > 0).sum()) < 4:
            return np.zeros(U, dtype=np.float64)

        def first_det(label, far, mask_m, gm, count):
            keys = (gm, f.Z[mask_m], f.Y[mask_m], f.X[mask_m], far, label) if use_3d else (gm, f.Y[mask_m], f.X[mask_m], far, label)
            order = np.lexsort(keys)
            rank = np.arange(label.size) - np.r_[0, np.cumsum(count)[:-1]][label[order]]
            return order[rank < even[label[order]]]

        i_in = first_det(a_who, d2_m[m_in], m_in, a_gene, n_in)
        i_out = first_det(b_who, d2_m[m_out], m_out, b_gene, n_out)
        aw, ag = a_who[i_in], a_gene[i_in]
        bw, bg = b_who[i_out], b_gene[i_out]
        A = np.bincount(ag, minlength=G).astype(np.float64)
        B = np.bincount(bg, minlength=G).astype(np.float64)
        tot_A = float(A.sum())
        tot_B = float(B.sum())
        if tot_A <= 0.0 or tot_B <= 0.0:
            return np.zeros(U, dtype=np.float64)
        common = (A + B) / (tot_A + tot_B)

        ab = blk_u[aw]
        bb = blk_u[bw]
        ub, inv_ab = np.unique(np.concatenate((ab, bb)), return_inverse=True)
        ab_i = inv_ab[:aw.size]
        bb_i = inv_ab[aw.size:]
        n_ub = ub.size
        blk_n_in = np.bincount(ab_i, minlength=n_ub).astype(np.float64)
        blk_n_out = np.bincount(bb_i, minlength=n_ub).astype(np.float64)

        def blk_counts(bi, gene):
            key, num = np.unique(bi * G + gene, return_counts=True)
            def lookup(q):
                idx = np.minimum(np.searchsorted(key, q), key.size - 1)
                return np.where(key[idx] == q, num[idx], 0)
            return lookup

        own_in = blk_counts(ab_i, ag)
        own_out = blk_counts(bb_i, bg)

        def sc_fn(bi, gene):
            q = bi * G + gene
            den_a = np.maximum(tot_A - blk_n_in[bi], 1.0)
            den_b = np.maximum(tot_B - blk_n_out[bi], 1.0)
            more = (A[gene] - own_in(q)) / den_a
            less = (B[gene] - own_out(q)) / den_b
            return np.where(common[gene] > 0.0, (more - less) / np.maximum(common[gene], 1e-30), 0.0)

        lead = np.bincount(aw, weights=sc_fn(ab_i, ag), minlength=U)
        lead -= np.bincount(bw, weights=sc_fn(bb_i, bg), minlength=U)
        if float(lead.sum()) <= 0.0:
            return np.zeros(U, dtype=np.float64)
        nz = lead != 0.0
        if not np.any(nz):
            return np.zeros(U, dtype=np.float64)
        unit = float(np.abs(lead[nz]).mean())
        lo, hi = 0.0, 1.0
        exp_lim = math.log(sys.float_info.max) - 1.0
        gain = lambda k: float(np.sum(lead / (1.0 + np.exp(np.clip(k * lead / unit, -exp_lim, exp_lim)))))
        while gain(hi) > 0.0 and hi < exp_lim:
            hi *= 2.0
        while hi - lo > 1e-9 * max(1.0, hi):
            mid = 0.5 * (lo + hi)
            if mid == lo or mid == hi:
                break
            lo, hi = (mid, hi) if gain(mid) > 0.0 else (lo, mid)
        return np.where(nz, math.log(2.0) - np.logaddexp(0.0, -lo * lead / unit), 0.0)

    # Majority self-label occupancy inside each nucleus's inner RMS core (0 when <= 50% self-occupied under blur).
    sp_core = valid_m & (d2_m <= 0.5 * r2_u[np.maximum(who, 0)])
    tot_core = np.bincount(who[sp_core], minlength=U).astype(np.float64)
    own_core = np.bincount(who[sp_core & (f.nuc == who)], minlength=U).astype(np.float64)
    occ_w = np.maximum(2.0 * (own_core / np.maximum(tot_core, 1.0)) - 1.0, 0.0)
    return row_n, col_n, score_half(0) * occ_w, score_half(1) * occ_w


def _tissue_silent_vouch(K, extra0: np.ndarray, extra1: np.ndarray, seen_mol: np.ndarray, voters: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Exact max-flow tissue cut driven purely by split-gene spatial-disk nuclear votes when density is silent."""
    need = 2.0 * math.log(max(voters, 2))
    extra_sum = extra0 + extra1
    info: dict[str, Any] = dict(votes=voters, rate=0.5, need=float(need), log_e=0.0, rate_tissue=0.5, nuclei=float(extra_sum.sum()))
    if voters < 4 or not np.any(extra_sum > 0.0):
        return np.zeros(extra0.shape, dtype=np.bool_), info
    price = int(round(math.log(MU) * NAT))
    seen = _box_morph(seen_mol, 1, erode=False) | (extra_sum != 0.0)
    pad = lambda v: np.pad(v, ((0, -v.shape[0] % BLOCK), (0, -v.shape[1] % BLOCK))).reshape(
        (v.shape[0] + BLOCK - 1) // BLOCK, BLOCK, (v.shape[1] + BLOCK - 1) // BLOCK, BLOCK
    ).sum((1, 3))
    E0, E1 = pad(extra0), pad(extra1)
    some = pad(seen.astype(np.int64)) > 0
    region = K.region_cut(np.rint((E0 + E1) * NAT).astype(np.int32), some, price)
    label, k = K.label_2d(region)
    if k == 0:
        return np.zeros(extra0.shape, dtype=np.bool_), info
    lab = label.ravel()
    s0 = np.bincount(lab, weights=E0.ravel(), minlength=k + 1)
    s1 = np.bincount(lab, weights=E1.ravel(), minlength=k + 1)
    rim = np.zeros(k + 1, dtype=np.float64)
    for a, b, c, d in ((label[:, :-1], label[:, 1:], some[:, :-1], some[:, 1:]), (label[:-1], label[1:], some[:-1], some[1:])):
        edge = ((a > 0) != (b > 0)) & c & d
        rim += np.bincount(np.maximum(a, b)[edge], minlength=k + 1)
    gain = 2.0 * np.minimum(s0, s1) - math.log(MU) * rim - need
    gain[0] = -1.0
    val = float(gain[gain > 0.0].sum())
    if val <= 0.0:
        return np.zeros(extra0.shape, dtype=np.bool_), info
    info["log_e"] = val
    sel = (gain > 0.0)[label]
    region_f = np.repeat(np.repeat(sel, BLOCK, 0), BLOCK, 1)[:extra0.shape[0], :extra0.shape[1]]
    value = np.rint(extra_sum * NAT).astype(np.int32)
    value[_box_morph(region_f, BLOCK, erode=True)] = 1000 * NAT
    value[~_box_morph(region_f, BLOCK, erode=False)] = -1000 * NAT
    return K.region_cut(value, seen, price), info

############################################################
def _nuclear_tops(K, gene, hill, nuclear, top, nh: int, threads: int, mass=None) -> np.ndarray:
    """How nuclear every hill is at its top, via C++20/reference kernel."""
    m_arr = np.empty(0, dtype=np.float64) if mass is None else np.ascontiguousarray(mass, dtype=np.float64)
    return K.nuclear_tops(
        np.ascontiguousarray(gene, dtype=np.int32),
        np.ascontiguousarray(hill, dtype=np.int32),
        np.ascontiguousarray(nuclear, dtype=np.bool_),
        np.ascontiguousarray(top, dtype=np.bool_),
        m_arr,
        int(nh),
        int(threads),
    )


def _missed(K, look: np.ndarray, has: np.ndarray, count: np.ndarray, threads: int) -> tuple[np.ndarray, float]:
    """The chance of every hill to be a cell whose nucleus is not given, and the share of all nuclei that is given."""
    n = int(has.size)
    if n == 0 or int(has.sum()) < 2 or bool(has.all()):
        return np.zeros(n, dtype=np.float64), 1.0
    spread = look.std(0)
    X = np.ascontiguousarray(
        np.column_stack([np.ones(n, dtype=np.float64), (look - look.mean(0)) / np.where(spread > 0.0, spread, 1.0)]),
        dtype=np.float64,
    )
    chance, q_given = K.missed_fit(X, np.ascontiguousarray(has, dtype=np.bool_), np.ascontiguousarray(count, dtype=np.float64), int(threads))
    return np.asarray(chance, dtype=np.float64), float(q_given)


############################################################
def _hills(f: _Field, s: float, L: int, nuclear: float = 0.0) -> dict[str, Any]:
    """The tissue at width s, and the hill every molecule climbs there, or at the width that suits the given nuclei."""
    r: dict[str, Any] = dict(s=s, L=int(L), ev=None, hill=None)
    rescue_nuc = nuclear > 0.0
    silent_vouch = (s <= 0.0) and rescue_nuc and (f.nuc is not None)
    if silent_vouch:
        s = r["s"] = nuclear
    if s <= 0.0:
        return r
    K = f.K
    _, _, h_g, w_g, _, _ = f.grid(s, COARSE, 1 if silent_vouch else L)
    place_c = GRID * COARSE
    h_s = (h_g + place_c - 1) // place_c
    w_s = (w_g + place_c - 1) // place_c
    n_sites = h_s * w_s
    if silent_vouch:
        if n_sites > 64 * max(f.n, 1):
            return r
        row_n, col_n, ev0, ev1 = _spatial_disk_nuclear_votes(f, s, deep=(L > 1))
        extra0 = np.zeros((h_s, w_s), dtype=np.float64)
        extra1 = np.zeros((h_s, w_s), dtype=np.float64)
        np.add.at(extra0, (row_n, col_n), ev0)
        np.add.at(extra1, (row_n, col_n), ev1)
        _, px_c, _, _, _, _ = f.grid(s, COARSE, 1)
        seen_mol = np.zeros((h_s, w_s), dtype=np.bool_)
        rm_s = np.clip(((f.Y + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, max(h_s - 1, 0))
        cm_s = np.clip(((f.X + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, max(w_s - 1, 0))
        seen_mol[rm_s, cm_s] = True
        voters = int(((ev0 != 0.0) | (ev1 != 0.0)).sum())
        tissue, r["ev"] = _tissue_silent_vouch(K, extra0, extra1, seen_mol, voters)
        del seen_mol, rm_s, cm_s
        del extra0, extra1
    elif hasattr(K, "volume_sample") and (L > 1 or n_sites > 4 * f.n):
        tape_f = f.volume_tape(s, L, 1, projected=(L == 1))
        tissue, r["ev"] = _tissue_volume(tape_f, K, f.threads, summary=False)
        if rescue_nuc and L == 1 and f.nuc is not None and tissue.any():
            inside_n = f.nuc >= 0
            if inside_n.any():
                _, px_c, _, _, _, _ = f.grid(s, COARSE, L)
                place_c = GRID * COARSE
                h_t, w_t = tissue.shape
                bw_t = (w_t + BLOCK - 1) // BLOCK
                r_in = np.clip(((f.Y[inside_n] + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, h_t - 1)
                c_in = np.clip(((f.X[inside_n] + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, w_t - 1)
                nuc_bk = np.unique((r_in // BLOCK) * bw_t + (c_in // BLOCK))
                tis_bk = np.unique(((tissue.keys // w_t) // BLOCK) * bw_t + ((tissue.keys % w_t) // BLOCK))
                unconf_bk = np.setdiff1d(nuc_bk, tis_bk, assume_unique=True)
                if unconf_bk.size:
                    nu = int(unconf_bk.size)
                    parent = np.arange(nu, dtype=np.int32)
                    def _find(a: int) -> int:
                        while parent[a] != a:
                            parent[a] = parent[parent[a]]
                            a = int(parent[a])
                        return a
                    rb_u = unconf_bk // bw_t
                    cb_u = unconf_bk % bw_t
                    for nb_k, ok_nb in ((unconf_bk + 1, cb_u + 1 < bw_t), (unconf_bk + bw_t, np.ones(nu, dtype=np.bool_))):
                        pos = np.searchsorted(unconf_bk, nb_k)
                        hit = ok_nb & (pos < nu) & (unconf_bk[np.minimum(pos, nu - 1)] == nb_k)
                        for a_i, b_i in zip(np.nonzero(hit)[0].tolist(), pos[hit].tolist()):
                            ra, rb = _find(a_i), _find(b_i)
                            if ra != rb:
                                parent[rb] = ra
                    roots = np.array([_find(i) for i in range(nu)], dtype=np.int32)
                    _, comp_id = np.unique(roots, return_inverse=True)
                    comp_id = (comp_id + 1).astype(np.int32)
                    n_comp = int(comp_id.max())
                    tk_all = np.asarray(tape_f.keys(), dtype=np.int64)
                    tbk_all = ((tk_all // w_t) // BLOCK) * bw_t + ((tk_all % w_t) // BLOCK)
                    pos_t = np.searchsorted(unconf_bk, tbk_all)
                    in_u = (pos_t < nu) & (unconf_bk[np.minimum(pos_t, nu - 1)] == tbk_all)
                    if in_u.any():
                        up_v, dn_v, no_v = tape_f.events()
                        c_hit = comp_id[pos_t[in_u]]
                        tu = np.bincount(c_hit, weights=np.asarray(up_v, dtype=np.float64)[in_u], minlength=n_comp + 1)
                        td = np.bincount(c_hit, weights=np.asarray(dn_v, dtype=np.float64)[in_u], minlength=n_comp + 1)
                        tn = np.bincount(c_hit, weights=np.asarray(no_v, dtype=np.float64)[in_u], minlength=n_comp + 1)
                        r_star = float(r["ev"]["rate_tissue"])
                        yes_s = math.log(2.0 * r_star) / SHARED
                        nay_s = math.log(2.0 * (1.0 - r_star)) / SHARED
                        llr = 2.0 * yes_s * np.minimum(tu, td) + nay_s * tn
                        llr[0] = -1.0
                        need_k = 2.0 * math.log(max(n_comp, 2))
                        win_bk = unconf_bk[(llr > need_k)[comp_id]]
                        if win_bk.size:
                            wr0 = (win_bk // bw_t) * BLOCK
                            wc0 = (win_bk % bw_t) * BLOCK
                            adds = []
                            for dr in range(BLOCK):
                                rr = wr0 + dr
                                m_r = rr < h_t
                                for dc in range(BLOCK):
                                    cc = wc0 + dc
                                    m_rc = m_r & (cc < w_t)
                                    if m_rc.any():
                                        adds.append(rr[m_rc] * w_t + cc[m_rc])
                            if adds:
                                tissue.keys = np.union1d(tissue.keys, np.concatenate(adds))
        del tape_f
    else:
        up, dn, no, seen = f.votes(s, L)[:4]
        tissue, r["ev"] = _tissue(K, up, dn, no, seen, threads=f.threads, save=True, pooled=False)
        if rescue_nuc and L == 1 and f.nuc is not None and tissue.any():
            inside_n = f.nuc >= 0
            if inside_n.any():
                _, px_c, _, _, _, _ = f.grid(s, COARSE, L)
                place_c = GRID * COARSE
                r_in = np.clip(((f.Y[inside_n] + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, tissue.shape[0] - 1)
                c_in = np.clip(((f.X[inside_n] + 0.5 * px_c) / px_c).astype(np.int64) // place_c, 0, tissue.shape[1] - 1)
                has_nuc = np.zeros(tissue.shape, dtype=np.bool_)
                has_nuc[r_in, c_in] = True
                unconf_pool = (K.pool(has_nuc, BLOCK) > 0) & (~(K.pool(tissue, BLOCK) > 0))
                if unconf_pool.any():
                    lbl_p, n_comp = K.label_2d(unconf_pool)
                    if n_comp > 0:
                        r_star = float(r["ev"]["rate_tissue"])
                        yes_s = math.log(2.0 * r_star) / SHARED
                        nay_s = math.log(2.0 * (1.0 - r_star)) / SHARED
                        U_p = K.pool(up, BLOCK).astype(np.float64)
                        D_p = K.pool(dn, BLOCK).astype(np.float64)
                        N_p = K.pool(no, BLOCK).astype(np.float64)
                        tu = np.bincount(lbl_p.ravel(), weights=U_p.ravel(), minlength=n_comp + 1)
                        td = np.bincount(lbl_p.ravel(), weights=D_p.ravel(), minlength=n_comp + 1)
                        tn = np.bincount(lbl_p.ravel(), weights=N_p.ravel(), minlength=n_comp + 1)
                        llr = 2.0 * yes_s * np.minimum(tu, td) + nay_s * tn
                        llr[0] = -1.0
                        need_k = 2.0 * math.log(max(int(n_comp), 2))
                        sel_p = (llr > need_k)[lbl_p]
                        if sel_p.any():
                            tissue |= np.repeat(np.repeat(sel_p, BLOCK, 0), BLOCK, 1)[:tissue.shape[0], :tissue.shape[1]]
        del up, dn, no, seen
    if not tissue.any():
        return r

    planes = L

    def stand(wide: float) -> None:
        L = (_layers(f, wide) if planes > 1 else 1) if nuclear > 0.0 else planes
        layer, px, h, w_px, k, kz = f.grid(wide, FINE, L)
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
                float(FINE), 256 if L == 1 else 64, 44, f.threads,
            )
            return at

        at = pixels()
        if nuclear > 0.0:
            r["rims"] = K.climb_rims(
                at, f.X, f.Y, layer, f.half, f.Wq, f.start,
                f.side, f.nx, f.ny, px, h, w_px, L, k, kz, float(FINE), 256 if L == 1 else 64, f.threads,
            )
        else:
            climb_map(at, 2)
        peak, hill = K.distinct(at)
        del at

        place = GRID * FINE * (s / wide)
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
    stand(nuclear or s)
    return r


def _lean(f: _Field, r: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    """How much more often is every molecule's gene met inside a cell than outside?

    A nucleus is rich in some genes and poor in others, and so is the space around it.  Two phases are fitted inside the
    hills, by the genes and the density of the molecules of the other gene half around every molecule.  A hill is
    compared with itself only, so that neither cell types nor tissue enter.  Which phase is the inside?  The one whose
    genes stand on tops: the cells' own votes, taken on the map of the gene weights, tell tops from passes."""
    s, L = r["s"], r["L"]
    layer, px, h, w, k, kz = f.grid(s, COARSE, L)
    hill = np.where(r["alive"][r["hill"]], r["hill"], -1).astype(np.int32)
    n_hills = int(r["peak"].size)
    window = 4.0 * math.pi * COARSE ** 2 * (2.0 * math.sqrt(math.pi) if L > 1 else 1.0)
    lean, rounds, rise, share, spread = f.K.two_phases(
        f.X, f.Y, layer, f.half, f.Wq, f.gene, hill, f.start, f.side, f.nx, f.ny, px, h, w, L, k, kz,
        int(f.gene.max()) + 1, n_hills, window, (_WEIGHT_SCALE if f.Wq.size else 1.0), TIGHT, 1000, (256 if L == 1 else 64), f.threads,
    )
    info = dict(rounds=int(rounds), spread=float(spread), density_ratio=float(math.exp(rise)), share=float(share), tops=0, passes=0)
    if spread <= 0.0:
        return lean, info
    unit = np.rint(lean * _WEIGHT_SCALE ** 2).astype(np.int64)[f.gene]
    on = hill >= 0
    held = np.bincount(hill[on], minlength=n_hills)
    middle = np.rint(np.bincount(hill[on], weights=unit[on], minlength=n_hills) / np.maximum(held, 1)).astype(np.int64)
    unit = np.where(on, unit - middle[np.maximum(hill, 0)], 0)
    up, dn = f.tally(s, L, unit)
    info.update(tops=max(up, dn), passes=min(up, dn))
    if dn > up:
        lean, info["density_ratio"], info["share"] = -lean, 1.0 / info["density_ratio"], 1.0 - info["share"]
    return lean, info


def _around(f: _Field, s: float, hill, home, alive, held, share, nuc, living, z, bridge: float, apart=None, known=None, cache=None) -> dict[str, Any]:
    """The nearest nucleus of every molecule, the chance to be of its cell by the distance, and how far to go.

    A molecule at some distance is of its nearest nucleus as often as it stands on that nucleus's hill, less what the
    hill holds of other things.  A law that is known already is taken over; only the nuclei are new."""
    live = alive[hill]
    inside = nuc >= 0
    step = s / 8.0
    if cache is not None:
        d2, who, d2_next, after = cache
        live = live & (who >= 0)
        far = np.where(live & ~inside, np.minimum(np.sqrt(np.where(live, d2, 0.0)) / step, float(FAR)), -1.0).astype(np.float32)
    else:
        d2, who = f.nearest(z, live, nuc_override=nuc)
        live = live & (who >= 0)
        far = np.where(live & ~inside, np.minimum(np.sqrt(np.where(live, d2, 0.0)) / step, float(FAR)), -1.0).astype(np.float32)
        if known is not None:
            return dict(known, who=who, far=far, live=live, inside=inside)
        # The next nucleus of every molecule: were its own missing, the molecule would seem to be of that cell.
        d2_next, after = f.K.next_nearest(f.X, f.Y, z, nuc, alive[hill], who, f.start, f.nx, f.ny, f.threads)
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
    near = np.where(fooled, np.minimum(np.sqrt(np.where(fooled, d2_next, 0.0)) / step, float(FAR)), -1.0).astype(np.int16)
    sees = inside & live
    n_in = float(sees.sum() if f.mass is None else f.mass[sees].sum())
    base = float(own_share[sees].sum(dtype=np.float64) if f.mass is None else np.dot(own_share[sees], f.mass[sees])) / max(n_in, 1e-9)
    m = _tally(bins, live, f.mass)
    used = np.nonzero(m > 0.0)[0]
    m = m[used]
    weight = f.mass
    mw = _tally(bins, live, weight)[used]
    # The nucleus itself tells how much of a cell's own density the hills show.
    own = np.where(mw > 0.0, np.minimum(_tally(bins, own_share, weight)[used] / np.maximum(mw, 1e-9) / max(base, 1e-9), 1.0), 0.0)
    false = missing * _tally(near, fooled, f.mass)[used]
    own *= np.clip(1.0 - false / np.maximum(_tally(bins, on_home, f.mass)[used], 1e-9), 0.0, 1.0)
    chance = np.zeros(FAR + 2, dtype=np.float64)
    # Nuclear molecules are given.
    chance[-1] = 1.0
    reach, best = 0.0, 0.0
    if used.size:
        chance[used] = _decreasing(own, m)
        reach, best = _reach(used, m, chance)
        reach = max(reach, min(float(FAR), float(bridge / step)))
    return dict(who=who, far=far, live=live, inside=inside, chance=chance, reach=reach, best=best, missing=missing, base=base, m=m, used=used, _cache=(d2, who, d2_next, after))


def _homes(f: _Field, hill: np.ndarray, n_hills: int) -> np.ndarray:
    """The hill that holds most molecules of every given nucleus."""
    inside = f.nuc >= 0
    u, cnt = np.unique(f.nuc[inside].astype(np.int64) * n_hills + hill[inside], return_counts=True)
    a, b = u // n_hills, u % n_hills
    q = np.lexsort((-cnt, a))
    return b[q[np.r_[True, np.diff(a[q]) != 0]]].astype(np.int32)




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
    n = int(x.size)
    info: dict[str, Any] = dict(
        n_tx=n, n_cells=0, nan_count=0, converged=True, backend=active_backend,
        width=0.0, layers=1, dim=2,
        evidence=dict(votes=0, rate=0.5, need=0.0, log_e=0.0),
    )
    cell = np.zeros(n, dtype=np.int64)
    post = np.zeros(n, dtype=np.float64)
    if n < 32 or float(np.ptp(x)) <= 0.0 or float(np.ptp(y)) <= 0.0:
        info["t"] = round(time.time() - t0, 4)
        return cell, post, info


    if prior_cell_id is not None and not (prior_cell_id > 0).any():
        prior_cell_id = None

    g_codes = _codes(gene_id)
    f = _Field(x, y, z, g_codes, prior_cell_id, weights, max(1, int(n_threads)), K)
    del g_codes
    if f.collinear:
        info["t"] = round(time.time() - t0, 4)
        return cell, post, info
    s, L, scan = _scale(f)
    K.trim_heap()
    deep = L > 1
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
        width_at = _nuclear_width(f, s_init, deep)
        rung, w = width_at(1.0)
        if s <= 0.0 and deep and w > 0.0:
            L = _layers(f, w)
        K.trim_heap()
        r = _hills(f, s, L, nuclear=w)
        s, L = w, r["L"]
        K.trim_heap()
    else:
        r = _hills(f, s, L)
        if r["hill"] is not None:
            lean, info["phases"] = _lean(f, r)
            info["first_width"] = float(s * f.scale)
            if info["phases"]["spread"] > 0.0:
                likely = np.exp(lean)[f.gene]
                f.weigh(likely if f.mass is None else likely * f.mass)
                s = _retune(f, s, deep)
            K.trim_heap()
            if info["phases"]["spread"] > 0.0 or s * f.scale != info["first_width"]:
                r = None
                L = _layers(f, s) if deep else 1
                r = _hills(f, s, L)
                K.trim_heap()
    if z is not None and s > 0.0 and int(L) == 1 and r.get("hill") is not None:
        warnings.warn(
            "Axial (z) layers did not separate; using 2D segmentation.",
            UserWarning,
            stacklevel=3,
        )
    info.update(
        width=float(s * f.scale),
        layers=int(L),
        dim=(3 if int(L) > 1 else 2),
        scan=[[round(float(a * f.scale), 4), round(float(b), 2)] for a, b in zip(*scan)],
        t_scale=round(time.time() - t0, 4),
    )
    if r["ev"] is not None:
        info["evidence"] = r["ev"]
    if r["hill"] is None:
        info["t"] = round(time.time() - t0, 4)
        return cell, post, info
    peak, hill, alive, pixels, climb_map = r["peak"], r["hill"], r["alive"], r["pixels"], r["climb_map"]
    layer, px, h, w_px, k, kz = r["grid"]
    hw = h * w_px
    far = np.full(f.n, -1, dtype=np.int16)

    cell_sub = cell if f.n == n else np.zeros(f.n, dtype=np.int64)
    post_sub = post if f.n == n else np.zeros(f.n, dtype=np.float64)

    if f.nuc is None:
        number = np.cumsum(alive, dtype=np.int64) * alive.astype(np.int64)
        again = np.zeros(f.n, dtype=np.uint8)
        for q in (0, 1):
            if hasattr(K, "climb_pair"):
                at_q = pixels()
                top = peak.copy()
                K.climb_pair(
                    at_q, top, q, f.X, f.Y, layer, f.half, f.Wq, f.start,
                    f.side, f.nx, f.ny, px, h, w_px, L, k, kz, float(FINE), 256 if L == 1 else 64, f.threads,
                )
            else:
                top = climb_map(peak.copy(), q)
                at_q = climb_map(pixels(), q)
            for c in _parts(f.n):
                again[c] += (at_q[c] == top[hill[c]])
            del at_q, top
        at = pixels()
        # The ordered image is no longer read. Release it before the
        # distance histogram and both returned arrays are populated.
        r = pixels = climb_map = None
        del f.X, f.Y, f.Z, f.half, f.Wq, f.start, layer
        _xy_step = 8.0 / float(FINE)
        for c in _parts(f.n):
            a, b = at[c], peak[hill[c]]
            dr = (a % hw) // w_px - (b % hw) // w_px
            dc = (a % w_px) - (b % w_px)
            dl = (a // hw) - (b // hw)
            d_bin = np.sqrt((dr * _xy_step) ** 2 + (dc * _xy_step) ** 2 + (dl * 8.0) ** 2)
            far[c] = np.minimum(d_bin, float(FAR)).astype(np.int16)
        del at, a, b, dr, dc, dl, d_bin
        chance = 0.5 * _fades(far, again, w=f.mass)[2]
        for c in _parts(f.n):
            i = f.order[c]
            cell_sub[i] = number[hill[c]]
            post_sub[i] = np.where(alive[hill[c]], chance[far[c]], 0.0)
    else:
        inside = f.nuc >= 0
        w_all = np.ones(f.n) if f.mass is None else f.mass.astype(np.float64)
        tried = {rung}
        while True:
            peak, hill, alive, pixels = r["peak"], r["hill"], r["alive"], r["pixels"]
            layer, px, h, w_px, k, kz = r["grid"]
            hw, L = h * w_px, r["L"]
            home = _homes(f, hill, peak.size)
            # A nucleus outside of the tissue must not stand between a molecule and the nuclei inside.
            nuc_alive = alive[home]
            nuc_live = np.where(inside, np.where(nuc_alive[np.maximum(f.nuc, 0)], f.nuc, -1), -1).astype(np.int32)
            inside_live = nuc_live >= 0
            if not np.any(inside_live):
                info["nuclei_kept"] = 0.0
                info["t"] = round(time.time() - t0, 4)
                return cell, post, info
            level, *rims = r.pop("rims")
            share = _own_share(peak, hill, level, rims)
            tall = np.zeros(peak.size, dtype=np.float64)
            np.maximum.at(tall, hill, level)
            del level, rims
            held = np.bincount(hill, weights=f.mass, minlength=peak.size).astype(np.float64)
            given = np.zeros(peak.size, dtype=np.bool_)
            given[home[nuc_alive]] = True
            sure, q_given = np.zeros(peak.size, dtype=np.float64), 1.0
            if np.any(alive & ~given):
                at = pixels()
                crown = np.zeros(f.n, dtype=np.bool_)
                for c in _parts(f.n):
                    a, b = at[c], peak[hill[c]]
                    dr, dc, dl = (a % hw) // w_px - (b % hw) // w_px, (a % w_px) - (b % w_px), (a // hw) - (b // hw)
                    crown[c] = (dr * dr + dc * dc) * px * px + (dl * s) ** 2 <= f.core**2
                del at, a, b, dr, dc, dl
                look = np.column_stack([
                    np.log(np.maximum(held, 1.0)),
                    np.log(np.maximum(tall, 1e-9)),
                    _nuclear_tops(K, f.gene, hill, inside_live, crown, peak.size, f.threads, f.mass),
                ])
                has = given.copy()
                # A hill whose top stands in a given nucleus has a nucleus, whatever hill holds most of it.
                has |= 2.0 * np.bincount(hill[crown & inside_live], weights=w_all[crown & inside_live], minlength=peak.size) > np.bincount(hill[crown], weights=w_all[crown], minlength=peak.size)
                seen = np.nonzero(alive & (has <= given))[0]
                if seen.size and not has[seen].all():
                    sure[seen], q_given = _missed(K, look[seen], has[seen], np.maximum(np.bincount(home[nuc_alive], minlength=peak.size), 1)[seen][has[seen]].astype(np.float64), f.threads)
                del look, has, seen
            other, w = width_at(q_given)
            if other in tried:
                break
            tried.add(other)
            s = w
            r["stand"](w)
        info.update(nuclei_given=q_given, widths_tried=len(tried), width=float(s * f.scale), layers=int(L), dim=(3 if int(L) > 1 else 2))
        r.pop("stand", None)
        width_at = None
        del f.half, f.Wq, layer, inside, f.nuc
        live = alive[hill]

        if L == 1:
            z_nn = np.empty(0, dtype=np.float32)
        else:
            f.Z *= f.depth
            z_nn = f.Z.astype(np.float32)
        del f.Z
        bridge = 0.0
        live_n = np.nonzero(nuc_alive)[0]
        if live_n.size >= 2:
            nl_id = nuc_live[inside_live]
            n_tot = int(f.names.size)
            w_in = f.mass[inside_live] if f.mass is not None else None
            if w_in is None:
                wn = np.bincount(nl_id, minlength=n_tot).astype(np.float64)
                cx_n = np.bincount(nl_id, weights=f.X[inside_live], minlength=n_tot) / np.maximum(wn, 1.0)
                cy_n = np.bincount(nl_id, weights=f.Y[inside_live], minlength=n_tot) / np.maximum(wn, 1.0)
                dx_n = f.X[inside_live] - cx_n[nl_id]
                dy_n = f.Y[inside_live] - cy_n[nl_id]
                r2_n = np.bincount(nl_id, weights=dx_n * dx_n + dy_n * dy_n, minlength=n_tot)
                if L > 1:
                    cz_all = np.bincount(nl_id, weights=z_nn[inside_live], minlength=n_tot) / np.maximum(wn, 1.0)
                    dz_n = z_nn[inside_live] - cz_all[nl_id]
                    r2_n += np.bincount(nl_id, weights=dz_n * dz_n, minlength=n_tot)
                    cz_live = cz_all[live_n]
                else:
                    cz_live = np.empty(0, dtype=np.float64)
            else:
                wn = np.bincount(nl_id, weights=w_in, minlength=n_tot)
                cx_n = np.bincount(nl_id, weights=w_in * f.X[inside_live], minlength=n_tot) / np.maximum(wn, 1e-9)
                cy_n = np.bincount(nl_id, weights=w_in * f.Y[inside_live], minlength=n_tot) / np.maximum(wn, 1e-9)
                dx_n = f.X[inside_live] - cx_n[nl_id]
                dy_n = f.Y[inside_live] - cy_n[nl_id]
                r2_n = np.bincount(nl_id, weights=w_in * (dx_n * dx_n + dy_n * dy_n), minlength=n_tot)
                if L > 1:
                    cz_all = np.bincount(nl_id, weights=w_in * z_nn[inside_live], minlength=n_tot) / np.maximum(wn, 1e-9)
                    dz_n = z_nn[inside_live] - cz_all[nl_id]
                    r2_n += np.bincount(nl_id, weights=w_in * (dz_n * dz_n), minlength=n_tot)
                    cz_live = cz_all[live_n]
                else:
                    cz_live = np.empty(0, dtype=np.float64)
            rms_live = np.sqrt(r2_n[live_n] / np.maximum(wn[live_n], 1e-9))
            bridge = float(K.nuclear_bridge_half(cx_n[live_n], cy_n[live_n], cz_live, rms_live, f.threads))
            del nl_id, wn, cx_n, cy_n, dx_n, dy_n, r2_n, cz_live, rms_live
        del live_n
        law = _around(f, s, hill, home, alive, held, share, nuc_live, nuc_alive, z_nn, bridge)
        names, n_new = f.names, 0
        if np.any(sure > 0.0):
            beside = given[hill] & ~inside_live
            precise = min(float(np.dot(share[beside], w_all[beside]) / max(float(w_all[beside].sum()), 1e-9)) / max(law["base"], 1e-9), 1.0)
            del beside
            # As many new cells as make the F1 to expect over all cells greatest.
            m, used, chance, reach = law["m"], law["used"], law["chance"], law["reach"]
            free = (sure[hill] > 0.0) & ~inside_live
            size = np.bincount(hill[free], weights=w_all[free], minlength=peak.size)
            del free
            of = np.nonzero((sure > 0.0) & (size > 0.0))[0]
            of = of[np.argsort(-sure[of], kind="stable")]
            taken = used < reach
            right, took, all_of = float(np.dot(m[taken], chance[used[taken]])), float(m[taken].sum()), float(np.dot(m, chance[used])) + precise * float(np.dot(sure, size))
            f1 = 2.0 * (right + precise * np.cumsum(sure[of] * size[of])) / (took + np.cumsum(size[of]) + all_of)
            # Hills of one chance stand or fall together.
            last = np.nonzero(np.r_[sure[of][1:] != sure[of][:-1], True])[0] if of.size else of
            if of.size and float(f1[last].max()) > 2.0 * right / max(took + all_of, 1e-9):
                pick = np.sort(of[: last[int(np.argmax(f1[last]))] + 1])
                n_new = pick.size
                # A new cell gets a nucleus, too: what stands around the top of its hill.
                seat = np.full(peak.size, -1, dtype=np.int64)
                seat[pick] = f.names.size + np.arange(n_new)
                law = _around(f, s, hill, home, alive, held, share, nuc_live, nuc_alive, z_nn, bridge, apart=(seat[hill] >= 0) & ~inside_live, cache=law.pop("_cache", None))
                nuc_live = np.where(crown & ~inside_live & (seat[hill] >= 0), seat[hill], nuc_live).astype(np.int32)
                names = np.r_[f.names, int(f.names.max()) + 1 + np.arange(n_new)]
                home, nuc_alive = np.r_[home, pick], np.r_[nuc_alive, np.ones(n_new, dtype=np.bool_)]
                law = _around(f, s, hill, home, alive, held, share, nuc_live, nuc_alive, z_nn, bridge, known=law)
        r = pixels = climb_map = None
        chance, reach, far, who, live = law["chance"], law["reach"], law["far"], law["who"], law["live"]
        if law["used"].size:
            info.update(reach=float(reach * s * f.scale / 8.0), threshold=float(chance[min(FAR, max(int(math.ceil(reach)) - 1, 0))]) if reach > 0.0 else 1.0, expected_f1=law["best"])
        info.update(cells_without_nucleus=n_new, nuclei_kept=float(nuc_alive.mean()), nuclei_missing=law["missing"], own_share_nuclear=law["base"], same_hill_nuclear=law["base"])
        for c in _parts(f.n):
            i = f.order[c]
            on = live[c] & (far[c] < reach)
            w_safe = np.maximum(who[c], 0)
            cell_sub[i] = np.where(on, names[w_safe], 0)
            post_sub[i] = np.where(on, chance[far[c].astype(np.int16)] * np.where(w_safe >= f.names.size, sure[home[w_safe]], 1.0), 0.0)

    if f.n != n:
        cell[f.keep_idx] = cell_sub
        post[f.keep_idx] = post_sub

    mx_c = int(cell.max()) if cell.size else 0
    info["n_cells"] = int((np.bincount(cell) > 0)[1:].sum()) if mx_c < 4 * n else int(np.unique(cell[cell > 0]).size)
    K.trim_heap()
    info["t"] = round(time.time() - t0, 4)
    return cell, post, info
