"""Blind 2D nuclear-stain registration and label auto-repair (zero tuning knobs).

Given 2D transcript coordinates ``(x, y)``, gene identifiers, and recorded nuclear
labels (``0`` = outside nuclei, ``> 0`` = nucleus ID), :func:`locate_stain` detects
whether the nuclear stain is aligned with the transcript cloud (``"sound"``),
rigidly or affinely displaced (``"moved"``), or uninformative (``"cannot tell"``),
using no marker gene list, no field-of-view borders, and no micron constants.
:func:`relabel_stain` transfers the recorded nuclear labels along the recovered
displacement field.

Scope: operates strictly in 2D ``(x, y)``; axial ``z`` coordinates (when present in
3D spatial tables) are ignored by stain registration and preserved unchanged.
"""
from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import scipy.sparse as sp
from scipy.fft import irfft2, next_fast_len, rfft2
from scipy.special import ndtri
from scipy.sparse.csgraph import connected_components
from scipy.spatial import ConvexHull, QhullError, cKDTree
from scipy.special import ndtri

from ._blas_guard import single_thread_blas

try:
    from . import _stain as _cpp_mod
except Exception:
    _cpp_mod = None

# Dimensionless registration grid geometry (all lengths are fractions of measured nuclear radius)
FINE = 4  # pixels per nuclear radius
SIDE = 4 * FINE  # pixels along the smallest voting square (16)
REACH = 16 * FINE  # search radius in pixels in every direction (64)
EVERY = 2  # pixel stride between coarse candidate displacements (half a nuclear radius)
GROUP = 8  # squares along a group in which displacements are proposed
SMALL = 32 * FINE  # smallest tile width for per-gene matched filtering (128 px; largest is 4x)
W = 2 * REACH // EVERY + 1  # 65
S = W * W  # 4225 candidate places tried
_STD_Q99_Q90 = float(ndtri(0.99) - ndtri(0.90))  # unit-normal 90th-to-99th quantile gap
WIDE = 2 * REACH + 1  # 129 pixel-resolution displacements per axis
SLOTS = (GROUP // 2) ** 2  # 16 proposal slots per group
ROOM = 2 * (REACH // SIDE) + 4  # 12 empty squares retained between disjoint tissue pieces
STEP = float(np.log(2.638))  # 2D square-lattice self-avoiding border penalty per step (nats)
BINS = 128  # quantile curve points stored per voting square
SCORE = np.ascontiguousarray(ndtri(1.0 - (np.arange(S) + 0.5) / S), dtype=np.float64)
RING = np.array([[p, q] for p in range(-2, 3) for q in range(-2, 3)], dtype=np.int64)
SURFACE = np.ascontiguousarray(
    np.linalg.pinv(
        np.c_[np.ones(25), RING, RING[:, 0] ** 2 / 2, RING[:, 0] * RING[:, 1], RING[:, 1] ** 2 / 2]
    ).T,
    dtype=np.float64,
)
_MAX_FIRST_PARTS = 4  # target clear seed parts for affine/shift initialization
_MAX_FIRST_SCAN = 16  # candidate tiles scanned per scale in descending `says` order (open empirical cliff #29)


def _require_core():
    if _cpp_mod is None:
        raise RuntimeError(
            "SEPTUM C++20 extension (_stain) is required for blind stain registration."
        )
    return _cpp_mod


def _codes(v: np.ndarray) -> tuple[int, np.ndarray]:
    """Return ``(n_unique, inverse_codes)`` using an O(N) lookup table for small integers."""
    v = np.asarray(v).ravel()
    if v.dtype.kind in "iu" and len(v) and v.min() >= 0 and v.max() < 4 * len(v) + 1_000_000:
        t = np.zeros(int(v.max()) + 1, np.int64)
        t[v] = 1
        t = np.cumsum(t)
        return int(t[-1]), (t[v] - 1).astype(np.int64, copy=False)
    u, i = np.unique(v, return_inverse=True)
    return len(u), i.ravel().astype(np.int64, copy=False)


def _sorted(k: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    return _require_core().stain_sorted(np.ascontiguousarray(k, dtype=np.int64), int(m))


def _evidence(a: float, b: float) -> float:
    return float(_require_core().stain_evidence(float(a), float(b)))


def _beside(pairs: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    return _require_core().stain_beside(np.ascontiguousarray(pairs, dtype=np.int64), int(n))


def _flow(end: np.ndarray, cap: np.ndarray, near: np.ndarray, back: np.ndarray) -> np.ndarray:
    return _require_core().stain_flow(
        np.ascontiguousarray(end, dtype=np.int64),
        np.ascontiguousarray(cap, dtype=np.int64),
        np.ascontiguousarray(near, dtype=np.int64),
        np.ascontiguousarray(back, dtype=np.int64),
    )


def _cut(cost: np.ndarray, lab: np.ndarray, new: int, near: np.ndarray, back: np.ndarray) -> np.ndarray:
    return _require_core().stain_cut(
        np.ascontiguousarray(cost, dtype=np.float64),
        np.ascontiguousarray(lab, dtype=np.int64),
        int(new),
        np.ascontiguousarray(near, dtype=np.int64),
        np.ascontiguousarray(back, dtype=np.int64),
    )


def nuclear_radius(X: np.ndarray, nucleus: np.ndarray) -> float:
    """Measure typical nuclear radius directly from recorded nuclear transcript clouds.

    Splits transcripts sharing a nucleus ID across distant locations into separate
    connected components so field-restarting IDs and stray labels do not inflate
    the estimate. Deduplicates ``(x, y)`` per nucleus before nearest-neighbor
    spacing so quantized grids (e.g. 2 um Visium HD or 1 um integer pixels) keep
    finite positive extent, and normalizes coordinates before quasi-random
    subsampling for exact scale invariance across arbitrary units.
    """
    k = np.flatnonzero(nucleus > 0)
    if len(k) < 2:
        return 0.0
    m, i = _codes(nucleus[k])
    Y = X[k] - X[k].min(0)
    span = float(Y.max())
    if not (math.isfinite(span) and span > 0.0):
        return 0.0
    if len(k) <= 20000:
        some = np.arange(len(k))
    else:
        Y_norm = (Y / span) * math.sqrt(float(len(k)))
        key = (Y_norm @ np.array([0.7548776662, 0.5698402910])) % 1.0
        some = np.flatnonzero(key <= np.partition(key, 20000)[20000])
    use = np.zeros(m, bool)
    use[i[some]] = True
    k = np.flatnonzero(use[i])
    some = np.searchsorted(k, some)
    Y, i = Y[k], i[k]
    y_max = float(Y.max())
    if not (math.isfinite(y_max) and y_max > 0.0):
        return 0.0
    T = np.c_[Y, i * (4.0 * y_max + 1.0)]
    T_uniq, inv_u = np.unique(T, axis=0, return_inverse=True)
    if len(T_uniq) < 2:
        return 0.0
    near = cKDTree(T_uniq).query(T_uniq[inv_u[some]], k=2)[0][:, 1]
    near = near[(near > 0.0) & (near <= 2.0 * y_max)]
    if len(near) == 0:
        return 0.0
    med_near = float(np.median(near))
    if not (math.isfinite(med_near) and med_near > 0.0):
        return 0.0
    c = (Y / (6.0 * med_near)).astype(np.int64)
    h, w = (int(v) + 2 for v in c.max(0))
    key_c, j = np.unique((i * h + c[:, 0]) * w + c[:, 1], return_inverse=True)
    pairs = []
    for d in (1, w - 1, w, w + 1):
        q = np.minimum(np.searchsorted(key_c, key_c + d), len(key_c) - 1)
        ok = key_c[q] == key_c + d
        if ok.any():
            pairs.append(np.c_[np.flatnonzero(ok), q[ok]])
    if pairs:
        p, q_idx = np.concatenate(pairs).T
        graph = sp.coo_matrix((np.ones(len(p)), (p, q_idx)), shape=(len(key_c), len(key_c)))
    else:
        graph = sp.coo_matrix((len(key_c), len(key_c)))
    n, part = connected_components(graph, directed=False)
    part = part[j.ravel()]
    size = np.bincount(part, minlength=n)
    Y = Y - np.stack([np.bincount(part, Y[:, a], minlength=n) / size for a in (0, 1)], 1)[part]
    v = 2.0 * np.bincount(part, (Y**2).sum(1), minlength=n) / np.maximum(size - 1, 1)
    part = part[some]
    part = part[size[part] > 1]
    return float(np.sqrt(np.median(v[part]))) if len(part) else 0.0


def _nuclear_radii(X: np.ndarray, nucleus: np.ndarray) -> tuple[float, float]:
    """Return (median, 90th-percentile) nuclear radius across spatial nuclear components."""
    X = np.asarray(X, dtype=np.float64)
    n_arr = np.asarray(nucleus)
    inside = n_arr > 0
    if not inside.any():
        return 0.0, 0.0
    Y = X[inside]
    n_ids = n_arr[inside]
    _, k = _codes(n_ids)
    counts = np.bincount(k)
    m = len(counts)
    mu = np.stack([np.bincount(k, Y[:, a], minlength=m) / np.maximum(counts, 1) for a in (0, 1)], 1)
    r2 = 2.0 * np.bincount(k, ((Y - mu[k]) ** 2).sum(1), minlength=m) / np.maximum(counts - 1, 1)
    ok = counts > 1
    if not ok.any():
        return 0.0, 0.0
    r_med = nuclear_radius(X, nucleus)
    # Upper-quantile radius across distinct nuclei (90th pct) catches heteroscedastic large-nuclei FOVs
    # whose misregistration exceeds 16 * r_med!
    r_hi = float(np.sqrt(np.quantile(r2[ok], 0.90)))
    return r_med, max(r_med, r_hi)


def _blur(P: np.ndarray, s: float, workers: int) -> np.ndarray:
    """Separable mirrored Gaussian blur of ``s`` pixels."""
    if not s:
        return P
    core = _require_core()
    x = np.arange(int(4 * s + 0.5) + 1)
    w = np.exp(-x * x / (2.0 * s * s))
    w = np.ascontiguousarray(w / (2.0 * w.sum() - 1.0), dtype=np.float32)
    P32 = np.ascontiguousarray(P, dtype=np.float32)
    t1 = core.stain_taps(P32, w, workers)
    t2 = core.stain_taps(np.ascontiguousarray(t1.T, dtype=np.float32), w, workers)
    return np.ascontiguousarray(t2.T, dtype=np.float32)


def _count(at: np.ndarray, w: np.ndarray | None, shape: tuple[int, int]) -> np.ndarray:
    return np.bincount(at, weights=w, minlength=shape[0] * shape[1]).reshape(shape).astype(np.float32)


def _nuclear_picture(at: np.ndarray, inside: np.ndarray, shape: tuple[int, int], workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Nuclear transcript fraction per pixel (empty pixels interpolated radially), plus count map."""
    n = _count(at, None, shape)
    m = _count(at, inside.astype(np.float32), shape)
    out = m / np.maximum(n, 1.0)
    left = n == 0
    s = 1
    while left.any() and s <= SIDE:
        a, b = _blur(m, s, workers), _blur(n, s, workers)
        k = left & (b > 1e-3)
        out[k] = a[k] / b[k]
        left &= ~k
        s *= 2
    out[left] = m.sum() / n.sum()
    return out, n


def _whiten(F: np.ndarray, full: tuple[int, int], power: np.ndarray, workers: int) -> np.ndarray:
    """Divide each spatial frequency of ``F`` by the isotropic fluctuation power spectrum."""
    core = _require_core()
    at = np.arange(len(power))
    k = power > 0
    v = np.interp(at, at[k], power[k]) if k.any() else np.ones(len(power), dtype=np.float64)
    divided = core.stain_divide(F, int(full[0]), int(full[1]), np.ascontiguousarray(v, dtype=np.float64), workers)
    return irfft2(divided, full, workers=workers)


def _even(K: np.ndarray, seen: np.ndarray, workers: int) -> tuple[np.ndarray, np.ndarray]:
    """Remove local mean over ``SIDE`` pixels and compute local variance."""
    K = np.where(seen, K, 0.0).astype(np.float32)
    K = np.where(seen, K - _blur(K, SIDE, workers), 0.0)
    return K, np.where(seen, _blur(K * K, SIDE, workers), 0.0)


def _split(P: np.ndarray, before: int = 0) -> np.ndarray:
    """Pad ``P`` with ``REACH`` margin and deinterleave modulo ``EVERY``."""
    h, w = (REACH + n - before + REACH + SIDE + (before - n) % EVERY for n in P.shape)
    o = np.zeros((h, w), np.float32)
    o[REACH - before : REACH - before + P.shape[0], REACH - before : REACH - before + P.shape[1]] = P
    return np.ascontiguousarray(o.reshape(h // EVERY, EVERY, w // EVERY, EVERY).transpose(1, 3, 0, 2))


def _patches(P: np.ndarray) -> np.ndarray:
    """Mean of ``P`` over ``SIDE x SIDE`` patches starting from ``-SIDE`` to ``n - 1``."""
    c = np.pad(np.cumsum(np.cumsum(P, 0, np.float64), 1), ((1, 0), (1, 0)))
    (a, b), (e, f) = (
        (np.clip(np.arange(-SIDE, n), 0, n), np.clip(np.arange(0, n + SIDE), 0, n)) for n in P.shape
    )
    return ((c[b][:, f] - c[a][:, f] - c[b][:, e] + c[a][:, e]) / float(SIDE**2)).astype(np.float32)


def _heard(K: np.ndarray, seen: np.ndarray, n: np.ndarray, workers: int):
    K, v = _even(K, seen, workers)
    return _split(K), _split(_patches(K), SIDE), _split(v), float((v * n).sum() / n.sum())


def _covered(n: np.ndarray, workers: int) -> np.ndarray:
    return _blur((n > 0).astype(np.float32), FINE, workers) > 0.02


def _every_gene(M: np.ndarray, ij: np.ndarray, g: np.ndarray, G: int, power: np.ndarray | None, workers: int):
    """Per-gene matched-filter evidence map over all pixel displacements in ``[-REACH, REACH]^2``."""
    core = _require_core()
    shape = M.shape
    full = tuple(next_fast_len(max(s, REACH) + REACH + 1, real=True) for s in shape)
    o, start = _sorted(g, G)
    I, J = np.ascontiguousarray(ij[o, 0], dtype=np.int64), np.ascontiguousarray(ij[o, 1], dtype=np.int64)
    N = np.diff(start)
    genes = np.flatnonzero(N > 1)
    if len(genes) == 0:
        return np.full((WIDE, WIDE), np.nan, dtype=np.float64), (
            np.zeros(96, dtype=np.float64) if power is None else power
        )
    F = lambda h: rfft2(h, full, workers=workers)
    if power is None:
        power = np.zeros(96, dtype=np.float64)
        for lot in (genes[a : a + 16] for a in range(0, len(genes), 16)):
            h = np.stack(
                [
                    _count(I[start[a] : start[a + 1]] * shape[1] + J[start[a] : start[a + 1]], None, shape)
                    for a in lot
                ]
            )
            h = F(h - h.mean((1, 2), keepdims=True))
            for k, a in enumerate(lot):
                power += core.stain_profile(h[k], int(full[0]), int(full[1]), 96, workers) / N[a]
    n = _count(I * shape[1] + J, None, shape)
    see = _covered(n, workers)
    K, _ = _even(_whiten(F(M - M.mean()), full, power, workers)[: shape[0], : shape[1]], see, workers)
    K_pad = np.ascontiguousarray(np.pad(K, REACH), dtype=np.float32)
    T = core.stain_all_places(K_pad, I, J, start, REACH, workers)[::-1].reshape(WIDE, WIDE)
    m2, m4 = (
        np.roll(irfft2(np.conj(F(p)) * F(n), full, workers=workers), (REACH, REACH), (0, 1))[:WIDE, :WIDE]
        / n.sum()
        for p in (np.where(see, K * K, 0.0), np.where(see, K**4, 0.0))
    )
    ok = m2 > 1e-6 * m2.max()
    m2 = np.where(ok, m2, 1.0)
    return (
        np.where(
            ok,
            (T / m2 - len(genes))
            / np.sqrt(2.0 * len(genes) + (np.maximum(m4 / m2**2, 1.0) - 3.0) * (1.0 / N[genes]).sum()),
            np.nan,
        ),
        power,
    )


def _stands_out(T: np.ndarray) -> tuple[np.ndarray, float]:
    t = T[np.isfinite(T)]
    if len(t) < 100:
        return np.zeros(2, int), -np.inf
    s = np.array(np.unravel_index(np.nanargmax(T), T.shape)) - REACH
    if int(np.abs(s).max()) >= REACH - 1:
        return s, -np.inf
    a, b = np.quantile(t, [0.9, 0.99])
    return s, float((t.max() - b) * np.log(10.0) / max(b - a, _STD_Q99_Q90) - np.log(len(t) / 100.0))


def _fewest(C: np.ndarray, pairs: np.ndarray, price: np.ndarray, spot: float, base: list[int]):
    """Exact minimum-cut MDL labeling over candidate maps with weak-region pruning."""
    n, m = C.shape
    lab = np.zeros(n, np.int64)
    one = np.arange(n)
    p, q = pairs.T if len(pairs) else (np.empty(0, np.int64), np.empty(0, np.int64))
    energy = lambda l: float(C[one, l].sum() + STEP * (l[p] != l[q]).sum() + price[np.unique(l)].sum())
    e = energy(lab)
    near, back = _beside(pairs, n)
    with np.errstate(invalid="ignore"):
        while True:
            old = e
            for a in np.argsort(
                (np.minimum(C, C[one, lab][:, None]) - C[one, lab][:, None]).sum(0), kind="stable"
            ):
                if np.maximum(C[one, lab] - C[:, a], 0.0).sum() <= (0.0 if (lab == a).any() else price[a]):
                    continue
                l = np.where(_cut(C[:, a] - C[one, lab], lab, int(a), near, back), int(a), lab)
                f = energy(l)
                if f < e - 1e-6:
                    lab, e = l, f
            if not e < old - 1.0:
                break
    while True:
        same = lab[p] == lab[q]
        k, part = connected_components(
            sp.coo_matrix((np.ones(int(same.sum())), (p[same], q[same])), shape=(n, n)), directed=False
        )
        own = np.zeros(k, np.int64)
        own[part] = lab
        at = np.arange(k)
        r = ~same
        cell = lambda i_idx, j_idx, val: np.bincount(i_idx * m + j_idx, weights=val, minlength=k * m).reshape(k, m)
        total = np.stack([np.bincount(part, weights=C[:, j], minlength=k) for j in range(m)], 1)
        touch = cell(part[p[r]], lab[q[r]], None) + cell(part[q[r]], lab[p[r]], None)
        with np.errstate(invalid="ignore"):
            loss = total - total[at, own][:, None] - STEP * touch
        may = touch > 0
        may[np.ix_(~np.isin(own, base), base)] = True
        may[at, own] = False
        loss = np.where(may, loss, np.inf)
        least = loss.min(1)
        to = loss.argmin(1)
        weak = np.zeros(k, bool)
        order = np.argsort(least, kind="stable")
        order = order[least[order] < spot]
        if len(order) == 0:
            gain = np.array(
                [
                    loss[own == a][:, base].min(1).sum() if price[a] > 0 and (own == a).any() else np.inf
                    for a in range(m)
                ]
            )
            a = int(np.argmin(gain - price))
            if not gain[a] < price[a]:
                return lab, energy(lab)
            weak[own == a] = True
            to = np.where(own == a, np.array(base)[loss[:, base].argmin(1)], to)
        else:
            touching = sp.coo_matrix((np.ones(int(r.sum())), (part[p[r]], part[q[r]])), shape=(k, k)).tocsr()
            touching = touching + touching.T
            taken = np.zeros(k, bool)
            for c in order:
                if not taken[c]:
                    weak[c] = True
                    taken[touching.indices[touching.indptr[c] : touching.indptr[c + 1]]] = True
        lab = np.where(weak[part], to[part], lab)


def _fit(ring: np.ndarray, place: np.ndarray, P: np.ndarray, step: int = EVERY):
    """One quadratic-surface Newton step for a shift or affine displacement map."""
    if len(P) < 4 or not np.isfinite(ring).all():
        return None
    c = ring @ SURFACE
    c[:, 1:3] /= step
    c[:, 3:] /= step**2
    g, H = c[:, 1:3], c[:, [3, 4, 4, 5]].reshape(-1, 2, 2)
    q = P.shape[1]
    A = np.einsum("ka,kb,kij->aibj", P, P, H).reshape(2 * q, 2 * q)
    b = np.einsum("ka,ki->ai", P, np.einsum("kij,kj->ki", H, place) - g).ravel()
    e = np.linalg.eigvalsh(A)
    return np.linalg.solve(A, b).reshape(q, 2) if e.max() < 1e-9 * e.min() else None


def _pack(v: np.ndarray) -> np.ndarray:
    """Compact empty glass stretches along an axis down to ``ROOM`` squares using O(N) memory."""
    s = v // SIDE
    used, inv = np.unique(s, return_inverse=True)
    skip = np.r_[0, np.cumsum(np.maximum(np.diff(used) - 1 - ROOM, 0))]
    return v - skip[inv] * SIDE


class _Tissue:
    def __init__(self, X: np.ndarray, g: np.ndarray, G: int, inside: np.ndarray, px: float, field, workers: int):
        self.G, self.px = G, px
        Y = X / px
        true = Y.astype(np.int64)
        self.ij = np.stack([_pack(true[:, a]) for a in (0, 1)], 1)
        self.shape = tuple(int(v) for v in self.ij.max(0) + 1)
        self.at = self.ij[:, 0] * self.shape[1] + self.ij[:, 1]
        self.nuclei, self.n = _nuclear_picture(self.at, inside, self.shape, workers)
        b = self.ij // SIDE
        self.wide = int(b[:, 1].max()) + 1
        self.fields, f = (1, 0) if field is None else _codes(field)
        f = (b[:, 0] * self.wide + b[:, 1]) * self.fields + f
        self.m, square = _codes(f)
        self.order, self.start = _sorted(square, self.m)
        self.size = np.diff(self.start)
        self.square = np.repeat(np.arange(self.m, dtype=np.int64), self.size)
        self.name = f[self.order[self.start[:-1]]]
        self.I = (self.name // self.fields // self.wide).astype(np.int64, copy=False)
        self.J = (self.name // self.fields % self.wide).astype(np.int64, copy=False)
        self.F = (self.name % self.fields).astype(np.int64, copy=False)
        self.corner = true[self.order[self.start[:-1]]] // SIDE * SIDE
        self.Y, self.ij, self.at, self.g, self.inside = (
            v[self.order] for v in (Y, self.ij, self.at, g, inside)
        )
        self.Z = self.Y - np.floor(self.Y) + self.ij
        self.pixel = ((self.ij[:, 0] % SIDE) * SIDE + self.ij[:, 1] % SIDE).astype(np.int64, copy=False)
        self.pairs = np.concatenate([self.beside(1, 0), self.beside(0, 1)])
        self.groups = self.grouped(np.arange(self.m, dtype=np.int64))
        self.mid, self.half = (true.max(0) + 1) / 2.0, float(true.max() + 1) / 2.0
        self.P = np.c_[np.ones(self.m), (self.corner + SIDE / 2.0 - self.mid) / self.half]
        try:
            self.ends = self.P[ConvexHull(self.P[:, 1:]).vertices]
        except (QhullError, ValueError):
            self.ends = self.P

    def beside(self, di: int, dj: int) -> np.ndarray:
        t = ((self.I + di) * self.wide + self.J + dj) * self.fields + self.F
        k = np.minimum(np.searchsorted(self.name, t), self.m - 1)
        ok = (self.name[k] == t) & (self.J + dj < self.wide)
        return np.c_[np.arange(self.m, dtype=np.int64)[ok], k[ok]].astype(np.int64, copy=False)

    def grouped(self, k: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        v = ((self.I[k] // GROUP) * (self.wide // GROUP + 1) + self.J[k] // GROUP) * self.fields + self.F[k]
        o = np.argsort(v, kind="stable")
        return (
            np.r_[0, np.flatnonzero(np.diff(v[o])) + 1, len(k)].astype(np.int64, copy=False),
            k[o].astype(np.int64, copy=False),
        )

    def split(self, use: np.ndarray, size: int) -> list[np.ndarray]:
        """Return candidate parts of ``use`` (~``size`` px wide) ranked by descending ``says``."""
        cell = 0
        for i in (0, 1):
            v = self.ij[use, i].astype(np.int64)
            v -= v.min()
            wide = int(v.max()) + 1
            many = max(round(wide / size), 1)
            cell = cell * many + v * many // wide
        n, k = _codes(cell)
        a, b = np.bincount(k, minlength=n), np.bincount(k, self.inside[use], minlength=n)
        says = b * (a - b) / a
        return [use[k == p] for p in np.argsort(-says, kind="stable") if says[p] > 0]

    def apart(self, A: np.ndarray, B: np.ndarray) -> bool:
        return bool(np.hypot(*(self.ends @ (A - B)).T).max() >= FINE / 2.0)

    def same(self, maps: list[np.ndarray], A: np.ndarray) -> int | None:
        return next((i for i, o in enumerate(maps) if not self.apart(o, A)), None)


def _shift(s) -> np.ndarray:
    return np.array([s, [0, 0], [0, 0]], float)


def _code(s: np.ndarray) -> np.ndarray:
    return np.where((np.abs(s) <= REACH).all(-1), (s[..., 0] + REACH) * WIDE + s[..., 1] + REACH, -1).astype(np.int64)


def _first_places(t: _Tissue, size: int, facts: dict[str, Any], workers: int):
    def look(use: np.ndarray, power: np.ndarray | None = None):
        a = t.ij[use].min(0)
        h, w = (int(v) for v in t.ij[use].max(0) - a + 1)
        T, power = _every_gene(
            t.nuclei[a[0] : a[0] + h, a[1] : a[1] + w], t.ij[use] - a, t.g[use], t.G, power, workers
        )
        s, odds = _stands_out(T)
        facts["first"].append(
            [float(v) for v in (s * t.px)] + [float(odds) if math.isfinite(odds) else None]
        )
        return s, odds, use, power

    sure = float(np.log(S))
    known = []
    # Scan up to _MAX_FIRST_SCAN candidate parts in descending `says` order until 4 clear parts are found
    for use in t.split(np.arange(len(t.g)), size)[:_MAX_FIRST_SCAN]:
        o = look(use)
        if o[1] > sure:
            known.append(o)
            if len(known) >= _MAX_FIRST_PARTS:
                break
    while known and size > SMALL:
        size //= 2
        new = []
        for o in known:
            q = [look(use, o[3]) for use in t.split(o[2], size)[:_MAX_FIRST_PARTS]]
            clear = [r for r in q if r[1] > sure]
            new += clear if clear and sum(max(r[1], 0.0) for r in q) > o[1] else [o]
        if len(new) == len(known):
            break
        known = new
    return sorted((o[:3] for o in known), key=lambda o: -o[1])


def _preferences(t: _Tissue, K: np.ndarray, maps, lab: np.ndarray, heard: np.ndarray, share, workers: int) -> np.ndarray:
    core = _require_core()
    v = core.stain_under(
        np.ascontiguousarray(K, dtype=np.float32),
        np.ascontiguousarray(t.Y, dtype=np.float64),
        np.ascontiguousarray(t.Z, dtype=np.float64),
        np.ascontiguousarray(t.mid, dtype=np.float64),
        float(t.half),
        np.ascontiguousarray(maps, dtype=np.float64),
        np.ascontiguousarray(lab, dtype=np.int64),
        np.ascontiguousarray(t.square, dtype=np.int64),
        np.ascontiguousarray(heard, dtype=bool),
        workers,
    )
    r = np.array(share, dtype=np.float64)[lab] * heard
    R = r[t.square]
    N = np.bincount(t.g, weights=R * R, minlength=t.G).astype(np.float64)
    C = np.bincount(t.g, weights=v * R, minlength=t.G).astype(np.float64)
    k = N > 0
    t2 = max(float((C[k] ** 2 / N[k] - 1.0).sum() / max(N.sum(), 1e-30)), 1e-9)
    return core.stain_from_others(v, t.g, t.start, r, C, N, float(t2), workers)


def _sharpest(t: _Tissue, K: np.ndarray, seen: np.ndarray, known: np.ndarray, own, now: np.ndarray, workers: int) -> int:
    core = _require_core()
    I, J, none, best = t.I, t.J, np.zeros((t.m, 0), np.int64), None
    corner = [max(int(o[known].min()) * SIDE - REACH - SIDE * 4, 0) // SIDE for o in (I, J)]
    window = tuple(slice(a * SIDE, (int(o[known].max()) + 5) * SIDE + REACH) for a, o in zip(corner, (I, J)))
    first_k, member_k = t.grouped(known)
    for s in range(FINE + 1):
        ears = _heard(_blur(K[window], s, workers), seen[window], t.n[window], workers)
        r, _, _, _, _, o = core.stain_listen(
            *ears,
            np.ascontiguousarray(I - corner[0], dtype=np.int64),
            np.ascontiguousarray(J - corner[1], dtype=np.int64),
            *own[2:],
            first_k,
            member_k,
            now,
            none,
            1e9,
            1.0,
            SCORE,
            workers,
        )
        clear = r[:, 0].sum() / np.sqrt(max(r[:, 1].sum() * o[:, 0].sum() / max(o[:, 1].sum(), 1e-12), 1e-12))
        if best is None or clear > best[0]:
            best = (clear, s)
    return int(best[1])


def _decide(t: _Tissue, A: np.ndarray, B: np.ndarray, share, maps):
    one, r = np.arange(t.m), np.array(share, dtype=np.float64)
    C = -(r * A - r**2 * B / 2.0)
    price = np.array([0.0] + [(4.0 if o[1:].any() else 2.0) * np.log(S) for o in maps[1:]] + [0.0], dtype=np.float64)
    sure, cost = _fewest(np.c_[C, np.zeros(t.m)], t.pairs, price, float(np.log(t.m)), [0, len(maps)])
    quiet = np.r_[r <= 0.0, True][sure]
    real = np.unique(np.r_[0, sure[~quiet]])
    k = ~quiet
    s = max(float(A[one[k], sure[k]].sum()) / max(float(B[one[k], sure[k]].sum()), 1e-12), 0.0)
    C = np.where(quiet[:, None], 0.0, -(s * A - s**2 * B / 2.0))
    lab, _ = _fewest(C[:, real], t.pairs, np.zeros(len(real), dtype=np.float64), float(np.log(t.m)), [0])
    lab = real[lab]
    return lab, quiet, cost, C[:, 0] - C[one, lab]


def _refit(t: _Tissue, maps, lab: np.ndarray, heard: np.ndarray, A: np.ndarray, B: np.ndarray, ring: np.ndarray, there: np.ndarray):
    P = t.P
    ok = heard & (ring >= 0).all(1)
    used = np.unique(lab)
    near = np.zeros((len(maps), len(maps)), bool)
    if len(t.pairs):
        near[lab[t.pairs[:, 0]], lab[t.pairs[:, 1]]] = True
        near |= near.T
    clear = np.zeros(len(maps), dtype=np.float64)
    for a in used:
        k = (lab == a) & heard
        clear[a] = max(float(A[k, 12].sum()) / max(float(B[k, 12].sum()), 1e-12), 0.0)
    votes = clear[lab][:, None] * A - clear[lab][:, None] ** 2 * B / 2.0

    def turned(k_mask):
        r = _fit(votes[k_mask], there[k_mask], P[k_mask])
        return [(r, float(clear[lab[k_mask]].mean()))] if r is not None and np.abs(P @ r).max() < 2 * REACH else []

    kept, share, more, name = maps[:1], [float(clear[0])], [], np.zeros(len(maps), np.int64)
    for a in used:
        k, o = (lab == a) & ok, maps[a]
        if a > 0:
            q = 3 if o[1:].any() else 1
            r = _fit(votes[k], there[k], P[k][:, :q])
            r = o if r is None else np.r_[r, np.zeros((3 - q, 2))]
            if t.apart(o, r):
                more.append((r, float(clear[a])))
                r = o
            i = t.same(kept, r)
            name[a] = len(kept) if i is None else i
            if i is None:
                kept, share = kept + [r], share + [float(clear[a])]
        more += turned(k) + turned(near[a][lab] & ok)
    return kept, share, name[lab], more + turned(ok)


def _through(t: _Tissue, parts, moves, weight):
    A = np.array([np.average(t.P[p], axis=0, weights=t.size[p]) for p in parts])
    w = np.sqrt(np.array(weight, float))[:, None]
    r, _, rank, _ = np.linalg.lstsq(A * w, np.array(moves, float) * w, rcond=0.05)
    return r if rank == 3 and np.abs(t.P @ r).max() < 2 * REACH else None


def _polish(t: _Tissue, maps, lab: np.ndarray, heard: np.ndarray, share, hears, bound: float, workers: int) -> np.ndarray:
    core = _require_core()
    P = t.P
    u = np.einsum("ka,kai->ki", P, np.array(maps)[lab])
    for _ in range(3):
        if not lab.any():
            break
        there = np.rint(u).astype(np.int64)
        ring = _code(there[:, None] + RING)
        A, B = core.stain_ask(*hears[:8], ring, hears[8], workers)
        r = np.array(share, dtype=np.float64)[lab][:, None]
        votes, old = r * A / bound - r**2 * B / bound / 2.0, u
        for a in np.unique(lab[lab > 0]):
            k = (lab == a) & heard & (ring >= 0).all(1)
            q = 3 if maps[a][1:].any() else 1
            r_fit = _fit(votes[k], there[k], P[k][:, :q], 1)
            if r_fit is not None and np.hypot(*(P[k][:, :q] @ r_fit - old[k]).T).max() < FINE / 2.0:
                maps[a] = np.r_[r_fit, np.zeros((3 - q, 2))]
        u = np.einsum("ka,kai->ki", P, np.array(maps)[lab])
        if np.hypot(*(u - old).T).max() < FINE / 32.0:
            break
    return u


def _report(t: _Tissue, maps, lab: np.ndarray, heard: np.ndarray, gained: np.ndarray, share, u: np.ndarray, lo: np.ndarray):
    out, n = [], len(t.g)
    for a, A in enumerate(maps):
        k = lab == a
        if not k.any():
            continue
        box = np.stack([t.corner[k].min(0), t.corner[k].max(0) + SIDE], 1) * t.px + lo[:, None]
        out.append(
            dict(
                move=[float(v) for v in (np.median(u[k], 0) * t.px)],
                turn=float(np.rad2deg((A[1, 1] - A[2, 0]) / 2.0 / t.half)),
                stretch=[float(v) for v in (np.array([A[1, 0], A[2, 1]]) / t.half)],
                share=float(t.size[k].sum() / n),
                heard=float(t.size[k & heard].sum() / t.size[k].sum()),
                fit=float(share[a]),
                squares=int(k.sum()),
                gain=float(gained[k].sum()),
                box=[float(v) for v in box.ravel()],
            )
        )
    return sorted(out, key=lambda p: -p["share"])


def _settle(t: _Tissue, known, facts: dict[str, Any], tick, workers: int):
    core = _require_core()
    maps, lab, heard = [_shift([0, 0])], np.zeros(t.m, np.int64), np.zeros(t.m, bool)
    for s, _, use in known[::-1]:
        i = t.same(maps, _shift(s))
        if i is None:
            i = len(maps)
            maps.append(_shift(s))
        lab[t.square[use]], heard[t.square[use]] = i, True
    lab[~heard] = lab[t.square[known[0][2][0]]]
    parts = [np.unique(t.square[use]) for _, _, use in known]
    share, picture, bound, best, first, idle = [1.0] * len(maps), t.n, 1.0, None, True, 0
    seen, one = _covered(t.n, workers), np.arange(t.m)
    full = tuple(next_fast_len(s, real=True) for s in t.shape)
    stain = rfft2(t.nuclei - t.nuclei.mean(), full, workers=workers)
    while True:
        prof = core.stain_profile(
            rfft2(picture - picture.mean(), full, workers=workers), int(full[0]), int(full[1]), 96, workers
        )
        K = _whiten(stain, full, prof, workers)[: t.shape[0], : t.shape[1]].astype(np.float32)
        K = (K - K.mean()) / max(float(K.std()), 1e-30)
        w = _preferences(t, K, maps, lab, heard, share, workers)
        if not np.abs(w).max() > 0 or not np.isfinite(K).all():
            return best
        picture = _count(t.at, w, t.shape)
        place = np.rint(np.einsum("ka,nai->kni", t.P, np.array(maps))).astype(np.int64)
        now = _code(place[one, lab])
        own = (t.I, t.J, t.start, t.pixel, w)
        says = np.bincount(t.square, weights=w * w, minlength=t.m).astype(np.float64)
        tick("weights")
        loose = _sharpest(t, K, seen, parts[0], (*own, says), now, workers)
        ears = _heard(_blur(K, loose, workers), seen, t.n, workers)
        tick("blur")
        here, A, B, ear, found, spread = core.stain_listen(
            *ears, *own, says, *t.groups, now, _code(place), 2.0, float(bound), SCORE, workers
        )
        bound = max(float(spread[:, 0].sum()) / max(float(spread[:, 1].sum()), 1e-12), 1.0)
        found = found[found[:, :, 3] > 0]
        if len(found):
            found = found[np.abs(found[:, :2]).max(1) < REACH - 1]
        ask = [(_shift(o[:2]), float(o[2])) for o in found[np.argsort(-found[:, 3], kind="stable")]]
        tick("votes")
        if first:
            share = [
                max(float(here[k, 0].sum()) / max(float(here[k, 1].sum()), 1e-12), 0.0)
                for k in (heard & (lab == a) for a in range(len(maps)))
            ]
            r = _through(t, parts, [s for s, _, _ in known], [o for _, o, _ in known])
            if r is not None:
                ask.append((r, float(np.mean(share[1:] or share))))
            new, by = maps[:1], share[:1]
            for o, r_sh in list(zip(maps[1:], share[1:])) + ask:
                i = t.same(new, o)
                if i is None:
                    new.append(o)
                    by.append(r_sh)
                else:
                    by[i] = max(by[i], r_sh)
            first, maps, share = False, new, by
            continue
        lab, quiet, cost, gained = _decide(
            t,
            np.where(_code(place) < 0, -1e9, A).astype(np.float64) / bound,
            B.astype(np.float64) / bound,
            share,
            maps,
        )
        speaks = ~quiet
        heard = speaks if speaks.any() else heard
        tick("cuts")
        used, asked, there = len(np.unique(lab)), len(maps), place[one, lab]
        ring = _code(there[:, None] + RING * EVERY)
        hears = (*ears[:3], *own, ear)
        A, B = core.stain_ask(*hears[:8], ring, ear, workers)
        kept, by, lab, more = _refit(t, maps, lab, heard, A / bound, B / bound, ring, there)
        maps, share = kept + [], by + []
        for o, r_sh in more + ask:
            i = t.same(maps, o)
            if i is None:
                maps.append(o)
                share.append(r_sh)
            elif i >= len(kept) or (i == 0 and not (lab == 0).any()):
                share[i] = max(share[i], r_sh)
        by = share[: len(kept)]
        u = np.einsum("ka,kai->ki", t.P, np.array(kept)[lab])
        same = best is not None and t.size[np.hypot(*(u - best[1]).T) >= FINE / 4.0].sum() < 0.01 * len(t.g)
        better = speaks.any() and (best is None or cost < best[0] - 2.0 * np.log(S))
        facts["turns"].append(
            dict(
                maps=asked,
                used=used,
                heard=round(float(speaks.mean()), 3),
                cost=round(cost, 1),
                share=np.round(by, 2).tolist(),
                bound=round(float(bound), 2),
                blur=loose,
            )
        )
        tick("maps")
        if better:
            best, idle = (cost, u, kept, lab, gained, by, speaks, hears, bound), 0
        else:
            idle += 1
        if same or idle == 2:
            return best


def locate_stain(
    x,
    y,
    gene,
    nucleus,
    field=None,
    n_threads: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Locate 2D nuclear-stain misregistration directly from transcripts and nuclear labels.

    Parameters
    ----------
    x, y:
        1D finite float arrays of 2D transcript coordinates, shape ``(N,)``.
        (Axial ``z`` coordinates, if any, are outside 2D stain registration.)
    gene:
        1D array of gene identifiers (integers or strings), shape ``(N,)``.
    nucleus:
        1D finite numeric array of recorded nuclear IDs (``<= 0`` = outside nuclei,
        ``> 0`` = nucleus ID; IDs may restart in every field of view).
    field:
        Optional 1D array of field-of-view identifiers, shape ``(N,)``. When
        supplied, map boundaries along field borders carry zero penalty.
    n_threads:
        Number of CPU worker threads (``>= 1``). Outputs are thread-count invariant.

    Returns
    -------
    displacement:
        ``float64[N, 2]`` array giving the estimated 2D stain shift ``(dx, dy)``
        at each transcript (all zeros when ``verdict != "moved"``).
    facts:
        JSON-serializable summary dictionary containing ``verdict`` (``"sound"``,
        ``"moved"``, or ``"cannot tell"``), ``moved`` (fraction moved), ``heard``
        (informative tissue fraction), ``radius`` (measured nuclear radius), and
        ``places`` (per-region displacement/turn/stretch diagnostics).
    """
    with single_thread_blas():
        return _locate_stain_impl(x, y, gene, nucleus, field=field, n_threads=n_threads)


def _locate_stain_impl(
    x,
    y,
    gene,
    nucleus,
    field=None,
    n_threads: int = 4,
) -> tuple[np.ndarray, dict[str, Any]]:
    _require_core()
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
        raise ValueError("n_threads must be a positive integer")
    workers = int(n_threads)

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    gene_arr = np.asarray(gene).ravel()
    nuc_arr = np.asarray(nucleus).ravel()
    if not (len(x_arr) == len(y_arr) == len(gene_arr) == len(nuc_arr)):
        raise ValueError("x, y, gene, nucleus and field must be equally long")
    if field is not None and np.size(field) != len(x_arr):
        raise ValueError("x, y, gene, nucleus and field must be equally long")
    X = np.c_[x_arr, y_arr]
    if not np.isfinite(X).all():
        raise ValueError("x and y must be finite")
    if nuc_arr.size > 0:
        if not (np.issubdtype(nuc_arr.dtype, np.number) or nuc_arr.dtype == np.bool_):
            raise ValueError("nucleus must be a numeric array")
        if np.issubdtype(nuc_arr.dtype, np.floating) and not np.isfinite(nuc_arr).all():
            raise ValueError("nucleus must be finite")

    facts: dict[str, Any] = dict(verdict="cannot tell", moved=0.0, heard=0.0, places=[])
    out = np.zeros_like(X)
    inside = nuc_arr > 0
    if not inside.any() or inside.all():
        return out, dict(facts, why="no nuclei, or nothing outside them")
    if _codes(nuc_arr[inside])[0] < 2:
        return out, dict(facts, why="one nucleus only (a yes-or-no mask must be numbered first)")

    lo = X.min(0)
    X_shift = X - lo
    G, g = _codes(gene_arr)
    radius, radius_hi = _nuclear_radii(X_shift, nuc_arr)
    if not radius > 0.0:
        return out, dict(facts, why="nuclei without extent")
    facts.update(radius=radius, first=[], turns=[], sec={})
    clock = [time.time()]

    def tick(name: str) -> None:
        facts["sec"][name] = round(facts["sec"].get(name, 0.0) + time.time() - clock[0], 2)
        clock[0] = time.time()

    def _run_scale(Xs, gs, ins, rad, f_acc):
        tt = _Tissue(Xs, gs, G, ins, rad / FINE, field, workers)
        b_res = None
        kn: list[tuple[np.ndarray, float, np.ndarray]] = []
        for size in (4 * SMALL, 2 * SMALL, SMALL):
            kn = _first_places(tt, size, f_acc, workers)
            tick("first place")
            b_res = _settle(tt, kn, f_acc, tick, workers) if kn else None
            if b_res is not None:
                break
        return tt, kn, b_res

    t, known, best = _run_scale(X_shift, g, inside, radius, facts)
    if best is None and radius_hi > 1.5 * radius:
        t, known, best = _run_scale(X_shift, g, inside, radius_hi, facts)
        if best is not None:
            facts["radius"] = radius_hi
    if best is None:
        return out, dict(facts, why="the transcripts do not tell where the nuclei are")
    _, _, maps, lab, gained, share, heard, hears, bound = best
    u = _polish(t, maps, lab, heard, share, hears, bound, workers)
    tick("fraction")
    facts["places"] = _report(t, maps, lab, heard, gained, share, u, lo)
    heard_tx = np.zeros(len(out), dtype=np.bool_)
    heard_tx[t.order] = heard[t.square]
    moved_tx = np.zeros(len(out), dtype=np.bool_)
    moved_tx[t.order] = (np.hypot(*u.T) > 0.0)[t.square]
    A, k = np.array(maps), lab[t.square]
    for i in (0, 1):
        out[t.order, i] = (A[k, 0, i] + ((t.Y - t.mid) / t.half * A[k, 1:, i]).sum(1)) * t.px

    # Heteroscedastic coarse-to-fine pass: when larger nuclei exist (radius_hi > 1.5 * radius)
    # and a distinct unheard population remains, register the unheard transcripts at radius_hi
    # so large-nuclei FOV misregistrations beyond 16 * radius_small are never silently missed!
    unheard_mask = ~heard_tx
    if radius_hi > 1.5 * radius and unheard_mask.any():
        uh_in = inside[unheard_mask]
        if uh_in.any() and not uh_in.all() and _codes(nuc_arr[unheard_mask][uh_in])[0] >= 2:
            X_uh = X_shift[unheard_mask]
            lo_uh = X_uh.min(0)
            sub_facts: dict[str, Any] = dict(first=[], turns=[], sec={})
            t2, kn2, b2 = _run_scale(X_uh - lo_uh, g[unheard_mask], uh_in, radius_hi, sub_facts)
            if b2 is not None:
                _, _, maps2, lab2, gained2, share2, heard2, hears2, bound2 = b2
                u2 = _polish(t2, maps2, lab2, heard2, share2, hears2, bound2, workers)
                tick("fraction_coarse")
                facts["places"].extend(_report(t2, maps2, lab2, heard2, gained2, share2, u2, lo + lo_uh))
                uh_idx = np.flatnonzero(unheard_mask)
                h2_tx = heard2[t2.square]
                m2_tx = (np.hypot(*u2.T) > 0.0)[t2.square]
                A2, k2 = np.array(maps2), lab2[t2.square]
                disp2 = np.zeros((len(uh_idx), 2), dtype=np.float64)
                for i in (0, 1):
                    disp2[t2.order, i] = (A2[k2, 0, i] + ((t2.Y - t2.mid) / t2.half * A2[k2, 1:, i]).sum(1)) * t2.px
                sel = np.zeros(len(uh_idx), dtype=np.bool_)
                sel[t2.order] = h2_tx
                out[uh_idx[sel]] = disp2[sel]
                heard_tx[uh_idx[t2.order]] |= h2_tx
                moved_tx[uh_idx[t2.order]] |= m2_tx

    heard_frac = float(heard_tx.sum() / len(out))
    moved = int(moved_tx.sum())
    if not moved and not any(not t.apart(_shift(s), _shift([0, 0])) for s, _, _ in known):
        return out, dict(facts, why="the transcripts do not tell where the nuclei are")
    facts.update(
        verdict="moved" if moved else "sound",
        moved=round(float(moved / len(out)), 4),
        heard=round(heard_frac, 4),
    )
    return out, facts


def relabel_stain(
    x,
    y,
    labels,
    displacement,
    radius: float,
    n_threads: int = 4,
) -> np.ndarray:
    """Transfer recorded 2D nuclear labels along a recovered stain displacement field.

    Uses an O(N)-memory sparse hash grid so separated sections (e.g. 20 cm apart)
    or stray outlier transcripts never allocate a dense extent grid.
    """
    core = _require_core()
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, np.integer)) or int(n_threads) < 1:
        raise ValueError("n_threads must be a positive integer")
    workers = int(n_threads)

    x_arr = np.asarray(x, dtype=np.float64).ravel()
    y_arr = np.asarray(y, dtype=np.float64).ravel()
    lab_arr = np.asarray(labels).ravel()
    u_arr = np.asarray(displacement, dtype=np.float64)
    if len(x_arr) != len(y_arr) or len(x_arr) != len(lab_arr):
        raise ValueError("x, y, and labels must be equally long")
    if u_arr.ndim != 2 or u_arr.shape != (len(x_arr), 2):
        raise ValueError("displacement must have shape (N, 2)")
    if not (np.isfinite(x_arr).all() and np.isfinite(y_arr).all() and np.isfinite(u_arr).all()):
        raise ValueError("x, y, and displacement must be finite")
    if lab_arr.size > 0 and not (np.issubdtype(lab_arr.dtype, np.number) or lab_arr.dtype == np.bool_):
        raise ValueError("labels must be a numeric array")

    out = lab_arr.copy()
    t = np.flatnonzero((u_arr != 0.0).any(1)).astype(np.int64, copy=False)
    rad = float(radius)
    if len(t) == 0 or not (math.isfinite(rad) and rad > 0.0):
        return out
    X = np.c_[x_arr, y_arr]
    X = np.ascontiguousarray(X - X.min(0), dtype=np.float64)
    u_c = np.ascontiguousarray(u_arr, dtype=np.float64)
    name = _codes(lab_arr)[1]
    j = core.stain_nearest_alike_sparse(X, u_c, t, name, rad, workers)
    out[t] = np.where(j >= 0, lab_arr[j], 0)
    return out


# Convenience aliases
locate = locate_stain
relabel = relabel_stain

__all__ = ["locate_stain", "relabel_stain", "nuclear_radius", "locate", "relabel"]
