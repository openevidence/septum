"""Pure-Python / NumPy executable twin reference for SEPTUM v0.15.0 field kernels.

Implements the exact same mathematical specification as ``src/septum/_core.cpp``
with zero C++ or Numba dependencies (used when ``backend="reference"`` or for parity tests).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

PART = 64


def cell_sort(X: np.ndarray, Y: np.ndarray, side: float, nx: int, ny: int):
    n = int(X.size)
    if Y.size != n or nx < 1 or ny < 1 or not (side > 0.0):
        raise ValueError("bad cell_sort arguments")
    cx = np.clip((X.astype(np.float64) / side).astype(np.int64), 0, nx - 1)
    cy = np.clip((Y.astype(np.float64) / side).astype(np.int64), 0, ny - 1)
    cell = cy * nx + cx
    order = np.argsort(cell, kind="stable").astype(np.int32)
    cnt = np.bincount(cell, minlength=nx * ny)
    start = np.empty(nx * ny + 1, dtype=np.int64)
    start[0] = 0
    np.cumsum(cnt, out=start[1:])
    return start, order


def _fill(X, Y, Zl, half, Wq, start, side, nx, ny, which, px, r0, c0, L, H, W):
    C = np.zeros((L, H, W), dtype=np.int64)
    has_w = Wq.size == X.size
    ya, yb = (r0 - 1) * px, (r0 + H) * px
    xa, xb = (c0 - 1) * px, (c0 + W) * px
    b0 = max(0, int(ya / side))
    b1 = min(ny, int(max(yb, 0.0) / side) + 1)
    a0 = max(0, int(xa / side))
    a1 = min(nx, int(max(xb, 0.0) / side) + 1)
    found = 0
    for b in range(b0, b1):
        for a in range(a0, a1):
            s0 = int(start[b * nx + a])
            s1 = int(start[b * nx + a + 1])
            if s0 == s1:
                continue
            sl = slice(s0, s1)
            idx = np.arange(s0, s1, dtype=np.int64)
            if which < 2:
                idx = idx[half[sl] == which]
                if idx.size == 0:
                    continue
            yv = Y[idx].astype(np.float64) / px
            xv = X[idx].astype(np.float64) / px
            iy = np.floor(yv).astype(np.int64)
            ix = np.floor(xv).astype(np.int64)
            rr = iy - r0
            cc = ix - c0
            ok = (rr >= -1) & (rr < H) & (cc >= -1) & (cc < W)
            if not np.any(ok):
                continue
            idx = idx[ok]; yv = yv[ok]; xv = xv[ok]; iy = iy[ok]; ix = ix[ok]; rr = rr[ok]; cc = cc[ok]
            found += int(idx.size)
            vv = ((yv - iy) * PART + 0.5).astype(np.int64)
            uu = ((xv - ix) * PART + 0.5).astype(np.int64)
            ll = Zl[idx].astype(np.int64) if L > 1 else np.zeros(idx.size, dtype=np.int64)
            wm = Wq[idx].astype(np.int64) if has_w else np.ones(idx.size, dtype=np.int64)
            for dr, fp in ((0, PART - vv), (1, vv)):
                r2 = rr + dr
                mr = (r2 >= 0) & (r2 < H)
                if not np.any(mr):
                    continue
                for dc, fq in ((0, PART - uu), (1, uu)):
                    c2 = cc + dc
                    m = mr & (c2 >= 0) & (c2 < W)
                    if np.any(m):
                        np.add.at(C, (ll[m], r2[m], c2[m]), wm[m] * fp[m] * fq[m])
    return C, found


def _blur(C: np.ndarray, k: np.ndarray, kz: np.ndarray) -> np.ndarray:
    L, H, W = C.shape
    m = int(k.size) - 1
    mz = int(kz.size) - 1
    Cf = C.astype(np.float64)
    # Axial blur (fixed order matching C++)
    if mz > 0:
        Z = kz[0] * Cf
        for q in range(1, mz + 1):
            if q < L:
                Z[q:] += kz[q] * Cf[:-q]
                Z[:-q] += kz[q] * Cf[q:]
    else:
        Z = kz[0] * Cf
    # Vertical blur
    V = np.zeros_like(Z)
    if H > 2 * m:
        V[:, m:H - m, :] = k[0] * Z[:, m:H - m, :]
        for q in range(1, m + 1):
            V[:, m:H - m, :] += k[q] * (Z[:, m - q:H - m - q, :] + Z[:, m + q:H - m + q, :])
    # Horizontal blur
    S = V.copy()
    if H > 2 * m and W > 2 * m:
        T = k[0] * V[:, m:H - m, m:W - m]
        for q in range(1, m + 1):
            T += k[q] * (V[:, m:H - m, m - q:W - m - q] + V[:, m:H - m, m + q:W - m + q])
        S[:, m:H - m, m:W - m] = T
    return S


def deal(gene, Wq, start, nx, ny, order):
    """Deals the genes to two halves so that both see every kind of cell (see ``_core.cpp``): 0, 1 or 2 for every molecule."""
    n, G = int(gene.size), int(order.size)
    if start.size != nx * ny + 1 or int(start[nx * ny]) != n or (Wq.size != 0 and Wq.size != n):
        raise ValueError("arrays do not fit together")
    w = Wq.astype(np.float64) if Wq.size else np.ones(n)
    cell = np.repeat(np.arange(nx * ny, dtype=np.int64), np.diff(start))
    row, col = cell // nx, cell % nx
    met = np.cumsum(np.bincount(col, minlength=nx))
    cut = max(1, min(nx - 1, int(np.searchsorted(2 * met, n)) + 1)) if (n and nx >= 2) else 0
    total = np.bincount(gene, weights=w, minlength=G)
    last = lambda v: float(np.cumsum(v)[-1]) if v.size else 0.0      # summed in order, as in C++

    def run_region(a0: int, a1: int, b0: int, b1: int) -> np.ndarray:
        out_s = np.full(G, 3, dtype=np.uint8)
        if a1 <= a0 or b1 <= b0:
            return out_s
        here = np.nonzero((col >= a0) & (col < a1) & (row >= b0) & (row < b1))[0]
        sq = (row[here] - b0) * (a1 - a0) + (col[here] - a0)
        every = np.bincount(sq, weights=w[here], minlength=(b1 - b0) * (a1 - a0))
        dealt = np.zeros((2, every.size))
        held = [0.0, 0.0]
        for g in order:
            mine = gene[here] == g
            if not np.any(mine):
                out_s[g] = 3
                continue
            s, inv = np.unique(sq[mine], return_inverse=True)
            c = np.bincount(inv, weights=w[here][mine], minlength=s.size)
            own_self = np.bincount(inv, weights=w[here][mine] ** 2, minlength=s.size)
            near = [last(c * dealt[0, s]), last(c * dealt[1, s])]
            own, all_ = last(c * c - own_self), last(c * every[s] - own_self)
            if all_ == 0.0 or 2.0 * own > all_:
                q = 2
            elif near[0] != near[1]:
                q = int(near[1] < near[0])
            else:
                q = int(held[1] < held[0])
            for t in (0, 1):
                share = 0.5 if q == 2 else float(q == t)
                dealt[t, s] += share * c
                held[t] += share * float(total[g])
            out_s[g] = q
        return out_s

    side = np.stack([run_region(0, cut, 0, ny), run_region(cut, nx, 0, ny)], axis=0)
    both_present = (side[0] < 3) & (side[1] < 3)
    side[:, both_present & ((side[0] == 2) | (side[1] == 2))] = 2
    ycut = [0, 0]
    yside = np.full((2, 2, G), 2, dtype=np.uint8)
    for part, (a0, a1) in enumerate(((0, cut), (cut, nx))):
        if np.any((side[1 - part] == 3) & (side[part] < 3)):
            hp = np.nonzero((col >= a0) & (col < a1))[0]
            rc = np.cumsum(np.bincount(row[hp], minlength=ny))
            yc = max(1, min(ny - 1, int(np.searchsorted(2 * rc, hp.size)) + 1)) if (hp.size and ny >= 2) else 0
            ycut[part] = yc
            yside[part, 0] = run_region(a0, a1, 0, yc)
            yside[part, 1] = run_region(a0, a1, yc, ny)
            bad = (yside[part, 0] >= 2) | (yside[part, 1] >= 2)
            yside[part, :, bad] = 2
    part_idx = (col >= cut).astype(np.int64)
    opp_idx = 1 - part_idx
    base_h = side[opp_idx, gene]
    yopp_idx = np.where(part_idx == 0, (row < ycut[0]).astype(np.int64), (row < ycut[1]).astype(np.int64))
    y_h = yside[part_idx, yopp_idx, gene]
    return np.where(base_h == 3, y_h, np.where(base_h < 3, base_h, 2)).astype(np.uint8)


def by_place(half, X, Y, gene, start, side, nx, ny, square, threads):
    """Shares the molecules marked 2 out by the colour of their chequerboard square, duplicates with their originals."""
    who = np.nonzero(half == 2)[0]
    if who.size == 0:
        return
    x, y = X.astype(np.float64), Y.astype(np.float64)
    before = lambda i: (y[i], x[i], i)
    to = np.arange(X.size)
    for i in who:
        e = (x - x[i]) ** 2 + (y - y[i]) ** 2
        e[i] = np.inf
        near = np.nonzero((e == e.min()) & (gene == gene[i]))[0]
        near = near[near != i]
        if near.size:
            to[i] = min(near, key=before)
    orig = half.copy()
    for i in who:
        j = i
        while to[j] != j and to[to[j]] != j:
            j = to[j]
        j = min(j, to[j], key=before)
        half[i] = orig[j] if orig[j] < 2 else ((int(x[j] / square) + int(y[j] / square)) & 1)


def passes(X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, dz, unit, threads=1):
    """Pairs of neighboring hills, those with a pass below half of the lower peak, and the pieces left when hills are joined
    across all other passes (see ``_core.cpp``)."""
    m = int(k.size) - 1
    C, _ = _fill(X, Y, Zl, half, Wq, start, side, nx, ny, 2, px, -m, -m, L, h + 2 * m, w + 2 * m)
    S = _blur(C, k, kz)[:, m:m + h, m:m + w]
    C = C[:, m:m + h, m:m + w]
    D = 0.7071067811865476
    moves = ((0, 0, 1, 1.0), (0, 0, -1, 1.0), (0, 1, 0, 1.0), (0, -1, 0, 1.0), (0, 1, 1, D), (0, 1, -1, D), (0, -1, 1, D),
             (0, -1, -1, D), (1, 0, 0, 1.0 / dz), (-1, 0, 0, 1.0 / dz))
    P = L * h * w
    index = np.arange(P).reshape(L, h, w)
    best, to = np.zeros((L, h, w)), index.copy()

    def pair(dl, dy, dx):
        cut = lambda d, n: (slice(max(0, -d), n - max(0, d)), slice(max(0, d), n - max(0, -d)))
        a, b = zip(cut(dl, L), cut(dy, h), cut(dx, w))
        return a, b

    for dl, dy, dx, near in moves:
        a, b = pair(dl, dy, dx)
        e = (S[b] - S[a]) * near
        up = e > best[a]
        best[a] = np.where(up, e, best[a])
        to[a] = np.where(up, index[b], to[a])
    to = to.ravel()
    while True:
        far = to[to]
        if np.array_equal(far, to):
            break
        to = far
    peak, first, hill = np.unique(to, return_index=True, return_inverse=True)
    rank = np.empty(peak.size, dtype=np.int64)                        # hills numbered in the order they are met
    rank[np.argsort(first, kind="stable")] = np.arange(peak.size)
    hill = rank[hill].reshape(L, h, w)
    top = np.empty(peak.size)
    top[rank] = S.ravel()[peak]
    mass = np.bincount(hill.ravel(), weights=C.ravel() / float(PART * PART), minlength=peak.size)
    found = []
    for dl, dy, dx in ((0, 0, 1), (0, 1, 0), (0, 1, 1), (0, 1, -1), (1, 0, 0)):
        a, b = pair(dl, dy, dx)
        i, j, v = hill[a].ravel(), hill[b].ravel(), np.minimum(S[a], S[b]).ravel()
        s = (i != j) & (mass[i] >= unit) & (mass[j] >= unit)
        found.append(np.column_stack([np.minimum(i, j)[s], np.maximum(i, j)[s], v[s]]))
    found = np.concatenate(found) if found else np.zeros((0, 3))
    found = found[np.lexsort((-found[:, 2], found[:, 1], found[:, 0]))]
    if found.shape[0]:
        found = found[np.r_[True, (found[1:, :2] != found[:-1, :2]).any(1)]]
    i, j, v = found[:, 0].astype(np.int64), found[:, 1].astype(np.int64), found[:, 2]
    low = int((2.0 * v < np.minimum(top[i], top[j])).sum())
    up = list(range(peak.size))

    def root(q):
        while up[q] != q:
            q = up[q]
        return q

    for q in np.lexsort((j, i, -v)):
        a, b = root(int(i[q])), root(int(j[q]))
        if a == b or 2.0 * v[q] < min(top[a], top[b]):
            continue
        if top[a] < top[b]:
            a, b = b, a
        up[b] = a
        mass[a] += mass[b]
        mass[b] = 0.0
    total = mlogm = 0.0
    for q in mass.tolist():
        if q > 0.0:
            total += q
            mlogm += q * math.log(q)
    return int(v.size), low, (math.exp(math.log(total) - mlogm / total) if total > 0.0 else 0.0)


def _left_out(gone, y: float, x: float) -> bool:
    """Does any sheet of tissue found earlier hold this place?"""
    for of, h, w, side in gone:
        key = min(max(int(math.floor(y / side)), 0), h - 1) * w + min(max(int(math.floor(x / side)), 0), w - 1)
        if of.dtype == np.bool_:
            if of.reshape(-1)[key]:
                return True
        else:
            at = int(np.searchsorted(of, key))
            if at < of.size and of[at] == key:
                return True
    return False


def vote_map(X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, step, rad, tile, threads, gone=(), block=1, survey=False):
    py_ = (h + step - 1) // step
    qx = (w + step - 1) // step
    m = int(k.size) - 1
    g = m + rad
    o = step // 2
    l0 = ((L - 1) // 2) % 2
    up = np.zeros((py_, qx), dtype=np.uint16)
    dn = np.zeros((py_, qx), dtype=np.uint16)
    no = np.zeros((py_, qx), dtype=np.uint16)
    seen = np.zeros((py_, qx), dtype=np.bool_)
    cs = [math.cos(q * math.pi / 4.0) for q in range(4)]
    sn = [math.sin(q * math.pi / 4.0) for q in range(4)]
    ry = [int(round(rad * sn[q])) for q in range(4)]
    rx = [int(round(rad * cs[q])) for q in range(4)]
    # Evaluate on whole padded window (bit-exact with tiled evaluation!)
    r0, c0 = -g, -g
    H, W = h + 2 * g, w + 2 * g
    C0, n0 = _fill(X, Y, Zl, half, Wq, start, side, nx, ny, 0, px, r0, c0, L, H, W)
    C1, n1 = _fill(X, Y, Zl, half, Wq, start, side, nx, ny, 1, px, r0, c0, L, H, W)
    tile = ((tile + block - 1) // block) * block
    tx = (qx + tile - 1) // tile
    sums = np.zeros((((py_ + tile - 1) // tile) * tx, 7), dtype=np.float64)
    if n0 + n1 == 0:
        return (up, dn, no, seen, 0.0, 0.0) + ((sums, tx) if survey else ())
    square = float(block * step) * px
    out = [[_left_out(gone, (i + 0.5) * square, (j + 0.5) * square) for j in range((qx + block - 1) // block)] for i in range((py_ + block - 1) // block)]
    A = _blur(C0, k, kz)
    B = _blur(C1, k, kz)
    highest = 0.0
    sites = []                                                        # layer, row, column, rise and level of every place
    for i in range(py_):
        gr = i * step + o
        if gr >= h:
            continue
        ar = gr - r0
        for j in range(qx):
            gc = j * step + o
            if gc >= w or out[i // block][j // block]:
                continue
            ac = gc - c0
            total = sums[(i // tile) * tx + j // tile]
            for l in range(l0, L, 2):
                ca = float(A[l, ar, ac]); cb = float(B[l, ar, ac])
                if ca == 0.0 and cb == 0.0:
                    continue
                seen[i, j] = True
                if ca + cb > highest:
                    highest = ca + cb
                one = step // 2
                if gr >= one and gr + one < h and gc >= one and gc + one < w:
                    ra, rb = (0.25 * (float(S[l, ar, ac + one]) + float(S[l, ar, ac - one]) + float(S[l, ar + one, ac]) + float(S[l, ar - one, ac])) for S in (A, B))
                    total[5] += (ca - ra) * (cb - rb)
                    total[6] += ca * cb
                gy = 0.0; gx = 0.0
                for q in range(4):
                    u = (A[l, ar + ry[q], ac + rx[q]] + B[l, ar + ry[q], ac + rx[q]]) - (A[l, ar - ry[q], ac - rx[q]] + B[l, ar - ry[q], ac - rx[q]])
                    gy += u * sn[q]; gx += u * cs[q]
                e = math.hypot(gy, gx)
                if e > 0.0:
                    gy /= e; gx /= e
                else:
                    gy = 0.0; gx = 1.0
                dy = int(round(rad * gx)); dx = int(round(-rad * gy))
                if not (0 <= gr + dy < h and 0 <= gc + dx < w and 0 <= gr - dy < h and 0 <= gc - dx < w):
                    continue
                ap, am = float(A[l, ar + dy, ac + dx]), float(A[l, ar - dy, ac - dx])
                bp, bm = float(B[l, ar + dy, ac + dx]), float(B[l, ar - dy, ac - dx])
                ea, eb = 0.5 * (ap + am), 0.5 * (bp + bm)
                sites.append((l, i, j, (ca - ea) * (cb - eb), (ca + ea) * (cb + eb)))
                total[3] += sites[-1][3]
                total[4] += sites[-1][4]
                va = 1 if (ca > ap and ca > am) else (-1 if (ca < ap and ca < am) else 0)
                vb = 1 if (cb > bp and cb > bm) else (-1 if (cb < bp and cb < bm) else 0)
                if va * vb == -1:
                    no[i, j] += 1
                    total[2] += 1.0
                elif va == 1 and vb == 1:
                    up[i, j] += 1
                    total[0] += 1.0
                elif va == -1 and vb == -1:
                    dn[i, j] += 1
                    total[1] += 1.0
    rise, level = {}, {}                                              # summed block by block, then over the blocks, as in C++
    for l, i, j, r, v in sorted(sites, key=lambda q: q[:3]):
        at = (i // block, j // block)
        rise[at] = rise.get(at, 0.0) + r
        level[at] = level.get(at, 0.0) + v
    rises = levels = 0.0
    for at in sorted(rise):
        rises += rise[at]
        levels += level[at]
    return (up, dn, no, seen, highest / float(PART * PART), (rises / levels if levels > 0.0 else 0.0)) + ((sums, tx) if survey else ())


def _depth_weights(kernel):
    """Clear a common power-of-two denominator without changing any strict comparison."""
    taps = [float(v).as_integer_ratio() for v in kernel]
    denominator = max(d for _, d in taps)
    return np.array([n * (denominator // d) for n, d in taps], dtype=object)


def _depth_planes(counts, k, h, w, step):
    """Separable integer convolution, evaluated only at sampled XY sites."""
    m = len(k) - 1
    first = step // 2
    shape = (len(counts), len(range(first, h, step)), len(range(first, w, step)))
    result = np.empty(shape, dtype=object)
    for z, plane in enumerate(counts):
        vertical = np.zeros((shape[1], plane.shape[1]), dtype=object)
        for i in range(-m, m + 1):
            rows = slice(m + first + i, m + h + i, step)
            vertical += k[abs(i)] * plane[rows, :].astype(object)
        result[z].fill(0)
        for i in range(-m, m + 1):
            cols = slice(m + first + i, m + w + i, step)
            result[z] += k[abs(i)] * vertical[:, cols]
    return result


def depth_votes(X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, step, rad, tile, threads):
    """Exact signs for the supplied kernels, including ties of profile-scaled products.  Above and below the field lies an empty layer,
    so that a body may lie at its very end, but a gap may not."""
    k, kz = _depth_weights(k), _depth_weights(kz)
    m = len(k) - 1
    centers = np.arange(((L - 1) // 2) % 2, L, 2, dtype=np.int64)

    def smooth(a):
        out = kz[0] * a
        for j in range(1, min(len(kz), L)):
            out[j:] += kz[j] * a[:-j]
            out[:-j] += kz[j] * a[j:]
        return out

    def signs(g):
        mask = half == g
        raw = np.zeros(L, dtype=object)
        z = Zl[mask] if L > 1 else np.zeros(int(mask.sum()), dtype=np.int64)
        np.add.at(raw, z, Wq[mask].astype(object) if Wq.size == X.size else 1)
        profile = smooth(raw)[:, None, None]
        counts, _ = _fill(X, Y, Zl, half, Wq, start, side, nx, ny, g, px, -m, -m, L, h + 2*m, w + 2*m)
        field = smooth(_depth_planes(counts, k, h, w, step))
        profile = np.concatenate([profile, np.ones_like(profile[:1])])       # layer L: outside, nothing in it
        field = np.concatenate([field, np.zeros_like(field[:1])])
        p, c = profile[centers], field[centers]
        up = np.ones(c.shape, dtype=bool)
        down = up.copy()
        for offset in (-rad, rad):
            there = centers + offset
            there = np.where((there >= 0) & (there < L), there, L)
            neighbor = field[there]
            a = c * profile[there]
            b = neighbor * p
            up &= (c > neighbor) & (a > b)
            down &= (c < neighbor) & (a < b)
        return up.astype(np.int8) - down.astype(np.int8)

    a, b = signs(0), signs(1)
    up = np.count_nonzero((a > 0) & (b > 0), axis=0)
    down = np.count_nonzero((a < 0) & (b < 0), axis=0)
    return int(up.sum()), int(down.sum()), int(np.count_nonzero(a * b < 0)), int(2 * np.minimum(up, down).sum())


def pool(P: np.ndarray, b: int) -> np.ndarray:
    h, w = P.shape
    hb, wb = (h + b - 1) // b, (w + b - 1) // b
    Q = np.zeros((hb, wb), dtype=np.int32)
    for i in range(h):
        for j in range(w):
            Q[i // b, j // b] += int(P[i, j])
    return Q


def region_cut(gain: np.ndarray, seen: np.ndarray, beta: int) -> np.ndarray:
    """Exact inclusion-minimal s-t min-cut via scipy.sparse.csgraph.maximum_flow."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    h, n = gain.shape
    N = h * n
    if seen.shape != (h, n) or beta < 0:
        raise ValueError("invalid region_cut arguments")
    G = gain.ravel().astype(np.int64)
    S = seen.ravel().astype(np.bool_)
    src, snk = N, N + 1
    rows, cols, caps = [], [], []
    for i in range(h):
        for j in range(n):
            v = i * n + j
            if not S[v]:
                continue
            if G[v] < 0:
                rows.append(src); cols.append(v); caps.append(int(-G[v]))
            elif G[v] > 0:
                rows.append(v); cols.append(snk); caps.append(int(G[v]))
            if j < n - 1 and S[v + 1]:
                rows.extend((v, v + 1)); cols.extend((v + 1, v)); caps.extend((beta, beta))
            if i < h - 1 and S[v + n]:
                rows.extend((v, v + n)); cols.extend((v + n, v)); caps.extend((beta, beta))
    if not rows:
        return np.zeros((h, n), dtype=np.bool_)
    mat = csr_matrix((np.asarray(caps, dtype=np.int64), (rows, cols)), shape=(N + 2, N + 2))
    res = maximum_flow(mat, src, snk)
    # Residual graph backward BFS from snk finds unique smallest optimal T!
    flow = res.flow
    resid = mat - flow
    resid_csc = resid.tocsc()
    reach = np.zeros(N + 2, dtype=np.bool_)
    reach[snk] = True
    q = deque([snk])
    indptr, indices, data = resid_csc.indptr, resid_csc.indices, resid_csc.data
    while q:
        v = q.popleft()
        for k_i in range(indptr[v], indptr[v + 1]):
            if data[k_i] > 0:
                u = int(indices[k_i])
                if not reach[u]:
                    reach[u] = True
                    q.append(u)
    return reach[:N].reshape(h, n)


def _cut(gain, joined, beta):
    """The smallest set of places with the greatest gain, less `beta` for every pair of `joined` places that it parts."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_flow

    n = gain.size
    if beta < 0:
        raise ValueError("invalid cut")
    gain = np.clip(gain, -6 * beta - 1, 6 * beta + 1)          # more than all borders of a place decides nothing else
    up, down = np.nonzero(gain > 0)[0], np.nonzero(gain < 0)[0]
    if not up.size:
        return np.zeros(n, dtype=np.bool_)
    a, b = joined
    rows, cols = np.concatenate([np.full(down.size, n), up, a, b]), np.concatenate([down, np.full(up.size, n + 1), b, a])
    room = csr_matrix((np.concatenate([-gain[down], gain[up], np.full(2 * a.size, beta)]).astype(np.int32), (rows, cols)), shape=(n + 2, n + 2))
    left = (room - maximum_flow(room, n, n + 1).flow).tocsc()
    reach, todo = np.zeros(n + 2, dtype=np.bool_), deque([n + 1])
    reach[n + 1] = True
    while todo:
        v = todo.popleft()
        at = slice(left.indptr[v], left.indptr[v + 1])
        for u in left.indices[at][left.data[at] > 0]:
            if not reach[u]:
                reach[u] = True
                todo.append(int(u))
    return reach[:n]


class VolumeTape:
    """The votes in a field with a depth, of every block of places that holds molecules, in the order of layer, row and column."""

    def __init__(self, planes, height, width, key, up, dn, no, top=0.0, contrast=0.0, tile=(), sums=(), tiles_x=0):
        self.planes, self.height, self.width, self.top, self.contrast = planes, height, width, top, contrast
        self.key, self.up, self.dn, self.no = (np.asarray(v, dtype=np.int64) for v in (key, up, dn, no))
        self.size, self._survey = self.key.size, (np.asarray(tile, dtype=np.int64), np.asarray(sums, dtype=np.float64).reshape(-1, 7), tiles_x)

    def ledger(self):
        return [int(v.sum()) for v in (self.up, self.dn, self.no)]

    def keys(self):
        return self.key

    def survey(self):
        return self._survey

    def joined(self):
        """All pairs of neighbors: along a row, a column, and the depth."""
        pairs_ = []
        for stride, extent in ((1, self.width), (self.width, self.height), (self.width * self.height, self.planes)):
            i = np.nonzero(self.key // stride % extent)[0]
            j = np.searchsorted(self.key, self.key[i] - stride)
            there = self.key[j] == self.key[i] - stride if i.size else np.zeros(0, dtype=np.bool_)
            pairs_.append((i[there], j[there]))
        return tuple(np.concatenate(v) for v in zip(*pairs_))

    def value(self, rate, scale):
        return np.rint((rate[0] * (self.up.astype(np.float64) + self.dn) + rate[1] * self.no) * scale).astype(np.int64)

    def compete(self, beta, rates, scale, save, threads):
        """For every rate the best tissue, piece by piece: pairs of tops and passes, split votes and borders, in the order of the places."""
        a, b = joined = self.joined()
        out = []
        for rate in rates:
            taken, piece, terms = _cut(self.value(rate, scale), joined, beta), np.zeros(self.size, dtype=np.int32), [(0.0, 0.0, 0.0)]
            near: dict[int, list[int]] = {int(i): [] for i in range(self.size)}
            for i, j in zip(a.tolist(), b.tolist()):
                near[i].append(j)
                near[j].append(i)
            for first in np.nonzero(taken)[0].tolist():
                if piece[first]:
                    continue
                color, todo, border = len(terms), deque([first]), 0
                piece[first] = color
                while todo:
                    for j in near[todo.popleft()]:
                        if not taken[j]:
                            border += 1
                        elif not piece[j]:
                            piece[j] = color
                            todo.append(j)
                here = piece == color
                terms.append((float(min(self.up[here].sum(), self.dn[here].sum())), float(self.no[here].sum()), float(border)))
            out.append((np.array(terms), piece if save else np.zeros(0, dtype=np.int32), None))
        return out


class VolumeReduced:
    """The same votes in blocks of `block` places a side, to find the tissue roughly first and its border afterwards."""

    def __init__(self, fine, block):
        self.fine = fine
        p, h, w = (-(-v // block) for v in (fine.planes, fine.height, fine.width))
        z, y, x = fine.key // (fine.width * fine.height), fine.key // fine.width % fine.height, fine.key % fine.width
        key, self.owner = np.unique((z // block * h + y // block) * w + x // block, return_inverse=True)
        self.pooled = VolumeTape(p, h, w, key, *(np.bincount(self.owner, weights=v, minlength=key.size) for v in (fine.up, fine.dn, fine.no)))

    def refine(self, selected, rate, beta, scale):
        """Places whose block and all blocks around it are tissue stay so, those with none around them do not; between, the votes tell."""
        coarse, fine = self.pooled, self.fine
        room = np.zeros((coarse.planes + 2, coarse.height + 2, coarse.width + 2), dtype=np.int64)
        inside = np.zeros_like(room)
        inside[1:-1, 1:-1, 1:-1] = 1
        at = tuple(v + 1 for v in (coarse.key // (coarse.width * coarse.height), coarse.key // coarse.width % coarse.height, coarse.key % coarse.width))
        room[at] = selected
        for d in range(3):
            room, inside = (v + np.roll(v, 1, axis=d) + np.roll(v, -1, axis=d) for v in (room, inside))
        force = np.where(room[at] == inside[at], 1, np.where(room[at] == 0, -1, 0))[self.owner]
        gain = np.where(force != 0, force * 1000 * scale, fine.value(rate, float(scale)))
        active = _cut(gain, fine.joined(), beta)
        return active, int((fine.up + fine.dn + fine.no)[active].sum()), None, gain


def volume_sample(X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, step, rad, tile, threads, pool_b, projected, gone=()):
    """Exact pure-NumPy reference for volcut::sample: the votes of vote_map, kept layer by layer (or all in one, if `projected`)."""
    m, o, one, l0 = int(k.size) - 1, step // 2, step // 2, ((L - 1) // 2) % 2
    g = m + rad
    rows, cols, tile = (h + step - 1) // step, (w + step - 1) // step, (tile + pool_b - 1) // pool_b * pool_b
    high, wide, tx = -(-rows // pool_b), -(-cols // pool_b), -(-cols // tile)
    square = float(pool_b * step) * px
    A, B = (_blur(_fill(X, Y, Zl, half, Wq, start, side, nx, ny, q, px, -g, -g, L, h + 2 * g, w + 2 * g)[0], k, kz) for q in (0, 1))
    turn = [(math.cos(q * math.pi / 4.0), math.sin(q * math.pi / 4.0)) for q in range(4)]
    ring = [(int(round(rad * sn)), int(round(rad * cs))) for cs, sn in turn]
    votes: dict[int, list[int]] = {}
    parts: dict[tuple[int, int], list[float]] = {}         # by tile and layer: the sums of contrast and of power
    counts: dict[int, list[int]] = {}
    top = 0.0
    out = [[_left_out(gone, (i + 0.5) * square, (j + 0.5) * square) for j in range(wide)] for i in range(high)]
    for number, l in enumerate(range(l0, L, 2)):
        for i in range(rows):
            for j in range(cols):
                gr, gc = i * step + o, j * step + o
                if gr >= h or gc >= w or out[i // pool_b][j // pool_b]:
                    continue
                y, x, t = gr + g, gc + g, (i // tile) * tx + j // tile
                ca, cb = float(A[l, y, x]), float(B[l, y, x])
                if ca == 0.0 and cb == 0.0:
                    continue
                v = votes.setdefault(((0 if projected else number // pool_b) * high + i // pool_b) * wide + j // pool_b, [0, 0, 0])
                p, c = parts.setdefault((t, number), [0.0] * 4), counts.setdefault(t, [0, 0, 0])
                top = max(top, ca + cb)
                if gr >= one and gr + one < h and gc >= one and gc + one < w:
                    ra, rb = (0.25 * (float(S[l, y, x + one]) + float(S[l, y, x - one]) + float(S[l, y + one, x]) + float(S[l, y - one, x])) for S in (A, B))
                    p[2] += (ca - ra) * (cb - rb)
                    p[3] += ca * cb
                gy = gx = 0.0
                for (cs, sn), (dy, dx) in zip(turn, ring):
                    u = float((A[l, y + dy, x + dx] + B[l, y + dy, x + dx]) - (A[l, y - dy, x - dx] + B[l, y - dy, x - dx]))
                    gy += u * sn
                    gx += u * cs
                e = math.sqrt(gy * gy + gx * gx)
                gy, gx = (gy / e, gx / e) if e > 0.0 else (0.0, 1.0)
                dy, dx = int(round(rad * gx)), int(round(-rad * gy))
                if not (0 <= gr + dy < h and 0 <= gc + dx < w and 0 <= gr - dy < h and 0 <= gc - dx < w):
                    continue
                (ap, am), (bp, bm) = ((float(S[l, y + dy, x + dx]), float(S[l, y - dy, x - dx])) for S in (A, B))
                ea, eb = 0.5 * (ap + am), 0.5 * (bp + bm)
                p[0] += (ca - ea) * (cb - eb)
                p[1] += (ca + ea) * (cb + eb)
                va, vb = (int(c_ > p_ and c_ > m_) - int(c_ < p_ and c_ < m_) for c_, p_, m_ in ((ca, ap, am), (cb, bp, bm)))
                which = 2 if va * vb == -1 else 0 if va == 1 and vb == 1 else 1 if va == -1 and vb == -1 else None
                if which is not None:
                    v[which] += 1
                    c[which] += 1
    lift = bulk = 0.0
    for at in sorted(parts):
        lift += parts[at][0]
        bulk += parts[at][1]
    sums = []
    for t in sorted(counts):
        total = [0.0] * 4
        for at in sorted(q for q in parts if q[0] == t):
            total = [a + b for a, b in zip(total, parts[at])]
        sums.append([float(v) for v in counts[t]] + total)
    key = sorted(votes)
    layers = 1 if projected else -(-((L - l0 + 1) // 2) // pool_b)
    return VolumeTape(layers, high, wide, key, *zip(*(votes[q] for q in key)) if key else ((), (), ()), top=top / float(PART * PART),
                      contrast=lift / bulk if bulk > 0.0 else 0.0, tile=sorted(counts), sums=sums, tiles_x=tx)


def _height(X, Y, Zl, half, Wq, start, side, nx, ny, which, px, h, w, L, k, kz, score, shape):
    """What the molecules climb: the density, or the chance of a place to lie in the nucleus of a cell (`Shape` in C++)."""
    m = int(k.size) - 1
    at = (X, Y, Zl, half), (start, side, nx, ny, which, px, -m, -m, L, h + 2 * m, w + 2 * m)
    b = _blur(_fill(*at[0], Wq, *at[1])[0], k, kz)
    if score.size == 0:
        return b
    usual, most, gain, trust = shape
    v = _blur(_fill(*at[0], score, *at[1])[0], k, kz)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = most + gain * v / (b + trust)
        return np.where(b > 0.0, b / (b + usual) * (t + np.sqrt(t * t + 1.0)), 0.0)


def survey(X, Y, Zl, half, Wq, score, start, side, nx, ny, unit, grain, px, h, w, L, k, kz, tile, threads):
    """What the molecules count, the area they cover, the squares of the mean scores around them, and what these would be by
    chance for a variance of one (see ``field_accel.hpp``)."""
    m = int(k.size) - 1
    C, V = (_fill(X, Y, Zl, half, W_, start, side, nx, ny, 2, px, -m, -m, L, h + 2 * m, w + 2 * m)[0] for W_ in (Wq, score))
    r, c = (((v.astype(np.float64) + 0.5 * px) / px).astype(np.int64) + m for v in (Y, X))
    at = (Zl if L > 1 else np.zeros(X.size, dtype=np.int64)), r, c
    n, by_chance, v = _blur(C, k, kz)[at], _blur(C, k * k, kz * kz)[at], _blur(V, k, kz)[at]
    mass = [int(q) for q in Wq] if Wq.size else [1] * X.size
    part, one = PART * PART * grain, 1048576.0
    mean = v / n * unit
    of = (np.full(X.size, 1.0), np.rint(part / n * one), np.rint(mean * mean * one), np.rint(part / n * (by_chance / n) * one))
    return tuple(float(sum(a * int(b) for a, b in zip(mass, q))) / grain / (one if j else 1.0) for j, q in enumerate(of))


def corners(X, Y, Zl, half, Wq, score, start, side, nx, ny, least, px, h, w, L, near, far, kz, tile, threads):
    """Corners of the part of the map above its surroundings that bulge, and that cave in (see ``field_accel.hpp``)."""
    m = int(far.size) - 1
    C, V = (_fill(X, Y, Zl, half, W_, start, side, nx, ny, 2, px, -m, -m, L, h + 2 * m, w + 2 * m)[0] for W_ in (Wq, score))
    n0, n1, v0, v1 = (_blur(A, k, kz)[:, m:m + h, m:m + w] for A in (C, V) for k in (near, far))
    four = lambda A: np.stack([A[:, :-1, :-1], A[:, :-1, 1:], A[:, 1:, :-1], A[:, 1:, 1:]])
    above, dense = four(v0 * n1 > v1 * n0).sum(0), four(n0 > least).all(0)
    return int(np.count_nonzero(dense & (above == 1))), int(np.count_nonzero(dense & (above == 3)))


NONE = np.zeros(0, dtype=np.int64)


def climb(at, which, X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, dz, tile, room, threads, score=NONE, shape=()):
    m = int(k.size) - 1
    r0, c0 = -m, -m
    S = _height(X, Y, Zl, half, Wq, start, side, nx, ny, which, px, h, w, L, k, kz, score, shape)
    hw = h * w
    dy8 = (0, 0, 1, -1, 1, 1, -1, -1)
    dx8 = (1, -1, 0, 0, 1, -1, 1, -1)
    inv_sqrt2 = 0.7071067811865476
    for i in range(int(at.size)):
        p = int(at[i])
        l = p // hw; r = (p % hw) // w; c = p % w
        while True:
            v = float(S[l, r - r0, c - c0])
            best = 0.0; bl, br, bc = l, r, c
            for d in range(8):
                rr, cc = r + dy8[d], c + dx8[d]
                if 0 <= rr < h and 0 <= cc < w:
                    e = (float(S[l, rr - r0, cc - c0]) - v) * (1.0 if d < 4 else inv_sqrt2)
                    if e > best:
                        best = e; bl, br, bc = l, rr, cc
            for d in (-1, 1):
                if 0 <= l + d < L:
                    e = (float(S[l + d, r - r0, c - c0]) - v) / dz
                    if e > best:
                        best = e; bl, br, bc = l + d, r, c
            if best <= 0.0:
                break
            l, r, c = bl, br, bc
        at[i] = l * hw + r * w + c


def climb_rims(at, X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, dz, tile, threads, score=NONE, shape=()):
    """Climb, and tell the height under every molecule and, hill by hill, how many molecules stand where the next pixel
    leads to another top, and the height there summed over them."""
    m = int(k.size) - 1
    S = _height(X, Y, Zl, half, Wq, start, side, nx, ny, 2, px, h, w, L, k, kz, score, shape)[:, m:m + h, m:m + w].reshape(-1)
    level = S[at].astype(np.float32)
    top = np.arange(L * h * w, dtype=np.int64)
    climb(top, 2, X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, dz, tile, 0, threads, score, shape)
    here = np.zeros(top.size, dtype=np.int64)
    np.add.at(here, at, Wq if Wq.size == X.size else 1)
    at[:] = top[at]
    p = np.nonzero(here)[0]
    lay, row, col = p // (h * w), (p % (h * w)) // w, p % w
    out = []
    for ok, step in ((col > 0, -1), (col + 1 < w, 1), (row > 0, -w), (row + 1 < h, w), (lay > 0, -h * w), (lay + 1 < L, h * w)):
        a = p[ok]
        a = a[top[a] != top[a + step]]
        out.append((top[a], here[a].astype(np.float64), here[a] * 0.5 * (S[a] + S[a + step])))
    return level, *(np.concatenate(v) for v in zip(*out))


def next_nearest(X, Y, Z, nuc, live, besides, start, nx, ny, threads):
    """The nearest nucleus besides a given one, and the squared distance to it."""
    from scipy.spatial import cKDTree

    n = int(X.size)
    d2 = np.full(n, np.inf, dtype=np.float32)
    who = np.full(n, -1, dtype=np.int32)
    pts = np.column_stack([X, Y, Z] if Z.size == n else [X, Y]).astype(np.float64)
    best = np.full(n, np.inf)
    for q in np.unique(nuc[nuc >= 0]):
        ask = np.nonzero(live & (besides >= 0) & (besides != q))[0]
        if ask.size:
            own = pts[nuc == q]
            d = ((pts[ask] - own[cKDTree(own).query(pts[ask])[1]]) ** 2).sum(1)
            new = d < best[ask]
            best[ask[new]] = d[new]
            who[ask[new]] = q
    seen = who >= 0
    d2[seen] = best[seen].astype(np.float32)
    return d2, who


def places_rings(X, Y, Z, nuc, start, side, nx, ny, Lx, Ly, zmin, tall, step, far_max, gone, threads):
    """Reference dyadic grid-ring histogram matching C++20 places_rings bit-for-bit."""
    from scipy.spatial import cKDTree

    n = int(X.size)
    out = np.zeros(int(far_max) + 1, dtype=np.float64)
    held = nuc >= 0
    if n == 0 or not np.any(held):
        return out
    deep = Z.size == n
    nx_p, ny_p = X[held], Y[held]
    pts = np.column_stack([nx_p, ny_p, Z[held]] if deep else [nx_p, ny_p]).astype(np.float64)
    tree = cKDTree(pts)
    pitch = max(4.0 * step, math.sqrt(Lx * Ly / n))
    if tall > pitch:
        pitch = max(4.0 * step, (Lx * Ly * tall / n) ** (1.0 / 3.0))
    inner, outer, finest = 0.0, 16.0 * pitch, 0
    while True:
        rows, cols, planes = (max(1, int(v / pitch)) for v in (Ly, Lx, tall))
        finest = finest or rows * cols * planes
        y = (np.arange(rows) + 0.5) * (Ly / rows)
        x = (np.arange(cols) + 0.5) * (Lx / cols)
        near = np.zeros((int(Ly / outer) + 3, int(Lx / outer) + 3), dtype=np.bool_)
        near[(ny_p / outer).astype(np.int64) + 1, (nx_p / outer).astype(np.int64) + 1] = True
        for v in (near, near.T):
            was = v.copy()
            v[1:] |= was[:-1]
            v[:-1] |= was[1:]
        r, c = (y / outer).astype(np.int64) + 1, (x / outer).astype(np.int64) + 1
        X_q, Y_q, Z_q, left, band = [], [], [], False, max(1, (1 << 18) // cols)
        for i in range(0, rows, band):
            ask = near[r[i:i + band]][:, c]
            left |= not ask.all()
            at, on = np.nonzero(ask)
            ys, xs = y[at + i], x[on]
            if gone:
                blocked = np.zeros(ys.size, dtype=np.bool_)
                for of, h, w, gs in gone:
                    key = np.clip((ys / gs).astype(np.int64), 0, h - 1) * w + np.clip((xs / gs).astype(np.int64), 0, w - 1)
                    if of.dtype == np.bool_:
                        blocked |= of.reshape(-1)[key]
                    elif of.size:
                        blocked |= of[np.minimum(np.searchsorted(of, key), of.size - 1)] == key
                ys, xs = ys[~blocked], xs[~blocked]
            X_q += [xs.astype(np.float32)] * planes
            Y_q += [ys.astype(np.float32)] * planes
            if deep:
                Z_q += [np.full(xs.size, v, dtype=np.float32) for v in zmin + (np.arange(planes) + 0.5) * (tall / planes)]
        if X_q:
            qx, qy = np.concatenate(X_q), np.concatenate(Y_q)
            qpts = np.column_stack([qx, qy, np.concatenate(Z_q)] if deep else [qx, qy]).astype(np.float64)
            _, nn = tree.query(qpts, k=1)
            d2 = ((qpts - pts[nn]) ** 2).sum(1).astype(np.float32)
            far = np.sqrt(np.maximum(d2, 0.0))
        else:
            far = np.empty(0, dtype=np.float32)
        left |= bool((far > outer).any())
        far = far[(far > inner) & (far <= outer)] if inner > 0.0 else far[far <= outer]
        out += np.bincount(np.minimum(far / step, float(far_max)).astype(np.int64), minlength=int(far_max) + 1) * (finest / (rows * cols * planes))
        if not left or outer > Lx + Ly + tall:
            return out
        pitch, inner, outer = 2.0 * pitch, outer, 2.0 * outer


def nearest(X, Y, Z, nuc, live, start, side, nx, ny, other, threads):
    from scipy.spatial import cKDTree

    n = int(X.size)
    deep = Z.size == n
    d2 = np.full(n, np.inf, dtype=np.float32)
    who = np.full(n, -1, dtype=np.int32)
    in_idx = np.nonzero(nuc >= 0)[0]
    if in_idx.size == 0:
        return d2, who
    pts = np.column_stack([X, Y, Z]).astype(np.float64) if deep else np.column_stack([X, Y]).astype(np.float64)
    tree = cKDTree(pts[in_idx])
    if not other:
        d2[in_idx] = 0.0
        who[in_idx] = nuc[in_idx]
        q_idx = np.nonzero(live & (nuc < 0))[0]
        if q_idx.size:
            _, nn = tree.query(pts[q_idx], k=1)
            d2[q_idx] = ((pts[q_idx] - pts[in_idx[nn]]) ** 2).sum(1).astype(np.float32)
            who[q_idx] = nuc[in_idx[nn]]
    else:
        q_idx = np.nonzero(live)[0]
        if q_idx.size and in_idx.size >= 2:
            _, nn = tree.query(pts[q_idx], k=2)
            for idx_k, qi in enumerate(q_idx):
                j0 = in_idx[nn[idx_k, 0]]
                pick = 1 if j0 == qi else 0
                jp = in_idx[nn[idx_k, pick]]
                d2[qi] = np.float32(((pts[qi] - pts[jp]) ** 2).sum())
                who[qi] = nuc[jp]
    return d2, who


def distinct(at: np.ndarray):
    u, inv = np.unique(at, return_inverse=True)
    return u.astype(np.int64), inv.astype(np.int32)


def vote_map_pooled(X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, step, rad, tile, threads, pool_b, gone=(), survey=False):
    up, dn, no, seen, *rest = vote_map(X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, step, rad, tile, threads, gone, pool_b, survey)
    return pool(up, pool_b), pool(dn, pool_b), pool(no, pool_b), (pool(seen, pool_b) > 0), *rest


def rate_bound(up, dn, no, keep, perimeter, rates, need, units_nats, arc_cost, threads):
    return np.full(len(rates), np.inf, dtype=np.float64)


def rate_spectrum(up, dn, no, keep, beta, rates, scale, save, threads):
    from scipy import ndimage
    out = []
    for yes, nay in rates:
        gain_grid = np.rint((yes * (up.astype(np.float64) + dn) + nay * no) * scale).astype(np.int32)
        reg = region_cut(gain_grid, keep, beta)
        piece, k_c = ndimage.label(reg)
        if k_c == 0:
            out.append((np.zeros((1, 3), dtype=np.float64), np.zeros((keep.shape[0] if save else 0, keep.shape[1]), dtype=np.int32)))
            continue
        tu = np.bincount(piece.ravel(), weights=up.ravel(), minlength=k_c + 1)
        td = np.bincount(piece.ravel(), weights=dn.ravel(), minlength=k_c + 1)
        tn = np.bincount(piece.ravel(), weights=no.ravel(), minlength=k_c + 1)
        ol = np.zeros(k_c + 1, dtype=np.float64)
        for a, b, c, d in (
            (piece[:, :-1], piece[:, 1:], keep[:, :-1], keep[:, 1:]),
            (piece[:-1], piece[1:], keep[:-1], keep[1:]),
        ):
            edge = ((a > 0) != (b > 0)) & c & d
            ol += np.bincount(np.maximum(a, b)[edge], minlength=k_c + 1)
        triples = np.column_stack([np.minimum(tu, td), tn, ol])
        triples[0] = 0.0
        out.append((triples, piece.astype(np.int32) if save else np.zeros((0, keep.shape[1]), dtype=np.int32)))
    return out


def two_phases(X, Y, Zl, half, Wq, gene, hill, start, side, nx, ny, px, h, w, L, k, kz, genes, hills, window, grain, tight, most, tile, threads):
    """Log of how much more often every gene is met inside a cell than its own hills let expect (see ``two_phases.hpp``)."""
    n = int(X.size)
    weighted = Wq.size == n
    mass = Wq.astype(np.int64) if weighted else np.ones(n, dtype=np.int64)
    one = 4096.0 if weighted else 1048576.0
    own = float(k[0]) * float(k[0]) * float(kz[0])
    on = np.nonzero(hill >= 0)[0]
    m = mass[on]
    G = gene[on].astype(np.int64)
    key = 2 * hill[on].astype(np.int64) + half[on]
    keys, g = 2 * hills, int(k.size)
    exp = np.frompyfunc(lambda v: math.exp(min(v, 700.0)), 1, 1)

    def fixed(v, scale):                                              # rounded, halves away from zero
        v = np.asarray(v, dtype=np.float64)
        return np.trunc(v * scale + np.where(v < 0.0, -0.5, 0.5)).astype(np.int64)

    def total(at, v, size):
        t = np.zeros(size, dtype=np.int64)
        np.add.at(t, at, v)
        return t

    def around(load, load_unit):
        A = np.stack([_blur(_fill(X, Y, Zl, half, load, start, side, nx, ny, q, px, -g, -g, L, h + 2 * g, w + 2 * g)[0], k, kz) for q in (0, 1)])
        y, x = Y[on].astype(np.float64) / px, X[on].astype(np.float64) / px
        iy, ix = np.floor(y).astype(np.int64), np.floor(x).astype(np.int64)
        v, u = y - iy, x - ix
        q, l, r, c = 1 - half[on].astype(np.int64), (Zl[on].astype(np.int64) if L > 1 else np.zeros(on.size, dtype=np.int64)), iy + g, ix + g
        unit = 1.0 / (float(PART * PART) * load_unit)
        return unit * ((1.0 - v) * ((1.0 - u) * A[q, l, r, c] + u * A[q, l, r, c + 1]) + v * ((1.0 - u) * A[q, l, r + 1, c] + u * A[q, l, r + 1, c + 1]))

    load = np.zeros(n, dtype=np.int64)
    load[on] = m
    near = around(load, grain).astype(np.float32).astype(np.float64)
    count, area, of_gene = total(key, m, keys), total(key, m * fixed(1.0 / (near + own), one), keys), total(G, m, genes)
    everything = max(float(of_gene.sum()), 1.0)
    flat = np.where(area > 0, count.astype(np.float64) * one / np.maximum(area, 1), 0.0)
    share = flat[key] / (near + own)

    order = np.lexsort((near, key))
    first = np.r_[0, np.cumsum(np.bincount(key, minlength=keys))]
    size_, at = np.diff(first), first[:-1]
    held = size_ > 0
    ranked = near[order]
    middle = np.zeros(keys)
    middle[held] = 0.5 * (ranked[(at + (size_ - 1) // 2)[held]] + ranked[(at + size_ // 2)[held]])
    S = np.where(near > middle[key], 1.0, np.where(near < middle[key], 0.0, 0.5))

    def fit(S):
        s = m * fixed(S, one)
        mean = np.where(count > 0, total(key, s, keys).astype(np.float64) / (np.maximum(count, 1).astype(np.float64) * one), 0.0)
        inside, expected = total(G, s, genes), total(G, m * fixed(mean[key], one), genes)
        a, b, c = float(s.sum()) / one, float((m * fixed(S * share, one)).sum()) / one, float((m * fixed(share, one)).sum()) / one
        u, few = 1.0 / (one * grain), 0.5
        lean, noise, middle_ = np.zeros(genes), np.zeros(genes), 0.0
        for q in range(genes):
            c_, i, e = float(of_gene[q]) / grain, float(inside[q]) * u, float(expected[q]) * u
            lean[q] = math.log((i + few) / (e + few)) - math.log((c_ - i + few) / (c_ - e + few))
            noise[q] = 1.0 / max(i, few) + 1.0 / max(c_ - i, few)
            middle_ += float(of_gene[q]) / everything * lean[q]
        lean = np.rint((lean - middle_) * 1048576.0) / 1048576.0
        tiny = 1.0 / one
        return (lean, noise, math.log(max(a, tiny) / max(b, tiny)), math.log(max(float(of_gene.sum()) - a, tiny) / max(c - b, tiny)),
                min(max(b / max(c, tiny), tiny), 1.0 - tiny))

    lean, noise, r1, r0, nu = fit(S)
    rounds, turn = 0, np.zeros(genes)
    while True:
        old = lean
        load[on] = m * fixed(lean, one)[G]
        mean = np.where(count > 0, total(key, load[on], keys).astype(np.float64) / (np.maximum(count, 1).astype(np.float64) * one), 0.0)
        odds, step, rise = math.log(nu / (1.0 - nu)), r1 - r0, math.exp(r1) - math.exp(r0)
        v = around(load, one * grain)
        S = (1.0 / (1.0 + exp(-(odds + window * (v - near * mean[key ^ 1] + near * step - flat[key] * rise))).astype(np.float64))).astype(np.float32).astype(np.float64)
        lean, noise, r1, r0, nu = fit(S)
        rounds += 1
        moved = onward = size = 0.0
        last, turn = turn, lean - old
        for q in range(genes):
            c = float(of_gene[q]) / everything
            moved += c * turn[q] * turn[q]
            onward += c * turn[q] * last[q]
            size += c * (lean[q] * lean[q] + noise[q])
        if moved <= tight * tight * size or rounds >= most:
            break
        if onward < 0.0:                                              # where the weights turn back they go half the way
            lean = np.rint((old + 0.5 * turn) * 1048576.0) / 1048576.0
    spread = size = 0.0
    for q in range(genes):
        spread += float(of_gene[q]) / everything * (lean[q] * lean[q] - noise[q])
    if spread > 0.0:                                                  # the spread is one more number to tell: is it worth its price?
        seen = of_gene > 0
        f, z2 = spread / noise[seen], lean[seen] * lean[seen] / noise[seen]
        if float(sum(0.5 * (a * b / (1.0 + b) - math.log1p(b)) for a, b in zip(z2, f))) <= 0.5 * math.log(max(int(seen.sum()), 1)):
            spread = 0.0
    lean = np.rint(lean * spread / (spread + noise) * 1048576.0) / 1048576.0 if spread > 0.0 else np.zeros(genes)
    for q in range(genes):
        size += float(of_gene[q]) / everything * lean[q] * lean[q]
    return lean, rounds, r1 - r0, nu, math.sqrt(size)


def nuclear_bridge_half(cx, cy, cz, rms, threads=1):
    cx = np.asarray(cx, dtype=np.float64)
    cy = np.asarray(cy, dtype=np.float64)
    rms = np.asarray(rms, dtype=np.float64)
    m = int(cx.size)
    if m < 2:
        return 0.0
    has_z = (cz is not None and int(np.asarray(cz).size) == m)
    cz_a = np.asarray(cz, dtype=np.float64) if has_z else None
    sx = float(cx.max() - cx.min())
    sy = float(cy.max() - cy.min())
    sz = float(cz_a.max() - cz_a.min()) if has_z else -1.0
    primary = cx if (sx >= sy and sx >= sz) else (cy if sy >= sz else cz_a)
    ord_i = np.argsort(primary, kind="mergesort")
    px = cx[ord_i]; py = cy[ord_i]; pr = rms[ord_i]; pk = primary[ord_i]
    pz = cz_a[ord_i] if has_z else None
    delta = np.empty(m, dtype=np.float64)
    for p in range(m):
        x0, y0, k0 = float(px[p]), float(py[p]), float(pk[p])
        z0 = float(pz[p]) if has_z else 0.0
        best_d2 = float("inf")
        best_r = float("inf")
        for q in range(p + 1, m):
            dk = float(pk[q]) - k0
            if dk * dk > best_d2:
                break
            dx = float(px[q]) - x0; dy = float(py[q]) - y0
            d2 = dx * dx + dy * dy + ((float(pz[q]) - z0) ** 2 if has_z else 0.0)
            rq = float(pr[q])
            if d2 < best_d2 or (d2 == best_d2 and rq < best_r):
                best_d2, best_r = d2, rq
        for q in range(p - 1, -1, -1):
            dk = k0 - float(pk[q])
            if dk * dk > best_d2:
                break
            dx = float(px[q]) - x0; dy = float(py[q]) - y0
            d2 = dx * dx + dy * dy + ((float(pz[q]) - z0) ** 2 if has_z else 0.0)
            rq = float(pr[q])
            if d2 < best_d2 or (d2 == best_d2 and rq < best_r):
                best_d2, best_r = d2, rq
        gap = math.sqrt(best_d2) - float(pr[p]) - best_r
        delta[p] = gap if gap > 0.0 else 0.0
    return 0.5 * float(np.median(delta))


def label_2d(mask):
    m = np.asarray(mask, dtype=np.bool_)
    h, w = m.shape
    lbl = np.zeros((h, w), dtype=np.int32)
    cnt = 0
    for r in range(h):
        for c in range(w):
            if not m[r, c] or lbl[r, c] != 0:
                continue
            cnt += 1
            lbl[r, c] = cnt
            q = [(r, c)]
            head = 0
            while head < len(q):
                cr, cc = q[head]; head += 1
                if cr > 0 and m[cr - 1, cc] and lbl[cr - 1, cc] == 0:
                    lbl[cr - 1, cc] = cnt; q.append((cr - 1, cc))
                if cr + 1 < h and m[cr + 1, cc] and lbl[cr + 1, cc] == 0:
                    lbl[cr + 1, cc] = cnt; q.append((cr + 1, cc))
                if cc > 0 and m[cr, cc - 1] and lbl[cr, cc - 1] == 0:
                    lbl[cr, cc - 1] = cnt; q.append((cr, cc - 1))
                if cc + 1 < w and m[cr, cc + 1] and lbl[cr, cc + 1] == 0:
                    lbl[cr, cc + 1] = cnt; q.append((cr, cc + 1))
    return lbl, cnt




def hill_genes(gene, hill, inner, mass, nh, threads):
    """Exact pure-NumPy reference for accel::hill_genes: the molecules of every gene on every hill, all of them and those
    outside of a nucleus.  Molecules of a negative hill are left out."""
    gene, hill = np.asarray(gene, dtype=np.int32), np.asarray(hill, dtype=np.int32)
    inner, mass = np.asarray(inner, dtype=np.bool_), np.asarray(mass, dtype=np.float64)
    n, nh = int(gene.size), int(nh)
    if (gene.ndim != 1 or hill.ndim != 1 or inner.ndim != 1 or mass.ndim != 1 or hill.size != n or inner.size != n
            or (mass.size != 0 and mass.size != n) or nh < 0 or int(threads) < 1):
        raise ValueError("invalid hill_genes support")
    if n and int(hill.max()) >= nh:
        raise ValueError("hill id out of range in hill_genes")
    on = hill >= 0
    if np.any(gene[on] < 0):
        raise ValueError("negative gene id in hill_genes")
    G = int(gene[on].max(initial=0)) + 1
    key, at = np.unique(hill[on].astype(np.int64) * G + gene[on], return_inverse=True)
    w = np.ones(at.size, dtype=np.float64) if mass.size == 0 else mass[on]
    return (
        (key // G).astype(np.int32), (key % G).astype(np.int32),
        np.bincount(at, weights=w, minlength=key.size).astype(np.float64),
        np.bincount(at, weights=np.where(inner[on], 0.0, w), minlength=key.size).astype(np.float64),
    )


def near_mean(at, value, point, ask, k, threads):
    """Exact pure-NumPy reference for accel::near_mean: the mean of some values over the k nearest points of a place, its own
    left out.  Ties go to the lower index.  Without any other point, the value of the place itself is given."""
    at, value = np.asarray(at, dtype=np.float64), np.asarray(value, dtype=np.float64)
    point, ask = np.asarray(point, dtype=np.bool_), np.asarray(ask, dtype=np.int64)
    if (at.ndim != 2 or value.ndim != 2 or point.ndim != 1 or ask.ndim != 1 or at.shape[1] != 3
            or not at.shape[0] == value.shape[0] == point.size or int(k) < 1 or int(threads) < 1):
        raise ValueError("invalid near_mean support")
    if ask.size and (int(ask.min()) < 0 or int(ask.max()) >= point.size):
        raise ValueError("near_mean query out of range")
    points = np.nonzero(point)[0]
    out = np.zeros((ask.size, value.shape[1]), dtype=np.float64)
    for i, a in enumerate(ask):
        others = points[points != a]
        d = at[others] - at[a]
        best = others[np.lexsort((others, d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]))[:int(k)]]
        for j in best:
            out[i] += value[j]
        out[i] = out[i] / best.size if best.size else value[a]
    return out


def near_count(at, point, ask, r2, most, threads):
    """Exact pure-NumPy reference for accel::near_count: how many points, up to `most`, lie nearer to a place than the square root of
    r2, itself among them if it is one."""
    at, point, ask, r2 = np.asarray(at, dtype=np.float64), np.asarray(point, dtype=np.bool_), np.asarray(ask, dtype=np.int64), np.asarray(r2, dtype=np.float64)
    if at.ndim != 2 or point.ndim != 1 or ask.ndim != 1 or r2.shape != ask.shape or at.shape[1] != 3 or at.shape[0] != point.size or int(most) < 1 or int(threads) < 1:
        raise ValueError("invalid near_count support")
    if ask.size and (int(ask.min()) < 0 or int(ask.max()) >= point.size):
        raise ValueError("near_count query out of range")
    out = np.zeros(ask.size, dtype=np.int64)
    for i, a in enumerate(ask):
        d = at[point] - at[a]
        out[i] = min(np.count_nonzero(d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2] < r2[i]), int(most))
    return out


def near_points(at, point, k, threads):
    """Exact pure-NumPy reference for accel::near_points: the k points nearest to every point, from near to far; ties go to the
    lower index, and -1 stands where there are fewer or where the place itself is none of the points."""
    at, point = np.asarray(at, dtype=np.float64), np.asarray(point, dtype=np.bool_)
    if at.ndim != 2 or point.ndim != 1 or at.shape[1] != 3 or at.shape[0] != point.size or int(k) < 1 or int(threads) < 1:
        raise ValueError("invalid near_points support")
    points = np.nonzero(point)[0]
    out = np.full((point.size, int(k)), -1, dtype=np.int32)
    for a in points:
        others = points[points != a]
        d = at[others] - at[a]
        best = others[np.lexsort((others, d[:, 0] * d[:, 0] + d[:, 1] * d[:, 1] + d[:, 2] * d[:, 2]))[:int(k)]]
        out[a, :best.size] = best
    return out


def foreign_rna(gene, hill, mark, low, mass, near, ask, held, grain, unit, threads):
    """Exact pure-NumPy reference for accel::foreign_rna: what is missing in likeness to the core on the opposite side among the
    molecules suspected to be foreign, what would be missing were all suspicions right, and the mass at every step of suspicion."""
    gene, hill, mark = np.asarray(gene, dtype=np.int32), np.asarray(hill, dtype=np.int32), np.asarray(mark, dtype=np.uint8)
    low, mass, near = np.asarray(low, dtype=np.int32), np.asarray(mass, dtype=np.float64), np.asarray(near, dtype=np.int32)
    ask, held, grain, unit, n = np.asarray(ask, dtype=np.int64), np.asarray(held, dtype=np.float64), int(grain), float(unit), gene.size
    if (gene.ndim != 1 or hill.size != n or mark.size != n or low.size != n or mass.size not in (0, n) or near.ndim != 2
            or held.ndim != 1 or ask.ndim != 1 or grain < 1 or not unit > 0.0 or int(threads) < 1):
        raise ValueError("invalid foreign_rna support")
    if ask.size and (int(ask.min()) < 0 or int(ask.max()) >= near.shape[0]):
        raise ValueError("hill out of range in foreign_rna")
    if near.size and int(near.max()) >= near.shape[0]:
        raise ValueError("neighbour out of range in foreign_rna")
    on = hill >= 0
    if np.any(on & ((hill >= near.shape[0]) | (gene < 0) | (gene >= held.size) | (mark > 7) | (low < 0) | (low > grain))):
        raise ValueError("molecule out of range in foreign_rna")
    units = np.ones(n, dtype=np.int64) if mass.size == 0 else np.rint(mass * unit).astype(np.int64)
    core, side, whole, step = mark > 3, mark & 3, float(held.sum()), float(grain) * unit
    missing, most, steps = np.zeros(ask.size), np.zeros(ask.size), np.zeros(grain + 1, dtype=np.int64)
    total = lambda pick, v: int(v[pick].sum())
    for j, h in enumerate(ask):
        mine = hill == h
        np.add.at(steps, low[mine], units[mine])
        beside = core & np.isin(hill, near[h][near[h] >= 0])
        cores = [total(mine & core & (side == s), units) for s in range(4)]
        alike = found = own = inside = 0.0
        squares = 0.0
        for s in range(4):
            if cores[3 - s] > 0:
                squares += float(sum(int(u) * int(v) * int(v) for u, v in zip(units[mine & (side == s)], low[mine & (side == s)])))
        for g in np.unique(gene[mine]):
            its = mine & (gene == g)
            usual = float(total(beside & (gene == g), units)) / float(total(beside, units)) if beside.any() else 0.0
            for s in range(4):
                if cores[3 - s] <= 0:
                    continue
                like = (float(total(its & core & (side == 3 - s), units)) / float(cores[3 - s]) - usual) * math.sqrt(whole / float(held[g]))
                here, suspected = float(total(its & core & (side == s), units)), float(total(its & (side == s), units * low))
                alike += here * like
                own += here
                found += suspected * like
                inside += suspected
        if own > 0.0 and beside.any():
            missing[j] = (alike / own * inside - found) / step
            most[j] = alike / own * squares / (step * float(grain))
    return missing, most, steps.astype(np.float64) / unit


def trim_heap():
    return None


def _places(X, Y, gene, Lx, Ly, reach, px, step, rows, cols):
    """Every place where a molecule lies, with the rarest gene there and its square; and the same places with their images in the
    mirrors at the edges, by y: x, y, gene and number (-1 for an image)."""
    x, y, g = np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64), np.asarray(gene, dtype=np.int64)
    order = np.lexsort((-g, x, y))
    x, y, g = x[order], y[order], g[order]
    new = np.ones(x.size, dtype=np.bool_)
    new[1:] = (x[1:] != x[:-1]) | (y[1:] != y[:-1])
    x, y, g = x[new], y[new], g[new]
    across = ((x, np.ones(x.size, dtype=np.bool_)), (-x, (x > 0.0) & (x < reach)), (2.0 * Lx - x, (x < Lx) & (x > Lx - reach)))
    along = ((y, np.ones(y.size, dtype=np.bool_)), (-y, (y > 0.0) & (y < reach)), (2.0 * Ly - y, (y < Ly) & (y > Ly - reach)))
    spots = [(u[i & j], v[i & j], g[i & j]) for v, j in along for u, i in across]
    xs, ys, gs = (np.concatenate(v) for v in zip(*spots))
    number = np.where(np.arange(xs.size) < x.size, np.arange(xs.size), -1)
    order = np.argsort(ys, kind="stable")
    row, col = (np.minimum(((v + 0.5 * px) / px).astype(np.int64) // step, m - 1) for v, m in ((y, rows), (x, cols)))
    return x, y, g, row, col, (xs[order], ys[order], gs[order], number[order])


def _nearest(x, y, i, all_, reach, k, steps):
    """Those nearer to place i than its k-th nearest place: which, and at what step of that distance.  None if that is too far away."""
    xs, ys, _, number = all_
    band = slice(*np.searchsorted(ys, (y - 1.001 * reach, y + 1.001 * reach)))
    dx, dy = xs[band] - x, ys[band] - y
    d = dx * dx + dy * dy
    d[number[band] == i] = np.inf
    if d.size <= k:
        return None
    far = np.partition(d, k - 1)[k - 1]
    if not far > 0.0 or far > reach * reach:
        return None
    near = np.nonzero(d < far)[0]
    return near + band.start, np.minimum((np.sqrt(d[near]) * (steps / math.sqrt(far))).astype(np.int64), steps - 1)


def neighbors(X, Y, gene, Lx, Ly, gap, reach, px, step, first, last, k, table, most, gain, seen, threads):
    """Exact pure-NumPy reference for crowd::neighbors: every place against its k nearest places, those with another gene counted by
    distance; the field goes on beyond its edges as in a mirror.  Fills rows first to last of `gain`, adds to `seen`, and returns how
    many squares were asked."""
    table, steps = np.asarray(table, dtype=np.int64), len(table)
    if (len(Y) != len(X) or len(gene) != len(X) or gap <= 0.0 or reach <= 0.0 or px <= 0.0 or step < 1 or k < 1 or threads < 1 or steps < 1 or seen.size != steps
            or gain.ndim != 3 or gain.shape[2] != table.shape[1] or not 0 <= first <= last <= gain.shape[0]):
        raise ValueError("invalid neighbors support")
    rows, cols, lanes = gain.shape
    x, y, g, row, col, all_ = _places(X, Y, gene, Lx, Ly, reach, px, step, rows, cols)
    total, asked = np.zeros((rows, cols, lanes), dtype=np.int64), np.zeros((rows, cols), dtype=np.bool_)
    for i in np.nonzero((row >= first) & (row < last))[0]:
        found = _nearest(x[i], y[i], i, all_, reach, k, steps)
        if found is None:
            continue
        asked[row[i], col[i]] = True
        z = found[1][all_[2][found[0]] != g[i]]
        seen += np.bincount(z, minlength=steps)
        total[row[i], col[i]] += table[z].sum(axis=0)
    gain[first:last] = np.clip((total[first:last] + 1024) >> 11, -32767, most)
    return int(asked.sum())


def pairs(X, Y, gene, Lx, Ly, gap, reach, px, step, first, last, k, rows, cols, law, names, near, more, score, root, axes, told, threads):
    """Exact pure-NumPy reference for crowd::pairs: which genes are near each other in blocks of 8 x 8 squares (adds to `near` and
    `more`); or, given their `score`, how well every block agrees with what all others teach (fills `told`)."""
    law, high, wide = np.asarray(law, dtype=np.int64), (rows + 7) // 8, (cols + 7) // 8
    learn, last_ = score.size == 0, first <= last <= rows and first % 8 == 0 and (last % 8 == 0 or last == rows)
    if (len(Y) != len(X) or len(gene) != len(X) or gap <= 0.0 or reach <= 0.0 or px <= 0.0 or step < 1 or k < 1 or threads < 1 or law.size < 1 or names < 1
            or rows < 1 or cols < 1 or first < 0 or not last_ or (near.size != names * names or more.size != names if learn
            else score.size != names * names or root.size != names or axes.size != 2 * names or told.size != 2 * high * wide)):
        raise ValueError("invalid pairs support")
    x, y, g, row, col, all_ = _places(X, Y, gene, Lx, Ly, reach, px, step, rows, cols)
    block = np.where(g < names, row // 8 * wide + col // 8, -1)
    home = np.where(all_[3] >= 0, block[all_[3]], -1)
    for b in np.unique(block[(row >= first) & (row < last) & (block >= 0)]):
        key, weight, surplus = [], [], []
        for i in np.nonzero(block == b)[0]:
            found = _nearest(x[i], y[i], i, all_, reach, k, law.size)
            if found is None:
                continue
            other = all_[2][found[0]]
            on = (home[found[0]] == b) & (other != g[i])
            if on.any():
                e = law[found[1][on]]
                key.append(np.minimum(other[on], g[i]) * names + np.maximum(other[on], g[i]))
                weight.append(e)
                surplus.append(e - (2 * int(e.sum()) + e.size) // (2 * e.size))
        if not key:
            continue
        key, at = np.unique(np.concatenate(key), return_inverse=True)
        w, s = (np.rint(np.bincount(at, weights=np.concatenate(v))).astype(np.int64) for v in (weight, surplus))
        p, q = key // names, key % names
        if learn:
            near.reshape(-1)[key] += w
            for v in (p, q):
                np.add.at(more, v, s)
            continue
        own = w.astype(np.float64) * root[p] * root[q]
        both, twice = np.stack([p, q], axis=1).ravel(), np.repeat(own, 2)
        qx = np.stack([np.bincount(both, weights=Q[np.stack([q, p], axis=1).ravel()] * twice, minlength=names) for Q in axes])
        c = [[float(np.cumsum(a * Q)[-1]) for Q in axes] for a in qx]
        v = own.copy()
        for e in range(2):
            v -= axes[e][p] * qx[e][q] + axes[e][q] * qx[e][p]
            for f in range(2):
                v += axes[e][p] * c[e][f] * axes[f][q]
        v = s.astype(np.float64) * (score.reshape(names, names)[p, q] - v * root[p] * root[q])
        told.reshape(-1, 2)[b] = float(np.cumsum(v)[-1]), float(np.cumsum(v * v)[-1])


def regions(gain, first, strengths, power, prior, change, shift, weight, noise, threads):
    """Exact pure-NumPy reference for crowd::regions: all divisions of a field into noise and tissue of some strengths that a tree of
    squares allows, summed; and, given a weight for every way to lay the tree, fills `noise`: how likely every square is noise."""
    gain, power, prior, weight = np.asarray(gain), np.asarray(power, dtype=np.float64), np.asarray(prior, dtype=np.float64), np.asarray(weight, dtype=np.float64)
    labels, ways = int(strengths) + 1, len(change) * len(shift)
    if (gain.ndim != 3 or first < 0 or strengths < 1 or first + strengths > gain.shape[2] or prior.size != labels or not power.size or not ways or threads < 1
            or not gain.size or weight.size not in (0, ways) or weight.size and noise.shape != gain.shape[:2]):
        raise ValueError("invalid regions support")
    value = gain[:, :, first:first + strengths].astype(np.int64)
    top = np.maximum(value.max(axis=2), 0)
    leaf = power[np.minimum(np.concatenate([top[..., None], top[..., None] - value], axis=2), power.size - 1)]
    nats, twos, rest = np.zeros(ways, dtype=np.int64), np.zeros(ways, dtype=np.int64), np.zeros(ways)
    if weight.size:
        noise[:] = 0.0
    mix = lambda w, v: sum((w[k] * v[..., k] for k in range(1, labels)), w[0] * v[..., 0])
    ones = np.ones(labels)
    for q in range(ways):
        if weight.size and weight[q] == 0.0:
            continue
        y = x = int(shift[q // len(change)])
        e = float(change[q % len(change)])
        have, floors = leaf, []
        while len(floors) < 3 or have.shape[0] * have.shape[1] > 1:
            sent = (1.0 - e) * have + (e * mix(prior, have))[..., None]
            i, j = ((np.arange(m) + a >> 1) - (a >> 1) for m, a in zip(have.shape, (y, x)))
            up = np.ones((i[-1] + 1, j[-1] + 1, labels))
            for a in (0, 1):
                for b in (0, 1):
                    r, c = np.nonzero(np.arange(i.size) + y & 1 == a)[0], np.nonzero(np.arange(j.size) + x & 1 == b)[0]
                    up[np.ix_(i[r], j[c])] *= sent[np.ix_(r, c)]
            power_of_two = np.frexp(up.max(axis=2))[1]
            twos[q] += int(power_of_two.sum())
            floors.append((have, sent, i, j))
            have, y, x = np.ldexp(up, -power_of_two[..., None]), y >> 1, x >> 1
        nats[q], rest[q] = int(top.sum()), float(mix(prior, have[0, 0]))
        if weight.size:
            above = prior * have / rest[q]
            for have, sent, i, j in reversed(floors):
                other = above[np.ix_(i, j)] / sent
                above = have * ((1.0 - e) * other + (e * prior) * mix(ones, other)[..., None])
                above = above / mix(ones, above)[..., None]
            noise += weight[q] * above[..., 0]
    return nats, twos, rest
