// Single-pass interleaved two-rail deposition and fused block-pooled contour-vote map.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "ground.hpp"
#include "team.hpp"

namespace packets {

namespace py = pybind11;
using i32 = int32_t;
using i64 = int64_t;
using u16 = uint16_t;
using u8 = uint8_t;
template <class T>
using In = py::array_t<T, py::array::c_style>;

struct Molecules {
    const float *X, *Y;
    const i32* Zl;
    const u8* half;
    const i64* Wq;
    const i64* start;
    double side;
    i64 n, nx, ny;
    bool has_w;

    static constexpr i64 PART = 64;

    i64 packet(i64* C, double px, i64 r0, i64 c0, i64 H, i64 W, i64 L, i64 lo, i64 hi) const {
        const i64 stride = (W + 2) * 2, plane = (H + 2) * stride;
        const double ya = (r0 - 1) * px, yb = (r0 + H) * px, xa = (c0 - 1) * px, xb = (c0 + W) * px;
        const i64 b0 = std::max<i64>(0, static_cast<i64>(ya / side));
        const i64 b1 = std::min(ny, static_cast<i64>(std::max(yb, 0.0) / side) + 1);
        const i64 a0 = std::max<i64>(0, static_cast<i64>(xa / side));
        const i64 a1 = std::min(nx, static_cast<i64>(std::max(xb, 0.0) / side) + 1);
        i64 found = 0;
        if (a0 >= a1) return found;
        for (i64 b = b0; b < b1; ++b) {
            const i64 left = std::max(lo, start[b * nx + a0]);
            const i64 right = std::min(hi, start[b * nx + a1]);
            if (left < 0 || right > n) throw std::invalid_argument("spatial ordering out of range");
            for (i64 i = left; i < right; ++i) {
                const double y = static_cast<double>(Y[i]) / px;
                const double x = static_cast<double>(X[i]) / px;
                const i64 iy = static_cast<i64>(std::floor(y));
                const i64 ix = static_cast<i64>(std::floor(x));
                const i64 r = iy - r0, c = ix - c0;
                if (r < -1 || c < -1 || r >= H || c >= W) continue;
                const i64 v = static_cast<i64>((y - static_cast<double>(iy)) * PART + 0.5);
                const i64 u = static_cast<i64>((x - static_cast<double>(ix)) * PART + 0.5);
                const i64 wm = has_w ? Wq[i] : 1;
                const i64 l = (L > 1) ? Zl[i] : 0;
                if (half[i] > 1) throw std::invalid_argument("gene rail must be 0 or 1");
                // One-pixel apron ensures (r+1) >= 0 and (c+1) >= 0 unconditionally (zero negative-pointer UB).
                i64* cell = C + l * plane + (r + 1) * stride + 2 * (c + 1) + half[i];
                cell[0] += wm * (PART - v) * (PART - u);
                cell[2] += wm * (PART - v) * u;
                cell[stride] += wm * v * (PART - u);
                cell[stride + 2] += wm * v * u;
                ++found;
            }
        }
        return found;
    }

    i64 fill(std::vector<i64>& C, double px, i64 r0, i64 c0, i64 H, i64 W, i64 L, i64 parts) const {
        const i64 size = (W + 2) * 2 * (H + 2) * L;
        C.assign(static_cast<size_t>(parts * size), 0);
        if (parts == 1) return packet(C.data(), px, r0, c0, H, W, L, 0, n);
        std::vector<i64> totals(static_cast<size_t>(parts), 0);
        septum_mt::slices(static_cast<int>(parts), 0, parts, [&](i64 a, i64 b) {
            for (i64 j = a; j < b; ++j) {
                totals[j] = packet(C.data() + j * size, px, r0, c0, H, W, L, (j * n) / parts, ((j + 1) * n) / parts);
            }
        });
        i64 count = totals[0];
        for (i64 j = 1; j < parts; ++j) {
            count += totals[j];
            const i64* src = C.data() + j * size;
            for (i64 i = 0; i < size; ++i) C[i] += src[i];
        }
        return count;
    }
};

struct Kernel {
    std::vector<double> k, kz;
    i64 m() const { return static_cast<i64>(k.size()) - 1; }
    i64 mz() const { return static_cast<i64>(kz.size()) - 1; }
};

inline Molecules make_molecules(
    const In<float>& X, const In<float>& Y, const In<i32>& Zl,
    const In<u8>& half, const In<i64>& Wq, const In<i64>& start,
    double side, i64 nx, i64 ny, i64 L
) {
    const i64 n = X.size();
    const bool has_w = (Wq.size() == n);
    if (Y.size() != n || half.size() != n || (L > 1 && Zl.size() != n) ||
        (Wq.size() != 0 && !has_w) || start.size() != nx * ny + 1 ||
        start.at(nx * ny) != n || !(side > 0.0) || L < 1) {
        throw std::invalid_argument("arrays do not fit together");
    }
    if (L > 1) {
        const i32* zp = Zl.data();
        for (i64 i = 0; i < n; ++i) {
            if (zp[i] < 0 || static_cast<i64>(zp[i]) >= L) {
                throw std::invalid_argument("layer index out of range [0, L)");
            }
        }
    }
    return {X.data(), Y.data(), Zl.data(), half.data(), has_w ? Wq.data() : nullptr, start.data(), side, n, nx, ny, has_w};
}

inline int sign2(double c, double p, double q) {
    return (c > p && c > q) ? 1 : ((c < p && c < q) ? -1 : 0);
}

inline void blur_interleaved(const i64* __restrict__ C, double* __restrict__ S, double* __restrict__ T, const Kernel& K, i64 L, i64 H, i64 W2) {
    const i64 m = K.m(), mz = K.mz();
    for (i64 l = 0; l < L; ++l) {
        for (i64 r = 0; r < H; ++r) {
            double* t = T + r * W2;
            const i64* c0 = C + (l * (H + 2) + r + 1) * (W2 + 4) + 2;
            for (i64 c = 0; c < W2; ++c) t[c] = K.kz[0] * static_cast<double>(c0[c]);
            for (i64 q = 1; q <= mz; ++q) {
                if (l - q >= 0) {
                    const i64* a = C + ((l - q) * (H + 2) + r + 1) * (W2 + 4) + 2;
                    for (i64 c = 0; c < W2; ++c) t[c] += K.kz[q] * static_cast<double>(a[c]);
                }
                if (l + q < L) {
                    const i64* a = C + ((l + q) * (H + 2) + r + 1) * (W2 + 4) + 2;
                    for (i64 c = 0; c < W2; ++c) t[c] += K.kz[q] * static_cast<double>(a[c]);
                }
            }
        }
        for (i64 r = m; r < H - m; ++r) {
            double* o = S + (l * H + r) * W2;
            const double* t = T + r * W2;
            for (i64 c = 0; c < W2; ++c) o[c] = K.k[0] * t[c];
            for (i64 q = 1; q <= m; ++q) {
                const double *u = T + (r - q) * W2, *d = T + (r + q) * W2, w = K.k[q];
                for (i64 c = 0; c < W2; ++c) o[c] += w * (u[c] + d[c]);
            }
        }
        for (i64 r = m; r < H - m; ++r) {
            double *o = S + (l * H + r) * W2, *t = T + r * W2;
            for (i64 c = 2 * m; c < W2 - 2 * m; ++c) t[c] = K.k[0] * o[c];
            for (i64 q = 1; q <= m; ++q) {
                const double w = K.k[q];
                for (i64 c = 2 * m; c < W2 - 2 * m; ++c) t[c] += w * (o[c - 2 * q] + o[c + 2 * q]);
            }
            for (i64 c = 2 * m; c < W2 - 2 * m; ++c) o[c] = t[c];
        }
    }
}

template <class Count>
inline py::tuple vote_map_impl(
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, i64 step, i64 rad, i64 tile, int threads, i64 pool, const py::tuple& gone, bool survey
) {
    if (!(px > 0.0) || h < 1 || w < 1 || L < 1 || k.size() < 1 || kz.size() < 1 ||
        rad < 1 || step < 1 || tile < 1 || threads <= 0 || nx < 1 || ny < 1) {
        throw std::invalid_argument("invalid vote geometry");
    }
    const Molecules M = make_molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const Kernel K{std::vector<double>(k.data(), k.data() + k.size()), std::vector<double>(kz.data(), kz.data() + kz.size())};
    const i64 py_ = (h + step - 1) / step, qx = (w + step - 1) / step;
    if (pool < 1 || pool > tile || pool > std::numeric_limits<Count>::max() / pool / ((L + 1) / 2)) {
        throw std::invalid_argument("invalid vote pooling");
    }
    const i64 reps_y = (py_ + pool - 1) / pool, reps_x = (qx + pool - 1) / pool;
    tile = ((tile + pool - 1) / pool) * pool;
    const i64 m = K.m(), g = m + rad;
    const i64 ty = (py_ + tile - 1) / tile, tx = (qx + tile - 1) / tile;
    const i64 o = step / 2, l0 = ((L - 1) / 2) % 2;
    py::array_t<Count> up_({static_cast<py::ssize_t>(reps_y), static_cast<py::ssize_t>(reps_x)}),
        dn_({static_cast<py::ssize_t>(reps_y), static_cast<py::ssize_t>(reps_x)}),
        no_({static_cast<py::ssize_t>(reps_y), static_cast<py::ssize_t>(reps_x)});
    py::array_t<bool> seen_({static_cast<py::ssize_t>(reps_y), static_cast<py::ssize_t>(reps_x)});
    Count *up = up_.mutable_data(), *dn = dn_.mutable_data(), *no = no_.mutable_data();
    bool* seen = seen_.mutable_data();
    // Contrast (difference over sum, squared) of the votes' own stencil.  The two gene halves share no counting noise,
    // so the product of what each of them sees is right on average, however few or many molecules there are.
    // Summed block by block and then over the blocks, so that no tiling can change it.
    double highest = 0.0, contrast = 0.0;
    // Power is the same without a direction, one width around: the place against the mean of its four neighbors one width
    // away, over the product of the levels.  A survey keeps the sums of every tile, for parts of the field to be judged:
    // votes for tops, for passes and split ones, the two sums of contrast, and the two of power.
    const ground::Ground left_out(gone);
    const double square = static_cast<double>(pool * step) * px;
    std::vector<std::array<double, 7>> sums;
    {
        py::gil_scoped_release go;
        std::fill(up, up + reps_y * reps_x, 0);
        std::fill(dn, dn + reps_y * reps_x, 0);
        std::fill(no, no + reps_y * reps_x, 0);
        std::fill(seen, seen + reps_y * reps_x, false);
        i64 ry[4], rx[4];
        double cs[4], sn[4];
        constexpr double pi = 3.141592653589793;
        for (int q = 0; q < 4; ++q) {
            cs[q] = std::cos(q * pi / 4.0);
            sn[q] = std::sin(q * pi / 4.0);
            ry[q] = static_cast<i64>(std::rint(rad * sn[q]));
            rx[q] = static_cast<i64>(std::rint(rad * cs[q]));
        }
        std::vector<double> top(static_cast<size_t>(ty * tx), 0.0);
        std::vector<double> rise(static_cast<size_t>(reps_y * reps_x), 0.0), level(rise.size(), 0.0);
        sums.assign(static_cast<size_t>(ty * tx), {});
        septum_mt::dynamic_pool(threads, ty * tx, [&](std::atomic<i64>& next) {
            const i64 most = tile * step + 2 * g;
            std::vector<i64> C;
            std::vector<double> T(static_cast<size_t>(2 * most * most));
            std::vector<double> A(static_cast<size_t>(2 * L * most * most));
            std::vector<u8> out;
            for (i64 t; (t = next.fetch_add(1)) < ty * tx;) {
                const i64 i0 = (t / tx) * tile, j0 = (t % tx) * tile;
                const i64 i1 = std::min(i0 + tile, py_), j1 = std::min(j0 + tile, qx);
                const i64 b0 = i0 / pool, a0 = j0 / pool, b1 = (i1 + pool - 1) / pool, a1 = (j1 + pool - 1) / pool;
                if (!left_out.open(out, b0, b1, a0, a1, square)) continue;
                auto& sum = sums[t];
                const i64 r0 = i0 * step - g, c0 = j0 * step - g;
                const i64 H = (i1 - i0) * step + 2 * g, W = (j1 - j0) * step + 2 * g;
                const i64 bins = 2 * (W + 2) * (H + 2) * L;
                const i64 parts = (ty * tx == 1) ? septum_mt::effective_threads(threads, M.n / std::max<i64>(bins, 1)) : 1;
                if (!M.fill(C, px, r0, c0, H, W, L, parts)) continue;
                blur_interleaved(C.data(), A.data(), T.data(), K, L, H, 2 * W);
                double big = 0.0;
                for (i64 i = i0; i < i1; ++i) {
                    for (i64 j = j0; j < j1; ++j) {
                        const i64 gr = i * step + o, gc = j * step + o;
                        if (gr >= h || gc >= w || out[(i / pool - b0) * (a1 - a0) + j / pool - a0]) continue;
                        const i64 at = (i / pool) * reps_x + (j / pool);
                        for (i64 l = l0; l < L; l += 2) {
                            const double* a = A.data() + 2 * ((l * H + gr - r0) * W + gc - c0);
                            const double* b = a + 1;
                            const double ca = *a, cb = *b;
                            if (ca == 0.0 && cb == 0.0) continue;
                            seen[at] = true;
                            big = std::max(big, ca + cb);
                            double gy = 0.0, gx = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                const i64 d = 2 * (ry[q] * W + rx[q]);
                                const double u = (a[d] + b[d]) - (a[-d] + b[-d]);
                                gy += u * sn[q];
                                gx += u * cs[q];
                            }
                            const i64 one = step / 2;
                            if (gr >= one && gr + one < h && gc >= one && gc + one < w) {
                                const double ra = 0.25 * (a[2 * one] + a[-2 * one] + a[2 * one * W] + a[-2 * one * W]);
                                const double rb = 0.25 * (b[2 * one] + b[-2 * one] + b[2 * one * W] + b[-2 * one * W]);
                                sum[5] += (ca - ra) * (cb - rb);
                                sum[6] += ca * cb;
                            }
                            const double e = std::sqrt(gy * gy + gx * gx);
                            if (e > 0.0) {
                                gy /= e;
                                gx /= e;
                            } else {
                                gy = 0.0;
                                gx = 1.0;
                            }
                            const i64 dy = static_cast<i64>(std::rint(rad * gx));
                            const i64 dx = static_cast<i64>(std::rint(-rad * gy));
                            if (!(gr + dy >= 0 && gr + dy < h && gc + dx >= 0 && gc + dx < w &&
                                  gr - dy >= 0 && gr - dy < h && gc - dx >= 0 && gc - dx < w)) continue;
                            const i64 d = 2 * (dy * W + dx);
                            const double ea = 0.5 * (a[d] + a[-d]), eb = 0.5 * (b[d] + b[-d]);
                            const double lift = (ca - ea) * (cb - eb), bulk = (ca + ea) * (cb + eb);
                            rise[at] += lift;
                            level[at] += bulk;
                            sum[3] += lift;
                            sum[4] += bulk;
                            const int va = sign2(ca, a[d], a[-d]);
                            const int vb = sign2(cb, b[d], b[-d]);
                            if (va * vb == -1) ++no[at], ++sum[2];
                            else if (va == 1 && vb == 1) ++up[at], ++sum[0];
                            else if (va == -1 && vb == -1) ++dn[at], ++sum[1];
                        }
                    }
                }
                top[t] = big;
            }
        });
        for (double v : top) highest = std::max(highest, v / static_cast<double>(Molecules::PART * Molecules::PART));
        double rises = 0.0, levels = 0.0;
        for (double v : rise) rises += v;
        for (double v : level) levels += v;
        contrast = levels > 0.0 ? rises / levels : 0.0;
    }
    if (!survey) return py::make_tuple(up_, dn_, no_, seen_, highest, contrast);
    py::array_t<double> table({static_cast<py::ssize_t>(ty * tx), static_cast<py::ssize_t>(7)});
    double* dst = table.mutable_data();
    for (size_t i = 0; i < sums.size(); ++i) std::copy_n(sums[i].data(), 7, dst + 7 * i);
    return py::make_tuple(up_, dn_, no_, seen_, highest, contrast, table, tx);
}

}  // namespace packets
