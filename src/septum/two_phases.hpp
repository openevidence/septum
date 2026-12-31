// Two phases inside hills: which genes are met more often inside a cell than its own hill lets expect?
//
// Every molecule is judged by the molecules of the other gene half around it, by their genes and by their density, so
// that it never votes for itself.  A hill is compared with nothing but itself: what differs between cells drops out.
// All sums are exact 128-bit integers, so neither molecule order, thread count, nor large molecule weights can cause
// drift or signed overflow.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "team.hpp"
#include "vote_packets.hpp"

namespace phases {

namespace py = pybind11;
using packets::i32;
using packets::i64;
using packets::In;
using packets::u8;
__extension__ using i128 = __int128;

inline i64 fixed(double v, double scale) {
    const double x = v * scale;
    constexpr double lim = 2.81474976710656e14;  // 2^48 (leaves 2^15 headroom in i64 before i128 products)
    const double c = (x > lim) ? lim : ((x < -lim) ? -lim : x);
    return static_cast<i64>(c + (c < 0.0 ? -0.5 : 0.5));
}

// Hands every molecule the smoothed map of the other half at its place, in units of `load_unit` per pixel.
// Uses unified exact vote_packets.hpp:52-68 coordinate/apron rules with __int128 accumulation for BOTH 2D (L == 1)
// and 3D (L > 1, bounded z-bricks of depth <= 32 + 2*mz) in exact Z->Y->X arithmetic order so output is bit-for-bit
// identical across all tile sizes, thread counts, and reference.py with zero int64 overflow even for Wq = 1<<24.
template <class Acc, class Take>
inline void around_impl(const packets::Molecules& M, const packets::Kernel& K, const std::vector<i64>& load, double load_unit,
                        double px, i64 h, i64 w, i64 L, i64 tile, int threads, Take&& take) {
    const i64 g = K.m() + 1, ty = (h + tile - 1) / tile, tx = (w + tile - 1) / tile;
    const i64 m = K.m(), mz = (L > 1) ? K.mz() : 0;
    const i64 zside = (L > 1) ? std::min<i64>(L, 32) : 1;
    const i64 tz = (L + zside - 1) / zside;
    const double unit = 1.0 / (static_cast<double>(packets::Molecules::PART * packets::Molecules::PART) * load_unit);
    septum_mt::dynamic_pool(threads, tz * ty * tx, [&](std::atomic<i64>& next) {
        const i64 most = tile + 2 * g;
        std::vector<Acc> C;
        std::vector<double> T(static_cast<size_t>(2 * most * most));
        std::vector<double> OUT(static_cast<size_t>(2 * zside * most * most));
        for (i64 tid; (tid = next.fetch_add(1)) < tz * ty * tx;) {
            const i64 bz = tid / (ty * tx), rem = tid % (ty * tx);
            const i64 by = rem / tx, bx = rem % tx;
            const i64 z0 = bz * zside, z1 = std::min(z0 + zside, L);
            const i64 zl0 = std::max<i64>(0, z0 - mz), zl1 = std::min<i64>(L, z1 + mz), Z = zl1 - zl0;
            const i64 i0 = by * tile, j0 = bx * tile, i1 = std::min(i0 + tile, h), j1 = std::min(j0 + tile, w);
            const i64 r0 = i0 - g, c0 = j0 - g, H = i1 - i0 + 2 * g, B = j1 - j0 + 2 * g, W2 = 2 * B;
            const i64 b0 = std::max<i64>(0, static_cast<i64>(r0 * px / M.side) - 1), b1 = std::min(M.ny, static_cast<i64>((r0 + H) * px / M.side) + 2);
            const i64 a0 = std::max<i64>(0, static_cast<i64>(c0 * px / M.side) - 1), a1 = std::min(M.nx, static_cast<i64>((c0 + B) * px / M.side) + 2);
            if (a0 >= a1) continue;
            const i64 stride = W2 + 4, plane = (H + 2) * stride;
            C.assign(static_cast<size_t>(Z * plane), 0);
            bool any_m = false;
            for (i64 b = b0; b < b1; ++b) {
                for (i64 i = M.start[b * M.nx + a0]; i < M.start[b * M.nx + a1]; ++i) {
                    const i64 l = (L > 1) ? static_cast<i64>(M.Zl[i]) : 0;
                    if (l < zl0 || l >= zl1) continue;
                    const double y = static_cast<double>(M.Y[i]) / px;
                    const double x = static_cast<double>(M.X[i]) / px;
                    const i64 iy = static_cast<i64>(std::floor(y));
                    const i64 ix = static_cast<i64>(std::floor(x));
                    const i64 r = iy - r0, c = ix - c0;
                    if (r < -1 || c < -1 || r >= H || c >= B) continue;
                    const i64 fy = static_cast<i64>((y - static_cast<double>(iy)) * packets::Molecules::PART + 0.5);
                    const i64 fx = static_cast<i64>((x - static_cast<double>(ix)) * packets::Molecules::PART + 0.5);
                    const Acc w0 = static_cast<Acc>(load[static_cast<size_t>(i)]);
                    const Acc wy0 = packets::Molecules::PART - fy, wx0 = packets::Molecules::PART - fx;
                    Acc* dst = C.data() + (l - zl0) * plane + (r + 1) * stride + 2 * (c + 1) + M.half[i];
                    dst[0] += w0 * wy0 * wx0;
                    dst[2] += w0 * wy0 * fx;
                    dst[stride] += w0 * fy * wx0;
                    dst[stride + 2] += w0 * fy * fx;
                    any_m = true;
                }
            }
            if (!any_m) continue;
            for (i64 l = z0; l < z1; ++l) {
                for (i64 r = 0; r < H; ++r) {
                    double* t = T.data() + r * W2;
                    const Acc* c0_p = C.data() + (l - zl0) * plane + (r + 1) * stride + 2;
                    if (L == 1) {
                        for (i64 c = 0; c < W2; ++c) t[c] = static_cast<double>(c0_p[c]);
                    } else {
                        for (i64 c = 0; c < W2; ++c) t[c] = K.kz[0] * static_cast<double>(c0_p[c]);
                        for (i64 q = 1; q <= mz; ++q) {
                            if (l - q >= 0) {
                                const Acc* a = C.data() + (l - q - zl0) * plane + (r + 1) * stride + 2;
                                for (i64 c = 0; c < W2; ++c) t[c] += K.kz[q] * static_cast<double>(a[c]);
                            }
                            if (l + q < L) {
                                const Acc* b_p = C.data() + (l + q - zl0) * plane + (r + 1) * stride + 2;
                                for (i64 c = 0; c < W2; ++c) t[c] += K.kz[q] * static_cast<double>(b_p[c]);
                            }
                        }
                    }
                }
                double* out_l = OUT.data() + (l - z0) * H * W2;
                for (i64 r = 0; r < H; ++r) {
                    double* o = out_l + r * W2;
                    const double* a0_p = T.data() + r * W2;
                    for (i64 c = 0; c < W2; ++c) o[c] = K.k[0] * a0_p[c];
                    for (i64 q = 1; q <= m; ++q) {
                        if (r - q >= 0) {
                            const double* u = T.data() + (r - q) * W2;
                            for (i64 c = 0; c < W2; ++c) o[c] += K.k[q] * u[c];
                        }
                        if (r + q < H) {
                            const double* d = T.data() + (r + q) * W2;
                            for (i64 c = 0; c < W2; ++c) o[c] += K.k[q] * d[c];
                        }
                    }
                }
                for (i64 r = 0; r < H; ++r) {
                    double* o = out_l + r * W2;
                    double* t = T.data() + r * W2;
                    for (i64 c = 0; c < W2; ++c) t[c] = K.k[0] * o[c];
                    for (i64 q = 1; q <= m; ++q) {
                        const i64 d = 2 * q;
                        for (i64 c = d; c < W2; ++c) t[c] += K.k[q] * o[c - d];
                        for (i64 c = 0; c < W2 - d; ++c) t[c] += K.k[q] * o[c + d];
                    }
                    std::copy(t, t + W2, o);
                }
            }
            const i64 qb0 = std::max<i64>(0, static_cast<i64>(i0 * px / M.side) - 1), qb1 = std::min(M.ny, static_cast<i64>(i1 * px / M.side) + 2);
            const i64 qa0 = std::max<i64>(0, static_cast<i64>(j0 * px / M.side) - 1), qa1 = std::min(M.nx, static_cast<i64>(j1 * px / M.side) + 2);
            if (qa0 >= qa1) continue;
            for (i64 b = qb0; b < qb1; ++b) {
                for (i64 i = M.start[b * M.nx + qa0]; i < M.start[b * M.nx + qa1]; ++i) {
                    const i64 l = (L > 1) ? static_cast<i64>(M.Zl[i]) : 0;
                    if (l < z0 || l >= z1) continue;
                    const double y = static_cast<double>(M.Y[i]) / px, x = static_cast<double>(M.X[i]) / px;
                    const i64 iy = static_cast<i64>(std::floor(y)), ix = static_cast<i64>(std::floor(x));
                    if (iy < i0 || iy >= i1 || ix < j0 || ix >= j1) continue;
                    const double v = y - static_cast<double>(iy), u = x - static_cast<double>(ix);
                    const double* a = OUT.data() + ((l - z0) * H + iy - r0) * W2 + 2 * (ix - c0) + (1 - M.half[i]);
                    take(i, unit * ((1.0 - v) * ((1.0 - u) * a[0] + u * a[2]) + v * ((1.0 - u) * a[W2] + u * a[W2 + 2])));
                }
            }
        }
    });
}

template <class Take>
inline void around(const packets::Molecules& M, const packets::Kernel& K, const std::vector<i64>& load, double load_unit,
                   double px, i64 h, i64 w, i64 L, i64 tile, int threads, Take&& take) {
    if (M.has_w) {
        around_impl<i128>(M, K, load, load_unit, px, h, w, L, tile, threads, take);
    } else {
        around_impl<i64>(M, K, load, load_unit, px, h, w, L, tile, threads, take);
    }
}

inline py::tuple two_phases(
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i32> gene, In<i32> hill, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L, In<double> k, In<double> kz,
    i64 genes, i64 hills, double window, double grain, double tight, i64 most, i64 tile, int threads
) {
    const packets::Molecules M = packets::make_molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    if (k.size() < 1 || kz.size() < 1 || most < 1)
        throw std::invalid_argument("invalid phases");
    const packets::Kernel K{std::vector<double>(k.data(), k.data() + k.size()), std::vector<double>(kz.data(), kz.data() + kz.size())};
    const i64 n = M.n;
    if (gene.size() != n || hill.size() != n || genes < 1 || hills < 1 || !(px > 0.0) || !(grain > 0.0) || h < 1 || w < 1 || tile < 1 || threads < 1)
        throw std::invalid_argument("invalid phases");
    const i32 *G = gene.data(), *Hl = hill.data();
    for (i64 i = 0; i < n; ++i)
        if (G[i] < 0 || G[i] >= genes || Hl[i] >= hills || M.half[i] > 1) throw std::invalid_argument("gene, half or hill out of range");
    py::array_t<double> lean_(static_cast<py::ssize_t>(genes));
    double* lean = lean_.mutable_data();
    i64 rounds = 0;
    double r1 = 0.0, r0 = 0.0, nu = 0.5, size = 0.0;
    {
        py::gil_scoped_release go;
        const double one = M.has_w ? 4096.0 : 1048576.0, own = K.k[0] * K.k[0] * K.kz[0];
        const i64 keys = 2 * hills;
        const int crew = septum_mt::effective_threads(threads, n / 65536 + 1);
        auto key = [&](i64 i) { return 2 * static_cast<i64>(Hl[i]) + M.half[i]; };
        auto mass = [&](i64 i) { return M.has_w ? M.Wq[i] : i64(1); };
        // Exact 128-bit sums over molecules, one table per worker (order-, thread-, and weight-overflow-invariant).
        auto sum = [&](i64 cells, auto&& add) {
            std::vector<std::vector<i128>> part(static_cast<size_t>(crew));
            septum_mt::slices(crew, 0, crew, [&](i64 a, i64 b) {
                for (i64 c = a; c < b; ++c) {
                    part[c].assign(static_cast<size_t>(cells), 0);
                    for (i64 i = (c * n) / crew, e = ((c + 1) * n) / crew; i < e; ++i)
                        if (Hl[i] >= 0) add(i, part[c].data());
                }
            });
            for (int c = 1; c < crew; ++c)
                for (i64 j = 0; j < cells; ++j) part[0][j] += part[c][j];
            return std::move(part[0]);
        };

        std::vector<i64> load(static_cast<size_t>(n), 0);
        for (i64 i = 0; i < n; ++i) if (Hl[i] >= 0) load[i] = mass(i);
        std::vector<float> near(static_cast<size_t>(n), 0.0f), S(static_cast<size_t>(n), 0.0f);
        around(M, K, load, grain, px, h, w, L, tile, threads, [&](i64 i, double v) { near[i] = static_cast<float>(v); });

        const auto count = sum(keys, [&](i64 i, i128* t) { t[key(i)] += static_cast<i128>(mass(i)); });
        const auto area = sum(keys, [&](i64 i, i128* t) { t[key(i)] += static_cast<i128>(mass(i)) * fixed(1.0 / (near[i] + own), one); });
        const auto of_gene = sum(genes, [&](i64 i, i128* t) { t[G[i]] += static_cast<i128>(mass(i)); });
        i128 total = 0;
        for (i128 v : of_gene) total += v;
        const double all = std::max(static_cast<double>(total), 1.0);
        // Density of a hill's own area, for molecules that see it through the other half.
        std::vector<double> flat(static_cast<size_t>(keys), 0.0);
        for (i64 j = 0; j < keys; ++j) flat[j] = area[j] > 0 ? static_cast<double>(count[j]) * one / static_cast<double>(area[j]) : 0.0;

        // Start: the denser half of every hill.
        {
            std::vector<i64> first(static_cast<size_t>(keys + 1), 0), at;
            for (i64 i = 0; i < n; ++i) if (Hl[i] >= 0) ++first[key(i) + 1];
            for (i64 j = 0; j < keys; ++j) first[j + 1] += first[j];
            at.assign(first.begin(), first.end() - 1);
            std::vector<float> v(static_cast<size_t>(first[keys]));
            for (i64 i = 0; i < n; ++i) if (Hl[i] >= 0) v[at[key(i)]++] = near[i];
            std::vector<double> middle(static_cast<size_t>(keys), 0.0);
            septum_mt::slices(crew, 0, keys, [&](i64 a, i64 b) {
                for (i64 j = a; j < b; ++j) {
                    const i64 m = first[j + 1] - first[j];
                    if (m < 1) continue;
                    auto lo = v.begin() + first[j], hi = lo + m, mid = lo + m / 2;
                    std::nth_element(lo, mid, hi);
                    middle[j] = (m % 2) ? double(*mid) : 0.5 * (double(*mid) + double(*std::max_element(lo, mid)));
                }
            });
            for (i64 i = 0; i < n; ++i)
                if (Hl[i] >= 0) { const double c = middle[key(i)]; S[i] = near[i] > c ? 1.0f : (near[i] < c ? 0.0f : 0.5f); }
        }

        std::vector<double> noise(static_cast<size_t>(genes), 0.0);
        auto fit = [&] {
            const auto in = sum(keys, [&](i64 i, i128* t) { t[key(i)] += static_cast<i128>(mass(i)) * fixed(S[i], one); });
            std::vector<i64> even(static_cast<size_t>(keys), 0);
            for (i64 j = 0; j < keys; ++j) even[j] = count[j] > 0 ? fixed(static_cast<double>(in[j]) / (static_cast<double>(count[j]) * one), one) : 0;
            const auto t = sum(2 * genes + 3, [&](i64 i, i128* t) {
                const i128 m = static_cast<i128>(mass(i));
                const i64 j = key(i);
                const i128 s = m * fixed(S[i], one);
                const double e = flat[j] / (near[i] + own);
                t[2 * G[i]] += s;
                t[2 * G[i] + 1] += m * even[j];
                t[2 * genes] += s;
                t[2 * genes + 1] += m * fixed(S[i] * e, one);
                t[2 * genes + 2] += m * fixed(e, one);
            });
            // Log odds ratio of being met inside, against the gene's own hills; half a molecule stands on every side.
            const double u = 1.0 / (one * grain), few = 0.5;
            double middle = 0.0;
            for (i64 g = 0; g < genes; ++g) {
                const double c = static_cast<double>(of_gene[g]) / grain, i = static_cast<double>(t[2 * g]) * u, e = static_cast<double>(t[2 * g + 1]) * u;
                lean[g] = std::log((i + few) / (e + few)) - std::log((c - i + few) / (c - e + few));
                noise[g] = 1.0 / std::max(i, few) + 1.0 / std::max(c - i, few);
                middle += static_cast<double>(of_gene[g]) / all * lean[g];
            }
            for (i64 g = 0; g < genes; ++g) lean[g] = std::nearbyint((lean[g] - middle) * 1048576.0) / 1048576.0;
            const double tiny = 1.0 / one;
            const double a = static_cast<double>(t[2 * genes]) / one;
            const double b = static_cast<double>(t[2 * genes + 1]) / one;
            const double c = static_cast<double>(t[2 * genes + 2]) / one;
            r1 = std::log(std::max(a, tiny) / std::max(b, tiny));
            r0 = std::log(std::max(static_cast<double>(total) - a, tiny) / std::max(c - b, tiny));
            nu = std::min(std::max(b / std::max(c, tiny), tiny), 1.0 - tiny);
        };
        fit();
        std::vector<double> old(static_cast<size_t>(genes), 0.0), step_(static_cast<size_t>(genes), 0.0), mean(static_cast<size_t>(keys), 0.0);
        std::vector<i64> pull_of(static_cast<size_t>(genes), 0);
        for (;;) {
            std::copy(lean, lean + genes, old.begin());
            for (i64 g = 0; g < genes; ++g) pull_of[g] = fixed(lean[g], one);
            septum_mt::slices(crew, 0, n, [&](i64 a, i64 b) { for (i64 i = a; i < b; ++i) load[i] = Hl[i] >= 0 ? mass(i) * pull_of[G[i]] : 0; });
            const auto pull = sum(keys, [&](i64 i, i128* t) { t[key(i)] += static_cast<i128>(load[i]); });
            for (i64 j = 0; j < keys; ++j) mean[j] = count[j] > 0 ? static_cast<double>(pull[j]) / (static_cast<double>(count[j]) * one) : 0.0;
            const double odds = std::log(nu / (1.0 - nu)), step = r1 - r0, rise = std::exp(r1) - std::exp(r0);
            around(M, K, load, one * grain, px, h, w, L, tile, threads, [&](i64 i, double v) {
                if (Hl[i] < 0) return;
                const i64 j = key(i);
                S[i] = static_cast<float>(1.0 / (1.0 + std::exp(-(odds + window * (v - near[i] * mean[j ^ 1] + near[i] * step - flat[j] * rise)))));
            });
            fit();
            ++rounds;
            // Settled: the weights move by next to nothing beside their own size and their counting noise.
            double moved = 0.0, onward = 0.0;
            size = 0.0;
            for (i64 g = 0; g < genes; ++g) {
                const double c = static_cast<double>(of_gene[g]) / all, d = lean[g] - old[g];
                moved += c * d * d;
                onward += c * d * step_[g];
                size += c * (lean[g] * lean[g] + noise[g]);
                step_[g] = d;
            }
            if (moved <= tight * tight * size || rounds >= most) break;
            // Each half learns from the other, so the weights may swing for ever.  Where they turn back they go half the way.
            if (onward < 0.0) for (i64 g = 0; g < genes; ++g) lean[g] = std::nearbyint((old[g] + 0.5 * step_[g]) * 1048576.0) / 1048576.0;
        }
        // The genes truly differ by the spread beyond their counting noise; every gene keeps its own share of that.  The spread
        // is one more number to tell, so it has to be worth its price, half the logarithm of the number of genes.
        double spread = 0.0, gain = 0.0;
        i64 met = 0;
        for (i64 g = 0; g < genes; ++g) spread += static_cast<double>(of_gene[g]) / all * (lean[g] * lean[g] - noise[g]);
        for (i64 g = 0; g < genes && spread > 0.0; ++g) {
            if (of_gene[g] <= 0) continue;
            const double f = spread / noise[g];
            gain += 0.5 * (lean[g] * lean[g] / noise[g] * f / (1.0 + f) - std::log1p(f));
            ++met;
        }
        if (gain <= 0.5 * std::log(static_cast<double>(std::max<i64>(met, 1)))) spread = 0.0;
        size = 0.0;
        for (i64 g = 0; g < genes; ++g) {
            lean[g] = spread > 0.0 ? std::nearbyint(lean[g] * spread / (spread + noise[g]) * 1048576.0) / 1048576.0 : 0.0;
            size += static_cast<double>(of_gene[g]) / all * lean[g] * lean[g];
        }
        size = std::sqrt(size);
    }
    return py::make_tuple(lean_, rounds, r1 - r0, nu, size);
}

}  // namespace phases
