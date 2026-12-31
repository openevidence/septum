#pragma once
// Parallel C++20 zero-GIL in-memory field assignment, histogramming, and scatter kernels.
// Every reduction uses exact integer arithmetic or fixed increasing-index order so results
// are 100% bit-identical across 1t == 8t == 16t == 30t == reference == stream.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>
#include "team.hpp"

namespace septum_assign {

namespace py = pybind11;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
using u8 = std::uint8_t;
template <class T>
using In = py::array_t<T, py::array::c_style>;

inline void atomic_max_f64(std::atomic<double>& target, double val) noexcept {
    double cur = target.load(std::memory_order_relaxed);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {}
}

// 1. Parallel gather for _Field.__init__ (X[order], Y[order], rank[gene[order]], optional nuc[order])
inline py::tuple gather_init(
    In<i32> order_in, In<float> X_in, In<float> Y_in,
    In<i32> gene_in, In<i32> rank_in, In<i32> nuc_in, int threads
) {
    const i64 n = static_cast<i64>(order_in.size());
    const i64 n_rank = static_cast<i64>(rank_in.size());
    const bool has_nuc = (nuc_in.size() == n && n > 0);
    if (X_in.size() != n || Y_in.size() != n || gene_in.size() != n ||
        (nuc_in.size() != 0 && nuc_in.size() != n)) {
        throw py::value_error("gather_init: mismatched array lengths");
    }
    py::array_t<float> xo_arr(n), yo_arr(n);
    py::array_t<i32> go_arr(n);
    py::array_t<i32> no_arr(has_nuc ? n : 0);
    const i32* ord = order_in.data();
    const float* X = X_in.data();
    const float* Y = Y_in.data();
    const i32* gene = gene_in.data();
    const i32* rank = rank_in.data();
    const i32* nuc = has_nuc ? nuc_in.data() : nullptr;
    float* xo = xo_arr.mutable_data();
    float* yo = yo_arr.mutable_data();
    i32* go = go_arr.mutable_data();
    i32* no = has_nuc ? no_arr.mutable_data() : nullptr;
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, n, [&](i64 lo, i64 hi) {
            for (i64 i = lo; i < hi; ++i) {
                const i32 idx = ord[i];
                xo[i] = X[idx];
                yo[i] = Y[idx];
                const i32 g = gene[idx];
                go[i] = (g >= 0 && g < n_rank) ? rank[g] : 0;
                if (has_nuc) no[i] = nuc[idx];
            }
        });
    }
    return py::make_tuple(xo_arr, yo_arr, go_arr, no_arr);
}

// 2. Parallel _homes: argmax hill per nucleus (smallest hill tie-break), bit-exact for weighted & unweighted
inline py::array_t<i32> homes_fast(
    In<i32> nuc_in, In<i32> hill_in, In<double> mass_in, i64 n_nuc, i64 n_hills, int threads
) {
    const i64 n = static_cast<i64>(nuc_in.size());
    const bool weighted = (mass_in.size() == n && n > 0);
    if (hill_in.size() != n || (mass_in.size() != 0 && mass_in.size() != n) || n_nuc < 0 || n_hills < 0) {
        throw py::value_error("homes_fast: invalid arguments");
    }
    py::array_t<i32> out_arr(n_nuc);
    i32* out = out_arr.mutable_data();
    if (n_nuc == 0) return out_arr;
    const i32* nuc = nuc_in.data();
    const i32* hill = hill_in.data();
    const double* mass = weighted ? mass_in.data() : nullptr;

    {
        py::gil_scoped_release nogil;
        const int nt = septum_mt::effective_threads(threads, std::max<i64>(n / 16384, 1));
        const int B = nt;
        const i64 u_width = (n_nuc + B - 1) / B;

        struct RecW { i32 u; i32 h; double w; };
        struct RecU { i32 u; i32 h; };

        if (!weighted) {
            std::vector<std::vector<std::vector<RecU>>> buckets(
                static_cast<size_t>(nt), std::vector<std::vector<RecU>>(static_cast<size_t>(B))
            );
            const i64 chunk = (n + nt - 1) / nt;
            septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
                for (i64 t = t_lo; t < t_hi; ++t) {
                    const i64 lo = t * chunk;
                    const i64 hi = std::min(n, lo + chunk);
                    auto& tb = buckets[static_cast<size_t>(t)];
                    for (i64 i = lo; i < hi; ++i) {
                        const i32 u = nuc[i];
                        if (u >= 0 && u < n_nuc) {
                            const size_t b = static_cast<size_t>(u / u_width);
                            tb[b].push_back({u, hill[i]});
                        }
                    }
                }
            });
            septum_mt::slices(B, 0, B, [&](i64 b_lo, i64 b_hi) {
                struct Entry { i32 h; i64 c; };
                for (i64 b = b_lo; b < b_hi; ++b) {
                    const i64 u0 = b * u_width;
                    const i64 u1 = std::min(n_nuc, u0 + u_width);
                    const size_t span = static_cast<size_t>(std::max<i64>(0, u1 - u0));
                    std::vector<std::vector<Entry>> per(span);
                    for (int t = 0; t < nt; ++t) {
                        for (const auto& r : buckets[static_cast<size_t>(t)][static_cast<size_t>(b)]) {
                            auto& vec = per[static_cast<size_t>(r.u - u0)];
                            bool found = false;
                            for (auto& e : vec) {
                                if (e.h == r.h) { ++e.c; found = true; break; }
                            }
                            if (!found) vec.push_back({r.h, 1});
                        }
                    }
                    for (size_t k = 0; k < span; ++k) {
                        i32 best_h = 0;
                        i64 best_c = -1;
                        for (const auto& e : per[k]) {
                            if (e.c > best_c || (e.c == best_c && e.h < best_h)) {
                                best_c = e.c;
                                best_h = e.h;
                            }
                        }
                        out[u0 + static_cast<i64>(k)] = best_h;
                    }
                }
            });
        } else {
            std::vector<std::vector<std::vector<RecW>>> buckets(
                static_cast<size_t>(nt), std::vector<std::vector<RecW>>(static_cast<size_t>(B))
            );
            const i64 chunk = (n + nt - 1) / nt;
            septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
                for (i64 t = t_lo; t < t_hi; ++t) {
                    const i64 lo = t * chunk;
                    const i64 hi = std::min(n, lo + chunk);
                    auto& tb = buckets[static_cast<size_t>(t)];
                    for (i64 i = lo; i < hi; ++i) {
                        const i32 u = nuc[i];
                        if (u >= 0 && u < n_nuc) {
                            const size_t b = static_cast<size_t>(u / u_width);
                            tb[b].push_back({u, hill[i], mass[i]});
                        }
                    }
                }
            });
            septum_mt::slices(B, 0, B, [&](i64 b_lo, i64 b_hi) {
                struct Entry { i32 h; double w; };
                for (i64 b = b_lo; b < b_hi; ++b) {
                    const i64 u0 = b * u_width;
                    const i64 u1 = std::min(n_nuc, u0 + u_width);
                    const size_t span = static_cast<size_t>(std::max<i64>(0, u1 - u0));
                    std::vector<std::vector<Entry>> per(span);
                    // Traverse t = 0..nt-1 in strict increasing molecule index order -> exact np.bincount sum order!
                    for (int t = 0; t < nt; ++t) {
                        for (const auto& r : buckets[static_cast<size_t>(t)][static_cast<size_t>(b)]) {
                            auto& vec = per[static_cast<size_t>(r.u - u0)];
                            bool found = false;
                            for (auto& e : vec) {
                                if (e.h == r.h) { e.w += r.w; found = true; break; }
                            }
                            if (!found) vec.push_back({r.h, r.w});
                        }
                    }
                    for (size_t k = 0; k < span; ++k) {
                        i32 best_h = 0;
                        double best_w = -1.0;
                        for (const auto& e : per[k]) {
                            if (e.w > best_w || (e.w == best_w && e.h < best_h)) {
                                best_w = e.w;
                                best_h = e.h;
                            }
                        }
                        out[u0 + static_cast<i64>(k)] = best_h;
                    }
                }
            });
        }
    }
    return out_arr;
}

// 3. Parallel fused tall = max(level by hill), optional held = count(by hill), and share[i] (quantized 2^-20)
inline py::tuple tall_held_share(
    In<i32> hill_in, In<float> level_in, In<double> low_in, i64 nh, bool need_held, int threads
) {
    const i64 n = static_cast<i64>(hill_in.size());
    if (level_in.size() != n || low_in.size() != nh || nh < 0) {
        throw py::value_error("tall_held_share: invalid shapes");
    }
    py::array_t<double> tall_arr(nh);
    py::array_t<double> held_arr(need_held ? nh : 0);
    py::array_t<float> share_arr(n);
    double* tall = tall_arr.mutable_data();
    double* held = need_held ? held_arr.mutable_data() : nullptr;
    float* share = share_arr.mutable_data();
    const i32* hill = hill_in.data();
    const float* level = level_in.data();
    const double* low = low_in.data();

    {
        py::gil_scoped_release nogil;
        std::fill(tall, tall + nh, 0.0);
        if (need_held) std::fill(held, held + nh, 0.0);
        const int nt = septum_mt::effective_threads(threads, std::max<i64>(n / 16384, 1));
        if (nh > 0 && static_cast<i64>(nt) * nh <= 4000000LL) {
            std::vector<std::vector<double>> loc_t(static_cast<size_t>(nt), std::vector<double>(static_cast<size_t>(nh), 0.0));
            std::vector<std::vector<i64>> loc_h(need_held ? static_cast<size_t>(nt) : 0, std::vector<i64>(need_held ? static_cast<size_t>(nh) : 0, 0));
            const i64 chunk = (n + nt - 1) / nt;
            septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
                for (i64 t = t_lo; t < t_hi; ++t) {
                    const i64 lo = t * chunk;
                    const i64 hi = std::min(n, lo + chunk);
                    double* lt = loc_t[static_cast<size_t>(t)].data();
                    i64* lh = need_held ? loc_h[static_cast<size_t>(t)].data() : nullptr;
                    for (i64 i = lo; i < hi; ++i) {
                        const i32 h = hill[i];
                        const double lv = static_cast<double>(level[i]);
                        if (lv > lt[h]) lt[h] = lv;
                        if (need_held) ++lh[h];
                        if (lv > 0.0) {
                            const double raw = std::max(1.0 - low[h] / std::max(lv, 1e-30), 0.0);
                            share[i] = static_cast<float>(std::nearbyint(raw * 1048576.0) / 1048576.0);
                        } else {
                            share[i] = 0.0f;
                        }
                    }
                }
            });
            for (int t = 0; t < nt; ++t) {
                const double* lt = loc_t[static_cast<size_t>(t)].data();
                for (i64 h = 0; h < nh; ++h) {
                    if (lt[h] > tall[h]) tall[h] = lt[h];
                }
            }
            if (need_held) {
                for (i64 h = 0; h < nh; ++h) {
                    i64 s = 0;
                    for (int t = 0; t < nt; ++t) s += loc_h[static_cast<size_t>(t)][static_cast<size_t>(h)];
                    held[h] = static_cast<double>(s);
                }
            }
        } else {
            std::vector<std::atomic<double>> at_t(static_cast<size_t>(nh));
            std::vector<std::atomic<i64>> at_h(need_held ? static_cast<size_t>(nh) : 0);
            for (i64 h = 0; h < nh; ++h) {
                at_t[static_cast<size_t>(h)].store(0.0, std::memory_order_relaxed);
                if (need_held) at_h[static_cast<size_t>(h)].store(0, std::memory_order_relaxed);
            }
            septum_mt::slices(nt, 0, n, [&](i64 lo, i64 hi) {
                for (i64 i = lo; i < hi; ++i) {
                    const i32 h = hill[i];
                    const double lv = static_cast<double>(level[i]);
                    atomic_max_f64(at_t[static_cast<size_t>(h)], lv);
                    if (need_held) at_h[static_cast<size_t>(h)].fetch_add(1, std::memory_order_relaxed);
                    if (lv > 0.0) {
                        const double raw = std::max(1.0 - low[h] / std::max(lv, 1e-30), 0.0);
                        share[i] = static_cast<float>(std::nearbyint(raw * 1048576.0) / 1048576.0);
                    } else {
                        share[i] = 0.0f;
                    }
                }
            });
            for (i64 h = 0; h < nh; ++h) {
                tall[h] = at_t[static_cast<size_t>(h)].load(std::memory_order_relaxed);
                if (need_held) held[h] = static_cast<double>(at_h[static_cast<size_t>(h)].load(std::memory_order_relaxed));
            }
        }
    }
    return py::make_tuple(tall_arr, held_arr, share_arr);
}

// 3b. Where the middle of every owner's molecules lies along the depth, read owner by owner: the middle of the shortest stretch that
// holds one in `shortest` of them (between the first and the last of equals), or with 0 their median.  With it come the lengths
// of these stretches where an owner holds at least `least`, or how far every molecule lies from its median; and the median of all.
inline py::tuple owner_depths(In<i32> owner_in, In<bool> on_in, In<double> z_in, i64 owners, i64 shortest, i64 least, int threads) {
    const i64 n = static_cast<i64>(owner_in.size());
    if (on_in.size() != n || z_in.size() != n || owners < 0 || shortest < 0 || shortest == 1) throw py::value_error("owner_depths: invalid shapes");
    const i32* owner = owner_in.data();
    const bool* on = on_in.data();
    const double* z = z_in.data();
    std::vector<i64> start(static_cast<size_t>(owners) + 1, 0);
    for (i64 i = 0; i < n; ++i) {
        if (!on[i]) continue;
        if (owner[i] < 0 || owner[i] >= owners) throw py::value_error("owner_depths: owner out of range");
        ++start[static_cast<size_t>(owner[i]) + 1];
    }
    for (size_t q = 0; q < static_cast<size_t>(owners); ++q) start[q + 1] += start[q];
    const i64 held = start.back();
    std::vector<double> v(static_cast<size_t>(held));
    std::vector<double> length(shortest ? static_cast<size_t>(owners) : 0, -1.0);
    py::array_t<double> middle(static_cast<py::ssize_t>(owners)), rest;
    double* mid = middle.mutable_data();
    double whole = 0.0;
    const auto median = [](const double* a, i64 m) { return 0.5 * (a[(m - 1) / 2] + a[m / 2]); };
    {
        py::gil_scoped_release nogil;
        {
            std::vector<i64> next(start.begin(), start.end() - 1);
            for (i64 i = 0; i < n; ++i) if (on[i]) v[static_cast<size_t>(next[static_cast<size_t>(owner[i])]++)] = z[i];
        }
        septum_mt::slices(threads, 0, owners, [&](i64 lo, i64 hi) {
            for (i64 q = lo; q < hi; ++q) {
                double* a = v.data() + start[static_cast<size_t>(q)];
                const i64 m = start[static_cast<size_t>(q) + 1] - start[static_cast<size_t>(q)];
                mid[q] = 0.0;
                if (m == 0) continue;
                std::sort(a, a + m);
                if (!shortest || m == 1) { mid[q] = median(a, m); continue; }
                const i64 k = std::max<i64>(1, m / shortest);
                double least_ = a[k] - a[0];
                for (i64 i = 1; i + k < m; ++i) least_ = std::min(least_, a[i + k] - a[i]);
                const double bar = least_ + 1e-12 * (a[m - 1] - a[0]);
                i64 first = 0, last = m - k - 1;
                while (a[first + k] - a[first] > bar) ++first;
                while (a[last + k] - a[last] > bar) --last;
                mid[q] = 0.5 * (0.5 * (a[first] + a[first + k]) + 0.5 * (a[last] + a[last + k]));
                if (m >= least) length[static_cast<size_t>(q)] = least_;
            }
        });
        if (!shortest && held) {
            for (i64 q = 0; q < owners; ++q) for (i64 i = start[static_cast<size_t>(q)]; i < start[static_cast<size_t>(q) + 1]; ++i) v[static_cast<size_t>(i)] -= mid[q];
        } else {
            v = {};
            length.erase(std::remove_if(length.begin(), length.end(), [](double u) { return u < 0.0; }), length.end());
        }
        if (!shortest && held) {
            std::vector<double> all;
            all.reserve(static_cast<size_t>(held));
            for (i64 i = 0; i < n; ++i) if (on[i]) all.push_back(z[i]);
            const auto upper = all.begin() + held / 2;
            std::nth_element(all.begin(), upper, all.end());
            whole = held % 2 ? *upper : 0.5 * (*std::max_element(all.begin(), upper) + *upper);
        }
    }
    const std::vector<double>& told = shortest ? length : v;
    rest = py::array_t<double>(static_cast<py::ssize_t>(told.size()));
    double* r = rest.mutable_data();
    for (size_t i = 0; i < told.size(); ++i) r[i] = std::abs(told[i]);
    return py::make_tuple(middle, rest, whole);
}

// 4a. Parallel _around: who is live, how far the nearest nucleus and the next one are, and how many molecules there are at every distance
inline py::tuple around_fast(
    In<i32> hill_in, In<bool> alive_in, In<i32> nuc_in,
    In<float> d2_in, In<i32> who_in, In<float> d2_next_in, In<i32> after_in,
    double step, int far_lim, int threads
) {
    const i64 n = static_cast<i64>(hill_in.size());
    if (nuc_in.size() != n || d2_in.size() != n || who_in.size() != n || d2_next_in.size() != n || after_in.size() != n || far_lim < 0) {
        throw py::value_error("around_fast: mismatched array lengths");
    }
    const size_t nb = static_cast<size_t>(far_lim) + 1;
    py::array_t<bool> live_arr(n);
    py::array_t<float> far_arr(n), far2_arr(n);
    py::array_t<double> m_arr(static_cast<py::ssize_t>(nb));
    bool* live_out = live_arr.mutable_data();
    float* far_out = far_arr.mutable_data();
    float* far2_out = far2_arr.mutable_data();
    double* m_out = m_arr.mutable_data();
    const i32* hill = hill_in.data();
    const bool* alive = alive_in.data();
    const i32* nuc = nuc_in.data();
    const float* d2 = d2_in.data();
    const i32* who = who_in.data();
    const float* d2n = d2_next_in.data();
    const i32* after = after_in.data();
    const float step_f = static_cast<float>(step);
    const float far_f = static_cast<float>(far_lim);
    {
        py::gil_scoped_release nogil;
        const int nt = septum_mt::effective_threads(threads, std::max<i64>(n / 16384, 1));
        const i64 chunk = (n + nt - 1) / nt;
        std::vector<std::vector<i64>> seen(static_cast<size_t>(nt), std::vector<i64>(nb, 0));
        septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
            for (i64 t = t_lo; t < t_hi; ++t) {
                auto& m = seen[static_cast<size_t>(t)];
                for (i64 i = t * chunk, end = std::min(n, i + chunk); i < end; ++i) {
                    const bool lv = alive[hill[i]] && who[i] >= 0;
                    live_out[i] = lv;
                    far_out[i] = far2_out[i] = -1.0f;
                    if (!lv || nuc[i] >= 0) continue;
                    far_out[i] = std::min(std::sqrt(d2[i]) / step_f, far_f);
                    if (after[i] >= 0) far2_out[i] = std::min(std::sqrt(d2n[i]) / step_f, far_f);
                    ++m[static_cast<size_t>(far_out[i])];
                }
            }
        });
        for (size_t b = 0; b < nb; ++b) {
            i64 sum = 0;
            for (const auto& m : seen) sum += m[b];
            m_out[b] = static_cast<double>(sum);
        }
    }
    return py::make_tuple(live_arr, far_arr, far2_arr, m_arr);
}

// 4b. Parallel _learned, unweighted: what the hills say at every distance, in whole counts and in shares of 2^-20, hence exact
inline py::tuple learned_fast(
    In<i32> hill_in, In<i32> home_in, In<bool> given_in, In<float> share_in, In<bool> inside_in, In<bool> live_in, In<float> far_in,
    In<i32> who_in, In<float> d2_next_in, In<i32> after_in, double step, int far_lim, int threads
) {
    const i64 n = static_cast<i64>(hill_in.size());
    if (share_in.size() != n || inside_in.size() != n || live_in.size() != n || far_in.size() != n || who_in.size() != n ||
        d2_next_in.size() != n || after_in.size() != n || far_lim < 0) {
        throw py::value_error("learned_fast: mismatched array lengths");
    }
    enum : size_t { SAME, HITS, MISTAKEN, OTHER, AGAINST, KINDS };
    const size_t nb = static_cast<size_t>(far_lim) + 1;
    const i32* hill = hill_in.data();
    const i32* home = home_in.data();
    const bool* given = given_in.data();
    const float* share = share_in.data();
    const bool* inside = inside_in.data();
    const bool* live = live_in.data();
    const float* far = far_in.data();
    const i32* who = who_in.data();
    const float* d2n = d2_next_in.data();
    const i32* after = after_in.data();
    const float step_f = static_cast<float>(step);
    const float far_f = static_cast<float>(far_lim);
    py::array_t<double> out[KINDS];
    double* to[KINDS];
    for (size_t k = 0; k < KINDS; ++k) { out[k] = py::array_t<double>(static_cast<py::ssize_t>(nb)); to[k] = out[k].mutable_data(); }
    i64 held = 0, own = 0;
    {
        py::gil_scoped_release nogil;
        struct Part { std::vector<i64> sum; i64 held = 0, own = 0; };
        const int nt = septum_mt::effective_threads(threads, std::max<i64>(n / 16384, 1));
        const i64 chunk = (n + nt - 1) / nt;
        std::vector<Part> parts(static_cast<size_t>(nt));
        for (auto& p : parts) p.sum.assign(KINDS * nb, 0);
        septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
            for (i64 t = t_lo; t < t_hi; ++t) {
                Part& p = parts[static_cast<size_t>(t)];
                const auto add = [&](size_t kind, float at, i64 units) { p.sum[kind * nb + static_cast<size_t>(at)] += units; };
                for (i64 i = t * chunk, end = std::min(n, i + chunk); i < end; ++i) {
                    const i32 h = hill[i];
                    if (live[i]) {
                        const bool on_home = h == home[who[i]];
                        const i64 units = std::llround(static_cast<double>(share[i]) * 1048576.0);
                        if (inside[i]) {
                            ++p.held;
                            if (on_home) p.own += units;
                        } else if (on_home) {
                            add(HITS, far[i], 1);
                            add(SAME, far[i], units);
                        } else {
                            add(OTHER, far[i], units);
                            if (given[h]) add(AGAINST, far[i], 1);
                        }
                    }
                    if (after[i] >= 0 && h == home[after[i]]) add(MISTAKEN, std::min(std::sqrt(d2n[i]) / step_f, far_f), 1);
                }
            }
        });
        for (const Part& p : parts) { held += p.held; own += p.own; }
        for (size_t k = 0; k < KINDS; ++k) {
            const double unit = k == SAME || k == OTHER ? 1048576.0 : 1.0;
            for (size_t b = 0; b < nb; ++b) {
                i64 sum = 0;
                for (const Part& p : parts) sum += p.sum[k * nb + b];
                to[k][b] = static_cast<double>(sum) / unit;
            }
        }
    }
    return py::make_tuple(static_cast<double>(held), static_cast<double>(own) / 1048576.0, out[SAME], out[HITS], out[MISTAKEN], out[OTHER], out[AGAINST]);
}

// 5. Parallel _unexplained
inline py::array_t<double> unexplained_fast(
    In<i32> hill_in, In<i32> home_in, In<float> d2_in, In<i32> who_in,
    In<float> d2_next_in, In<i32> after_in, In<double> lut_in, double step, int far_lim, int threads
) {
    const i64 n = static_cast<i64>(hill_in.size());
    py::array_t<double> out_arr(n);
    double* out = out_arr.mutable_data();
    const i32* hill = hill_in.data();
    const i32* home = home_in.data();
    const float* d2 = d2_in.data();
    const i32* who = who_in.data();
    const float* d2n = d2_next_in.data();
    const i32* after = after_in.data();
    const double* lut = lut_in.data();
    const float step_f = static_cast<float>(step);
    const float far_f = static_cast<float>(far_lim);
    const int lut_end = far_lim + 1;
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, n, [&](i64 lo, i64 hi) {
            for (i64 i = lo; i < hi; ++i) {
                const i32 w = who[i];
                const bool mine = (w >= 0) && (hill[i] == home[w]);
                const i32 other = mine ? after[i] : w;
                if (other >= 0) {
                    const float dd = std::sqrt(mine ? d2n[i] : d2[i]) / step_f;
                    const int idx = static_cast<int>(static_cast<i16>(std::min(dd, far_f)));
                    out[i] = lut[idx];
                } else {
                    out[i] = lut[lut_end];
                }
            }
        });
    }
    return out_arr;
}

// 6. Parallel _deal SF prep (far, low, mark, on_hill)
inline py::tuple sf_prep_fast(
    In<i64> at_in, In<i64> peak_in, In<i32> hill_in, In<bool> alive_in,
    In<float> lvl_in, In<float> sh_in, In<double> tall_in,
    i64 hw, i64 w_px, double fine, int far_lim, double grain, int threads
) {
    const i64 n = static_cast<i64>(hill_in.size());
    py::array_t<i16> far_arr(n);
    py::array_t<i32> low_arr(n), on_hill_arr(n);
    py::array_t<u8> mark_arr(n);
    i16* far_out = far_arr.mutable_data();
    i32* low_out = low_arr.mutable_data();
    u8* mark_out = mark_arr.mutable_data();
    i32* on_out = on_hill_arr.mutable_data();
    const i64* at = at_in.data();
    const i64* peak = peak_in.data();
    const i32* hill = hill_in.data();
    const bool* alive = alive_in.data();
    const float* lvl = lvl_in.data();
    const float* sh = sh_in.data();
    const double* tall = tall_in.data();
    const double xy_step = 8.0 / fine;
    const double far_d = static_cast<double>(far_lim);
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, n, [&](i64 lo, i64 hi) {
            for (i64 i = lo; i < hi; ++i) {
                const i32 h = hill[i];
                const i64 a = at[i];
                const i64 b = peak[h];
                const i64 dr = (a % hw) / w_px - (b % hw) / w_px;
                const i64 dc = (a % w_px) - (b % w_px);
                const i64 dl = (a / hw) - (b / hw);
                const bool al = alive[h];
                if (al) {
                    const double dx = static_cast<double>(dr) * xy_step;
                    const double dy = static_cast<double>(dc) * xy_step;
                    const double dz = static_cast<double>(dl) * 8.0;
                    const double d_bin = std::sqrt(dx * dx + dy * dy + dz * dz);
                    far_out[i] = static_cast<i16>(std::min(d_bin, far_d));
                    on_out[i] = h;
                } else {
                    far_out[i] = -1;
                    on_out[i] = -1;
                }
                const double lv = static_cast<double>(lvl[i]);
                const double tl = tall[h];
                const double s = static_cast<double>(sh[i]);
                low_out[i] = static_cast<i32>(std::nearbyint((1.0 - lv / tl) * (1.0 - s) * grain));
                mark_out[i] = static_cast<u8>(4 * (2.0 * lv > tl ? 1 : 0) + 2 * (dr > 0 ? 1 : 0) + (dc > 0 ? 1 : 0));
            }
        });
    }
    return py::make_tuple(far_arr, low_arr, mark_arr, on_hill_arr);
}

// 7. Parallel _deal SF final scatter (order is a bijection on 0..n-1 -> 100% race-free!)
inline void sf_scatter_fast(
    In<i32> order_in, In<bool> alive_in, In<i32> hill_in, In<i32> low_in, In<i16> far_in,
    In<float> sh_in, In<double> own_in, In<double> chance_in, In<i64> number_in,
    py::array_t<i64, py::array::c_style> cell_sub_in, py::array_t<double, py::array::c_style> post_sub_in, int threads
) {
    const i64 n = static_cast<i64>(order_in.size());
    const i32* ord = order_in.data();
    const bool* alive = alive_in.data();
    const i32* hill = hill_in.data();
    const i32* low = low_in.data();
    const i16* far = far_in.data();
    const float* sh = sh_in.data();
    const double* own = own_in.data();
    const double* chance = chance_in.data();
    const i64* number = number_in.data();
    i64* cell_sub = cell_sub_in.mutable_data();
    double* post_sub = post_sub_in.mutable_data();
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, n, [&](i64 lo, i64 hi) {
            for (i64 c = lo; c < hi; ++c) {
                const i32 h = hill[c];
                if (!alive[h]) continue;
                const double mine = own[low[c]];
                if (!(mine >= 0.0)) continue;
                const i32 dst = ord[c];
                if (cell_sub[dst] != 0) continue;
                const i16 fb = far[c] > 0 ? far[c] : 0;
                const double p_raw = 0.5 * (chance[fb] + static_cast<double>(sh[c])) * mine;
                post_sub[dst] = std::clamp(p_raw, 1e-6, 1.0);
                cell_sub[dst] = number[h];
            }
        });
    }
}

// 8. Parallel _deal Prior final scatter (order is a bijection on 0..n-1 -> 100% race-free!)
inline void prior_scatter_fast(
    In<i32> order_in, In<bool> live_in, In<float> far_in, In<float> far2_in,
    In<i32> who_in, In<i32> home_in, In<i64> names_in, In<double> sure_in,
    In<double> told_in, double reach, i64 n_given,
    py::array_t<i64, py::array::c_style> cell_sub_in, py::array_t<double, py::array::c_style> post_sub_in, int threads
) {
    const i64 n = static_cast<i64>(order_in.size());
    const i32* ord = order_in.data();
    const bool* live = live_in.data();
    const float* far = far_in.data();
    const float* far2 = far2_in.data();
    const i32* who = who_in.data();
    const i32* home = home_in.data();
    const i64* names = names_in.data();
    const double* sure = sure_in.data();
    const double* told = told_in.data();
    i64* cell_sub = cell_sub_in.mutable_data();
    double* post_sub = post_sub_in.mutable_data();
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, n, [&](i64 lo, i64 hi) {
            for (i64 c = lo; c < hi; ++c) {
                if (!live[c]) continue;
                const float fv = far[c];
                if (!(static_cast<double>(fv) < reach)) continue;
                const i32 dst = ord[c];
                if (cell_sub[dst] != 0) continue;
                double p = 1.0;
                if (fv >= 0.0f) {
                    const double pv = told[static_cast<i64>(fv)];
                    const float f2v = far2[c];
                    const double qv = (f2v >= 0.0f) ? told[static_cast<i64>(f2v)] : 0.0;
                    const double both = 1.0 - pv * qv;
                    p = (both > 0.0) ? (pv * (1.0 - qv) / std::max(both, 1e-300)) : 0.5;
                }
                const i32 w = who[c] >= 0 ? who[c] : 0;
                const double mul = (w >= n_given) ? sure[home[w]] : 1.0;
                post_sub[dst] = p * mul;
                cell_sub[dst] = names[w];
            }
        });
    }
}


// 9. Parallel scale + float32 cast + collinearity check for _Field.__init__
inline py::tuple scale_and_f32(In<double> X64_in, In<double> Y64_in, double scale, int threads) {
    const i64 n = static_cast<i64>(X64_in.size());
    if (Y64_in.size() != n) throw py::value_error("scale_and_f32: length mismatch");
    py::array_t<float> xf_arr(n), yf_arr(n);
    const double* x64 = X64_in.data();
    const double* y64 = Y64_in.data();
    float* xf = xf_arr.mutable_data();
    float* yf = yf_arr.mutable_data();
    double lx = 0.0, ly = 0.0;
    bool collinear = true;
    if (n > 0) {
        py::gil_scoped_release nogil;
        const int nt = septum_mt::effective_threads(threads, std::max<i64>(n / 16384, 1));
        const i64 chunk = (n + nt - 1) / nt;
        std::vector<double> sx(static_cast<size_t>(nt), 0.0), sy(static_cast<size_t>(nt), 0.0);
        std::vector<float> mx(static_cast<size_t>(nt), 0.0f), my(static_cast<size_t>(nt), 0.0f);
        septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
            for (i64 t = t_lo; t < t_hi; ++t) {
                const i64 lo = t * chunk, hi = std::min(n, lo + chunk);
                double sumx = 0.0, sumy = 0.0;
                float maxx = (lo < hi) ? static_cast<float>(x64[lo] / scale) : 0.0f;
                float maxy = (lo < hi) ? static_cast<float>(y64[lo] / scale) : 0.0f;
                for (i64 i = lo; i < hi; ++i) {
                    const double vx = x64[i] / scale;
                    const double vy = y64[i] / scale;
                    sumx += vx; sumy += vy;
                    const float fx = static_cast<float>(vx);
                    const float fy = static_cast<float>(vy);
                    xf[i] = fx; yf[i] = fy;
                    if (fx > maxx) maxx = fx;
                    if (fy > maxy) maxy = fy;
                }
                sx[static_cast<size_t>(t)] = sumx; sy[static_cast<size_t>(t)] = sumy;
                mx[static_cast<size_t>(t)] = maxx; my[static_cast<size_t>(t)] = maxy;
            }
        });
        double totx = 0.0, toty = 0.0;
        float glx = mx[0], gly = my[0];
        for (int t = 0; t < nt; ++t) {
            totx += sx[static_cast<size_t>(t)]; toty += sy[static_cast<size_t>(t)];
            if (mx[static_cast<size_t>(t)] > glx) glx = mx[static_cast<size_t>(t)];
            if (my[static_cast<size_t>(t)] > gly) gly = my[static_cast<size_t>(t)];
        }
        lx = static_cast<double>(glx); ly = static_cast<double>(gly);
        const double meanx = totx / static_cast<double>(n);
        const double meany = toty / static_cast<double>(n);
        std::vector<double> vxx(static_cast<size_t>(nt), 0.0), vyy(static_cast<size_t>(nt), 0.0), vxy(static_cast<size_t>(nt), 0.0);
        septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
            for (i64 t = t_lo; t < t_hi; ++t) {
                const i64 lo = t * chunk, hi = std::min(n, lo + chunk);
                double xx = 0.0, yy = 0.0, xy = 0.0;
                for (i64 i = lo; i < hi; ++i) {
                    const double dx = x64[i] / scale - meanx;
                    const double dy = y64[i] / scale - meany;
                    xx += dx * dx; yy += dy * dy; xy += dx * dy;
                }
                vxx[static_cast<size_t>(t)] = xx; vyy[static_cast<size_t>(t)] = yy; vxy[static_cast<size_t>(t)] = xy;
            }
        });
        double sxx = 0.0, syy = 0.0, sxy = 0.0;
        for (int t = 0; t < nt; ++t) {
            sxx += vxx[static_cast<size_t>(t)]; syy += vyy[static_cast<size_t>(t)]; sxy += vxy[static_cast<size_t>(t)];
        }
        const double th = 0.5 * std::atan2(2.0 * sxy, sxx - syy);
        const double c_th = std::cos(th), s_th = std::sin(th);
        const double p2 = c_th * c_th * sxx + 2.0 * c_th * s_th * sxy + s_th * s_th * syy;
        const double q2 = s_th * s_th * sxx - 2.0 * c_th * s_th * sxy + c_th * c_th * syy;
        const double dn = static_cast<double>(n);
        collinear = (p2 <= 0.0 || std::max(q2, 0.0) * (dn * dn) <= p2);
    }
    return py::make_tuple(xf_arr, yf_arr, lx, ly, collinear);
}

} // namespace septum_assign

