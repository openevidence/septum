// Exact binary min-cut via signed-imbalance push-relabel on exposed sites,
// parallel rate-bank evaluation, and certified integer feasible-circulation upper bounds.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

#include "team.hpp"

namespace dual {

namespace py = pybind11;
template <class T>
using Buf = py::array_t<T, py::array::c_style>;

using I = int32_t;
using L = int64_t;
using U = uint16_t;
constexpr U kNone = std::numeric_limits<U>::max();

struct Site {
    U edge[4];
    I e, d;
};

struct Totals {
    std::vector<I> cells;
    std::vector<std::array<double, 3>> cost;
};

// Compact exposed-only lattice graph: one vertex per visible site (zero empty margins).
struct Atlas {
    struct Spot {
        I id, north, south;
    };
    I size, w;
    std::vector<Spot> pix;

    Atlas(I n, I width, const bool* keep) : size(n), w(width) {
        const I m = static_cast<I>(std::count(keep, keep + n, true));
        pix.reserve(m);
        std::vector<I> frontier(w, -1);
        for (I i = 0; i < n; ++i) {
            if (!keep[i]) continue;
            const I at = static_cast<I>(pix.size());
            I& top = frontier[i % w];
            const I north = (i >= w && keep[i - w]) ? top : -1;
            if (north >= 0) pix[north].south = at;
            pix.push_back({i, north, -1});
            top = at;
        }
    }

    I next(I i, int d) const {
        if (d < 2) return d ? i - 1 : i + 1;
        return d == 2 ? pix[i].south : pix[i].north;
    }
};

struct Grid {
    const Atlas& atlas;
    I n, inf, b, two;
    std::vector<Site> s;
    std::vector<I> path;  // Reused for BFS frontier, live-prefix active ring, and component BFS.

    explicit Grid(const Atlas& graph, I beta)
        : atlas(graph),
          n(static_cast<I>(atlas.pix.size())),
          inf(n + 1),
          b(beta),
          two(2 * beta),
          s(n),
          path(n) {}

    I next(I i, int d) const { return atlas.next(i, d); }

    void prepare(I i, I j, int d) {
        auto& a = s[i];
        auto& q = s[j];
        I f = 0;
        if (a.e > 0 && q.e < 0) f = std::min({b, a.e, -q.e});
        else if (q.e > 0 && a.e < 0) f = -std::min({b, q.e, -a.e});
        a.edge[d] = static_cast<U>(b - f);
        q.edge[d ^ 1] = static_cast<U>(b + f);
        a.e -= f;
        q.e += f;
    }

    template <class Unary>
    void start(const bool* keep, Unary price) {
        for (I i = 0; i < n; ++i) {
            const auto& spot = atlas.pix[i];
            const I id = spot.id;
            Site& a = s[i];
            std::fill(a.edge, a.edge + 4, kNone);
            a.d = -1;
            const L value = price(id);
            if (value > std::numeric_limits<I>::max() - 4 * b ||
                value < -std::numeric_limits<I>::max() + 4 * b) {
                throw std::overflow_error("signed field overflow");
            }
            a.e = static_cast<I>(-value);
            if (id % atlas.w && keep[id - 1]) prepare(i, i - 1, 1);
            if (spot.north >= 0) prepare(i, spot.north, 3);
        }
    }

    void transpose() {
        for (auto& a : s) {
            a.e = -a.e;
            for (auto& v : a.edge) {
                if (v != kNone) v = static_cast<U>(two - v);
            }
        }
    }

    // Reverse BFS from negative-charge sinks; stores reachable positive-charge
    // sites in the already-consumed prefix path[0..p) (p <= j always, zero overwrite).
    I level() {
        I end = 0, p = 0;
        for (I i = 0; i < n; ++i) {
            auto& a = s[i];
            a.d = (a.e < 0) ? 0 : inf;
            if (a.d == 0) path[end++] = i;
        }
        for (I j = 0; j < end; ++j) {
            const I i = path[j];
            auto& a = s[i];
            if (a.e > 0) path[p++] = i;
            for (int d = 0; d < 4; ++d) {
                if (a.edge[d] >= two) continue;
                const I v = next(i, d);
                auto& q = s[v];
                if (q.d == inf) {
                    q.d = a.d + 1;
                    path[end++] = v;
                }
            }
        }
        return p;
    }

    void balance() {
        for (;;) {
            I head = 0, cnt = level();
            if (!cnt) return;
            L work = 0;
            while (cnt && work <= n) {
                const I i = path[head];
                head = (head + 1 < n) ? head + 1 : 0;
                --cnt;
                auto& a = s[i];
                while (a.e > 0 && a.d < inf) {
                    I low = inf;
                    for (int d = 0; d < 4; ++d) {
                        if (!a.edge[d] || a.edge[d] == kNone) continue;
                        const I v = next(i, d);
                        auto& q = s[v];
                        if (a.d == q.d + 1) {
                            const I f = std::min<I>(a.e, static_cast<I>(a.edge[d]));
                            a.e -= f;
                            a.edge[d] = static_cast<U>(a.edge[d] - f);
                            q.edge[d ^ 1] = static_cast<U>(q.edge[d ^ 1] + f);
                            if (q.e <= 0 && q.e + f > 0) {
                                const I last = (cnt < n - head) ? head + cnt : cnt - (n - head);
                                path[last] = v;
                                ++cnt;
                            }
                            q.e += f;
                            if (!a.e) break;
                        }
                        if (a.edge[d]) low = std::min(low, q.d);
                    }
                    if (a.e) {
                        a.d = (low >= inf) ? inf : low + 1;
                        ++work;
                    }
                }
            }
        }
    }

    void run() {
        L total = 0;
        for (const auto& a : s) total += a.e;
        if (total > 0) transpose();
        balance();
        if (total > 0) {
            transpose();
            if (level() != 0) throw std::logic_error("augmenting path after transpose");
        }
    }

    void components(Totals& out, const I* up, const I* dn, const I* no, bool save) {
        I color = 0;
        out.cost.push_back({0.0, 0.0, 0.0});
        for (I i = 0; i < n; ++i) {
            if (s[i].d == inf || s[i].d < 0) continue;
            ++color;
            I end = 1;
            path[0] = i;
            s[i].d = -color;
            L u = 0, v = 0, m = 0, o = 0;
            for (I j = 0; j < end; ++j) {
                const I p = path[j];
                const auto& a = s[p];
                const I id = atlas.pix[p].id;
                u += up[id];
                v += dn[id];
                m += no[id];
                for (int d = 0; d < 4; ++d) {
                    if (a.edge[d] == kNone) continue;
                    const I y = next(p, d);
                    auto& z = s[y];
                    if (z.d == inf) ++o;
                    else if (z.d >= 0) {
                        z.d = -color;
                        path[end++] = y;
                    }
                }
            }
            out.cost.push_back({static_cast<double>(std::min(u, v)), static_cast<double>(m), static_cast<double>(o)});
        }
        if (save) {
            out.cells.assign(atlas.size, 0);
            for (I i = 0; i < n; ++i) out.cells[atlas.pix[i].id] = (s[i].d == inf) ? 0 : -s[i].d;
        }
    }
};

inline void check_shape(const Buf<bool>& keep, I b) {
    if (keep.ndim() != 2 || keep.size() < 1 ||
        static_cast<L>(keep.size()) + 6 > std::numeric_limits<I>::max() ||
        b < 0 || b >= 32768) {
        throw std::invalid_argument("invalid grid shape or perimeter cost");
    }
}

inline void check_match(const Buf<I>& a, const Buf<bool>& keep) {
    if (a.ndim() != 2 || keep.shape(0) != a.shape(0) || keep.shape(1) != a.shape(1)) {
        throw std::invalid_argument("grid shape mismatch");
    }
}

inline py::array_t<bool> region_cut(Buf<I> unary, Buf<bool> keep, I b) {
    check_shape(keep, b);
    check_match(unary, keep);
    const I n = static_cast<I>(keep.size()), w = static_cast<I>(keep.shape(1));
    py::array_t<bool> mask({static_cast<py::ssize_t>(keep.shape(0)), static_cast<py::ssize_t>(keep.shape(1))});
    bool* x = mask.mutable_data();
    const I* y = unary.data();
    const bool* kp = keep.data();
    {
        py::gil_scoped_release go;
        std::fill(x, x + n, false);
        Atlas atlas(n, w, kp);
        if (!atlas.pix.empty()) {
            Grid g(atlas, b);
            g.start(kp, [&](I i) { return y[i]; });
            g.run();
            for (I i = 0; i < g.n; ++i) x[atlas.pix[i].id] = (g.s[i].d != g.inf);
        }
    }
    return mask;
}

inline py::list rate_spectrum(
    Buf<I> up, Buf<I> dn, Buf<I> no, Buf<bool> keep, I b,
    const std::vector<std::array<double, 2>>& rates, double scale, bool save, int nt
) {
    check_shape(keep, b);
    for (const auto& a : {up, dn, no}) check_match(a, keep);
    if (!std::isfinite(scale) || nt < 1) throw std::invalid_argument("invalid rate system");
    for (const auto& r : rates) {
        if (!std::isfinite(r[0] + r[1])) throw std::invalid_argument("invalid rates");
    }
    const I n = static_cast<I>(keep.size()), w = static_cast<I>(keep.shape(1));
    const L steps = static_cast<L>(rates.size());
    const I *u = up.data(), *d = dn.data(), *m = no.data();
    const bool* valid = keep.data();
    std::vector<Totals> answers(steps);
    {
        py::gil_scoped_release go;
        Atlas atlas(n, w, valid);
        septum_mt::dynamic_pool(nt, steps, [&](std::atomic<L>& next) {
            Grid g(atlas, b);
            for (L j; (j = next.fetch_add(1)) < steps;) {
                const auto [yes, nay] = rates[j];
                g.start(valid, [&](I i) {
                    const double cost = std::nearbyint((yes * (static_cast<double>(u[i]) + d[i]) + nay * m[i]) * scale);
                    if (!(std::abs(cost) <= std::numeric_limits<I>::max())) throw std::overflow_error("gain overflow");
                    return static_cast<I>(cost);
                });
                g.run();
                g.components(answers[j], u, d, m, save);
            }
        });
    }
    py::list result;
    for (const auto& a : answers) {
        py::array_t<double> tuple({static_cast<py::ssize_t>(a.cost.size()), static_cast<py::ssize_t>(3)});
        double* z = tuple.mutable_data();
        for (const auto& vals : a.cost) {
            for (double v : vals) *z++ = v;
        }
        py::array_t<I> piece({static_cast<py::ssize_t>(save ? keep.shape(0) : 0), static_cast<py::ssize_t>(keep.shape(1))});
        if (save) std::copy(a.cells.begin(), a.cells.end(), piece.mutable_data());
        result.append(py::make_tuple(tuple, piece));
    }
    return result;
}

// Certified feasible-circulation upper bound for each rate in the integer tournament.
inline py::array_t<double> rate_bound(
    Buf<I> up, Buf<I> dn, Buf<I> no, Buf<bool> keep, double perimeter,
    const std::vector<std::array<double, 2>>& rates, double need, I units_nats, I arc_cost, int threads
) {
    check_shape(keep, 0);
    for (const auto& a : {up, dn, no}) check_match(a, keep);
    if (threads < 1 || units_nats < 1 || arc_cost < 0 || arc_cost >= 32768 ||
        !std::isfinite(need) || need < 0.0 || !std::isfinite(perimeter) || perimeter < 0.0) {
        throw std::invalid_argument("invalid bound parameters");
    }
    const I n = static_cast<I>(keep.size()), w = static_cast<I>(keep.shape(1));
    const L steps = static_cast<L>(rates.size());
    const I *u = up.data(), *v = dn.data(), *m = no.data();
    const bool* valid = keep.data();
    py::array_t<double> result(static_cast<py::ssize_t>(steps));
    double* answer = result.mutable_data();
    std::fill(answer, answer + steps, std::numeric_limits<double>::infinity());
    const L limit = std::numeric_limits<I>::max();
    if (need >= limit || perimeter >= limit) return result;
    double peak_coeff = 0.0;
    for (const auto& ab : rates) {
        if (!std::isfinite(ab[0]) || !std::isfinite(ab[1]) || ab[0] < 0.0 || ab[1] > 0.0) {
            throw std::invalid_argument("invalid rate bank");
        }
        peak_coeff = std::max({peak_coeff, 2.0 * ab[0], -ab[1]});
    }
    if (peak_coeff >= limit) return result;
    L su = 0, sv = 0, peak = 0;
    for (I i = 0; i < n; ++i) {
        if (u[i] < 0 || v[i] < 0 || m[i] < 0) throw std::invalid_argument("negative vote count");
        su += u[i];
        sv += v[i];
        peak = std::max(peak, static_cast<L>(u[i]) + v[i] + m[i]);
    }
    const L units = std::max<L>(1, static_cast<L>(std::ceil(peak_coeff)));
    const L cost = static_cast<L>(std::ceil(perimeter));
    if (peak > limit / units || cost > limit / 2) return result;
    const L largest = units * std::max<L>(1, peak) + 2 * cost;
    if (largest >= limit || static_cast<L>(n) * peak >= (static_cast<L>(1) << std::numeric_limits<double>::digits)) {
        return result;
    }
    if (peak * units > (limit - 4 * arc_cost - 1) / units_nats) return result;
    const I scale = static_cast<I>(std::bit_floor(static_cast<uint32_t>(limit / largest)));
    const I price = static_cast<I>(std::floor(perimeter * scale));
    auto bits = [](L x) { return static_cast<int>(std::bit_width(static_cast<uint64_t>(x))); };
    const double err = std::ldexp(
        std::numeric_limits<double>::epsilon(),
        bits(n) + bits(largest + static_cast<L>(std::ceil(need))) + bits(static_cast<L>(n) + 8)
    );
    const I* small = (su <= sv) ? u : v;
    {
        py::gil_scoped_release go;
        septum_mt::dynamic_pool(threads, steps, [&](std::atomic<L>& cursor) {
            std::vector<I> south(w);
            for (L j; (j = cursor.fetch_add(1)) < steps;) {
                std::fill(south.begin(), south.end(), 0);
                const I A = static_cast<I>(std::ceil(2.0 * rates[j][0] * scale));
                const I B = static_cast<I>(std::ceil(rates[j][1] * scale));
                L sum = 0;
                for (I base = 0; base < n; base += w) {
                    I east = 0;
                    for (I x = 0; x < w; ++x) {
                        const I i = base + x;
                        if (!valid[i]) continue;
                        I e = A * small[i] + B * m[i] + east + south[x];
                        east = (x + 1 < w && valid[i + 1]) ? std::clamp(e, -price, price) : 0;
                        e -= east;
                        south[x] = (i < n - w && valid[i + w]) ? std::clamp(e, -price, price) : 0;
                        sum += std::max<I>(0, e - south[x]);
                    }
                }
                const auto upper = [](double x) { return std::nextafter(x, std::numeric_limits<double>::infinity()); };
                answer[j] = std::max(0.0, upper(upper(upper(static_cast<double>(sum)) / scale - need) + err));
            }
        });
    }
    return result;
}

}  // namespace dual
