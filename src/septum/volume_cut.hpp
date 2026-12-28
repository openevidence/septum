// Native 3D (z, r, c) sparse volumetric tissue cut and active-plane sampler.
// For L == 1 (z == 1) this has zero z-edges and reduces identically to 2D.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <vector>
#include "frontier_3d.hpp"
#include "ground.hpp"
#include "team.hpp"

namespace volcut {
namespace py = pybind11;
using I = int32_t;
using L = int64_t;
using U = uint16_t;
using u8 = uint8_t;
using Wide = __int128_t;
template <class T> using Buf = py::array_t<T, py::array::c_style>;

constexpr U kNone = std::numeric_limits<U>::max();

inline L ceildiv(L n, L d) noexcept { return 1 + (n - 1) / d; }

inline py::object energy_integer(Wide a) {
    if (a < 0) throw std::logic_error("invalid cut");
    const auto low = static_cast<uint64_t>(a);
    const auto high = static_cast<uint64_t>(a >> 64);
    if (!high) return py::int_(low);
    return py::int_(high).attr("__lshift__")(64).attr("__add__")(low);
}

struct Site {
    U edge[6];
    I e, d;
};

struct Totals {
    std::vector<I> cells;
    std::vector<std::array<double, 3>> cost;
};

struct Tape {
    L h, w, z;
    double top = 0.0, contrast = 0.0;
    std::vector<L> key, up, dn, no;
    // The sums of every tile that holds molecules: votes for tops, for passes and split ones, the two sums of contrast,
    // and the two of power (see vote_packets.hpp).
    std::vector<L> tile;
    std::vector<std::array<double, 7>> sums;
    L tiles_x = 0;
    L gross = 0;

    Tape(L planes, L rows, L cols) : h(rows), w(cols), z(planes) {
        if (h < 1 || w < 1 || z < 1 || h > std::numeric_limits<L>::max() / w / z)
            throw std::invalid_argument("bad lattice");
    }
    I size() const noexcept { return static_cast<I>(key.size()); }
    void reserve(size_t n) {
        if (n > static_cast<size_t>(std::numeric_limits<I>::max() - 6))
            throw std::overflow_error("too many sites");
        key.reserve(n);
        up.reserve(n);
        dn.reserve(n);
        no.reserve(n);
    }
    void append(L code, L a, L d, L m) {
        if (code < 0 || code >= z * h * w || (!key.empty() && key.back() >= code) || std::min({a, d, m}) < 0)
            throw std::invalid_argument("invalid raster witness");
        if (key.size() >= static_cast<size_t>(std::numeric_limits<I>::max() - 6))
            throw std::overflow_error("too many sites");
        for (L v : {a, d, m}) {
            if (v > std::numeric_limits<L>::max() - gross) throw std::overflow_error("too many votes");
            gross += v;
        }
        key.push_back(code);
        up.push_back(a);
        dn.push_back(d);
        no.push_back(m);
    }
    std::array<L, 3> ledger() const {
        auto sum = [](const std::vector<L>& v) { return std::accumulate(v.begin(), v.end(), L(0)); };
        return {sum(up), sum(dn), sum(no)};
    }
};

using Surface = std::shared_ptr<Tape>;
using Rate = std::array<double, 2>;
using VecP = std::vector<Rate>;

struct Atlas {
    struct Spot { std::array<I, 6> link{-1, -1, -1, -1, -1, -1}; };
    I size;
    std::vector<Spot> pix;
    explicit Atlas(const Tape& plate) : size(plate.size()), pix(static_cast<size_t>(size)) {
        const L stride[3] = {1, plate.w, plate.w * plate.h};
        const L extent[3] = {plate.w, plate.h, plate.z};
        const auto& key = plate.key;
        for (int d = 0; d < 3; ++d) {
            if (extent[d] <= 1) continue;
            I j = 0;
            for (I i = 0; i < size; ++i) {
                if (!((key[i] / stride[d]) % extent[d])) continue;
                const L k = key[i] - stride[d];
                while (j < i && key[j] < k) ++j;
                if (j < i && key[j] == k) {
                    pix[i].link[2 * d + 1] = j;
                    pix[j].link[2 * d] = i;
                }
            }
        }
    }
    inline I next(I i, int d) const noexcept { return pix[i].link[d]; }
};

struct Grid {
    const Atlas& atlas;
    I n, inf, b, two;
    std::vector<Site> s;
    std::vector<I> path, active;

    Grid(const Atlas& graph, I beta)
        : atlas(graph), n(static_cast<I>(atlas.pix.size())), inf(n + 1), b(beta), two(0),
          s(static_cast<size_t>(n)), path(static_cast<size_t>(n)), active(static_cast<size_t>(n)) {
        if (b < 0 || b >= 32768) throw std::invalid_argument("pressure units");
        two = 2 * b;
    }
    inline I next(I i, int d) const noexcept { return atlas.next(i, d); }
    inline void prepare(I i, I j, int d) noexcept {
        auto &a = s[i], &q = s[j];
        I f = 0;
        if (a.e > 0 && q.e < 0) f = std::min({b, a.e, -q.e});
        else if (q.e > 0 && a.e < 0) f = -std::min({b, q.e, -a.e});
        a.edge[d] = static_cast<U>(b - f);
        q.edge[d ^ 1] = static_cast<U>(b + f);
        a.e -= f;
        q.e += f;
    }
    inline I required(L g) const {
        constexpr L exact = L(1) << std::numeric_limits<double>::digits;
        if (g > exact || g < -exact) throw std::overflow_error("unary outside exact interval");
        const L margin = 6 * L(b) + 1;
        return static_cast<I>(std::clamp(g, -margin, margin));
    }
    template <class Unary>
    void start(Unary price) {
        for (I i = 0; i < n; ++i) {
            const auto& spot = atlas.pix[i];
            Site& a = s[i];
            std::fill(a.edge, a.edge + 6, kNone);
            a.d = -1;
            a.e = -required(price(i));
            for (int d = 1; d < 6; d += 2) {
                if (spot.link[d] >= 0) prepare(i, spot.link[d], d);
            }
        }
    }
    void transpose() noexcept {
        for (auto& a : s) {
            a.e = -a.e;
            for (auto& v : a.edge) if (v != kNone) v = static_cast<U>(two - v);
        }
    }
    I level() noexcept {
        I end = 0, p = 0;
        for (I i = 0; i < n; ++i) {
            auto& a = s[i];
            a.d = (a.e < 0) ? 0 : inf;
            if (a.d == 0) path[end++] = i;
        }
        for (I j = 0; j < end; ++j) {
            const I i = path[j];
            auto& a = s[i];
            for (int d = 0; d < 6; ++d) {
                if (a.edge[d] >= two) continue;
                const I v = next(i, d);
                auto& q = s[v];
                if (q.d == inf) {
                    q.d = a.d + 1;
                    path[end++] = v;
                    if (q.e > 0) active[p++] = v;
                }
            }
        }
        return p;
    }
    void balance() noexcept {
        for (;;) {
            I head = 0, cnt = level();
            if (!cnt) return;
            L work = 0;
            while (cnt && work <= n) {
                const I i = active[head];
                head = (head + 1 < n) ? head + 1 : 0;
                --cnt;
                auto& a = s[i];
                while (a.e > 0 && a.d < inf) {
                    I low = inf;
                    for (int d = 0; d < 6; ++d) {
                        if (!a.edge[d] || a.edge[d] == kNone) continue;
                        const I v = next(i, d);
                        auto& q = s[v];
                        if (a.d == q.d + 1) {
                            const I f = std::min<I>(a.e, a.edge[d]);
                            a.e -= f;
                            a.edge[d] -= static_cast<U>(f);
                            q.edge[d ^ 1] += static_cast<U>(f);
                            if (q.e <= 0 && q.e + f > 0) {
                                const I last = (cnt < n - head) ? head + cnt : cnt - (n - head);
                                active[last] = v;
                                ++cnt;
                            }
                            q.e += f;
                            if (!a.e) break;
                        }
                        if (a.edge[d]) low = std::min(low, q.d);
                    }
                    if (a.e) {
                        a.d = low >= inf ? inf : low + 1;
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
            if (level() != 0) throw std::logic_error("augmenting path");
        }
    }
    template <class Unary>
    Wide verify(Unary price) const {
        Wide lo = 0, hi = 0;
        for (I i = 0; i < n; ++i) {
            const Site& a = s[i];
            const L g = price(i), base = required(g);
            L charge = -g;
            if (a.d != inf) lo += g;
            for (int d = 0; d < 6; ++d) {
                if (a.edge[d] == kNone) continue;
                const I j = next(i, d);
                if (j < 0 || j >= n || a.edge[d] + s[j].edge[d ^ 1] != two)
                    throw std::logic_error("pressure capacity");
                charge += a.edge[d] - b;
                if (a.d != inf && s[j].d == inf) lo -= b;
            }
            if (charge != L(a.e) - g + base) throw std::logic_error("pressure balance");
            hi += std::max<L>(0, -charge);
        }
        if (lo != hi) throw std::logic_error("pressure gap");
        return lo;
    }
    void components(Totals& out, const L* up, const L* dn, const L* no, bool save) {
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
                u += up[p];
                v += dn[p];
                m += no[p];
                for (int d = 0; d < 6; ++d) {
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
            out.cost.push_back({double(std::min(u, v)), double(m), double(o)});
        }
        if (save) {
            out.cells.resize(static_cast<size_t>(atlas.size));
            for (I i = 0; i < n; ++i) out.cells[i] = (s[i].d == inf) ? 0 : -s[i].d;
        }
    }
};

struct Reduced {
    Surface fine;
    L block;
    Surface pooled;
    std::vector<I> owner;

    Reduced(Surface input, I b) : fine(std::move(input)), block(b) {
        if (!fine || block < 1) throw std::invalid_argument("bad lattice reduction");
        py::gil_scoped_release go;
        pooled = std::make_shared<Tape>(ceildiv(fine->z, block), ceildiv(fine->h, block), ceildiv(fine->w, block));
        const I n = fine->size();
        owner.resize(static_cast<size_t>(n));
        std::vector<std::pair<L, I>> indexes(static_cast<size_t>(n));
        for (I i = 0; i < n; ++i) {
            const L k = fine->key[i], r = k / fine->w;
            const L zp = r / fine->h / block, yp = (r % fine->h) / block, xp = (k % fine->w) / block;
            indexes[i] = {(zp * pooled->h + yp) * pooled->w + xp, i};
        }
        std::sort(indexes.begin(), indexes.end());
        for (I i = 0; i < n;) {
            const L k = indexes[i].first;
            L a = 0, d = 0, m = 0;
            do {
                const I j = indexes[i++].second;
                owner[j] = pooled->size();
                a += fine->up[j];
                d += fine->dn[j];
                m += fine->no[j];
            } while (i < n && indexes[i].first == k);
            pooled->append(k, a, d, m);
        }
        if (fine->ledger() != pooled->ledger()) throw std::logic_error("missing vote");
    }
};

inline L value(const Tape& frame, Rate r, double scale, I i) {
    const double raw = std::nearbyint((r[0] * (double(frame.up[i]) + double(frame.dn[i])) + r[1] * double(frame.no[i])) * scale);
    if (!(std::abs(raw) <= double(L(1) << std::numeric_limits<double>::digits)))
        throw std::overflow_error("field gain");
    return static_cast<L>(raw);
}

inline py::list compete(const Tape& frame, I beta, const VecP& rates, double scale, bool save, int threads) {
    if (!std::isfinite(scale) || threads < 1 || rates.empty())
        throw std::invalid_argument("invalid price bank");
    for (const auto& c : rates) if (!std::isfinite(c[0] + c[1])) throw std::invalid_argument("invalid price");
    const L steps = static_cast<L>(rates.size());
    std::vector<Totals> results(static_cast<size_t>(steps));
    std::vector<Wide> energy(static_cast<size_t>(steps));
    {
        py::gil_scoped_release go;
        Atlas graph(frame);
        septum_mt::dynamic_pool(threads, steps, [&](std::atomic<L>& next) {
            Grid g(graph, beta);
            for (L slot; (slot = next.fetch_add(1)) < steps;) {
                auto charge = [&](I i) { return value(frame, rates[slot], scale, i); };
                g.start(charge);
                g.run();
                energy[slot] = g.verify(charge);
                g.components(results[slot], frame.up.data(), frame.dn.data(), frame.no.data(), save);
            }
        });
    }
    py::list out;
    for (L i = 0; i < steps; ++i) {
        const auto& ok = results[i];
        py::array_t<double> terms({static_cast<py::ssize_t>(ok.cost.size()), static_cast<py::ssize_t>(3)});
        double* a = terms.mutable_data();
        for (const auto& row : ok.cost) for (double x : row) *a++ = x;
        py::array_t<I> colors(static_cast<py::ssize_t>(ok.cells.size()));
        if (save && !ok.cells.empty()) std::copy(ok.cells.begin(), ok.cells.end(), colors.mutable_data());
        out.append(py::make_tuple(terms, colors, energy_integer(energy[i])));
    }
    return out;
}

inline py::tuple cut(const Tape& frame, Buf<L> gain, I beta) {
    if (gain.ndim() != 1 || gain.size() != frame.size())
        throw std::invalid_argument("bad unary shape");
    py::array_t<bool> out(static_cast<py::ssize_t>(frame.size()));
    bool* mask = out.mutable_data();
    const L* a = gain.data();
    Wide score = 0;
    {
        py::gil_scoped_release go;
        Atlas graph(frame);
        Grid g(graph, beta);
        auto price = [&](I i) { return a[i]; };
        g.start(price);
        g.run();
        score = g.verify(price);
        for (I i = 0; i < frame.size(); ++i) mask[i] = (g.s[i].d != g.inf);
    }
    return py::make_tuple(out, energy_integer(score));
}

inline std::vector<int8_t> neighborhood(const Tape& pool, const bool* selected) {
    const I n = pool.size();
    const L w = pool.w, h = pool.h, p = pool.z, b = w * h;
    std::vector<int8_t> tally(static_cast<size_t>(n), 0);
    for (L dz = -1; dz <= 1; ++dz) {
        if (p == 1 && dz != 0) continue;
        for (L dr = -1; dr <= 1; ++dr) {
            for (L dc = -1; dc <= 1; ++dc) {
                I j = 0;
                for (I i = 0; i < n; ++i) {
                    const L key = pool.key[i];
                    const L z = key / b + dz, y = (key % b) / w + dr, x = key % w + dc;
                    if (x < 0 || y < 0 || z < 0 || x >= w || y >= h || z >= p) continue;
                    const L dst = z * b + y * w + x;
                    while (j < n && pool.key[j] < dst) ++j;
                    if (j < n && pool.key[j] == dst && selected[j]) ++tally[i];
                }
            }
        }
    }
    for (I i = 0; i < n; ++i) {
        const L key = pool.key[i], z = key / b, y = (key % b) / w, x = key % w;
        const L total = (1 + (z > 0) + (z + 1 < p)) * (1 + (y > 0) + (y + 1 < h)) * (1 + (x > 0) + (x + 1 < w));
        tally[i] = (tally[i] == total) ? 1 : (tally[i] == 0 ? -1 : 0);
    }
    return tally;
}

inline py::tuple refine(const Reduced& r, Buf<bool> selected, Rate rate, I beta, I scale) {
    if (selected.ndim() != 1 || selected.size() != r.pooled->size() || scale <= 0)
        throw std::invalid_argument("invalid refinement");
    const Tape& f = *r.fine;
    py::array_t<L> gains(static_cast<py::ssize_t>(f.size()));
    const bool* take = selected.data();
    L* gain = gains.mutable_data();
    {
        py::gil_scoped_release go;
        auto flag = neighborhood(*r.pooled, take);
        for (I i = 0; i < f.size(); ++i) {
            const I force = flag[r.owner[i]];
            gain[i] = force ? L(force) * 1000 * L(scale) : value(f, rate, double(scale), i);
        }
    }
    py::tuple choice = cut(f, gains, beta);
    auto mask = choice[0].cast<Buf<bool>>();
    const bool* a = mask.data();
    L kept = 0;
    for (I i = 0; i < f.size(); ++i) if (a[i]) kept += f.up[i] + f.dn[i] + f.no[i];
    return py::make_tuple(choice[0], kept, choice[1], gains);
}

template <class T>
inline py::array_t<T> to_array(const std::vector<T>& v) {
    py::array_t<T> r(static_cast<py::ssize_t>(v.size()));
    if (!v.empty()) std::copy(v.begin(), v.end(), r.mutable_data());
    return r;
}

struct Count { L up = 0, dn = 0, no = 0; bool seen = false; };
struct Hit { L key; Count values; };
struct Packet { L id; std::vector<Hit> hits; double top = 0.0; size_t first = 0; };

inline int sign2(double c, double p, double q) noexcept {
    return (c > p && c > q) ? 1 : ((c < p && c < q) ? -1 : 0);
}

inline void merge_packets(std::vector<Packet>& pkts, Tape& frame, bool projected) {
    using Head = std::pair<L, size_t>;
    std::priority_queue<Head, std::vector<Head>, std::greater<Head>> heads;
    size_t n = 0;
    for (size_t j = 0; j < pkts.size(); ++j) {
        auto& p = pkts[j];
        n += p.hits.size();
        frame.top = std::max(frame.top, p.top);
        if (!p.hits.empty()) heads.emplace(p.hits.front().key, j);
    }
    frame.reserve(std::min(n, static_cast<size_t>(frame.z * frame.h * frame.w)));
    size_t consumed = 0;
    while (!heads.empty()) {
        const L key = heads.top().first;
        Count result;
        do {
            const size_t j = heads.top().second;
            heads.pop();
            Packet& p = pkts[j];
            const auto& hit = p.hits[p.first++].values;
            // Disjoint axial bands share an output key only on projection.
            // Each sampled lattice point contributes at most one integer vote.
            result.up += hit.up;
            result.dn += hit.dn;
            result.no += hit.no;
            ++consumed;
            if (p.first < p.hits.size()) heads.emplace(p.hits[p.first].key, j);
        } while (projected && !heads.empty() && heads.top().first == key);
        frame.append(key, result.up, result.dn, result.no);
    }
    if (consumed != n) throw std::logic_error("incomplete volume");
}

// Active-plane streaming sparse sampler. When projected=true, sums across all
// sampled z-layers into a single z=0 plane (used for the 2D-projected scale survey
// at O(mz) RAM); when projected=false, retains every sampled (z, r, c) site natively!
inline Surface sample(
    Buf<float> X, Buf<float> Y, Buf<I> Zl, Buf<u8> half, Buf<L> Wq, Buf<L> start,
    double side, L nx, L ny, double px, L h, L w, L layers,
    Buf<double> k, Buf<double> kz, L step, L rad, L tile, int threads, L pool, bool projected, const py::tuple& gone
) {
    if (!(px > 0.0) || h < 1 || w < 1 || layers < 1 || k.size() < 1 || kz.size() < 1 ||
        rad < 1 || step < 1 || tile < 1 || threads <= 0 || nx < 1 || ny < 1) {
        throw std::invalid_argument("invalid vote geometry");
    }
    constexpr L lim = std::numeric_limits<L>::max();
    if (!std::isfinite(px) || !std::isfinite(side) || nx > (lim - 1) / ny || h > lim / w ||
        layers == lim || step > lim - h || step > lim - w || tile > lim / step || tile > lim / 2 ||
        pool < 1 || pool > tile || rad > lim - k.size() ||
        X.ndim() != 1 || Y.ndim() != 1 || half.ndim() != 1 || start.ndim() != 1) {
        throw std::invalid_argument("invalid lattice dimensions");
    }
    const auto M = frontier3d::make_molecules(X, Y, Zl, half, Wq, start, side, nx, ny, layers);
    const auto K = frontier3d::make_kernel(k, kz);
    const L py_ = (h + step - 1) / step, qx = (w + step - 1) / step;
    const L reps_y = ceildiv(py_, pool), reps_x = ceildiv(qx, pool);
    tile = ((tile + pool - 1) / pool) * pool;
    const L m = K.m(), g = m + rad;
    const L ty = ceildiv(py_, tile), tx = ceildiv(qx, tile);
    if (tile > lim / step || g > (lim - tile * step - 2) / 2) throw std::overflow_error("tile too large");
    const L stride = tile * step + 2 * g + 2;
    if (stride > lim - h || stride > lim - w) throw std::overflow_error("tile index");
    const L o = step / 2, l0 = ((layers - 1) / 2) % 2;
    frontier3d::inspect(M, K, layers, px, h, w, threads);
    const L samples = (layers - l0 + 1) / 2;
    const L z_out = projected ? 1 : ceildiv(samples, pool);
    auto frame = std::make_shared<Tape>(z_out, reps_y, reps_x);
    const ground::Ground left_out(gone);
    const double square = static_cast<double>(pool * step) * px;
    {
        py::gil_scoped_release go;
        L ry[4], rx[4];
        double cs[4], sn[4];
        constexpr double pi = 3.141592653589793;
        for (int q = 0; q < 4; ++q) {
            cs[q] = std::cos(q * pi / 4.0);
            sn[q] = std::sin(q * pi / 4.0);
            ry[q] = static_cast<L>(std::rint(rad * sn[q]));
            rx[q] = static_cast<L>(std::rint(rad * cs[q]));
        }
        std::vector<Packet> bins;
        for (L t = 0; t < ty * tx; ++t) {
            const L i0 = (t / tx) * tile, j0 = (t % tx) * tile;
            const L H = std::min(tile, py_ - i0) * step + 2 * g;
            const L W = std::min(tile, qx - j0) * step + 2 * g;
            if (frontier3d::incident(M, px, i0 * step - g, j0 * step - g, H, W)) {
                bins.push_back({t, {}, 0.0, 0});
            }
        }
        // Share the available workers across tiles and, on narrow grids,
        // complete groups of output levels. Never split a native pooled
        // voxel. A band spans at least a kernel diameter on average, so
        // halo duplication stays bounded as the worker count grows.
        const L tiles = static_cast<L>(bins.size());
        const L stride_z = projected ? 1 : pool;
        const L groups = ceildiv(samples, stride_z);
        const L nt = septum_mt::effective_threads(threads, tiles * groups);
        const L bands = std::min({groups, ceildiv(nt, std::max<L>(1, tiles)),
                                  layers / frontier3d::diameter(layers, K.mz())});
        bins.resize(static_cast<size_t>(tiles * bands));
        // Contrast is summed by tile and layer, so that it cannot depend on the number of workers.
        std::vector<double> lifts(static_cast<size_t>(tiles * samples), 0.0), bulks(lifts.size(), 0.0), swells(lifts.size(), 0.0), stocks(lifts.size(), 0.0);
        std::vector<std::array<L, 3>> counts(bins.size(), {0, 0, 0});
        const L one = step / 2;
        for (L i = tiles; i < tiles * bands; ++i) bins[i].id = bins[i % tiles].id;
        auto boundary = [&](L j) {
            if (j == bands) return samples;
            return (j * (groups / bands) + std::min(j, groups % bands)) * stride_z;
        };
        septum_mt::dynamic_pool(threads, static_cast<L>(bins.size()), [&](std::atomic<L>& next) {
            frontier3d::Buffer work;
            std::vector<Count> marks;
            std::vector<u8> out;
            for (L bi; (bi = next.fetch_add(1)) < static_cast<L>(bins.size());) {
                Packet& bin = bins[bi];
                const L t = bin.id;
                const L i0 = (t / tx) * tile, j0 = (t % tx) * tile;
                const L i1 = std::min(i0 + tile, py_), j1 = std::min(j0 + tile, qx);
                if (!left_out.open(out, i0 / pool, ceildiv(i1, pool), j0 / pool, ceildiv(j1, pool), square)) continue;
                auto& count = counts[bi];
                const L r0 = i0 * step - g, c0 = j0 * step - g;
                const L H = (i1 - i0) * step + 2 * g, W = (j1 - j0) * step + 2 * g;
                const L band = bi / tiles, left = boundary(band), right = boundary(band + 1);
                const L bottom = l0 + 2 * left, top = l0 + 2 * (right - 1);
                const L first = std::max<L>(0, bottom - K.mz());
                const L end = top + 1 + std::min(K.mz(), layers - 1 - top);
                frontier3d::Source<2> input(M, K, work, H, W, layers, r0, c0, px, 2, 0,
                                            ty * tx == 1 ? threads : 1, first, end);
                frontier3d::Columns columns(input);
                work.image.resize(static_cast<size_t>(2 * H * W));
                const L hp = ceildiv(i1 - i0, pool), wp = ceildiv(j1 - j0, pool);
                marks.assign(static_cast<size_t>(hp * wp), {});
                double big = 0.0;
                for (L l = bottom; l <= top; l += 2) {
                    columns.sample(l, work.image.data());
                    double lift = 0.0, bulk = 0.0, swell = 0.0, stock = 0.0;
                    for (L i = i0; i < i1; ++i) {
                        for (L j = j0; j < j1; ++j) {
                            const L gr = i * step + o, gc = j * step + o;
                            const L at = ((i - i0) / pool) * wp + ((j - j0) / pool);
                            if (gr >= h || gc >= w || out[at]) continue;
                            const double* a = work.image.data() + 2 * ((gr - r0) * W + (gc - c0));
                            const double* b = a + 1;
                            const double ca = *a, cb = *b;
                            if (ca == 0.0 && cb == 0.0) continue;
                            marks[at].seen = true;
                            if (ca + cb > big) big = ca + cb;
                            // The place against the mean of its four neighbors one width away, in both halves.
                            if (gr >= one && gr + one < h && gc >= one && gc + one < w) {
                                const double ra = 0.25 * (a[2 * one] + a[-2 * one] + a[2 * one * W] + a[-2 * one * W]);
                                const double rb = 0.25 * (b[2 * one] + b[-2 * one] + b[2 * one * W] + b[-2 * one * W]);
                                swell += (ca - ra) * (cb - rb);
                                stock += ca * cb;
                            }
                            double gy = 0.0, gx = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                const L d = 2 * (ry[q] * W + rx[q]);
                                const double u = (a[d] + b[d]) - (a[-d] + b[-d]);
                                gy += u * sn[q];
                                gx += u * cs[q];
                            }
                            const double e = std::sqrt(gy * gy + gx * gx);
                            if (e > 0.0) { gy /= e; gx /= e; } else { gy = 0.0; gx = 1.0; }
                            const L dy = static_cast<L>(std::rint(rad * gx));
                            const L dx = static_cast<L>(std::rint(-rad * gy));
                            if (!(gr + dy >= 0 && gr + dy < h && gc + dx >= 0 && gc + dx < w &&
                                  gr - dy >= 0 && gr - dy < h && gc - dx >= 0 && gc - dx < w)) continue;
                            const L d = 2 * (dy * W + dx);
                            const double ea = 0.5 * (a[d] + a[-d]), eb = 0.5 * (b[d] + b[-d]);
                            lift += (ca - ea) * (cb - eb);
                            bulk += (ca + ea) * (cb + eb);
                            const int va = sign2(ca, a[d], a[-d]);
                            const int vb = sign2(cb, b[d], b[-d]);
                            if (va * vb == -1) ++marks[at].no, ++count[2];
                            else if (va == 1 && vb == 1) ++marks[at].up, ++count[0];
                            else if (va == -1 && vb == -1) ++marks[at].dn, ++count[1];
                        }
                    }
                    lifts[(bi % tiles) * samples + (l - l0) / 2] = lift;
                    bulks[(bi % tiles) * samples + (l - l0) / 2] = bulk;
                    swells[(bi % tiles) * samples + (l - l0) / 2] = swell;
                    stocks[(bi % tiles) * samples + (l - l0) / 2] = stock;
                    if (!projected && (((l / 2) + 1) % pool == 0 || l + 2 >= layers)) {
                        const L level = (l / 2) / pool;
                        for (L r = 0; r < hp; ++r) {
                            for (L c = 0; c < wp; ++c) {
                                Count& v = marks[r * wp + c];
                                const L id = (level * reps_y + i0 / pool + r) * reps_x + (j0 / pool + c);
                                if (v.seen) bin.hits.push_back({id, v});
                                v = Count{};
                            }
                        }
                    }
                }
                if (projected) {
                    for (L r = 0; r < hp; ++r) {
                        for (L c = 0; c < wp; ++c) {
                            const Count& v = marks[r * wp + c];
                            const L id = (i0 / pool + r) * reps_x + (j0 / pool + c);
                            if (v.seen) bin.hits.push_back({id, v});
                        }
                    }
                }
                bin.top = big / static_cast<double>(frontier3d::kPart * frontier3d::kPart);
            }
        });
        merge_packets(bins, *frame, projected);
        double lift = 0.0, bulk = 0.0;
        for (double v : lifts) lift += v;
        for (double v : bulks) bulk += v;
        frame->contrast = bulk > 0.0 ? lift / bulk : 0.0;
        frame->tiles_x = tx;
        for (L i = 0; i < tiles; ++i) {
            std::array<double, 7> sum{};
            for (L j = 0; j < bands; ++j) {
                for (int q = 0; q < 3; ++q) sum[q] += static_cast<double>(counts[j * tiles + i][q]);
            }
            for (L j = 0; j < samples; ++j) {
                sum[3] += lifts[i * samples + j];
                sum[4] += bulks[i * samples + j];
                sum[5] += swells[i * samples + j];
                sum[6] += stocks[i * samples + j];
            }
            frame->tile.push_back(bins[i].id);
            frame->sums.push_back(sum);
        }
    }
    return frame;
}

} // namespace volcut
