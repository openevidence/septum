// Do molecules of different genes crowd, where, and do their genes go together?  Three kernels, with NumPy references in reference.py.
//
// neighbors: every place looks at its k nearest places, and sums whole numbers over those that hold another gene, by distance.
// pairs:     which genes are near each other, and does one part of the field tell which ones are in the others?
// regions:   how likely is every square to be tissue?  All ways to divide the field that a tree of squares allows are weighed.
//
// Results are whole numbers, or come from sums, products and quotients in a fixed order: any number of threads and any division of
// the field into strips give the same bits.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <new>
#include <stdexcept>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <sys/mman.h>
#endif

#include "team.hpp"

namespace crowd {
namespace py = pybind11;
using i16 = std::int16_t;
using i32 = std::int32_t;
using i64 = std::int64_t;
template <class T> using In = py::array_t<T, py::array::c_style>;

// Points in bins of a given side, those of a bin side by side.
struct Bins {
    double x0 = 0.0, y0 = 0.0, side = 1.0;
    i64 nx = 1, ny = 1;
    std::vector<i64> start, of;
    i64 col(double x) const { return std::clamp<i64>(static_cast<i64>((x - x0) / side), 0, nx - 1); }
    i64 row(double y) const { return std::clamp<i64>(static_cast<i64>((y - y0) / side), 0, ny - 1); }
    template <class At> Bins(i64 n, double side_, At at) : side(side_) {
        double x1 = -std::numeric_limits<double>::infinity(), y1 = x1;
        x0 = y0 = -x1;
        for (i64 i = 0; i < n; ++i) {
            const auto [x, y] = at(i);
            x0 = std::min(x0, x); x1 = std::max(x1, x); y0 = std::min(y0, y); y1 = std::max(y1, y);
        }
        if (n) { nx = static_cast<i64>((x1 - x0) / side) + 1; ny = static_cast<i64>((y1 - y0) / side) + 1; }
        start.assign(static_cast<size_t>(nx * ny) + 1, 0);
        of.resize(static_cast<size_t>(n));
        std::vector<i64> bin(static_cast<size_t>(n));
        for (i64 i = 0; i < n; ++i) { const auto [x, y] = at(i); ++start[static_cast<size_t>(bin[static_cast<size_t>(i)] = row(y) * nx + col(x)) + 1]; }
        for (size_t b = 0; b + 1 < start.size(); ++b) start[b + 1] += start[b];
        std::vector<i64> next(start.begin(), start.end() - 1);
        for (i64 i = 0; i < n; ++i) of[static_cast<size_t>(next[static_cast<size_t>(bin[static_cast<size_t>(i)])]++)] = i;
    }
};

// A place is where at least one molecule lies; the rarest gene there stands for it (genes are numbered from the most frequent on).
// Beyond its edges the field (0 to Lx, 0 to Ly) goes on as in a mirror.  Places in one bin lie side by side; those from `real` on
// in the list of spots are images in the mirror.
struct Places {
    struct Spot { double x, y; i32 g; };
    // The bins looked at around a place, how many places they hold, and the squared distance to the k-th nearest (0: too far away).
    struct Window { i64 a = 0, b = -1, l = 0, r = -1; size_t many = 0; double far = 0.0; };
    i64 real = 0;
    double reach;
    Bins box;
    std::vector<double> x, y;
    std::vector<i32> g;

    static std::vector<Spot> spots(const float* xs, const float* ys, const i32* gs, i64 n, double Lx, double Ly, double gap, double reach, i64& real) {
        std::vector<Spot> spot;
        const Bins box(n, 2.0 * gap, [&](i64 i) { return std::pair<double, double>(xs[i], ys[i]); });
        std::vector<i64> here;
        for (size_t b = 0; b + 1 < box.start.size(); ++b) {
            here.assign(box.of.begin() + box.start[b], box.of.begin() + box.start[b + 1]);
            std::sort(here.begin(), here.end(), [&](i64 a, i64 c) {
                return ys[a] != ys[c] ? ys[a] < ys[c] : xs[a] != xs[c] ? xs[a] < xs[c] : gs[a] > gs[c]; });
            for (size_t j = 0; j < here.size(); ++j) {
                const i64 i = here[j];
                if (j == 0 || xs[i] != xs[here[j - 1]] || ys[i] != ys[here[j - 1]]) spot.push_back({xs[i], ys[i], gs[i]});
            }
        }
        real = static_cast<i64>(spot.size());
        for (i64 i = 0; i < real; ++i) {
            const Spot s = spot[static_cast<size_t>(i)];
            const double across[3] = {s.x, -s.x, 2.0 * Lx - s.x}, along[3] = {s.y, -s.y, 2.0 * Ly - s.y};
            const bool has_x[3] = {true, s.x > 0.0 && s.x < reach, s.x < Lx && s.x > Lx - reach}, has_y[3] = {true, s.y > 0.0 && s.y < reach, s.y < Ly && s.y > Ly - reach};
            for (int b = 0; b < 3; ++b) for (int a = 0; a < 3; ++a) if ((a || b) && has_x[a] && has_y[b]) spot.push_back({across[a], along[b], s.g});
        }
        return spot;
    }

    Places(std::vector<Spot> spot, i64 real_, double gap, double reach_)
        : real(real_), reach(reach_), box(static_cast<i64>(spot.size()), 2.0 * gap, [&](i64 i) { return std::pair<double, double>(spot[static_cast<size_t>(i)].x, spot[static_cast<size_t>(i)].y); }),
          x(spot.size()), y(spot.size()), g(spot.size()) {
        for (size_t i = 0; i < spot.size(); ++i) { const Spot& s = spot[static_cast<size_t>(box.of[i])]; x[i] = s.x; y[i] = s.y; g[i] = s.g; }
    }

    bool image(i64 i) const { return box.of[static_cast<size_t>(i)] >= real; }

    // What `v` says of the places in a window, one after the other.
    template <class T> void gather(const Window& w, const std::vector<T>& v, std::vector<T>& out) const {
        if (out.size() < w.many) out.resize(w.many);
        auto to = out.begin();
        for (i64 q = w.a; q <= w.b; ++q) to = std::copy(v.begin() + box.start[static_cast<size_t>(q * box.nx + w.l)], v.begin() + box.start[static_cast<size_t>(q * box.nx + w.r + 1)], to);
    }

    // The window around place t that holds its k nearest, and in `d` the squared distances (its own: infinite).  `m` is how many bins
    // the last window reached to either side.
    Window nearest(i64 t, i32 k, i64& m, std::vector<double>& d, std::vector<double>& tie, std::vector<i32>& bin) const {
        constexpr int BINS = 256;
        const double x0 = x[static_cast<size_t>(t)], y0 = y[static_cast<size_t>(t)];
        const i64 row = box.row(y0), col = box.col(x0);
        const double inx = x0 - box.x0 - static_cast<double>(col) * box.side, iny = y0 - box.y0 - static_cast<double>(row) * box.side;
        const double inside = std::min(std::min(inx, box.side - inx), std::min(iny, box.side - iny));
        Window w;
        for (m = std::max<i64>(1, m - 1);; ++m) {
            w.a = std::max<i64>(0, row - m); w.b = std::min(box.ny - 1, row + m); w.l = std::max<i64>(0, col - m); w.r = std::min(box.nx - 1, col + m);
            w.many = 0;
            for (i64 v = w.a; v <= w.b; ++v) w.many += static_cast<size_t>(box.start[static_cast<size_t>(v * box.nx + w.r + 1)] - box.start[static_cast<size_t>(v * box.nx + w.l)]);
            if (d.size() < w.many) { d.resize(w.many); bin.resize(w.many); }
            size_t at = 0;
            for (i64 v = w.a; v <= w.b; ++v) {
                const i64 from = box.start[static_cast<size_t>(v * box.nx + w.l)], len = box.start[static_cast<size_t>(v * box.nx + w.r + 1)] - from;
                const double *ux = x.data() + from, *uy = y.data() + from;
                double* o = d.data() + at;
                for (i64 u = 0; u < len; ++u) { const double dx = ux[u] - x0, dy = uy[u] - y0; o[u] = dx * dx + dy * dy; }
                if (t >= from && t < from + len) o[t - from] = std::numeric_limits<double>::infinity();
                at += static_cast<size_t>(len);
            }
            // Within `sure` of the place nothing is missing.
            const double sure = static_cast<double>(m) * box.side + inside;
            const bool whole = w.a == 0 && w.b == box.ny - 1 && w.l == 0 && w.r == box.nx - 1;
            const double limit = whole || sure > reach ? reach * reach : sure * sure, scale = BINS / limit * (1.0 - 0x1p-50);
            for (size_t u = 0; u < w.many; ++u) bin[u] = static_cast<i32>(std::min(d[u] * scale, BINS + 0.0));
            std::array<i32, BINS + 1> held{};
            for (size_t u = 0; u < w.many; ++u) ++held[static_cast<size_t>(bin[u])];
            i64 below = 0;
            i32 c = 0;
            while (c < BINS && below + held[static_cast<size_t>(c)] < k) below += held[static_cast<size_t>(c++)];
            if (c < BINS) {
                tie.clear();
                for (size_t u = 0; u < w.many; ++u) if (bin[u] == c) tie.push_back(d[u]);
                std::nth_element(tie.begin(), tie.begin() + (k - 1 - below), tie.end());
                if (tie[static_cast<size_t>(k - 1 - below)] <= limit) { w.far = tie[static_cast<size_t>(k - 1 - below)]; break; }
            }
            if (whole || sure > reach) break;
        }
        return w;
    }
};

// A place says nothing if fewer than k others lie within `reach`.  Otherwise r is the distance to the k-th, and every nearer one
// with another gene adds row floor(steps * d / r) of `table`.  The sums of all places in a square of `step` pixels, halved since
// both places of a pair count it, are rounded to 1/1024 and cut at `most`.  Asked are the squares in rows `from` to `to`; all
// molecules within `reach` of them must be there.  Fills these rows of `gain`, adds to `seen` how many neighbors lie at every
// distance, and returns how many squares were asked.
inline i64 neighbors(In<float> X, In<float> Y, In<i32> gene, double Lx, double Ly, double gap, double reach, double px, i64 step,
                     i64 from, i64 to, i32 k, In<i32> table, i32 most, In<i16> gain, In<i64> seen, int nt) {
    const i64 n = X.size(), steps = table.ndim() == 2 ? table.shape(0) : 0, lanes = steps ? table.shape(1) : 0;
    if (Y.size() != n || gene.size() != n || !(gap > 0.0) || !(reach > 0.0) || !(px > 0.0) || step < 1 || k < 1 || nt < 1 || steps < 1 ||
        lanes < 1 || seen.size() != steps || gain.ndim() != 3 || gain.shape(2) != lanes || from < 0 || to < from || to > gain.shape(0)) {
        throw std::invalid_argument("invalid neighbors support");
    }
    const i32* law = table.data();
    const i64 rows = gain.shape(0), cols = gain.shape(1);
    i16* out = gain.mutable_data() + from * cols * lanes;
    i64* told = seen.mutable_data();
    const float *xs = X.data(), *ys = Y.data();
    const i32* gs = gene.data();
    py::gil_scoped_release nogil;
    i64 real = 0;
    std::vector<Places::Spot> spot = Places::spots(xs, ys, gs, n, Lx, Ly, gap, reach, real);
    const Places at(std::move(spot), real, gap, reach);
    const auto square = [&](double v, i64 size) { return std::min<i64>(static_cast<i64>((v + 0.5 * px) / px) / step, size - 1); };
    std::vector<i64> ask;
    for (i64 i = 0; i < static_cast<i64>(at.x.size()); ++i) if (!at.image(i)) { const i64 r = square(at.y[static_cast<size_t>(i)], rows); if (r >= from && r < to) ask.push_back(i); }
    const i64 asked = static_cast<i64>(ask.size());
    std::vector<i32> own(static_cast<size_t>(asked * lanes), 0);
    const i64 wide = (lanes + 7) & ~i64(7);               // rows of whole vectors
    std::vector<i32> laws(static_cast<size_t>(steps * wide), 0);
    for (i64 s = 0; s < steps; ++s) std::copy_n(law + s * lanes, lanes, laws.begin() + s * wide);
    std::vector<std::uint8_t> heard(static_cast<size_t>(asked), 0);
    std::vector<std::atomic<i64>> count(static_cast<size_t>(steps));
    for (auto& c : count) c.store(0, std::memory_order_relaxed);
    septum_mt::slices(nt, 0, asked, [&](int64_t lo, int64_t hi) {
        std::vector<double> d, tie, root;
        std::vector<i32> g, bin, sum(static_cast<size_t>(wide));
        std::vector<i64> tally(static_cast<size_t>(steps), 0);
        i64 m = 1;
        for (i64 q = lo; q < hi; ++q) {
            const i64 t = ask[static_cast<size_t>(q)];
            const Places::Window w = at.nearest(t, k, m, d, tie, bin);
            if (!(w.far > 0.0)) continue;
            heard[static_cast<size_t>(q)] = 1;
            at.gather(w, at.g, g);
            if (root.size() < w.many) root.resize(w.many);
            const double scale = static_cast<double>(steps) / std::sqrt(w.far);
            const i32 mine = at.g[static_cast<size_t>(t)];
            size_t other = 0;
            for (size_t u = 0; u < w.many; ++u) { root[other] = d[u]; other += static_cast<size_t>(d[u] < w.far) & static_cast<size_t>(g[u] != mine); }
            for (size_t u = 0; u < other; ++u) bin[u] = std::min(static_cast<i32>(steps - 1), static_cast<i32>(std::sqrt(root[u]) * scale));
            std::fill(sum.begin(), sum.end(), 0);
            for (size_t u = 0; u < other; ++u) {
                ++tally[static_cast<size_t>(bin[u])];
                const i32* add = laws.data() + bin[u] * wide;
                for (i64 v = 0; v < wide; v += 8) for (i64 e = 0; e < 8; ++e) sum[static_cast<size_t>(v + e)] += add[v + e];
            }
            std::copy_n(sum.begin(), lanes, own.begin() + q * lanes);
        }
        for (i64 s = 0; s < steps; ++s) count[static_cast<size_t>(s)].fetch_add(tally[static_cast<size_t>(s)], std::memory_order_relaxed);
    });
    for (i64 z = 0; z < steps; ++z) told[z] += count[static_cast<size_t>(z)].load(std::memory_order_relaxed);
    const i64 cells = (to - from) * cols;
    std::vector<i64> total(static_cast<size_t>(cells * lanes), 0);
    std::vector<std::uint8_t> some(static_cast<size_t>(cells), 0);
    for (i64 q = 0; q < asked; ++q) if (heard[static_cast<size_t>(q)]) {
        const size_t t = static_cast<size_t>(ask[static_cast<size_t>(q)]);
        const i64 c = (square(at.y[t], rows) - from) * cols + square(at.x[t], cols);
        some[static_cast<size_t>(c)] = 1;
        for (i64 v = 0; v < lanes; ++v) total[static_cast<size_t>(c * lanes + v)] += own[static_cast<size_t>(q * lanes + v)];
    }
    for (i64 c = 0; c < cells * lanes; ++c) out[c] = static_cast<i16>(std::clamp<i64>((total[static_cast<size_t>(c)] + 1024) >> 11, -32767, most));
    return static_cast<i64>(std::count(some.begin(), some.end(), std::uint8_t(1)));
}

// Memory straight from the system and back.  What a thread frees otherwise stays with that thread, megabytes for each of them.
template <class T>
struct Pages {
    using value_type = T;
    Pages() = default;
    template <class U> Pages(const Pages<U>&) noexcept {}
    static T* allocate(size_t n) {
#ifdef _WIN32
        return static_cast<T*>(::operator new(n * sizeof(T)));
#else
        void* p = mmap(nullptr, n * sizeof(T), PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
        if (p == MAP_FAILED) throw std::bad_alloc();
        return static_cast<T*>(p);
#endif
    }
    static void deallocate(T* p, size_t n) noexcept {
#ifdef _WIN32
        (void)n;
        ::operator delete(p);
#else
        munmap(p, n * sizeof(T));
#endif
    }
    template <class U> bool operator==(const Pages<U>&) const noexcept { return true; }
};

// Which genes are near each other?  The field is cut into blocks of 8 x 8 squares.  Every place is held against those of its k
// nearest that lie in its block and have another gene, both among the first `names`.  Such a pair weighs `law` at its distance, and
// its surplus is that weight less the mean weight of all pairs of the place: names that are dealt to the places at random have none.
// Without `score`: adds the weights of all pairs of two genes to `near` (a < b), and their surplus to `more` of either gene.
// With it: tries every block with what all others teach.  `score` holds for two genes how much more they are near each other than
// others, R (1 - QQ') R near R (1 - QQ') R with R = `root` on the diagonal and two `axes` Q; what the block itself added is taken
// out.  Fills `told`, for every block: the sum of surplus times score over all pairs of genes, and the sum of its squares.
inline void pairs(In<float> X, In<float> Y, In<i32> gene, double Lx, double Ly, double gap, double reach, double px, i64 step, i64 from,
                  i64 to, i32 k, i64 rows, i64 cols, In<i32> law, i64 names, In<i64> near, In<i64> more, In<double> score, In<double> root,
                  In<double> axes, In<double> told, int nt) {
    const i64 n = X.size(), steps = law.size(), high = (rows + 7) >> 3, wide = (cols + 7) >> 3;
    const bool learn = score.size() == 0;
    if (Y.size() != n || gene.size() != n || !(gap > 0.0) || !(reach > 0.0) || !(px > 0.0) || step < 1 || k < 1 || nt < 1 || steps < 1 || names < 1 ||
        rows < 1 || cols < 1 || from < 0 || to < from || to > rows || (from & 7) || ((to & 7) && to != rows) ||
        (learn ? near.size() != names * names || more.size() != names
               : score.size() != names * names || root.size() != names || axes.size() != 2 * names || told.size() != 2 * high * wide)) {
        throw std::invalid_argument("invalid pairs support");
    }
    const float *xs = X.data(), *ys = Y.data();
    const i32 *gs = gene.data(), *weigh = law.data();
    i64 *table = learn ? near.mutable_data() : nullptr, *extra = learn ? more.mutable_data() : nullptr;
    const double *S = score.data(), *R = root.data(), *Q = axes.data();
    double* out = learn ? nullptr : told.mutable_data();
    py::gil_scoped_release nogil;
    i64 real = 0;
    std::vector<Places::Spot> spot = Places::spots(xs, ys, gs, n, Lx, Ly, gap, reach, real);
    const Places at(std::move(spot), real, gap, reach);
    const auto square = [&](double v, i64 size) { return std::min<i64>(static_cast<i64>((v + 0.5 * px) / px) / step, size - 1); };
    const i64 first = (from >> 3) * wide, blocks = (((to + 7) >> 3) * wide) - first;
    std::vector<i32> block(at.x.size(), -1);              // -1: an image, or a gene too rare
    std::vector<i64> start(static_cast<size_t>(std::max<i64>(blocks, 0)) + 1, 0), list;
    for (size_t i = 0; i < block.size(); ++i) if (!at.image(static_cast<i64>(i)) && at.g[i] < names) {
        const i64 r = square(at.y[i], rows);
        if (r < from || r >= to) continue;
        block[i] = static_cast<i32>((r >> 3) * wide + (square(at.x[i], cols) >> 3) - first);
        ++start[static_cast<size_t>(block[i]) + 1];
    }
    for (size_t b = 0; b + 1 < start.size(); ++b) start[b + 1] += start[b];
    list.resize(static_cast<size_t>(start.back()));
    { std::vector<i64> next(start.begin(), start.end() - 1); for (size_t i = 0; i < block.size(); ++i) if (block[i] >= 0) list[static_cast<size_t>(next[static_cast<size_t>(block[i])]++)] = static_cast<i64>(i); }
    constexpr i64 SHARDS = 64;
    std::array<std::mutex, SHARDS> gate;                  // one for every 64th of the genes
    std::mutex last;
    septum_mt::dynamic_pool(nt, blocks, [&](std::atomic<i64>& cursor) {
        struct Pair { i32 a, b; i64 w, s; };              // two genes, weight and surplus
        std::vector<Pair, Pages<Pair>> pair, sorted;
        std::vector<double> d, tie, qx(static_cast<size_t>(2 * names), 0.0);
        std::vector<i32> g, bin, home, touched;
        std::vector<i64> upto(static_cast<size_t>(names) + 1), w(static_cast<size_t>(names), 0), s(static_cast<size_t>(names), 0), mine(static_cast<size_t>(names), 0);
        std::vector<std::uint8_t> on(static_cast<size_t>(names), 0);
        // One entry for every pair of genes, in their order.
        const auto merge = [&] {
            std::fill(upto.begin(), upto.end(), 0);
            for (const Pair& p : pair) ++upto[static_cast<size_t>(p.a) + 1];
            for (size_t a = 0; a + 1 < upto.size(); ++a) upto[a + 1] += upto[a];
            sorted.resize(pair.size());
            for (const Pair& p : pair) sorted[static_cast<size_t>(upto[static_cast<size_t>(p.a)]++)] = p;
            pair.clear();
            for (size_t i = 0; i < sorted.size();) {
                const i32 a = sorted[i].a;
                touched.clear();
                for (; i < sorted.size() && sorted[i].a == a; ++i) {
                    const size_t b = static_cast<size_t>(sorted[i].b);
                    if (!on[b]) { on[b] = 1; touched.push_back(sorted[i].b); }
                    w[b] += sorted[i].w; s[b] += sorted[i].s;
                }
                std::sort(touched.begin(), touched.end());
                for (const i32 b_ : touched) { const size_t b = static_cast<size_t>(b_); pair.push_back({a, b_, w[b], s[b]}); w[b] = s[b] = 0; on[b] = 0; }
            }
        };
        i64 m = 1;
        for (i64 q; (q = cursor.fetch_add(1, std::memory_order_relaxed)) < blocks;) {
            pair.clear();
            size_t room = size_t(1) << 16;
            for (i64 j = start[static_cast<size_t>(q)]; j < start[static_cast<size_t>(q) + 1]; ++j) {
                const i64 t = list[static_cast<size_t>(j)];
                const Places::Window v = at.nearest(t, k, m, d, tie, bin);
                if (!(v.far > 0.0)) continue;
                at.gather(v, at.g, g); at.gather(v, block, home);
                const double scale = static_cast<double>(steps) / std::sqrt(v.far);
                const i32 me = at.g[static_cast<size_t>(t)];
                const size_t old = pair.size();
                i64 all = 0;
                for (size_t u = 0; u < v.many; ++u) if (home[u] == q && d[u] < v.far && g[u] != me) {
                    const i64 e = weigh[std::min(static_cast<i64>(std::sqrt(d[u]) * scale), steps - 1)];
                    pair.push_back({std::min(me, g[u]), std::max(me, g[u]), e, 0});
                    all += e;
                }
                const i64 many = static_cast<i64>(pair.size() - old);
                if (!many) continue;
                const i64 mean = (2 * all + many) / (2 * many);
                for (size_t u = old; u < pair.size(); ++u) pair[u].s = pair[u].w - mean;
                if (pair.size() > room) { merge(); room = std::max(room, 2 * pair.size()); }
            }
            if (pair.empty()) continue;
            merge();
            if (learn) {
                size_t i = 0;
                for (i64 h = 0; h < SHARDS && i < pair.size(); ++h) {
                    const i64 end = (h + 1) * names / SHARDS;
                    if (pair[i].a >= end) continue;
                    const std::lock_guard<std::mutex> hold(gate[static_cast<size_t>(h)]);
                    for (; i < pair.size() && pair[i].a < end; ++i) table[pair[i].a * names + pair[i].b] += pair[i].w;
                }
                for (const Pair& p : pair) { mine[static_cast<size_t>(p.a)] += p.s; mine[static_cast<size_t>(p.b)] += p.s; }
                continue;
            }
            const auto own = [&](const Pair& p) { return static_cast<double>(p.w) * R[p.a] * R[p.b]; };
            for (const Pair& p : pair) {
                const double x = own(p);
                for (i64 e = 0; e < 2; ++e) { qx[static_cast<size_t>(e * names + p.a)] += Q[e * names + p.b] * x; qx[static_cast<size_t>(e * names + p.b)] += Q[e * names + p.a] * x; }
            }
            double c[2][2] = {{0.0, 0.0}, {0.0, 0.0}}, sum = 0.0, square_sum = 0.0;
            for (i64 e = 0; e < 2; ++e) for (i64 f = 0; f < 2; ++f) for (i64 a = 0; a < names; ++a) c[e][f] += qx[static_cast<size_t>(e * names + a)] * Q[f * names + a];
            for (const Pair& p : pair) {
                double y = own(p);
                for (i64 e = 0; e < 2; ++e) {
                    y -= Q[e * names + p.a] * qx[static_cast<size_t>(e * names + p.b)] + Q[e * names + p.b] * qx[static_cast<size_t>(e * names + p.a)];
                    for (i64 f = 0; f < 2; ++f) y += Q[e * names + p.a] * c[e][f] * Q[f * names + p.b];
                }
                const double v = static_cast<double>(p.s) * (S[p.a * names + p.b] - y * R[p.a] * R[p.b]);
                sum += v; square_sum += v * v;
            }
            for (const Pair& p : pair) for (i64 e = 0; e < 2; ++e) qx[static_cast<size_t>(e * names + p.a)] = qx[static_cast<size_t>(e * names + p.b)] = 0.0;
            out[2 * (first + q)] = sum; out[2 * (first + q) + 1] = square_sum;
        }
        if (learn) { const std::lock_guard<std::mutex> hold(last); for (size_t a = 0; a < mine.size(); ++a) extra[a] += mine[a]; }
    });
}

// --- All divisions of a field into tissue and noise that a tree of squares allows ---
// Label 0 is noise and gains nothing; label k is tissue of the k-th strength, and a square gains gain[k - 1] / 1024 nats by it.
// Four squares have a parent, four parents have one, and so on.  The label of the whole is drawn from `prior`; a child keeps the
// label of its parent or, with chance `change`, draws a new one.  Sums over all labels of all squares go up the tree, and the
// chance of every square to be noise comes down.  Scaling is by powers of two, which is exact.
struct Floor {
    i64 y = 0, x = 0, h = 0, w = 0;                       // the squares of this floor, by their numbers in the tree
    std::vector<double> held, sent;                       // what lies below a square says about its label; what it tells its parent
    void over(const Floor& a, i64 K) {
        y = a.y >> 1; x = a.x >> 1; h = ((a.y + a.h - 1) >> 1) - y + 1; w = ((a.x + a.w - 1) >> 1) - x + 1;
        held.assign(static_cast<size_t>(h * w * K), 1.0);
    }
    double* parent(std::vector<double>& v, i64 i, i64 j, const Floor& a, i64 K) const { return &v[static_cast<size_t>(((((a.y + i) >> 1) - y) * w + ((a.x + j) >> 1) - x) * K)]; }
};

inline void lift(Floor& a, Floor& b, double change, const double* prior, i64 K, i64& bits) {
    b.over(a, K);
    a.sent.resize(a.held.size());
    for (i64 i = 0; i < a.h; ++i) for (i64 j = 0; j < a.w; ++j) {
        const double* have = &a.held[static_cast<size_t>((i * a.w + j) * K)];
        double* send = &a.sent[static_cast<size_t>((i * a.w + j) * K)];
        double* up = b.parent(b.held, i, j, a, K);
        double mean = 0.0;
        for (i64 k = 0; k < K; ++k) mean += prior[k] * have[k];
        for (i64 k = 0; k < K; ++k) { send[k] = (1.0 - change) * have[k] + change * mean; up[k] *= send[k]; }
    }
    for (i64 c = 0; c < b.h * b.w; ++c) {
        double* have = &b.held[static_cast<size_t>(c * K)];
        int e = 0;
        std::frexp(*std::max_element(have, have + K), &e);
        for (i64 k = 0; k < K; ++k) have[k] = std::ldexp(have[k], -e);
        bits += e;
    }
}

// From the chances of the labels on floor b to those on floor a.
inline void drop(const Floor& a, const Floor& b, std::vector<double>& above, std::vector<double>& here, double change, const double* prior, i64 K) {
    here.resize(a.held.size());
    std::vector<double> rest(static_cast<size_t>(K));
    for (i64 i = 0; i < a.h; ++i) for (i64 j = 0; j < a.w; ++j) {
        const size_t c = static_cast<size_t>((i * a.w + j) * K);
        const double* up = b.parent(above, i, j, a, K);
        double sum = 0.0, all = 0.0;
        for (i64 k = 0; k < K; ++k) sum += rest[static_cast<size_t>(k)] = up[k] / a.sent[c + static_cast<size_t>(k)];
        for (i64 k = 0; k < K; ++k) all += here[c + static_cast<size_t>(k)] = a.held[c + static_cast<size_t>(k)] * ((1.0 - change) * rest[static_cast<size_t>(k)] + change * prior[k] * sum);
        for (i64 k = 0; k < K; ++k) here[c + static_cast<size_t>(k)] /= all;
    }
}

// For every way to lay the tree (`shift` squares down and to the right) and every `change`: the evidence for `prior` against noise
// everywhere, as (sum of whole nats / 1024, powers of two, rest).  With `weight`, one for every way, fills `noise` with the mean
// chance of every square to be noise.  The lowest three floors are kept for one block of 8 x 8 squares at a time.
inline py::tuple regions(In<i16> gain, i64 first, i64 strengths, In<double> power, In<double> prior, In<double> change, In<i64> shift,
                         In<double> weight, In<double> noise, int nt) {
    const i64 K = strengths + 1, ways = change.size() * shift.size();
    if (gain.ndim() != 3 || first < 0 || strengths < 1 || first + strengths > gain.shape(2) || prior.size() != K || power.size() < 1 || ways < 1 || nt < 1 ||
        gain.shape(0) < 1 || gain.shape(1) < 1 || (weight.size() != 0 && (weight.size() != ways || noise.ndim() != 2 || noise.shape(0) != gain.shape(0) || noise.shape(1) != gain.shape(1)))) {
        throw std::invalid_argument("invalid regions support");
    }
    const i64 h = gain.shape(0), w = gain.shape(1), lanes = gain.shape(2), far = power.size() - 1;
    const i16* g = gain.data() + first;
    const double *law = power.data(), *pr = prior.data(), *part = weight.size() ? weight.data() : nullptr;
    py::array_t<i64> nats(ways), twos(ways);
    py::array_t<double> rest(ways);
    i64 *o_nat = nats.mutable_data(), *o_two = twos.mutable_data();
    double *o_rest = rest.mutable_data(), *o_noise = part ? noise.mutable_data() : nullptr;
    {
        py::gil_scoped_release nogil;
        if (part) std::fill_n(o_noise, h * w, 0.0);
        for (i64 q = 0; q < ways; ++q) {
            o_nat[q] = o_two[q] = 0; o_rest[q] = 0.0;
            if (part && part[q] == 0.0) continue;
            const i64 s = shift.data()[q / change.size()];
            const double e = change.data()[q % change.size()];
            // One block of the field, floors 0 to 3.
            const auto block = [&](Floor* f, i64 r, i64 c, i64& nat, i64& two) {
                f[0].y = std::max(r << 3, s); f[0].x = std::max(c << 3, s);
                f[0].h = std::min((r + 1) << 3, s + h) - f[0].y; f[0].w = std::min((c + 1) << 3, s + w) - f[0].x;
                f[0].held.resize(static_cast<size_t>(f[0].h * f[0].w * K));
                for (i64 i = 0; i < f[0].h; ++i) for (i64 j = 0; j < f[0].w; ++j) {
                    const i16* v = g + ((f[0].y - s + i) * w + f[0].x - s + j) * lanes;
                    double* have = &f[0].held[static_cast<size_t>((i * f[0].w + j) * K)];
                    const i64 top = std::max<i64>(0, *std::max_element(v, v + strengths));
                    have[0] = law[std::min(top, far)];
                    for (i64 k = 1; k < K; ++k) have[k] = law[std::min<i64>(top - v[k - 1], far)];
                    nat += top;
                }
                for (int d = 0; d < 3; ++d) lift(f[d], f[d + 1], e, pr, K, two);
            };
            const i64 y3 = s >> 3, x3 = s >> 3, h3 = ((s + h - 1) >> 3) - y3 + 1, w3 = ((s + w - 1) >> 3) - x3 + 1;
            const int team = h3 * w3 < 64 ? 1 : nt;
            std::vector<Floor> tree(1);
            tree[0].y = y3; tree[0].x = x3; tree[0].h = h3; tree[0].w = w3;
            tree[0].held.resize(static_cast<size_t>(h3 * w3 * K));
            std::atomic<i64> nat{0}, two{0};
            septum_mt::slices(team, 0, h3 * w3, [&](int64_t lo, int64_t hi) {
                Floor f[4];
                i64 a = 0, b = 0;
                for (i64 c = lo; c < hi; ++c) { block(f, y3 + c / w3, x3 + c % w3, a, b); std::copy_n(f[3].held.begin(), K, tree[0].held.begin() + c * K); }
                nat += a; two += b;
            });
            i64 bits = two.load();
            while (tree.back().h * tree.back().w > 1) { Floor up; lift(tree.back(), up, e, pr, K, bits); tree.push_back(std::move(up)); }
            const std::vector<double>& root = tree.back().held;
            double sum = 0.0;
            for (i64 k = 0; k < K; ++k) sum += pr[k] * root[static_cast<size_t>(k)];
            o_nat[q] = nat.load(); o_two[q] = bits; o_rest[q] = sum;
            if (!part) continue;
            std::vector<double> above(static_cast<size_t>(K)), here;
            for (i64 k = 0; k < K; ++k) above[static_cast<size_t>(k)] = pr[k] * root[static_cast<size_t>(k)] / sum;
            for (size_t d = tree.size() - 1; d-- > 0;) { drop(tree[d], tree[d + 1], above, here, e, pr, K); above.swap(here); }
            septum_mt::slices(team, 0, h3 * w3, [&](int64_t lo, int64_t hi) {
                Floor f[4];
                std::vector<double> up, down;
                i64 a = 0, b = 0;
                for (i64 c = lo; c < hi; ++c) {
                    block(f, y3 + c / w3, x3 + c % w3, a, b);
                    up.assign(above.begin() + c * K, above.begin() + (c + 1) * K);
                    for (int d = 2; d >= 0; --d) { drop(f[d], f[d + 1], up, down, e, pr, K); up.swap(down); }
                    for (i64 i = 0; i < f[0].h; ++i) for (i64 j = 0; j < f[0].w; ++j)
                        o_noise[(f[0].y - s + i) * w + f[0].x - s + j] += part[q] * up[static_cast<size_t>((i * f[0].w + j) * K)];
                }
            });
        }
    }
    return py::make_tuple(nats, twos, rest);
}
}  // namespace crowd
