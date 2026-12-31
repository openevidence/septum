// Do molecules of different genes crowd, and where?  Two kernels, with NumPy references in reference.py.
//
// neighbors: every place looks at its k nearest places, and sums whole numbers over those that hold another gene, by distance.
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
#include <stdexcept>
#include <vector>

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
// Beyond its edges the field (0 to Lx, 0 to Ly) goes on as in a mirror.  A place says nothing if fewer than k others lie within
// `reach`.  Otherwise r is the distance to the k-th, and every nearer one with another gene adds row floor(steps * d / r) of
// `table`.  The sums of all places in a square of `step` pixels, halved since both places of a pair count it, are rounded to
// 1/1024 and cut at `most`.  Asked are the squares in rows `from` to `to`; all molecules within `reach` of them must be there.
// Fills these rows of `gain`, adds to `seen` how many neighbors lie at every distance, and returns how many squares were asked.
inline i64 neighbors(In<float> X, In<float> Y, In<i32> gene, double Lx, double Ly, double gap, double reach, double px, i64 step,
                     i64 from, i64 to, i32 k, In<i32> table, i32 most, In<i16> gain, In<i64> seen, int nt) {
    const i64 n = X.size(), steps = table.ndim() == 2 ? table.shape(0) : 0, lanes = steps ? table.shape(1) : 0;
    if (Y.size() != n || gene.size() != n || !(gap > 0.0) || !(reach > 0.0) || !(px > 0.0) || step < 1 || k < 1 || nt < 1 || steps < 1 ||
        lanes < 1 || seen.size() != steps || gain.ndim() != 3 || gain.shape(2) != lanes || from < 0 || to < from || to > gain.shape(0)) {
        throw std::invalid_argument("invalid neighbors support");
    }
    const float *xs = X.data(), *ys = Y.data();
    const i32 *gs = gene.data(), *law = table.data();
    const i64 rows = gain.shape(0), cols = gain.shape(1);
    i16* out = gain.mutable_data() + from * cols * lanes;
    i64* told = seen.mutable_data();
    py::gil_scoped_release nogil;
    struct Spot { double x, y; i32 g; };
    std::vector<Spot> spot;
    {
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
    }
    const i64 real = static_cast<i64>(spot.size());
    for (i64 i = 0; i < real; ++i) {
        const Spot s = spot[static_cast<size_t>(i)];
        const double across[3] = {s.x, -s.x, 2.0 * Lx - s.x}, along[3] = {s.y, -s.y, 2.0 * Ly - s.y};
        const bool has_x[3] = {true, s.x > 0.0 && s.x < reach, s.x < Lx && s.x > Lx - reach}, has_y[3] = {true, s.y > 0.0 && s.y < reach, s.y < Ly && s.y > Ly - reach};
        for (int b = 0; b < 3; ++b) for (int a = 0; a < 3; ++a) if ((a || b) && has_x[a] && has_y[b]) spot.push_back({across[a], along[b], s.g});
    }
    const i64 all = static_cast<i64>(spot.size());
    const Bins box(all, 2.0 * gap, [&](i64 i) { return std::pair<double, double>(spot[static_cast<size_t>(i)].x, spot[static_cast<size_t>(i)].y); });
    std::vector<double> px_(static_cast<size_t>(all)), py_(static_cast<size_t>(all));
    std::vector<i32> pg_(static_cast<size_t>(all));
    const auto square = [&](double v, i64 size) { return std::min<i64>(static_cast<i64>((v + 0.5 * px) / px) / step, size - 1); };
    std::vector<i64> ask;
    for (i64 i = 0; i < all; ++i) {
        const Spot& s = spot[static_cast<size_t>(box.of[static_cast<size_t>(i)])];
        px_[static_cast<size_t>(i)] = s.x; py_[static_cast<size_t>(i)] = s.y; pg_[static_cast<size_t>(i)] = s.g;
        if (box.of[static_cast<size_t>(i)] < real) { const i64 r = square(s.y, rows); if (r >= from && r < to) ask.push_back(i); }
    }
    spot = {};
    const i64 asked = static_cast<i64>(ask.size());
    std::vector<i32> own(static_cast<size_t>(asked * lanes), 0);
    const i64 wide = (lanes + 7) & ~i64(7);               // rows of whole vectors
    std::vector<i32> laws(static_cast<size_t>(steps * wide), 0);
    for (i64 s = 0; s < steps; ++s) std::copy_n(law + s * lanes, lanes, laws.begin() + s * wide);
    std::vector<std::uint8_t> heard(static_cast<size_t>(asked), 0);
    std::vector<std::atomic<i64>> count(static_cast<size_t>(steps));
    for (auto& c : count) c.store(0, std::memory_order_relaxed);
    septum_mt::slices(nt, 0, asked, [&](int64_t lo, int64_t hi) {
        constexpr int BINS = 256;
        std::vector<double> d, tie, root;
        std::vector<i32> g, bin, sum(static_cast<size_t>(wide));
        std::vector<i64> tally(static_cast<size_t>(steps), 0);
        i64 m = 1;
        for (i64 q = lo; q < hi; ++q) {
            const i64 t = ask[static_cast<size_t>(q)];
            const double x = px_[static_cast<size_t>(t)], y = py_[static_cast<size_t>(t)];
            const i64 row = box.row(y), col = box.col(x);
            const double inx = x - box.x0 - static_cast<double>(col) * box.side, iny = y - box.y0 - static_cast<double>(row) * box.side;
            const double inside = std::min(std::min(inx, box.side - inx), std::min(iny, box.side - iny));
            double far = 0.0;                             // squared distance to the k-th
            size_t many = 0;
            for (m = std::max<i64>(1, m - 1);; ++m) {
                const i64 a = std::max<i64>(0, row - m), b = std::min(box.ny - 1, row + m), l = std::max<i64>(0, col - m), r = std::min(box.nx - 1, col + m);
                many = 0;
                for (i64 v = a; v <= b; ++v) many += static_cast<size_t>(box.start[static_cast<size_t>(v * box.nx + r + 1)] - box.start[static_cast<size_t>(v * box.nx + l)]);
                if (d.size() < many) { d.resize(many); g.resize(many); bin.resize(many); root.resize(many); }
                size_t at = 0;
                for (i64 v = a; v <= b; ++v) {
                    const i64 from_ = box.start[static_cast<size_t>(v * box.nx + l)], len = box.start[static_cast<size_t>(v * box.nx + r + 1)] - from_;
                    const double *ux = px_.data() + from_, *uy = py_.data() + from_;
                    double* o = d.data() + at;
                    for (i64 u = 0; u < len; ++u) { const double dx = ux[u] - x, dy = uy[u] - y; o[u] = dx * dx + dy * dy; }
                    std::copy_n(pg_.data() + from_, len, g.data() + at);
                    if (t >= from_ && t < from_ + len) o[t - from_] = std::numeric_limits<double>::infinity();
                    at += static_cast<size_t>(len);
                }
                // Within `sure` of the place nothing is missing.
                const double sure = static_cast<double>(m) * box.side + inside;
                const bool whole = a == 0 && b == box.ny - 1 && l == 0 && r == box.nx - 1;
                const double limit = whole || sure > reach ? reach * reach : sure * sure, scale = BINS / limit * (1.0 - 0x1p-50);
                for (size_t u = 0; u < many; ++u) bin[u] = static_cast<i32>(std::min(d[u] * scale, BINS + 0.0));
                std::array<i32, BINS + 1> held{};
                for (size_t u = 0; u < many; ++u) ++held[static_cast<size_t>(bin[u])];
                i64 below = 0;
                i32 c = 0;
                while (c < BINS && below + held[static_cast<size_t>(c)] < k) below += held[static_cast<size_t>(c++)];
                if (c < BINS) {
                    tie.clear();
                    for (size_t u = 0; u < many; ++u) if (bin[u] == c) tie.push_back(d[u]);
                    std::nth_element(tie.begin(), tie.begin() + (k - 1 - below), tie.end());
                    if (tie[static_cast<size_t>(k - 1 - below)] <= limit) { far = tie[static_cast<size_t>(k - 1 - below)]; break; }
                }
                if (whole || sure > reach) break;
            }
            if (!(far > 0.0)) continue;
            heard[static_cast<size_t>(q)] = 1;
            const double scale = static_cast<double>(steps) / std::sqrt(far);
            const i32 mine = pg_[static_cast<size_t>(t)];
            size_t other = 0;
            for (size_t u = 0; u < many; ++u) { root[other] = d[u]; other += static_cast<size_t>(d[u] < far) & static_cast<size_t>(g[u] != mine); }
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
        const i64 c = (square(py_[t], rows) - from) * cols + square(px_[t], cols);
        some[static_cast<size_t>(c)] = 1;
        for (i64 v = 0; v < lanes; ++v) total[static_cast<size_t>(c * lanes + v)] += own[static_cast<size_t>(q * lanes + v)];
    }
    for (i64 c = 0; c < cells * lanes; ++c) out[c] = static_cast<i16>(std::clamp<i64>((total[static_cast<size_t>(c)] + 1024) >> 11, -32767, most));
    return static_cast<i64>(std::count(some.begin(), some.end(), std::uint8_t(1)));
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
