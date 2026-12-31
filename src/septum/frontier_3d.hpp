// Active-plane O(mz) ring-buffer streaming for 3D depth_votes, 3D climb,
// and 3D volumetric sampling. Raw support spans at most the axial kernel
// diameter regardless of layer count L, eliminating the MAX_LAYERS ceiling.
#pragma once
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include "team.hpp"

namespace frontier3d {
namespace py = pybind11;
using i32 = int32_t;
using i64 = int64_t;
using u8 = uint8_t;
template <class T> using In = py::array_t<T, py::array::c_style>;

#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && !defined(__clang__)
#define FRONTIER_WIDE __attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
#else
#define FRONTIER_WIDE
#endif

constexpr i64 kMaxIdx = std::numeric_limits<i64>::max();
constexpr i64 kPart = 64;

inline i64 prod(i64 x, i64 y) {
    if (x <= 0 || y <= 0 || x > kMaxIdx / y)
        throw std::invalid_argument("invalid support size");
    return x * y;
}

struct Molecules {
    const float *X, *Y;
    const i32* Zl;
    const u8* half;
    const i64* Wq;
    const i64* start;
    double side;
    i64 n, nx, ny;
    bool has_w;
};

struct Kernel {
    std::vector<double> k, kz;
    i64 m() const noexcept { return static_cast<i64>(k.size()) - 1; }
    i64 mz() const noexcept { return static_cast<i64>(kz.size()) - 1; }
};

inline Molecules make_molecules(
    const In<float>& X, const In<float>& Y, const In<i32>& Zl,
    const In<u8>& half, const In<i64>& Wq, const In<i64>& start,
    double side, i64 nx, i64 ny, i64 L
) {
    const i64 n = X.size();
    const bool has_w = (Wq.size() == n);
    if (nx < 1 || ny < 1 || nx > (kMaxIdx - 1) / ny ||
        X.ndim() != 1 || Y.ndim() != 1 || half.ndim() != 1 || start.ndim() != 1 ||
        Y.size() != n || half.size() != n || (L > 1 && Zl.size() != n) ||
        (Wq.size() != 0 && !has_w) || start.size() != nx * ny + 1 ||
        start.at(0) != 0 || start.at(nx * ny) != n || !(side > 0.0) || !std::isfinite(side) || L < 1) {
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
    return {X.data(), Y.data(), Zl.data(), half.data(), has_w ? Wq.data() : nullptr,
            start.data(), side, n, nx, ny, has_w};
}

inline Kernel make_kernel(const In<double>& k, const In<double>& kz) {
    if (k.size() < 1 || kz.size() < 1) throw std::invalid_argument("empty kernel");
    return {std::vector<double>(k.data(), k.data() + k.size()),
            std::vector<double>(kz.data(), kz.data() + kz.size())};
}

inline void inspect(const Molecules& m, const Kernel& k, i64 L, double px, i64 h, i64 w, int threads) {
    if (k.m() < 0 || k.mz() < 0 || threads < 1 ||
        !std::isfinite(m.side) || !(px > 0.0) || !std::isfinite(px) || m.start[0] != 0 ||
        !std::is_sorted(m.start, m.start + m.nx * m.ny + 1)) {
        throw std::invalid_argument("incompatible grid");
    }
    prod(prod(L, h), w);
}

inline i64 diameter(i64 L, i64 radius) noexcept {
    return radius < L / 2 ? 2 * radius + 1 : L;
}

inline bool incident(const Molecules& m, double px, i64 r0, i64 c0, i64 H, i64 W) noexcept {
    const double ya = (r0 - 1) * px, yb = (r0 + H) * px;
    const double xa = (c0 - 1) * px, xb = (c0 + W) * px;
    const i64 b0 = std::max<i64>(0, static_cast<i64>(ya / m.side));
    const i64 b1 = std::min(m.ny, static_cast<i64>(std::max(yb, 0.0) / m.side) + 1);
    const i64 a0 = std::max<i64>(0, static_cast<i64>(xa / m.side));
    const i64 a1 = std::min(m.nx, static_cast<i64>(std::max(xb, 0.0) / m.side) + 1);
    if (a0 >= a1) return false;
    for (i64 b = b0; b < b1; ++b) {
        if (m.start[b * m.nx + a1] > m.start[b * m.nx + a0]) return true;
    }
    return false;
}

struct ZIndex {
    std::vector<i64> begin, ids;
    void build(const Molecules& m, i64 L) {
        begin.assign(static_cast<size_t>(L + 1), 0);
        for (i64 i = 0; i < m.n; ++i) ++begin[m.Zl[i]];
        std::partial_sum(begin.begin(), begin.end(), begin.begin());
        ids.resize(static_cast<size_t>(m.n));
        for (i64 i = 0; i < m.n; ++i) ids[--begin[m.Zl[i]]] = i;
    }
};

struct Buffer {
    std::vector<i64> counts, begin, ids;
    std::vector<double> temp, image;
};

template <int RAILS>
struct Source {
    const Molecules& m;
    const Kernel& k;
    Buffer& b;
    i64 H, W, L, r0, c0, slots, pitch, size, start, read;
    double px;
    int which;
    const ZIndex* zidx = nullptr;

    template <class F>
    void ranges(i64 left, i64 right, const F& take) const {
        const double ya = (r0 - 1) * px, yb = (r0 + H) * px;
        const double xa = (c0 - 1) * px, xb = (c0 + W) * px;
        const i64 r = std::max<i64>(0, static_cast<i64>(ya / m.side));
        const i64 e = std::min(m.ny, static_cast<i64>(std::max(yb, 0.0) / m.side) + 1);
        const i64 a = std::max<i64>(0, static_cast<i64>(xa / m.side));
        const i64 f = std::min(m.nx, static_cast<i64>(std::max(xb, 0.0) / m.side) + 1);
        if (a >= f) return;
        for (i64 y = r; y < e; ++y) {
            const i64 i0 = std::max(left, m.start[y * m.nx + a]);
            const i64 i1 = std::min(right, m.start[y * m.nx + f]);
            for (i64 i = i0; i < i1; ++i) take(i);
        }
    }

    template <class F>
    inline void distribute(i64 i, const F& add) const {
        if (m.half[i] > 1) throw std::invalid_argument("gene rail");
        if (RAILS == 1 && which < 2 && m.half[i] != which) return;
        const double y = double(m.Y[i]) / px, x = double(m.X[i]) / px;
        const i64 iy = static_cast<i64>(y), ix = static_cast<i64>(x);
        const i64 r = iy - r0, c = ix - c0;
        if (r < -1 || c < -1 || r >= H || c >= W) return;
        const i64 v = static_cast<i64>((y - double(iy)) * kPart + 0.5);
        const i64 u = static_cast<i64>((x - double(ix)) * kPart + 0.5);
        const i64 wm = m.has_w ? m.Wq[i] : 1;
        const i64 rail = RAILS == 2 ? m.half[i] : 0;
        add(r, c, rail, wm * (kPart - v) * (kPart - u));
        add(r, c + 1, rail, wm * (kPart - v) * u);
        add(r + 1, c, rail, wm * v * (kPart - u));
        add(r + 1, c + 1, rail, wm * v * u);
    }

    inline void deposit(i64* raw, i64 i) const {
        distribute(i, [&](i64 r, i64 c, i64 rail, i64 mass) {
            raw[(r + 1) * pitch + RAILS * (c + 1) + rail] += mass;
        });
    }

    Source(const Molecules& src, const Kernel& kern, Buffer& buf, i64 h, i64 w, i64 layers,
           i64 row, i64 col, double step, int select, i64 radius, int team,
           i64 first = 0, i64 end = kMaxIdx, const ZIndex* shared_z = nullptr)
        : m(src), k(kern), b(buf), H(h), W(w), L(layers), r0(row), c0(col),
          slots(diameter(L, radius)), pitch(prod(W + 2, RAILS)), size(prod(H + 2, pitch)),
          start(first), read(first), px(step), which(select), zidx(shared_z) {
        end = std::min(L, end);
        if (first < 0 || first >= end) throw std::invalid_argument("empty axial source");
        if (L == 1) {
            const i64 parts = septum_mt::effective_threads(team, m.n / size);
            b.counts.assign(static_cast<size_t>(prod(parts, size)), 0);
            septum_mt::slices(int(parts), 0, parts, [&](i64 first, i64 last) {
                for (i64 j = first; j < last; ++j) {
                    i64* p = b.counts.data() + size * j;
                    ranges(j * m.n / parts, (j + 1) * m.n / parts, [&](i64 i) { deposit(p, i); });
                }
            });
            for (i64 j = 1; j < parts; ++j) {
                const i64* p = b.counts.data() + size * j;
                for (i64 i = 0; i < size; ++i) b.counts[i] += p[i];
            }
            read = 1;
            return;
        }
        if (zidx != nullptr) {
            b.counts.resize(static_cast<size_t>(prod(slots, size)));
            return;
        }
        // A depth band includes all raw layers in its blur halo, but deposits
        // them only as the ring advances. Indices remain global on the ring.
        b.begin.assign(static_cast<size_t>(end - first + 1), 0);
        ranges(0, m.n, [&](i64 i) {
            const i64 z = m.Zl[i];
            if (z >= first && z < end) ++b.begin[z - first];
        });
        std::partial_sum(b.begin.begin(), b.begin.end(), b.begin.begin());
        b.ids.resize(static_cast<size_t>(b.begin.back()));
        ranges(0, m.n, [&](i64 i) {
            const i64 z = m.Zl[i];
            if (z >= first && z < end) b.ids[--b.begin[z - first]] = i;
        });
        b.counts.resize(static_cast<size_t>(prod(slots, size)));
    }

    inline i64* mass(i64 z) const noexcept { return b.counts.data() + (z % slots) * size; }
    void through(i64 z) {
        if (zidx != nullptr) {
            while (read <= z) {
                i64* p = mass(read);
                std::fill_n(p, size, 0);
                for (i64 j = zidx->begin[read]; j < zidx->begin[read + 1]; ++j) deposit(p, zidx->ids[j]);
                ++read;
            }
            return;
        }
        while (read <= z) {
            i64* p = mass(read);
            std::fill_n(p, size, 0);
            const i64 row = read - start;
            for (i64 j = b.begin[row]; j < b.begin[row + 1]; ++j) deposit(p, b.ids[j]);
            ++read;
        }
    }
};

template <int R>
FRONTIER_WIDE inline void lateral(Source<R>& a, double* __restrict__ S) {
    const auto& k = a.k;
    const i64 H = a.H, W = a.W * R, m = k.m();
    a.b.temp.resize(static_cast<size_t>(H * W));
    double* __restrict__ T = a.b.temp.data();
    for (i64 r = m; r < H - m; ++r) {
        double* t = T + r * W;
        const double* s = S + r * W;
        for (i64 c = 0; c < W; ++c) t[c] = k.k[0] * s[c];
        for (i64 j = 1; j <= m; ++j) {
            const double *u = s - j * W, *d = s + j * W;
            for (i64 c = 0; c < W; ++c) t[c] += k.k[j] * (u[c] + d[c]);
        }
    }
    for (i64 r = m; r < H - m; ++r) {
        const double* t = T + r * W;
        for (i64 c = R * m; c < W - R * m; ++c) S[r * W + c] = k.k[0] * t[c];
        for (i64 j = 1; j <= m; ++j) {
            for (i64 c = R * m; c < W - R * m; ++c) {
                S[r * W + c] += k.k[j] * (t[c - R * j] + t[c + R * j]);
            }
        }
    }
}

template <int R>
FRONTIER_WIDE inline void surface(Source<R>& a, i64 z, double* __restrict__ S) {
    const auto& k = a.k;
    const i64 H = a.H, W = a.W * R, extent = std::min(k.mz(), a.L - 1);
    a.through(std::min(z + extent, a.L - 1));
    for (i64 r = 0; r < H; ++r) {
        double* t = S + r * W;
        const i64 off = (r + 1) * a.pitch + R;
        const i64* center = a.mass(z) + off;
        for (i64 c = 0; c < W; ++c) t[c] = k.kz[0] * double(center[c]);
        for (i64 j = 1; j <= extent; ++j) {
            if (z >= j) {
                const i64* p = a.mass(z - j) + off;
                for (i64 c = 0; c < W; ++c) t[c] += k.kz[j] * double(p[c]);
            }
            if (z + j < a.L) {
                const i64* p = a.mass(z + j) + off;
                for (i64 c = 0; c < W; ++c) t[c] += k.kz[j] * double(p[c]);
            }
        }
    }
    lateral(a, S);
}

// Only nonzero raw sites can affect the axial convolution. Keep one
// dense scatter plane for exact integer deposition, and index each
// touched offset once per raw layer in a kernel-diameter ring. This
// avoids reading an entire double-rail image for each axial tap.
struct Columns {
    struct Term { i64 offset, mass; };
    Source<2>& a;
    i64 slots;
    std::vector<std::vector<Term>> window;
    std::vector<u8> active;

    explicit Columns(Source<2>& input) : a(input), slots(diameter(a.L, a.k.mz())) {
        if (a.L > 1) {
            window.resize(static_cast<size_t>(slots));
            active.resize(static_cast<size_t>(a.size));
            std::fill_n(a.b.counts.data(), a.size, i64(0));
        }
    }

    void through(i64 z) {
        i64* totals = a.b.counts.data();
        while (a.read <= z) {
            auto& layer = window[a.read % slots];
            layer.clear();
            const i64 row = a.read - a.start;
            for (i64 j = a.b.begin[row]; j < a.b.begin[row + 1]; ++j) {
                a.distribute(a.b.ids[j], [&](i64 r, i64 c, i64 rail, i64 mass) {
                    if (r < 0 || c < 0 || r >= a.H || c >= a.W || !mass) return;
                    const i64 t = 2 * (r * a.W + c) + rail;
                    if (!active[t]) {
                        layer.push_back({t, 0});
                        active[t] = 1;
                    }
                    totals[t] += mass;
                });
            }
            for (auto& p : layer) {
                p.mass = totals[p.offset];
                totals[p.offset] = 0;
                active[p.offset] = 0;
            }
            ++a.read;
        }
    }

    void sample(i64 z, double* __restrict__ s) {
        if (a.L == 1) {
            surface(a, z, s);
            return;
        }
        const i64 low = std::min(z, a.k.mz()), high = std::min(a.L - 1 - z, a.k.mz());
        through(z + high);
        std::fill_n(s, 2 * a.H * a.W, 0.);
        for (const auto& p : window[z % slots]) s[p.offset] = a.k.kz[0] * double(p.mass);
        auto tap = [&](i64 level, double f) {
            for (const auto& p : window[level % slots]) s[p.offset] += f * double(p.mass);
        };
        // Preserve center, lower, upper for every tap in exactly the
        // original order. Each offset appears at most once in a layer.
        for (i64 j = 1; j <= std::max(low, high); ++j) {
            if (j <= low) tap(z - j, a.k.kz[j]);
            if (j <= high) tap(z + j, a.k.kz[j]);
        }
        lateral(a, s);
    }
};

// --- Active-plane streaming depth_votes (exact match, O(mz) RAM) ---
FRONTIER_WIDE inline void cross_plane(Source<2>& a, i64 z, i64 step, i64 rows, i64 cols, double* out) {
    const i64 m = a.k.m(), W = 2 * a.W, o = step / 2;
    a.through(z);
    const i64* p = a.mass(z) + a.pitch + 2;
    const auto& k = a.k.k;
    a.b.temp.resize(static_cast<size_t>(W));
    double* row = a.b.temp.data();
    for (i64 y = 0; y < rows; ++y) {
        const i64* b = p + (m + o + y * step) * a.pitch;
        for (i64 j = 0; j < W; ++j) row[j] = k[0] * double(b[j]);
        for (i64 t = 1; t <= m; ++t) {
            const i64* lo = b - t * a.pitch;
            const i64* hi = b + t * a.pitch;
            for (i64 j = 0; j < W; ++j) row[j] += k[t] * double(lo[j] + hi[j]);
        }
        for (i64 x = 0; x < cols; ++x) {
            const double* v = row + 2 * (m + o + x * step);
            double u = k[0] * v[0], d = k[0] * v[1];
            for (i64 j = 1; j <= m; ++j) {
                u += k[j] * (v[-2 * j] + v[2 * j]);
                d += k[j] * (v[1 - 2 * j] + v[1 + 2 * j]);
            }
            out[2 * (y * cols + x)] = u;
            out[2 * (y * cols + x) + 1] = d;
        }
    }
}

inline void axial_ring(const Kernel& k, const double* p, i64 L, i64 cap, i64 n, i64 z, double* out) {
    const double* mid = p + (z % cap) * n;
    for (i64 i = 0; i < n; ++i) out[i] = k.kz[0] * mid[i];
    for (i64 j = 1; j <= std::min(k.mz(), L); ++j) {
        const double* lo = z >= j ? p + ((z - j) % cap) * n : nullptr;
        const double* hi = z + j < L ? p + ((z + j) % cap) * n : nullptr;
        if (lo && hi) {
            for (i64 i = 0; i < n; ++i) out[i] += k.kz[j] * (lo[i] + hi[i]);
        } else if (lo || hi) {
            const double* v = lo ? lo : hi;
            for (i64 i = 0; i < n; ++i) out[i] += k.kz[j] * v[i];
        }
    }
}

// Unsigned arithmetic for the strict depth comparisons. A coefficient is an
// integer over a power of two. The denominator for each axis cancels out.
namespace axial {

struct Integer {
    using Word = std::uint32_t;
    using Wide = std::uint64_t;
    std::vector<Word> digits;  // base 2^32, least significant word first

    Integer() = default;
    explicit Integer(Wide value, int shift = 0) {
        if (!value) return;
        digits.assign(shift / 32, 0);
        const int b = shift % 32;
        digits.push_back(Word(value << b));
        value >>= 32 - b;
        while (value) {
            digits.push_back(Word(value));
            value >>= 32;
        }
    }

    // Require distinct destination. Each step fits: (B-1)^2 + 2(B-1) = B^2-1.
    void add_product(const Integer& x, const Integer& y) {
        const auto& a = x.digits;
        const auto& b = y.digits;
        if (a.empty() || b.empty()) return;
        digits.resize(std::max(digits.size(), a.size() + b.size()) + 1, 0);
        for (size_t i = 0; i < a.size(); ++i) {
            Wide carry = 0;
            for (size_t j = 0; j < b.size(); ++j) {
                carry += Wide(a[i]) * b[j] + digits[i + j];
                digits[i + j] = Word(carry);
                carry >>= 32;
            }
            for (size_t k = i + b.size(); carry; ++k) {
                carry += digits[k];
                digits[k] = Word(carry);
                carry >>= 32;
            }
        }
        while (!digits.back()) digits.pop_back();  // the product was positive
    }

    friend Integer operator*(const Integer& x, const Integer& y) {
        Integer result;
        result.add_product(x, y);
        return result;
    }
    friend int compare(const Integer& a, const Integer& b) {
        if (a.digits.size() != b.digits.size()) return a.digits.size() > b.digits.size() ? 1 : -1;
        for (size_t k = a.digits.size(); k-- > 0; ) {
            if (a.digits[k] != b.digits[k]) return a.digits[k] > b.digits[k] ? 1 : -1;
        }
        return 0;
    }
};

inline std::vector<Integer> lift(const std::vector<double>& k) {
    int base = std::numeric_limits<double>::max_exponent;
    for (double v : k) {
        if (!std::isfinite(v) || v < 0.) throw std::invalid_argument("invalid depth kernel");
        int e;
        if (std::frexp(v, &e) != 0.) base = std::min(base, e);
    }
    std::vector<Integer> weights;
    for (double v : k) {
        int e;
        const double m = std::frexp(v, &e);
        weights.emplace_back(std::uint64_t(std::ldexp(m, std::numeric_limits<double>::digits)), e - base);
    }
    return weights;
}

struct Predicate {
    const std::vector<i64>& raw;
    const std::vector<Integer> kz;
    std::vector<Integer> xy;
    double factor;

    Predicate(const Kernel& k, const std::vector<i64>& mass) : raw(mass), kz(lift(k.kz)) {
        const auto axis = lift(k.k);
        for (const auto& a : axis) for (const auto& b : axis) xy.push_back(a * b);
        // At most N roundings per nonnegative summand, including both
        // operands of the product. If s=N*epsilon <= 1/8, (1+4s)(1-s)^3 > 1:
        // the two operand errors and the comparison multiplication fit.
        const double n = 2. * k.m() + 4. * k.mz() + 9.;
        const double s = n * std::numeric_limits<double>::epsilon();
        auto normal = [](double a) {
            // Every positive path contains at most four kernel factors.
            return a == 0. || (a <= 1. && 4 * std::ilogb(a) >= std::numeric_limits<double>::min_exponent);
        };
        factor = s <= 0.125 && std::all_of(k.k.begin(), k.k.end(), normal) &&
                 std::all_of(k.kz.begin(), k.kz.end(), normal) ? 1. + 4. * s : 0.;
    }

    // Bits denote possible strict signs; no positive input is rounded to zero.
    unsigned possible(double a, double b) const {
        if (a > factor * b) return 1;
        if (b > factor * a) return 2;
        return (a == 0. && b == 0.) ? 0 : 3;
    }

    int exact(Source<2>& a, i64 y, i64 x, i64 g, i64 center, i64 rad) const {
        const i64 m = a.k.m(), d = std::min(a.k.mz(), a.L - 1);
        Integer A[3], P[3];
        const i64 first = std::max<i64>(0, center - rad - d);
        const i64 last = std::min(a.L - 1, center + rad + d);
        // The ordinary blur only needs one integer plane. At the first
        // ambiguous comparison, replay the still-indexed raw halo once.
        // Later centers advance monotonically; the enlarged ring then
        // always retains every term through center +/- (rad + d).
        if (a.slots == 1) {
            a.slots = diameter(a.L, rad + d);
            a.b.counts.resize(static_cast<size_t>(prod(a.slots, a.size)));
            a.read = first;
            a.through(last);
        }
        for (i64 z = first; z <= last; ++z) {
            Integer local;
            const i64* p = a.mass(z) + (y + 1) * a.pitch + 2 * (x + 1) + g;
            for (i64 i = -m; i <= m; ++i) {
                const i64* row = p + i * a.pitch;
                for (i64 j = -m; j <= m; ++j) {
                    if (row[2 * j]) local.add_product(xy[std::abs(i) * (m + 1) + std::abs(j)], Integer(row[2 * j]));
                }
            }
            for (int b = 0; b < 3; ++b) {
                const i64 offset = std::abs(z - (center + (b - 1) * rad));
                if (offset <= d) {
                    A[b].add_product(local, kz[offset]);
                    P[b].add_product(Integer(raw[2 * z + g]), kz[offset]);
                }
            }
        }
        // Outside the field lies an empty layer.
        for (int b : {0, 2}) {
            const i64 z = center + (b - 1) * rad;
            if (z < 0 || z >= a.L) { A[b] = Integer(); P[b] = Integer(1); }
        }
        const int sign = compare(A[1], A[0]);
        if (sign == 0 || sign != compare(A[1], A[2])) return 0;
        for (int b : {0, 2}) if (sign != compare(A[1] * P[b], A[b] * P[1])) return 0;
        return sign;
    }
};
}  // namespace axial

inline py::tuple depth_votes_stream(
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, i64 step, i64 rad, i64 tile, int threads
) {
    const auto M = make_molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const auto K = make_kernel(k, kz);
    inspect(M, K, L, px, h, w, threads);
    if (step < 1 || rad < 1 || rad > kMaxIdx / 2 || tile < 1 ||
        K.m() > (kMaxIdx - 2) / 2 || tile > (kMaxIdx - 2 - 2 * K.m()) / step ||
        L > kMaxIdx / 2 || std::max(h, w) > kMaxIdx - step - K.m() - 1) {
        throw std::invalid_argument("invalid axial extent");
    }
    const i64 rows = 1 + (h - 1) / step, cols = 1 + (w - 1) / step, m = K.m();
    const i64 ny0 = 1 + (rows - 1) / tile, nx0 = 1 + (cols - 1) / tile;
    const i64 border = ((L - 1) / 2) % 2;
    std::array<i64, 4> total{};
    {
        py::gil_scoped_release go;
        std::vector<i64> mass(static_cast<size_t>(2 * L), 0);
        for (i64 i = 0; i < M.n; ++i) {
            if (M.half[i] > 1) throw std::invalid_argument("gene rail");
            const i64 w0 = M.has_w ? M.Wq[i] : 1;
            i64& bin = mass[2 * (L > 1 ? M.Zl[i] : 0) + M.half[i]];
            if (w0 < 0 || w0 > kMaxIdx - bin) throw std::invalid_argument("invalid depth mass");
            bin += w0;
        }
        const axial::Predicate pred(K, mass);
        std::vector<double> raw(mass.begin(), mass.end()), profile(mass.size());
        for (i64 z = 0; z < L; ++z) axial_ring(K, raw.data(), L, L, 2, z, profile.data() + 2 * z);
        const i64 n_xy = ny0 * nx0;
        const i64 n1 = diameter(L, K.mz()), n2 = diameter(L, rad);
        const i64 min_band = std::max<i64>(1, K.mz() + 1);
        const i64 z_chunks = (n_xy < threads && L >= 2 * min_band)
                                 ? std::min<i64>(1 + (threads - 1) / n_xy, L / min_band)
                                 : 1;
        const i64 n_tasks = n_xy * z_chunks;
        ZIndex shared_z;
        const ZIndex* zptr = nullptr;
        if (z_chunks > 1 && n_xy == 1) { shared_z.build(M, L); zptr = &shared_z; }
        std::vector<std::vector<std::array<i64, 3>>> chunk_votes(static_cast<size_t>(n_tasks));
        septum_mt::dynamic_pool(threads, n_tasks, [&](std::atomic<i64>& next) {
            Buffer b;
            std::vector<double> twoD, threeD, nothing;
            for (i64 task; (task = next.fetch_add(1)) < n_tasks;) {
                const i64 t = task / z_chunks, zc = task % z_chunks;
                const i64 y = (t / nx0) * tile, x = (t % nx0) * tile;
                const i64 ny_t = std::min(tile, rows - y), nx_t = std::min(tile, cols - x);
                const i64 H = step * ny_t + 2 * m, W = step * nx_t + 2 * m;
                const i64 top = y * step - m, left = x * step - m;
                if (!incident(M, px, top, left, H, W)) continue;
                const i64 z_a = (zc * L) / z_chunks;
                const i64 z_b = ((zc + 1) * L) / z_chunks;
                const i64 z3_lo = std::max<i64>(0, z_a - 2 * rad);
                const i64 z2_lo = std::max<i64>(0, z3_lo - K.mz());
                const i64 z2_hi = std::min<i64>(L, z_b + K.mz());
                Source<2> source(M, K, b, H, W, L, top, left, px, 2, 0, 1, z2_lo, z2_hi, zptr);
                const i64 n_sites = prod(2, prod(ny_t, nx_t));
                twoD.resize(static_cast<size_t>(prod(n1, n_sites)));
                threeD.resize(static_cast<size_t>(prod(n2, n_sites)));
                auto& votes = chunk_votes[static_cast<size_t>(task)];
                votes.assign(static_cast<size_t>(n_sites / 2), {});
                i64 known = z2_lo;
                // Every layer is asked, those at the ends against an empty layer outside.
                nothing.assign(static_cast<size_t>(n_sites), 0.0);
                for (i64 z = z3_lo; z < (z_b == L ? L + rad : z_b); ++z) {
                    const i64 upto = std::min(z + std::min(K.mz(), L - 1), L - 1);
                    while (known <= upto) {
                        cross_plane(source, known, step, ny_t, nx_t, twoD.data() + (known % n1) * n_sites);
                        ++known;
                    }
                    auto plane = [&](i64 idx) { return threeD.data() + (idx % n2) * n_sites; };
                    if (z < L) axial_ring(K, twoD.data(), L, n1, n_sites, z, plane(z));
                    if (z < z_a) continue;
                    const i64 center = z - rad;
                    if (center < 0 || center % 2 != border) continue;
                    const bool below = center >= rad, above = z < L;
                    const double *mid = plane(center), *lo = below ? plane(center - rad) : nothing.data(), *hi = above ? plane(z) : nothing.data();
                    auto sign = [&](i64 j) {
                        const i64 l = 2 * center + (j & 1);
                        const double c = mid[j], u = lo[j], d = hi[j], p = profile[l];
                        if (pred.factor) {
                            const auto a = pred.possible(c, u), b = pred.possible(c, d);
                            if (!(a & b)) return 0;
                            const auto f = pred.possible(c * (below ? profile[l - 2 * rad] : 1.0), u * p);
                            const auto t = pred.possible(c * (above ? profile[l + 2 * rad] : 1.0), d * p);
                            if (!(a & b & f & t)) return 0;
                            if ((a | b | f | t) == 1) return 1;
                            if ((a | b | f | t) == 2) return -1;
                        }
                        const i64 site = j / 2;
                        return pred.exact(source, m + step / 2 + step * (site / nx_t),
                                          m + step / 2 + step * (site % nx_t), j & 1, center, rad);
                    };
                    for (i64 j = 0; j < n_sites; j += 2) {
                        auto& a = votes[j / 2];
                        int u = sign(j), v = sign(j + 1);
                        if (u * v < 0) ++a[2];
                        else if (u > 0 && v > 0) ++a[0];
                        else if (u < 0 && v < 0) ++a[1];
                    }
                }
            }
        });
        for (i64 t = 0; t < n_xy; ++t) {
            const i64 y = (t / nx0) * tile, x = (t % nx0) * tile;
            const i64 ny_t = std::min(tile, rows - y), nx_t = std::min(tile, cols - x);
            const auto& v0 = chunk_votes[static_cast<size_t>(t * z_chunks)];
            if (v0.empty()) continue;
            for (i64 i = 0; i < ny_t; ++i) {
                for (i64 j = 0; j < nx_t; ++j) {
                    if ((y + i) * step + step / 2 >= h || (x + j) * step + step / 2 >= w) continue;
                    std::array<i64, 3> v{};
                    for (i64 zc = 0; zc < z_chunks; ++zc) {
                        const auto& cv = chunk_votes[static_cast<size_t>(t * z_chunks + zc)][static_cast<size_t>(i * nx_t + j)];
                        for (int q = 0; q < 3; ++q) v[q] += cv[q];
                    }
                    for (int q = 0; q < 3; ++q) total[q] += v[q];
                    total[3] += 2 * std::min(v[0], v[1]);
                }
            }
        }
    }
    return py::make_tuple(total[0], total[1], total[2], total[3]);
}

// --- Active-plane streaming 3D hill climb (O(mz) RAM, exact seam portal exits) ---
constexpr i64 kUnknown = std::numeric_limits<i64>::min();

struct Chart {
    i64 h, w, l, side, ny, nx, hw, tiles;
    Chart(i64 height, i64 width, i64 layers, i64 edge) : h(height), w(width), l(layers), side(edge) {
        if (side <= 0) throw std::invalid_argument("invalid tile");
        ny = 1 + (h - 1) / side;
        nx = 1 + (w - 1) / side;
        hw = prod(h, w);
        tiles = ny * nx;
    }
    inline i64 owner(i64 p) const {
        if (p < 0 || p >= hw * l) throw std::invalid_argument("bad start");
        return ((p % hw) / w / side) * nx + (p % w) / side;
    }
};

struct Patch {
    const Chart& g;
    i64 y, x, h, w, n;
    Patch(const Chart& chart, i64 t)
        : g(chart), y((t / g.nx) * g.side), x((t % g.nx) * g.side),
          h(std::min(g.h - y, g.side)), w(std::min(g.w - x, g.side)), n(h * w) {}
    inline i64 site(i64 p) const {
        const i64 r = (p % g.hw) / g.w - y, c = p % g.w - x;
        if (r < 0 || r >= h || c < 0 || c >= w) throw std::logic_error("bad internal link");
        return r * w + c;
    }
    inline i64 index(i64 z, i64 r, i64 c) const noexcept {
        return z * g.hw + (y + r) * g.w + (x + c);
    }
    inline i64 port(i64 z, i64 r, i64 c) const {
        const i64 offset = z * (2 * w + 2 * h);
        if (!r) return offset + c;
        if (r + 1 == h) return offset + w + c;
        if (!c) return offset + 2 * w + r;
        if (c + 1 == w) return offset + 2 * w + h + r;
        throw std::logic_error("non-portal seam entry");
    }
    inline i64 port(i64 p) const {
        const i64 a = site(p);
        return port(p / g.hw, a / w, a % w);
    }
};

struct Trace {
    const Patch& p;
    const double *mid, *lower, *upper;
    double dz;
    i64 pitch, z;
    i64* memo;
    const i64* behind;
    std::vector<i64>& path;

    i64 operator()(i64 j) const {
        constexpr int dy[8] = {0, 0, 1, -1, 1, 1, -1, -1};
        constexpr int dx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
        if (memo[j] != kUnknown) return memo[j];
        path.clear();
        i64 end = 0;
        for (;;) {
            if (memo[j] != kUnknown) { end = memo[j]; break; }
            if (i64(path.size()) >= p.n) throw std::logic_error("cycle in layer");
            path.push_back(j);
            const i64 r = j / p.w, c = j % p.w, offset = r * pitch + c;
            const double* a = mid + offset;
            const double v = *a;
            i64 y = r, x = c, level = z;
            double best = 0.0;
            for (int i = 0; i < 8; ++i) {
                const i64 yy = r + dy[i], xx = c + dx[i];
                if (yy + p.y < 0 || xx + p.x < 0 || yy + p.y >= p.g.h || xx + p.x >= p.g.w) continue;
                const double slope = (a[pitch * dy[i] + dx[i]] - v) * (i < 4 ? 1.0 : 0.7071067811865476);
                if (slope > best) { best = slope; y = yy; x = xx; }
            }
            if (lower) {
                const double slope = (lower[offset] - v) / dz;
                if (slope > best) { best = slope; level = z - 1; }
            }
            if (upper && (upper[offset] - v) / dz > best) { end = p.index(z + 1, r, c); break; }
            if (level < z) {
                const i64 last = behind[j];
                if (last == kUnknown) throw std::logic_error("missing lower path");
                if (last < z * p.g.hw) { end = last; break; }
                j = p.site(last);
                continue;
            }
            if (best <= 0.0) { end = p.index(z, r, c); break; }
            if (y < 0 || x < 0 || y >= p.h || x >= p.w) { end = ~p.index(z, y, x); break; }
            j = y * p.w + x;
        }
        for (i64 a : path) memo[a] = end;
        return end;
    }
};

struct Chain { i64 first = -1, last = -1; };
struct ClimbWork {
    Buffer buf;
    std::vector<i64> schedule, old, cur, path;
    std::vector<i32> req;
    std::vector<Chain> from, to;
};

inline void advance_tile(
    const Patch& p, const Molecules& m, const Kernel& k, int rail, double px, double dz,
    i64* output, i64 n, const std::vector<i32>& order, i64 first, i64 last,
    std::vector<i64>& boundary, ClimbWork& s, int team
) {
    const auto& g = p.g;
    const i64 halo = k.m() + 1, H = p.h + 2 * halo, W = p.w + 2 * halo, A = prod(H, W), L = g.l;
    if (!incident(m, px, p.y - halo, p.x - halo, H, W)) return;
    Source<1> input(m, k, s.buf, H, W, L, p.y - halo, p.x - halo, px, rail, k.mz(), team);
    const i64 slots = diameter(L, 1);
    s.buf.image.resize(static_cast<size_t>(prod(slots, A)));
    auto plane = [&](i64 z) { return s.buf.image.data() + A * (z % slots); };
    auto start_p = [&](i64 z) { return plane(z) + halo * W + halo; };
    surface(input, 0, plane(0));
    if (g.tiles > 1) {
        const i64 num = prod(L, 2 * (p.h + p.w));
        if (num > kMaxIdx - n) throw std::overflow_error("too many edge sites");
        boundary.assign(static_cast<size_t>(num), kUnknown);
    }
    if (L > 1) {
        s.from.assign(static_cast<size_t>(p.n), {});
        s.to.assign(static_cast<size_t>(p.n), {});
        s.schedule.assign(static_cast<size_t>(L + 1), 0);
        s.req.resize(static_cast<size_t>(last - first));
        for (i64 j = first; j < last; ++j) ++s.schedule[output[order[j]] / g.hw];
        std::partial_sum(s.schedule.begin(), s.schedule.end(), s.schedule.begin());
        for (i64 j = first; j < last; ++j) s.req[--s.schedule[output[order[j]] / g.hw]] = order[j];
    }
    auto slot = [&](i64 id) -> i64& { return id < n ? output[id] : boundary[id - n]; };
    for (i64 z = 0; z < L; ++z) {
        if (z + 1 < L) surface(input, z + 1, plane(z + 1));
        s.cur.assign(static_cast<size_t>(p.n), kUnknown);
        Trace trace{p, start_p(z), z ? start_p(z - 1) : nullptr, z + 1 < L ? start_p(z + 1) : nullptr,
                    dz, W, z, s.cur.data(), s.old.data(), s.path};
        auto send = [&](i64 j, const Chain& a) {
            const i64 end = trace(j);
            if (end < (z + 1) * g.hw) {
                for (i64 e = a.first;;) {
                    auto& cell = slot(e);
                    if (e == a.last) { cell = end; break; }
                    i64 follow = cell;
                    cell = end;
                    e = follow;
                }
            } else {
                auto& q = s.to[p.site(end)];
                if (q.first < 0) q = a;
                else { slot(q.last) = a.first; q.last = a.last; }
            }
        };
        if (z) {
            for (i64 j = 0; j < p.n; ++j) {
                auto& a = s.from[j];
                if (a.first >= 0) { send(j, a); a = Chain{}; }
            }
        }
        if (L > 1) {
            for (i64 q = s.schedule[z]; q < s.schedule[z + 1]; ++q) {
                const i64 id = s.req[q];
                send(p.site(output[id]), {id, id});
            }
        } else {
            for (i64 q = first; q < last; ++q) {
                const i64 id = order[q];
                send(p.site(output[id]), {id, id});
            }
        }
        if (g.tiles > 1) {
            auto edge = [&](i64 r, i64 c) {
                const i64 id = n + p.port(z, r, c);
                send(r * p.w + c, {id, id});
            };
            for (i64 c = 0; c < p.w; ++c) { edge(0, c); if (p.h > 1) edge(p.h - 1, c); }
            for (i64 r = 1; r + 1 < p.h; ++r) { edge(r, 0); if (p.w > 1) edge(r, p.w - 1); }
        }
        if (trace.upper) {
            for (i64 r = 0; r < p.h; ++r) {
                for (i64 c = 0; c < p.w; ++c) {
                    if (trace.mid[r * W + c] > trace.upper[r * W + c]) trace(r * p.w + c);
                }
            }
            s.from.swap(s.to);
            s.old.swap(s.cur);
        }
    }
}

inline void climb_stream_raw(
    i64* pos, i64 n, int which,
    const Molecules& M, const Kernel& K, double px, i64 h, i64 w, i64 L,
    double dz, i64 tile, int threads
) {
    if (!n) return;
    if (which < 0 || which > 2 || !(dz > 0.0) || !std::isfinite(dz) ||
        n >= std::numeric_limits<i32>::max() || K.m() > (kMaxIdx - 4) / 2 ||
        std::max(h, w) > kMaxIdx / 4 || std::max(h, w) > kMaxIdx - 2 * K.m() - 4) {
        throw std::invalid_argument("invalid path grid");
    }
    const Chart g(h, w, L, tile);
    std::vector<i64> count(static_cast<size_t>(g.tiles + 1), 0);
    std::vector<i32> order(static_cast<size_t>(n));
    for (i64 j = 0; j < n; ++j) ++count[g.owner(pos[j])];
    std::partial_sum(count.begin(), count.end(), count.begin());
    for (i64 j = 0; j < n; ++j) order[--count[g.owner(pos[j])]] = static_cast<i32>(j);
    std::vector<std::vector<i64>> exits(static_cast<size_t>(g.tiles));
    septum_mt::dynamic_pool(threads, g.tiles, [&](std::atomic<i64>& next) {
        ClimbWork tmp;
        for (i64 t; (t = next.fetch_add(1)) < g.tiles;) {
            const Patch p(g, t);
            advance_tile(p, M, K, which, px, dz, pos, n, order, count[t], count[t + 1],
                         exits[t], tmp, g.tiles == 1 ? threads : 1);
        }
    });
    i64 ports = 0;
    for (const auto& v : exits) {
        if (i64(v.size()) > kMaxIdx - ports) throw std::overflow_error("too many ports");
        ports += i64(v.size());
    }
    septum_mt::slices(threads, 0, n, [&](i64 first, i64 last) {
        for (i64 j = first; j < last; ++j) {
            i64& value = pos[j];
            i64 visited = 0;
            while (value < 0) {
                if (value == kUnknown || visited++ >= ports) throw std::logic_error("broken seam chain");
                const i64 p = ~value, t = g.owner(p);
                value = exits[t].empty() ? p : exits[t].at(Patch(g, t).port(p));
            }
        }
    });
}

inline void climb_stream(
    In<i64> at, int which,
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, double dz, i64 tile, int threads
) {
    const auto M = make_molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const auto K = make_kernel(k, kz);
    inspect(M, K, L, px, h, w, threads);
    if (at.ndim() != 1) throw std::invalid_argument("invalid at array");
    py::gil_scoped_release go;
    climb_stream_raw(at.mutable_data(), at.size(), which, M, K, px, h, w, L, dz, tile, threads);
}

inline void climb_pair_stream(
    In<i64> at, In<i64> extra, int which,
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, double dz, i64 tile, int threads
) {
    const auto M = make_molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const auto K = make_kernel(k, kz);
    inspect(M, K, L, px, h, w, threads);
    if (at.ndim() != 1 || extra.ndim() != 1) throw std::invalid_argument("invalid at/extra");
    const i64 n1 = at.size(), n2 = extra.size();
    py::gil_scoped_release go;
    if (n2 == 0) {
        climb_stream_raw(at.mutable_data(), n1, which, M, K, px, h, w, L, dz, tile, threads);
        return;
    }
    // Concatenate once so both molecule starts and peak starts share a single 3D active-plane pass!
    std::vector<i64> both(static_cast<size_t>(n1 + n2));
    std::copy_n(at.data(), n1, both.data());
    std::copy_n(extra.data(), n2, both.data() + n1);
    climb_stream_raw(both.data(), n1 + n2, which, M, K, px, h, w, L, dz, tile, threads);
    std::copy_n(both.data(), n1, at.mutable_data());
    std::copy_n(both.data() + n1, n2, extra.mutable_data());
}

} // namespace frontier3d
