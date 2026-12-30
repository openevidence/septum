// Portable C++20 field acceleration primitives: parallel float64 radix sort,
// exact hash occupancy & first-occurrence deduplication, bounding-box-pruned
// 2D/3D nearest-nucleus lookup, and single-cover perimeter-exit tiled hill climb.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "team.hpp"
#include "ground.hpp"
#include "rings.hpp"

namespace accel {

namespace py = pybind11;
using i32 = int32_t;
using i64 = int64_t;
using u32 = uint32_t;
using u64 = uint64_t;
using u8 = uint8_t;
template <class T>
using Buf = py::array_t<T, py::array::c_style>;

// --- Exact scalar support median (zero np.unique copy) ---
inline py::tuple distinct_median(Buf<double> ordered) {
    const i64 n = ordered.size();
    if (ordered.ndim() != 1 || n < 1) throw std::invalid_argument("need sorted non-empty axis");
    const double* x = ordered.data();
    i64 k = 1;
    double median = x[0];
    {
        py::gil_scoped_release go;
        for (i64 j = 1; j < n; ++j) k += (x[j] != x[j - 1]);
        const i64 a = (k - 1) / 2, b = k / 2;
        i64 z = 0;
        double u = x[0], v = x[0];
        for (i64 j = 1; j < n && z < b; ++j) {
            z += (x[j] != x[j - 1]);
            if (z == a) u = x[j];
            if (z == b) v = x[j];
        }
        median = 0.5 * (u + v);
    }
    return py::make_tuple(k, median);
}

// --- Parallel 8-pass LSB radix sort for finite float64 arrays ---
inline i32 f64_digit(double x, unsigned shift) {
    constexpr u64 sign = u64(1) << 63;
    const u64 bits = std::bit_cast<u64>(x);
    const u64 mon = bits ^ ((bits & sign) ? ~u64(0) : sign);
    return static_cast<i32>((mon >> shift) & u64(255));
}

inline py::array_t<double> radix_sort_f64(Buf<double> X, int nt) {
    if (X.ndim() != 1 || nt < 1) throw std::invalid_argument("invalid sort input");
    const i64 n = X.size();
    py::array_t<double> out(static_cast<py::ssize_t>(n));
    if (n == 0) return out;
    const double* x = X.data();
    double* y = out.mutable_data();
    {
        py::gil_scoped_release go;
        constexpr i32 bins = 256;
        septum_mt::Team team(septum_mt::effective_threads(nt, (n + bins - 1) / bins));
        const i64 m = team.size();
        std::vector<i64> offsets(static_cast<size_t>(bins * m));
        std::unique_ptr<double[]> tmp(new double[static_cast<size_t>(n)]);
        for (unsigned pass = 0; pass < 8; ++pass) {
            double* dest = (pass & 1) ? y : tmp.get();
            const unsigned shift = 8 * pass;
            team.each(n, [&](i64 lo, i64 hi, int k) {
                i64* f = offsets.data() + k * bins;
                std::fill(f, f + bins, 0);
                for (i64 j = lo; j < hi; ++j) ++f[f64_digit(x[j], shift)];
            });
            i64 first = 0;
            for (i32 r = 0; r < bins; ++r) {
                for (int k = 0; k < m; ++k) {
                    i64& t = offsets[k * bins + r];
                    const i64 begin = first;
                    first += t;
                    t = begin;
                }
            }
            team.each(n, [&](i64 lo, i64 hi, int k) {
                i64* p = offsets.data() + k * bins;
                for (i64 j = lo; j < hi; ++j) dest[p[f64_digit(x[j], shift)]++] = x[j];
            });
            x = dest;
        }
    }
    return out;
}

// --- Exact hash deduplication, occupied-cell median/dense-mask, and O(N) 1D gap check ---
inline u64 payload(double x) { return x == 0.0 ? 0 : std::bit_cast<u64>(x); }
inline u64 fold_hash(u64 h) {
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    h *= 0x94D049BB133111EBULL;
    return h ^ (h >> 31);
}

inline i32 check_xy_len(const Buf<double>& x, const Buf<double>& y) {
    if (x.ndim() != 1 || y.ndim() != 1 || x.size() != y.size() || x.size() >= std::numeric_limits<i32>::max()) {
        throw std::invalid_argument("invalid site lengths");
    }
    return static_cast<i32>(x.size());
}

inline py::array_t<bool> first_unique_xy(Buf<double> X, Buf<double> Y) {
    const i32 n = check_xy_len(X, Y);
    const double *x = X.data(), *y = Y.data();
    py::array_t<bool> unique(static_cast<py::ssize_t>(n));
    bool* ok = unique.mutable_data();
    const size_t size = std::bit_ceil<size_t>(static_cast<size_t>(n) + static_cast<size_t>(n) / 2 + 1);
    {
        py::gil_scoped_release go;
        std::vector<i32> index(size, -1);
        for (i32 j = 0; j < n; ++j) {
            size_t i = fold_hash(payload(x[j]) + std::rotl(payload(y[j]), 23)) & (size - 1);
            for (; index[i] >= 0; i = (i + 1) & (size - 1)) {
                const i32 q = index[i];
                if (x[j] == x[q] && y[j] == y[q]) break;
            }
            ok[j] = (index[i] < 0);
            if (ok[j]) index[i] = j;
        }
    }
    return unique;
}

struct OccEntry {
    u64 key;
    i32 first, count;
};

struct OccHistogram {
    std::vector<OccEntry> table;
    size_t size = 0;
    explicit OccHistogram(i32 n) : table(std::bit_ceil<size_t>(static_cast<size_t>(n) / 8 + 2)) {}
    OccEntry& slot(u64 key) {
        const size_t mask = table.size() - 1;
        size_t i = fold_hash(key) & mask;
        while (table[i].count && table[i].key != key) i = (i + 1) & mask;
        return table[i];
    }
    void add(u64 key, i32 index, bool* ok) {
        if (3 * size >= 2 * table.size()) {
            std::vector<OccEntry> old(table.size() * 2);
            old.swap(table);
            for (const auto& e : old) {
                if (e.count) slot(e.key) = e;
            }
        }
        auto& v = slot(key);
        if (v.count == 0) {
            ++size;
            v = {key, index, 1};
            if (ok) ok[index] = false;
        } else {
            ++v.count;
            if (ok) ok[index] = ok[v.first] = true;
        }
    }
    double median(i32 n) const {
        std::vector<i32> values;
        values.reserve(size);
        for (const auto& v : table) {
            if (v.count) values.push_back(v.count);
        }
        std::sort(values.begin(), values.end());
        i64 k = 0;
        i32 lo = -1;
        for (i32 v : values) {
            k += v;
            if (k > (n - 1) / 2 && lo < 0) lo = v;
            if (k > n / 2) return 0.5 * (static_cast<double>(lo) + v);
        }
        throw std::logic_error("occupancy median failed");
    }
};

inline py::object hash_occupancy_xy(Buf<double> X, Buf<double> Y, double side, bool tags) {
    const i32 n = check_xy_len(X, Y);
    const double *x = X.data(), *y = Y.data();
    if (n == 0 || !(side > 0.0)) throw std::invalid_argument("invalid occupancy input");
    py::array_t<bool> dense(static_cast<py::ssize_t>(tags ? n : 0));
    bool* ok = tags ? dense.mutable_data() : nullptr;
    bool valid = true;
    double result = 0.0;
    i64 count = 0;
    {
        py::gil_scoped_release go;
        OccHistogram hist(n);
        for (i32 i = 0; i < n; ++i) {
            const double ax = std::floor(x[i] / side), ay = std::floor(y[i] / side);
            if (!(ax >= -0x1p63 && ay >= -0x1p63 && ax < 0x1p63 && ay < 0x1p63)) {
                valid = false;
                break;
            }
            const u64 key = (static_cast<u64>(static_cast<i64>(ay)) * 0x9E3779B97F4A7C15ULL) ^
                            (static_cast<u64>(static_cast<i64>(ax)) + 0xBF58476D1CE4E5B9ULL);
            hist.add(key, i, ok);
        }
        if (valid) {
            count = static_cast<i64>(hist.size);
            if (!tags) result = hist.median(n);
        }
    }
    if (!valid) return py::none();
    return py::make_tuple(result, count, dense);
}

inline bool keys_injective(i64 height, i64 width) {
    if (height <= 0 || width <= 0) return false;
    constexpr u64 A = 0x9E3779B97F4A7C15ULL, B = 0xBF58476D1CE4E5B9ULL;
    if (static_cast<u64>(width - 1) > ~B) return false;
    const auto skip = std::bit_width(B ^ (B + static_cast<u64>(width - 1)));
    if (skip >= 64) return false;
    std::vector<u64> k(static_cast<size_t>(height));
    for (i64 i = 0; i < height; ++i) k[i] = (A * static_cast<u64>(i)) >> skip;
    std::sort(k.begin(), k.end());
    return std::adjacent_find(k.begin(), k.end()) == k.end();
}

inline py::object fast_occupancy_xy(Buf<double> X, Buf<double> Y, double side, bool tags, int nt) {
    const i64 n = check_xy_len(X, Y);
    const double *x = X.data(), *y = Y.data();
    if (n < 1 || !(side > 0.0) || nt < 1) throw std::invalid_argument("invalid grid occupancy");
    i64 width = 0, height = 0, nc = 0, workers = 0;
    {
        py::gil_scoped_release go;
        auto extent = [&](const double* v) {
            const auto [lo, hi] = std::minmax_element(v, v + n);
            if (!(*lo >= 0.0 && *hi / side < static_cast<double>(4 * n))) return i64(0);
            return static_cast<i64>(*hi / side) + 1;
        };
        width = extent(x);
        height = extent(y);
        if (width > 0 && height > 0 && height <= 2 * n && width <= 4 * n / height) {
            nc = width * height;
            if (keys_injective(height, width)) {
                workers = septum_mt::effective_threads(nt, std::min(n, 4 * n / nc));
            }
        }
    }
    if (!workers) return hash_occupancy_xy(X, Y, side, tags);
    py::array_t<bool> dense(static_cast<py::ssize_t>(tags ? n : 0));
    bool* ok = dense.mutable_data();
    double med = 0.0;
    i64 count = 0;
    {
        py::gil_scoped_release go;
        std::vector<i32> hist(static_cast<size_t>(workers * nc), 0);
        septum_mt::slices(static_cast<int>(workers), 0, workers, [&](i64 a, i64 b) {
            for (i64 l = a; l < b; ++l) {
                i32* vals = hist.data() + nc * l;
                const i64 i0 = n * l / workers, i1 = n * (l + 1) / workers;
                for (i64 i = i0; i < i1; ++i) {
                    const i64 col = static_cast<i64>(x[i] / side), row = static_cast<i64>(y[i] / side);
                    i32& cell = vals[row * width + col];
                    if (tags) cell = cell ? -1 : static_cast<i32>(i + 1);
                    else ++cell;
                }
            }
        });
        if (tags) {
            std::fill(ok, ok + n, true);
            for (i64 i = 0; i < nc; ++i) {
                i32 only = 0;
                for (i64 j = 0; j < workers; ++j) {
                    const i32 v = hist[i + j * nc];
                    if (v) only = only ? -1 : v;
                }
                if (only > 0) ok[only - 1] = false;
                count += (only != 0);
            }
        } else {
            for (i64 j = 1; j < workers; ++j) {
                for (i64 i = 0; i < nc; ++i) hist[i] += hist[j * nc + i];
            }
            for (i64 i = 0; i < nc; ++i) {
                if (hist[i]) hist[count++] = hist[i];
            }
            std::sort(hist.begin(), hist.begin() + count);
            i64 sum = 0, left = 0;
            for (i64 i = 0; i < count; ++i) {
                sum += hist[i];
                if (!left && sum > (n - 1) / 2) left = hist[i];
                if (sum > n / 2) {
                    med = 0.5 * static_cast<double>(left + hist[i]);
                    break;
                }
            }
        }
    }
    return py::make_tuple(med, count, dense);
}

inline bool axis_connected(Buf<double> values, double room) {
    const i64 n = values.size();
    if (values.ndim() != 1) throw std::invalid_argument("axis must be 1D");
    if (n < 2 || room <= 0.0) return true;
    const double* v = values.data();
    py::gil_scoped_release go;
    const auto [a, b] = std::minmax_element(v, v + n);
    const double span = *b - *a;
    if (span <= room) return true;
    if (!(span / room < static_cast<double>(n))) return false;
    const i64 k = static_cast<i64>(span / room) + 1;
    std::vector<double> low(static_cast<size_t>(k), std::numeric_limits<double>::infinity());
    std::vector<double> high(static_cast<size_t>(k), -std::numeric_limits<double>::infinity());
    for (i64 j = 0; j < n; ++j) {
        const double r = (v[j] - *a) / room;
        if (!(r >= 0.0 && r < static_cast<double>(k))) return false;
        const i64 i = static_cast<i64>(r);
        low[i] = std::min(low[i], v[j]);
        high[i] = std::max(high[i], v[j]);
    }
    double prev = *a;
    for (i64 i = 0; i < k; ++i) {
        if (low[i] <= high[i]) {
            if (low[i] - prev > room || high[i] - low[i] > room) return false;
            prev = high[i];
        }
    }
    return true;
}

// --- Bounding-box-pruned 2D/3D nearest-nucleus lookup (single & joint 2D+3D) ---
struct BestHit {
    double cost = std::numeric_limits<double>::infinity();
    i32 answer = -1;
    void offer(double d, i32 rank) {
        if (d < cost || (d == cost && rank < answer)) {
            cost = d;
            answer = rank;
        }
    }
    bool open(double bound) const { return answer < 0 || bound <= cost; }
};

struct BoxFrame {
    float x0, x1, y0, y1, z0, z1;
    i32 start, end;
    static double outside(double t, double lo, double hi) {
        return t < lo ? lo - t : (t > hi ? t - hi : 0.0);
    }
};

struct NucCatalog {
    const float *x, *y, *z;
    const i32* label;
    const i64* start;
    const i64 n, nx, ny;
    const double side;
    std::vector<i32> lookup;
    std::vector<BoxFrame> blocks;
    std::vector<i32> ids;

    NucCatalog(const float* u, const float* v, const float* height, const i32* labs, const i64* first,
               i64 size, i64 width, i64 rows, double unit)
        : x(u), y(v), z(height), label(labs), start(first),
          n(size), nx(width), ny(rows), side(unit), lookup(static_cast<size_t>(width * rows), -1) {}

    void index(int nt) {
        const i64 nc = nx * ny;
        const size_t occupied = static_cast<size_t>(std::count_if(label, label + n, [](i32 q) { return q >= 0; }));
        blocks.reserve(std::min<size_t>(occupied, static_cast<size_t>(nc)));
        i64 count = 0;
        for (i64 j = 0; j < nc; ++j) {
            const i64 begin = count;
            for (i64 t = start[j]; t < start[j + 1]; ++t) count += (label[t] >= 0);
            if (count == begin) continue;
            lookup[j] = static_cast<i32>(blocks.size());
            blocks.push_back({0.f, 0.f, 0.f, 0.f, 0.f, 0.f, static_cast<i32>(begin), static_cast<i32>(count)});
        }
        ids.resize(static_cast<size_t>(count));
        auto less = [&](i32 a, i32 b) {
            if (x[a] != x[b]) return x[a] < x[b];
            if (y[a] != y[b]) return y[a] < y[b];
            if (z && z[a] != z[b]) return z[a] < z[b];
            if (label[a] != label[b]) return label[a] < label[b];
            return a < b;
        };
        auto same = [&](i32 a, i32 b) { return x[a] == x[b] && y[a] == y[b] && (!z || z[a] == z[b]); };
        septum_mt::slices(nt, 0, nc, [&](i64 lo, i64 hi) {
            for (i64 j = lo; j < hi; ++j) {
                if (lookup[j] < 0) continue;
                auto& box = blocks[lookup[j]];
                i32 p = box.start;
                if (p == box.end) continue;
                for (i64 q = start[j]; q < start[j + 1]; ++q) {
                    if (label[q] >= 0) ids[p++] = static_cast<i32>(q);
                }
                std::sort(ids.begin() + box.start, ids.begin() + box.end, less);
                i32 k = box.start, t = ids[k];
                box.x0 = x[t];
                box.x1 = x[ids[p - 1]];
                box.y0 = box.y1 = y[t];
                box.z0 = box.z1 = z ? z[t] : 0.f;
                for (i32 q = k; q < p;) {
                    const i32 i = ids[q];
                    i32 end = q + 1;
                    while (end < p && same(ids[end], i)) ++end;
                    ids[k++] = i;
                    if (q + 1 < end) ids[k++] = ids[q + 1];
                    box.y0 = std::min(box.y0, y[i]);
                    box.y1 = std::max(box.y1, y[i]);
                    if (z) {
                        box.z0 = std::min(box.z0, z[i]);
                        box.z1 = std::max(box.z1, z[i]);
                    }
                    q = end;
                }
                box.end = k;
            }
        });
    }

    template <bool planar, bool spatial>
    std::pair<BestHit, BestHit> query(i32 i) const {
        BestHit a, b;
        if (ids.size() <= static_cast<size_t>(label[i] >= 0)) return {a, b};
        const double px = x[i], py = y[i], zval = spatial ? z[i] : 0.0;
        const i64 u = std::clamp<i64>(static_cast<i64>(px / side), 0, nx - 1);
        const i64 v = std::clamp<i64>(static_cast<i64>(py / side), 0, ny - 1);
        const i64 far = std::max(nx, ny);
        for (i64 r = 0; r <= far; ++r) {
            const double dist = static_cast<double>(r - 1) * side, lower = dist * dist;
            const bool A = planar && (!r || a.open(lower));
            const bool B = spatial && (!r || b.open(lower));
            if (!A && !B) break;
            auto look = [&](i64 row, i64 col) {
                const i32 local = lookup[row * nx + col];
                if (local < 0) return;
                const auto& box = blocks[local];
                const double dx = BoxFrame::outside(px, box.x0, box.x1);
                const double dy = BoxFrame::outside(py, box.y0, box.y1);
                const double dz = spatial ? BoxFrame::outside(zval, box.z0, box.z1) : 0.0;
                const double lb = dx * dx + dy * dy;
                if ((!A || lb > a.cost) && (!B || lb + dz * dz > b.cost)) return;
                for (i32 j = box.start; j < box.end; ++j) {
                    const i32 q = ids[j];
                    if (q == i) continue;
                    const double ex = static_cast<double>(x[q]) - px;
                    const double ey = static_cast<double>(y[q]) - py;
                    const double cost = ex * ex + ey * ey;
                    if (A) a.offer(cost, label[q]);
                    if (B) {
                        const double ez = static_cast<double>(z[q]) - zval;
                        b.offer(cost + ez * ez, label[q]);
                    }
                }
            };
            for (i64 yb = std::max<i64>(0, v - r); yb <= std::min(ny - 1, v + r); ++yb) {
                if (yb == v - r || yb == v + r) {
                    for (i64 xa = std::max<i64>(0, u - r); xa <= std::min(nx - 1, u + r); ++xa) look(yb, xa);
                } else {
                    if (u - r >= 0) look(yb, u - r);
                    if (u + r < nx) look(yb, u + r);
                }
            }
        }
        return {a, b};
    }
};


// --- Exact bottom-up bounding-box quadtree 2D/3D nearest-nucleus lookup ---
// Bounds are formed strictly from real candidate coordinates with exterior
// strip certificates; 100% bit-exact (including self-exclusion and label ties).
struct NearCand {
    double d = std::numeric_limits<double>::infinity();
    i32 label = -1;
    inline bool before(const NearCand& v) const noexcept {
        return d < v.d || (d == v.d && label < v.label);
    }
};

template <int DIM>
struct NearBox {
    float lo[DIM]{}, hi[DIM]{};
    i32 least = -1, most = -1;
    inline void point(const float* const* xyz, i32 j, i32 lbl) noexcept {
        if (least < 0) {
            for (int d = 0; d < DIM; ++d) lo[d] = hi[d] = xyz[d][j];
            least = most = lbl;
            return;
        }
        if (lbl < least) least = lbl;
        if (lbl > most) most = lbl;
        for (int d = 0; d < DIM; ++d) {
            if (xyz[d][j] < lo[d]) lo[d] = xyz[d][j];
            if (xyz[d][j] > hi[d]) hi[d] = xyz[d][j];
        }
    }
    inline void cover(const NearBox& a) noexcept {
        if (a.least < 0) return;
        if (least < 0) { *this = a; return; }
        if (a.least < least) least = a.least;
        if (a.most > most) most = a.most;
        for (int d = 0; d < DIM; ++d) {
            if (a.lo[d] < lo[d]) lo[d] = a.lo[d];
            if (a.hi[d] > hi[d]) hi[d] = a.hi[d];
        }
    }
    template <int QDIM>
    inline NearCand bound(const double* q) const noexcept {
        double val = 0.0;
        for (int d = 0; d < QDIM; ++d) {
            const double delta = std::max({0.0, double(lo[d]) - q[d], q[d] - double(hi[d])});
            val += delta * delta;
        }
        return {val, least};
    }
};

struct NearOutside {
    i64 size;
    std::vector<float> left, right;
    static constexpr float finf = std::numeric_limits<float>::infinity();
    explicit NearOutside(i64 n)
        : size(n), left(static_cast<size_t>(n + 1), -finf), right(static_cast<size_t>(n + 1), finf) {}
    inline void mark(i64 i, float lo, float hi) noexcept {
        if (hi > left[i + 1]) left[i + 1] = hi;
        if (lo < right[i]) right[i] = lo;
    }
    inline void accumulate() noexcept {
        for (i64 j = 1; j < size; ++j) {
            if (left[j] > left[j + 1]) left[j + 1] = left[j];
            if (right[size - j] < right[size - j - 1]) right[size - j - 1] = right[size - j];
        }
    }
    inline double gap(i64 i, double q) const noexcept {
        return std::max(0.0, std::min(q - double(left[i]), double(right[i + 1]) - q));
    }
};

template <int DIM>
struct NearLevel {
    i64 nx, ny;
    std::vector<NearBox<DIM>> box;
    NearOutside x, y;
    NearLevel(i64 w, i64 h) : nx(w), ny(h), box(static_cast<size_t>(w * h)), x(w), y(h) {}
    void finalize() {
        for (i64 j = 0; j < ny; ++j) {
            for (i64 i = 0; i < nx; ++i) {
                const auto& b = box[j * nx + i];
                if (b.least < 0) continue;
                x.mark(i, b.lo[0], b.hi[0]);
                y.mark(j, b.lo[1], b.hi[1]);
            }
        }
        x.accumulate();
        y.accumulate();
    }
};

template <int DIM>
struct
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
NearTree {
    const float* const coord[3];
    const i32* label;
    const i64* start;
    i64 nx, ny;
    std::vector<i32> row;
    std::vector<i64> slot;
    std::vector<NearLevel<DIM>> stack;

    NearTree(const float* x, const float* y, const float* z, const i32* codes, i64 n,
             const i64* offsets, i64 w, i64 h)
        : coord{x, y, z}, label(codes), start(offsets), nx(w), ny(h) {
        i64 eligible = 0;
        for (i64 i = 0; i < n; ++i) if (codes[i] >= 0) ++eligible;
        if (!eligible) return;
        row.reserve(static_cast<size_t>(eligible));
        slot.resize(static_cast<size_t>(w * h + 1), 0);
        stack.emplace_back(w, h);
        for (i64 a = 0; a < w * h; ++a) {
            auto& bx = stack[0].box[a];
            for (i64 i = start[a]; i < start[a + 1]; ++i) {
                if (codes[i] < 0) continue;
                row.push_back(static_cast<i32>(i));
                bx.point(coord, static_cast<i32>(i), label[i]);
            }
            slot[a + 1] = static_cast<i64>(row.size());
        }
        while (w > 1 || h > 1) {
            stack.back().finalize();
            w = 1 + (w - 1) / 2;
            h = 1 + (h - 1) / 2;
            stack.emplace_back(w, h);
            const auto& child = stack[stack.size() - 2];
            auto& parent = stack.back();
            for (i64 r = 0; r < child.ny; ++r) {
                for (i64 c = 0; c < child.nx; ++c) {
                    parent.box[(r / 2) * w + (c / 2)].cover(child.box[r * child.nx + c]);
                }
            }
        }
    }

    template <int QDIM>
    struct Query {
        const NearTree& tree;
        i32 i, avoid;
        double q[QDIM];
        NearCand ans;
        Query(const NearTree& t, i32 idx, i32 besides = -1) : tree(t), i(idx), avoid(besides) {
            for (int d = 0; d < QDIM; ++d) q[d] = double(tree.coord[d][i]);
        }
        Query(const NearTree& t, double qx, double qy, double qz = 0.0) : tree(t), i(-1), avoid(-1) {
            q[0] = qx;
            q[1] = qy;
            if constexpr (QDIM == 3) q[2] = qz;
        }
        void leaf(i64 group) noexcept {
            for (i64 ix = tree.slot[group]; ix < tree.slot[group + 1]; ++ix) {
                const i32 j = tree.row[ix];
                if (j == i || tree.label[j] == avoid) continue;
                double val = 0.0;
                for (int d = 0; d < QDIM; ++d) {
                    const double delta = double(tree.coord[d][j]) - q[d];
                    val += delta * delta;
                }
                NearCand a{val, tree.label[j]};
                if (a.before(ans)) {
                    ans = a;
                    if (a.d == 0.0 && a.label == tree.stack[0].box[group].least) return;
                }
            }
        }
        void children(i64 x, i64 y, int level, i64 skip) noexcept {
            const auto& view = tree.stack[level];
            struct Entry { NearCand a; i64 k; };
            Entry order[4];
            int n = 0;
            const i64 y1 = std::min(y * 2 + 2, view.ny);
            const i64 x1 = std::min(x * 2 + 2, view.nx);
            for (i64 j = y * 2; j < y1; ++j) {
                for (i64 c = x * 2; c < x1; ++c) {
                    const i64 k = j * view.nx + c;
                    if (k == skip) continue;
                    const auto& b = view.box[k];
                    if (b.least < 0 || (b.least == avoid && b.most == avoid)) continue;
                    const auto a = b.template bound<QDIM>(q);
                    if (!a.before(ans)) continue;
                    int m = n++;
                    while (m > 0 && a.before(order[m - 1].a)) {
                        order[m] = order[m - 1];
                        --m;
                    }
                    order[m] = {a, k};
                }
            }
            for (int j = 0; j < n && order[j].a.before(ans); ++j) {
                const i64 k = order[j].k;
                if (level) children(k % view.nx, k / view.nx, level - 1, -1);
                else leaf(k);
            }
        }
        NearCand ascend(i64 x, i64 y) noexcept {
            leaf(y * tree.nx + x);
            for (int j = 0; j < static_cast<int>(tree.stack.size()) - 1; ++j) {
                const auto& lvl = tree.stack[j];
                const double gap = std::min(lvl.x.gap(x, q[0]), lvl.y.gap(y, q[1]));
                if (gap * gap > ans.d) break;
                const i64 k = y * lvl.nx + x;
                x /= 2;
                y /= 2;
                children(x, y, j, k);
            }
            return ans;
        }
    };

    void run(i64 n, const bool* live, bool other, bool joint, bool keep,
             float* d_out, i32* w_out, float* p_out, i32* aux_out,
             std::atomic<i64>& match2, std::atomic<i64>& match3, int nt) const {
        constexpr i64 span = 4096;
        septum_mt::dynamic_pool(nt, (n + span - 1) / span, [&](std::atomic<i64>& next) {
            i64 h2 = 0, h3 = 0;
            for (i64 a; (a = next.fetch_add(1) * span) < n;) {
                i64 group = static_cast<i64>(std::upper_bound(start, start + nx * ny + 1, a) - start) - 1;
                const i64 stop = std::min(n, a + span);
                while (a < stop) {
                    const i64 gx = group % nx, gy = group / nx;
                    const i64 high = std::min(stop, start[group + 1]);
                    while (a < high) {
                        NearCand t2, t3;
                        if (label[a] >= 0 && !other) {
                            t2 = t3 = {0.0, label[a]};
                        } else if (live[a] && !row.empty()) {
                            if (joint) {
                                t2 = Query<2>(*this, static_cast<i32>(a)).ascend(gx, gy);
                                t3 = Query<DIM>(*this, static_cast<i32>(a)).ascend(gx, gy);
                            } else {
                                t3 = Query<DIM>(*this, static_cast<i32>(a)).ascend(gx, gy);
                            }
                        }
                        if (keep) {
                            d_out[a] = static_cast<float>(t3.d);
                            w_out[a] = t3.label;
                        }
                        if (joint) {
                            if (keep) {
                                p_out[a] = static_cast<float>(t2.d);
                                aux_out[a] = t2.label;
                            }
                            if (label[a] >= 0 && live[a]) {
                                h2 += (t2.label == label[a]);
                                h3 += (t3.label == label[a]);
                            }
                        }
                        ++a;
                    }
                    ++group;
                }
            }
            match2.fetch_add(h2, std::memory_order_relaxed);
            match3.fetch_add(h3, std::memory_order_relaxed);
        });
    }

    // The nearest nucleus besides besides[a], for every live molecule that has one.
    void next(i64 n, const bool* live, const i32* besides, float* d_out, i32* w_out, int nt) const {
        constexpr i64 span = 4096;
        septum_mt::dynamic_pool(nt, (n + span - 1) / span, [&](std::atomic<i64>& next) {
            for (i64 a; (a = next.fetch_add(1) * span) < n;) {
                i64 group = static_cast<i64>(std::upper_bound(start, start + nx * ny + 1, a) - start) - 1;
                for (const i64 stop = std::min(n, a + span); a < stop; ++a) {
                    while (a >= start[group + 1]) ++group;
                    NearCand hit;
                    if (live[a] && besides[a] >= 0 && !row.empty()) {
                        hit = Query<DIM>(*this, static_cast<i32>(a), besides[a]).ascend(group % nx, group / nx);
                    }
                    d_out[a] = static_cast<float>(hit.d);
                    w_out[a] = hit.label;
                }
            }
        });
    }

    void places_rings(double Lx, double Ly, double zmin, double tall, double step, double side,
                      i64 far_max, const ground::Ground& gone, double* out, int nt) const {
        const i64 n_bins = far_max + 1;
        std::fill(out, out + n_bins, 0.0);
        if (row.empty()) return;
        const double n_tot = static_cast<double>(start[nx * ny]);
        double pitch = septum_rings::pitch(Lx, Ly, tall, step, n_tot);
        double inner = 0.0;
        double outer = 16.0 * pitch;
        i64 finest = 0;
        const double inv_side = 1.0 / side;
        const float step_f = static_cast<float>(step);
        const float far_f = static_cast<float>(far_max);
        std::vector<uint8_t> near, tmp;
        std::vector<i64> r_idx, c_idx, gx_col;
        std::vector<double> x_d_vec;
        std::vector<float> x_f_vec, z_f_vec;

        for (;;) {
            const i64 rows = std::max<i64>(1, static_cast<i64>(Ly / pitch));
            const i64 cols = std::max<i64>(1, static_cast<i64>(Lx / pitch));
            const i64 planes = (DIM == 3) ? std::max<i64>(1, static_cast<i64>(tall / pitch)) : 1;
            if (!finest) finest = rows * cols * planes;
            const double dy = Ly / static_cast<double>(rows);
            const double dx = Lx / static_cast<double>(cols);

            const i64 nh = static_cast<i64>(Ly / outer) + 3;
            const i64 nw = static_cast<i64>(Lx / outer) + 3;
            near.assign(static_cast<size_t>(nh * nw), 0);
            for (i32 idx : row) {
                const i64 nr = static_cast<i64>(double(coord[1][idx]) / outer) + 1;
                const i64 nc = static_cast<i64>(double(coord[0][idx]) / outer) + 1;
                if (nr >= 0 && nr < nh && nc >= 0 && nc < nw) {
                    near[static_cast<size_t>(nr * nw + nc)] = 1;
                }
            }
            tmp = near;
            for (i64 r = 0; r < nh; ++r) {
                for (i64 c = 0; c < nw; ++c) {
                    uint8_t v = tmp[static_cast<size_t>(r * nw + c)];
                    if (r > 0) v |= tmp[static_cast<size_t>((r - 1) * nw + c)];
                    if (r + 1 < nh) v |= tmp[static_cast<size_t>((r + 1) * nw + c)];
                    near[static_cast<size_t>(r * nw + c)] = v;
                }
            }
            tmp = near;
            for (i64 r = 0; r < nh; ++r) {
                for (i64 c = 0; c < nw; ++c) {
                    uint8_t v = tmp[static_cast<size_t>(r * nw + c)];
                    if (c > 0) v |= tmp[static_cast<size_t>(r * nw + (c - 1))];
                    if (c + 1 < nw) v |= tmp[static_cast<size_t>(r * nw + (c + 1))];
                    near[static_cast<size_t>(r * nw + c)] = v;
                }
            }

            r_idx.resize(static_cast<size_t>(rows));
            for (i64 i = 0; i < rows; ++i) {
                r_idx[static_cast<size_t>(i)] = static_cast<i64>(((double(i) + 0.5) * dy) / outer) + 1;
            }
            c_idx.resize(static_cast<size_t>(cols));
            x_d_vec.resize(static_cast<size_t>(cols));
            x_f_vec.resize(static_cast<size_t>(cols));
            gx_col.resize(static_cast<size_t>(cols));
            for (i64 j = 0; j < cols; ++j) {
                const double xd = (double(j) + 0.5) * dx;
                const float xf = static_cast<float>(xd);
                x_d_vec[static_cast<size_t>(j)] = xd;
                x_f_vec[static_cast<size_t>(j)] = xf;
                c_idx[static_cast<size_t>(j)] = static_cast<i64>(xd / outer) + 1;
                gx_col[static_cast<size_t>(j)] = std::clamp<i64>(static_cast<i64>(std::floor(double(xf) * inv_side)), 0, nx - 1);
            }
            if constexpr (DIM == 3) {
                z_f_vec.resize(static_cast<size_t>(planes));
                const double dz = tall / static_cast<double>(planes);
                for (i64 k = 0; k < planes; ++k) {
                    z_f_vec[static_cast<size_t>(k)] = static_cast<float>(zmin + (double(k) + 0.5) * dz);
                }
            }

            const float inner_f = static_cast<float>(inner);
            const float outer_f = static_cast<float>(outer);
            const bool has_gone = !gone.sheets.empty();
            std::atomic<bool> left{false};
            const int n_workers = std::max(1, std::min<int>(nt, static_cast<int>(rows)));
            std::vector<std::vector<i64>> tl_bins(static_cast<size_t>(n_workers), std::vector<i64>(static_cast<size_t>(n_bins), 0));
            const i64 row_span = std::max<i64>(1, std::min<i64>(64, (rows + n_workers * 4 - 1) / (n_workers * 4)));
            std::atomic<int> worker_seq{0};

            septum_mt::dynamic_pool(n_workers, (rows + row_span - 1) / row_span, [&](std::atomic<i64>& next) {
                const int wid = worker_seq.fetch_add(1, std::memory_order_relaxed);
                i64* bins = tl_bins[static_cast<size_t>(wid)].data();
                bool local_left = false;
                for (i64 r0; (r0 = next.fetch_add(1) * row_span) < rows;) {
                    const i64 r1 = std::min(rows, r0 + row_span);
                    for (i64 i = r0; i < r1; ++i) {
                        const double yd = (double(i) + 0.5) * dy;
                        const float yf = static_cast<float>(yd);
                        const i64 gy = std::clamp<i64>(static_cast<i64>(std::floor(double(yf) * inv_side)), 0, ny - 1);
                        const uint8_t* near_row = near.data() + static_cast<size_t>(r_idx[static_cast<size_t>(i)] * nw);
                        for (i64 j = 0; j < cols; ++j) {
                            if (!near_row[static_cast<size_t>(c_idx[static_cast<size_t>(j)])]) {
                                local_left = true;
                                continue;
                            }
                            if (has_gone && gone.holds(yd, x_d_vec[static_cast<size_t>(j)])) continue;
                            const double qx = double(x_f_vec[static_cast<size_t>(j)]);
                            const double qy = double(yf);
                            const i64 gx = gx_col[static_cast<size_t>(j)];
                            if constexpr (DIM == 3) {
                                for (i64 k = 0; k < planes; ++k) {
                                    const NearCand hit = Query<3>(*this, qx, qy, double(z_f_vec[static_cast<size_t>(k)])).ascend(gx, gy);
                                    const float far = std::sqrt(std::max(static_cast<float>(hit.d), 0.0f));
                                    if (far > outer_f) {
                                        local_left = true;
                                    } else if (inner == 0.0 || far > inner_f) {
                                        const i64 b = static_cast<i64>(std::min(far / step_f, far_f));
                                        ++bins[b];
                                    }
                                }
                            } else {
                                const NearCand hit = Query<2>(*this, qx, qy).ascend(gx, gy);
                                const float far = std::sqrt(std::max(static_cast<float>(hit.d), 0.0f));
                                if (far > outer_f) {
                                    local_left = true;
                                } else if (inner == 0.0 || far > inner_f) {
                                    const i64 b = static_cast<i64>(std::min(far / step_f, far_f));
                                    ++bins[b];
                                }
                            }
                        }
                    }
                }
                if (local_left) left.store(true, std::memory_order_relaxed);
            });

            const double scale = static_cast<double>(finest) / static_cast<double>(rows * cols * planes);
            for (i64 b = 0; b < n_bins; ++b) {
                i64 tot = 0;
                for (int w = 0; w < n_workers; ++w) tot += tl_bins[static_cast<size_t>(w)][static_cast<size_t>(b)];
                if (tot) out[b] += static_cast<double>(tot) * scale;
            }
            if (!left.load(std::memory_order_relaxed) || outer > Lx + Ly + tall) {
                return;
            }
            pitch *= 2.0;
            inner = outer;
            outer *= 2.0;
        }
    }
};

inline py::tuple nearest_visit(
    Buf<float> X, Buf<float> Y, Buf<float> Z, Buf<i32> ids, Buf<bool> live,
    Buf<i64> start, double side, i64 nx, i64 ny, bool other, int nt, bool joint, bool keep
) {
    const i64 n = X.size();
    const bool has_z = (n > 0 && Z.size() == n);
    if (X.ndim() != 1 || Y.ndim() != 1 || n != Y.size() || ids.size() != n || live.size() != n ||
        (Z.size() != 0 && Z.size() != n) || (joint && !has_z) || !(side > 0.0) || !std::isfinite(side) ||
        n >= std::numeric_limits<i32>::max() || start.ndim() != 1 || nx <= 0 || ny <= 0 ||
        nx > (std::numeric_limits<i64>::max() - 1) / ny || start.size() != nx * ny + 1 ||
        start.data()[nx * ny] != n || start.data()[0] != 0 ||
        !std::is_sorted(start.data(), start.data() + start.size()) || nt < 1) {
        throw std::invalid_argument("invalid nearest_visit support");
    }
    py::array_t<float> dist(static_cast<py::ssize_t>(keep ? n : 0)), flat(static_cast<py::ssize_t>(joint && keep ? n : 0));
    py::array_t<i32> who(static_cast<py::ssize_t>(keep ? n : 0)), other_id(static_cast<py::ssize_t>(joint && keep ? n : 0));
    float *d = dist.mutable_data(), *p = flat.mutable_data();
    i32 *out = who.mutable_data(), *aux = other_id.mutable_data();
    const i32* label = ids.data();
    const bool* active = live.data();
    std::atomic<i64> match2(0), match3(0);
    {
        py::gil_scoped_release go;
        if (n > 0) {
            if (has_z) {
                NearTree<3>(X.data(), Y.data(), Z.data(), label, n, start.data(), nx, ny)
                    .run(n, active, other, joint, keep, d, out, p, aux, match2, match3, nt);
            } else {
                // Parallel flat 2D cell-box scan (zero quadtree build overhead, 100% bit-identical to NearTree<2>!)
                NucCatalog lib(X.data(), Y.data(), nullptr, label, start.data(), n, nx, ny, side);
                lib.index(nt);
                constexpr i64 span = 4096;
                septum_mt::dynamic_pool(nt, (n + span - 1) / span, [&](std::atomic<i64>& next) {
                    for (i64 a; (a = next.fetch_add(1) * span) < n;) {
                        for (i32 i = static_cast<i32>(a); i < std::min(n, a + span); ++i) {
                            BestHit hit;
                            if (label[i] >= 0 && !other) hit = {0.0, label[i]};
                            else if (active[i]) hit = lib.query<true, false>(i).first;
                            if (keep) {
                                d[i] = static_cast<float>(hit.cost);
                                out[i] = hit.answer;
                            }
                        }
                    }
                });
            }
        }
    }
    if (joint) return py::make_tuple(dist, who, flat, other_id, match2.load(), match3.load());
    return py::make_tuple(dist, who);
}

inline py::tuple next_nearest(
    Buf<float> X, Buf<float> Y, Buf<float> Z, Buf<i32> ids, Buf<bool> live, Buf<i32> besides,
    Buf<i64> start, i64 nx, i64 ny, int nt
) {
    const i64 n = X.size();
    if (X.ndim() != 1 || Y.size() != n || (Z.size() != 0 && Z.size() != n) || ids.size() != n || live.size() != n ||
        besides.size() != n || n >= std::numeric_limits<i32>::max() || nx <= 0 || ny <= 0 ||
        nx > (std::numeric_limits<i64>::max() - 1) / ny || start.size() != nx * ny + 1 || start.data()[0] != 0 ||
        start.data()[nx * ny] != n || !std::is_sorted(start.data(), start.data() + start.size()) || nt < 1) {
        throw std::invalid_argument("invalid next_nearest support");
    }
    py::array_t<float> dist(static_cast<py::ssize_t>(n));
    py::array_t<i32> who(static_cast<py::ssize_t>(n));
    float* d = dist.mutable_data();
    i32* out = who.mutable_data();
    {
        py::gil_scoped_release go;
        if (n && Z.size() == n) {
            NearTree<3>(X.data(), Y.data(), Z.data(), ids.data(), n, start.data(), nx, ny)
                .next(n, live.data(), besides.data(), d, out, nt);
        } else if (n) {
            NearTree<2>(X.data(), Y.data(), nullptr, ids.data(), n, start.data(), nx, ny)
                .next(n, live.data(), besides.data(), d, out, nt);
        }
    }
    return py::make_tuple(dist, who);
}

inline py::array_t<double> places_rings(
    Buf<float> X, Buf<float> Y, Buf<float> Z, Buf<i32> ids,
    Buf<i64> start, double side, i64 nx, i64 ny,
    double Lx, double Ly, double zmin, double tall, double step, i64 far_max,
    const py::tuple& gone_sheets, int nt
) {
    const i64 n = X.size();
    const bool deep = (n > 0 && Z.size() == n);
    if (X.ndim() != 1 || Y.size() != n || (Z.size() != 0 && Z.size() != n) || ids.size() != n ||
        n >= std::numeric_limits<i32>::max() || nx <= 0 || ny <= 0 ||
        !std::isfinite(side) || side <= 0.0 || !std::isfinite(Lx) || Lx <= 0.0 ||
        !std::isfinite(Ly) || Ly <= 0.0 || !std::isfinite(tall) || tall < 0.0 ||
        !std::isfinite(step) || step <= 0.0 || far_max < 1 || far_max > 1000000 ||
        nx > (std::numeric_limits<i64>::max() - 1) / ny || start.size() != nx * ny + 1 || start.data()[0] != 0 ||
        start.data()[nx * ny] != n || !std::is_sorted(start.data(), start.data() + start.size()) || nt < 1) {
        throw std::invalid_argument("invalid places_rings support");
    }
    ground::Ground gone(gone_sheets);
    py::array_t<double> out(static_cast<py::ssize_t>(far_max + 1));
    double* o = out.mutable_data();
    std::fill(o, o + far_max + 1, 0.0);
    {
        py::gil_scoped_release go;
        if (n) {
            if (deep) {
                NearTree<3>(X.data(), Y.data(), Z.data(), ids.data(), n, start.data(), nx, ny)
                    .places_rings(Lx, Ly, zmin, tall, step, side, far_max, gone, o, nt);
            } else {
                NearTree<2>(X.data(), Y.data(), nullptr, ids.data(), n, start.data(), nx, ny)
                    .places_rings(Lx, Ly, 0.0, 0.0, step, side, far_max, gone, o, nt);
            }
        }
    }
    return out;
}

// --- Single-cover perimeter-exit tiled hill climb (replaces naive multi-pass climb) ---
struct ClimbGeom {
    i64 h, w, L, tile, ny, nx, hw, nt;
    ClimbGeom(i64 y, i64 x, i64 levels, i64 width) : h(y), w(x), L(levels), tile(width) {
        if (h <= 0 || w <= 0 || L <= 0 || tile <= 0 || L > std::numeric_limits<i64>::max() / w / h) {
            throw std::invalid_argument("bad climb extent");
        }
        hw = h * w;
        ny = 1 + (h - 1) / tile;
        nx = 1 + (w - 1) / tile;
        nt = nx * ny;
        if (tile > std::numeric_limits<i32>::max() / L / tile) throw std::invalid_argument("bad climb tile");
    }
    i64 owner(i64 p) const {
        if (p < 0 || p >= hw * L) throw std::invalid_argument("invalid starting vertex");
        const i64 a = p % hw;
        return ((a / w) / tile) * nx + (a % w) / tile;
    }
    i64 port(i64 p) const {
        const i64 l = p / hw, r = (p % hw) / w, c = p % w;
        const i64 i = r % tile, j = c % tile, base = (4 * l) * tile;
        if (!i) return base + j;
        if (i + 1 == tile || r + 1 == h) return base + tile + j;
        if (!j) return base + 2 * tile + i;
        if (j + 1 == tile || c + 1 == w) return base + 3 * tile + i;
        throw std::logic_error("non-perimeter entry");
    }
};

// What the molecules climb.  Without a score it is the density itself.  With one it is the share of a place that is full,
// b / (b + usual), times how far its genes are those of a nucleus: `most`, more or less the mean score of the molecules there in
// units of its spread between places, bent so that it never falls to nothing.  The mean of few molecules is drawn to nothing.
struct Shape {
    const i64* score = nullptr;
    double usual = 1.0, most = 0.0, gain = 0.0, trust = 0.0;
    double operator()(double b, double v) const {
        if (!(b > 0.0)) return 0.0;
        const double t = most + gain * v / (b + trust);
        return b / (b + usual) * (t + std::sqrt(t * t + 1.0));
    }
};

struct ClimbChart {
    static constexpr i64 kUnset = std::numeric_limits<i64>::min();
    const ClimbGeom& grid;
    const double* s;
    const double dz;
    const i64 u, v, h, w, H, W, g;
    i64* memo;
    std::vector<i32>& path;

    i64 trace(i64 p) const {
        constexpr int dy[8] = {0, 0, 1, -1, 1, 1, -1, -1};
        constexpr int dx[8] = {1, -1, 0, 0, 1, -1, 1, -1};
        const i64 hw = grid.hw;
        i64 l = p / hw, r = (p % hw) / grid.w, c = p % grid.w, answer;
        path.clear();
        for (;;) {
            const i64 i = r - u, j = c - v;
            if (i < 0 || i >= h || j < 0 || j >= w) {
                answer = ~(l * hw + r * grid.w + c);
                break;
            }
            const i32 node = static_cast<i32>((l * h + i) * w + j);
            if (memo[node] != kUnset) {
                answer = memo[node];
                break;
            }
            path.push_back(node);
            const double* y = s + ((l * H + i + g) * W + j + g);
            double best = 0.0;
            i64 a = r, b = c, k = l;
            for (int d = 0; d < 8; ++d) {
                const i64 rr = r + dy[d], cc = c + dx[d];
                if (rr < 0 || rr >= grid.h || cc < 0 || cc >= grid.w) continue;
                const double e = (y[dy[d] * W + dx[d]] - *y) * (d < 4 ? 1.0 : 0.7071067811865476);
                if (e > best) {
                    best = e;
                    a = rr;
                    b = cc;
                }
            }
            for (int d = -1; d <= 1; d += 2) {
                if (l + d < 0 || l + d >= grid.L) continue;
                const double e = (y[d * H * W] - *y) / dz;
                if (e > best) {
                    best = e;
                    a = r;
                    b = c;
                    k = l + d;
                }
            }
            if (best <= 0.0) {
                answer = l * hw + r * grid.w + c;
                break;
            }
            r = a;
            c = b;
            l = k;
        }
        for (i32 q : path) memo[q] = answer;
        return answer;
    }

    // Height of a pixel of this tile or next to it.
    double height(i64 p) const {
        const i64 l = p / grid.hw, i = (p % grid.hw) / grid.w - u, j = p % grid.w - v;
        return s[(l * H + i + g) * W + j + g];
    }

    void border(std::vector<i64>& exits) const {
        if (grid.nt == 1) return;
        exits.assign(static_cast<size_t>(4 * grid.L * grid.tile), kUnset);
        auto visit = [&](i64 p) { exits[grid.port(p)] = trace(p); };
        for (i64 l = 0; l < grid.L; ++l) {
            const i64 p = l * grid.hw + u * grid.w + v;
            for (i64 j = 0; j < w; ++j) {
                visit(p + j);
                if (h > 1) visit(p + (h - 1) * grid.w + j);
            }
            for (i64 i = 1; i + 1 < h; ++i) {
                visit(p + i * grid.w);
                if (w > 1) visit(p + i * grid.w + w - 1);
            }
        }
    }
};

// A climb that only asks where the molecules arrive.
struct Unseen {
    struct Eye {
        void start(i64, i64, const ClimbChart&) {}
        void leave(i64, const ClimbChart&) {}
    };
    Eye open(i64) { return {}; }
    template <class Resolve> void close(Resolve&&) {}
};

template <class MolT, class KerT, class BlurFn, class Witness = Unseen>
inline void climb_forest(
    Buf<i64>& at_, Buf<i64>& extra_, int which,
    const MolT& M, const KerT& K, BlurFn&& blur_fn,
    double px, i64 h, i64 w, i64 L, double dz, i64 tile, int threads, Witness&& see = Witness{}, const Shape& shape = Shape{}
) {
    ClimbGeom g(h, w, L, tile);
    if (which < 0 || which > 2 || !(dz > 0.0) || !(px > 0.0) || at_.ndim() != 1 || extra_.ndim() != 1) {
        throw std::invalid_argument("bad climb_forest arguments");
    }
    const i64 n = at_.size(), ne = extra_.size(), halo = K.m() + 1;
    if (n > static_cast<i64>(std::numeric_limits<u32>::max()) - ne || halo > std::numeric_limits<i32>::max() / 2) {
        throw std::invalid_argument("too many climb paths");
    }
    i64* a = at_.mutable_data();
    i64* e = extra_.mutable_data();
    if (ne && n && (reinterpret_cast<uintptr_t>(e) < reinterpret_cast<uintptr_t>(a + n)) &&
        reinterpret_cast<uintptr_t>(e + ne) > reinterpret_cast<uintptr_t>(a)) {
        throw std::invalid_argument("aliased climb buffers");
    }
    py::gil_scoped_release go;
    const i64 total = n + ne;
    if (total == 0) return;
    auto ptr = [&](i64 i) -> i64& { return i < n ? a[i] : e[i - n]; };
    std::vector<std::vector<i64>> exits(static_cast<size_t>(g.nt));
    const i64 ns = septum_mt::effective_threads(threads, total / std::max<i64>(g.nt, 1));
    if (g.nt > (std::numeric_limits<i64>::max() - 1) / ns) throw std::invalid_argument("too many tiles");
    const i64 jobs = g.nt * ns;
    std::vector<i64> groups(static_cast<size_t>(jobs + 1), 0);
    std::vector<u32> perm(static_cast<size_t>(total));
    const auto group = [&](bool scatter) {
        septum_mt::slices(static_cast<int>(ns), 0, ns, [&](i64 lo, i64 hi) {
            for (i64 l = lo; l < hi; ++l) {
                const i64 first = l * total / ns, last = (l + 1) * total / ns;
                for (i64 p = first; p < last; ++p) {
                    i64& c = groups[g.owner(ptr(p)) * ns + l];
                    if (scatter) perm[--c] = static_cast<u32>(p);
                    else ++c;
                }
            }
        });
    };
    group(false);
    for (i64 j = 1; j <= jobs; ++j) groups[j] += groups[j - 1];
    group(true);
    const auto eye = see.open(g.nt);
    const i64 max_hw = std::min(tile, h) + 2 * halo;
    const i64 max_ww = std::min(tile, w) + 2 * halo;
    const i64 tile_bytes = (L > 1 && max_hw <= (1LL << 30) / std::max<i64>(max_ww, 1))
        ? (max_hw * max_ww * L * static_cast<i64>(sizeof(double) + sizeof(i64)))
        : 0;
    const int climb_crew = (tile_bytes > 0)
        ? std::max<int>(1, std::min<int>(threads, static_cast<int>((64LL << 20) / std::max<i64>(tile_bytes, 1))))
        : threads;
    septum_mt::dynamic_pool(climb_crew, g.nt, [&](std::atomic<i64>& next) {
        auto look = eye;
        std::vector<i32> path;
        std::vector<i64> ints;
        std::vector<double> A, B, T;
        for (i64 t; (t = next.fetch_add(1)) < g.nt;) {
            const i64 r = (t / g.nx) * tile, c = (t % g.nx) * tile;
            const i64 hh = std::min(tile, h - r), ww = std::min(tile, w - c);
            const i64 H = hh + 2 * halo, W = ww + 2 * halo;
            if (H > std::numeric_limits<i64>::max() / L / W) throw std::invalid_argument("tile overflow");
            ints.resize(static_cast<size_t>(H * W * L));
            if (!M.fill(ints.data(), which, px, r - halo, c - halo, L, H, W)) continue;
            A.resize(static_cast<size_t>(H * W * L));
            T.resize(static_cast<size_t>(H * W));
            blur_fn(ints.data(), A.data(), T.data(), K, L, H, W);
            if (shape.score) {
                MolT V = M;
                V.Wq = shape.score;
                V.has_w = true;
                V.fill(ints.data(), which, px, r - halo, c - halo, L, H, W);
                B.resize(static_cast<size_t>(H * W * L));
                blur_fn(ints.data(), B.data(), T.data(), K, L, H, W);
                for (i64 l = 0; l < L; ++l)
                    for (i64 i = halo - 1; i < H - halo + 1; ++i) {
                        double* a = A.data() + (l * H + i) * W;
                        const double* b = B.data() + (l * H + i) * W;
                        for (i64 j = halo - 1; j < W - halo + 1; ++j) a[j] = shape(a[j], b[j]);
                    }
            }
            // ints is dead after blur_fn: reuse its buffer directly as ClimbChart::memo (zero extra L*hh*ww*8B per thread!).
            ints.assign(static_cast<size_t>(L * hh * ww), ClimbChart::kUnset);
            ClimbChart map{g, A.data(), dz, r, c, hh, ww, H, W, halo, ints.data(), path};
            map.border(exits[t]);
            for (i64 j = groups[t * ns]; j < groups[(t + 1) * ns]; ++j) {
                i64& p = ptr(perm[j]);
                look.start(perm[j], p, map);
                p = map.trace(p);
            }
            look.leave(t, map);
        }
    });
    i64 ports = 0;
    for (const auto& v : exits) ports += static_cast<i64>(v.size());
    const auto resolve = [&](i64 p) {
        for (i64 hops = 0; p < 0; ++hops) {
            if (p == ClimbChart::kUnset || hops > ports) throw std::logic_error("circular seam chain");
            const i64 q = ~p;
            const auto& r = exits[g.owner(q)];
            p = r.empty() ? q : r.at(g.port(q));
        }
        return p;
    };
    septum_mt::slices(threads, 0, total, [&](i64 lo, i64 hi) {
        for (i64 j = lo; j < hi; ++j) ptr(j) = resolve(ptr(j));
    });
    see.close(resolve);
}

// What the molecules see on the way: the height where they are, and the borders of their hill.  A molecule stands at a
// border where the next pixel leads to another top.
struct Rims {
    static constexpr i64 kAnother = std::numeric_limits<i64>::max();
    struct Rim {
        i64 hill, across;
        double seen, level;
    };
    struct Pair {
        size_t operator()(const std::pair<i64, i64>& v) const {
            const u64 x = static_cast<u64>(v.first) * 0x9E3779B97F4A7C15ULL ^ static_cast<u64>(v.second);
            return static_cast<size_t>(x * 0xD6E8FEB86659FD93ULL >> 17);
        }
    };
    float* level;
    const i64* weight;
    std::vector<std::vector<Rim>> found;

    struct Eye {
        Rims* all;
        std::vector<i64> here;
        bool used = false;

        void start(i64 j, i64 p, const ClimbChart& map) {
            if (!used) here.assign(static_cast<size_t>(map.grid.L * map.h * map.w), 0);
            used = true;
            all->level[j] = static_cast<float>(map.height(p));
            const i64 l = p / map.grid.hw, r = (p % map.grid.hw) / map.grid.w - map.u, c = p % map.grid.w - map.v;
            here[static_cast<size_t>((l * map.h + r) * map.w + c)] += all->weight ? all->weight[j] : 1;
        }
        void leave(i64 t, const ClimbChart& map) {
            if (!used) return;
            used = false;
            const ClimbGeom& g = map.grid;
            std::vector<Rim>& out = all->found[static_cast<size_t>(t)];
            std::unordered_map<std::pair<i64, i64>, size_t, Pair> index;
            for (i64 v = 0; v < static_cast<i64>(here.size()); ++v) {
                if (!here[static_cast<size_t>(v)]) continue;
                const double m = static_cast<double>(here[static_cast<size_t>(v)]);
                const i64 l = v / (map.h * map.w), r = map.u + (v / map.w) % map.h, c = map.v + v % map.w;
                const i64 p = l * g.hw + r * g.w + c, a = map.trace(p);
                const auto meet = [&](i64 q) {
                    const i64 b = map.trace(q);
                    if (a == b) return;
                    // Two tops known by now are two hills; paths that leave the tile may still meet.
                    const std::pair<i64, i64> key(a, a < 0 || b < 0 ? b : kAnother);
                    const auto hit = index.try_emplace(key, out.size());
                    if (hit.second) out.push_back({key.first, key.second, 0.0, 0.0});
                    Rim& rim = out[hit.first->second];
                    rim.seen += m;
                    rim.level += m * 0.5 * (map.height(p) + map.height(q));
                };
                if (c > 0) meet(p - 1);
                if (c + 1 < g.w) meet(p + 1);
                if (r > 0) meet(p - g.w);
                if (r + 1 < g.h) meet(p + g.w);
                if (l > 0) meet(p - g.hw);
                if (l + 1 < g.L) meet(p + g.hw);
            }
        }
    };
    Eye open(i64 n) {
        found.resize(static_cast<size_t>(n));
        return Eye{this, {}};
    }
    template <class Resolve> void close(Resolve&& resolve) {
        for (auto& tile : found) {
            size_t kept = 0;
            for (Rim e : tile) {
                e.hill = resolve(e.hill);
                if (e.across != kAnother && resolve(e.across) == e.hill) continue;
                tile[kept++] = e;
            }
            tile.resize(kept);
        }
    }
};

template <class MolT, class KerT, class BlurFn>
inline py::tuple climb_rims(
    Buf<i64>& at, const MolT& M, const KerT& K, BlurFn&& blur_fn,
    double px, i64 h, i64 w, i64 L, double dz, i64 tile, int threads, const Shape& shape = Shape{}
) {
    if (at.size() != M.n || h < 1 || w < 1 || L < 1 || tile < 1 || threads < 1 || !(px > 0.0) || !(dz > 0.0)) {
        throw std::invalid_argument("invalid climb_rims arguments");
    }
    py::array_t<float> level(at.size());
    std::fill_n(level.mutable_data(), at.size(), 0.0f);
    Buf<i64> none(static_cast<py::ssize_t>(0));
    Rims see{level.mutable_data(), M.has_w ? M.Wq : nullptr, {}};
    climb_forest(at, none, 2, M, K, blur_fn, px, h, w, L, dz, tile, threads, see, shape);
    py::ssize_t m = 0;
    for (const auto& v : see.found) m += static_cast<py::ssize_t>(v.size());
    py::array_t<i64> hill(m);
    py::array_t<double> seen(m), total(m);
    i64* ph = hill.mutable_data();
    double *ps = seen.mutable_data(), *pt = total.mutable_data();
    for (const auto& v : see.found)
        for (const auto& e : v) {
            *ph++ = e.hill;
            *ps++ = e.seen;
            *pt++ = e.level;
        }
    return py::make_tuple(level, hill, seen, total);
}

// Every molecule finds the density and the mean score around it.  Returns, summed over the molecules by what they count: all;
// the area they cover, in pixels; the squares of the mean scores; and what the squares would be were the scores of molecules
// drawn at random, for a variance of one.
template <class MolT, class KerT, class BlurFn>
inline py::tuple survey(const MolT& M, const KerT& K, BlurFn&& blur_fn, const i64* score, double unit, double grain,
                        double px, i64 h, i64 w, i64 L, i64 tile, int threads) {
    if (h < 1 || w < 1 || L < 1 || tile < 1 || threads < 1 || !(px > 0.0) || !(unit > 0.0) || !(grain > 0.0))
        throw std::invalid_argument("invalid survey arguments");
    __extension__ using wide = __int128;
    const i64 m = K.m(), ny = 1 + (h - 1) / tile, nx = 1 + (w - 1) / tile;
    const double one = 1048576.0, part = static_cast<double>(MolT::PART * MolT::PART) * grain;
    KerT K2 = K;
    for (double& v : K2.k) v *= v;
    for (double& v : K2.kz) v *= v;
    std::array<wide, 4> sum{};
    {
        py::gil_scoped_release go;
        std::mutex lock;
        septum_mt::dynamic_pool(threads, nx * ny, [&](std::atomic<i64>& next) {
            std::array<wide, 4> own{};
            std::vector<i64> C;
            std::vector<double> B, V, R, T;
            MolT N = M;
            N.Wq = score;
            N.has_w = true;
            for (i64 t; (t = next.fetch_add(1)) < nx * ny;) {
                const i64 r0 = (t / nx) * tile, c0 = (t % nx) * tile, r1 = std::min(r0 + tile, h), c1 = std::min(c0 + tile, w);
                const i64 H = r1 - r0 + 2 * m, W = c1 - c0 + 2 * m;
                C.resize(static_cast<size_t>(L * H * W));
                T.resize(static_cast<size_t>(H * W));
                if (!M.fill(C.data(), 2, px, r0 - m, c0 - m, L, H, W)) continue;
                for (auto* s : {&B, &V, &R}) s->resize(static_cast<size_t>(L * H * W));
                blur_fn(C.data(), B.data(), T.data(), K, L, H, W);
                blur_fn(C.data(), R.data(), T.data(), K2, L, H, W);
                N.fill(C.data(), 2, px, r0 - m, c0 - m, L, H, W);
                blur_fn(C.data(), V.data(), T.data(), K, L, H, W);
                const i64 b0 = std::max<i64>(0, static_cast<i64>((r0 - 1) * px / M.side)), b1 = std::min(M.ny, static_cast<i64>((r1 + 1) * px / M.side) + 1);
                const i64 a0 = std::max<i64>(0, static_cast<i64>((c0 - 1) * px / M.side)), a1 = std::min(M.nx, static_cast<i64>((c1 + 1) * px / M.side) + 1);
                for (i64 b = b0; b < b1; ++b)
                    for (i64 i = M.start[b * M.nx + a0], e = a1 > a0 ? M.start[b * M.nx + a1] : i; i < e; ++i) {
                        const i64 r = static_cast<i64>((static_cast<double>(M.Y[i]) + 0.5 * px) / px), c = static_cast<i64>((static_cast<double>(M.X[i]) + 0.5 * px) / px);
                        if (r < r0 || r >= r1 || c < c0 || c >= c1) continue;
                        const size_t p = static_cast<size_t>(((L > 1 ? static_cast<i64>(M.Zl[i]) : 0) * H + r - r0 + m) * W + c - c0 + m);
                        const wide k = M.has_w ? M.Wq[i] : 1;
                        const double n = B[p], mean = V[p] / n * unit;
                        own[0] += k;
                        own[1] += k * static_cast<wide>(std::nearbyint(part / n * one));
                        own[2] += k * static_cast<wide>(std::nearbyint(mean * mean * one));
                        own[3] += k * static_cast<wide>(std::nearbyint(part / n * (R[p] / n) * one));
                    }
            }
            const std::lock_guard<std::mutex> hold(lock);
            for (int j = 0; j < 4; ++j) sum[j] += own[j];
        });
    }
    std::array<double, 4> out;
    for (int j = 0; j < 4; ++j) out[j] = static_cast<double>(sum[j]) / grain / (j ? one : 1.0);
    return py::make_tuple(out[0], out[1], out[2], out[3]);
}

// Which side bulges?  Where four pixels meet, one of them alone above its surroundings is a corner that bulges, and three of
// four are one that caves in.  `near` and `far` smooth the map and its surroundings; only places denser than `least` count.
template <class MolT, class KerT, class BlurFn>
inline py::tuple corners(const MolT& M, const KerT& near, const KerT& far, BlurFn&& blur_fn, const i64* score, double least,
                         double px, i64 h, i64 w, i64 L, i64 tile, int threads) {
    if (h < 1 || w < 1 || L < 1 || tile < 1 || threads < 1 || !(px > 0.0) || near.m() > far.m())
        throw std::invalid_argument("invalid corners arguments");
    const i64 m = far.m(), ny = 1 + (h - 1) / tile, nx = 1 + (w - 1) / tile;
    std::atomic<i64> out{0}, in{0};
    {
        py::gil_scoped_release go;
        septum_mt::dynamic_pool(threads, nx * ny, [&](std::atomic<i64>& next) {
            i64 bulge = 0, cave = 0;
            std::vector<i64> C;
            std::vector<double> S[4], T;
            MolT V = M;
            V.Wq = score;
            V.has_w = true;
            for (i64 t; (t = next.fetch_add(1)) < nx * ny;) {
                const i64 r0 = (t / nx) * tile, c0 = (t % nx) * tile, r1 = std::min(r0 + tile, h - 1), c1 = std::min(c0 + tile, w - 1);
                if (r1 <= r0 || c1 <= c0) continue;
                const i64 H = r1 - r0 + 1 + 2 * m, W = c1 - c0 + 1 + 2 * m;
                C.resize(static_cast<size_t>(L * H * W));
                T.resize(static_cast<size_t>(H * W));
                for (auto& s : S) s.resize(static_cast<size_t>(L * H * W));
                if (!M.fill(C.data(), 2, px, r0 - m, c0 - m, L, H, W)) continue;
                blur_fn(C.data(), S[0].data(), T.data(), near, L, H, W);
                blur_fn(C.data(), S[1].data(), T.data(), far, L, H, W);
                V.fill(C.data(), 2, px, r0 - m, c0 - m, L, H, W);
                blur_fn(C.data(), S[2].data(), T.data(), near, L, H, W);
                blur_fn(C.data(), S[3].data(), T.data(), far, L, H, W);
                for (i64 l = 0; l < L; ++l)
                    for (i64 r = m; r < m + r1 - r0; ++r)
                        for (i64 c = m; c < m + c1 - c0; ++c) {
                            int above = 0;
                            bool dense = true;
                            for (i64 p : {(l * H + r) * W + c, (l * H + r) * W + c + 1, (l * H + r + 1) * W + c, (l * H + r + 1) * W + c + 1}) {
                                dense = dense && S[0][p] > least;
                                above += S[2][p] * S[1][p] > S[3][p] * S[0][p];
                            }
                            bulge += dense && above == 1;
                            cave += dense && above == 3;
                        }
            }
            out += bulge;
            in += cave;
        });
    }
    return py::make_tuple(out.load(), in.load());
}

inline double nuclear_bridge_half(
    py::array_t<double, py::array::c_style | py::array::forcecast> cx_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> cy_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> cz_arr,
    py::array_t<double, py::array::c_style | py::array::forcecast> rms_arr,
    int threads
) {
    const py::ssize_t mp = cx_arr.size();
    if (cy_arr.size() != mp || rms_arr.size() != mp || (cz_arr.size() != 0 && cz_arr.size() != mp) || threads < 1)
        throw std::invalid_argument("invalid nuclear_bridge_half arguments");
    const std::size_t m = static_cast<std::size_t>(mp);
    if (m < 2) return 0.0;
    const double* cx = cx_arr.data();
    const double* cy = cy_arr.data();
    const double* cz = cz_arr.size() == mp ? cz_arr.data() : nullptr;
    const double* rms = rms_arr.data();
    const bool has_z = (cz != nullptr);

    double xlo = cx[0], xhi = cx[0], ylo = cy[0], yhi = cy[0];
    double zlo = has_z ? cz[0] : 0.0, zhi = zlo;
    for (std::size_t i = 1; i < m; ++i) {
        if (cx[i] < xlo) xlo = cx[i];
        if (cx[i] > xhi) xhi = cx[i];
        if (cy[i] < ylo) ylo = cy[i];
        if (cy[i] > yhi) yhi = cy[i];
        if (has_z) {
            if (cz[i] < zlo) zlo = cz[i];
            if (cz[i] > zhi) zhi = cz[i];
        }
    }
    const double sx = xhi - xlo, sy = yhi - ylo, sz = has_z ? (zhi - zlo) : -1.0;
    const double* primary = (sx >= sy && sx >= sz) ? cx : ((sy >= sz) ? cy : cz);

    std::vector<std::size_t> ord(m);
    for (std::size_t i = 0; i < m; ++i) ord[i] = i;
    std::sort(ord.begin(), ord.end(), [&](std::size_t a, std::size_t b) {
        return primary[a] < primary[b];
    });

    std::vector<double> px(m), py_v(m), pz(has_z ? m : 0), pr(m), pkey(m);
    for (std::size_t p = 0; p < m; ++p) {
        const std::size_t i = ord[p];
        px[p] = cx[i];
        py_v[p] = cy[i];
        if (has_z) pz[p] = cz[i];
        pr[p] = rms[i];
        pkey[p] = primary[i];
    }

    std::vector<double> delta(m, 0.0);
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, static_cast<int64_t>(m), [&](int64_t lo_i, int64_t hi_i) {
            for (std::size_t p = static_cast<std::size_t>(lo_i); p < static_cast<std::size_t>(hi_i); ++p) {
                const double x0 = px[p], y0 = py_v[p], z0 = has_z ? pz[p] : 0.0;
                const double k0 = pkey[p];
                double best_d2 = std::numeric_limits<double>::infinity();
                double best_r = std::numeric_limits<double>::infinity();
                auto consider = [&](std::size_t q) {
                    const double dx = px[q] - x0;
                    const double dy = py_v[q] - y0;
                    double d2 = dx * dx + dy * dy;
                    if (has_z) {
                        const double dz = pz[q] - z0;
                        d2 += dz * dz;
                    }
                    if (d2 < best_d2 || (d2 == best_d2 && pr[q] < best_r)) {
                        best_d2 = d2;
                        best_r = pr[q];
                    }
                };
                for (std::size_t q = p + 1; q < m; ++q) {
                    const double dk = pkey[q] - k0;
                    if (dk * dk > best_d2) break;
                    consider(q);
                }
                for (std::size_t q = p; q-- > 0; ) {
                    const double dk = k0 - pkey[q];
                    if (dk * dk > best_d2) break;
                    consider(q);
                }
                const double gap = std::sqrt(best_d2) - pr[p] - best_r;
                delta[p] = gap > 0.0 ? gap : 0.0;
            }
        });
    }
    const std::size_t mid = m / 2;
    std::nth_element(delta.begin(), delta.begin() + static_cast<std::ptrdiff_t>(mid), delta.end());
    double med = delta[mid];
    if ((m & 1U) == 0U) {
        const double lo_v = *std::max_element(delta.begin(), delta.begin() + static_cast<std::ptrdiff_t>(mid));
        med = 0.5 * (lo_v + med);
    }
    return 0.5 * med;
}

// Exact zero-SciPy 4-connected component labeling on a 2D boolean grid.
inline py::tuple label_2d(py::array_t<bool, py::array::c_style | py::array::forcecast> mask_arr) {
    if (mask_arr.ndim() != 2) throw std::invalid_argument("label_2d: expected 2D mask");
    const py::ssize_t h = mask_arr.shape(0), w = mask_arr.shape(1);
    py::array_t<i32> out({h, w});
    const bool* m = mask_arr.data();
    i32* lbl = out.mutable_data();
    std::fill(lbl, lbl + h * w, 0);
    i32 count = 0;
    std::vector<py::ssize_t> q;
    q.reserve(256);
    {
        py::gil_scoped_release go;
        for (py::ssize_t r = 0; r < h; ++r) {
            for (py::ssize_t c = 0; c < w; ++c) {
                const py::ssize_t idx = r * w + c;
                if (!m[idx] || lbl[idx] != 0) continue;
                ++count;
                lbl[idx] = count;
                q.clear();
                q.push_back(idx);
                for (std::size_t head = 0; head < q.size(); ++head) {
                    const py::ssize_t cur = q[head];
                    const py::ssize_t cr = cur / w, cc = cur % w;
                    if (cr > 0 && m[cur - w] && lbl[cur - w] == 0) { lbl[cur - w] = count; q.push_back(cur - w); }
                    if (cr + 1 < h && m[cur + w] && lbl[cur + w] == 0) { lbl[cur + w] = count; q.push_back(cur + w); }
                    if (cc > 0 && m[cur - 1] && lbl[cur - 1] == 0) { lbl[cur - 1] = count; q.push_back(cur - 1); }
                    if (cc + 1 < w && m[cur + 1] && lbl[cur + 1] == 0) { lbl[cur + 1] = count; q.push_back(cur + 1); }
                }
            }
        }
    }
    return py::make_tuple(out, count);
}



// --- Molecules of every gene on every hill: all of them, and those outside of a nucleus ---
inline py::tuple hill_genes(Buf<i32> gene, Buf<i32> hill, Buf<bool> inner, Buf<double> mass, i64 nh, int nt) {
    const i64 n = gene.size();
    if (gene.ndim() != 1 || hill.ndim() != 1 || inner.ndim() != 1 || mass.ndim() != 1 ||
        hill.size() != n || inner.size() != n || (mass.size() != 0 && mass.size() != n) || nh < 0 || nt < 1) {
        throw std::invalid_argument("invalid hill_genes support");
    }
    const i32* gp = gene.data();
    const i32* hp = hill.data();
    const bool* ip = inner.data();
    const double* mp = mass.size() == n && n > 0 ? mass.data() : nullptr;
    i32 max_g = -1;
    std::vector<i64> first(static_cast<std::size_t>(nh + 1), 0), many(static_cast<std::size_t>(nh + 1), 0);
    for (i64 i = 0; i < n; ++i) {
        if (static_cast<i64>(hp[i]) >= nh) throw std::invalid_argument("hill id out of range in hill_genes");
        if (hp[i] < 0) continue;  // on no hill
        if (gp[i] < 0) throw std::invalid_argument("negative gene id in hill_genes");
        ++first[static_cast<std::size_t>(hp[i]) + 1];
        max_g = std::max(max_g, gp[i]);
    }
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::unique_ptr<i64[]> at(new i64[static_cast<std::size_t>(first.back())]);  // the molecules, hill by hill
    {
        std::vector<i64> next(first.begin(), first.end() - 1);
        for (i64 i = 0; i < n; ++i) if (hp[i] >= 0) at[static_cast<std::size_t>(next[static_cast<std::size_t>(hp[i])]++)] = i;
    }
    constexpr i64 span = 64;
    // Runs over the hills; `done` gets every hill with its genes in order and their two sums.
    const auto over = [&](auto&& done) {
        septum_mt::dynamic_pool(nt, (nh + span - 1) / span, [&](std::atomic<i64>& cursor) {
            std::vector<double> all(static_cast<std::size_t>(max_g) + 1), bare(all.size());
            std::vector<u8> has(all.size(), 0);
            std::vector<i32> seen;
            for (i64 b; (b = cursor.fetch_add(1) * span) < nh;) {
                for (i64 h = b; h < std::min(nh, b + span); ++h) {
                    seen.clear();
                    for (i64 j = first[static_cast<std::size_t>(h)]; j < first[static_cast<std::size_t>(h) + 1]; ++j) {
                        const i64 i = at[static_cast<std::size_t>(j)];
                        const auto g = static_cast<std::size_t>(gp[i]);
                        if (!has[g]) {
                            has[g] = 1;
                            all[g] = bare[g] = 0.0;
                            seen.push_back(gp[i]);
                        }
                        const double w = mp ? mp[i] : 1.0;
                        all[g] += w;
                        if (!ip[i]) bare[g] += w;
                    }
                    std::sort(seen.begin(), seen.end());
                    done(h, seen, all, bare);
                    for (const i32 g : seen) has[static_cast<std::size_t>(g)] = 0;
                }
            }
        });
    };
    {
        py::gil_scoped_release go;
        over([&](i64 h, const auto& seen, const auto&, const auto&) { many[static_cast<std::size_t>(h) + 1] = static_cast<i64>(seen.size()); });
        std::partial_sum(many.begin(), many.end(), many.begin());
    }
    py::array_t<i32> kh(static_cast<py::ssize_t>(many.back())), kg(static_cast<py::ssize_t>(many.back()));
    py::array_t<double> out(static_cast<py::ssize_t>(many.back())), rest(static_cast<py::ssize_t>(many.back()));
    i32 *khp = kh.mutable_data(), *kgp = kg.mutable_data();
    double *op = out.mutable_data(), *rp = rest.mutable_data();
    {
        py::gil_scoped_release go;
        over([&](i64 h, const auto& seen, const auto& all, const auto& bare) {
            i64 k = many[static_cast<std::size_t>(h)];
            for (const i32 g : seen) {
                khp[k] = static_cast<i32>(h);
                kgp[k] = g;
                op[k] = all[static_cast<std::size_t>(g)];
                rp[k++] = bare[static_cast<std::size_t>(g)];
            }
        });
    }
    return py::make_tuple(kh, kg, out, rest);
}


// --- The points nearest to a point, its own left out ---
// The points lie in bins of about four.  Rings of bins are read until none beyond them can be nearer.  Ties go to the lower
// index.
struct Nearby {
    using Hit = std::pair<double, i64>;
    const double* p;
    i64 m = 0, nx = 1, ny = 1;
    double x0 = std::numeric_limits<double>::infinity(), y0 = x0, side = 1.0;
    std::vector<i64> start, of;
    i64 bin(double x, double lo, i64 size) const {
        if (size <= 1 || !(x > lo)) return 0;
        const double t = std::floor((x - lo) / side);
        return t >= static_cast<double>(size - 1) ? (size - 1) : static_cast<i64>(t);
    }
    Nearby(const double* at, const bool* on, i64 all) : p(at) {
        double x1 = -x0, y1 = -x0;
        for (i64 i = 0; i < all; ++i) if (on[i]) {
            ++m;
            x0 = std::min(x0, p[i * 3]); x1 = std::max(x1, p[i * 3]);
            y0 = std::min(y0, p[i * 3 + 1]); y1 = std::max(y1, p[i * 3 + 1]);
        }
        const double wide = m ? x1 - x0 : 0.0, tall = m ? y1 - y0 : 0.0, some = 4.0 / std::max<double>(static_cast<double>(m), 1.0);
        side = std::max(std::sqrt(wide * tall * some), std::max(wide, tall) * some);
        if (!(side > 0.0) || !std::isfinite(side)) side = 1.0;
        nx = static_cast<i64>(wide / side) + 1;
        ny = static_cast<i64>(tall / side) + 1;
        start.assign(static_cast<size_t>(nx * ny) + 1, 0);
        of.resize(static_cast<size_t>(m));
        const auto cell = [&](i64 i) { return static_cast<size_t>(bin(p[i * 3], x0, nx) * ny + bin(p[i * 3 + 1], y0, ny)); };
        for (i64 i = 0; i < all; ++i) if (on[i]) ++start[cell(i) + 1];
        std::partial_sum(start.begin(), start.end(), start.begin());
        std::vector<i64> next(start.begin(), start.end() - 1);
        for (i64 i = 0; i < all; ++i) if (on[i]) of[static_cast<size_t>(next[cell(i)]++)] = i;
    }
    // Fills `best` with the k nearest, from near to far, and returns how many there are.
    i32 find(i64 self, i32 k, Hit* best) const {
        const double x = p[self * 3], y = p[self * 3 + 1], z = p[self * 3 + 2];
        const i64 bx = m > 0 ? bin(x, x0, nx) : 0, by = m > 0 ? bin(y, y0, ny) : 0;
        i32 have = 0;
        const auto read = [&](i64 cx, i64 cy) {
            const size_t c = static_cast<size_t>(cx * ny + cy);
            for (i64 s = start[c]; s < start[c + 1]; ++s) {
                const i64 j = of[static_cast<size_t>(s)];
                if (j == self) continue;
                const double dx = p[j * 3] - x, dy = p[j * 3 + 1] - y, dz = p[j * 3 + 2] - z;
                const Hit got{dx * dx + dy * dy + dz * dz, j};
                if (have == k && !(got < best[k - 1])) continue;
                i32 t = have < k ? have++ : k - 1;
                for (; t > 0 && got < best[t - 1]; --t) best[t] = best[t - 1];
                best[t] = got;
            }
        };
        for (i64 r = 0; m > 0; ++r) {
            const i64 xa = bx - r, xb = bx + r, ya = by - r, yb = by + r;
            for (i64 cx = std::max<i64>(xa, 0); cx <= std::min(xb, nx - 1); ++cx) {
                if (cx == xa || cx == xb) {
                    for (i64 cy = std::max<i64>(ya, 0); cy <= std::min(yb, ny - 1); ++cy) read(cx, cy);
                } else {
                    if (ya >= 0) read(cx, ya);
                    if (yb < ny) read(cx, yb);
                }
            }
            double room = std::numeric_limits<double>::infinity();
            if (xa > 0) room = std::min(room, x - (x0 + static_cast<double>(xa) * side));
            if (xb < nx - 1) room = std::min(room, x0 + static_cast<double>(xb + 1) * side - x);
            if (ya > 0) room = std::min(room, y - (y0 + static_cast<double>(ya) * side));
            if (yb < ny - 1) room = std::min(room, y0 + static_cast<double>(yb + 1) * side - y);
            if (std::isinf(room) || (have == k && room > 0.0 && room * room * (1.0 - 1e-9) > best[k - 1].first)) break;
        }
        return have;
    }
};

// Mean of some values over the k nearest points.  Without any other point, the value of the place itself is given.
inline py::array_t<double> near_mean(
    Buf<double> at, Buf<double> value, Buf<bool> point, Buf<i64> ask, i32 k, int nt
) {
    if (at.ndim() != 2 || value.ndim() != 2 || point.ndim() != 1 || ask.ndim() != 1 || at.shape(1) != 3 ||
        at.shape(0) != value.shape(0) || at.shape(0) != point.shape(0) || k < 1 || nt < 1) {
        throw std::invalid_argument("invalid near_mean support");
    }
    const i64 all = at.shape(0), q = value.shape(1), n = ask.size();
    const double* v = value.data();
    const i64* a = ask.data();
    for (i64 i = 0; i < n; ++i) if (a[i] < 0 || a[i] >= all) throw std::invalid_argument("near_mean query out of range");
    const Nearby search(at.data(), point.data(), all);
    py::array_t<double> out({n, q});
    double* o = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(nt, 0, n, [&](int64_t from, int64_t to) {
            std::vector<Nearby::Hit> best(static_cast<size_t>(k));
            for (i64 i = from; i < to; ++i) {
                const i32 have = search.find(a[i], k, best.data());
                for (i64 d = 0; d < q; ++d) {
                    double sum = 0.0;
                    for (i32 s = 0; s < have; ++s) sum += v[best[static_cast<size_t>(s)].second * q + d];
                    o[i * q + d] = have ? sum / have : v[a[i] * q + d];
                }
            }
        });
    }
    return out;
}

// Which are the k nearest?  From near to far, and -1 where there are fewer or where the place itself is none of the points.
inline py::array_t<i32> near_points(Buf<double> at, Buf<bool> point, i32 k, int nt) {
    if (at.ndim() != 2 || point.ndim() != 1 || at.shape(1) != 3 || at.shape(0) != point.shape(0) ||
        at.shape(0) > std::numeric_limits<i32>::max() || k < 1 || nt < 1) {
        throw std::invalid_argument("invalid near_points support");
    }
    const i64 all = at.shape(0);
    const bool* on = point.data();
    const Nearby search(at.data(), on, all);
    py::array_t<i32> out({all, static_cast<i64>(k)});
    i32* o = out.mutable_data();
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(nt, 0, all, [&](int64_t from, int64_t to) {
            std::vector<Nearby::Hit> best(static_cast<size_t>(k));
            for (i64 i = from; i < to; ++i) {
                const i32 have = on[i] ? search.find(i, k, best.data()) : 0;
                for (i32 s = 0; s < k; ++s) o[i * k + s] = s < have ? static_cast<i32>(best[static_cast<size_t>(s)].second) : -1;
            }
        });
    }
    return out;
}


// --- How far do genes confirm that RNA low on a hill is not its cell's? ---
// `low` tells for every molecule how much of the density around it is suspected to be foreign, in steps of `grain`.  A molecule
// is alike the core of its hill where the core holds its gene more often than the cores around do.  It is held against the core
// on the opposite side only, so that RNA in clumps does not vouch for itself.  What is suspected shares nothing with the core;
// what is the cell's shares as much as the core's own.  `mark` holds the side (two bits) and whether a molecule is the core's.
// Returns for every hill in `ask` what is missing in likeness, and what would be missing were all suspicions right; and the
// mass of these hills at every step of suspicion.  All molecules of these hills and of the hills around them must be there.
inline py::tuple foreign_rna(Buf<i32> gene, Buf<i32> hill, Buf<u8> mark, Buf<i32> low, Buf<double> mass, Buf<i32> near,
                             Buf<i64> ask, Buf<double> held, i64 grain, double unit, int nt) {
    const i64 n = gene.size(), G = held.size(), m = ask.size();
    if (gene.ndim() != 1 || hill.size() != n || mark.size() != n || low.size() != n || (mass.size() != 0 && mass.size() != n) ||
        near.ndim() != 2 || held.ndim() != 1 || ask.ndim() != 1 || n > std::numeric_limits<i32>::max() || grain < 1 || !(unit > 0.0) || nt < 1) {
        throw std::invalid_argument("invalid foreign_rna support");
    }
    const i32 *gp = gene.data(), *hp = hill.data(), *lp = low.data(), *np = near.data();
    const u8* kp = mark.data();
    const double *wp = mass.size() ? mass.data() : nullptr, *held_ = held.data();
    const i64 *a = ask.data(), nh = near.shape(0), around = near.shape(1);
    double all = 0.0;
    for (i64 g = 0; g < G; ++g) all += held_[g];
    for (i64 j = 0; j < m; ++j) if (a[j] < 0 || a[j] >= nh) throw std::invalid_argument("hill out of range in foreign_rna");
    for (i64 i = 0; i < nh * around; ++i) if (np[i] >= nh) throw std::invalid_argument("neighbour out of range in foreign_rna");
    // The molecules hill by hill, those of the core first.
    std::vector<i64> first(static_cast<size_t>(2 * nh) + 1, 0);
    for (i64 i = 0; i < n; ++i) {
        if (hp[i] < 0) continue;
        if (hp[i] >= nh || gp[i] < 0 || gp[i] >= G || kp[i] > 7 || lp[i] < 0 || lp[i] > grain) throw std::invalid_argument("molecule out of range in foreign_rna");
        ++first[static_cast<size_t>(2 * static_cast<i64>(hp[i]) + (kp[i] < 4)) + 1];
    }
    std::partial_sum(first.begin(), first.end(), first.begin());
    std::unique_ptr<i32[]> at(new i32[static_cast<size_t>(std::max<i64>(first.back(), 1))]);
    {
        std::vector<i64> next(first.begin(), first.end() - 1);
        for (i64 i = 0; i < n; ++i) if (hp[i] >= 0) at[static_cast<size_t>(next[static_cast<size_t>(2 * static_cast<i64>(hp[i]) + (kp[i] < 4))]++)] = static_cast<i32>(i);
    }
    py::array_t<double> missing(static_cast<py::ssize_t>(m)), most(static_cast<py::ssize_t>(m)), steps(static_cast<py::ssize_t>(grain + 1));
    double *out = missing.mutable_data(), *top = most.mutable_data(), *sp = steps.mutable_data();
    std::vector<i64> held_at(static_cast<size_t>(grain) + 1, 0);
    {
        py::gil_scoped_release go;
        constexpr i64 span = 64;
        std::mutex lock;
        septum_mt::dynamic_pool(nt, (m + span - 1) / span, [&](std::atomic<i64>& cursor) {
            __extension__ using wide = __int128;
            struct Sum { std::array<i64, 4> core{}, low{}; i64 beside = 0; bool has = false; };
            std::vector<Sum> of(static_cast<size_t>(G));
            std::vector<i64> here(static_cast<size_t>(grain) + 1, 0);
            std::vector<i32> seen;
            const auto units = [&](i64 i) { return wp ? static_cast<i64>(std::nearbyint(wp[i] * unit)) : i64{1}; };
            for (i64 b; (b = cursor.fetch_add(1) * span) < m;) {
                for (i64 j = b; j < std::min(m, b + span); ++j) {
                    const size_t h = static_cast<size_t>(2 * a[j]);
                    std::array<i64, 4> core{};
                    std::array<wide, 4> square{};
                    seen.clear();
                    for (i64 s = first[h]; s < first[h + 2]; ++s) {
                        const i64 i = at[static_cast<size_t>(s)], u = units(i), v = lp[i];
                        const size_t side = kp[i] & 3;
                        Sum& q = of[static_cast<size_t>(gp[i])];
                        if (!q.has) {
                            q = Sum{};
                            q.has = true;
                            seen.push_back(gp[i]);
                        }
                        if (s < first[h + 1]) { q.core[side] += u; core[side] += u; }
                        q.low[side] += u * v;
                        here[static_cast<size_t>(v)] += u;
                        square[side] += static_cast<wide>(u) * v * v;
                    }
                    i64 beside = 0;
                    for (i64 k = 0; k < around; ++k) {
                        const i64 o = np[a[j] * around + k];
                        if (o < 0) break;
                        for (i64 s = first[static_cast<size_t>(2 * o)]; s < first[static_cast<size_t>(2 * o) + 1]; ++s) {
                            const i64 i = at[static_cast<size_t>(s)], u = units(i);
                            beside += u;
                            if (of[static_cast<size_t>(gp[i])].has) of[static_cast<size_t>(gp[i])].beside += u;
                        }
                    }
                    std::sort(seen.begin(), seen.end());
                    double alike = 0.0, found = 0.0, own = 0.0, in = 0.0, squares = 0.0;
                    for (size_t side = 0; side < 4; ++side) if (core[3 - side] > 0) squares += static_cast<double>(square[side]);
                    for (const i32 g : seen) {
                        Sum& q = of[static_cast<size_t>(g)];
                        const double usual = beside > 0 ? static_cast<double>(q.beside) / static_cast<double>(beside) : 0.0, rare = std::sqrt(all / held_[g]);
                        for (size_t side = 0; side < 4; ++side) {
                            if (core[3 - side] <= 0) continue;
                            const double like = (static_cast<double>(q.core[3 - side]) / static_cast<double>(core[3 - side]) - usual) * rare;
                            alike += static_cast<double>(q.core[side]) * like;
                            own += static_cast<double>(q.core[side]);
                            found += static_cast<double>(q.low[side]) * like;
                            in += static_cast<double>(q.low[side]);
                        }
                        q.has = false;
                    }
                    const double like = own > 0.0 && beside > 0 ? alike / own : 0.0, step = static_cast<double>(grain) * unit;
                    out[j] = own > 0.0 && beside > 0 ? (like * in - found) / step : 0.0;
                    top[j] = like * squares / (step * static_cast<double>(grain));
                }
            }
            const std::lock_guard<std::mutex> hold(lock);
            for (size_t v = 0; v < here.size(); ++v) held_at[v] += here[v];
        });
    }
    for (i64 v = 0; v <= grain; ++v) sp[v] = static_cast<double>(held_at[static_cast<size_t>(v)]) / unit;
    return py::make_tuple(missing, most, steps);
}


inline void trim_heap() {
#ifdef __GLIBC__
    (void)malloc_trim(0);
#endif
}
}  // namespace accel
