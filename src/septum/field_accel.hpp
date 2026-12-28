// Portable C++20 field acceleration primitives: parallel float64 radix sort,
// exact hash occupancy & first-occurrence deduplication, bounding-box-pruned
// 2D/3D nearest-nucleus lookup, and single-cover perimeter-exit tiled hill climb.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <atomic>
#include <bit>
#include <cmath>
#ifdef __GLIBC__
#include <malloc.h>
#endif
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "team.hpp"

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
struct NearTree {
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

    // Density at a pixel of this tile or next to it.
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
    double px, i64 h, i64 w, i64 L, double dz, i64 tile, int threads, Witness&& see = Witness{}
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
        std::vector<double> A, T;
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

// What the molecules see on the way: the density where they are, and the borders of their hill.  A molecule stands at a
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
    double px, i64 h, i64 w, i64 L, double dz, i64 tile, int threads
) {
    if (at.size() != M.n || h < 1 || w < 1 || L < 1 || tile < 1 || threads < 1 || !(px > 0.0) || !(dz > 0.0)) {
        throw std::invalid_argument("invalid climb_rims arguments");
    }
    py::array_t<float> level(at.size());
    std::fill_n(level.mutable_data(), at.size(), 0.0f);
    Buf<i64> none(static_cast<py::ssize_t>(0));
    Rims see{level.mutable_data(), M.has_w ? M.Wq : nullptr, {}};
    climb_forest(at, none, 2, M, K, blur_fn, px, h, w, L, dz, tile, threads, see);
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



inline py::array_t<double> nuclear_tops(
    Buf<i32> gene, Buf<i32> hill, Buf<bool> nuclear, Buf<bool> top, Buf<double> mass, i64 nh, int nt
) {
    const i64 n = gene.size();
    const bool has_m = (mass.size() == n && n > 0);
    if (gene.ndim() != 1 || hill.ndim() != 1 || nuclear.ndim() != 1 || top.ndim() != 1 || mass.ndim() != 1 ||
        hill.size() != n || nuclear.size() != n || top.size() != n ||
        (mass.size() != 0 && mass.size() != n) || nh < 0 || nt < 1) {
        throw std::invalid_argument("invalid nuclear_tops support");
    }
    py::array_t<double> out(static_cast<py::ssize_t>(nh));
    double* res = out.mutable_data();
    std::fill_n(res, nh, 0.0);
    if (n == 0 || nh == 0) return out;

    const i32* gp = gene.data();
    const i32* hp = hill.data();
    const bool* np_ = nuclear.data();
    const bool* tp = top.data();
    const double* mp = has_m ? mass.data() : nullptr;

    i32 max_g = -1;
    for (i64 i = 0; i < n; ++i) {
        if (gp[i] < 0) throw std::invalid_argument("negative gene id in nuclear_tops");
        if (hp[i] < 0 || static_cast<i64>(hp[i]) >= nh) throw std::invalid_argument("hill id out of range in nuclear_tops");
        if (gp[i] > max_g) max_g = gp[i];
    }
    const i64 G = static_cast<i64>(max_g) + 1;

    {
        py::gil_scoped_release go;
        std::vector<double> A(static_cast<std::size_t>(G), 0.0);
        std::vector<double> B(static_cast<std::size_t>(G), 0.0);
        std::vector<double> sa(static_cast<std::size_t>(nh), 0.0);
        std::vector<double> sb(static_cast<std::size_t>(nh), 0.0);
        std::vector<u8> has_top(static_cast<std::size_t>(nh), 0);
        std::vector<i64> h_cnt(static_cast<std::size_t>(nh), 0);
        double sumA = 0.0, sumB = 0.0;
        for (i64 i = 0; i < n; ++i) {
            const double w = has_m ? mp[i] : 1.0;
            const i32 g = gp[i];
            const i32 h = hp[i];
            if (np_[i]) {
                A[static_cast<std::size_t>(g)] += w;
                sa[static_cast<std::size_t>(h)] += w;
                sumA += w;
            } else {
                B[static_cast<std::size_t>(g)] += w;
                sb[static_cast<std::size_t>(h)] += w;
                sumB += w;
            }
            if (tp[i]) has_top[static_cast<std::size_t>(h)] = 1;
            ++h_cnt[static_cast<std::size_t>(h)];
        }
        const double total_all = sumA + sumB;
        std::vector<i64> active_hills;
        active_hills.reserve(static_cast<std::size_t>(nh));
        std::vector<i64> h_off(static_cast<std::size_t>(nh + 1), 0);
        i64 total_active = 0;
        for (i64 h = 0; h < nh; ++h) {
            h_off[static_cast<std::size_t>(h)] = total_active;
            if (has_top[static_cast<std::size_t>(h)]) {
                active_hills.push_back(h);
                total_active += h_cnt[static_cast<std::size_t>(h)];
            }
        }
        h_off[static_cast<std::size_t>(nh)] = total_active;
        if (!active_hills.empty()) {
        struct Rec {
            i32 g;
            u8 flags;
            double w;
        };
        std::vector<Rec> recs(static_cast<std::size_t>(total_active));
        std::vector<i64> cur = h_off;
        for (i64 i = 0; i < n; ++i) {
            const i32 h = hp[i];
            if (!has_top[static_cast<std::size_t>(h)]) continue;
            const i64 pos = cur[static_cast<std::size_t>(h)]++;
            recs[static_cast<std::size_t>(pos)] = {
                gp[i],
                static_cast<u8>((np_[i] ? 1u : 0u) | (tp[i] ? 2u : 0u)),
                has_m ? mp[i] : 1.0
            };
        }

        const i64 na = static_cast<i64>(active_hills.size());
        constexpr i64 chunk = 64;
        septum_mt::dynamic_pool(nt, (na + chunk - 1) / chunk, [&](std::atomic<i64>& next) {
            for (i64 b; (b = next.fetch_add(1) * chunk) < na;) {
                const i64 end_b = std::min(na, b + chunk);
                for (i64 idx = b; idx < end_b; ++idx) {
                    const i64 h = active_hills[static_cast<std::size_t>(idx)];
                    const i64 lo = h_off[static_cast<std::size_t>(h)];
                    const i64 hi = lo + h_cnt[static_cast<std::size_t>(h)];
                    std::sort(recs.begin() + lo, recs.begin() + hi,
                              [](const Rec& u, const Rec& v) { return u.g < v.g; });
                    const double denA = std::max(sumA - sa[static_cast<std::size_t>(h)], 1e-9);
                    const double denB = std::max(sumB - sb[static_cast<std::size_t>(h)], 1e-9);
                    double score = 0.0, many = 0.0;
                    for (i64 j = lo; j < hi;) {
                        const i32 g = recs[static_cast<std::size_t>(j)].g;
                        double here = 0.0, a_hg = 0.0, b_hg = 0.0;
                        while (j < hi && recs[static_cast<std::size_t>(j)].g == g) {
                            const Rec& rc = recs[static_cast<std::size_t>(j)];
                            if (rc.flags & 1u) a_hg += rc.w;
                            else b_hg += rc.w;
                            if (rc.flags & 2u) here += rc.w;
                            ++j;
                        }
                        if (here > 0.0) {
                            const double tot_g = A[static_cast<std::size_t>(g)] + B[static_cast<std::size_t>(g)];
                            if (tot_g > 0.0) {
                                const double more = (A[static_cast<std::size_t>(g)] - a_hg) / denA
                                                  - (B[static_cast<std::size_t>(g)] - b_hg) / denB;
                                score += here * more * total_all / tot_g;
                            }
                            many += here;
                        }
                    }
                    res[h] = (many > 0.0) ? (score / std::sqrt(std::max(many, 1e-9))) : 0.0;
                }
            }
        });
        }
    }
    return out;
}

inline bool solve_small_sys(int p, double M[8][8], const double rhs[8], double out[8]) noexcept {
    double a[8][9];
    for (int i = 0; i < p; ++i) {
        for (int j = 0; j < p; ++j) a[i][j] = M[i][j];
        a[i][p] = rhs[i];
    }
    for (int col = 0; col < p; ++col) {
        int piv = col;
        double best = std::abs(a[col][col]);
        for (int r = col + 1; r < p; ++r) {
            const double v = std::abs(a[r][col]);
            if (v > best) { best = v; piv = r; }
        }
        if (!(best > 1e-18) || !std::isfinite(best)) return false;
        if (piv != col) {
            for (int j = col; j <= p; ++j) std::swap(a[col][j], a[piv][j]);
        }
        const double inv = 1.0 / a[col][col];
        for (int r = col + 1; r < p; ++r) {
            const double f = a[r][col] * inv;
            for (int j = col + 1; j <= p; ++j) a[r][j] -= f * a[col][j];
        }
    }
    for (int i = p - 1; i >= 0; --i) {
        double s = a[i][p];
        for (int j = i + 1; j < p; ++j) s -= a[i][j] * out[j];
        out[i] = s / a[i][i];
        if (!std::isfinite(out[i])) return false;
    }
    return true;
}

inline py::tuple missed_fit(Buf<double> X, Buf<bool> has, Buf<double> count, int nt) {
    if (X.ndim() != 2 || has.ndim() != 1 || count.ndim() != 1 || nt < 1) {
        throw std::invalid_argument("invalid missed_fit dimensions");
    }
    const i64 n = X.shape(0);
    const i64 p64 = X.shape(1);
    if (p64 < 2 || p64 > 8 || has.size() != n) {
        throw std::invalid_argument("invalid missed_fit shape");
    }
    const int p = static_cast<int>(p64);
    const bool* hp = has.data();
    i64 n_has = 0;
    for (i64 i = 0; i < n; ++i) if (hp[i]) ++n_has;
    if (count.size() != n_has) {
        throw std::invalid_argument("count length must equal number of True entries in has");
    }

    py::array_t<double> out(static_cast<py::ssize_t>(n));
    double* res = out.mutable_data();
    std::fill_n(res, n, 0.0);
    if (n == 0 || n_has == 0 || n_has == n) {
        return py::make_tuple(out, 1.0);
    }

    const double* Xp = X.data();
    const double* cp = count.data();
    double q_post = 1.0;

    {
        py::gil_scoped_release go;
        std::vector<i64> has_idx;
        has_idx.reserve(static_cast<std::size_t>(n_has));
        double mean_cnt = 0.0;
        for (i64 i = 0; i < n; ++i) {
            if (hp[i]) has_idx.push_back(i);
        }
        for (i64 j = 0; j < n_has; ++j) mean_cnt += cp[j];
        mean_cnt /= static_cast<double>(n_has);

        double prior[8] = {};
        prior[0] = 0.0;
        for (int j = 1; j < p; ++j) prior[j] = 1e-3;
        const double t0_init = std::log(std::max(mean_cnt - 1.0, 1.0 / static_cast<double>(n_has)));
        double ln[20] = {};
        std::vector<double> chance(static_cast<std::size_t>(20 * n), 0.0);

        septum_mt::dynamic_pool(nt, 20, [&](std::atomic<i64>& next) {
            std::vector<double> kvec(static_cast<std::size_t>(n), 0.0);
            std::vector<double> svec(static_cast<std::size_t>(n), 0.0);
            std::vector<double> s_try(static_cast<std::size_t>(n), 0.0);

            auto eval_misfit = [&](const double bv[8], std::vector<double>& sv) -> double {
                double loss = 0.0;
                for (i64 i = 0; i < n; ++i) {
                    const double* xi = Xp + i * p;
                    double eta = 0.0;
                    for (int j = 0; j < p; ++j) eta += xi[j] * bv[j];
                    if (eta < -30.0) eta = -30.0;
                    else if (eta > 30.0) eta = 30.0;
                    const double si = 1.0 / (1.0 + std::exp(-eta));
                    sv[static_cast<std::size_t>(i)] = si;
                    const double sk = si * kvec[static_cast<std::size_t>(i)];
                    loss -= std::log(std::max(hp[i] ? sk : (1.0 - sk), 1e-300));
                }
                for (int j = 0; j < p; ++j) loss += 0.5 * prior[j] * bv[j] * bv[j];
                return loss;
            };

            for (i64 qi; (qi = next.fetch_add(1)) < 20;) {
                const double q = static_cast<double>(20 - qi) / 20.0;
                double b[8] = {};
                double t[2] = {t0_init, 0.0};
                for (int it = 0; it < 50; ++it) {
                    double M2[8][8] = {};
                    double g2[8] = {};
                    for (i64 j = 0; j < n_has; ++j) {
                        const double* xi = Xp + has_idx[static_cast<std::size_t>(j)] * p;
                        double eta = xi[0] * t[0] + xi[1] * t[1];
                        if (eta < -30.0) eta = -30.0;
                        else if (eta > 5.0) eta = 5.0;
                        const double m = q * std::exp(eta);
                        const double none = (1.0 - q) * std::exp(-m);
                        const double ki = 1.0 - none;
                        const double mn = (q + m) / ki;
                        const double sl = m / ki - (q + m) * m * none / (ki * ki);
                        const double wt = (sl * sl) / mn;
                        const double rh = ((cp[j] - mn) / mn) * sl;
                        M2[0][0] += wt * xi[0] * xi[0];
                        M2[0][1] += wt * xi[0] * xi[1];
                        M2[1][1] += wt * xi[1] * xi[1];
                        g2[0] += rh * xi[0];
                        g2[1] += rh * xi[1];
                    }
                    M2[1][0] = M2[0][1];
                    M2[0][0] += 1e-3;
                    M2[1][1] += 1e-3;
                    g2[0] -= 1e-3 * t[0];
                    g2[1] -= 1e-3 * t[1];
                    double step2[8] = {};
                    if (!solve_small_sys(2, M2, g2, step2)) break;
                    const double smax = std::max(std::abs(step2[0]), std::abs(step2[1]));
                    const double div = std::max(1.0, smax);
                    step2[0] /= div;
                    step2[1] /= div;
                    t[0] += step2[0];
                    t[1] += step2[1];
                    if (std::max(std::abs(step2[0]), std::abs(step2[1])) < 1e-6) break;
                }
                for (i64 i = 0; i < n; ++i) {
                    const double* xi = Xp + i * p;
                    double eta = xi[0] * t[0] + xi[1] * t[1];
                    if (eta < -30.0) eta = -30.0;
                    else if (eta > 5.0) eta = 5.0;
                    kvec[static_cast<std::size_t>(i)] = 1.0 - (1.0 - q) * std::exp(-q * std::exp(eta));
                }

                double old_loss = eval_misfit(b, svec);
                double damp = 1e-3;
                for (int it = 0; it < 100; ++it) {
                    double g[8] = {};
                    double H[8][8] = {};
                    for (i64 i = 0; i < n; ++i) {
                        const double* xi = Xp + i * p;
                        const double si = svec[static_cast<std::size_t>(i)];
                        const double ki = kvec[static_cast<std::size_t>(i)];
                        const double oms = 1.0 - si;
                        const double rest = std::max(1.0 - si * ki, 1e-12);
                        const double gi = hp[i] ? oms : (-si * oms * ki / rest);
                        const double wi = si * oms * oms * ki / rest + 1e-9;
                        for (int a = 0; a < p; ++a) {
                            const double xa = xi[a];
                            g[a] += xa * gi;
                            const double wxa = wi * xa;
                            for (int c = a; c < p; ++c) H[a][c] += wxa * xi[c];
                        }
                    }
                    for (int a = 0; a < p; ++a) {
                        g[a] -= prior[a] * b[a];
                        H[a][a] += prior[a];
                        for (int c = 0; c < a; ++c) H[a][c] = H[c][a];
                    }
                    bool accepted = false;
                    double new_loss = std::numeric_limits<double>::infinity();
                    double b_try[8] = {};
                    while (damp < 1e9) {
                        double Hd[8][8];
                        for (int a = 0; a < p; ++a) {
                            for (int c = 0; c < p; ++c) Hd[a][c] = H[a][c];
                            Hd[a][a] += damp * H[a][a];
                        }
                        double delta[8] = {};
                        if (solve_small_sys(p, Hd, g, delta)) {
                            for (int a = 0; a < p; ++a) b_try[a] = b[a] + delta[a];
                            new_loss = eval_misfit(b_try, s_try);
                            if (new_loss < old_loss) {
                                accepted = true;
                                break;
                            }
                        }
                        damp *= 6.0;
                    }
                    if (!accepted) break;
                    const double gained = old_loss - new_loss;
                    for (int a = 0; a < p; ++a) b[a] = b_try[a];
                    svec.swap(s_try);
                    old_loss = new_loss;
                    damp = std::max(damp / 6.0, 1e-6);
                    if (gained < 1e-6) break;
                }
                ln[qi] = -old_loss;
                double* crow = chance.data() + static_cast<std::size_t>(qi * n);
                for (i64 i = 0; i < n; ++i) {
                    if (!hp[i]) {
                        const double si = svec[static_cast<std::size_t>(i)];
                        const double ki = kvec[static_cast<std::size_t>(i)];
                        crow[i] = si * (1.0 - ki) / std::max(1.0 - si * ki, 1e-12);
                    }
                }
            }
        });
        // Exact 50/50 point-null prior: P(q = 1) = 0.5, P(q < 1) = 0.5 split uniformly across the 19 sub-unit shares.
        const double sub_pen = std::log(19.0);
        for (int qi = 1; qi < 20; ++qi) ln[qi] -= sub_pen;
        double mx = ln[0];
        for (int qi = 1; qi < 20; ++qi) if (ln[qi] > mx) mx = ln[qi];
        double wq[20], wsum = 0.0;
        for (int qi = 0; qi < 20; ++qi) {
            wq[qi] = std::exp(ln[qi] - mx);
            wsum += wq[qi];
        }
        q_post = 0.0;
        for (int qi = 0; qi < 20; ++qi) {
            wq[qi] /= wsum;
            q_post += wq[qi] * (static_cast<double>(20 - qi) / 20.0);
        }
        for (int qi = 0; qi < 20; ++qi) {
            const double w = wq[qi];
            const double* crow = chance.data() + static_cast<std::size_t>(qi * n);
            for (i64 i = 0; i < n; ++i) res[i] += w * crow[i];
        }
    }
    return py::make_tuple(out, q_post);
}


inline void trim_heap() {
#ifdef __GLIBC__
    (void)malloc_trim(0);
#endif
}
}  // namespace accel
