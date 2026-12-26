// SEPTUM v0.15.0 hardened C++20 spatial field kernels.
//
// Voting and hill climbing work tile by tile on exact 64-bit integer (passes() allocates L*H*W for P < INT32_MAX)
// molecule weights per pixel, with fixed summation order and -ffp-contract=off so results are
// bit-identical across molecule order, tile boundaries, thread counts, and SIMD widths.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "team.hpp"

#if defined(__x86_64__) && defined(__GLIBC__) && defined(__GNUC__) && !defined(__clang__)
#define SEPTUM_WIDE __attribute__((target_clones("arch=x86-64-v4", "arch=x86-64-v3", "default")))
#else
#define SEPTUM_WIDE
#endif

namespace py = pybind11;
using i32 = int32_t;
using i64 = int64_t;
using u8 = uint8_t;
using u16 = uint16_t;
template <class T> using In = py::array_t<T, py::array::c_style>;

namespace {

// Molecules grouped by square cells of a given side; Zl is the int32 layer of each molecule (unused when L == 1).
// Wq holds optional positive fixed-point integer weights (empty => unit weight 1 per molecule).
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

    // Accumulate exact 64-bit integer subpixel weights in [r0, r0+H) x [c0, c0+W) x [0, L).
    // Uses guarded signed index arithmetic (never forms out-of-bounds base pointers before C).
    i64 fill(i64* C, int which, double px, i64 r0, i64 c0, i64 L_, i64 H, i64 W) const {
        std::fill(C, C + L_ * H * W, 0);
        const double ya = (r0 - 1) * px, yb = (r0 + H) * px;
        const double xa = (c0 - 1) * px, xb = (c0 + W) * px;
        const i64 b0 = std::max<i64>(0, static_cast<i64>(ya / side));
        const i64 b1 = std::min<i64>(ny, static_cast<i64>(std::max(yb, 0.0) / side) + 1);
        const i64 a0 = std::max<i64>(0, static_cast<i64>(xa / side));
        const i64 a1 = std::min<i64>(nx, static_cast<i64>(std::max(xb, 0.0) / side) + 1);
        i64 found = 0;
        for (i64 b = b0; b < b1; ++b)
            for (i64 a = a0; a < a1; ++a)
                for (i64 i = start[b * nx + a]; i < start[b * nx + a + 1]; ++i) {
                    if (which < 2 && half[i] != which) continue;
                    const double y = static_cast<double>(Y[i]) / px;
                    const double x = static_cast<double>(X[i]) / px;
                    const i64 iy = static_cast<i64>(std::floor(y));
                    const i64 ix = static_cast<i64>(std::floor(x));
                    const i64 r = iy - r0, c = ix - c0;
                    if (r < -1 || r >= H || c < -1 || c >= W) continue;
                    const i64 v = static_cast<i64>((y - static_cast<double>(iy)) * PART + 0.5);
                    const i64 u = static_cast<i64>((x - static_cast<double>(ix)) * PART + 0.5);
                    const i64 l_idx = (L_ > 1) ? static_cast<i64>(Zl[i]) : 0;
                    const i64 base = (l_idx * H + r) * W + c;
                    const i64 wm = has_w ? Wq[i] : 1;
                    ++found;
                    if (r >= 0) {
                        if (c >= 0) C[base] += wm * (PART - v) * (PART - u);
                        if (c + 1 < W) C[base + 1] += wm * (PART - v) * u;
                    }
                    if (r + 1 < H) {
                        if (c >= 0) C[base + W] += wm * v * (PART - u);
                        if (c + 1 < W) C[base + W + 1] += wm * v * u;
                    }
                }
        return found;
    }
};

struct Kernel {
    std::vector<double> k, kz;
    i64 m() const { return static_cast<i64>(k.size()) - 1; }
    i64 mz() const { return static_cast<i64>(kz.size()) - 1; }
};

// S = C smoothed by separable half-kernels k (in-plane) and kz (across layers).
SEPTUM_WIDE void blur(const i64* C, double* S, double* T, const Kernel& K, i64 L, i64 H, i64 W) {
    const i64 m = K.m(), mz = K.mz();
    for (i64 l = 0; l < L; ++l) {
        for (i64 r = 0; r < H; ++r) {
            double* t = T + r * W;
            const i64* c0 = C + (l * H + r) * W;
            for (i64 c = 0; c < W; ++c) t[c] = K.kz[0] * static_cast<double>(c0[c]);
            for (i64 q = 1; q <= mz; ++q) {
                if (l - q >= 0) {
                    const i64* a = C + ((l - q) * H + r) * W;
                    for (i64 c = 0; c < W; ++c) t[c] += K.kz[q] * static_cast<double>(a[c]);
                }
                if (l + q < L) {
                    const i64* a = C + ((l + q) * H + r) * W;
                    for (i64 c = 0; c < W; ++c) t[c] += K.kz[q] * static_cast<double>(a[c]);
                }
            }
        }
        for (i64 r = m; r < H - m; ++r) {
            double* o = S + (l * H + r) * W;
            const double* t = T + r * W;
            for (i64 c = 0; c < W; ++c) o[c] = K.k[0] * t[c];
            for (i64 q = 1; q <= m; ++q) {
                const double *u = T + (r - q) * W, *d = T + (r + q) * W, w = K.k[q];
                for (i64 c = 0; c < W; ++c) o[c] += w * (u[c] + d[c]);
            }
        }
        for (i64 r = m; r < H - m; ++r) {
            double *o = S + (l * H + r) * W, *t = T + r * W;
            for (i64 c = m; c < W - m; ++c) t[c] = K.k[0] * o[c];
            for (i64 q = 1; q <= m; ++q) {
                const double w = K.k[q];
                for (i64 c = m; c < W - m; ++c) t[c] += w * (o[c - q] + o[c + q]);
            }
            for (i64 c = m; c < W - m; ++c) o[c] = t[c];
        }
    }
}

Molecules molecules(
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

Kernel kernel(const In<double>& k, const In<double>& kz) {
    return {std::vector<double>(k.data(), k.data() + k.size()), std::vector<double>(kz.data(), kz.data() + kz.size())};
}

inline int sign2(double c, double p, double q) {
    return (c > p && c > q) ? 1 : ((c < p && c < q) ? -1 : 0);
}

}  // namespace

// Molecules grouped by square cells of the given side: first molecule of every cell, and permutation order.
static py::tuple cell_sort(In<float> X, In<float> Y, double side, i64 nx, i64 ny) {
    const i64 n = X.size();
    if (Y.size() != n || n >= std::numeric_limits<i32>::max() || nx < 1 || ny < 1 || !(side > 0.0)) {
        throw std::invalid_argument("bad cell_sort arguments");
    }
    py::array_t<i64> start_(nx * ny + 1);
    py::array_t<i32> order_(n);
    i64* start = start_.mutable_data();
    i32* order = order_.mutable_data();
    const float *x = X.data(), *y = Y.data();
    {
        py::gil_scoped_release go;
        std::fill(start, start + nx * ny + 1, 0);
        auto cell = [&](i64 i) {
            const i64 cy = std::clamp<i64>(static_cast<i64>(static_cast<double>(y[i]) / side), 0, ny - 1);
            const i64 cx = std::clamp<i64>(static_cast<i64>(static_cast<double>(x[i]) / side), 0, nx - 1);
            return cy * nx + cx;
        };
        for (i64 i = 0; i < n; ++i) ++start[cell(i) + 1];
        for (i64 c = 0; c < nx * ny; ++c) start[c + 1] += start[c];
        for (i64 i = 0; i < n; ++i) order[start[cell(i)]++] = static_cast<i32>(i);
        for (i64 c = nx * ny; c > 0; --c) start[c] = start[c - 1];
        start[0] = 0;
    }
    return py::make_tuple(start_, order_);
}

// Deals the genes to two halves so that both see every kind of cell.  From the most to the least frequent (`order`), each
// gene goes to the half in which fewer of its neighbours are, the molecules in the same squares; without neighbours, to the
// lighter half.  A gene that makes up most of its own surroundings cannot be matched by any other and is shared out by place
// (2, see `by_place`).  What is learned on one side of the field is used on the other, so that the deal knows nothing of the
// noise it is used on.  Returns 0, 1 or 2 for every molecule.
static py::array_t<u8> deal(In<i32> gene_, In<i64> Wq, In<i64> start_, i64 nx, i64 ny, In<i64> order_) {
    const i64 n = gene_.size(), G = order_.size();
    if (start_.size() != nx * ny + 1 || start_.at(nx * ny) != n || (Wq.size() != 0 && Wq.size() != n)) {
        throw std::invalid_argument("arrays do not fit together");
    }
    const i32* gene = gene_.data();
    const i64 *start = start_.data(), *order = order_.data(), *wq = Wq.size() ? Wq.data() : nullptr;
    for (i64 i = 0; i < n; ++i) if (gene[i] < 0 || gene[i] >= G) throw std::invalid_argument("gene out of range");
    for (i64 q = 0; q < G; ++q) if (order[q] < 0 || order[q] >= G) throw std::invalid_argument("order out of range");
    py::array_t<u8> half_(n);
    u8* half = half_.mutable_data();
    {
        py::gil_scoped_release go;
        // The field is cut where half of the molecules lie on either side.
        std::vector<i64> column(nx, 0);
        for (i64 b = 0; b < ny; ++b) for (i64 a = 0; a < nx; ++a) column[a] += start[b * nx + a + 1] - start[b * nx + a];
        i64 cut = 0;
        for (i64 met = 0; cut < nx && 2 * met < n; ++cut) met += column[cut];
        cut = (nx >= 2) ? std::clamp<i64>(cut, 1, nx - 1) : 0;
        std::vector<double> total(G, 0.0);
        for (i64 i = 0; i < n; ++i) total[gene[i]] += wq ? static_cast<double>(wq[i]) : 1.0;
        std::vector<u8> side(2 * G, 0);
        for (int part = 0; part < 2; ++part) {
            const i64 a0 = part ? cut : 0, a1 = part ? nx : cut, wide = a1 - a0;
            // Molecules of every gene in the order of their squares.
            std::vector<i64> first(G + 1, 0);
            auto each = [&](auto&& f) {
                for (i64 b = 0; b < ny; ++b)
                    for (i64 a = a0; a < a1; ++a)
                        for (i64 i = start[b * nx + a]; i < start[b * nx + a + 1]; ++i) f(i, b * wide + a - a0);
            };
            each([&](i64 i, i64) { ++first[gene[i] + 1]; });
            for (i64 g = 0; g < G; ++g) first[g + 1] += first[g];
            std::vector<i64> square(first[G]);
            std::vector<double> mass(wq ? first[G] : 0);
            {
                std::vector<i64> at(first.begin(), first.end() - 1);
                each([&](i64 i, i64 s) {
                    const i64 t = at[gene[i]]++;
                    square[t] = s;
                    if (wq) mass[t] = static_cast<double>(wq[i]);
                });
            }
            // Per square: what was dealt to each half so far, and all there is.
            std::vector<double> in(3 * ny * wide, 0.0);
            for (i64 t = 0; t < first[G]; ++t) in[3 * square[t] + 2] += wq ? mass[t] : 1.0;
            double held[2] = {0.0, 0.0};
            for (i64 q = 0; q < G; ++q) {
                const i64 g = order[q];
                auto squares = [&](auto&& f) {
                    for (i64 i = first[g], j; i < first[g + 1]; i = j) {
                        double c = 0.0, self = 0.0;
                        for (j = i; j < first[g + 1] && square[j] == square[i]; ++j) {
                            const double m = wq ? mass[j] : 1.0;
                            c += m;
                            self += m * m;
                        }
                        f(square[i], c, self);
                    }
                };
                double near[2] = {0.0, 0.0}, own = 0.0, all = 0.0;
                squares([&](i64 s, double c, double self) {
                    near[0] += c * in[3 * s];
                    near[1] += c * in[3 * s + 1];
                    own += c * c - self;
                    all += c * in[3 * s + 2] - self;
                });
                const int k = (all == 0.0 || 2.0 * own > all) ? 2 : (near[0] != near[1] ? near[1] < near[0] : held[1] < held[0]);
                const double to[2] = {k == 2 ? 0.5 : (k == 0 ? 1.0 : 0.0), k == 2 ? 0.5 : (k == 1 ? 1.0 : 0.0)};
                squares([&](i64 s, double c, double) { in[3 * s] += to[0] * c; in[3 * s + 1] += to[1] * c; });
                held[0] += to[0] * total[g];
                held[1] += to[1] * total[g];
                side[part * G + g] = static_cast<u8>(k);
            }
        }
        for (i64 g = 0; g < G; ++g)
            if (side[g] == 2 || side[G + g] == 2) side[g] = side[G + g] = 2;
        for (i64 b = 0; b < ny; ++b)
            for (i64 a = 0; a < nx; ++a)
                for (i64 i = start[b * nx + a]; i < start[b * nx + a + 1]; ++i) half[i] = side[(a < cut ? 1 : 0) * G + gene[i]];
    }
    return half_;
}

// Shares the molecules marked 2 in `half` out to the halves by place: by the colour of their square on a chequerboard.
//
// A duplicate has the gene of its original and is its nearest neighbour.  So a molecule whose nearest neighbour has its gene
// goes with that neighbour, and both stay together when a line of the board runs between them.
static void by_place(
    py::array_t<u8, py::array::c_style> half_, In<float> X, In<float> Y, In<i32> gene_, In<i64> start_,
    double side, i64 nx, i64 ny, double square, int threads
) {
    const i64 n = X.size();
    if (Y.size() != n || gene_.size() != n || half_.size() != n || start_.size() != nx * ny + 1 || start_.at(nx * ny) != n ||
        !(square > 0.0) || !(side > 0.0) || n >= std::numeric_limits<i32>::max()) {
        throw std::invalid_argument("arrays do not fit together");
    }
    const float *x = X.data(), *y = Y.data();
    const i32* gene = gene_.data();
    const i64* start = start_.data();
    u8* half = half_.mutable_data();
    py::gil_scoped_release go;
    std::vector<i64> who;
    for (i64 i = 0; i < n; ++i) if (half[i] == 2) who.push_back(i);
    const i64 m = static_cast<i64>(who.size()), chunk = 4096, blocks = (m + chunk - 1) / chunk;
    if (m == 0) return;
    const std::vector<u8> orig(half, half + n);                      // immutable snapshot for race-free cross-cut inheritance
    std::vector<i32> to(n);                                          // fixed-half molecules self-terminate with to[k] = k
    std::iota(to.begin(), to.end(), 0);
    auto before = [&](i64 i, i64 j) { return y[i] != y[j] ? y[i] < y[j] : (x[i] != x[j] ? x[i] < x[j] : i < j); };
    septum_mt::dynamic_pool(threads, blocks, [&](std::atomic<i64>& next) {
        for (i64 t; (t = next.fetch_add(1)) < blocks;)
            for (i64 q = t * chunk; q < std::min(m, (t + 1) * chunk); ++q) {
                const i64 i = who[q];
                const i64 a = std::clamp<i64>(static_cast<i64>(static_cast<double>(x[i]) / side), 0, nx - 1);
                const i64 b = std::clamp<i64>(static_cast<i64>(static_cast<double>(y[i]) / side), 0, ny - 1);
                double best = std::numeric_limits<double>::infinity();
                i64 pick = i;
                auto look = [&](i64 v, i64 u) {
                    if (v < 0 || v >= ny || u < 0 || u >= nx) return;
                    for (i64 j = start[v * nx + u]; j < start[v * nx + u + 1]; ++j) {
                        if (j == i) continue;
                        const double dx = static_cast<double>(x[j]) - x[i], dy = static_cast<double>(y[j]) - y[i];
                        const double e = dx * dx + dy * dy;
                        if (e < best) { best = e; pick = i; }
                        if (e == best && gene[j] == gene[i] && (pick == i || before(j, pick))) pick = j;
                    }
                };
                for (i64 r = 0; r <= std::max(nx, ny) && (r == 0 || ((r - 1) * side) * ((r - 1) * side) <= best); ++r)
                    for (i64 v = b - r; v <= b + r; ++v) {
                        if (v == b - r || v == b + r) {
                            for (i64 u = a - r; u <= a + r; ++u) look(v, u);
                        } else {
                            look(v, a - r);
                            look(v, a + r);
                        }
                    }
                to[i] = static_cast<i32>(pick);
            }
    });
    septum_mt::dynamic_pool(threads, blocks, [&](std::atomic<i64>& next) {
        for (i64 t; (t = next.fetch_add(1)) < blocks;)
            for (i64 q = t * chunk; q < std::min(m, (t + 1) * chunk); ++q) {
                i64 j = who[q];                                      // follow the neighbours to the fixed molecule or pair ending the chain
                while (to[j] != j && to[to[j]] != j) j = to[j];
                if (before(to[j], j)) j = to[j];
                half[who[q]] = orig[j] < 2
                    ? orig[j]
                    : static_cast<u8>((static_cast<i64>(x[j] / square) + static_cast<i64>(y[j] / square)) & 1);
            }
    });
}

// Between two neighbouring hills of the smoothed density there is a highest pass.  Returns the pairs of neighbours, those
// whose pass lies below half of the lower peak, and the pieces the field falls into when hills are joined across all other
// passes: one over the sum of the squared shares of the molecules, so that many small pieces do not hide a large one.
// `unit` is the weight of one molecule; hills that hold less than one are left out.
static py::tuple passes(
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, double dz, double unit
) {
    const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const Kernel K = kernel(k, kz);
    const i64 m = K.m(), H = h + 2 * m, W = w + 2 * m, hw = h * w, P = hw * L;
    if (P >= std::numeric_limits<i32>::max()) throw std::invalid_argument("the map is too large");
    i64 pairs = 0, low = 0;
    double pieces = 0.0;
    {
        py::gil_scoped_release go;
        constexpr double D = 0.7071067811865476;
        const int dl[10] = {0, 0, 0, 0, 0, 0, 0, 0, 1, -1};
        const int dy[10] = {0, 0, 1, -1, 1, 1, -1, -1, 0, 0};
        const int dx[10] = {1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
        const double near[10] = {1, 1, 1, 1, D, D, D, D, 1.0 / dz, 1.0 / dz};
        std::vector<i64> C(L * H * W);
        std::vector<double> S(L * H * W);
        {
            std::vector<double> T(H * W);
            M.fill(C.data(), 2, px, -m, -m, L, H, W);
            blur(C.data(), S.data(), T.data(), K, L, H, W);
        }
        auto at = [&](i64 p) { return ((p / hw) * H + (p % hw) / w + m) * W + p % w + m; };      // a pixel in the map with its margin
        auto step = [&](i64 p, int d) -> i64 {
            const i64 l = p / hw + dl[d], r = (p % hw) / w + dy[d], c = p % w + dx[d];
            return (l < 0 || l >= L || r < 0 || r >= h || c < 0 || c >= w) ? -1 : (l * h + r) * w + c;
        };
        // Every pixel leads uphill to a peak.
        std::vector<i32> to(P), hill(P, -1), way;
        for (i64 p = 0; p < P; ++p) {
            const double v = S[at(p)];
            double best = 0.0;
            i64 q = p;
            for (int d = 0; d < 10; ++d) {
                const i64 u = step(p, d);
                if (u < 0) continue;
                const double e = (S[at(u)] - v) * near[d];
                if (e > best) { best = e; q = u; }
            }
            to[p] = static_cast<i32>(q);
        }
        std::vector<double> top, mass;
        for (i64 p = 0; p < P; ++p) {
            i32 q = static_cast<i32>(p);
            way.clear();
            while (hill[q] < 0 && to[q] != q) { way.push_back(q); q = to[q]; }
            if (hill[q] < 0) {
                hill[q] = static_cast<i32>(top.size());
                top.push_back(S[at(q)]);
                mass.push_back(0.0);
            }
            for (i32 u : way) hill[u] = hill[q];
            mass[hill[p]] += static_cast<double>(C[at(p)]) / static_cast<double>(Molecules::PART * Molecules::PART);
        }
        // The highest pass between every two neighbours.
        struct Pass { i32 a, b; double v; };
        std::vector<Pass> all;
        for (i64 p = 0; p < P; ++p)
            for (int d : {0, 2, 4, 5, 8}) {
                const i64 u = step(p, d);
                if (u < 0 || hill[p] == hill[u] || mass[hill[p]] < unit || mass[hill[u]] < unit) continue;
                all.push_back({std::min(hill[p], hill[u]), std::max(hill[p], hill[u]), std::min(S[at(p)], S[at(u)])});
            }
        std::sort(all.begin(), all.end(), [](const Pass& p, const Pass& q) {
            return p.a != q.a ? p.a < q.a : (p.b != q.b ? p.b < q.b : p.v > q.v);
        });
        all.erase(std::unique(all.begin(), all.end(), [](const Pass& p, const Pass& q) { return p.a == q.a && p.b == q.b; }), all.end());
        pairs = static_cast<i64>(all.size());
        for (const Pass& p : all) low += 2.0 * p.v < std::min(top[p.a], top[p.b]);
        // Hills joined from the highest pass down, unless the pass lies below half of the lower peak.
        std::sort(all.begin(), all.end(), [](const Pass& p, const Pass& q) {
            return p.v != q.v ? p.v > q.v : (p.a != q.a ? p.a < q.a : p.b < q.b);
        });
        std::vector<i32> up(top.size());
        for (size_t i = 0; i < up.size(); ++i) up[i] = static_cast<i32>(i);
        auto root = [&](i32 i) { while (up[i] != i) i = up[i] = up[up[i]]; return i; };
        for (const Pass& p : all) {
            i32 a = root(p.a), b = root(p.b);
            if (a == b || 2.0 * p.v < std::min(top[a], top[b])) continue;
            if (top[a] < top[b]) std::swap(a, b);
            up[b] = a;
            mass[a] += mass[b];
            mass[b] = 0.0;
        }
        double sum = 0.0, squares = 0.0;
        for (double v : mass) { sum += v; squares += v * v; }
        if (squares > 0.0) pieces = sum * sum / squares;
    }
    return py::make_tuple(pairs, low, pieces);
}

// Contour-tangential split-gene bump/dip voting returning (up, dn, no, seen, highest):
//   up: both halves say bump, dn: both say dip, no: they contradict each other.
// Under the fair-coin null (noise, ramps, edges, optical duplicates) they agree half of the time; bodies elevate (up, dn).
static py::tuple vote_map(
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, i64 step, i64 rad, i64 tile, int threads
) {
    const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const Kernel K = kernel(k, kz);
    const i64 py_ = (h + step - 1) / step, qx = (w + step - 1) / step;
    const i64 m = K.m(), g = m + rad;
    const i64 ty = (py_ + tile - 1) / tile, tx = (qx + tile - 1) / tile;
    const i64 o = step / 2, l0 = ((L - 1) / 2) % 2;
    py::array_t<u16> up_({py_, qx}), dn_({py_, qx}), no_({py_, qx});
    py::array_t<bool> seen_({py_, qx});
    u16 *up = up_.mutable_data(), *dn = dn_.mutable_data(), *no = no_.mutable_data();
    bool* seen = seen_.mutable_data();
    double highest = 0.0;
    {
        py::gil_scoped_release go;
        std::fill(up, up + py_ * qx, 0);
        std::fill(dn, dn + py_ * qx, 0);
        std::fill(no, no + py_ * qx, 0);
        std::fill(seen, seen + py_ * qx, false);
        i64 ry[4], rx[4];
        double cs[4], sn[4];
        constexpr double pi = 3.141592653589793;
        for (int q = 0; q < 4; ++q) {
            cs[q] = std::cos(q * pi / 4.0);
            sn[q] = std::sin(q * pi / 4.0);
            ry[q] = static_cast<i64>(std::rint(rad * sn[q]));
            rx[q] = static_cast<i64>(std::rint(rad * cs[q]));
        }
        std::vector<double> top(ty * tx, 0.0);
        septum_mt::dynamic_pool(threads, ty * tx, [&](std::atomic<i64>& next) {
            const i64 most = tile * step + 2 * g;
            std::vector<i64> C(L * most * most);
            std::vector<double> T(most * most), A(L * most * most), B(L * most * most);
            for (i64 t; (t = next.fetch_add(1)) < ty * tx;) {
                const i64 i0 = (t / tx) * tile, j0 = (t % tx) * tile;
                const i64 i1 = std::min(i0 + tile, py_), j1 = std::min(j0 + tile, qx);
                const i64 r0 = i0 * step - g, c0 = j0 * step - g;
                const i64 H = (i1 - i0) * step + 2 * g, W = (j1 - j0) * step + 2 * g;
                i64 n_tile = M.fill(C.data(), 0, px, r0, c0, L, H, W);
                blur(C.data(), A.data(), T.data(), K, L, H, W);
                n_tile += M.fill(C.data(), 1, px, r0, c0, L, H, W);
                if (n_tile == 0) continue;
                blur(C.data(), B.data(), T.data(), K, L, H, W);
                double big = 0.0;
                for (i64 i = i0; i < i1; ++i)
                    for (i64 j = j0; j < j1; ++j) {
                        const i64 gr = i * step + o, gc = j * step + o, at = i * qx + j;
                        if (gr >= h || gc >= w) continue;
                        for (i64 l = l0; l < L; l += 2) {
                            const double* a = A.data() + ((l * H + gr - r0) * W + gc - c0);
                            const double* b = B.data() + ((l * H + gr - r0) * W + gc - c0);
                            const double ca = *a, cb = *b;
                            if (ca == 0.0 && cb == 0.0) continue;
                            seen[at] = true;
                            big = std::max(big, ca + cb);
                            double gy = 0.0, gx = 0.0;
                            for (int q = 0; q < 4; ++q) {
                                const i64 d = ry[q] * W + rx[q];
                                const double u = (a[d] + b[d]) - (a[-d] + b[-d]);
                                gy += u * sn[q];
                                gx += u * cs[q];
                            }
                            const double e = std::sqrt(gy * gy + gx * gx);
                            if (e > 0.0) { gy /= e; gx /= e; } else { gy = 0.0; gx = 1.0; }
                            const i64 dy = static_cast<i64>(std::rint(rad * gx));
                            const i64 dx = static_cast<i64>(std::rint(-rad * gy));
                            if (!(gr + dy >= 0 && gr + dy < h && gc + dx >= 0 && gc + dx < w &&
                                  gr - dy >= 0 && gr - dy < h && gc - dx >= 0 && gc - dx < w)) continue;
                            const i64 d = dy * W + dx;
                            const int va = sign2(ca, a[d], a[-d]);
                            const int vb = sign2(cb, b[d], b[-d]);
                            if (va * vb == -1) ++no[at];
                            else if (va == 1 && vb == 1) ++up[at];
                            else if (va == -1 && vb == -1) ++dn[at];
                        }
                    }
                top[t] = big;
            }
        });
        for (double v : top) highest = std::max(highest, v / static_cast<double>(Molecules::PART * Molecules::PART));
    }
    return py::make_tuple(up_, dn_, no_, seen_, highest);
}

// Split-gene bump/dip voting along depth (z) relative to the global axial profile.
static py::tuple depth_votes(
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, i64 step, i64 rad, i64 tile, int threads
) {
    const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const Kernel K = kernel(k, kz);
    const i64 py_ = (h + step - 1) / step, qx = (w + step - 1) / step;
    const i64 m = K.m(), ty = (py_ + tile - 1) / tile, tx = (qx + tile - 1) / tile;
    const i64 o = step / 2, mz = K.mz();
    i64 sum[4] = {0, 0, 0, 0};
    {
        py::gil_scoped_release go;
        std::vector<double> raw(2 * L, 0.0), prof(2 * L);
        for (i64 i = 0; i < M.n; ++i) {
            if (M.half[i] > 1) throw std::invalid_argument("gene rail must be 0 or 1");
            raw[M.half[i] * L + M.Zl[i]] += M.has_w ? static_cast<double>(M.Wq[i]) : 1.0;
        }
        auto smooth = [&](const double* a, double* out) {
            for (i64 l = 0; l < L; ++l) {
                double v = K.kz[0] * a[l];
                for (i64 q = 1; q <= std::min(mz, L); ++q)
                    v += K.kz[q] * ((l >= q ? a[l - q] : 0.0) + (l + q < L ? a[l + q] : 0.0));
                out[l] = v;
            }
        };
        smooth(raw.data(), prof.data());
        smooth(raw.data() + L, prof.data() + L);
        std::vector<i64> out(4 * ty * tx, 0);
        septum_mt::dynamic_pool(threads, ty * tx, [&](std::atomic<i64>& next) {
            const i64 most = tile * step + 2 * m;
            std::vector<i64> C(L * most * most);
            std::vector<double> D(2 * tile * tile * L), row(most), A(2 * L);
            for (i64 t; (t = next.fetch_add(1)) < ty * tx;) {
                const i64 i0 = (t / tx) * tile, j0 = (t % tx) * tile;
                const i64 i1 = std::min(i0 + tile, py_), j1 = std::min(j0 + tile, qx);
                const i64 r0 = i0 * step - m, c0 = j0 * step - m;
                const i64 H = (i1 - i0) * step + 2 * m, W = (j1 - j0) * step + 2 * m;
                i64 found = 0;
                std::fill(D.begin(), D.end(), 0.0);
                for (int g = 0; g < 2; ++g) {
                    const i64 n_tile = M.fill(C.data(), g, px, r0, c0, L, H, W);
                    found += n_tile;
                    if (n_tile == 0) continue;
                    for (i64 l = 0; l < L; ++l)
                        for (i64 i = i0; i < i1; ++i) {
                            const i64 r = i * step + o - r0;
                            if (r + m >= H) continue;
                            const i64* c = C.data() + (l * H + r) * W;
                            for (i64 q = 0; q < W; ++q) row[q] = K.k[0] * static_cast<double>(c[q]);
                            for (i64 a = 1; a <= m; ++a)
                                for (i64 q = 0; q < W; ++q)
                                    row[q] += K.k[a] * static_cast<double>(c[q - a * W] + c[q + a * W]);
                            for (i64 j = j0; j < j1; ++j) {
                                const i64 b = j * step + o - c0;
                                if (b + m >= W) continue;
                                double v = K.k[0] * row[b];
                                for (i64 a = 1; a <= m; ++a) v += K.k[a] * (row[b - a] + row[b + a]);
                                D[((g * tile + i - i0) * tile + j - j0) * L + l] = v;
                            }
                        }
                }
                if (found == 0) continue;
                for (i64 i = i0; i < i1; ++i)
                    for (i64 j = j0; j < j1; ++j) {
                        if (i * step + o >= h || j * step + o >= w) continue;
                        smooth(D.data() + ((i - i0) * tile + j - j0) * L, A.data());
                        smooth(D.data() + ((tile + i - i0) * tile + j - j0) * L, A.data() + L);
                        i64 nu = 0, nd = 0, nn = 0;
                        for (i64 l = rad + ((((L - 1) / 2 - rad) % 2) + 2) % 2; l < L - rad; l += 2) {
                            int v[2];
                            for (int g = 0; g < 2; ++g) {
                                const double *a = A.data() + g * L, *p = prof.data() + g * L;
                                const double c = a[l], u = a[l - rad], d = a[l + rad];
                                const double cu = c * p[l - rad] - u * p[l], cd = c * p[l + rad] - d * p[l];
                                v[g] = (c > u && c > d && cu > 0.0 && cd > 0.0) ? 1 :
                                       ((c < u && c < d && cu < 0.0 && cd < 0.0) ? -1 : 0);
                            }
                            if (v[0] * v[1] == -1) ++nn;
                            else if (v[0] == 1 && v[1] == 1) ++nu;
                            else if (v[0] == -1 && v[1] == -1) ++nd;
                        }
                        out[4 * t] += nu;
                        out[4 * t + 1] += nd;
                        out[4 * t + 2] += nn;
                        out[4 * t + 3] += 2 * std::min(nu, nd);
                    }
            }
        });
        for (size_t i = 0; i < out.size(); ++i) sum[i % 4] += out[i];
    }
    return py::make_tuple(sum[0], sum[1], sum[2], sum[3]);
}

template <class T>
static py::array_t<i32> pool(In<T> P, i64 b) {
    const i64 h = P.shape(0), w = P.shape(1), hb = (h + b - 1) / b, wb = (w + b - 1) / b;
    py::array_t<i32> Q_({hb, wb});
    i32* Q = Q_.mutable_data();
    const T* p = P.data();
    std::fill(Q, Q + hb * wb, 0);
    for (i64 i = 0; i < h; ++i)
        for (i64 j = 0; j < w; ++j)
            Q[(i / b) * wb + j / b] += static_cast<i32>(p[i * w + j]);
    return Q_;
}

// Exact inclusion-minimal maximizer of sum(gain[x]) - beta * |boundary(x)| over `seen` cells.
static py::array_t<bool> region_cut(In<i32> gain, In<bool> seen, i32 beta) {
    const i64 h = gain.shape(0), n = gain.shape(1), N = h * n;
    const i32 INF = static_cast<i32>(N + 5);
    i64 most = 0;
    for (i64 v = 0; v < N; ++v) most = std::max<i64>(most, std::abs(static_cast<i64>(gain.data()[v])));
    if (seen.shape(0) != h || seen.shape(1) != n || beta < 0 ||
        std::max(N + 6, most + 4 * static_cast<i64>(beta)) > std::numeric_limits<i32>::max()) {
        throw std::invalid_argument("the grid is too large");
    }
    py::array_t<bool> x_({h, n});
    bool* x = x_.mutable_data();
    const i32* G = gain.data();
    const bool* S = seen.data();
    {
        py::gil_scoped_release go;
        std::vector<i32> ex(N, 0), ct(N, 0), cap(4 * N, 0), D(N, INF), Q(N);
        std::vector<u8> inq(N, 0);
        const i64 step[4] = {1, -1, n, -n};
        for (i64 i = 0; i < h; ++i)
            for (i64 j = 0; j < n; ++j) {
                const i64 v = i * n + j;
                if (!S[v]) continue;
                if (G[v] < 0) ex[v] = -G[v]; else ct[v] = G[v];
                if (j < n - 1 && S[v + 1]) cap[4 * v] = beta;
                if (j > 0 && S[v - 1]) cap[4 * v + 1] = beta;
                if (i < h - 1 && S[v + n]) cap[4 * v + 2] = beta;
                if (i > 0 && S[v - n]) cap[4 * v + 3] = beta;
            }
        i64 work = 0, cnt = 0, head = 0;
        bool fresh = true;
        while (true) {
            if (fresh) {
                std::fill(D.begin(), D.end(), INF);
                i64 qh = 0, qt = 0;
                for (i64 v = 0; v < N; ++v) if (ct[v] > 0) { D[v] = 1; Q[qt++] = static_cast<i32>(v); }
                while (qh < qt) {
                    const i64 v = Q[qh++], j = v % n;
                    for (int d = 0; d < 4; ++d) {
                        if ((d == 0 && j == n - 1) || (d == 1 && j == 0) || (d == 2 && v >= N - n) || (d == 3 && v < n)) continue;
                        const i64 u = v + step[d];
                        if (D[u] == INF && cap[4 * u + (d ^ 1)] > 0) { D[u] = D[v] + 1; Q[qt++] = static_cast<i32>(u); }
                    }
                }
                head = 0; cnt = 0; work = 0; fresh = false;
                std::fill(inq.begin(), inq.end(), 0);
                for (i64 v = 0; v < N; ++v) if (ex[v] > 0 && D[v] < INF) { Q[cnt++] = static_cast<i32>(v); inq[v] = 1; }
                if (cnt == 0) break;
            }
            if (cnt == 0 || work > N / 2 + 16) { fresh = true; continue; }
            const i64 v = Q[head];
            head = (head + 1 < N) ? head + 1 : 0;
            --cnt;
            inq[v] = 0;
            while (ex[v] > 0 && D[v] < INF) {
                i32 low = INF;
                if (ct[v] > 0) {
                    if (D[v] == 1) { const i32 f = std::min(ex[v], ct[v]); ex[v] -= f; ct[v] -= f; }
                    if (ex[v] == 0) break;
                    if (ct[v] > 0) low = 0;
                }
                for (int d = 0; d < 4; ++d) {
                    if (cap[4 * v + d] <= 0) continue;
                    const i64 u = v + step[d];
                    if (D[v] == D[u] + 1) {
                        const i32 f = std::min(ex[v], cap[4 * v + d]);
                        ex[v] -= f; cap[4 * v + d] -= f; cap[4 * u + (d ^ 1)] += f; ex[u] += f;
                        if (!inq[u]) {
                            i64 t = head + cnt;
                            if (t >= N) t -= N;
                            Q[t] = static_cast<i32>(u);
                            ++cnt;
                            inq[u] = 1;
                        }
                        if (ex[v] == 0) break;
                    }
                    if (cap[4 * v + d] > 0 && D[u] < low) low = D[u];
                }
                if (ex[v] == 0) break;
                D[v] = std::min(low + 1, INF);
                ++work;
            }
        }
        for (i64 v = 0; v < N; ++v) x[v] = (D[v] < INF);
    }
    return x_;
}

// Steepest-ascent density hill-climbing on tile-computed smoothed fields (zero whole-field RAM).
static void climb(
    py::array_t<i64, py::array::c_style> at_, int which,
    In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
    double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
    In<double> k, In<double> kz, double dz, i64 tile, i64 room, int threads
) {
    const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
    const Kernel K = kernel(k, kz);
    i64* at = at_.mutable_data();
    const i64 n = at_.size();
    if (n >= std::numeric_limits<i32>::max()) throw std::invalid_argument("too many walkers");
    py::gil_scoped_release go;
    const i64 m = K.m(), g = m + room;
    const i64 ty = (h + tile - 1) / tile, tx = (w + tile - 1) / tile, hw = h * w;
    const int dy8[8] = {0, 0, 1, -1, 1, 1, -1, -1}, dx8[8] = {1, -1, 0, 0, 1, -1, 1, -1};
    std::vector<i32> open(n), lst(n);
    std::vector<u8> left(n);
    std::vector<i64> cnt(ty * tx + 1), pos(ty * tx);
    for (i64 i = 0; i < n; ++i) open[i] = static_cast<i32>(i);
    auto tile_of = [&](i64 i) { const i64 p = at[i] % hw; return (p / w) / tile * tx + (p % w) / tile; };
    for (i64 left_over = n; left_over > 0;) {
        std::fill(cnt.begin(), cnt.end(), 0);
        for (i64 q = 0; q < left_over; ++q) ++cnt[tile_of(open[q]) + 1];
        for (i64 t = 0; t < ty * tx; ++t) cnt[t + 1] += cnt[t];
        std::copy(cnt.begin(), cnt.end() - 1, pos.begin());
        for (i64 q = 0; q < left_over; ++q) lst[pos[tile_of(open[q])]++] = open[q];
        std::fill(left.begin(), left.begin() + left_over, 0);
        septum_mt::dynamic_pool(threads, ty * tx, [&](std::atomic<i64>& next) {
            const i64 most = std::min(tile, std::max(h, w)) + 2 * g;
            std::vector<i64> C;
            std::vector<double> S, T;
            for (i64 t; (t = next.fetch_add(1)) < ty * tx;) {
                if (cnt[t] == cnt[t + 1]) continue;
                if (C.empty()) { C.resize(L * most * most); S.resize(L * most * most); T.resize(most * most); }
                const i64 r0 = (t / tx) * tile - g, c0 = (t % tx) * tile - g;
                const i64 H = std::min(tile, h - r0 - g) + 2 * g;
                const i64 W = std::min(tile, w - c0 - g) + 2 * g;
                M.fill(C.data(), which, px, r0, c0, L, H, W);
                blur(C.data(), S.data(), T.data(), K, L, H, W);
                for (i64 q = cnt[t]; q < cnt[t + 1]; ++q) {
                    const i64 i = lst[q], p = at[i];
                    i64 l = p / hw, r = (p % hw) / w, c = p % w;
                    while (true) {
                        const i64 a = r - r0, b = c - c0;
                        if (a <= m || b <= m || a >= H - m - 1 || b >= W - m - 1) { left[q] = 1; break; }
                        const double* s = S.data() + (l * H + a) * W + b;
                        const double v = *s;
                        double best = 0.0;
                        i64 bl = l, br = r, bc = c;
                        for (int d = 0; d < 8; ++d) {
                            const i64 rr = r + dy8[d], cc = c + dx8[d];
                            if (rr < 0 || rr >= h || cc < 0 || cc >= w) continue;
                            const double e = (s[dy8[d] * W + dx8[d]] - v) * (d < 4 ? 1.0 : 0.7071067811865476);
                            if (e > best) { best = e; bl = l; br = rr; bc = cc; }
                        }
                        for (int d = -1; d < 2; d += 2) {
                            if (l + d < 0 || l + d >= L) continue;
                            const double e = (s[d * H * W] - v) / dz;
                            if (e > best) { best = e; bl = l + d; br = r; bc = c; }
                        }
                        if (best <= 0.0) break;
                        l = bl; r = br; c = bc;
                    }
                    at[i] = l * hw + r * w + c;
                }
            }
        });
        i64 u = 0;
        for (i64 q = 0; q < left_over; ++q) if (left[q]) open[u++] = lst[q];
        left_over = u;
    }
}

static py::tuple nearest(
    In<float> X, In<float> Y, In<float> Z, In<i32> nuc, In<bool> live,
    In<i64> start, double side, i64 nx, i64 ny, bool other, int threads
) {
    const i64 n = X.size();
    const bool deep = (Z.size() == n);
    if (Y.size() != n || nuc.size() != n || live.size() != n || start.size() != nx * ny + 1 || start.at(nx * ny) != n) {
        throw std::invalid_argument("arrays do not fit together");
    }
    py::array_t<float> d2_(n);
    py::array_t<i32> who_(n);
    float* d2 = d2_.mutable_data();
    i32* who = who_.mutable_data();
    const float *x = X.data(), *y = Y.data(), *z = Z.data();
    const i32* N = nuc.data();
    const bool* on = live.data();
    const i64* st = start.data();
    {
        py::gil_scoped_release go;
        const i64 far = std::max(nx, ny), chunk = 4096;
        septum_mt::dynamic_pool(threads, (n + chunk - 1) / chunk, [&](std::atomic<i64>& next) {
            for (i64 t; (t = next.fetch_add(1)) * chunk < n;)
                for (i64 i = t * chunk; i < std::min(n, (t + 1) * chunk); ++i) {
                    if (N[i] >= 0 && !other) { d2[i] = 0.0f; who[i] = N[i]; continue; }
                    if (!on[i]) { d2[i] = std::numeric_limits<float>::infinity(); who[i] = -1; continue; }
                    const i64 a = std::clamp<i64>(static_cast<i64>(static_cast<double>(x[i]) / side), 0, nx - 1);
                    const i64 b = std::clamp<i64>(static_cast<i64>(static_cast<double>(y[i]) / side), 0, ny - 1);
                    double best = std::numeric_limits<double>::infinity();
                    i32 w = -1;
                    auto look = [&](i64 q, i64 c) {
                        for (i64 j = st[q * nx + c]; j < st[q * nx + c + 1]; ++j) {
                            if (N[j] < 0 || j == i) continue;
                            const double dx = static_cast<double>(x[j]) - x[i];
                            const double dy = static_cast<double>(y[j]) - y[i];
                            const double dz = deep ? static_cast<double>(z[j]) - z[i] : 0.0;
                            const double e = dx * dx + dy * dy + dz * dz;
                            if (e < best || (e == best && N[j] < w)) { best = e; w = N[j]; }
                        }
                    };
                    for (i64 r = 0; r <= far && (w < 0 || r == 0 || ((r - 1) * side) * ((r - 1) * side) <= best); ++r)
                        for (i64 q = std::max<i64>(0, b - r); q <= std::min(ny - 1, b + r); ++q) {
                            if (q == b - r || q == b + r) {
                                for (i64 c = std::max<i64>(0, a - r); c <= std::min(nx - 1, a + r); ++c) look(q, c);
                            } else {
                                if (a - r >= 0) look(q, a - r);
                                if (a + r < nx) look(q, a + r);
                            }
                        }
                    d2[i] = static_cast<float>(best);
                    who[i] = w;
                }
        });
    }
    return py::make_tuple(d2_, who_);
}

static py::tuple distinct(In<i64> at_) {
    const i64 n = at_.size();
    const i64* at = at_.data();
    py::array_t<i32> rank_(n);
    i32* rank = rank_.mutable_data();
    std::vector<i64> val;
    {
        py::gil_scoped_release go;
        u8 bits = 10;
        std::vector<i32> slot(size_t(1) << bits, -1);
        std::vector<i32> to;
        auto where = [&](i64 v) { return static_cast<size_t>((static_cast<uint64_t>(v) * 0x9E3779B97F4A7C15ull) >> (64 - bits)); };
        for (i64 i = 0; i < n; ++i) {
            size_t s = where(at[i]);
            while (slot[s] >= 0 && val[slot[s]] != at[i]) s = (s + 1) & (slot.size() - 1);
            if (slot[s] < 0) {
                slot[s] = static_cast<i32>(val.size());
                val.push_back(at[i]);
                if (2 * val.size() > slot.size()) {
                    ++bits;
                    slot.assign(size_t(1) << bits, -1);
                    for (size_t j = 0; j < val.size(); ++j) {
                        size_t u = where(val[j]);
                        while (slot[u] >= 0) u = (u + 1) & (slot.size() - 1);
                        slot[u] = static_cast<i32>(j);
                    }
                    s = where(at[i]);
                    while (val[slot[s]] != at[i]) s = (s + 1) & (slot.size() - 1);
                }
            }
            rank[i] = slot[s];
        }
        std::vector<i32> o(val.size());
        for (size_t j = 0; j < o.size(); ++j) o[j] = static_cast<i32>(j);
        std::sort(o.begin(), o.end(), [&](i32 a, i32 b) { return val[a] < val[b]; });
        to.resize(o.size());
        std::vector<i64> v2(val.size());
        for (size_t j = 0; j < o.size(); ++j) { to[o[j]] = static_cast<i32>(j); v2[j] = val[o[j]]; }
        val.swap(v2);
        for (i64 i = 0; i < n; ++i) rank[i] = to[rank[i]];
    }
    py::array_t<i64> u_(static_cast<i64>(val.size()));
    std::copy(val.begin(), val.end(), u_.mutable_data());
    return py::make_tuple(u_, rank_);
}

PYBIND11_MODULE(_core, m) {
    m.doc() = "SEPTUM v0.15.0 hardened C++20 spatial field kernels.";
    auto nc = [](const char* s) { return py::arg(s).noconvert(); };
    m.def("cell_sort", &cell_sort, nc("X"), nc("Y"), py::arg("side"), py::arg("nx"), py::arg("ny"));
    m.def("vote_map", &vote_map, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("step"), py::arg("rad"), py::arg("tile"), py::arg("threads"));
    m.def("depth_votes", &depth_votes, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("step"), py::arg("rad"), py::arg("tile"), py::arg("threads"));
    m.def("deal", &deal, nc("gene"), nc("Wq"), nc("start"), py::arg("nx"), py::arg("ny"), nc("order"));
    m.def("by_place", &by_place, nc("half"), nc("X"), nc("Y"), nc("gene"), nc("start"), py::arg("side"), py::arg("nx"), py::arg("ny"),
          py::arg("square"), py::arg("threads"));
    m.def("passes", &passes, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("dz"), py::arg("unit"));
    m.def("pool", &pool<u16>, nc("P"), py::arg("b"));
    m.def("pool", &pool<bool>, nc("P"), py::arg("b"));
    m.def("region_cut", &region_cut, nc("gain"), nc("seen"), py::arg("beta"));
    m.def("climb", &climb, nc("at"), py::arg("which"), nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("dz"), py::arg("tile"), py::arg("room"), py::arg("threads"));
    m.def("nearest", &nearest, nc("X"), nc("Y"), nc("Z"), nc("nuc"), nc("live"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("other"), py::arg("threads"));
    m.def("distinct", &distinct, nc("at"));
}
