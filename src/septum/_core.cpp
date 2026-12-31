// SEPTUM v0.15.0 hardened C++20 spatial field kernels.
//
// The field is never held in memory: every kernel works tile by tile on exact 64-bit integer
// molecule weights per pixel, with fixed summation order and -ffp-contract=off so results are
// bit-identical across molecule order, tile boundaries, thread counts, and SIMD widths.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>

#include "team.hpp"
#include "dual_cut.hpp"
#include "vote_packets.hpp"
#include "field_accel.hpp"
#include "field_assign.hpp"
#include "frontier_3d.hpp"
#include "volume_cut.hpp"
#include "two_phases.hpp"
#include "crowd.hpp"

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

accel::Shape shape_of(const In<i64>& score, const std::vector<double>& shape, i64 n) {
    if (score.size() == 0) return {};
    if (score.size() != n || shape.size() != 4 || !(shape[0] > 0.0) || !(shape[3] >= 0.0)) throw std::invalid_argument("score and shape do not fit");
    return {score.data(), shape[0], shape[1], shape[2], shape[3]};
}

}  // namespace

// Molecules grouped by square cells of the given side: first molecule of every cell, and permutation order.
static py::tuple cell_sort(In<float> X, In<float> Y, double side, i64 nx, i64 ny, int threads = 1) {
    const i64 n = X.size();
    if (Y.size() != n || n >= std::numeric_limits<i32>::max() || nx < 1 || ny < 1 || !(side > 0.0)) {
        throw std::invalid_argument("bad cell_sort arguments");
    }
    const i64 nc = nx * ny;
    py::array_t<i64> start_(static_cast<py::ssize_t>(nc + 1));
    py::array_t<i32> order_(static_cast<py::ssize_t>(n));
    i64* start = start_.mutable_data();
    i32* order = order_.mutable_data();
    const float *x = X.data(), *y = Y.data();
    {
        py::gil_scoped_release go;
        auto cell = [&](i64 i) -> i64 {
            const i64 cy = std::clamp<i64>(static_cast<i64>(static_cast<double>(y[i]) / side), 0, ny - 1);
            const i64 cx = std::clamp<i64>(static_cast<i64>(static_cast<double>(x[i]) / side), 0, nx - 1);
            return cy * nx + cx;
        };
        const int nt = septum_mt::effective_threads(threads, std::max<i64>(n / 32768, 1));
        if (nt <= 1 || static_cast<i64>(nt) * nc > 16000000LL) {
            std::fill(start, start + nc + 1, 0);
            for (i64 i = 0; i < n; ++i) ++start[cell(i) + 1];
            for (i64 c = 0; c < nc; ++c) start[c + 1] += start[c];
            for (i64 i = 0; i < n; ++i) order[start[cell(i)]++] = static_cast<i32>(i);
            for (i64 c = nc; c > 0; --c) start[c] = start[c - 1];
            start[0] = 0;
        } else {
            const i64 chunk = (n + nt - 1) / nt;
            std::vector<std::vector<i64>> cnt(static_cast<size_t>(nt), std::vector<i64>(static_cast<size_t>(nc), 0));
            septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
                for (i64 t = t_lo; t < t_hi; ++t) {
                    const i64 lo = t * chunk, hi = std::min(n, lo + chunk);
                    i64* lc = cnt[static_cast<size_t>(t)].data();
                    for (i64 i = lo; i < hi; ++i) ++lc[cell(i)];
                }
            });
            i64 run = 0;
            start[0] = 0;
            for (i64 c = 0; c < nc; ++c) {
                for (int t = 0; t < nt; ++t) {
                    const i64 v = cnt[static_cast<size_t>(t)][static_cast<size_t>(c)];
                    cnt[static_cast<size_t>(t)][static_cast<size_t>(c)] = run;
                    run += v;
                }
                start[c + 1] = run;
            }
            septum_mt::slices(nt, 0, nt, [&](i64 t_lo, i64 t_hi) {
                for (i64 t = t_lo; t < t_hi; ++t) {
                    const i64 lo = t * chunk, hi = std::min(n, lo + chunk);
                    i64* off = cnt[static_cast<size_t>(t)].data();
                    for (i64 i = lo; i < hi; ++i) order[off[cell(i)]++] = static_cast<i32>(i);
                }
            });
        }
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
    py::array_t<u8> half_(static_cast<py::ssize_t>(n));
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
        auto run_region = [&](i64 a0, i64 a1, i64 b0, i64 b1, u8* out_side) {
            const i64 wide = a1 - a0, tall = b1 - b0;
            if (wide <= 0 || tall <= 0) {
                std::fill_n(out_side, G, u8(3));
                return;
            }
            std::vector<i64> first(G + 1, 0);
            auto each = [&](auto&& f) {
                for (i64 b = b0; b < b1; ++b)
                    for (i64 a = a0; a < a1; ++a)
                        for (i64 i = start[b * nx + a]; i < start[b * nx + a + 1]; ++i)
                            f(i, (b - b0) * wide + (a - a0));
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
            std::vector<double> in(3 * tall * wide, 0.0);
            for (i64 t = 0; t < first[G]; ++t) in[3 * square[t] + 2] += wq ? mass[t] : 1.0;
            double held[2] = {0.0, 0.0};
            for (i64 q = 0; q < G; ++q) {
                const i64 g = order[q];
                if (first[g] == first[g + 1]) {
                    out_side[g] = 3;  // absent in this spatial half (domain marker!)
                    continue;
                }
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
                out_side[g] = static_cast<u8>(k);
            }
        };
        std::vector<u8> side(2 * G, 0);
        run_region(0, cut, 0, ny, side.data());
        run_region(cut, nx, 0, ny, side.data() + G);
        bool need_y[2] = {false, false};
        for (i64 g = 0; g < G; ++g) {
            if (side[g] == 3 && side[G + g] < 3) need_y[1] = true;
            else if (side[G + g] == 3 && side[g] < 3) need_y[0] = true;
            else if (side[g] == 2 || side[G + g] == 2) side[g] = side[G + g] = 2;
        }
        i64 ycut[2] = {0, 0};
        std::vector<u8> yside(4 * G, 2);
        for (int part = 0; part < 2; ++part) {
            if (!need_y[part]) continue;
            const i64 a0 = part ? cut : 0, a1 = part ? nx : cut;
            std::vector<i64> rowc(ny, 0);
            i64 tot_p = 0;
            for (i64 b = 0; b < ny; ++b)
                for (i64 a = a0; a < a1; ++a) {
                    const i64 cnt = start[b * nx + a + 1] - start[b * nx + a];
                    rowc[b] += cnt;
                    tot_p += cnt;
                }
            i64 yc = 0;
            for (i64 met = 0; yc < ny && 2 * met < tot_p; ++yc) met += rowc[yc];
            yc = (ny >= 2) ? std::clamp<i64>(yc, 1, ny - 1) : 0;
            ycut[part] = yc;
            u8* s0 = yside.data() + (2 * part) * G;
            u8* s1 = yside.data() + (2 * part + 1) * G;
            run_region(a0, a1, 0, yc, s0);
            run_region(a0, a1, yc, ny, s1);
            for (i64 g = 0; g < G; ++g) {
                if (s0[g] >= 2 || s1[g] >= 2) s0[g] = s1[g] = 2;
            }
        }
        for (i64 b = 0; b < ny; ++b) {
            for (i64 a = 0; a < nx; ++a) {
                const int part = (a < cut) ? 0 : 1;
                const int opp = 1 - part;
                const int yopp = (b < ycut[part]) ? 1 : 0;
                for (i64 i = start[b * nx + a]; i < start[b * nx + a + 1]; ++i) {
                    const i32 g = gene[i];
                    if (side[opp * G + g] == 3) {
                        half[i] = yside[(2 * part + yopp) * G + g];
                    } else {
                        const u8 v = side[opp * G + g];
                        half[i] = (v < 3) ? v : u8(2);
                    }
                }
            }
        }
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

// Highest passes between adjacent density hills, in first-visit raster order.
#include "passage.hpp"

// Split-gene bump/dip voting along depth (z) relative to the global axial profile.
template <class T>
static py::array_t<i32> pool(In<T> P, i64 b) {
    const i64 h = P.shape(0), w = P.shape(1), hb = (h + b - 1) / b, wb = (w + b - 1) / b;
    py::array_t<i32> Q_({static_cast<py::ssize_t>(hb), static_cast<py::ssize_t>(wb)});
    i32* Q = Q_.mutable_data();
    const T* p = P.data();
    std::fill(Q, Q + hb * wb, 0);
    for (i64 i = 0; i < h; ++i)
        for (i64 j = 0; j < w; ++j)
            Q[(i / b) * wb + j / b] += static_cast<i32>(p[i * w + j]);
    return Q_;
}

static py::tuple distinct(In<i64> at_) {
    const i64 n = at_.size();
    const i64* at = at_.data();
    py::array_t<i32> rank_(static_cast<py::ssize_t>(n));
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
    py::array_t<i64> u_(static_cast<py::ssize_t>(val.size()));
    std::copy(val.begin(), val.end(), u_.mutable_data());
    return py::make_tuple(u_, rank_);
}


namespace hulls {

struct Pt2 { double x, y; };

static inline double cross2(const Pt2& o, const Pt2& a, const Pt2& b) noexcept {
    return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x);
}

static inline void build_one_ring(
    const double* sx, const double* sy, int64_t s, int64_t e, double fallback_r,
    std::vector<Pt2>& scratch, std::vector<Pt2>& ring, double& out_area, double& out_cx, double& out_cy
) {
    const int64_t n = e - s;
    double sum_x = 0.0, sum_y = 0.0;
    double min_x = sx[s], max_x = sx[s], min_y = sy[s], max_y = sy[s];
    scratch.resize(static_cast<size_t>(n));
    for (int64_t i = 0; i < n; ++i) {
        const double x = sx[s + i], y = sy[s + i];
        sum_x += x; sum_y += y;
        if (x < min_x) min_x = x;
        if (x > max_x) max_x = x;
        if (y < min_y) min_y = y;
        if (y > max_y) max_y = y;
        scratch[static_cast<size_t>(i)] = {x, y};
    }
    out_cx = sum_x / static_cast<double>(n);
    out_cy = sum_y / static_cast<double>(n);

    std::sort(scratch.begin(), scratch.end(), [](const Pt2& a, const Pt2& b) noexcept {
        return a.x < b.x || (a.x == b.x && a.y < b.y);
    });
    auto end_u = std::unique(scratch.begin(), scratch.end(), [](const Pt2& a, const Pt2& b) noexcept {
        return a.x == b.x && a.y == b.y;
    });
    scratch.erase(end_u, scratch.end());

    ring.clear();
    double area = 0.0;
    if (scratch.size() >= 3) {
        const size_t m = scratch.size();
        ring.reserve(m + 2);
        // Lower hull (CCW)
        for (size_t i = 0; i < m; ++i) {
            while (ring.size() >= 2 && cross2(ring[ring.size() - 2], ring.back(), scratch[i]) <= 0.0) {
                ring.pop_back();
            }
            ring.push_back(scratch[i]);
        }
        // Upper hull (CCW)
        const size_t t = ring.size() + 1;
        for (size_t i = m - 1; i > 0; --i) {
            const Pt2& p = scratch[i - 1];
            while (ring.size() >= t && cross2(ring[ring.size() - 2], ring.back(), p) <= 0.0) {
                ring.pop_back();
            }
            ring.push_back(p);
        }
        if (ring.size() >= 4) {
            double a2 = 0.0;
            for (size_t i = 0; i + 1 < ring.size(); ++i) {
                a2 += ring[i].x * ring[i + 1].y - ring[i + 1].x * ring[i].y;
            }
            area = 0.5 * a2;
        }
    }
    if (area <= 1e-12 || ring.size() < 4) {
        // Fallback: guaranteed valid, closed, CCW 12-gon single Polygon for 1-pt / 2-pt / collinear cells!
        ring.clear();
        const double span = 0.5 * std::hypot(max_x - min_x, max_y - min_y);
        const double rad = std::max(std::max(fallback_r, span), 0.25);
        constexpr int NV = 12;
        constexpr double TWO_PI = 6.283185307179586476925286766559;
        ring.reserve(NV + 1);
        for (int k = 0; k < NV; ++k) {
            const double ang = TWO_PI * static_cast<double>(k) / static_cast<double>(NV);
            ring.push_back({out_cx + rad * std::cos(ang), out_cy + rad * std::sin(ang)});
        }
        ring.push_back(ring.front());
        double a2 = 0.0;
        for (size_t i = 0; i + 1 < ring.size(); ++i) {
            a2 += ring[i].x * ring[i + 1].y - ring[i + 1].x * ring[i].y;
        }
        area = 0.5 * a2;
    }
    out_area = area;
}

static void validate_hull_spans(
    const In<double>& sx_in, const In<double>& sy_in,
    const In<i64>& starts_in, const In<i64>& ends_in
) {
    if (sx_in.ndim() != 1 || sy_in.ndim() != 1 || sx_in.size() != sy_in.size()) {
        throw py::value_error("sx and sy must be 1D arrays of equal length");
    }
    if (starts_in.ndim() != 1 || ends_in.ndim() != 1 || starts_in.size() != ends_in.size()) {
        throw py::value_error("starts and ends must be 1D arrays of equal length");
    }
    const int64_t n_pts = static_cast<int64_t>(sx_in.size());
    const int64_t nc = static_cast<int64_t>(starts_in.size());
    const i64* starts = starts_in.data();
    const i64* ends = ends_in.data();
    const double* sx = sx_in.data();
    const double* sy = sy_in.data();
    for (int64_t i = 0; i < n_pts; ++i) {
        if (!std::isfinite(sx[i]) || !std::isfinite(sy[i])) {
            throw py::value_error("sx and sy must contain only finite coordinates");
        }
    }
    for (int64_t k = 0; k < nc; ++k) {
        if (starts[k] < 0 || ends[k] <= starts[k] || ends[k] > n_pts) {
            throw py::value_error("cell span [starts[k], ends[k]) out of bounds");
        }
    }
}

static py::tuple cell_hulls(
    In<double> sx_in, In<double> sy_in, In<i64> starts_in, In<i64> ends_in,
    double fallback_r, int threads
) {
    validate_hull_spans(sx_in, sy_in, starts_in, ends_in);
    const double* sx = sx_in.data();
    const double* sy = sy_in.data();
    const i64* starts = starts_in.data();
    const i64* ends = ends_in.data();
    const int64_t nc = static_cast<int64_t>(starts_in.size());
    py::array_t<i64> offsets_arr(nc + 1);
    py::array_t<double> areas_arr(nc), cx_arr(nc), cy_arr(nc);
    i64* offsets = offsets_arr.mutable_data();
    double* areas = areas_arr.mutable_data();
    double* cxs = cx_arr.mutable_data();
    double* cys = cy_arr.mutable_data();

    std::vector<std::vector<Pt2>> rings(static_cast<size_t>(nc));
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, nc, [&](int64_t lo, int64_t hi) {
            std::vector<Pt2> scratch;
            for (int64_t k = lo; k < hi; ++k) {
                build_one_ring(sx, sy, starts[k], ends[k], fallback_r, scratch, rings[static_cast<size_t>(k)], areas[k], cxs[k], cys[k]);
            }
        });
    }
    int64_t total_v = 0;
    offsets[0] = 0;
    for (int64_t k = 0; k < nc; ++k) {
        total_v += static_cast<int64_t>(rings[static_cast<size_t>(k)].size());
        offsets[k + 1] = total_v;
    }
    py::array_t<double> vx_arr(total_v), vy_arr(total_v);
    double* vx = vx_arr.mutable_data();
    double* vy = vy_arr.mutable_data();
    {
        py::gil_scoped_release nogil;
        septum_mt::slices(threads, 0, nc, [&](int64_t lo, int64_t hi) {
            for (int64_t k = lo; k < hi; ++k) {
                const auto& r = rings[static_cast<size_t>(k)];
                int64_t pos = offsets[k];
                for (size_t i = 0; i < r.size(); ++i) {
                    vx[pos + static_cast<int64_t>(i)] = r[i].x;
                    vy[pos + static_cast<int64_t>(i)] = r[i].y;
                }
            }
        });
    }
    return py::make_tuple(offsets_arr, vx_arr, vy_arr, areas_arr, cx_arr, cy_arr);
}

static py::bytes geojson_bytes(
    In<double> sx_in, In<double> sy_in, In<i64> starts_in, In<i64> ends_in,
    In<i64> cell_ids_in, double fallback_r, int threads
) {
    validate_hull_spans(sx_in, sy_in, starts_in, ends_in);
    if (cell_ids_in.ndim() != 1 || cell_ids_in.size() != starts_in.size()) {
        throw py::value_error("cell_ids must be a 1D array matching starts length");
    }
    const double* sx = sx_in.data();
    const double* sy = sy_in.data();
    const i64* starts = starts_in.data();
    const i64* ends = ends_in.data();
    const i64* cids = cell_ids_in.data();
    const int64_t nc = static_cast<int64_t>(starts_in.size());
    if (nc == 0) {
        return py::bytes("{\"type\":\"FeatureCollection\",\"features\":[]}\n");
    }
    const int nt = septum_mt::effective_threads(threads, nc);
    std::vector<std::string> chunks(static_cast<size_t>(nt));
    {
        py::gil_scoped_release nogil;
        const int64_t width = nc / nt;
        const int64_t tail = nc % nt;
        septum_mt::slices(nt, 0, nt, [&](int64_t t_lo, int64_t t_hi) {
            std::vector<Pt2> scratch, ring;
            char num[256];
            auto append_checked = [&](std::string& out, int len) {
                if (len <= 0 || static_cast<size_t>(len) >= sizeof(num)) {
                    throw std::runtime_error("GeoJSON numeric formatting buffer overflow");
                }
                out.append(num, static_cast<size_t>(len));
            };
            for (int64_t t = t_lo; t < t_hi; ++t) {
                const int64_t lo = t * width + std::min(t, tail);
                const int64_t hi = lo + width + (t < tail ? 1 : 0);
                std::string& out = chunks[static_cast<size_t>(t)];
                out.reserve(static_cast<size_t>((hi - lo) * 320));
                for (int64_t k = lo; k < hi; ++k) {
                    double area = 0.0, cx = 0.0, cy = 0.0;
                    build_one_ring(sx, sy, starts[k], ends[k], fallback_r, scratch, ring, area, cx, cy);
                    if (k > 0) out.push_back(',');
                    const long long cid = static_cast<long long>(cids[k]);
                    const long long ntx = static_cast<long long>(ends[k] - starts[k]);
                    append_checked(out, std::snprintf(
                        num, sizeof(num),
                        "{\"type\":\"Feature\",\"id\":%lld,\"properties\":{\"cell_id\":%lld,\"cell\":%lld,\"n_transcripts\":%lld,",
                        cid, cid, cid, ntx
                    ));
                    append_checked(out, std::snprintf(
                        num, sizeof(num),
                        "\"area\":%.6g,\"x_centroid\":%.6g,\"y_centroid\":%.6g},\"geometry\":{\"type\":\"Polygon\",\"coordinates\":[[",
                        area, cx, cy
                    ));
                    for (size_t i = 0; i < ring.size(); ++i) {
                        if (i > 0) out.push_back(',');
                        append_checked(out, std::snprintf(num, sizeof(num), "[%.6g,%.6g]", ring[i].x, ring[i].y));
                    }
                    out.append("]]}}");
                }
            }
        });
    }
    size_t total = 44;
    for (const auto& s : chunks) total += s.size();
    std::string final_s;
    final_s.reserve(total);
    final_s.append("{\"type\":\"FeatureCollection\",\"features\":[");
    for (const auto& s : chunks) final_s.append(s);
    final_s.append("]}\n");
    return py::bytes(final_s);
}

} // namespace hulls

PYBIND11_MODULE(_core, m) {
    m.doc() = "SEPTUM v0.15.0 hardened C++20 spatial field kernels.";
    auto nc = [](const char* s) { return py::arg(s).noconvert(); };
    m.def("cell_sort", &cell_sort, nc("X"), nc("Y"), py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("threads") = 1);
    m.def("vote_map", [](In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
                         double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
                         In<double> k, In<double> kz, i64 step, i64 rad, i64 tile, int threads, const py::tuple& gone) {
              return packets::vote_map_impl<u16>(X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, step, rad, tile, threads, 1, gone, false);
          }, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("step"), py::arg("rad"), py::arg("tile"), py::arg("threads"), py::arg("gone") = py::tuple());
    m.def("vote_map_pooled", &packets::vote_map_impl<i32>,
          nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("step"), py::arg("rad"), py::arg("tile"), py::arg("threads"), py::arg("pool"),
          py::arg("gone") = py::tuple(), py::arg("survey") = false);
    m.def("two_phases", &phases::two_phases,
          nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("gene"), nc("hill"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("genes"), py::arg("hills"), py::arg("window"), py::arg("grain"), py::arg("tight"), py::arg("most"), py::arg("tile"), py::arg("threads"));
    m.def("rate_bound", &dual::rate_bound,
          nc("up"), nc("dn"), nc("no"), nc("keep"), py::arg("perimeter"),
          py::arg("rates"), py::arg("need"), py::arg("units_nats"), py::arg("arc_cost"), py::arg("threads"));
    m.def("rate_spectrum", &dual::rate_spectrum,
          nc("up"), nc("dn"), nc("no"), nc("keep"), py::arg("beta"),
          py::arg("rates"), py::arg("scale"), py::arg("save"), py::arg("threads"));
    m.def("depth_votes", &frontier3d::depth_votes_stream, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("step"), py::arg("rad"), py::arg("tile"), py::arg("threads"));
    m.def("deal", &deal, nc("gene"), nc("Wq"), nc("start"), py::arg("nx"), py::arg("ny"), nc("order"));
    m.def("by_place", &by_place, nc("half"), nc("X"), nc("Y"), nc("gene"), nc("start"), py::arg("side"), py::arg("nx"), py::arg("ny"),
          py::arg("square"), py::arg("threads"));
    m.def("passes", &passage::tiled, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("dz"), py::arg("unit"), py::arg("threads") = 1);
    m.def("pool", &pool<u16>, nc("P"), py::arg("b"));
    m.def("pool", &pool<bool>, nc("P"), py::arg("b"));
    m.def("region_cut", &dual::region_cut, nc("gain"), nc("seen"), py::arg("beta"));
    m.def("climb", [](In<i64> at_, int which, In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
                      double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
                      In<double> k, In<double> kz, double dz, i64 tile, i64 /*room*/, int threads, In<i64> score, const std::vector<double>& shape) {
              if (L > 1 && score.size() == 0) {
                  frontier3d::climb_stream(at_, which, X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, dz, tile, threads);
                  return;
              }
              const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
              const Kernel K = kernel(k, kz);
              In<i64> empty_extra(static_cast<py::ssize_t>(0));
              accel::climb_forest(at_, empty_extra, which, M, K, blur, px, h, w, L, dz, tile, threads, accel::Unseen{}, shape_of(score, shape, M.n));
          }, nc("at"), py::arg("which"), nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("dz"), py::arg("tile"), py::arg("room"), py::arg("threads"),
          nc("score") = In<i64>(static_cast<py::ssize_t>(0)), py::arg("shape") = std::vector<double>{});
    m.def("climb_rims", [](In<i64> at_, In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
                           double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
                           In<double> k, In<double> kz, double dz, i64 tile, int threads, In<i64> score, const std::vector<double>& shape) {
              const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
              if (k.size() < 1 || kz.size() < 1) throw std::invalid_argument("empty climb_rims kernel");
              const Kernel K = kernel(k, kz);
              return accel::climb_rims(at_, M, K, blur, px, h, w, L, dz, tile, threads, shape_of(score, shape, M.n));
          }, nc("at"), nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("dz"), py::arg("tile"), py::arg("threads"),
          nc("score") = In<i64>(static_cast<py::ssize_t>(0)), py::arg("shape") = std::vector<double>{});
    m.def("survey", [](In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> score, In<i64> start,
                       double side, i64 nx, i64 ny, double unit, double grain, double px, i64 h, i64 w, i64 L,
                       In<double> k, In<double> kz, i64 tile, int threads) {
              const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
              if (score.size() != M.n || k.size() < 1 || kz.size() < 1) throw std::invalid_argument("invalid survey arguments");
              return accel::survey(M, kernel(k, kz), blur, score.data(), unit, grain, px, h, w, L, tile, threads);
          }, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("score"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("unit"), py::arg("grain"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("tile"), py::arg("threads"));
    m.def("corners", [](In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> score, In<i64> start,
                        double side, i64 nx, i64 ny, double least, double px, i64 h, i64 w, i64 L,
                        In<double> near, In<double> far, In<double> kz, i64 tile, int threads) {
              const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
              if (score.size() != M.n || near.size() < 1 || far.size() < 1 || kz.size() < 1) throw std::invalid_argument("invalid corners arguments");
              return accel::corners(M, kernel(near, kz), kernel(far, kz), blur, score.data(), least, px, h, w, L, tile, threads);
          }, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("score"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("least"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("near"), nc("far"), nc("kz"), py::arg("tile"), py::arg("threads"));
    m.def("next_nearest", &accel::next_nearest, nc("X"), nc("Y"), nc("Z"), nc("nuc"), nc("live"), nc("besides"),
          nc("start"), py::arg("nx"), py::arg("ny"), py::arg("threads"));
    m.def("places_rings", &accel::places_rings, nc("X"), nc("Y"), nc("Z"), nc("nuc"),
          nc("start"), py::arg("side"), py::arg("nx"), py::arg("ny"),
          py::arg("Lx"), py::arg("Ly"), py::arg("zmin"), py::arg("tall"),
          py::arg("step"), py::arg("far_max"), py::arg("gone"), py::arg("threads"));
    m.def("climb_pair", [](In<i64> at_, In<i64> extra_, int which, In<float> X, In<float> Y, In<i32> Zl, In<u8> half, In<i64> Wq, In<i64> start,
                           double side, i64 nx, i64 ny, double px, i64 h, i64 w, i64 L,
                           In<double> k, In<double> kz, double dz, i64 tile, int threads, In<i64> score, const std::vector<double>& shape) {
              if (L > 1 && score.size() == 0) {
                  frontier3d::climb_pair_stream(at_, extra_, which, X, Y, Zl, half, Wq, start, side, nx, ny, px, h, w, L, k, kz, dz, tile, threads);
                  return;
              }
              const Molecules M = molecules(X, Y, Zl, half, Wq, start, side, nx, ny, L);
              const Kernel K = kernel(k, kz);
              accel::climb_forest(at_, extra_, which, M, K, blur, px, h, w, L, dz, tile, threads, accel::Unseen{}, shape_of(score, shape, M.n));
          }, nc("at"), nc("extra"), py::arg("which"), nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("dz"), py::arg("tile"), py::arg("threads"),
          nc("score") = In<i64>(static_cast<py::ssize_t>(0)), py::arg("shape") = std::vector<double>{});
    m.def("nearest", [](In<float> X, In<float> Y, In<float> Z, In<i32> nuc, In<bool> live, In<i64> start,
                        double side, i64 nx, i64 ny, bool other, int threads) {
              return accel::nearest_visit(X, Y, Z, nuc, live, start, side, nx, ny, other, threads, false, true);
          }, nc("X"), nc("Y"), nc("Z"), nc("nuc"), nc("live"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("other"), py::arg("threads"));
    m.def("nearest_joint", [](In<float> X, In<float> Y, In<float> Z, In<i32> nuc, In<bool> live, In<i64> start,
                              double side, i64 nx, i64 ny, bool other, int threads) {
              return accel::nearest_visit(X, Y, Z, nuc, live, start, side, nx, ny, other, threads, true, false);
          }, nc("X"), nc("Y"), nc("Z"), nc("nuc"), nc("live"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("other"), py::arg("threads"));
    m.def("radix_sort_f64", &accel::radix_sort_f64, nc("X"), py::arg("threads"));
    m.def("distinct_median", &accel::distinct_median, nc("ordered"));
    m.def("first_unique_xy", &accel::first_unique_xy, nc("X"), nc("Y"));
    m.def("fast_occupancy_xy", &accel::fast_occupancy_xy, nc("X"), nc("Y"), py::arg("side"), py::arg("tags"), py::arg("threads"));
    m.def("axis_connected", &accel::axis_connected, nc("values"), py::arg("room"));
    m.def("nuclear_bridge_half", &accel::nuclear_bridge_half, nc("cx"), nc("cy"), nc("cz"), nc("rms"), py::arg("threads"));
    m.def("hill_genes", &accel::hill_genes, nc("gene"), nc("hill"), nc("inner"), nc("mass"), py::arg("nh"), py::arg("threads"));
    m.def("near_mean", &accel::near_mean, nc("at"), nc("value"), nc("point"), nc("ask"), py::arg("k"), py::arg("threads"));
    m.def("near_count", &accel::near_count, nc("at"), nc("point"), nc("ask"), nc("r2"), py::arg("most"), py::arg("threads"));
    m.def("near_points", &accel::near_points, nc("at"), nc("point"), py::arg("k"), py::arg("threads"));
    m.def("foreign_rna", &accel::foreign_rna, nc("gene"), nc("hill"), nc("mark"), nc("low"), nc("mass"), nc("near"), nc("ask"), nc("held"),
          py::arg("grain"), py::arg("unit"), py::arg("threads"));
    m.def("neighbors", &crowd::neighbors, nc("X"), nc("Y"), nc("gene"), py::arg("Lx"), py::arg("Ly"), py::arg("gap"), py::arg("reach"),
          py::arg("px"), py::arg("step"), py::arg("first"), py::arg("last"), py::arg("k"), nc("table"), py::arg("most"), nc("gain"), nc("seen"),
          py::arg("threads"));
    m.def("pairs", &crowd::pairs, nc("X"), nc("Y"), nc("gene"), py::arg("Lx"), py::arg("Ly"), py::arg("gap"), py::arg("reach"), py::arg("px"),
          py::arg("step"), py::arg("first"), py::arg("last"), py::arg("k"), py::arg("rows"), py::arg("cols"), nc("law"), py::arg("names"),
          nc("near"), nc("more"), nc("score"), nc("root"), nc("axes"), nc("told"), py::arg("threads"));
    m.def("regions", &crowd::regions, nc("gain"), py::arg("first"), py::arg("strengths"), nc("power"), nc("prior"), nc("change"), nc("shift"),
          nc("weight"), nc("noise"), py::arg("threads"));
    m.def("trim_heap", &accel::trim_heap);
    m.def("label_2d", &accel::label_2d, nc("mask"));
    py::class_<volcut::Tape, volcut::Surface>(m, "VolumeTape", py::module_local())
        .def_readonly("planes", &volcut::Tape::z)
        .def_readonly("height", &volcut::Tape::h)
        .def_readonly("width", &volcut::Tape::w)
        .def_readonly("top", &volcut::Tape::top)
        .def_readonly("contrast", &volcut::Tape::contrast)
        .def("survey", [](const volcut::Tape& x) {
            py::array_t<double> table({static_cast<py::ssize_t>(x.sums.size()), static_cast<py::ssize_t>(7)});
            double* dst = table.mutable_data();
            for (size_t i = 0; i < x.sums.size(); ++i) std::copy_n(x.sums[i].data(), 7, dst + 7 * i);
            return py::make_tuple(volcut::to_array(x.tile), table, x.tiles_x);
        })
        .def_property_readonly("size", &volcut::Tape::size)
        .def("ledger", &volcut::Tape::ledger)
        .def("keys", [](const volcut::Tape& x) { return volcut::to_array(x.key); })
        .def("events", [](const volcut::Tape& x) {
            return py::make_tuple(volcut::to_array(x.up), volcut::to_array(x.dn), volcut::to_array(x.no));
        })
        .def("cut", &volcut::cut)
        .def("compete", &volcut::compete);
    py::class_<volcut::Reduced>(m, "VolumeReduced", py::module_local())
        .def(py::init<volcut::Surface, volcut::I>())
        .def_readonly("pooled", &volcut::Reduced::pooled)
        .def("refine", &volcut::refine);
    m.def("volume_sample", &volcut::sample, nc("X"), nc("Y"), nc("Zl"), nc("half"), nc("Wq"), nc("start"),
          py::arg("side"), py::arg("nx"), py::arg("ny"), py::arg("px"), py::arg("h"), py::arg("w"), py::arg("L"),
          nc("k"), nc("kz"), py::arg("step"), py::arg("rad"), py::arg("tile"), py::arg("threads"),
          py::arg("pool"), py::arg("projected"), py::arg("gone") = py::tuple());
    m.def("distinct", &distinct, nc("at"));
    m.def("cell_hulls", &hulls::cell_hulls, nc("sx"), nc("sy"), nc("starts"), nc("ends"), py::arg("fallback_r"), py::arg("threads"));
    m.def("geojson_bytes", &hulls::geojson_bytes, nc("sx"), nc("sy"), nc("starts"), nc("ends"), nc("cell_ids"), py::arg("fallback_r"), py::arg("threads"));
    m.def("gather_init", &septum_assign::gather_init, nc("order"), nc("X"), nc("Y"), nc("gene"), nc("rank"), nc("nuc"), py::arg("threads"));
    m.def("homes_fast", &septum_assign::homes_fast, nc("nuc"), nc("hill"), nc("mass"), py::arg("n_nuc"), py::arg("n_hills"), py::arg("threads"));
    m.def("tall_held_share", &septum_assign::tall_held_share, nc("hill"), nc("level"), nc("low"), py::arg("nh"), py::arg("need_held"), py::arg("threads"));
    m.def("owner_depths", &septum_assign::owner_depths, nc("owner"), nc("on"), nc("z"), py::arg("owners"), py::arg("shortest"), py::arg("least"), py::arg("threads"));
    m.def("around_fast", &septum_assign::around_fast, nc("hill"), nc("alive"), nc("nuc"), nc("d2"), nc("who"), nc("d2_next"), nc("after"), py::arg("step"), py::arg("far_lim"), py::arg("threads"));
    m.def("learned_fast", &septum_assign::learned_fast, nc("hill"), nc("home"), nc("given"), nc("share"), nc("inside"), nc("live"), nc("far"), nc("who"), nc("d2_next"), nc("after"), py::arg("step"), py::arg("far_lim"), py::arg("threads"));
    m.def("unexplained_fast", &septum_assign::unexplained_fast, nc("hill"), nc("home"), nc("d2"), nc("who"), nc("d2_next"), nc("after"), nc("lut"), py::arg("step"), py::arg("far_lim"), py::arg("threads"));
    m.def("sf_prep_fast", &septum_assign::sf_prep_fast, nc("at"), nc("peak"), nc("hill"), nc("alive"), nc("lvl"), nc("sh"), nc("tall"), py::arg("hw"), py::arg("w_px"), py::arg("fine"), py::arg("far_lim"), py::arg("grain"), py::arg("threads"));
    m.def("sf_scatter_fast", &septum_assign::sf_scatter_fast, nc("order"), nc("alive"), nc("hill"), nc("low"), nc("far"), nc("sh"), nc("own"), nc("chance"), nc("number"), nc("cell_sub"), nc("post_sub"), py::arg("threads"));
    m.def("scale_and_f32", &septum_assign::scale_and_f32, nc("X64"), nc("Y64"), py::arg("scale"), py::arg("threads"));
    m.def("prior_scatter_fast", &septum_assign::prior_scatter_fast, nc("order"), nc("live"), nc("far"), nc("far2"), nc("who"), nc("home"), nc("names"), nc("sure"), nc("told"), py::arg("reach"), py::arg("n_given"), nc("cell_sub"), nc("post_sub"), py::arg("threads"));
}
