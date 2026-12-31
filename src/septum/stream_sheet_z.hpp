#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
#include "stream_window.hpp"

namespace septum_stream::sheet_z {

struct OwnerZ {
    I owner;
    D z;
    bool operator<(const OwnerZ& o) const noexcept {
        return owner != o.owner ? owner < o.owner : key(z) < key(o.z);
    }
};

struct Spec {
    vector<D> z0;
    D sig_z = 0.;
    D px_z = 0.5;
    I hz = 0;
    vector<B> keep_rz;
    bool active() const noexcept { return hz > 0 && !keep_rz.empty(); }
    bool allows(I owner, D z) const noexcept {
        if (!active() || owner < 0 || size_t(owner) >= z0.size()) return true;
        const D uz = (z - z0[size_t(owner)]) / sig_z;
        const L bz = std::clamp<L>(L(std::nearbyint(uz / px_z)) + L(hz), 0, 2 * L(hz));
        const size_t rz = size_t(std::abs(bz - L(hz)));
        return rz < keep_rz.size() ? (keep_rz[rz] != 0) : false;
    }
};

inline D shorth_midpoint(const vector<D>& zs, size_t denom, D& span_out) noexcept {
    const size_t m = zs.size();
    if (m == 0) { span_out = -1.; return 0.; }
    if (m == 1) { span_out = -1.; return zs[0]; }
    const size_t k = std::max<size_t>(1, m / std::max<size_t>(1, denom));
    D best_w = zs[k] - zs[0];
    for (size_t j = 1; j + k < m; ++j) {
        best_w = std::min(best_w, zs[j + k] - zs[j]);
    }
    const D tol = 1e-12 * (zs[m - 1] - zs[0]);
    size_t j_first = 0, j_last = 0;
    bool found = false;
    for (size_t j = 0; j + k < m; ++j) {
        if (zs[j + k] - zs[j] <= best_w + tol) {
            if (!found) { j_first = j; found = true; }
            j_last = j;
        }
    }
    span_out = best_w;
    return 0.5 * (0.5 * (zs[j_first] + zs[j_first + k]) + 0.5 * (zs[j_last] + zs[j_last + k]));
}

inline D sym_median(vector<D>& v) {
    if (v.empty()) return 0.;
    std::sort(v.begin(), v.end(), [](D a, D b) { return key(a) < key(b); });
    const size_t m = v.size();
    return 0.5 * (v[(m - 1) / 2] + v[m / 2]);
}

// Stain-Free: compute z0[hill], sig_z, px_z, hz, and exact integer-unit 1D half-panel histograms g0, g1, w_rz!
inline std::tuple<vector<D>, D, D, I, vector<D>, vector<D>> sf_stats(
    const Field& physical, const Column& hill_col, const Column& alive_col, I coarse, I grid_k, I far_max, Arena& temp
) {
    const L n = physical.n, nh = alive_col.n;
    if (!physical.layers || nh <= 0 || n <= 0) return {{}, 0., 0.5, 0, {}, {}};
    Arena::Scope scope(temp);
    vector<B> alive(size_t(nh), 0);
    alive_col.read(alive.data(), 0, nh);
    Runs<OwnerZ> runs(temp, n, 16LL << 20);
    Window w(physical);
    const L block = std::min(n, row_block); const size_t cap = size_t(block);
    vector<I> hill(cap);
    L live_cnt = 0;
    for (L i = 0; i < n; i += block) {
        const L k = std::min(block, n - i);
        w.load(i, k, layer);
        hill_col.read(hill.data(), i, k);
        for (L j = 0; j < k; ++j) {
            const I h = hill[size_t(j)];
            if (h >= 0 && h < nh && alive[size_t(h)]) {
                runs.add({h, w.z(j)});
                ++live_cnt;
            }
        }
    }
    if (live_cnt < 2) return {{}, 0., 0.5, 0, {}, {}};
    runs.finish();

    vector<D> z0(size_t(nh), 0.), spans, cur_zs;
    I cur_h = -1;
    auto flush_h = [&]() {
        if (cur_h >= 0 && !cur_zs.empty()) {
            D sp = -1.;
            z0[size_t(cur_h)] = shorth_midpoint(cur_zs, size_t(coarse) * size_t(grid_k), sp);
            if (L(cur_zs.size()) >= L(coarse) && sp >= 0.) spans.push_back(sp);
            cur_zs.clear();
        }
    };
    runs.visit([&](const OwnerZ& r) {
        if (r.owner != cur_h) { flush_h(); cur_h = r.owner; }
        cur_zs.push_back(r.z);
    });
    flush_h();
    if (spans.empty()) return {{}, 0., 0.5, 0, {}, {}};
    const D nyq_z = 1. / D(std::max<L>(physical.grid.z.planes - 1, 1));
    const D sig_z = std::max({D(coarse) * sym_median(spans), nyq_z, 1e-12});

    D u_max = 0.;
    for (L i = 0; i < n; i += block) {
        const L k = std::min(block, n - i);
        w.load(i, k, layer);
        hill_col.read(hill.data(), i, k);
        for (L j = 0; j < k; ++j) {
            const I h = hill[size_t(j)];
            if (h >= 0 && h < nh && alive[size_t(h)]) {
                u_max = std::max(u_max, std::abs(w.z(j) - z0[size_t(h)]) / sig_z);
            }
        }
    }
    const D px_z = std::max(1. / D(coarse), u_max / D(far_max - coarse));
    const I hz = I(std::min<L>(L(u_max / px_z) + L(coarse), L(far_max)));
    const size_t nz = size_t(2 * hz + 1);
    vector<Q> q0(nz, 0), q1(nz, 0);
    vector<B> half_buf(cap);
    for (L i = 0; i < n; i += block) {
        const L k = std::min(block, n - i);
        w.load(i, k, layer | weights);
        hill_col.read(hill.data(), i, k);
        physical.half.read(half_buf.data(), i, k);
        for (L j = 0; j < k; ++j) {
            const I h = hill[size_t(j)];
            if (h < 0 || h >= nh || !alive[size_t(h)]) continue;
            const D uz = (w.z(j) - z0[size_t(h)]) / sig_z;
            const size_t bz = size_t(std::clamp<L>(L(std::nearbyint(uz / px_z)) + L(hz), 0, 2 * L(hz)));
            const Q u = Q(w.units(j));
            if (half_buf[size_t(j)] == 0) q0[bz] += u;
            else q1[bz] += u;
        }
    }
    const D scale = physical.weight ? Mass::scale : 1.;
    vector<D> g0(nz, 0.), g1(nz, 0.);
    for (size_t b = 0; b < nz; ++b) { g0[b] = D(q0[b]) / scale; g1[b] = D(q1[b]) / scale; }
    return {std::move(z0), sig_z, px_z, hz, std::move(g0), std::move(g1)};
}

} // namespace septum_stream::sheet_z
