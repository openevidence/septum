// The highest saddle between adjacent hills in a molecular density field.
// Follow strict ascents across the active z frontier and contract each
// resolved path to its terminal. Only summits, contact edges and band
// boundaries survive the sweep. Short volumes use ordinary dense
// tiles if they fit the same bounded working-set budget.
#pragma once

namespace passage {
using L = int64_t;
using I = int32_t;
static constexpr L maxL = std::numeric_limits<L>::max();
static constexpr I none = std::numeric_limits<I>::min();
static constexpr L integer_limit = L(1) << std::numeric_limits<double>::digits;
static constexpr L divisor = Molecules::PART * Molecules::PART;
static constexpr int dx[10] = {1, -1, 0, 0, 1, -1, 1, -1, 0, 0};
static constexpr int dy[10] = {0, 0, 1, -1, 1, 1, -1, -1, 0, 0};
static constexpr int dl[10] = {0, 0, 0, 0, 0, 0, 0, 0, 1, -1};
static constexpr double diag = .7071067811865476; // 1/sqrt(2), rounded once
static void check(bool ok, const char* reason) {
    if (!ok) throw std::invalid_argument(reason);
}
static L product(L a, L b) {
    check(a > 0 && b > 0 && a <= maxL / b, "invalid field size");
    return a * b;
}
struct Chart {
    L h, w, l, side, span, hw, nx, ny, nz;
    Chart(L h_, L w_, L l_, L side_, L span_)
        : h(h_), w(w_), l(l_), side(side_), span(span_), hw(product(h, w)) {
        product(hw, l);
        check(side > 0 && span > 0, "empty tile");
        nx = 1 + (w - 1) / side;
        ny = 1 + (h - 1) / side;
        nz = 1 + (l - 1) / span;
        L maxPixels = product(product(std::min(h, side), std::min(w, side)), std::min(l, span));
        check(maxPixels < std::numeric_limits<I>::max(), "tile ordinal overflow");
    }
    L raster(L z, L r, L c) const { return (z * h + r) * w + c; }
    L owner(L z, L r, L c) const { return ((z / span) * ny + r / side) * nx + c / side; }
    bool lateral() const { return nx * ny > 1; }
};
// target before linking: -1 for an internal summit, else an entrance pixel
// across a seam. After linking it is a global region index, then its root.
struct Region {
    L target, first;
    double top, mass;
};
struct Face {
    double value;
    I node = -1;
};
struct Deposit {
    L p, id, c;
};
template <class J> struct Arc {
    J a, b;
    double v;
};
template <class J> static void add(std::vector<Arc<J>>& out, J a, J b, double v) {
    if (a == b || a < 0 || b < 0) return;
    if (a > b) std::swap(a, b);
    out.push_back({a, b, v});
}
template <class J> static void coalesce(std::vector<Arc<J>>& a) {
    std::sort(a.begin(), a.end(), [](const Arc<J>& u, const Arc<J>& v) {
        if (u.a != v.a) return u.a < v.a;
        if (u.b != v.b) return u.b < v.b;
        return u.v > v.v;
    });
    a.erase(std::unique(a.begin(), a.end(), [](const Arc<J>& u, const Arc<J>& v) { return u.a == v.a && u.b == v.b; }),
            a.end());
}
struct Sheet {
    L r0 = 0, c0 = 0, h = 0, w = 0, base = 0;
    L z0 = 0, z1 = 0, lower = -1, upper = -1;
    std::vector<Region> hill;
    std::vector<Face> side;
    std::vector<Arc<I>> within, forest;
    L pairs = 0, low = 0;
    std::vector<Deposit> pieces;
    I make(L q, L p, double top) {
        I j = I(hill.size());
        hill.push_back({q, p, top, 0.});
        return ~j;
    }
    L border(L z, L r, L c) const {
        if (z == z0 && lower >= 0) return lower + r * w + c;
        if (z == z1 - 1 && upper >= 0) return upper + r * w + c;
        return (z - z0) * (2 * w + 2 * h) +
               (r == 0 ? c : r == h - 1 ? w + c : c == 0 ? 2 * w + r : 2 * w + h + r);
    }
    Face contact(L z, L r, L c) const { return side.empty() ? Face{0., -1} : side[border(z, r, c)]; }
};
struct Scratch {
    std::vector<L> raw;
    std::vector<double> sm, tmp;
    std::vector<I> next;
    std::vector<Arc<I>> links;
};

// For one pair, retain the highest pass, independently of which side
// or which pixel found it. Bucket by source in place, then index the
// destinations directly. Each original contact is visited twice.
static void collect_pairs(std::vector<Arc<I>>& edges, size_t hills) {
    // There are at most five forward edges per local pixel. For more
    // layers than fit one tile, a tile is 1x1 and has only depth edges.
    check(edges.size() < size_t(std::numeric_limits<I>::max()), "local edge index overflow");
    std::vector<I> head(hills, -1), best(hills, -1);
    for (I i = 0; i < I(edges.size()); ++i) {
        auto& p = edges[i];
        I& start = head[p.a];
        p.a = start;
        start = i;
    }
    for (I a = 0; a < I(hills); ++a) {
        for (I i = head[a]; i >= 0;) {
            auto& p = edges[i];
            I next = p.a;
            p.a = a;
            I& j = best[p.b];
            if (j < 0 || edges[j].a != a)
                j = i;
            else {
                edges[j].v = std::max(edges[j].v, p.v);
                p.a = -1;
            }
            i = next;
        }
    }
    edges.erase(std::remove_if(edges.begin(), edges.end(), [](const auto& p) { return p.a < 0; }), edges.end());
}

// A region with no perimeter pixel is complete: an incoming or outgoing
// path must visit the perimeter. Count each complete pair here. Its link
// may be omitted if it closes a cycle of *earlier* complete links. If the
// endpoints still differ globally, each endpoint component has a rejected
// edge on that earlier path, hence a top above twice its pass. Tops cannot
// decrease; both components must reject the omitted link as well. This
// argument preserves the actual ordered merges, not just connectivity.
static void certify(Sheet& t, std::vector<Arc<I>>& edges, double unit) {
    std::vector<I> up(t.hill.size());
    std::iota(up.begin(), up.end(), 0);
    for (const auto& face : t.side)
        if (face.node >= 0) up[face.node] = -1;
    size_t used = 0;
    for (auto x : edges) {
        if (up[x.a] < 0 || up[x.b] < 0) {
            t.within.push_back(x);
            continue;
        }
        const auto& a = t.hill[x.a];
        const auto& b = t.hill[x.b];
        if (std::min(a.mass, b.mass) < unit) continue;
        ++t.pairs;
        if (2. * x.v < std::min(a.top, b.top)) {
            ++t.low;
            continue;
        }
        if (a.first > b.first) std::swap(x.a, x.b);
        edges[used++] = x;
    }
    edges.resize(used);
    std::sort(edges.begin(), edges.end(), [&](const Arc<I>& p, const Arc<I>& q) {
        if (p.v != q.v) return p.v > q.v;
        if (p.a != q.a) return t.hill[p.a].first < t.hill[q.a].first;
        return t.hill[p.b].first < t.hill[q.b].first;
    });
    auto root = [&](I i) {
        while (up[i] != i) {
            up[i] = up[up[i]];
            i = up[i];
        }
        return i;
    };
    for (const auto& x : edges) {
        I a = root(x.a), b = root(x.b);
        if (a == b) continue;
        up[b] = a;
        t.forest.push_back(x);
    }
}

static void extract(const Molecules& m, const Kernel& k, const Chart& g, L t, Sheet& out, Scratch& s, double px, double dz,
                    bool replay, double unit) {
    out.z1 = g.l;
    const L y0 = out.r0 = (t / g.nx) * g.side, x0 = out.c0 = (t % g.nx) * g.side;
    const L h = out.h = std::min(g.side, g.h - y0), w = out.w = std::min(g.side, g.w - x0), hw = h * w;
    const L halo = k.m() + 1, H = h + 2 * halo, W = w + 2 * halo, A = product(H, W), P = product(A, g.l);
    s.raw.resize(P);
    if (!m.fill(s.raw.data(), 2, px, y0 - halo, x0 - halo, g.l, H, W)) return;
    s.sm.resize(P);
    s.tmp.resize(A);
    blur(s.raw.data(), s.sm.data(), s.tmp.data(), k, g.l, H, W);
    s.next.resize(hw * g.l);
    I* parent = s.next.data();
    const L* raw = s.raw.data();
    double* f = s.sm.data();
    const L margin = halo * W + halo;
    const double inv = 1. / dz;
    const L delta[10] = {1, -1, W, -W, W + 1, W - 1, 1 - W, -W - 1, A, -A};
    const double step[10] = {1., 1., 1., 1., diag, diag, diag, diag, inv, inv};
    // Non-negative centers never climb to zeros. Clear the one-pixel
    // outside rim at the edge of the *field*, not at an internal seam.
    for (L z = 0; z < g.l; ++z) {
        double* plane = f + z * A + margin;
        if (y0 == 0) std::fill_n(plane - W - 1, w + 2, 0.);
        if (y0 + h == g.h) std::fill_n(plane + h * W - 1, w + 2, 0.);
        if (x0 == 0)
            for (L r = -1; r <= h; ++r) plane[r * W - 1] = 0.;
        if (x0 + w == g.w)
            for (L r = -1; r <= h; ++r) plane[r * W + w] = 0.;
        for (L r = 0; r < h; ++r) {
            for (L c = 0; c < w; ++c) {
                const L at = z * A + margin + r * W + c, i = z * hw + r * w + c;
                int d = -1;
                double best = 0.;
                const double v = f[at];
                auto offer = [&](int q) {
                    const double h0 = (f[at + delta[q]] - v) * step[q];
                    if (h0 > best) {
                        d = q;
                        best = h0;
                    }
                };
                for (int q = 0; q < 8; ++q) offer(q);
                if (z + 1 < g.l) offer(8);
                if (z > 0) offer(9);
                if (d < 0) {
                    parent[i] = (v == 0. && raw[at] == 0) ? none : out.make(-1, g.raster(z, r + y0, c + x0), v);
                } else {
                    const L a = r + dy[d], b = c + dx[d], l = z + dl[d];
                    if (a >= 0 && a < h && b >= 0 && b < w)
                        parent[i] = I(l * hw + a * w + b);
                    else
                        parent[i] = out.make(g.raster(l, y0 + a, x0 + b), g.raster(z, r + y0, c + x0), 0.);
                }
            }
        }
    }
    // Nonnegative entries point strictly uphill inside the tile; negative
    // entries are terminal codes. Each pixel is compressed to one terminal.
    for (I i = 0; i < g.l * hw; ++i) {
        if (parent[i] < 0) continue;
        I v = i;
        while (parent[v] >= 0) v = parent[v];
        I u = i;
        while (parent[u] >= 0) {
            I p = parent[u];
            parent[u] = parent[v];
            u = p;
        }
    }
    s.links.clear();
    out.side.resize((2 * w + 2 * h) * g.l);
    for (L z = 0; z < g.l; ++z)
        for (L r = 0; r < h; ++r)
            for (L c = 0; c < w; ++c) {
                const L at = z * A + margin + r * W + c, i = z * hw + r * w + c;
                const I j = parent[i] == none ? -1 : ~parent[i];
                if (r == 0 || c == 0 || r + 1 == h || c + 1 == w) out.side[out.border(z, r, c)] = {f[at], j};
                if (j < 0) continue;
                const L p = g.raster(z, r + y0, c + x0);
                auto& a = out.hill[j];
                a.first = std::min(a.first, p);
                if (raw[at]) {
                    if (replay) out.pieces.push_back({p, j, raw[at]});
                    a.mass += double(raw[at]) / double(divisor);
                }
                auto pair = [&](L n, L q) {
                    if (parent[i] != parent[n] && parent[n] != none) add(s.links, j, I(~parent[n]), std::min(f[at], f[q]));
                };
                if (c + 1 < w) pair(i + 1, at + 1);
                if (r + 1 < h) {
                    if (c > 0) pair(i + w - 1, at + W - 1);
                    pair(i + w, at + W);
                    if (c + 1 < w) pair(i + w + 1, at + W + 1);
                }
                if (z + 1 < g.l) pair(i + hw, at + A);
            }
    collect_pairs(s.links, out.hill.size());
    certify(out, s.links, unit);
}

// A terminal is either ~j for a resolved hill j, or the index of a
// strictly ascending move across the active plane. The latter bound the
// live path state by one label per pixel, not one label per voxel.
struct Ascent {
    I pixel, alias;
    L first;
    double mass;
};
struct Wave {
    std::vector<I> previous, label, parent, forward, alias;
    std::vector<Ascent> old, next;
    std::vector<I> head, best;
    std::vector<Arc<I>> open, pending, finished;
    size_t retained = 0;

    // When a path crosses a worker seam or contributes to a floating
    // replay, save a handle to its eventual terminal. Ordinary upward
    // paths vanish as soon as the next plane has consumed them.
    I handle(I x) {
        if (x < 0) return x;
        I& a = next[x].alias;
        if (a == none) {
            a = I(alias.size());
            alias.push_back(none);
        }
        return a;
    }
    I resolve(I a) {
        I q = a;
        while (q >= 0) q = alias[q];
        if (q == none) {
            check(a == none, "unresolved boundary handle");
            return -1;
        }
        while (a >= 0) {
            I b = alias[a];
            alias[a] = q;
            a = b;
        }
        return ~q;
    }
    I map(I x) const {
        if (x < 0) return x;
        const I q = I(old.size());
        I y = x < q ? forward[x] : x;
        return y < 0 ? y : y - q;
    }

    // Paths can turn back across the previous plane. Contract those
    // chains first, then push the mass of each old path exactly once.
    void contract(Sheet& out) {
        const I count = I(old.size());
        forward.resize(old.size());
        for (I j = 0; j < count; ++j) forward[j] = label[old[j].pixel];
        for (I j = 0; j < count; ++j) {
            I root = forward[j];
            while (root >= 0 && root < count) root = forward[root];
            I i = j;
            while (forward[i] != root) {
                I u = forward[i];
                forward[i] = root;
                i = u;
            }
            const auto& p = old[j];
            if (root < 0) {
                check(root != none, "missing axial entrance");
                auto& dst = out.hill[~root];
                dst.first = std::min(dst.first, p.first);
                dst.mass += p.mass;
                if (p.alias != none) alias[p.alias] = root;
            } else {
                auto& dst = next[root - count];
                dst.first = std::min(dst.first, p.first);
                dst.mass += p.mass;
                if (p.alias != none) {
                    if (dst.alias == none)
                        dst.alias = p.alias;
                    else
                        alias[p.alias] = dst.alias;
                }
            }
        }
        for (I& a : label) a = map(a);
        for (I& a : previous) a = map(a);
        head.assign(next.size(), -1);
        for (const auto& edge : open) contact(map(edge.a), map(edge.b), edge.v);
        open.clear();
    }

    void contact(I a, I b, double v) {
        if (a == b || a == none || b == none) return;
        if (a < b) std::swap(a, b);
        if (a < 0) {
            finished.push_back({~a, ~b, v});
        } else {
            I i = I(pending.size());
            pending.push_back({head[a], b, v});
            head[a] = i;
        }
    }
    // Parallel contacts with the same endpoints carry only their maximum.
    // A pending edge has at least one unresolved endpoint: bucket by it,
    // then address the opposite endpoint directly and clear only used slots.
    void close(size_t hills) {
        best.resize(hills + next.size(), -1);
        auto index = [&](I x) { return x < 0 ? size_t(~x) : hills + size_t(x); };
        for (I a = 0; a < I(head.size()); ++a) {
            size_t first = open.size();
            for (I j = head[a]; j >= 0; j = pending[j].a) {
                const auto& p = pending[j];
                I& entry = best[index(p.b)];
                if (entry < 0) {
                    entry = I(open.size());
                    open.push_back({a, p.b, p.v});
                } else {
                    open[entry].v = std::max(open[entry].v, p.v);
                }
            }
            for (size_t j = first; j < open.size(); ++j) best[index(open[j].b)] = -1;
        }
        pending.clear();
        // Amortize compaction over a plane or a doubling of retained edges.
        if (finished.size() - retained >= std::max(retained, label.size())) {
            collect_pairs(finished, hills);
            retained = finished.size();
        }
        std::swap(previous, label);
        std::swap(old, next);
        next.clear();
    }
};

static void sweep(const frontier3d::Molecules& m, const frontier3d::Kernel& k,
                  const Chart& g, L t, Sheet& out, double px, double dz, bool replay, double unit) {
    const L y0 = out.r0 = (t / g.nx % g.ny) * g.side, x0 = out.c0 = (t % g.nx) * g.side;
    const L h = out.h = std::min(g.side, g.h - y0), w = out.w = std::min(g.side, g.w - x0), hw = h * w;
    const L z0 = out.z0 = (t / (g.nx * g.ny)) * g.span;
    const L z1 = out.z1 = z0 + std::min(g.span, g.l - z0);
    const L halo = k.m() + 1, H = h + 2 * halo, W = w + 2 * halo, A = product(H, W);
    const L margin = halo * W + halo;
    if (!frontier3d::incident(m, px, y0 - halo, x0 - halo, H, W)) return;
    const L first = std::max<L>(0, z0 - k.mz() - 1);
    const L end = z1 + std::min(g.l - z1, k.mz() + 1);
    frontier3d::Buffer work;
    // At least three raw slots retain the central mass when the next
    // smoothed plane is read, including a delta-function depth kernel.
    frontier3d::Source<1> input(m, k, work, H, W, g.l, y0 - halo, x0 - halo, px, 2,
                                std::max<L>(1, k.mz()), 1, first, end);
    if (work.ids.empty()) return;
    work.image.resize(static_cast<size_t>(product(3, A)));
    auto plane = [&](L z) { return work.image.data() + (z % 3) * A + margin; };
    auto fill = [&](L z) {
        double* p = plane(z);
        frontier3d::surface(input, z, p - margin);
        if (y0 == 0) std::fill_n(p - W - 1, w + 2, 0.);
        if (y0 + h == g.h) std::fill_n(p + h * W - 1, w + 2, 0.);
        if (x0 == 0)
            for (L r = -1; r <= h; ++r) p[r * W - 1] = 0.;
        if (x0 + w == g.w)
            for (L r = -1; r <= h; ++r) p[r * W + w] = 0.;
    };
    L seams = g.lateral() ? product(z1 - z0, 2 * (w + h)) : 0;
    if (z0 > 0) {
        out.lower = seams;
        seams += hw;
    }
    if (z1 < g.l) {
        out.upper = seams;
        seams += hw;
    }
    out.side.assign(static_cast<size_t>(seams), Face{0., none});
    const L delta[8] = {1, -1, W, -W, W + 1, W - 1, 1 - W, -W - 1};
    const double inv = 1. / dz;
    Wave f;
    f.previous.assign(hw, none);
    f.label.resize(hw);
    f.parent.resize(hw);
    if (z0) fill(z0 - 1);
    fill(z0);
    for (L z = z0; z < z1; ++z) {
        if (z + 1 < g.l) fill(z + 1);
        const double* v = plane(z);
        const double* below = z > 0 ? plane(z - 1) : v;
        const double* above = z + 1 < g.l ? plane(z + 1) : v;
        const L* raw = input.mass(z) + (halo + 1) * input.pitch + halo + 1;
        const L raster = g.raster(z, y0, x0);
        for (L r = 0; r < h; ++r) {
            for (L c = 0; c < w; ++c) {
                const L at = r * W + c, i = r * w + c, p = raster + g.w * r + c;
                int d = -1;
                double best = 0.;
                auto offer = [&](int q, double e) {
                    if (e > best) {
                        best = e;
                        d = q;
                    }
                };
                for (int q = 0; q < 8; ++q)
                    offer(q, (v[at + delta[q]] - v[at]) * (q < 4 ? 1. : diag));
                offer(8, (above[at] - v[at]) * inv);
                offer(9, (below[at] - v[at]) * inv);
                f.parent[i] = I(i);
                if (d < 0) {
                    f.label[i] = v[at] == 0. && raw[r * input.pitch + c] == 0 ? none : out.make(-1, p, v[at]);
                } else if (d < 8) {
                    const L a = r + dy[d], b = c + dx[d];
                    if (a >= 0 && a < h && b >= 0 && b < w)
                        f.parent[i] = I(a * w + b);
                    else
                        f.label[i] = out.make(g.raster(z, y0 + a, x0 + b), p, 0.);
                } else if (d == 8) {
                    if (z + 1 == z1) {
                        f.label[i] = out.make(p + g.hw, p, 0.);
                    } else {
                        f.label[i] = I(f.old.size() + f.next.size());
                        f.next.push_back({I(i), none, p, 0.});
                    }
                } else {
                    f.label[i] = z == z0 ? out.make(p - g.hw, p, 0.) : f.previous[i];
                }
            }
        }
        for (I i = 0; i < I(hw); ++i) {
            I j = i;
            while (f.parent[j] != j) {
                f.parent[j] = f.parent[f.parent[j]];
                j = f.parent[j];
            }
            f.label[i] = f.label[j];
        }
        f.contract(out);
        const bool cap = (z == z0 && z0 > 0) || (z + 1 == z1 && z1 < g.l);
        for (L r = 0; r < h; ++r) {
            for (L c = 0; c < w; ++c) {
                const L at = r * W + c, i = r * w + c;
                const I j = f.label[i];
                if (j == none) continue;
                if (cap || (g.lateral() && (r == 0 || c == 0 || r + 1 == h || c + 1 == w)))
                    out.side[out.border(z, r, c)] = {v[at], f.handle(j)};
                const L p = raster + r * g.w + c, deposit = raw[r * input.pitch + c];
                auto accumulate = [&](auto& dst) {
                    dst.first = std::min(dst.first, p);
                    if (deposit) dst.mass += double(deposit) / double(divisor);
                };
                if (j < 0)
                    accumulate(out.hill[~j]);
                else
                    accumulate(f.next[j]);
                if (replay && deposit) out.pieces.push_back({p, f.handle(j), deposit});
                auto pair = [&](I other, double u) {
                    if (j != other) f.contact(j, other, std::min(v[at], u));
                };
                if (c + 1 < w) pair(f.label[i + 1], v[at + 1]);
                if (r + 1 < h) {
                    if (c > 0) pair(f.label[i + w - 1], v[at + W - 1]);
                    pair(f.label[i + w], v[at + W]);
                    if (c + 1 < w) pair(f.label[i + w + 1], v[at + W + 1]);
                }
                if (z > z0) pair(f.previous[i], below[at]);
            }
        }
        f.close(out.hill.size());
    }
    check(f.old.empty() && f.open.empty(), "open axial path");
    for (auto& face : out.side) face.node = f.resolve(face.node);
    if (!out.pieces.empty()) {
        // Interior hills are checked for mass before global stitching.
        // Replay them now too, in the exact raster order of the deposits.
        for (auto& p : out.hill) p.mass = 0.;
        for (auto& term : out.pieces) {
            term.id = f.resolve(I(term.id));
            out.hill[term.id].mass += double(term.c) / double(divisor);
        }
    }
    collect_pairs(f.finished, out.hill.size());
    certify(out, f.finished, unit);
}

static void stitch(const Chart& g, std::vector<Sheet>& tiles, std::vector<Region*>& list) {
    L regions = 0, parts = 0;
    for (auto& t : tiles) {
        t.base = regions;
        regions += L(t.hill.size());
        parts += L(t.pieces.size());
    }
    list.reserve(regions);
    for (auto& t : tiles)
        for (auto& a : t.hill) {
            if (a.target < 0)
                a.target = L(list.size());
            else {
                L p = a.target, z = p / g.hw, r = (p % g.hw) / g.w, c = p % g.w;
                auto& u = tiles[g.owner(z, r, c)];
                const auto side = u.contact(z, r - u.r0, c - u.c0);
                check(side.node >= 0, "missing uphill entrance");
                a.target = u.base + side.node;
            }
            list.push_back(&a);
        }
    // An inter-tile link represents one or more strict ascents. Consequently
    // it cannot participate in a directed cycle. Flatten every path once.
    for (L j = 0; j < L(list.size()); ++j) {
        L p = j;
        while (list[p]->target != p) p = list[p]->target;
        L k = j;
        while (list[k]->target != p) {
            L z = list[k]->target;
            list[k]->target = p;
            k = z;
        }
        if (p != j) {
            list[p]->first = std::min(list[p]->first, list[j]->first);
            list[p]->mass += list[j]->mass;
        }
    }
    if (parts) {
        // Every partial sum is exact if the total numerator fits the
        // significand. Outside that envelope addition order matters.
        // Excluding zero additions is safe (every term is nonnegative).
        for (auto p : list) p->mass = 0.;
        std::vector<Deposit> terms;
        terms.reserve(parts);
        for (auto& t : tiles) {
            for (auto v : t.pieces) {
                v.id = t.hill[v.id].target;
                terms.push_back(v);
            }
            std::vector<Deposit>().swap(t.pieces);
        }
        std::sort(terms.begin(), terms.end(), [](const Deposit& v, const Deposit& w) { return v.p < w.p; });
        for (const auto& v : terms) list[v.id]->mass += double(v.c) / double(divisor);
    }
}

static std::vector<Region*> identify(const std::vector<Region*>& list) {
    std::vector<Region*> raster;
    for (L j = 0; j < L(list.size()); ++j)
        if (list[j]->target == j && list[j]->mass > 0.) raster.push_back(list[j]);
    // Number hills by first visit, not by the summit index.
    std::sort(raster.begin(), raster.end(), [](const Region* p, const Region* q) { return p->first < q->first; });
    for (L j = 0; j < L(raster.size()); ++j) raster[j]->first = j;
    return raster;
}

static std::vector<Arc<L>> contacts(const Chart& g, std::vector<Sheet>& sheets, const std::vector<Region*>& list,
                                    double unit) {
    std::vector<Arc<L>> all, local;
    auto rank = [&](const Sheet& t, I j) -> L {
        if (j < 0) return -1;
        auto& b = *list[t.hill[j].target];
        return b.mass < unit ? -1 : b.first;
    };
    for (auto& t : sheets) {
        if (t.side.empty()) continue;
        local.clear();
        for (const auto& a : t.within) add(local, rank(t, a.a), rank(t, a.b), a.v);
        // The four forward planar moves own each crossing once, including
        // diagonal contacts where four tiles meet.
        auto offer = [&](L z, L r, L c) {
            const Face a = t.contact(z, r, c);
            L i = rank(t, a.node);
            if (i < 0) return;
            for (int d : {0, 2, 4, 5}) {
                L y = r + dy[d], x = c + dx[d];
                if (y >= 0 && y < t.h && x >= 0 && x < t.w) continue;
                y += t.r0;
                x += t.c0;
                if (y < 0 || y >= g.h || x < 0 || x >= g.w) continue;
                auto& u = sheets[g.owner(z, y, x)];
                const Face b = u.contact(z, y - u.r0, x - u.c0);
                add(local, i, rank(u, b.node), std::min(a.value, b.value));
            }
        };
        for (L z = t.z0; g.lateral() && z < t.z1; ++z) {
            for (L c = 0; c < t.w; ++c) {
                offer(z, 0, c);
                if (t.h > 1) offer(z, t.h - 1, c);
            }
            for (L r = 1; r < t.h - 1; ++r) {
                offer(z, r, 0);
                if (t.w > 1) offer(z, r, t.w - 1);
            }
        }
        if (t.z1 < g.l) {
            const auto& u = sheets[g.owner(t.z1, t.r0, t.c0)];
            for (L r = 0; r < t.h; ++r) {
                for (L c = 0; c < t.w; ++c) {
                    const auto a = t.contact(t.z1 - 1, r, c);
                    const auto b = u.contact(t.z1, r, c);
                    add(local, rank(t, a.node), rank(u, b.node), std::min(a.value, b.value));
                }
            }
        }
        coalesce(local);
        all.insert(all.end(), local.begin(), local.end());
    }
    coalesce(all);
    return all;
}

struct Answer {
    L pairs = 0, low = 0;
    double pieces = 0.;
};
static void merge(std::vector<Region*>& raster, std::vector<Arc<L>>& links, const std::vector<Sheet>& tiles,
                  Answer& result) {
    result.pairs = L(links.size());
    for (const auto& p : links) result.low += 2. * p.v < std::min(raster[p.a]->top, raster[p.b]->top);
    size_t count = links.size();
    for (const auto& t : tiles) count += t.forest.size();
    links.reserve(count);
    for (const auto& t : tiles) {
        result.pairs += t.pairs;
        result.low += t.low;
        // Both endpoints are complete so each is its own final region,
        // ranked by identify(). Their relative raster order cannot change.
        for (auto e : t.forest) links.push_back({t.hill[e.a].first, t.hill[e.b].first, e.v});
    }
    std::sort(links.begin(), links.end(), [](const Arc<L>& p, const Arc<L>& q) {
        if (p.v != q.v) return p.v > q.v;
        if (p.a != q.a) return p.a < q.a;
        return p.b < q.b;
    });
    for (L i = 0; i < L(raster.size()); ++i) raster[i]->target = i;
    auto root = [&](L i) {
        while (raster[i]->target != i) {
            auto& p = raster[i]->target;
            p = raster[p]->target;
            i = p;
        }
        return i;
    };
    for (const auto& p : links) {
        L a = root(p.a), b = root(p.b);
        if (a == b || 2. * p.v < std::min(raster[a]->top, raster[b]->top)) continue;
        if (raster[a]->top < raster[b]->top) std::swap(a, b);
        raster[b]->target = a;
        raster[a]->mass += raster[b]->mass;
        raster[b]->mass = 0.;
    }
    double total = 0., mlogm = 0.;
    for (auto p : raster) {
        if (p->mass > 0.) {
            total += p->mass;
            mlogm += p->mass * std::log(p->mass);
        }
    }
    if (total > 0.) result.pieces = std::exp(std::log(total) - mlogm / total);
}
// Balance the full-field seams against simultaneous worker scratch.
// For square side s and halo b the per-plane storage proxy (in bytes) is
// workers * [D*(s+2*b)^2 + sizeof(I)*s^2] + B*h*w/s. The four sides
// hold samples, possible exit regions and pointers; the two forward sides
// own three crossing neighbors per pixel. Minimize the strictly convex
// proxy by the sign of its forward difference. As a cache bound allow
// up to one MiB of local path indices. This changes storage only.
static L tile_side(L h, L w, L levels, L halo, int workers) {
    constexpr L local_pixels = (L(1) << 20) / sizeof(I);
    constexpr L boundary = 4 * (sizeof(Face) + sizeof(Region) + sizeof(Region*)) + 6 * sizeof(Arc<L>);
    const double planes = sizeof(L) + sizeof(double) + double(sizeof(double)) / levels;
    const double perimeter = double(boundary) * h * w;
    L lo = 1, hi = std::max<L>(1, L(std::sqrt(double(local_pixels) / levels)));
    while (lo < hi) {
        const L s = (lo + hi) / 2;
        const double growth = workers * (planes * (2. * (s + 2 * halo) + 1.) + sizeof(I) * (2. * s + 1.));
        if (growth * s * (s + 1) < perimeter)
            lo = s + 1;
        else
            hi = s;
    }
    return lo;
}

static py::tuple tiled(In<float> X, In<float> Y, In<I> Zl, In<u8> half, In<L> Wq, In<L> begin, double side, L nx, L ny,
                       double px, L h, L w, L levels, In<double> k, In<double> kz, double dz, double unit, int nt) {
    check(product(nx, ny) < maxL && begin.ndim() == 1 && begin.size() == nx * ny + 1 && begin.data()[0] == 0,
          "invalid index");
    check(std::is_sorted(begin.data(), begin.data() + begin.size()), "nonmonotone index");
    const auto m = molecules(X, Y, Zl, half, Wq, begin, side, nx, ny, levels);
    const auto kernel0 = kernel(k, kz);
    check(kernel0.m() >= 0 && kernel0.mz() >= 0, "empty kernel");
    check(kernel0.m() < std::numeric_limits<I>::max(), "padding overflow");
    check(h > 0 && w > 0 && levels > 0 && nt > 0, "invalid map size");
    const L support = frontier3d::diameter(levels, kernel0.mz());
    // Choose storage, not a different estimator. The active window
    // holds the raw kernel, three blurred planes, a separable scratch
    // plane, six path tables, two sets of ascents and two contact lists
    // with five forward neighbors per site. A shorter stack can be
    // cheaper as one dense tile. Its maximum depth is O(1 + radius).
    constexpr L contacts_per_site = 5;
    constexpr L live = 6 * sizeof(I) + 2 * sizeof(Ascent) + 2 * contacts_per_site * sizeof(Arc<I>);
    constexpr L dense = sizeof(double) + sizeof(L) + sizeof(I);
    const L rolling_depth = (support * sizeof(L) + 3 * sizeof(double) + live) / dense;
    const bool rolling = levels > std::max(support, rolling_depth);
    // Charge the same local path cache to the previous and new labels,
    // planar links and forwarding indices, not a full stack of pointers.
    constexpr L active_pixels = (L(1) << 20) / (4 * sizeof(I));
    const L tile = rolling ? L(std::sqrt(double(active_pixels)))
                           : tile_side(h, w, levels, kernel0.m() + 1, nt);
    const L xy = product(1 + (h - 1) / tile, 1 + (w - 1) / tile);
    const L target = 1 + (septum_mt::effective_threads(nt, levels) - 1) / xy;
    const L bands = std::min(target, levels / support);
    // At most five forward contacts per pixel with signed local indices.
    const L max_depth = (std::numeric_limits<I>::max() - 1) /
                        (contacts_per_site * product(std::min(h, tile), std::min(w, tile)));
    const L span = rolling ? std::min(max_depth, 1 + (levels - 1) / bands) : levels;
    const Chart g(h, w, levels, tile, span);
    check(px > 0. && dz > 0. && unit > 0. && std::isfinite(px) &&
              std::isfinite(side) && std::isfinite(dz) && std::isfinite(unit),
          "invalid map units");
    check(std::max(g.h, g.w) <= maxL / 2, "padding overflow");
    for (auto v : kernel0.k) check(v >= 0. && std::isfinite(v), "bad xy kernel");
    for (auto v : kernel0.kz) check(v >= 0. && std::isfinite(v), "bad depth kernel");
    Answer result;
    {
        py::gil_scoped_release go;
        L limit = integer_limit / divisor;
        bool replay = false;
        for (L i = 0; i < m.n; ++i) {
            L z = m.has_w ? m.Wq[i] : 1;
            check(z >= 0 && z <= maxL / divisor, "invalid deposited mass");
            if (z > limit)
                replay = true;
            else
                limit -= z;
            check(m.X[i] >= 0. && m.Y[i] >= 0. && m.X[i] / px < g.w && m.Y[i] / px < g.h, "coordinates outside field");
        }
        const frontier3d::Molecules events{m.X, m.Y, m.Zl, m.half, m.Wq, m.start,
                                           m.side, m.n, m.nx, m.ny, m.has_w};
        const frontier3d::Kernel window{kernel0.k, kernel0.kz};
        std::vector<Sheet> sheets(g.nx * g.ny * g.nz);
        septum_mt::dynamic_pool(nt, L(sheets.size()), [&](std::atomic<L>& work) {
            Scratch s;
            for (L t; (t = work.fetch_add(1)) < L(sheets.size());) {
                if (rolling)
                    sweep(events, window, g, t, sheets[t], px, dz, replay, unit);
                else
                    extract(m, kernel0, g, t, sheets[t], s, px, dz, replay, unit);
            }
        });
        std::vector<Region*> list;
        stitch(g, sheets, list);
        auto raster = identify(list);
        auto all = contacts(g, sheets, list, unit);
        merge(raster, all, sheets, result);
    }
    return py::make_tuple(result.pairs, result.low, result.pieces);
}
} // namespace passage
