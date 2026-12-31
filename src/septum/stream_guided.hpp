#pragma once
#include <pybind11/numpy.h>
#include <pybind11/stl.h>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include "stream_probability.hpp"
#include "stream_bridge.hpp"
#include "rings.hpp"

namespace septum_stream::guide {
namespace py=pybind11;
namespace R=crown;
using Record=std::shared_ptr<void>;
using Picks=py::array_t<L,py::array::c_style>;
using Values=py::array_t<D,py::array::c_style>;

struct __attribute__((visibility("hidden"))) Squares {
    py::object& dot;
    template<class Fn>D operator()(L n,Fn fill)const{
        py::gil_scoped_acquire lock;Values v(n);fill(v.mutable_data());
        return dot(v,v).cast<D>();
    }
};
struct __attribute__((visibility("hidden"))) Mixed {
    py::object& dot;
    py::object& sum;
    template<class Fn>D operator()(int k,L n,Fn fill)const{
        py::gil_scoped_acquire lock;Values a(n);
        if(k==claim::own){Values b(n);fill(a.mutable_data(),b.mutable_data());return dot(a,b).cast<D>();}
        fill(a.mutable_data(),nullptr);
        return sum(a).cast<D>();
    }
};

struct Site {
    Record owner;
    const Field& field;
    const ascent::Plan& plan;
    const ascent::Roots& paths;
    const Column& live;
    Arena& store;
    Arena& temp;
    Team& team;
    const vector<int>& files;
    publish::Answers& answers;
};

struct Round {
    const Site source;
    const claim::Budget budget;
    incidence::Margins seeds;
    R::Evidence evidence;
    claim::Distance pairs;
    claim::Scale scale{};
    explicit Round(Site parent,claim::Budget room={}):source(std::move(parent)),budget(room){}

    auto totals(D width,D radius2,D depth,py::object dot){
        const auto& v=source;
        require(!evidence.members&&v.field.nuclei>0,"not an unmeasured guided width");
        py::gil_scoped_release go;
        auto groups=incidence::first(v.field,Squares{dot});
        seeds=incidence::reduce(v.field,v.paths.hill,v.paths.peaks.n,groups,Squares{dot},v.store,v.temp,v.team,true);
        evidence=R::inspect(v.field,v.plan,v.paths,seeds.home,v.live,width,radius2,depth,v.store,v.temp,v.team);
        return evidence.labelled;
    }

    // Every hill: where its top lies, how high it is, how many nuclei are given on it, whether it lies in tissue, and what it holds.
    py::tuple hills(D width)const{
        const auto& v=source;const L m=evidence.summary.n,hw=v.plan.hw(),row=v.plan.w;const D px=v.plan.pitch;
        Values top({m,L(3)}),tall(m),held(m);Picks many(m);py::array_t<bool> alive(m);
        D* t=top.mutable_data();D* h=tall.mutable_data();D* a=held.mutable_data();L* k=many.mutable_data();bool* on=alive.mutable_data();
        {
            py::gil_scoped_release go;
            vector<R::Summary> rows(min(m,row_block));vector<L> peak(rows.size());
            for(L i=0;i<m;i+=row_block){
                const L n=min(m-i,row_block);evidence.summary.read(rows.data(),i,n);v.paths.peaks.read(peak.data(),i,n);
                for(L j=0;j<n;++j){
                    const auto& u=rows[j];D* at=t+3*(i+j);const L p=peak[j];
                    at[0]=D((p%hw)/row)*px;at[1]=D(p%row)*px;at[2]=D(p/hw)*width;
                    h[i+j]=u.high;k[i+j]=L(u.known);on[i+j]=u.alive!=0;a[i+j]=u.mass;
                }
            }
        }
        return py::make_tuple(top,tall,many,alive,held);
    }

    // The mass of every gene inside of the nuclei, beside them within a radius, and in all.
    Values by_gene(D radius2)const{
        require(bool(pairs.values),"incomplete calibrated population");
        const auto& v=source;const L kinds=v.field.genes;
        vector<vector<Q>> part(v.team.size(),vector<Q>(3*kinds));
        Values table({L(3),kinds});D* sum=table.mutable_data();
        {
            py::gil_scoped_release go;
            v.team.each(v.field.n,[&](L lo,L hi,int worker){
                Q* a=part[worker].data();Window w(v.field);const L block=min(hi-lo,row_block);
                vector<B> flags(block);vector<claim::Reply> near(block);
                for(L i=lo;i<hi;i+=block){
                    const L n=min(block,hi-i);w.load(i,n,genes|nuclei|weights);
                    evidence.members.read(flags.data(),i,n);pairs.values.read(near.data(),i,n);
                    for(L j=0;j<n;++j){
                        const L g=w.gene(j);const Q u=w.units(j);a[2*kinds+g]+=u;
                        if(flags[j]&R::given)a[g]+=u;
                        else if((flags[j]&R::visible)&&near[j].id>=0&&w.nucleus(j)<0&&near[j].first<=F(radius2))a[kinds+g]+=u;
                    }
                }
            });
            for(L i=0;i<3*kinds;++i){
                Q u=0;for(const auto& p:part)u+=p[i];
                sum[i]=v.field.weight?D(u)/Mass::scale:D(u);
            }
        }
        return table;
    }

    D gap()const{
        py::gil_scoped_release go;
        auto none=[](const R::Center&,D,const bridge::Best&){};
        const auto& v=source;
        auto q=v.plan.depth>1?bridge::measure<3>(evidence.bridge,v.temp,v.team,none):
                              bridge::measure<2>(evidence.bridge,v.temp,v.team,none);
        return q.gap;
    }

    claim::Data data()const{return {source.field,source.paths,seeds.home,evidence,scale};}

    void first(D step,D depth,I last,bool single,const atlas::Layers& layers,bool area){
        require(evidence.labelled>0&&!pairs.values,"not a fresh calibrated population");
        scale={step,depth,last,single};
        const auto& v=source;
        py::gil_scoped_release go;
        const auto& g=v.field.grid;
        auto pitch=[&](D height){return septum_rings::pitch(g.lx,g.ly,height,step,D(v.field.n));};
        pairs=claim::distances(data(),evidence.seed,layers,pitch,area,v.team,v.files,v.store,v.temp,budget);
    }

    py::tuple survey(py::object dot,py::object sum)const{
        require(bool(pairs.values),"incomplete calibrated population");
        claim::Survey u;
        {
            py::gil_scoped_release go;
            u=claim::measure(data(),pairs,Mixed{dot,sum},source.team,source.temp,budget);
        }
        L n=u.bins.size();
        Values table({L(6),n}),area(L(pairs.places.size()));D* a=table.mutable_data();
        for(L i=0;i<n;++i){
            const auto& v=u.bins[i];a[i]=v.count;a[n+i]=v.same;a[2*n+i]=v.hits;a[3*n+i]=v.fooled;
            a[4*n+i]=v.other;a[5*n+i]=v.known;
        }
        std::copy(pairs.places.begin(),pairs.places.end(),area.mutable_data());
        return py::make_tuple(u.amounts,table,area);
    }

    // Only per-hill sufficient statistics cross the native boundary.
    py::tuple unstained_stats(Values told,Picks many,py::object logarithm)const{
        const auto& v=source;const L m=evidence.summary.n;
        require(pairs.values&&told.ndim()==1&&told.size()==scale.last+1&&many.ndim()==1&&many.size()==m,"invalid told table");
        Values table({L(6),m});py::array_t<bool> there({L(2),m});
        D* a=table.mutable_data();bool* b=there.mutable_data();std::fill_n(a,6*m,0.);std::fill_n(b,2*m,false);
        bool known=false;
        if(evidence.terms){
            py::gil_scoped_release go;
            auto log=[&](D* p,L length){py::gil_scoped_acquire lock;Values block(length,p,py::none());logarithm(block,block);};
            auto d=data();
            expression::Totals output{a,a+m,a+2*m,a+3*m,a+4*m,a+5*m,b,b+m,many.data()};
            expression::Score score{d,pairs.values,told.data(),output,v.temp,v.team,{}};
            known=score.compute(log).groups!=0;
        }
        return py::make_tuple(table,there,known);
    }

    // Expected-F1 increments for unseeded cells, one per hill.
    py::tuple pick_stats(Values sure_arr,Values chance_arr,D reach)const{
        require(pairs.values&&sure_arr.ndim()==1&&sure_arr.size()==evidence.summary.n&&
                chance_arr.ndim()==1&&chance_arr.size()==scale.last+1,"invalid pick_stats inputs");
        const auto& v=source;
        const L m=evidence.summary.n;
        const L n=v.field.n;
        const L len=scale.last+1;
        const D* sure_p=sure_arr.data();
        const D* ch_p=chance_arr.data();

        py::array_t<D> size_arr(m),old_arr(m),lost_arr(m);
        D* size_p=size_arr.mutable_data();
        D* old_p=old_arr.mutable_data();
        D* lost_p=lost_arr.mutable_data();
        std::fill_n(size_p,m,0.);std::fill_n(old_p,m,0.);std::fill_n(lost_p,m,0.);

        {
            py::gil_scoped_release go;
            vector<B> is_given(m,0),is_alive(m,0);
            vector<R::Summary> sbuf(min(m,row_block));
            for(L i=0;i<m;i+=row_block){
                L k=min(m-i,row_block);evidence.summary.read(sbuf.data(),i,k);
                for(L j=0;j<k;++j){is_given[i+j]=sbuf[j].known>0;is_alive[i+j]=sbuf[j].alive!=0;}
            }
            // Pass 1: summed part by part, with one thread as with many, and as `solver.py::_tally` does in memory.
            constexpr L PCHUNK = 1LL << 18;
            const L nchunks = (n + PCHUNK - 1) / PCHUNK;
            vector<D> free_sure(static_cast<size_t>(len), 0.), out_tot(static_cast<size_t>(len), 0.);
            vector<D> c_fs(static_cast<size_t>(nchunks * len), 0.), c_ot(static_cast<size_t>(nchunks * len), 0.);
            v.team.each(nchunks, [&](L clo, L chi, int) {
                Window tw(v.field);
                const L blk = min(PCHUNK, row_block);
                vector<I> th(static_cast<size_t>(blk)); vector<B> tf(static_cast<size_t>(blk)); vector<claim::Reply> tr(static_cast<size_t>(blk));
                for (L ci = clo; ci < chi; ++ci) {
                    const L r0 = ci * PCHUNK, r1 = min(n, r0 + PCHUNK);
                    D* fs = c_fs.data() + ci * len; D* ot = c_ot.data() + ci * len;
                    for (L i = r0; i < r1; i += blk) {
                        const L k = min(blk, r1 - i);
                        tw.load(i, k, weights);
                        v.paths.hill.read(th.data(), i, k); evidence.members.read(tf.data(), i, k); pairs.values.read(tr.data(), i, k);
                        for (L j = 0; j < k; ++j) {
                            if (!(tf[size_t(j)] & R::visible) || tr[size_t(j)].id < 0 || (tf[size_t(j)] & R::given)) continue;
                            const L b = scale.bin(tr[size_t(j)].first);
                            const D wt = tw.mass(j);
                            ot[b] += wt;
                            const I h = th[size_t(j)];
                            if (!is_given[size_t(h)]) fs[b] += wt * sure_p[h];
                        }
                    }
                }
            });
            for (L ci = 0; ci < nchunks; ++ci) {
                const D* fs = c_fs.data() + ci * len; const D* ot = c_ot.data() + ci * len;
                for (L b = 0; b < len; ++b) { free_sure[size_t(b)] += fs[b]; out_tot[size_t(b)] += ot[b]; }
            }
            vector<D> theirs(static_cast<size_t>(len), 0.);
            for (L b = 0; b < len; ++b) {
                const D g = free_sure[size_t(b)] / max(out_tot[size_t(b)], 1e-9);
                theirs[size_t(b)] = min(ch_p[b] / max(1. - g, 1e-9), 1.);
            }
            // Pass 2: per-hill source, overlap and loss — parallelized across v.team via compact bin counts!
            if (v.team.size() > 1 && n >= PCHUNK && m <= (1LL << 22)) {
                vector<std::atomic<uint64_t>> u_size(static_cast<size_t>(m)), u_old(static_cast<size_t>(m));
                for (L i = 0; i < m; ++i) { u_size[size_t(i)].store(0, std::memory_order_relaxed); u_old[size_t(i)].store(0, std::memory_order_relaxed); }
                // Quantize lost_p? No — keep exact double via deterministic fixed-chunk hill-list merge (only taken rows: <5% of n!).
                struct LostPair { I h; D val; };
                vector<vector<LostPair>> chunk_lost(static_cast<size_t>(nchunks));
                v.team.each(nchunks, [&](L clo, L chi, int) {
                    Window tw(v.field);
                    const L blk = min(PCHUNK, row_block);
                    vector<I> th(static_cast<size_t>(blk)); vector<B> tf(static_cast<size_t>(blk)); vector<claim::Reply> tr(static_cast<size_t>(blk));
                    for (L ci = clo; ci < chi; ++ci) {
                        const L r0 = ci * PCHUNK, r1 = min(n, r0 + PCHUNK);
                        auto& cl = chunk_lost[size_t(ci)];
                        for (L i = r0; i < r1; i += blk) {
                            const L k = min(blk, r1 - i);
                            tw.load(i, k, weights);
                            v.paths.hill.read(th.data(), i, k); evidence.members.read(tf.data(), i, k); pairs.values.read(tr.data(), i, k);
                            for (L j = 0; j < k; ++j) {
                                if (!(tf[size_t(j)] & R::visible) || tr[size_t(j)].id < 0 || (tf[size_t(j)] & R::given)) continue;
                                const I h = th[size_t(j)];
                                if (is_given[size_t(h)]) continue;
                                const uint64_t u = uint64_t(tw.units(j));
                                u_size[size_t(h)].fetch_add(u, std::memory_order_relaxed);
                                const L b = scale.bin(tr[size_t(j)].first);
                                if (D(b) < reach) {
                                    u_old[size_t(h)].fetch_add(u, std::memory_order_relaxed);
                                    cl.push_back({h, tw.mass(j) * theirs[size_t(b)]});
                                }
                            }
                        }
                    }
                });
                const D inv_s = v.field.weight ? (1. / Mass::scale) : 1.;
                for (L i = 0; i < m; ++i) {
                    size_p[i] = D(u_size[size_t(i)].load(std::memory_order_relaxed)) * inv_s;
                    old_p[i] = D(u_old[size_t(i)].load(std::memory_order_relaxed)) * inv_s;
                }
                for (L ci = 0; ci < nchunks; ++ci) {
                    for (const auto& lp : chunk_lost[size_t(ci)]) lost_p[lp.h] += lp.val;
                }
            } else {
                Window w(v.field);
                const L block = min(n, row_block);
                vector<I> hill(static_cast<size_t>(block)); vector<B> flags(static_cast<size_t>(block)); vector<claim::Reply> rep(static_cast<size_t>(block));
                for (L i = 0; i < n; i += block) {
                    const L k = min(block, n - i); w.load(i, k, weights);
                    v.paths.hill.read(hill.data(), i, k); evidence.members.read(flags.data(), i, k); pairs.values.read(rep.data(), i, k);
                    for (L j = 0; j < k; ++j) {
                        if (!(flags[size_t(j)] & R::visible) || rep[size_t(j)].id < 0 || (flags[size_t(j)] & R::given)) continue;
                        const I h = hill[size_t(j)];
                        if (is_given[size_t(h)]) continue;
                        const D wt = w.mass(j);
                        size_p[h] += wt;
                        const L b = scale.bin(rep[size_t(j)].first);
                        if (D(b) < reach) { old_p[h] += wt; lost_p[h] += wt * theirs[size_t(b)]; }
                    }
                }
            }
        }
        return py::make_tuple(size_arr,old_arr,lost_arr);
    }

    auto sheet_stats(Picks pick,I coarse,I far_max){
        const auto& v=source;
        require(pairs.values&&pick.ndim()==1,"invalid sheet_stats pick");
        py::gil_scoped_release go;
        claim::NewCells cells{pick.data(),nullptr,L(pick.size())};
        return claim::guided_sheet_stats(data(),pairs,cells,coarse,far_max,v.team,v.files,v.store,v.temp,budget);
    }
    auto deliver(Picks pick,Values saved,L fresh,Values told,D reach,
                 vector<D> z0={},D sig_z=0.,D px_z=0.5,I hz=0,vector<B> keep_rz={}){
        const auto& v=source;
        require(pairs.values&&pick.ndim()==1&&pick.size()==saved.size()&&saved.ndim()==1&&
            told.ndim()==1&&told.size()==scale.last+1,"invalid population posterior");
        py::gil_scoped_release go;
        claim::NewCells cells{pick.data(),saved.data(),L(pick.size())};
        sheet_z::Spec sheet{std::move(z0),sig_z,px_z,hz,std::move(keep_rz)};
        auto q=claim::assign(data(),pairs,cells,fresh,told.data(),reach,sheet,v.answers,v.team,v.files,v.store,v.temp,budget);
        return std::make_pair(q.written,q.tree.candidates);
    }
};

using Group=std::shared_ptr<Round>;
inline void bind(py::module_& m){
    py::class_<Round,Group>(m,"Round")
        .def("totals",&Round::totals)
        .def("hills",&Round::hills)
        .def("by_gene",&Round::by_gene)
        .def("first",&Round::first)
        .def("gap",&Round::gap)
        .def("survey",&Round::survey)
        .def("unstained_stats",&Round::unstained_stats)
        .def("pick_stats",&Round::pick_stats)
        .def("sheet_stats",&Round::sheet_stats)
        .def("deliver",&Round::deliver,py::arg("pick"),py::arg("saved"),py::arg("fresh"),py::arg("told"),py::arg("reach"),
             py::arg("z0")=vector<D>{},py::arg("sig_z")=0.,py::arg("px_z")=0.5,py::arg("hz")=0,py::arg("keep_rz")=vector<B>{});
}
} // namespace septum_stream::guide
