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
        if(k==claim::own||k==claim::overlap){
            Values b(n);fill(a.mutable_data(),b.mutable_data());return dot(a,b).cast<D>();
        }
        fill(a.mutable_data(),nullptr);
        return k==claim::squared?dot(a,a).cast<D>():sum(a).cast<D>();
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
        evidence=R::inspect(v.field,v.plan,v.paths,seeds.home,v.live,width,radius2,depth,v.store,v.temp);
        // The two compact arrays in the resident reduction are ordered
        // by hill. Preserve their complete pairwise sum, including tails.
        Arena::Scope scope(v.temp);
        const L m=evidence.summary.n,first=evidence.anchored;
        Paged<D> squares(v.temp,first+evidence.empty,16LL<<20);
        vector<R::Summary> buf(min(m,row_block));
        L given=0,empty=first;
        for(L i=0;i<m;i+=row_block){
            L k=min(m-i,row_block);evidence.summary.read(buf.data(),i,k);
            for(L j=0;j<k;++j)if(buf[j].alive){
                squares[buf[j].known?given++:empty++]=buf[j].mass*buf[j].mass;
            }
        }
        require(given==first&&empty==squares.n,"incomplete hill magnitudes");
        const D given_sq=expression::sum(first,[&](L k){return squares[k];});
        const D free_sq=expression::sum(evidence.empty,[&](L k){return squares[k+first];});
        D missing=free_sq/max(given_sq,1e-9);
        return std::make_tuple(evidence.labelled,missing);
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

    void first(D step,D depth,I last,bool single,const atlas::Layers& layers){
        require(evidence.labelled>0&&!pairs.values,"not a fresh calibrated population");
        scale={step,depth,last,single};
        const auto& v=source;
        py::gil_scoped_release go;
        const auto& g=v.field.grid;
        auto pitch=[&](D height){return septum_rings::pitch(g.lx,g.ly,height,step,D(v.field.n));};
        pairs=claim::distances(data(),evidence.seed,layers,pitch,true,v.team,v.files,v.store,v.temp,budget);
    }

    py::tuple survey(Picks omit,py::object dot,py::object sum)const{
        require(pairs.values&&omit.ndim()==1,"incomplete calibrated population");
        claim::Survey u;
        {
            py::gil_scoped_release go;
            claim::NewCells cells{omit.data(),nullptr,L(omit.size())};
            u=claim::measure(data(),pairs,cells,Mixed{dot,sum},source.team,source.temp,budget);
        }
        L n=u.bins.size();
        Values table({L(7),n}),area(L(pairs.places.size()));D* a=table.mutable_data();
        for(L i=0;i<n;++i){
            const auto& v=u.bins[i];a[i]=v.count;a[n+i]=v.same;a[2*n+i]=v.hits;a[3*n+i]=v.fooled;
            a[4*n+i]=v.other;a[5*n+i]=v.known;a[6*n+i]=v.total;
        }
        std::copy(pairs.places.begin(),pairs.places.end(),area.mutable_data());
        return py::make_tuple(u.amounts,table,area,py::make_tuple(u.report.fallback,u.report.largest));
    }

    // Only per-hill sufficient statistics cross the native boundary.
    py::tuple unstained_stats(Values told_arr,D width,py::object logarithm)const{
        require(pairs.values&&told_arr.ndim()==1&&told_arr.size()==scale.last+1,"invalid told table");
        const auto& v=source;
        const L m=evidence.summary.n;
        const L n=v.field.n;
        const D* told_ptr=told_arr.data();
        py::array_t<D> top_arr({m,L(3)});
        py::array_t<D> tall_arr(m);
        py::array_t<L> many_arr(m);
        py::array_t<bool> alive_arr(m);
        py::array_t<bool> has_in_arr(m);
        py::array_t<bool> has_out_arr(m);
        py::array_t<D> mass_hill_arr(m);
        py::array_t<D> nh_arr(m);
        py::array_t<D> nbare_arr(m);
        py::array_t<D> sign_all_arr(m);
        py::array_t<D> sign_bare_arr(m);
        py::array_t<D> known_num_arr(m);

        D* top_p=top_arr.mutable_data();
        D* tall_p=tall_arr.mutable_data();
        L* many_p=many_arr.mutable_data();
        bool* alive_p=alive_arr.mutable_data();
        bool* has_in_p=has_in_arr.mutable_data();
        bool* has_out_p=has_out_arr.mutable_data();
        D* mass_p=mass_hill_arr.mutable_data();
        D* nh_p=nh_arr.mutable_data();
        D* nbare_p=nbare_arr.mutable_data();
        D* sall_p=sign_all_arr.mutable_data();
        D* sbare_p=sign_bare_arr.mutable_data();
        D* kn_p=known_num_arr.mutable_data();
        std::fill_n(has_in_p,m,false);
        std::fill_n(has_out_p,m,false);
        std::fill_n(mass_p,m,0.);
        std::fill_n(nh_p,m,0.);
        std::fill_n(nbare_p,m,0.);
        std::fill_n(sall_p,m,0.);
        std::fill_n(sbare_p,m,0.);
        std::fill_n(kn_p,m,0.);
        bool has_free=false;
        bool has_pairs=false;

        {
            py::gil_scoped_release go;
            const L hw=v.plan.hw(),w_px=v.plan.w;
            const D px=v.plan.pitch;
            vector<R::Summary> sbuf(min(m,row_block));
            vector<L> kbuf(min(m,row_block));
            for(L i=0;i<m;i+=row_block){
                L k=min(m-i,row_block);
                evidence.summary.read(sbuf.data(),i,k);
                v.paths.peaks.read(kbuf.data(),i,k);
                for(L j=0;j<k;++j){
                    L idx=i+j;
                    tall_p[idx]=sbuf[j].high;
                    many_p[idx]=L(sbuf[j].known);
                    alive_p[idx]=sbuf[j].alive!=0;
                    if(alive_p[idx]&&many_p[idx]==0)has_free=true;
                    L pk=kbuf[j];
                    top_p[3*idx+0]=D((pk%hw)/w_px)*px;
                    top_p[3*idx+1]=D(pk%w_px)*px;
                    top_p[3*idx+2]=D(pk/hw)*width;
                }
            }
            if(has_free&&n>0&&evidence.terms){
                auto log=[&](D* p,L length){
                    py::gil_scoped_acquire lock;
                    Values block(length,p,py::none());
                    logarithm(block,block);
                };
                auto d=data();
                expression::Totals output{mass_p,nh_p,nbare_p,sall_p,sbare_p,kn_p,has_in_p,has_out_p,many_p};
                expression::Score score{d,pairs.values,told_ptr,output,v.temp,{}};
                has_pairs=score.compute(log).groups!=0;
            }
        }
        return py::make_tuple(top_arr,tall_arr,many_arr,alive_arr,has_in_arr,has_out_arr,
                              mass_hill_arr,nh_arr,nbare_arr,sign_all_arr,sign_bare_arr,known_num_arr,has_pairs);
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
            // Pass 1: gone[bin] = tally(free * sure[hill]) / max(tally(out), 1e-9)
            vector<D> free_sure(len,0.),out_tot(len,0.);
            Window w(v.field);
            const L block=min(n,row_block);
            vector<I> hill(block);vector<B> flags(block);vector<claim::Reply> rep(block);
            for(L i=0;i<n;i+=block){
                L k=min(block,n-i);w.load(i,k,weights);
                v.paths.hill.read(hill.data(),i,k);evidence.members.read(flags.data(),i,k);pairs.values.read(rep.data(),i,k);
                for(L j=0;j<k;++j){
                    if(!(flags[j]&R::visible)||rep[j].id<0||(flags[j]&R::given))continue;
                    L b=scale.bin(rep[j].first);
                    D wt=w.mass(j);
                    out_tot[b]+=wt;
                    I h=hill[j];
                    if(!is_given[h])free_sure[b]+=wt*sure_p[h];
                }
            }
            vector<D> theirs(len,0.);
            for(L b=0;b<len;++b){
                D g=free_sure[b]/max(out_tot[b],1e-9);
                theirs[b]=min(ch_p[b]/max(1.-g,1e-9),1.);
            }
            // Per-hill source, overlap and loss.
            for(L i=0;i<n;i+=block){
                L k=min(block,n-i);w.load(i,k,weights);
                v.paths.hill.read(hill.data(),i,k);evidence.members.read(flags.data(),i,k);pairs.values.read(rep.data(),i,k);
                for(L j=0;j<k;++j){
                    if(!(flags[j]&R::visible)||rep[j].id<0||(flags[j]&R::given))continue;
                    I h=hill[j];
                    if(is_given[h])continue;
                    D wt=w.mass(j);
                    size_p[h]+=wt;
                    L b=scale.bin(rep[j].first);
                    if(D(b)<reach){
                        old_p[h]+=wt;
                        lost_p[h]+=wt*theirs[b];
                    }
                }
            }
        }
        return py::make_tuple(size_arr,old_arr,lost_arr);
    }

    auto deliver(Picks pick,Values saved,L fresh,Values told,D reach){
        const auto& v=source;
        require(pairs.values&&pick.ndim()==1&&pick.size()==saved.size()&&saved.ndim()==1&&
            told.ndim()==1&&told.size()==scale.last+1,"invalid population posterior");
        py::gil_scoped_release go;
        claim::NewCells cells{pick.data(),saved.data(),L(pick.size())};
        auto q=claim::assign(data(),pairs,cells,fresh,told.data(),reach,v.answers,v.team,v.files,v.store,v.temp,budget);
        return std::make_pair(q.written,q.tree.candidates);
    }
};

using Group=std::shared_ptr<Round>;
inline void bind(py::module_& m){
    py::class_<Round,Group>(m,"Round")
        .def("totals",&Round::totals)
        .def("first",&Round::first)
        .def("gap",&Round::gap)
        .def("survey",&Round::survey)
        .def("unstained_stats",&Round::unstained_stats)
        .def("pick_stats",&Round::pick_stats)
        .def("deliver",&Round::deliver);
}
} // namespace septum_stream::guide
