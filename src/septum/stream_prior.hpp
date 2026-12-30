#pragma once
#include "stream_atlas.hpp"
#include "stream_guided.hpp"

namespace septum_stream::atlas {
namespace py=pybind11;
struct Ruler {
    FieldRef f;
    incidence::Nuclear groups;
    Ruler(FieldRef source,py::object dot):f(source){
        py::gil_scoped_release go;groups=incidence::first(f->at(),guide::Squares{dot});
    }
    auto measure(const Lens& lens,D dz,bool single,py::object dot){
        const auto& field=f->at();auto& run=*f->run;
        py::gil_scoped_release go;
        ascent::Plan p{lens.pitch,dz,lens.h,lens.w,lens.z,lens.edge,lens.k,lens.kz,single,false,false};
        incidence::NoReport report;
        auto m=incidence::correspondence(field,p,groups,guide::Squares{dot},run.source.store,f->temp(),run.files,run.team,report);
        return std::make_pair(m.same,m.hills);
    }
};
inline auto compare(Frame& f,D depth){
    if(depth==0.)return std::pair<L,L>{};
    Arena::Scope scope(f.temp());auto& job=*f.run;
    near::Atlas<3> search(f.at(),f.at().nucleus,depth,f.temp(),job.files,job.team);
    return search.compare(job.team);
}
// Rows in their order, with the values that solver.py has in memory.
inline py::tuple rows(Frame& f,L at,L n){
    const auto& q=f.at();require(at>=0&&n>0&&n<=q.n-at,"rows out of range");
    py::array_t<F> x(n),y(n);py::array_t<I> gene(n),nucleus(n);
    py::array_t<D> z(q.layers?n:0),mass(q.weight?n:0);
    auto *xs=x.mutable_data(),*ys=y.mutable_data();auto *gs=gene.mutable_data(),*ks=nucleus.mutable_data();
    auto *zs=z.mutable_data(),*ms=mass.mutable_data();
    {
        py::gil_scoped_release go;Window w(q);CellCursor cell(q);
        for(L i=0;i<n;i+=row_block){
            const L m=min(row_block,n-i);w.load(at+i,m,all);
            for(L j=0;j<m;++j){
                std::tie(xs[i+j],ys[i+j])=w.position(j,cell.at(at+i+j));
                gs[i+j]=w.gene(j);ks[i+j]=w.nucleus(j);
                if(q.layers)zs[i+j]=w.z(j);
                if(q.weight)ms[i+j]=w.mass(j);
            }
        }
    }
    return py::make_tuple(x,y,q.layers?py::object(z):py::none(),gene,nucleus,q.weight?py::object(mass):py::none());
}
// The tops of the hills: where they are, whether in tissue, how high, the first and the last molecule of each; and how many pixels
// lie in a layer and in a row, and how wide one is.
inline py::tuple summits(Trace& map){
    const auto& r=map.paths;const L n=r.hill.n,m=r.peaks.n;
    require(map.grid.rims&&r.level.n==n,"missing heights");
    py::array_t<L> site(m),first(m),last(m);py::array_t<bool> alive(m);py::array_t<D> tall(m);
    auto *s=site.mutable_data(),*f=first.mutable_data(),*l=last.mutable_data();auto *a=alive.mutable_data();auto *t=tall.mutable_data();
    {
        py::gil_scoped_release go;
        vector<B> on(min(m,row_block));
        for(L i=0;i<m;i+=row_block){
            const L k=min(row_block,m-i);r.peaks.read(s+i,i,k);map.alive.read(on.data(),i,k);
            for(L j=0;j<k;++j)a[i+j]=on[j]!=0;
        }
        std::fill_n(t,m,0.);std::fill_n(f,m,n);std::fill_n(l,m,L(-1));
        vector<I> hill(min(n,row_block));vector<F> level(hill.size());
        for(L i=0;i<n;i+=row_block){
            const L k=min(row_block,n-i);r.hill.read(hill.data(),i,k);r.level.read(level.data(),i,k);
            for(L j=0;j<k;++j){const I h=hill[j];t[h]=max(t[h],D(level[j]));f[h]=min(f[h],i+j);l[h]=i+j;}
        }
        for(L i=0;i<m;++i)if(!(t[i]>0.))t[i]=1.;
    }
    return py::make_tuple(site,alive,tall,first,last,map.grid.hw(),map.grid.w,map.grid.pitch);
}
// Rows in their order as `_deal` has them in memory: gene, hill (-1: none in tissue), side of the top and core, suspicion, mass.
inline py::tuple hill_rows(Trace& map,py::array_t<L,py::array::c_style> site,py::array_t<bool,py::array::c_style> alive,
                           py::array_t<D,py::array::c_style> tall,L grain,L at,L n){
    const auto& f=map.frame->physical();const auto& p=map.grid;const auto& r=map.paths;
    require(at>=0&&n>0&&n<=f.n-at&&site.size()==r.peaks.n&&alive.size()==r.peaks.n&&tall.size()==r.peaks.n,"rows out of range");
    py::array_t<I> gene(n),hill(n),low(n);py::array_t<std::uint8_t> mark(n);py::array_t<D> mass(f.weight?n:0);
    auto *gs=gene.mutable_data(),*hs=hill.mutable_data(),*ls=low.mutable_data();auto *ks=mark.mutable_data();auto *ms=mass.mutable_data();
    const auto *s=site.data();const auto *a=alive.data();const auto *t=tall.data();
    {
        py::gil_scoped_release go;
        const auto nearest=[&](F v){return p.single?L(F(v+F(.5*p.pitch))/F(p.pitch)):L((D(v)+.5*p.pitch)/p.pitch);};
        map.frame->run->team.each(n,[&](L lo,L hi,int){
            Window w(f);CellCursor cell(f);const L cap=min(hi-lo,row_block);
            vector<F> level(cap),share(cap);
            for(L i=lo;i<hi;i+=row_block){
                const L k=min(row_block,hi-i);
                w.load(at+i,k,xy|genes|weights);
                r.hill.read(hs+i,at+i,k);r.level.read(level.data(),at+i,k);r.own.read(share.data(),at+i,k);
                for(L j=0;j<k;++j){
                    const I h=hs[i+j];const auto [x,y]=w.position(j,cell.at(at+i+j));
                    ls[i+j]=settle::suspected(level[j],t[h],share[j],grain);
                    ks[i+j]=std::uint8_t(4*(2.*D(level[j])>t[h])+2*(nearest(y)>s[h]%p.hw()/p.w)+(nearest(x)>s[h]%p.w));
                    gs[i+j]=w.gene(j);if(f.weight)ms[i+j]=w.mass(j);
                    if(!a[h])hs[i+j]=-1;
                }
            }
        });
    }
    return py::make_tuple(gene,hill,mark,low,mass);
}
inline guide::Group propose(Map map){
    auto& f=*map->frame;auto& job=*f.run;
    require(job.answers&&map->grid.rims&&f.at().nuclei>0,"missing nuclear support");
    guide::Site src{map,f.at(),map->grid,map->paths,map->alive,map->book->area,f.temp(),job.team,job.files,*job.answers};
    return make_shared<guide::Round>(src);
}
} // namespace septum_stream::atlas
