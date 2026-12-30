#pragma once
#include "stream_extent.hpp"
#include "stream_tournament.hpp"

namespace septum_stream::vouch {
using cut::Memory;using cut::Shape;using cut::Plane;using cut::Unary;
using atlas::File;using atlas::Cover;
struct Law {
    I unit,edge,pin;
    D perimeter,need;
    L least;
};
struct Audit {
    L voters=0,seen=0,regions=0,kept=0,spill=0,peak=0;
    D sum=0.,gain=0.;bool positive=false;
};
struct Budget {
    cut::Limits mem{288LL<<20,40LL<<20,1LL<<17,256};
    L painting=36LL<<20,components=32LL<<20;
};
struct Evidence {
    D a,b;
    void add(D left,D right)noexcept{a+=left;b+=right;}
    D sum()const noexcept{return a+b;}
};
struct Votes {
    const L *row,*col;
    const D *a,*b;
    L n;
};

// A sparse sequence of writes in original order. If the whole plane is
// already resident, initialize it in place instead of making another copy.
template<class T,class Paint>void deposit(Memory& mem,Plane<T>& table,L bytes,Paint paint){
    if(table.direct){
        auto* data=table.owned.get();std::fill_n(data,table.size.n,T{});paint(data);
    }else{
        Arena::Scope life(mem.scratch);
        Paged<T> temp(mem.scratch,table.size.n,bytes);paint(temp);
        vector<T> page(min<L>(row_block,table.size.n));
        for(L i=0;i<table.size.n;i+=row_block){
            L n=min<L>(row_block,table.size.n-i);
            for(L j=0;j<n;++j)page[j]=temp[i+j];
            table.store(page.data(),i,n);
        }
    }
}
inline void assemble(Memory& mem,Plane<Evidence>& table,const Votes& v,Audit& stats,L bytes){
    const Shape g=table.size;Arena::Scope lease(mem.scratch);
    deposit(mem,table,bytes,[&](auto& dst){
        for(L i=0;i<v.n;++i){
            require(v.row[i]>=0&&v.row[i]<g.h&&v.col[i]>=0&&v.col[i]<g.w,"center outside chart");
            dst[v.row[i]*g.w+v.col[i]].add(v.a[i],v.b[i]);
            stats.voters+=v.a[i]!=0.||v.b[i]!=0.;
        }
    });
    vector<Evidence> buf(min<L>(row_block,g.n));cut::Gains sums;sums.start(mem.scratch,g.n);
    for(L i=0;i<g.n;i+=row_block){
        const L n=min<L>(row_block,g.n-i);table.fetch(buf.data(),i,n);
        for(L j=0;j<n;++j){D q=buf[j].sum();sums.push(q);stats.positive|=q>0.;}
    }
    stats.sum=sums.done();
}
inline void paint(Memory& mem,Plane<B>& points,const Field& f,const extent::Grid& g,L bytes){
    deposit(mem,points,bytes,[&](auto& dst){
        Window w(f);CellCursor cell(f);
        for(L i=0;i<f.n;i+=row_block){
            L n=min(row_block,f.n-i);w.load(i,n,xy);
            for(L j=0;j<n;++j){
                auto [x,y]=w.position(j,cell.at(i+j));
                dst[g.pixel(y,g.rows)*g.cols+g.pixel(x,g.cols)]=1;
            }
        }
    });
}
inline I fixed(D x,I unit){
    D a=std::nearbyint(x*unit);
    require(std::isfinite(a)&&a>=INT32_MIN&&a<=INT32_MAX,"nuclear evidence out of range");return I(a);
}
inline void pool(Memory& mem,const Plane<Evidence>& src,const Plane<B>& points,Plane<Unary>& fine,
                 Plane<Evidence>& sums,Plane<Unary>& coarse,const Law& law,Audit& report){
    const auto g=src.size,t=coarse.size;vector<L> count(mem.team.size());
    mem.team.each(t.h,[&](L start,L end,int worker){
        const I cap=I(min<L>(row_block/2,t.w));L seen=0;
        vector<Unary> costs(cap),row(cap*2);
        vector<Evidence> combined(cap),votes(cap*2);
        Plane<B>::View scan(points);
        for(I j=I(start);j<end;++j)for(I i=0;i<t.w;){
            I n=min(cap,t.w-i),len=min(2*n,g.w-2*i);
            std::fill_n(combined.data(),n,Evidence{});std::fill_n(costs.data(),n,Unary{});
            scan.cover(j*2-1,i*2-1,4,len+2);
            for(I r=2*j;r<min(g.h,2*j+2);++r){
                L at=L(r)*g.w+2*i;src.fetch(votes.data(),at,len);
                for(I k=0;k<len;++k){
                    I c=2*i+k;D p=votes[k].sum();bool exposed=p!=0.;
                    for(I y=max(0,r-1);y<min(g.h,r+2);++y)
                        for(I x=max(0,c-1);x<min(g.w,c+2);++x)exposed|=scan(y,x)!=0;
                    row[k]={fixed(p,law.unit),exposed};costs[k/2].seen|=exposed;seen+=exposed;
                }
                fine.store(row.data(),at,len);
                for(I k=0;k<n;++k){
                    Evidence p=votes[2*k];if(2*k+1<len){auto q=votes[2*k+1];p.add(q.a,q.b);}
                    combined[k].add(p.a,p.b);
                }
            }
            for(I k=0;k<n;++k)costs[k].value=fixed(combined[k].sum(),law.unit);
            sums.store(combined.data(),L(j)*t.w+i,n);coarse.store(costs.data(),L(j)*t.w+i,n);i+=n;
        }
        count[worker]=seen;
    });
    for(L n:count)report.seen+=n;
}
// Component IDs and boundary lengths come from the same scan as the
// density cut. Add signed floating weights only *after* canonical labels
// are known, in the same order as the two original indexed reductions.
struct Region {Evidence total;D rim;B take;};
struct Select {
    Memory& mem;
    const Plane<Evidence>& sums;
    Plane<B>& good;
    Plane<I> labels;
    Audit& audit;
    const Law& law;
    L bytes,next=0;
    vector<Evidence> votes;
    std::unique_ptr<Paged<Region>> records;
    Select(Memory& m,const Plane<Evidence>& src,Plane<B>& out,Audit& a,const Law& l,L cap):
        mem(m),sums(src),good(out),labels(m,src.size),audit(a),law(l),bytes(cap){}
    void begin(L n,Shape){
        records=std::make_unique<Paged<Region>>(mem.scratch,n,bytes);audit.regions=n-1;
    }
    void add(const cut::Feature& p){(*records)[next++].rim=p[2];}
    void write(const I* id,L offset,L n){
        labels.store(id,offset,n);votes.resize(n);sums.fetch(votes.data(),offset,n);
        for(L j=0;j<n;++j)if(id[j])(*records)[id[j]].total.add(votes[j].a,votes[j].b);
    }
    void finish(){
        require(next==audit.regions+1,"wrong number of pooled regions");
        cut::Gains scores;scores.start(mem.scratch,next);
        for(L i=1;i<next;++i){
            auto& r=(*records)[i];
            D gain=2.*min(r.total.a,r.total.b)-law.perimeter*r.rim-law.need;
            r.take=B(gain>0.);if(r.take){scores.push(gain);++audit.kept;}
        }
        audit.gain=scores.done();if(!(audit.gain>0.))return;
        const L n=labels.size.n;vector<I> id(min(row_block,n));vector<B> accepted(id.size());
        for(L j=0;j<n;j+=row_block){
            L k=min(row_block,n-j);labels.fetch(id.data(),j,k);
            for(L i=0;i<k;++i)accepted[i]=(*records)[id[i]].take;
            good.store(accepted.data(),j,k);
        }
    }
};
inline void segment(Memory& mem,Plane<B>& mask,const Field& f,const extent::Grid& grid,const Votes& v,
                    const Law& law,Audit& a,const Budget& cap){
    const Shape g=mask.size,c=g.coarser();
    Arena::Scope work(mem.scratch);
    Plane<Unary> fine(mem,g);
    Plane<B> good(mem,c);
    {
        Arena::Scope coarse_life(mem.scratch);
        Plane<Evidence> sums(mem,c);Plane<Unary> cost(mem,c);
        {
            Arena::Scope layer(mem.scratch);
            Plane<Evidence> image(mem,g);assemble(mem,image,v,a,cap.painting);
            if(a.voters<law.least||!a.positive)return;
            Plane<B> spots(mem,g);paint(mem,spots,f,grid,cap.painting);
            pool(mem,image,spots,fine,sums,cost,law,a);
        }
        Plane<B> seed(mem,c);vector<cut::Progress> steps;
        cut::solve<false>(mem,cut::Surface<Unary>(cost),law.edge,seed,steps);
        Select chosen(mem,sums,good,a,law,cap.components);
        cut::Components(seed,mem).run(true,chosen);
        if(!(a.gain>0.))return;
    }
    cut::refine(fine,good,fine,mem.team,[](Unary p){return p;},law.pin);
    vector<cut::Progress> steps;
    cut::solve<false>(mem,cut::Surface<Unary>(fine),law.edge,mask,steps);
}
inline Cover tissue(const Field& f,const extent::Grid& g,const Votes& v,const Law& prices,
                    Arena& scratch,Team& team,File output,atlas::Budget shared,Audit& a,Budget b={}){
    require(g.rows>0&&g.cols>0&&g.rows<INT32_MAX&&g.cols<INT32_MAX&&g.block==2&&g.units>0&&
            g.pitch>0.&&v.n>=0&&prices.least>0,"invalid nuclear chart");
    Shape chart(I(g.rows),I(g.cols));Arena::Scope lease(scratch);
    Memory mem(scratch,team,b.mem);Plane<B> mask(mem,chart);
    segment(mem,mask,f,g,v,prices,a,b);
    auto dst=std::make_shared<atlas::Mask>(output,shared,chart.h,chart.w,1);
    if(a.gain>0.)dst->pack([&](B* out,L lo,L n){
        mask.fetch(out,lo,n);for(L i=0;i<n;++i)out[i]=out[i]<cut::off;
    });
    a.spill=mem.stats.spilled;a.peak=mem.stats.peak;return dst;
}
} // namespace septum_stream::vouch
