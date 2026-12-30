#pragma once
#include "stream_fit.hpp"
#include "stream_priority.hpp"
#include "stream_contour.hpp"
#include "stream_halves.hpp"

namespace septum_stream::light {
using ascent::Look;
// The comparison of molecular phases changes the *optical* field. Its
// chart and votes share the immutable physical columns with the original;
// neither the physical row mass nor the unshifted partition is replaced.
struct Budget {
    L marker=16LL<<20,basins=96LL<<20,order=32LL<<20,counts=24LL<<20,labels=1LL<<19;
    beam::Budget chart;
    split::Storage rails;
};
struct Report {
    ascent::Watch watch;
    L tops=0,passes=0,up=0,down=0,knots=0,occurrences=0,spills=0,ledger=0;
    D share=.5,ratio=1.;
    bool flipped=false,external=false;
    Column load,center,exponent;
    split::Stats detail;
};
struct Moment {D numerator,denominator;};
struct Projection {L step,rad,tile,pool;};

inline Column contrast(const Field& f,const Column& label,const Column& gene,L hills,Arena& temp,
                       const Budget& b,Column* witness=nullptr){
    require(label.n==f.n&&label.bytes==4&&gene.bytes==8&&hills>0,"invalid tilt columns");
    const L cap=min(row_block,f.n);Column load;load.create(temp,f.n,8);
    Arena::Scope local(temp);
    Array<L> marked(temp,gene.n,b.marker);
    const D multiplier=Mass::scale*Mass::scale;
    vector<L> values(cap);vector<D> raw(cap);
    for(L lo=0;lo<gene.n;lo+=cap){
        L n=min(cap,gene.n-lo);gene.read(raw.data(),lo,n);
        for(L j=0;j<n;++j)values[j]=L(std::nearbyint(raw[j]*multiplier));
        marked.store(lo,values.data(),n);
    }
    Look<L> units(marked);
    vector<I> hill(cap);Window marks(f);
    auto visit=[&](auto fn){
        for(L lo=0;lo<f.n;lo+=cap){
            L n=min(cap,f.n-lo);label.read(hill.data(),lo,n);marks.load(lo,n,genes|weights);fn(lo,n);
        }
    };
    Array<L> middle(temp,hills,b.basins/3);
    {
        Arena::Scope use(temp);Paged<Moment> stats(temp,hills,2*b.basins/3);
        visit([&](L,L n){
            for(L j=0;j<n;++j){
                I k=hill[j];if(k<0)continue;
                require(k<hills,"phase id outside support");
                auto& sum=stats[k];const D w=D(marks.units(j));
                sum.numerator+=D(units.read(marks.gene(j)))*w;sum.denominator+=w;
            }
        });
        for(L lo=0;lo<hills;lo+=cap){
            L n=min(cap,hills-lo);
            for(L j=0;j<n;++j){Moment m=stats[lo+j];values[j]=L(std::nearbyint(m.numerator/max(1.,m.denominator)));}
            middle.store(lo,values.data(),n);if(witness)witness->write(values.data(),lo,n);
        }
    }
    Look<L> center(middle);
    visit([&](L lo,L n){
        for(L j=0;j<n;++j){
            const I k=hill[j];L u=k<0?0:units.read(marks.gene(j))-center.read(k);
            values[j]=f.weight?L(std::nearbyint(D(u)*(D(marks.units(j))/Mass::scale))):u;
        }
        load.write(values.data(),lo,n);
    });
    return load;
}

template<class Ground>void direct(const Field& f,signal::Fit& fit,const Column& labels,L hills,const signal::Law& law,
                                   const Projection& cfg,const Ground& omitted,Arena& store,Arena& temp,Team& team,
                                   const Budget& b,Report& out,bool proof){
    out.share=fit.nu;out.ratio=std::exp(fit.r1-fit.r0);
    if(!(fit.size>0.))return;
    Arena::Scope tmp(temp);
    if(proof)out.center.create(store,hills,8);
    Column ray=contrast(f,labels,fit.lean,hills,temp,b,proof?&out.center:nullptr);
    if(proof){
        out.load.create(store,f.n,8);vector<L> a(min(row_block,f.n));
        for(L i=0;i<f.n;i+=row_block){L n=min(row_block,f.n-i);ray.read(a.data(),i,n);out.load.write(a.data(),i,n);}
    }
    out.watch.measure();
    {
        Arena::Scope release(store);
        beam::Scene src(f,law.depth>1,team,temp,b.chart,ray);
        beam::GridImage image(src,beam::Sample(law.pitch,law.depth));
        const bool sparse=law.depth>1||beam::ceil_div(law.h,cfg.step)*beam::ceil_div(law.w,cfg.step)>4*f.n;
        beam::Stencil script(image,law.h,law.w,law.k,law.kz,cfg.step,cfg.rad,cfg.tile,cfg.pool,sparse,true);
        auto s=beam::Chart(script,store,temp).run(omitted);
        out.up=s.counts[0];out.down=s.counts[1];out.ledger=s.counts[2];
    }
    out.tops=max(out.up,out.down);out.passes=min(out.up,out.down);out.flipped=out.down>out.up;
    if(out.flipped){
        out.ratio=1./out.ratio;out.share=1.-out.share;
        vector<D> data(min(row_block,fit.lean.n));
        for(L j=0;j<fit.lean.n;j+=row_block){
            L n=min(row_block,fit.lean.n-j);fit.lean.read(data.data(),j,n);
            for(L k=0;k<n;++k)data[k]=-data[k];
            fit.lean.write(data.data(),j,n);
        }
    }
    out.watch.measure();
}

struct Run {U scale,count;};
struct Sample {
    D value;U count;
    bool operator<(const Sample& b)const noexcept{return value<b.value;}
};
inline D weight(const Field& original,D likelihood,U counts){
    return original.weight?likelihood*(D(counts)/Mass::scale):likelihood;
}
// Repeated identical loads contribute their multiplicity to the two
// central order statistics, not one vote per distinct load or per gene.
inline Mass measure(const Field& f,const Array<D>& scores,Arena& temp,const Budget& cap,Report& out){
    Arena::Scope use(temp);
    Paged<Run> active(temp,scores.n,cap.counts);
    Runs<Sample> sorted(temp,f.n,cap.order);
    Look<D> get(scores);Window rows(f);D first=0.;
    auto flush=[&](L id,Run x){
        if(x.count)sorted.add({weight(f,get.read(id),x.scale),x.count});
    };
    for(L lo=0;lo<f.n;lo+=row_block){
        const L n=min(f.n-lo,row_block);rows.load(lo,n,genes|weights);
        if(!lo)first=weight(f,get.read(rows.gene(0)),rows.units(0));
        for(L i=0;i<n;++i){
            U m=rows.units(i);I g=rows.gene(i);require(g>=0&&g<scores.n,"incomplete optical multipliers");
            auto& bin=active[g];
            if(bin.scale!=m){flush(g,bin);bin={m,0};}
            ++bin.count;
        }
    }
    for(L j=0;j<scores.n;++j)flush(j,active[j]);
    sorted.finish();out.spills=sorted.runs();out.knots=sorted.count();
    L seen=0;D a=0.,b=0.;Mass m;
    sorted.visit([&](Sample z){
        if(!seen)m.lo=z.value;
        if(seen<=(f.n-1)/2&&seen+z.count>(f.n-1)/2)a=z.value;
        if(seen<=f.n/2&&seen+z.count>f.n/2)b=z.value;
        m.hi=z.value;seen+=z.count;
    });
    require(seen==f.n&&m.lo>0.&&std::isfinite(m.hi),"invalid positive phase load");
    m.middle=.5*(a+b);
    if(!(m.middle>0.)||!std::isfinite(m.middle))m.middle=max(m.hi,1e-300);
    m.cap=m.middle*(Mass::maximum/Mass::scale);
    m.normalized=m.hi>std::numeric_limits<D>::max()/D(f.n)||m.hi>m.cap;
    m.by_place=m.varies(first);
    return m;
}

inline void priority(const Field& original,Field& optical,const Array<D>& scores,Arena& store,Arena& temp,
                     const Budget& cap,Report& out,bool proof){
    Arena::Scope life(temp);
    optical.genes=scores.n;
    optical.mass=measure(original,scores,temp,cap,out);out.watch.measure();
    optical.often.create(store,optical.genes,4);
    optical.weight.create(store,original.n,optical.mass.by_place?4:0);
    optical.raw_weight.create(store,original.n,proof?8:0);
    Numbered rank(optical.genes-1,cap.labels);
    Paged<B> seen(temp,optical.genes,cap.counts);
    Look<D> get(scores);
    auto all=[&](auto send,bool quantize){
        Window src(original);CellCursor cell(original);
        vector<U> units(min(row_block,original.n));vector<D> raw(proof?units.size():0);
        for(L lo=0;lo<original.n;lo+=row_block){
            const L n=min(row_block,original.n-lo);src.load(lo,n,genes|xy|weights);
            for(L j=0;j<n;++j){
                const I g=src.gene(j);auto [a,b]=src.position(j,cell.at(j+lo));
                const D v=weight(original,get.read(g),src.units(j));
                if(quantize){
                    seen[g]=1;
                    if(proof)raw[j]=v;
                    if(optical.weight)units[j]=optical.mass.quantize(v);
                }
                send(Token{g,optical.weight?optical.mass.frequency(v):1.,a,b,I(lo+j)});
            }
            if(quantize){
                if(optical.weight)optical.weight.write(units.data(),lo,n);
                if(proof)optical.raw_weight.write(raw.data(),lo,n);
            }
        }
    };
    all([&](const Token& t){rank.see(t.name,t.x,t.y,t.weight);},true);
    Column::Buffer<I> ids(optical.often);
    rank.complete(temp,original.n,cap.order,[&](auto writer){all(writer,false);},[&](L g,I){ids.append(I(g));});
    // np.bincount sizes up to the largest remaining marker. Missing
    // ordinals sort behind the positive counts, in numerical order.
    for(L j=0;j<optical.genes;++j)if(!seen[j])ids.append(I(j));
    ids.finish(optical.genes);out.external=rank.external;out.occurrences=rank.count;out.spills+=rank.spills;
}

// The likelihood vector is computed by the same vector exponential as
// in the reference. Never rely on libm and the array ufunc agreeing to
// the last bit for a subsequent tie or frequency rank.
template<class Exp>Field relight(const Field& physical,const signal::Fit& fit,Exp exponentiate,Arena& store,Arena& temp,
                                Team& team,const Budget& b,Report& out,bool proof){
    Field optical(physical);
    if(!(fit.size>0.))return optical;
    {
        Arena::Scope local(temp);
        Array<D> scores(temp,fit.lean.n,b.marker);
        vector<D> gains(min(row_block,fit.lean.n));
        if(proof)out.exponent.create(store,fit.lean.n,8);
        for(L i=0;i<fit.lean.n;i+=row_block){
            const L n=min(row_block,fit.lean.n-i);fit.lean.read(gains.data(),i,n);exponentiate(gains.data(),n);
            if(proof)out.exponent.write(gains.data(),i,n);
            scores.store(i,gains.data(),n);
        }
        priority(physical,optical,scores,store,temp,b,out,proof);
    }
    out.watch.measure();
    optical.half=Column{};
    out.detail=split::run(optical,store,temp,team,b.rails);out.watch.measure();
    return optical;
}
} // namespace septum_stream::light
