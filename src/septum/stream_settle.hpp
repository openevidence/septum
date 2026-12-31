#pragma once
#include "stream_ascent.hpp"
#include "stream_publish.hpp"
#include "stream_sheet_z.hpp"

namespace septum_stream::settle {
using ascent::Roots;
using ascent::Look;
using ascent::Plan;
struct Budget {
    L summaries=24LL<<20,summits=48LL<<20;
};
struct Law {I far,fine;D minimum;};
// How much of the RNA around a molecule may lie between the cells?  As `_suspected` in solver.py.
inline I suspected(F level,D tall,F share,L grain){return I(std::nearbyint((1.-D(level)/tall)*(1.-D(share))*D(grain)));}
struct Row {L site;I number;};
struct Map {
    Array<Row> values;
    L live=0;
    Map(Arena& temp,const Roots& roots,const Column& alive,L budget):values(temp,alive.n,budget){
        require(roots.peaks.bytes==8&&alive.bytes==1&&alive.n==roots.peaks.n&&alive.n<=INT32_MAX,"invalid peak support");
        const L cap=min(alive.n,row_block);vector<L> address(cap);vector<B> mask(cap);vector<Row> index(cap);
        for(L lo=0;lo<alive.n;lo+=row_block){
            const L n=min(cap,alive.n-lo);roots.peaks.read(address.data(),lo,n);alive.read(mask.data(),lo,n);
            for(L j=0;j<n;++j)index[j]={address[j],mask[j]?I(++live):0};
            values.store(lo,index.data(),n);
        }
    }
};
inline Column retained(const Roots& roots,const Column& alive,Arena& store,Arena& temp,L budget,Team& team){
    Column labels;labels.create(store,roots.hill.n,4);
    Arena::Scope work(temp);Array<B> keep(temp,alive.n,budget);
    vector<B> mask(min(alive.n,row_block));
    for(L lo=0;lo<alive.n;lo+=row_block){L n=min(alive.n-lo,row_block);alive.read(mask.data(),lo,n);keep.store(lo,mask.data(),n);}
    team.each(roots.hill.n,[&](L begin,L end,int){
        vector<I> ans(min(end-begin,row_block));Look<B> lock(keep);
        for(L lo=begin;lo<end;lo+=row_block){
            L n=min(row_block,end-lo);roots.hill.read(ans.data(),lo,n);
            for(L j=0;j<n;++j)if(!lock.read(ans[j]))ans[j]=-1;
            labels.write(ans.data(),lo,n);
        }
    });
    return labels;
}
struct Reliability {
    struct Term {D entries,hits;};
    vector<Term> total;
    vector<D> chance;
    L assigned=0;
    explicit Reliability(I far):total(far+1),chance(far+2){}
    void calibrate(){
        struct Pool {D v,w;I size;};
        vector<Pool> blocks;
        for(auto t:total)if(t.entries>0.){
            blocks.push_back({t.hits/t.entries,t.entries,1});
            while(blocks.size()>=2&&blocks[blocks.size()-2].v<blocks.back().v){
                const auto b=blocks.back();blocks.pop_back();auto& a=blocks.back();
                a.v=(a.v*a.w+b.v*b.w)/(a.w+b.w);a.w+=b.w;a.size+=b.size;
            }
        }
        I held=0;
        for(auto b:blocks)for(I j=0;j<b.size;++j){
            while(total[held].entries<=0.)++held;
            chance[held++]=.5*b.v;
        }
    }
};
struct Decision {
    Column far;
    Reliability fit;
    ascent::Watch watch;
    L live=0;
    explicit Decision(I last):fit(last){}
};
inline void distances(const Field& physical,const Plan& p,const Roots& roots,const Map& index,const Law& law,
                      const Budget& cap,Team& team,Decision& out){
    // This is the stock part size for the binary64 mass reduction. Page
    // transfers below are independent of the logical reduction boundary.
    const L part=L(1)<<18,blocks=(physical.n+part-1)/part;
    const D unit=8./D(law.fine);const L bins=L(law.far)+1;
    using Term=Reliability::Term;
    L step=max<L>(1,min<L>(blocks,cap.summaries/(bins*L(sizeof(Term)))));
    vector<Term> sums(step*bins);vector<L> active(step);
    for(L slot=0;slot<blocks;slot+=step){
        const L m=min(step,blocks-slot);std::fill_n(sums.begin(),m*bins,Term{});
        team.each(m,[&](L a,L b,int){
            Window points(physical);CellCursor cursor(physical);Look<Row> peaks(index.values);
            vector<I> label(row_block);vector<B> hits(row_block);vector<int16_t> bins_out(row_block);
            auto nearest=[&](F v){return p.single?L(F(v+F(.5*p.pitch))/F(p.pitch)):L((D(v)+.5*p.pitch)/p.pitch);};
            beam::Sample sample(p.pitch,p.depth);
            for(L j=a;j<b;++j){
                L lo=(slot+j)*part,stop=min(lo+part,physical.n);Term* table=sums.data()+j*bins;L count=0;
                for(L at=lo;at<stop;at+=row_block){
                    L n=min(row_block,stop-at);points.load(at,n,xy|layer|weights);
                    roots.hill.read(label.data(),at,n);roots.again.read(hits.data(),at,n);
                    for(L k=0;k<n;++k){
                        Row hill=peaks.read(label[k]);
                        if(!hill.number){bins_out[k]=-1;continue;}
                        auto [x,y]=points.position(k,cursor.at(at+k));
                        L level=p.depth>1?sample.height(points.z(k)):0;
                        D dr=D(nearest(y)-(hill.site%p.hw())/p.w)*unit;
                        D dc=D(nearest(x)-hill.site%p.w)*unit;
                        D dl=D(level-hill.site/p.hw())*8.;
                        L bin=L(min(std::sqrt(dr*dr+dc*dc+dl*dl),D(law.far)));
                        bins_out[k]=int16_t(bin);auto& t=table[bin];D w=points.mass(k);
                        t.entries+=w;t.hits+=D(hits[k])*w;++count;
                    }
                    out.far.write(bins_out.data(),at,n);
                }
                active[j]=count;
            }
        });
        for(L j=0;j<m;++j){
            out.fit.assigned+=active[j];
            for(L k=0;k<bins;++k){auto t=sums[j*bins+k];out.fit.total[k].entries+=t.entries;out.fit.total[k].hits+=t.hits;}
        }
    }
    out.fit.calibrate();
}
// `mine` holds for every step of suspicion the chance that a molecule is its cell's, or less than 0 where it is left out.
inline Decision assign(const Field& physical,const Plan& p,const Roots& roots,const Column& alive,L fresh,const Law& law,
                     const vector<D>& tall,const vector<D>& mine,const sheet_z::Spec& sheet,publish::Answers& result,Arena& temp,Team& team,Budget cap={}){
    require(law.far>=0&&law.far<=INT16_MAX&&law.fine>0&&fresh>0&&roots.again.n==physical.n&&mine.size()>1&&L(tall.size())==alive.n&&
            roots.own.n==physical.n&&roots.level.n==physical.n&&roots.hill.n==physical.n,"incomplete posterior law");
    Decision d(law.far);Map labels(temp,roots,alive,cap.summits);d.live=labels.live;
    require(d.live<=INT64_MAX-fresh,"too many cell IDs");d.watch.measure();
    d.far.create(temp,physical.n,2);
    distances(physical,p,roots,labels,law,cap,team,d);d.watch.measure();
    result.insert(team,physical.n,[&](L lo,L hi,int,auto send){
        Look<Row> ranks(labels.values);L m=min(hi-lo,row_block);
        Window win(physical);const bool check_z=sheet.active()&&bool(physical.layers);
        vector<I> hill(m),row(m);vector<F> own(m),level(m);vector<int16_t> bin(m);
        for(L at=lo;at<hi;at+=row_block){
            L n=min(hi-at,row_block);roots.hill.read(hill.data(),at,n);physical.order.read(row.data(),at,n);
            d.far.read(bin.data(),at,n);roots.own.read(own.data(),at,n);roots.level.read(level.data(),at,n);
            if(check_z)win.load(at,n,layer);
            for(L j=0;j<n;++j)if(bin[j]>=0){
                if(check_z&&!sheet.allows(hill[j],win.z(j)))continue;
                L rank=ranks.read(hill[j]).number;
                require(rank>0,"unsupported summit");
                const D q=mine[suspected(level[j],tall[hill[j]],own[j],L(mine.size())-1)];
                if(q<0.)continue;
                D p0=.5*(d.fit.chance[bin[j]]+D(own[j]))*q;
                send(row[j],fresh-1+rank,std::clamp(p0,law.minimum,1.));
            }
        }
    });
    d.watch.measure();return d;
}
} // namespace septum_stream::settle
