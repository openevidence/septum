#pragma once
#include "stream_components.hpp"

namespace septum_stream::cut {
using Rate=array<D,2>;
struct Rules {
    vector<Rate> rates;
    D perimeter,need;
    I unit,edge,pin;
};
struct Audit {
    L up=0,dn=0,split=0,seen=0,largest=0;
    L count()const noexcept{return up+dn+split;}
    void read(B z){
        if(z==empty)return;
        ++seen;L u=z%5,d=z/5%5,m=z/25;
        up+=u;dn+=d;split+=m;largest=max(largest,u+d+m);
    }
    void add(const Audit& q){
        up+=q.up;dn+=q.dn;split+=q.split;seen+=q.seen;largest=max(largest,q.largest);
    }
};
inline Audit read(const Plane<B>& image,Team& team){
    vector<Audit> rows(team.size());
    team.each(image.size.n,[&](L a,L b,int j){
        vector<B> v(image.direct?0:min(row_block,b-a));Audit item;
        for(L i=a;i<b;i+=row_block){
            const L n=min(row_block,b-i);
            const B* p=image.direct?image.direct+i:v.data();if(!image.direct)image.fetch(v.data(),i,n);
            for(L k=0;k<n;++k)item.read(p[k]);
        }
        rows[j]=item;
    });
    Audit result;for(const auto& x:rows)result.add(x);
    require(result.largest<=4,"invalid pooled vote count");return result;
}

// Same feasible circulation as the dense rate bound. Missing sites have
// neither incoming nor outgoing capacity. Use a horizontal carry and one
// (possibly external) row of downward carries per rate.
inline vector<D> bounds(Memory& m,const Plane<B>& map,const Rules& r,const Audit& a){
    const L n=map.size.n,w=map.size.w,steps=L(r.rates.size());
    vector<D> answer(steps,std::numeric_limits<D>::infinity());
    D peak=0.;for(auto rate:r.rates)peak=max({peak,2.*rate[0],-rate[1]});
    const L limit=INT32_MAX;
    if(peak>=limit||r.perimeter>=limit||r.need>=limit)return answer;
    const L u=max<L>(1,L(std::ceil(peak))),price=L(std::ceil(r.perimeter));
    const L top=u*max<L>(1,a.largest)+2*price;
    if(top>=limit||n*a.largest>=(L(1)<<53)||a.largest*u>(limit-4*r.edge-1)/r.unit)return answer;
    const I scale=I(std::bit_floor(U(limit/top)));
    const I cost=I(std::floor(r.perimeter*scale));
    auto bits=[](L x){return I(std::bit_width(uint64_t(x)));};
    const D err=std::ldexp(std::numeric_limits<D>::epsilon(),bits(n)+bits(top+L(std::ceil(r.need)))+bits(n+8));
    const bool up=a.up<=a.dn;
    const L block=min(w,max<L>(row_block,m.limit.cache/max<L>(1,m.team.size())/4));
    Arena::Scope life(m.scratch);Column down;
    if(block<w)down.create(m.scratch,steps*w,4);
    m.team.each(steps,[&](L lo,L hi,int){
        vector<I> south(block);
        vector<B> line(map.direct?0:block+1),next(map.direct?0:block);
        for(L j=lo;j<hi;++j){
            const I A=I(std::ceil(2.*r.rates[j][0]*scale)),H=I(std::ceil(r.rates[j][1]*scale));
            array<I,256> values{};
            for(I t=0;t<=a.largest;++t)for(I q=0;q+t<=a.largest;++q)for(I k=0;t+q+k<=a.largest;++k)
                values[t+q*5+k*25]=A*(up?t:q)+H*k;
            L sum=0;
            for(L base=0;base<n;base+=w){
                I east=0;
                for(L x=0;x<w;x+=block){
                    const L len=min(block,w-x),at=base+x;
                    const B* p=map.direct?map.direct+at:line.data();
                    const B* q=map.direct&&base<n-w?p+w:next.data();
                    if(!map.direct){
                        map.fetch(line.data(),at,len+(x+len<w));
                        if(base<n-w)map.fetch(next.data(),at+w,len);
                    }
                    if(!base)std::fill_n(south.data(),len,0);
                    else if(down)down.read(south.data(),j*w+x,len);
                    for(L k=0;k<len;++k){
                        if(p[k]==empty)continue;
                        I e=values[p[k]]+east+south[k];
                        east=(x+k+1<w&&p[k+1]!=empty)?std::clamp(e,-cost,cost):0;e-=east;
                        I s=(base<n-w&&q[k]!=empty)?std::clamp(e,-cost,cost):0;south[k]=s;
                        sum+=max(0,e-s);
                    }
                    if(down&&base<n-w)down.write(south.data(),j*w+x,len);
                }
            }
            const auto hi_step=[](D z){return std::nextafter(z,std::numeric_limits<D>::infinity());};
            answer[j]=max(0.,hi_step(hi_step(hi_step(D(sum))/scale-r.need)+err));
        }
    });
    return answer;
}

// Ordered positive component gains. The buffer is a storage window; the
// only arithmetic tree is NumPy's contiguous binary64 reduction.
struct Gains {
    Column tape;
    vector<D> page;
    L n=0,used=0,lo=0,hi=0,cursor=0;
    bool ready=false;
    D result=0;
    void start(Arena& scratch,L count){
        tape.create(scratch,count,8);page.resize(min(row_block,count));
    }
    void push(D value){
        if(used==L(page.size())){tape.write(page.data(),n-used,used);used=0;}
        page[used++]=value;++n;
    }
    D next(){
        if(cursor==hi){lo=hi;hi=min(n,lo+L(page.size()));tape.read(page.data(),lo,hi-lo);}
        return page[cursor++-lo];
    }
    D collect(L count){
        if(count>128){
            const L left=count/2/8*8;D a=collect(left);D b=collect(count-left);return a+b;
        }
        L i=0;D total=-0.;
        if(count>=8){
            D v[8];for(L j=0;j<8;++j)v[j]=next();
            for(i=8;i+8<=count;i+=8)for(L j=0;j<8;++j)v[j]+=next();
            total=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
        }
        for(;i<count;++i)total+=next();
        return total;
    }
    D done(){
        if(!ready){
            if(n==used)hi=n;else if(used)tape.write(page.data(),n-used,used);
            result=0.+collect(n);check(cursor==n);ready=true;
        }
        return result;
    }
};

struct Measure {
    Memory& mem;
    const Rules& r;
    const Rate rate;
    const D previous;
    Plane<B>* target;
    L count=0;
    Gains sums;
    std::unique_ptr<Paged<B>> positive;
    vector<B> row;
    Measure(Memory& m,const Rules& law,I k,D best,Plane<B>* save):mem(m),r(law),rate(law.rates[k]),previous(best),target(save){}
    void begin(L n,Shape){
        sums.start(mem.scratch,n);
        if(target)positive=std::make_unique<Paged<B>>(mem.scratch,n,min<L>(mem.limit.cache,mem.limit.space-mem.live));
    }
    void add(const Feature& p){
        const D gain=count?2.*rate[0]*p[0]+rate[1]*p[1]-r.perimeter*p[2]-r.need:-1.;
        if(gain>0.)sums.push(gain);
        if(positive)(*positive)[count]=B(gain>0.);
        ++count;
    }
    void write(const I* labels,L at,L n){
        if(sums.done()<=previous)return;
        row.resize(n);for(L j=0;j<n;++j)row[j]=(*positive)[labels[j]];
        target->store(row.data(),at,n);
    }
    void finish(){sums.done();}
};
struct Outcome {
    Audit chart;
    vector<D> upper,scores;
    vector<vector<Progress>> clocks;
    D value=0,elapsed=0;
    I winner=-1;L accepted=0;
};
struct Envelope {
    Audit chart;
    vector<D> upper;
    D peak()const{return upper.empty()?0.:*std::max_element(upper.begin(),upper.end());}
};
inline Envelope estimate(Memory& mem,const Rules& law,const Plane<B>& plane){
    check(!law.rates.empty()&&law.unit>=1&&law.need>=0.);
    Envelope a;a.chart=read(plane,mem.team);
    if(a.chart.count())a.upper=bounds(mem,plane,law,a.chart);
    return a;
}
inline void compete(Memory& mem,const Rules& law,Outcome& result,const Plane<B>& plane,Plane<B>* selected,
                    const Envelope* proof=nullptr){
    auto now=Time::now();
    const I count=I(law.rates.size());check(count>0&&law.unit>=1&&law.need>=0.);
    result.chart=proof?proof->chart:read(plane,mem.team);
    result.scores.assign(count,-1.);result.clocks.resize(count);
    if(!result.chart.count())return;
    Arena::Scope work(mem.scratch);
    Plane<B> mask(mem,plane.size);
    auto run=[&](I i){
        const auto& rate=law.rates[i];
        Price prices=quantize(rate[0],rate[1],law.unit,law.edge);
        Surface<B> field(plane,&prices);
        auto& clock=result.clocks[i];solve<false>(mem,field,law.edge,mask,clock);
        const auto begin=Time::now();Measure score(mem,law,i,result.value,selected);
        Components(mask,mem).run(selected!=nullptr,score);
        D gain=score.sums.done();result.scores[i]=gain;
        clock.back().post+=cut::elapsed(begin);
        if(gain>result.value||(gain==result.value&&i<result.winner)){
            result.value=gain;result.winner=i;
        }
        return gain;
    };
    if(selected)for(I i=0;i<count;++i)run(i);
    else{
        // A measured value lowers the remaining search space immediately.
        // A tie still belongs to the earliest maximizing rate.
        result.upper=proof?proof->upper:bounds(mem,plane,law,result.chart);
        check(I(result.upper.size())==count);
        vector<I> order(count);for(I i=0;i<count;++i)order[i]=i;
        std::stable_sort(order.begin(),order.end(),[&](I i,I j){return result.upper[i]>result.upper[j];});
        for(I i:order){
            if(result.upper[i]<=0.||result.upper[i]<result.value)break;
            check(run(i)<=result.upper[i]);
        }
    }
    result.elapsed=cut::elapsed(now);
}

// The pooled image is the sum of the votes in a two-by-two square, not
// a vote made with a coarser kernel. Zero and unexposed remain distinct.
inline void pool(const Plane<B>& image,Plane<B>& pooled,Team& team){
    const Shape raw=image.size,grid=pooled.size;
    team.each(grid.h,[&](L a,L b,int){
        const L cap=min<L>(row_block,grid.w);
        vector<B> top(2*cap),bottom(2*cap),out(cap);
        for(L y=a;y<b;++y)for(L x=0;x<grid.w;x+=cap){
            const L n=min<L>(cap,grid.w-x),count=min<L>(2*n,raw.w-2*x);
            const L index=2*y*raw.w+2*x;
            image.fetch(top.data(),index,count);
            if(2*y+1<raw.h)image.fetch(bottom.data(),index+raw.w,count);else std::fill_n(bottom.data(),count,empty);
            for(L i=0;i<n;++i){
                I sum=0;bool known=false;
                for(L j=2*i;j<min(count,2*i+2);++j)for(B z:{top[j],bottom[j]})if(z!=empty){
                    check(z==0||z==1||z==5||z==25);known=true;sum+=z;
                }
                out[i]=known?B(sum):empty;
            }
            pooled.store(out.data(),y*grid.w+x,n);
        }
    });
}
template<class T,class PriceOf>void refine(const Plane<T>& image,const Plane<B>& area,Plane<Unary>& costs,Team& team,PriceOf gain,I pin){
    const Shape g=image.size;
    team.each(g.h,[&](L lo,L hi,int){
        const I cap=I(min<L>(row_block,g.w));
        vector<T> row(cap);vector<Unary> dst(cap);
        Plane<B>::View coarse(area);
        for(I y=I(lo);y<I(hi);++y)for(I x=0;x<g.w;){
            const I n=min(cap,g.w-x);
            const I r=y/2,top=max(0,r-1),bottom=min(r+1,area.size.h-1);
            coarse.cover(top,x/2-1,bottom-top+1,(n+1)/2+2);
            image.fetch(row.data(),y*g.w+x,n);
            for(I k=0;k<n;++k){
                const I c=(x+k)/2,left=max(0,c-1),right=min(c+1,area.size.w-1);
                bool all=true,any=false;
                for(I v=top;v<=bottom;++v)for(I u=left;u<=right;++u){bool take=coarse(v,u);all&=take;any|=take;}
                dst[k]=gain(row[k]);
                if(all||!any)dst[k].value=all?pin:-pin;
            }
            costs.store(dst.data(),y*g.w+x,n);x+=n;
        }
    });
}
inline void outline(const Plane<B>& image,const Plane<B>& area,Plane<Unary>& costs,Team& team,const Price& gain,I pin){
    refine(image,area,costs,team,[&](B v){return Unary{gain[v],v!=empty};},pin);
}
inline void tissue(Memory& mem,const Rules& law,Outcome& state,const Plane<B>& image,Plane<B>& final){
    const Shape g=image.size,coarse=g.coarser();
    Arena::Scope work(mem.scratch);
    Plane<B> chosen(mem,coarse);
    {
        Arena::Scope step(mem.scratch);
        Plane<B> pooled(mem,coarse);pool(image,pooled,mem.team);
        compete(mem,law,state,pooled,&chosen);
    }
    if(state.winner<0){
        vector<B> zero(min<L>(row_block,g.n),0);
        for(L i=0;i<g.n;i+=row_block)final.store(zero.data(),i,min<L>(g.n-i,row_block));
        return;
    }
    auto rate=law.rates[state.winner];auto costs=quantize(rate[0],rate[1],law.unit,law.edge);
    Plane<Unary> fine(mem,g);outline(image,chosen,fine,mem.team,costs,law.pin);
    state.clocks.emplace_back();solve<false>(mem,Surface<Unary>(fine),law.edge,final,state.clocks.back());
    vector<L> counts(mem.team.size());
    mem.team.each(g.n,[&](L a,L b,int k){
        L cap=min(row_block,b-a);vector<B> out(cap),src(cap);L selected=0;
        for(L i=a;i<b;i+=cap){
            L n=min(cap,b-i);final.fetch(out.data(),i,n);image.fetch(src.data(),i,n);
            for(L j=0;j<n;++j){out[j]=B(out[j]<off);if(out[j]&&src[j]&&src[j]!=empty)++selected;}
            final.store(out.data(),i,n);
        }
        counts[k]=selected;
    });
    for(L n:counts)state.accepted+=n;
}
} // namespace septum_stream::cut
