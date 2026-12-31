#pragma once
#include "stream_incidence.hpp"

namespace septum_stream::crown {
using ascent::Plan;
using ascent::Roots;
using ascent::Look;
struct Budget {
    L peaks=68LL<<20,labels=24LL<<20,bridge=112LL<<20;
};
struct Evidence {
    Column members,summary,bridge,seed;
    L labelled=0,empty=0,anchored=0,terms=0;
};
enum Bit : B {visible=1,given=2,top=4,owned=8};
struct Summary {
    D mass,high;
    I known,count;
    B alive;
};
struct Peak:Summary {L key;};
struct Moment {D mass,x,y,z,xy,zz;};
struct Center {D x,y,z,rms;};
struct Measure {
    const Field& f;
    const Plan& plan;
    const Roots& roots;
    const Column& home;
    const Column& live;
    const D width,radius2;
    const L m,n;
    Arena& store;
    Arena& temp;
    const Budget cap;
    Evidence out;
    Column active;
    Measure(const Field& field,const Plan& p,const Roots& r,const Column& at,const Column& alive,
            D s,D square,Arena& staging,Arena& scratch,Budget b):f(field),plan(p),roots(r),home(at),live(alive),
        width(s),radius2(square),m(r.peaks.n),n(f.n),store(staging),temp(scratch),cap(b){
        require(home.bytes==4&&home.n==f.nuclei&&m>0&&r.level.n==f.n&&p.rims&&live.n==m&&live.bytes==1&&
                f.nuclei>0&&f.moments.n==f.nuclei&&width>0.&&radius2>=0.,"incomplete crown data");
        out.members.create(store,n,1);out.seed.create(store,n,f.nucleus.bytes);
        out.summary.create(store,m,sizeof(Summary));active.create(temp,f.nuclei,1);
    }
    L nearest(F a)const{
        return plan.single?L(F(a+F(.5*plan.pitch))/F(plan.pitch)):L((D(a)+.5*plan.pitch)/plan.pitch);
    }
    bool close(L key,F x,F y,L z)const{
        // Integer square follows the source array, even on a very long strip.
        const L hw=plan.hw();Q dr=Q(nearest(y)-key%hw/plan.w),dc=Q(nearest(x)-key%plan.w);
        D area=D(std::bit_cast<L>(dr*dr+dc*dc));D dz=D(z-key/hw)*width;
        return area*plan.pitch*plan.pitch+dz*dz<=radius2;
    }
    void labels(Paged<Peak>& hills,Paged<I>& where){
        const L block=min(m,row_block);vector<L> key(block);vector<B> on(block);
        for(L i=0;i<m;i+=block){
            L k=min(m-i,block);roots.peaks.read(key.data(),i,k);live.read(on.data(),i,k);
            for(L j=0;j<k;++j){Peak& u=hills[i+j];u.key=key[j];u.alive=on[j];}
        }
        vector<I> at(min(f.nuclei,row_block));Column::Buffer<B> mask(active);
        for(L i=0;i<f.nuclei;i+=row_block){
            L k=min(f.nuclei-i,row_block);home.read(at.data(),i,k);
            for(L j=0;j<k;++j){
                I h=at[j];require(h>=0&&h<m,"missing nucleus home");Peak& t=hills[h];
                where[i+j]=t.alive?h:~h;mask.append(t.alive);
                if(t.alive){++t.known;++out.labelled;}
            }
        }
        mask.finish(f.nuclei);
        for(L j=0;j<m;++j){
            const auto p=hills[j];
            out.empty+=p.alive&&!p.known;
            out.anchored+=p.known>0;
        }
    }
    // Geometry, active priors and exact row counts precede the radial
    // calculation. No expression is scored until the radial law is known.
    struct OffRec {
        Q key;
        D mass;
        bool operator<(const OffRec& o)const noexcept{return key<o.key;}
    };
    void scan(Paged<Peak>& hills,Paged<I>& where,Team& team){
        Window w(f);CellCursor cursor(f);beam::Sample image(plan.pitch,plan.depth);
        const L block=min(n,row_block);
        vector<I> h(block);vector<F> level(block);vector<B> flags(block),code(block*out.seed.bytes);
        // Exact v0.25.1 counted-nuclei rule: when weighted, drop only off-home
        // (nucleus, hill) pairs whose summed weight is below one typical record (median).
        vector<Q> faint;
        if(f.weight){
            Arena::Scope wscope(temp);
            Runs<D> med_runs(temp,n,16LL<<20);
            Runs<OffRec> off_runs(temp,n,16LL<<20);
            for(L j=0;j<n;j+=block){
                L k=min(block,n-j);w.load(j,k,weights|nuclei);
                roots.hill.read(h.data(),j,k);
                for(L t=0;t<k;++t){
                    D mw=w.mass(t);
                    med_runs.add(mw);
                    I owner=w.nucleus(t),home_id=owner>=0?where[owner]:-1;
                    if(home_id>=0&&h[t]!=home_id){
                        off_runs.add({(Q(U(owner))<<32)|Q(U(h[t])),mw});
                    }
                }
            }
            med_runs.finish();off_runs.finish();
            D typical=domain::median(med_runs);
            Q cur=0;D sum=0.;bool have=false;
            off_runs.visit([&](const OffRec& r){
                if(!have){cur=r.key;sum=r.mass;have=true;}
                else if(r.key==cur){sum+=r.mass;}
                else{if(sum<typical)faint.push_back(cur);cur=r.key;sum=r.mass;}
            });
            if(have&&sum<typical)faint.push_back(cur);
        }
        if(team.size()>1 && n>=65536 && m<=(1LL<<22) && f.nuclei<=(1LL<<23)){
            vector<L> h_key(static_cast<size_t>(m));
            vector<B> h_alive(static_cast<size_t>(m));
            for(L i=0;i<m;++i){const Peak p=hills[i];h_key[size_t(i)]=p.key;h_alive[size_t(i)]=p.alive;}
            vector<I> w_arr(static_cast<size_t>(f.nuclei));
            for(L i=0;i<f.nuclei;++i)w_arr[size_t(i)]=where[i];
            vector<std::atomic<uint64_t>> tot_units(static_cast<size_t>(m));
            vector<std::atomic<I>> tot_own(static_cast<size_t>(m));
            vector<std::atomic<U>> max_lvl(static_cast<size_t>(m));
            const U zero_key=key(F(0.));
            for(L i=0;i<m;++i){
                tot_units[size_t(i)].store(0,std::memory_order_relaxed);
                tot_own[size_t(i)].store(0,std::memory_order_relaxed);
                max_lvl[size_t(i)].store(zero_key,std::memory_order_relaxed);
            }
            team.each(n,[&](L lo,L hi,int){
                Window tw(f);CellCursor tcur(f);beam::Sample timg(plan.pitch,plan.depth);
                const L tb=min(hi-lo,row_block);
                vector<I> th(static_cast<size_t>(tb));vector<F> tlvl(static_cast<size_t>(tb));
                vector<B> tflg(static_cast<size_t>(tb)),tcod(static_cast<size_t>(tb*out.seed.bytes));
                for(L j=lo;j<hi;j+=tb){
                    const L k=min(tb,hi-j);
                    tw.load(j,k,xy|layer|weights|nuclei);
                    roots.hill.read(th.data(),j,k);roots.level.read(tlvl.data(),j,k);
                    for(L t=0;t<k;++t){
                        const I owner=tw.nucleus(t),home_id=owner>=0?w_arr[size_t(owner)]:-1;
                        const bool label=home_id>=0;
                        const I hid=th[size_t(t)];
                        const bool keep=label&&(!f.weight||hid==home_id||faint.empty()||
                            !std::binary_search(faint.begin(),faint.end(),(Q(U(owner))<<32)|Q(U(hid))));
                        save_code(tcod.data()+t*out.seed.bytes,out.seed.bytes,keep?owner+1:0);
                        const B alive=h_alive[size_t(hid)];
                        auto [x,y]=tw.position(t,tcur.at(j+t));
                        const bool at_top=close(h_key[size_t(hid)],x,y,plan.depth>1?timg.height(tw.z(t)):0);
                        const bool own=alive&&(!label||hid==home_id);
                        tflg[size_t(t)]=B(alive|(B(label)<<1)|(B(at_top)<<2)|(B(own)<<3));
                        tot_units[size_t(hid)].fetch_add(uint64_t(tw.units(t)),std::memory_order_relaxed);
                        if(own)tot_own[size_t(hid)].fetch_add(1,std::memory_order_relaxed);
                        const U lk=key(tlvl[size_t(t)]);
                        U cur=max_lvl[size_t(hid)].load(std::memory_order_relaxed);
                        while(lk>cur && !max_lvl[size_t(hid)].compare_exchange_weak(cur,lk,std::memory_order_relaxed)){}
                    }
                    out.members.write(tflg.data(),j,k);out.seed.write(tcod.data(),j,k);
                }
            });
            for(L i=0;i<m;++i){
                auto& v=hills[i];
                const uint64_t u=tot_units[size_t(i)].load(std::memory_order_relaxed);
                v.mass=f.weight?D(u)/Mass::scale:D(u);
                v.count=tot_own[size_t(i)].load(std::memory_order_relaxed);
                const U mk=max_lvl[size_t(i)].load(std::memory_order_relaxed);
                v.high=max(v.high,D(value<F>(mk)));
            }
        } else {
            for(L j=0;j<n;j+=block){
                L k=min(block,n-j);w.load(j,k,xy|layer|weights|nuclei);
                roots.hill.read(h.data(),j,k);roots.level.read(level.data(),j,k);
                for(L t=0;t<k;++t){
                    I owner=w.nucleus(t),home_id=owner>=0?where[owner]:-1;
                    bool label=home_id>=0;
                    bool keep=label&&(!f.weight||h[t]==home_id||faint.empty()||
                        !std::binary_search(faint.begin(),faint.end(),(Q(U(owner))<<32)|Q(U(h[t]))));
                    save_code(code.data()+t*out.seed.bytes,out.seed.bytes,keep?owner+1:0);
                    auto& v=hills[h[t]];D weight=w.mass(t);
                    auto [x,y]=w.position(t,cursor.at(j+t));
                    bool at_top=close(v.key,x,y,plan.depth>1?image.height(w.z(t)):0);
                    const bool own=v.alive&&(!label||h[t]==home_id);
                    flags[t]=B(v.alive|(B(label)<<1)|(B(at_top)<<2)|(B(own)<<3));
                    v.mass+=weight;v.high=max(v.high,D(level[t]));
                    v.count+=own;
                }
                out.members.write(flags.data(),j,k);out.seed.write(code.data(),j,k);
            }
        }
        Column::Buffer<Summary> dest(out.summary);
        for(L i=0;i<m;++i){Summary s=hills[i];out.terms+=s.count;dest.append(s);}
        dest.finish(m);
    }
    void centers(D depth){
        Paged<Moment> moments(temp,f.nuclei,cap.bridge);
        vector<domain::Center> centers(min(f.nuclei,row_block));
        for(L i=0;i<f.nuclei;i+=row_block){
            L k=min(f.nuclei-i,row_block);f.moments.read(centers.data(),i,k);
            for(L j=0;j<k;++j){const auto& a=centers[j];moments[i+j]={a.mass,a.x,a.y,0.,0.,0.};}
        }
        const bool deep=plan.depth>1;
        Window w(f);CellCursor cursor(f);
        for(L i=0;i<n;i+=row_block){
            L k=min(n-i,row_block);w.load(i,k,nuclei|weights|xy|(deep?U(layer):0u));
            for(L j=0;j<k;++j){
                I p=w.nucleus(j);if(p<0)continue;
                auto& m=moments[p];auto [x,y]=w.position(j,cursor.at(i+j));D a=D(x)-m.x,b=D(y)-m.y;
                m.xy+=w.mass(j)*(a*a+b*b);
                if(deep)m.z+=w.mass(j)*D(F(w.z(j)*depth));
            }
        }
        if(deep){
            for(L i=0;i<f.nuclei;++i){auto& m=moments[i];m.z/=m.mass;}
            for(L i=0;i<n;i+=row_block){
                L k=min(n-i,row_block);w.load(i,k,nuclei|weights|layer);
                for(L j=0;j<k;++j){
                    I p=w.nucleus(j);if(p<0)continue;
                    auto& m=moments[p];D dz=D(F(w.z(j)*depth))-m.z;m.zz+=w.mass(j)*(dz*dz);
                }
            }
        }
        out.bridge.create(store,out.labelled,sizeof(Center));
        Column::Buffer<Center> values(out.bridge);vector<B> mask(centers.size());
        for(L i=0;i<f.nuclei;i+=row_block){
            L k=min(f.nuclei-i,row_block);active.read(mask.data(),i,k);
            for(L j=0;j<k;++j)if(mask[j]){
                auto v=moments[i+j];values.append({v.x,v.y,v.z,std::sqrt((v.xy+v.zz)/v.mass)});
            }
        }
        values.finish(out.labelled);
    }
    void populate(Team& team){
        Arena::Scope work(temp);
        Paged<Peak> hills(temp,m,cap.peaks);Paged<I> where(temp,f.nuclei,cap.labels);
        labels(hills,where);
        scan(hills,where,team);
    }
};
inline Evidence inspect(const Field& field,const Plan& p,const Roots& r,const Column& home,const Column& on,
                        D width,D radius2,D depth,Arena& store,Arena& temp,Team& team,Budget cap={}){
    Arena::Scope within(temp);
    Measure h(field,p,r,home,on,width,radius2,store,temp,cap);h.populate(team);h.centers(depth);return h.out;
}
} // namespace septum_stream::crown
