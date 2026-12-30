#pragma once
#include "stream_crown.hpp"
#include "stream_room.hpp"
#include "stream_publish.hpp"

namespace septum_stream::claim {
using crown::given;
using crown::visible;
using crown::top;
using near::Reply;
using ascent::Look;
using Wide=__uint128_t;
struct Budget {
    L labels=48LL<<20,peaks=32LL<<20,histogram=28LL<<20;
    near::Budget index;
    room::Budget raster;
};
struct Scale {
    D step,depth;L last;bool single;
    D radius(F squared)const noexcept{
        F r=std::sqrt(squared);
        return min(single?D(r/F(step)):D(r)/step,D(last));
    }
    F distance(F squared)const noexcept{return F(radius(squared));}
    L bin(F squared)const noexcept{return L(distance(squared));}
};
struct Data {
    const Field& f;
    const ascent::Roots& paths;
    const Column& home;
    const crown::Evidence& evidence;
    const Scale scale;
};
struct Report {
    L lookups=0,valid=0,exterior=0,requests=0,levels=0,fallback=0,largest=0,raw=0,written=0;
    near::Numbers tree;
};
struct Distance {
    Column values;
    vector<D> places;
    Report report;
};
struct NewCells {
    const L* peaks=nullptr;
    const D* confidence=nullptr;
    L n=0;
};

// The candidate support is a property of the active nucleus. Activity of
// the original molecule's hill is a separate question, used for eligibility.
template<int Dim,class Initial>
Distance query(const Data& d,const Column& seed,const atlas::Layers& layers,Initial initial,bool area,
               Team& team,const vector<int>& files,Arena& store,Arena& temp,const Budget& cap){
    Arena::Scope scope(temp);
    const auto& scale=d.scale;
    near::Atlas<Dim> field(d.f,seed,scale.depth,temp,files,team,cap.index);
    Distance out;out.values.create(store,d.f.n,sizeof(Reply));out.report.tree=field.work;
    vector<std::array<L,3>> samples(team.size());
    vector<vector<B>> live(team.size());
    field.assign(team,[&](int w,L i,L n,B* flags){
        auto& v=live[w];v.resize(n);d.evidence.members.read(v.data(),i,n);
        for(L j=0;j<n;++j)flags[j]=v[j]&visible;
    },[&](int w,L i,L n,const Reply* r){
        auto& a=samples[w];auto& v=live[w];
        for(L j=0;j<n;++j)if(v[j]&visible){
            ++a[0];if(r[j].id>=0){++a[1];a[2]+=!(v[j]&given);}
        }
        out.values.write(r,i,n);
    });
    for(auto& a:samples){out.report.lookups+=a[0];out.report.valid+=a[1];out.report.exterior+=a[2];}
    if(area&&out.report.exterior){
        auto record=[&](const room::Measure& count,const room::Lattice&,D,bool){
            out.report.requests+=count.asked;++out.report.levels;
        };
        out.places=room::sample(field,layers,scale.step,scale.last,initial,team,temp,cap.raster,record);
    }
    return out;
}
template<class Spacing>Distance distances(const Data& d,const Column& seed,const atlas::Layers& layers,Spacing initial,
                                          bool area,Team& team,const vector<int>& files,Arena& store,Arena& temp,
                                          Budget cap={}){
    require(d.scale.step>0.&&d.scale.depth>=0.&&d.scale.last>0&&d.scale.last<=INT16_MAX&&
            d.evidence.members.n==d.f.n&&d.evidence.labelled>0,"invalid physical competition");
    if(d.scale.depth>0.)return query<3>(d,seed,layers,initial,area,team,files,store,temp,cap);
    return query<2>(d,seed,layers,initial,area,team,files,store,temp,cap);
}

// Each unrounded product is an integer times a fixed power of two.
// The original array dot or sum is needed only when the significand of
// some partial sum might not fit, irrespective of accumulation order.
struct Moment {
    Wide total=0;
    Q bits=0;
    L seen=0;
    void add(Q units)noexcept{total+=units;bits|=units;++seen;}
    void merge(const Moment& x)noexcept{total+=x.total;bits|=x.bits;seen+=x.seen;}
    bool exact()const noexcept{return !bits||(total>>std::countr_zero(bits))<=(Wide(1)<<53);}
};
enum Measure : int {nuclear=0,own=1,beside=2,overlap=3,alive=4,squared=5};
using Moments=std::array<Moment,6>;
using Amounts=std::array<D,6>;
struct Class {
    bool here,inside,on_home,known;
    void add(Moments& v,Q mass,Q share)const noexcept{
        if(!here)return;
        v[alive].add(mass);v[squared].add(mass*mass);
        if(inside){v[nuclear].add(mass);v[own].add(on_home?mass*share:0);}
        else if(known){v[beside].add(mass);v[overlap].add(mass*share);}
    }
    bool contains(int k)const noexcept{return here&&(k<2?inside:k<4?known&&!inside:true);}
};
struct Histogram {
    D count=0.,same=0.,hits=0.,fooled=0.,other=0.,known=0.,total=0.;
    void merge(const Histogram& v)noexcept{
        count+=v.count;same+=v.same;hits+=v.hits;fooled+=v.fooled;
        other+=v.other;known+=v.known;total+=v.total;
    }
};
struct Survey {
    Amounts amounts{};
    vector<Histogram> bins;
    Report report;
};
// A group of held labels and a set of selected unseeded hills are
// independent notions. Mark both once, in increasing summit order.
struct Census {
    Array<I> home;
    Array<B> flags;
    Census(const Data& d,const NewCells& picked,Arena& temp,const Budget& b):
        home(temp,d.home.n,b.labels),flags(temp,d.evidence.summary.n,b.peaks){
        vector<I> owners(min(home.n,row_block));
        for(L j=0;j<home.n;j+=row_block){L k=min(home.n-j,row_block);d.home.read(owners.data(),j,k);home.store(j,owners.data(),k);}
        vector<crown::Summary> rows(min(flags.n,row_block));vector<B> state(rows.size());L at=0;
        for(L j=0;j<flags.n;j+=row_block){
            L k=min(flags.n-j,row_block);d.evidence.summary.read(rows.data(),j,k);
            for(L i=0;i<k;++i){
                bool keep=at<picked.n&&picked.peaks[at]==j+i;
                state[i]=B((rows[i].known>0)|(int(keep)<<1));at+=keep;
            }
            flags.store(j,state.data(),k);
        }
        require(at==picked.n,"unsorted recovered hills");
    }
};
struct Reader {
    const Data& d;
    const Column& replies;
    Look<I> homes;
    Look<B> flags;
    Window w;
    vector<I> hill;
    vector<Reply> reply;
    vector<F> share;
    vector<B> mask;
    Reader(const Census& c,const Data& field,const Column& labels):d(field),replies(labels),homes(c.home),flags(c.flags),
        w(d.f),hill(min(d.f.n,row_block)),reply(hill.size()),share(hill.size()),mask(hill.size()){}
    void read(L at,L n){
        w.load(at,n,weights);d.paths.hill.read(hill.data(),at,n);d.paths.own.read(share.data(),at,n);
        d.evidence.members.read(mask.data(),at,n);replies.read(reply.data(),at,n);
    }
    template<class Fn>void visit(L lo,L n,Fn send){
        for(L i=lo;i<lo+n;i+=row_block){
            L k=min(row_block,lo+n-i);read(i,k);
            for(L j=0;j<k;++j){
                const auto r=reply[j];if(!(mask[j]&visible)||r.id<0)continue;
                const auto attr=flags.read(hill[j]);
                Class c{true,(mask[j]&given)!=0,hill[j]==homes.read(r.id),(attr&1)!=0};
                send(j,c,(attr&2)&&!c.inside);
            }
        }
    }
    void count(L lo,L n,Histogram* bins,Moments& totals){
        visit(lo,n,[&](L j,Class c,bool apart){
            const auto& r=reply[j];D weight=w.mass(j);
            c.add(totals,w.units(j),Q(D(share[j])*1048576.));
            if(!c.inside){
                auto& v=bins[d.scale.bin(r.first)];v.total+=weight;
                if(!apart){
                    v.count+=weight;
                    if(c.on_home){v.same+=D(share[j])*weight;v.hits+=weight;}
                    else{v.other+=D(share[j])*weight;if(c.known)v.known+=weight;}
                }
            }
            if(!apart&&r.other>=0&&hill[j]==homes.read(r.other))bins[L(d.scale.radius(r.second))].fooled+=weight;
        });
    }
    void extract(int k,L expected,D* a,D* b){
        L at=0;
        visit(0,d.f.n,[&](L j,Class c,bool){
            if(!c.contains(k))return;
            require(at<expected,"too many mass terms");
            a[at]=k==own?(c.on_home?D(share[j]):0.):k==overlap?D(share[j]):w.mass(j);
            if(b)b[at]=w.mass(j);
            ++at;
        });
        require(at==expected,"missing mass terms");
    }
};
// Block boundaries here are the original array formula's boundaries,
// independent of the I/O page size and of physical worker assignment.
template<class Dot>Survey measure(const Data& d,const Distance& pairs,NewCells chosen,Dot dot,
                                   Team& team,Arena& temp,Budget b={}){
    Arena::Scope scratch(temp);Census rows(d,chosen,temp,b);
    const L n=d.f.n,part=L(1)<<18,blocks=near::div_up(n,part),length=d.scale.last+1;
    const L step=min(blocks,max<L>(1,b.histogram/(length*L(sizeof(Histogram)))));
    Survey s;s.bins.resize(length);Moments combined{};
    vector<Histogram> data(length*step);vector<Moments> local(step);
    for(L j=0;j<blocks;j+=step){
        L k=min(step,blocks-j);
        std::fill_n(data.begin(),k*length,Histogram{});std::fill_n(local.begin(),k,Moments{});
        team.each(k,[&](L left,L right,int){
            Reader source(rows,d,pairs.values);
            for(L i=left;i<right;++i){L lo=(j+i)*part;source.count(lo,min(n-lo,part),data.data()+i*length,local[i]);}
        });
        for(L i=0;i<k;++i){
            for(L t=0;t<length;++t)s.bins[t].merge(data[i*length+t]);
            for(int t=0;t<6;++t)combined[t].merge(local[i][t]);
        }
    }
    s.report.raw=combined[alive].seen;require(s.report.raw==pairs.report.valid,"missing viable observations");
    D weight=d.f.weight?Mass::scale:1.;
    for(int k=0;k<6;++k){
        const auto& u=combined[k];
        if(u.exact()){
            D unit=k==own||k==overlap?1048576.*weight:k==squared?weight*weight:weight;
            s.amounts[k]=D(u.total)/unit;
        }else{
            ++s.report.fallback;s.report.largest=max(s.report.largest,u.seen);
            s.amounts[k]=dot(k,u.seen,[&](D* a,D* b){Reader source(rows,d,pairs.values);source.extract(k,u.seen,a,b);});
        }
    }
    return s;
}
// Recovered hills receive fresh IDs in the original sorted order.
// Only members of their physical crowns become supporting points.
struct Seats {
    Array<I> seat;
    Seats(const Data& d,NewCells add,Arena& temp,L bytes):seat(temp,add.n?d.paths.peaks.n:0,bytes){
        require(d.f.nuclei+add.n<=INT32_MAX&&add.n>=0,"too many recovered cells");
        L next=0;vector<I> part(min(seat.n,row_block));
        for(L i=0;i<seat.n;i+=row_block){
            L k=min(seat.n-i,row_block);
            for(L j=0;j<k;++j)part[j]=(next<add.n&&i+j==add.peaks[next])?I(d.f.nuclei+next++):-1;
            seat.store(i,part.data(),k);
        }
        require(next==add.n,"unordered recovered cells");
    }
    Column expand(const Data& d,L extra,Arena& store,Team& team)const{
        if(!extra)return d.evidence.seed;
        Column result;result.create(store,d.f.n,width_for(d.f.nuclei+extra+1));
        team.each(d.f.n,[&](L lo,L hi,int){
            Look<I> lookup(seat);near::Codes original(d.evidence.seed);const L block=min(hi-lo,row_block);
            vector<I> hill(block);vector<B> mask(block),labels(block*result.bytes);
            for(L i=lo;i<hi;i+=block){
                L k=min(hi-i,block);original.read(i,k);d.evidence.members.read(mask.data(),i,k);d.paths.hill.read(hill.data(),i,k);
                for(L j=0;j<k;++j){
                    I id=original[j];
                    if((mask[j]&(given|top))==top)id=lookup.read(hill[j]);
                    save_code(labels.data()+j*result.bytes,result.bytes,id+1);
                }
                result.write(labels.data(),i,k);
            }
        });
        return result;
    }
};
inline D chance(D a,D b)noexcept{
    D both=1.-a*b;
    return both>0.?a*(1.-b)/max(both,1e-300):.5;
}
inline Report assign(const Data& d,const Distance& original,NewCells add,L fresh,const D* told,D reach,
                     publish::Answers& result,Team& team,const vector<int>& files,Arena& store,Arena& temp,
                     Budget b={}){
    require(reach>=0.&&fresh>0&&fresh<=INT64_MAX-add.n,"invalid recovered assignment");
    Arena::Scope work(temp);Seats row(d,add,temp,b.peaks);
    Distance renewed;const auto& f=d.f;const L n=f.n;
    if(add.n){
        Column seed=row.expand(d,add.n,store,team);
        renewed=distances(d,seed,{},[](D){return 0.;},false,team,files,store,temp,b);
    }
    const auto& measure=add.n?renewed:original;
    Array<L> names(temp,f.nuclei,b.labels);vector<L> ids(min(f.nuclei,row_block));
    for(L i=0;i<f.nuclei;i+=row_block){L k=min(f.nuclei-i,row_block);f.names.read(ids.data(),i,k);names.store(i,ids.data(),k);}
    D threshold=d.scale.single?D(F(reach)):reach;
    vector<L> count(team.size());
    result.insert(team,n,[&](L lo,L hi,int worker,auto send){
        Look<I> seats(row.seat);Look<L> label(names);
        L size=min(hi-lo,row_block),used=0;
        vector<I> hill(add.n?size:0),order(size);vector<B> flags(size);vector<Reply> pairs(size);
        for(L i=lo;i<hi;i+=size){
            L k=min(hi-i,size);f.order.read(order.data(),i,k);measure.values.read(pairs.data(),i,k);
            d.evidence.members.read(flags.data(),i,k);if(add.n)d.paths.hill.read(hill.data(),i,k);
            for(L j=0;j<k;++j){
                auto r=pairs[j];if(!(flags[j]&visible)||r.id<0)continue;
                bool own=(flags[j]&given)||(add.n&&(flags[j]&top)&&seats.read(hill[j])>=0);
                D posterior=1.;
                if(!own){
                    F far=d.scale.distance(r.first);if(!(D(far)<threshold))continue;
                    D alternate=r.other>=0?told[d.scale.bin(r.second)]:0.;
                    posterior=chance(told[L(far)],alternate);
                }
                L id=0;
                if(r.id<f.nuclei)id=label.read(r.id);
                else{
                    L u=r.id-f.nuclei;require(u>=0&&u<add.n,"invalid recovered nucleus");
                    id=fresh+u;posterior*=add.confidence[u];
                }
                send(order[j],id,posterior);++used;
            }
        }
        count[worker]=used;
    });
    Report report=measure.report;for(auto v:count)report.written+=v;return report;
}
} // namespace septum_stream::claim
