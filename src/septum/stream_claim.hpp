#pragma once
#include "stream_crown.hpp"
#include "stream_room.hpp"
#include "stream_publish.hpp"
#include "stream_sheet_z.hpp"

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
// Of the molecules inside of the nuclei: how many they are, and how many of them are their own hill's.
enum Measure : int {nuclear=0,own=1};
using Moments=std::array<Moment,2>;
using Amounts=std::array<D,2>;
struct Class {bool inside,on_home,known;};
struct Histogram {
    D count=0.,same=0.,hits=0.,fooled=0.,other=0.,known=0.;
    void merge(const Histogram& v)noexcept{
        count+=v.count;same+=v.same;hits+=v.hits;fooled+=v.fooled;
        other+=v.other;known+=v.known;
    }
};
struct Survey {
    Amounts amounts{};
    vector<Histogram> bins;
    Report report;
};
// The hill of every nucleus, and whether any is given on a hill.
struct Census {
    Array<I> home;
    Array<B> flags;
    Census(const Data& d,Arena& temp,const Budget& b):
        home(temp,d.home.n,b.labels),flags(temp,d.evidence.summary.n,b.peaks){
        vector<I> owners(min(home.n,row_block));
        for(L j=0;j<home.n;j+=row_block){L k=min(home.n-j,row_block);d.home.read(owners.data(),j,k);home.store(j,owners.data(),k);}
        vector<crown::Summary> rows(min(flags.n,row_block));vector<B> state(rows.size());
        for(L j=0;j<flags.n;j+=row_block){
            L k=min(flags.n-j,row_block);d.evidence.summary.read(rows.data(),j,k);
            for(L i=0;i<k;++i)state[i]=rows[i].known>0;
            flags.store(j,state.data(),k);
        }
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
                send(j,Class{(mask[j]&given)!=0,hill[j]==homes.read(r.id),flags.read(hill[j])!=0});
            }
        }
    }
    void count(L lo,L n,Histogram* bins,Moments& totals,L& seen){
        visit(lo,n,[&](L j,Class c){
            const auto& r=reply[j];D weight=w.mass(j);++seen;
            if(c.inside){
                const Q u=w.units(j);totals[nuclear].add(u);
                totals[own].add(c.on_home?u*Q(D(share[j])*1048576.):0);
            }else{
                auto& v=bins[d.scale.bin(r.first)];v.count+=weight;
                if(c.on_home){v.same+=D(share[j])*weight;v.hits+=weight;}
                else{v.other+=D(share[j])*weight;if(c.known)v.known+=weight;}
            }
            if(r.other>=0&&hill[j]==homes.read(r.other))bins[L(d.scale.radius(r.second))].fooled+=weight;
        });
    }
    void extract(int k,L expected,D* a,D* b){
        L at=0;
        visit(0,d.f.n,[&](L j,Class c){
            if(!c.inside)return;
            require(at<expected,"too many mass terms");
            a[at]=k!=own?w.mass(j):c.on_home?D(share[j]):0.;
            if(b)b[at]=w.mass(j);
            ++at;
        });
        require(at==expected,"missing mass terms");
    }
};
// Block boundaries here are the original array formula's boundaries,
// independent of the I/O page size and of physical worker assignment.
template<class Dot>Survey measure(const Data& d,const Distance& pairs,Dot dot,Team& team,Arena& temp,Budget b={}){
    Arena::Scope scratch(temp);Census rows(d,temp,b);
    const L n=d.f.n,part=L(1)<<18,blocks=near::div_up(n,part),length=d.scale.last+1;
    const L step=min(blocks,max<L>(1,b.histogram/(length*L(sizeof(Histogram)))));
    Survey s;s.bins.resize(length);Moments combined{};
    vector<Histogram> data(length*step);vector<Moments> local(step);vector<L> seen(step);
    for(L j=0;j<blocks;j+=step){
        L k=min(step,blocks-j);
        std::fill_n(data.begin(),k*length,Histogram{});std::fill_n(local.begin(),k,Moments{});std::fill_n(seen.begin(),k,0);
        team.each(k,[&](L left,L right,int){
            Reader source(rows,d,pairs.values);
            for(L i=left;i<right;++i){L lo=(j+i)*part;source.count(lo,min(n-lo,part),data.data()+i*length,local[i],seen[i]);}
        });
        for(L i=0;i<k;++i){
            for(L t=0;t<length;++t)s.bins[t].merge(data[i*length+t]);
            for(int t:{nuclear,own})combined[t].merge(local[i][t]);
            s.report.raw+=seen[i];
        }
    }
    require(s.report.raw==pairs.report.valid,"missing viable observations");
    D weight=d.f.weight?Mass::scale:1.;
    for(int k:{nuclear,own}){
        const auto& u=combined[k];
        if(u.exact())s.amounts[k]=D(u.total)/(k==own?1048576.*weight:weight);
        else{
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

inline std::tuple<vector<D>, D, D, I, vector<D>, vector<D>> guided_sheet_stats(
    const Data& d, const Distance& original, NewCells add, I coarse, I far_max,
    Team& team, const vector<int>& files, Arena& store, Arena& temp, Budget b = {}
) {
    const auto& f = d.f; const L n = f.n;
    if (!f.layers || d.scale.depth > 0. || n <= 0) return {{}, 0., 0.5, 0, {}, {}};
    Arena::Scope work(temp);
    Seats row(d, add, temp, b.peaks);
    Distance renewed;
    Column seed_col = d.evidence.seed;
    if (add.n) {
        seed_col = row.expand(d, add.n, store, team);
        renewed = distances(d, seed_col, {}, [](D) { return 0.; }, false, team, files, store, temp, b);
    }
    const auto& measure = add.n ? renewed : original;
    const L n_owners = f.nuclei + add.n;
    if (n_owners <= 0) return {{}, 0., 0.5, 0, {}, {}};

    // Collect nuclear / seed Z per owner `u` (0 .. n_owners - 1)
    Runs<sheet_z::OwnerZ> runs(temp, n, 16LL << 20);
    Window w(f);
    Look<I> seats(row.seat);
    const L block = std::min(n, row_block); const size_t cap = size_t(block);
    vector<B> flags(cap);
    vector<I> hill(add.n ? cap : 0);
    L nuc_cnt = 0;
    for (L i = 0; i < n; i += block) {
        const L k = std::min(block, n - i);
        w.load(i, k, layer | nuclei);
        d.evidence.members.read(flags.data(), i, k);
        if (add.n) d.paths.hill.read(hill.data(), i, k);
        for (L j = 0; j < k; ++j) {
            if (!(flags[size_t(j)] & visible)) continue;
            I u = -1;
            if (flags[size_t(j)] & given) u = w.nucleus(j);
            else if (add.n && (flags[size_t(j)] & top)) u = seats.read(hill[size_t(j)]);
            if (u >= 0 && u < n_owners) { runs.add({u, w.z(j)}); ++nuc_cnt; }
        }
    }
    if (nuc_cnt < 2) return {{}, 0., 0.5, 0, {}, {}};
    runs.finish();

    vector<D> z0(size_t(n_owners), 0.), cur_zs, all_in_z, dz_in;
    vector<B> has_z0(size_t(n_owners), 0);
    I cur_u = -1;
    auto flush_u = [&]() {
        if (cur_u >= 0 && !cur_zs.empty()) {
            const size_t m = cur_zs.size();
            const D med = 0.5 * (cur_zs[(m - 1) / 2] + cur_zs[m / 2]);
            z0[size_t(cur_u)] = med;
            has_z0[size_t(cur_u)] = 1;
            for (D zv : cur_zs) { dz_in.push_back(std::abs(zv - med)); all_in_z.push_back(zv); }
            cur_zs.clear();
        }
    };
    runs.visit([&](const sheet_z::OwnerZ& r) {
        if (r.owner != cur_u) { flush_u(); cur_u = r.owner; }
        cur_zs.push_back(r.z);
    });
    flush_u();
    if (dz_in.empty()) return {{}, 0., 0.5, 0, {}, {}};
    const D global_med = sheet_z::sym_median(all_in_z);
    for (L u = 0; u < n_owners; ++u) if (!has_z0[size_t(u)]) z0[size_t(u)] = global_med;
    const D nyq_z = 1. / D(std::max<L>(f.grid.z.planes - 1, 1));
    const D sig_z = std::max({2. * sheet_z::sym_median(dz_in), nyq_z, 1e-12});

    D u_max = 0.;
    vector<Reply> pairs(cap);
    for (L i = 0; i < n; i += block) {
        const L k = std::min(block, n - i);
        w.load(i, k, layer);
        d.evidence.members.read(flags.data(), i, k);
        measure.values.read(pairs.data(), i, k);
        for (L j = 0; j < k; ++j) {
            const auto r = pairs[size_t(j)];
            if (!(flags[size_t(j)] & visible) || r.id < 0 || r.id >= n_owners) continue;
            u_max = std::max(u_max, std::abs(w.z(j) - z0[size_t(r.id)]) / sig_z);
        }
    }
    const D px_z = std::max(1. / D(coarse), u_max / D(far_max - coarse));
    const I hz = I(std::min<L>(L(u_max / px_z) + L(coarse), L(far_max)));
    const size_t nz = size_t(2 * hz + 1);
    vector<Q> q0(nz, 0), q1(nz, 0);
    vector<B> half_buf(cap);
    for (L i = 0; i < n; i += block) {
        const L k = std::min(block, n - i);
        w.load(i, k, layer | weights);
        d.evidence.members.read(flags.data(), i, k);
        measure.values.read(pairs.data(), i, k);
        f.half.read(half_buf.data(), i, k);
        for (L j = 0; j < k; ++j) {
            const auto r = pairs[size_t(j)];
            if (!(flags[size_t(j)] & visible) || r.id < 0 || r.id >= n_owners) continue;
            const D uz = (w.z(j) - z0[size_t(r.id)]) / sig_z;
            const size_t bz = size_t(std::clamp<L>(L(std::nearbyint(uz / px_z)) + L(hz), 0, 2 * L(hz)));
            const Q u = Q(w.units(j));
            if (half_buf[size_t(j)] == 0) q0[bz] += u;
            else q1[bz] += u;
        }
    }
    const D scale = f.weight ? Mass::scale : 1.;
    vector<D> g0(nz, 0.), g1(nz, 0.);
    for (size_t b_i = 0; b_i < nz; ++b_i) { g0[b_i] = D(q0[b_i]) / scale; g1[b_i] = D(q1[b_i]) / scale; }
    return {std::move(z0), sig_z, px_z, hz, std::move(g0), std::move(g1)};
}

inline Report assign(const Data& d,const Distance& original,NewCells add,L fresh,const D* told,D reach,
                     const sheet_z::Spec& sheet,publish::Answers& result,Team& team,const vector<int>& files,Arena& store,Arena& temp,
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
        Window win(f);const bool check_z=sheet.active()&&bool(f.layers);
        L size=min(hi-lo,row_block),used=0;
        vector<I> hill(add.n?size:0),order(size);vector<B> flags(size);vector<Reply> pairs(size);
        for(L i=lo;i<hi;i+=size){
            L k=min(hi-i,size);f.order.read(order.data(),i,k);measure.values.read(pairs.data(),i,k);
            d.evidence.members.read(flags.data(),i,k);if(add.n)d.paths.hill.read(hill.data(),i,k);
            if(check_z)win.load(i,k,layer);
            for(L j=0;j<k;++j){
                auto r=pairs[j];if(!(flags[j]&visible)||r.id<0)continue;
                bool own=(flags[j]&given)||(add.n&&(flags[j]&top)&&seats.read(hill[j])>=0);
                D posterior=1.;
                if(!own){
                    if(check_z&&!sheet.allows(r.id,win.z(j)))continue;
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
