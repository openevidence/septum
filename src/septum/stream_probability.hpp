#pragma once
#include <mutex>
#include "stream_claim.hpp"

namespace septum_stream::expression {
// Stable transpose in the caller's scratch. Counts give each hill just
// the space it needs. A hill with every row spills exactly like many
// small hills; it never has to fit on one page or in a sort buffer.
struct Budget {
    L rows=96LL<<20,homes=16LL<<20,cursors=20LL<<20,genes=24LL<<20,bits=4LL<<20;
};
struct Totals {
    D* mass;
    D* count;
    D* outside;
    D* sign;
    D* bare;
    D* known;
    bool* inside;
    bool* exterior;
    const L* given;
};

// Binary64 reduction for contiguous data: 8 accumulators on leaves of
// at most 128 values, and split the left child on a multiple of eight.
// The tree, not the page containing a value, fixes the parenthesization.
template<class Read>D sum(L n,Read value){
    auto visit=[&](auto& self,L at,L size)->D{
        if(size>128){
            const L left=size/2/8*8;
            const D a=self(self,at,left),b=self(self,at+left,size-left);
            return a+b;
        }
        D s=-0.;L k=0;
        if(size>=8){
            D v[8];
            for(L j=0;j<8;++j)v[j]=value(at+j);
            for(k=8;k+8<=size;k+=8)for(L j=0;j<8;++j)v[j]+=value(at+k+j);
            s=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
        }
        for(;k<size;++k)s+=value(at+k);
        return s;
    };
    return visit(visit,0,n);
}

// Sparse ordered set. Bit i in level zero records a gene. At higher
// levels it records a nonempty word below. Only touched words need to
// be visited or cleared; the size of a single hill is immaterial.
struct Presence {
    vector<L> levels;
    static constexpr L radix=std::numeric_limits<Q>::digits;
    L layout(L count){
        L n=0;
        do{count=(count+radix-1)/radix;levels.push_back(n);n+=count;}while(count>1);
        return n;
    }
    Paged<Q> words;
    Presence(Arena& a,L count,L bytes):words(a,layout(count),bytes){}
    void add(L k){
        for(L offset:levels){
            Q& word=words[offset+k/radix];
            const Q old=word;
            word|=Q(1)<<(k%radix);
            if(old)break;
            k/=radix;
        }
    }
    template<class Fn>void ordered(bool clear,Fn visit){
        auto scan=[&](auto& self,L level,L i)->void{
            const L k=levels[level]+i;
            Q bits=words[k];
            if(clear)words[k]=0;
            while(bits){
                const L at=i*radix+std::countr_zero(bits);
                if(level)self(self,level-1,at);
                else visit(I(at));
                bits&=bits-1;
            }
        };
        scan(scan,L(levels.size())-1,0);
    }
};

struct Gene {
    D local=0,other=0;
    D all=0,seen=0,expected=0,bare=0,trust=0;
};
struct Pair {I h,g;D all,bare;};
// _unexplained has a 24-bit dyadic grid. Carry the ordinal and the
// integer weight separately so no rounding precedes the source product.
struct Address {U code,ticks;};
struct Weighted:Address {U units;};
constexpr D grid=D(Q(1)<<24);

template<class T>struct Scatter {
    Paged<T> order;
    explicit Scatter(Arena& a,L n,const Budget& b):order(a,n,b.rows,nullptr,false){}
    void put(L i,I gene,bool outside,U ticks,U units){
        T v{};v.code=U(gene)*2+U(outside);v.ticks=ticks;
        if constexpr(std::is_same_v<T,Weighted>)v.units=units;
        order[i]=v;
    }
    template<class Fn>void take(L start,L stop,Fn add){
        for(L j=start;j<stop;++j){
            const T v=order[j];
            D u=D(v.ticks)/grid;
            if constexpr(std::is_same_v<T,Weighted>)u*=D(v.units)/Mass::scale;
            add(I(v.code>>1),bool(v.code&1),u);
        }
    }
};

struct Measures {
    L groups=0,alphabet=0;
    D total=0,known=0;
};
struct Score {
    const claim::Data& d;
    const Column& near;
    const D* told;
    const Totals out;
    Arena& temp;
    Team& team;
    const Budget budget;
    // Place each owned row into the next position of its hill. The
    // source is in the same spatial order as the resident field.
    template<class T>void rows(Scatter<T>& deck,Paged<I>& cursor){
        const auto& f=d.f;
        const L m=d.evidence.summary.n;
        vector<crown::Summary> s(min(m,row_block));
        L start=0;
        for(L i=0;i<m;i+=row_block){
            const L n=min(m-i,row_block);d.evidence.summary.read(s.data(),i,n);
            for(L k=0;k<n;++k){cursor[i+k]=I(start);start+=s[k].count;}
        }
        require(start==deck.order.n,"incomplete gene offsets");
        vector<U> ticks(d.scale.last+2,U(grid));
        for(L i=0;i<=d.scale.last;++i)ticks[i]=U(std::nearbyint((1.-told[i])*grid));
        Arena::Scope scope(temp);
        Paged<I> homes(temp,d.home.n,budget.homes);
        vector<I> h(min(f.n,row_block));
        for(L i=0;i<d.home.n;i+=row_block){
            const L n=min(d.home.n-i,row_block);d.home.read(h.data(),i,n);
            for(L j=0;j<n;++j)homes[i+j]=h[j];
        }
        Window w(f);vector<B> flags(h.size());vector<claim::Reply> pairs(h.size());
        L placed=0;
        for(L i=0;i<f.n;i+=row_block){
            const L n=min(f.n-i,row_block);
            w.load(i,n,genes|weights);d.paths.hill.read(h.data(),i,n);
            d.evidence.members.read(flags.data(),i,n);near.read(pairs.data(),i,n);
            for(L j=0;j<n;++j){
                if(!(flags[j]&crown::owned))continue;
                const I k=h[j];const auto& r=pairs[j];
                const bool mine=r.id>=0&&k==homes[r.id];
                const bool there=(mine?r.other:r.id)>=0;
                const L bin=there?L(d.scale.radius(mine?r.second:r.first)):d.scale.last+1;
                const bool inside=flags[j]&crown::given;
                (inside?out.inside:out.exterior)[k]=true;
                const L at=cursor[k]++;
                require(at>=0&&at<deck.order.n,"gene row outside address space");
                deck.put(at,w.gene(j),!inside,ticks[bin],w.units(j));++placed;
            }
        }
        require(placed==start,"lost hill votes");
    }
    // Sum within a gene in physical order, then within a hill in gene
    // order. Between hills, add to each gene in increasing summit order.
    template<class T>struct StripeRec {
        I hill;
        T val;
    };
    template<class T>Measures transpose_striped(Paged<Gene>& table,Column& compact){
        Arena::Scope scope(temp);
        const auto& f=d.f;
        const L m=d.evidence.summary.n;
        const L g_n=table.n;
        // 1. Read hill counts and partition [0, m) into contiguous hill stripes <= 48 MiB each in RAM!
        vector<I> h_cnt(static_cast<size_t>(m));
        {
            vector<crown::Summary> sb(size_t(min(m,row_block)));
            for(L i=0;i<m;i+=row_block){
                const L k=min(m-i,row_block);d.evidence.summary.read(sb.data(),i,k);
                for(L j=0;j<k;++j)h_cnt[size_t(i+j)]=sb[size_t(j)].count;
            }
        }
        const L max_rows_per_stripe=max<L>(1,(48LL<<20)/L(sizeof(T)));
        vector<L> s_lo,s_hi,s_rows;
        vector<I> hill_stripe(static_cast<size_t>(m));
        {
            L cur_lo=0,cur_rows=0;
            for(L i=0;i<m;++i){
                const L c=h_cnt[size_t(i)];
                if(i>cur_lo && cur_rows+c>max_rows_per_stripe){
                    s_lo.push_back(cur_lo);s_hi.push_back(i);s_rows.push_back(cur_rows);
                    cur_lo=i;cur_rows=0;
                }
                hill_stripe[size_t(i)]=I(s_lo.size());
                cur_rows+=c;
            }
            if(cur_lo<m){s_lo.push_back(cur_lo);s_hi.push_back(m);s_rows.push_back(cur_rows);}
        }
        const L S=L(s_lo.size());
        const int nt=team.size();
        // Prepare ticks & flat homes lookup (4 B * nuclei, tiny!)
        vector<U> ticks(static_cast<size_t>(d.scale.last+2),U(grid));
        for(L i=0;i<=d.scale.last;++i)ticks[size_t(i)]=U(std::nearbyint((1.-told[i])*grid));
        vector<I> homes(static_cast<size_t>(d.home.n));
        for(L i=0;i<d.home.n;i+=row_block){
            const L k=min(d.home.n-i,row_block);d.home.read(homes.data()+i,i,k);
        }
        // 2. Parallel Pass 1: partition owned rows into sequential (stripe, thread) chunks in Arena!
        // Each (stripe, thread) list preserves exact physical order; thread order 0..nt-1 preserves global physical order!
        struct Chunk {L at,n;};
        vector<vector<Chunk>> chunks(static_cast<size_t>(S*nt));
        vector<std::atomic<uint8_t>> has_io(static_cast<size_t>(m));
        for(L i=0;i<m;++i)has_io[size_t(i)].store(0,std::memory_order_relaxed);
        std::mutex arena_gate;
        const L rec_bytes=L(sizeof(StripeRec<T>));
        const L buf_cap=max<L>(256,min<L>(4096,(2LL<<20)/(max<L>(1,S*nt)*rec_bytes)));
        std::atomic<L> total_placed{0};
        team.each(f.n,[&](L lo,L hi,int tid){
            Window tw(f);
            const L tb=min(hi-lo,row_block);
            vector<I> th(static_cast<size_t>(tb));vector<B> tflg(static_cast<size_t>(tb));vector<claim::Reply> tpr(static_cast<size_t>(tb));
            vector<vector<StripeRec<T>>> bufs(static_cast<size_t>(S));
            for(L s=0;s<S;++s)bufs[size_t(s)].reserve(static_cast<size_t>(buf_cap));
            auto flush=[&](L s){
                auto& b=bufs[size_t(s)];
                if(b.empty())return;
                const L cnt=L(b.size()),bytes=cnt*rec_bytes;
                L at=0;
                {std::lock_guard<std::mutex> lk(arena_gate);at=temp.book(bytes);}
                temp.send(b.data(),bytes,at);
                chunks[size_t(s*nt+tid)].push_back({at,cnt});
                b.clear();
            };
            L placed_loc=0;
            for(L i=lo;i<hi;i+=tb){
                const L k=min(tb,hi-i);
                tw.load(i,k,genes|weights);d.paths.hill.read(th.data(),i,k);
                d.evidence.members.read(tflg.data(),i,k);near.read(tpr.data(),i,k);
                for(L j=0;j<k;++j){
                    if(!(tflg[size_t(j)]&crown::owned))continue;
                    const I hid=th[size_t(j)];
                    const auto& r=tpr[size_t(j)];
                    const bool mine=r.id>=0&&hid==homes[size_t(r.id)];
                    const bool there=(mine?r.other:r.id)>=0;
                    const L bin=there?L(d.scale.radius(mine?r.second:r.first)):d.scale.last+1;
                    const bool inside=(tflg[size_t(j)]&crown::given)!=0;
                    has_io[size_t(hid)].fetch_or(uint8_t(inside?1:2),std::memory_order_relaxed);
                    T v{};v.code=U(tw.gene(j))*2+U(!inside);v.ticks=ticks[size_t(bin)];
                    if constexpr(std::is_same_v<T,Weighted>)v.units=tw.units(j);
                    const L s=hill_stripe[size_t(hid)];
                    bufs[size_t(s)].push_back({hid,v});
                    if(L(bufs[size_t(s)].size())==buf_cap)flush(s);
                    ++placed_loc;
                }
            }
            for(L s=0;s<S;++s)flush(s);
            total_placed.fetch_add(placed_loc,std::memory_order_relaxed);
        });
        require(total_placed.load()==d.evidence.terms,"lost hill votes");
        for(L i=0;i<m;++i){
            const uint8_t fl=has_io[size_t(i)].load(std::memory_order_relaxed);
            if(fl&1)out.inside[i]=true;
            if(fl&2)out.exterior[i]=true;
        }
        // 3. Stripe-by-stripe 100% in-RAM scatter + parallel per-hill reduction + exact summit-order gene merge!
        Column::Buffer<Pair> save(compact);
        Measures q;
        vector<Gene> g_tot(static_cast<size_t>(g_n));
        for(L s=0;s<S;++s){
            const L h0=s_lo[size_t(s)],h1=s_hi[size_t(s)],hm=h1-h0,sr=s_rows[size_t(s)];
            if(sr==0)continue;
            vector<L> off(static_cast<size_t>(hm+1),0);
            for(L i=0;i<hm;++i)off[size_t(i+1)]=off[size_t(i)]+h_cnt[size_t(h0+i)];
            require(off[size_t(hm)]==sr,"stripe row mismatch");
            vector<L> cur(off.begin(),off.begin()+ptrdiff_t(hm));
            vector<T> deck(static_cast<size_t>(sr));
            vector<StripeRec<T>> rbuf;
            for(int tid=0;tid<nt;++tid){
                for(const auto& ch:chunks[size_t(s*nt+tid)]){
                    rbuf.resize(static_cast<size_t>(ch.n));
                    temp.fetch(rbuf.data(),ch.n*rec_bytes,ch.at);
                    for(L j=0;j<ch.n;++j){
                        const L lh=L(rbuf[size_t(j)].hill)-h0;
                        deck[size_t(cur[size_t(lh)]++)]=rbuf[size_t(j)].val;
                    }
                }
            }
            // Reduce hills [h0, h1) IN PARALLEL into per-thread Pair vectors (exact per-hill gene sort & exact order!)
            vector<vector<Pair>> t_pairs(static_cast<size_t>(nt));
            team.each(hm,[&](L lo,L hi,int tid){
                auto& tp=t_pairs[size_t(tid)];
                vector<D> loc_all(static_cast<size_t>(g_n),0.),loc_oth(static_cast<size_t>(g_n),0.);
                vector<I> touched;touched.reserve(256);
                vector<B> seen_g(static_cast<size_t>(g_n),0);
                for(L lh=lo;lh<hi;++lh){
                    const L a=off[size_t(lh)],b=off[size_t(lh+1)];
                    if(a==b)continue;
                    D mass=0.,count=0.,bare=0.;
                    touched.clear();
                    for(L j=a;j<b;++j){
                        const T v=deck[size_t(j)];
                        const I g=I(v.code>>1);
                        const bool outside=bool(v.code&1);
                        D u=D(v.ticks)/grid;
                        if constexpr(std::is_same_v<T,Weighted>)u*=D(v.units)/Mass::scale;
                        if(!seen_g[size_t(g)]){seen_g[size_t(g)]=1;touched.push_back(g);}
                        loc_all[size_t(g)]+=u;
                        if(outside)loc_oth[size_t(g)]+=u;
                        mass+=u;
                    }
                    std::sort(touched.begin(),touched.end());
                    for(I g:touched){count+=loc_all[size_t(g)];bare+=loc_oth[size_t(g)];}
                    const L hid=h0+lh;
                    out.mass[hid]=mass;out.count[hid]=count;out.outside[hid]=bare;
                    for(I g:touched){
                        tp.push_back({I(hid),g,loc_all[size_t(g)],loc_oth[size_t(g)]});
                        loc_all[size_t(g)]=0.;loc_oth[size_t(g)]=0.;seen_g[size_t(g)]=0;
                    }
                }
            });
            // Merge thread Pair chunks in exact 0..nt-1 (= exact increasing hill i) order into g_tot & compact!
            for(int tid=0;tid<nt;++tid){
                for(const auto& pr:t_pairs[size_t(tid)]){
                    auto& v=g_tot[size_t(pr.g)];
                    v.all+=pr.all;
                    if(out.given[pr.h]){
                        const D portion=out.outside[pr.h]/max(out.count[pr.h],1e-300);
                        v.seen+=pr.all;v.expected+=pr.all*portion;v.bare+=pr.bare;
                    }
                    save.append(pr);
                    ++q.groups;q.alphabet=max(q.alphabet,L(pr.g)+1);
                }
            }
        }
        for(L g=0;g<g_n;++g)table[g]=g_tot[size_t(g)];
        save.finish(q.groups);
        return q;
    }
    template<class T>Measures transpose(Paged<Gene>& table,Column& compact){
        if(d.f.n>=65536 && d.f.genes<=(1LL<<18) && d.home.n<=(1LL<<23) && d.evidence.summary.n<=(1LL<<22)){
            return transpose_striped<T>(table,compact);
        }
        Arena::Scope scope(temp);
        const L m=d.evidence.summary.n;
        Scatter<T> deck(temp,d.evidence.terms,budget);
        Paged<I> cursor(temp,m,budget.cursors);
        rows(deck,cursor);
        Presence used(temp,table.n,budget.bits);
        Column::Buffer<Pair> save(compact);
        Measures q;L start=0;
        for(L i=0;i<m;++i){
            const L last=cursor[i];
            if(start==last)continue;
            D mass=0.,count=0.,bare=0.;
            deck.take(start,last,[&](I g,bool outside,D value){
                used.add(g);auto& v=table[g];
                v.local+=value;if(outside)v.other+=value;
                mass+=value;
            });
            out.mass[i]=mass;
            used.ordered(false,[&](I g){const auto& v=table[g];count+=v.local;bare+=v.other;});
            out.count[i]=count;out.outside[i]=bare;
            const D portion=bare/max(count,1e-300);
            used.ordered(true,[&](I g){
                auto& v=table[g];
                v.all+=v.local;
                if(out.given[i]){v.seen+=v.local;v.expected+=v.local*portion;v.bare+=v.other;}
                save.append({I(i),g,v.local,v.other});
                ++q.groups;q.alphabet=max(q.alphabet,L(g)+1);
                v.local=0.;v.other=0.;
            });
            start=last;
        }
        require(start==deck.order.n&&q.groups<=start,"incomplete gene reduction");
        save.finish(q.groups);return q;
    }

    // The same NumPy vector logarithm is used for every block and for
    // resident arrays. Scalar libm can differ even with identical counts.
    template<class Log>Measures compute(Log logarithm){
        Arena::Scope scope(temp);
        Paged<Gene> table(temp,d.f.genes,budget.genes);
        Column compact;compact.create(temp,d.evidence.terms,sizeof(Pair));
        Measures q=d.f.weight?transpose<Weighted>(table,compact):transpose<Address>(table,compact);
        const L n=q.alphabet;
        q.known=sum(n,[&](L i){return table[i].seen;});
        q.total=sum(n,[&](L i){return table[i].all;});
        for(L i=0;i<n;++i){
            auto& v=table[i];
            const D p=(v.seen+1.)/(q.known+D(n));
            const D a=(v.all+1.)/(q.total+D(n));
            v.trust=min(p/a,1.);
        }
        vector<Pair> groups(min(q.groups,row_block));
        vector<D> ratio(groups.size()),trust(groups.size());
        for(L i=0;i<q.groups;i+=row_block){
            const L k=min(q.groups-i,row_block);compact.read(groups.data(),i,k);
            for(L j=0;j<k;++j){
                const auto& r=groups[j];const auto& v=table[r.g];
                const D part=out.outside[r.h]/max(out.count[r.h],1e-300);
                const D e=out.given[r.h]?r.all*part:0.;
                const D b=out.given[r.h]?r.bare:0.;
                ratio[j]=(v.expected-e+1.)/(v.bare-b+1.);trust[j]=v.trust;
            }
            logarithm(ratio.data(),k);
            for(L j=0;j<k;++j){
                const auto& r=groups[j];const D w=trust[j]*ratio[j];
                out.sign[r.h]+=w*r.all;out.bare[r.h]+=w*r.bare;
                out.known[r.h]+=trust[j]*r.all;
            }
        }
        return q;
    }
};
} // namespace septum_stream::expression
