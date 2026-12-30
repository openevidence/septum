#pragma once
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
    template<class T>Measures transpose(Paged<Gene>& table,Column& compact){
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
