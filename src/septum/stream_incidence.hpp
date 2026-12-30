#pragma once
#include "stream_ascent.hpp"
#include "stream_domain.hpp"

namespace septum_stream::incidence {
using Sum=__uint128_t;
struct Budget {
    L keys=64LL<<20,runs=32LL<<20,summits=64LL<<20;
};
struct Stats {
    L entries=0,occupied=0,runs=0,uncertain=0,largest=0,spill=0;
    bool spilled=false;
    L atoms=0,crossings=0,blocks=0,distinct=0,starts=0,records=0,replayed=0,corrected=0;
};
// Physical units are powers of two. If the total squared norm, after
// removing their common power of two, fits the mantissa, every product
// and partial sum is exact. Otherwise let the original dot operation
// choose its machine's own association, on the same compact vector.
struct Squares {
    const bool weighted;
    Q bits=0;
    L count=0;
    Sum sum=0;
    explicit Squares(bool w):weighted(w){}
    void add(D mass){
        Q v=Q(weighted?mass*Mass::scale:mass);
        sum+=Sum(v)*v;bits|=v;++count;
    }
    template<class Dot,class Rows>D finish(Dot& dot,Stats& measure,const Rows& each)const{
        if(!weighted)return D(sum);
        if(!bits)return 0.;
        const int shift=2*std::countr_zero(bits);
        if((sum>>shift)<=(Sum(1)<<53))return D(sum)/(Mass::scale*Mass::scale);
        ++measure.uncertain;measure.largest=max(measure.largest,count);
        return dot(count,[&](D* answer){
            L index=0;
            each([&](D v){require(index<count,"unexpected mass");answer[index++]=v;});
            require(index==count,"missing mass");
        });
    }
};
struct Nuclear {
    D alone=0,own=0;
    Q units=0;
    Stats stats;
};
// Counts and the exact sum of nuclear mass are already stored in label
// order. The norm of individual rows is evaluated in spatial order.
template<class Dot>Nuclear first(const Field& f,Dot dot){
    require(f.nuclei>0&&f.moments.n==f.nuclei,"missing nuclei");
    Nuclear a;const bool weighted=bool(f.weight);
    auto labels=[&](auto emit){
        vector<domain::Center> block(min(f.nuclei,row_block));
        for(L j=0;j<f.nuclei;j+=row_block){
            L n=min(row_block,f.nuclei-j);f.moments.read(block.data(),j,n);
            for(L k=0;k<n;++k)emit(block[k]);
        }
    };
    Squares groups(weighted);
    labels([&](domain::Center c){groups.add(c.mass);a.stats.entries+=L(c.count);});
    a.own=groups.finish(dot,a.stats,[&](auto put){labels([&](domain::Center v){put(v.mass);});});
    a.alone=D(a.stats.entries);
    if(weighted){
        auto each=[&](auto put){
            Window w(f);
            for(L j=0;j<f.n;j+=row_block){
                L n=min(row_block,f.n-j);w.load(j,n,nuclei|weights);
                for(L k=0;k<n;++k)if(w.nucleus(k)>=0)put(w.mass(k));
            }
        };
        Squares units(true);each([&](D v){units.add(v);a.units+=Q(v*Mass::scale);});
        require(units.count==a.stats.entries,"inconsistent nuclear support");
        a.alone=units.finish(dot,a.stats,each);
    }
    a.own-=a.alone;
    return a;
}
struct Margins {
    D same=0,hills=0;
    Stats stats;
    Column home;
};

// The largest accepted field has fewer than 2^31 rows, each carrying
// no more than 2^24 units. All marginal totals therefore fit in a word.
constexpr Q significant=Q(1)<<std::numeric_limits<D>::digits;
template<class Key>struct Atom {
    Key peak;
    I owner;
    Q units;
};
// Fold equal carriers before they hit the ordered tape. Only occupancy
// affects flushes. After a flush the same table accepts new keys again.
template<class T>struct Fold {
    vector<T> index;
    vector<I> touched;
    Fold(L n,L bytes){
        if(!n)return;
        Q slots=std::bit_floor(Q(max<L>(2,min<L>(2*n,bytes/L(sizeof(T))))));
        index.resize(slots);touched.reserve(slots/2);
    }
    template<class Emit>void drain(Emit emit){
        for(I j:touched){emit(index[j]);index[j].units=0;}
        touched.clear();
    }
    template<class Emit>void add(const T& atom,Emit emit){
        if(index.empty()){emit(atom);return;}
        const Q mask=index.size()-1;
        const Q key=Q(atom.peak)^(Q(U(atom.owner))*0x9e3779b97f4a7c15ULL);
        Q pos=ascent::mix(key)&mask;
        for(;;){
            T& v=index[pos];
            if(!v.units){
                if(2*touched.size()==index.size()){
                    drain(emit);pos=ascent::mix(key)&mask;continue;
                }
                v=atom;touched.push_back(I(pos));return;
            }
            if(v.peak==atom.peak&&v.owner==atom.owner){v.units+=atom.units;return;}
            pos=(pos+1)&mask;
        }
    }
};

template<class Key>struct Journal {
    using T=Atom<Key>;
    using Requests=ascent::Queue<ascent::Origin>;
    struct Extent {L offset,count;};
    const L total,workers;
    const Budget budget;
    ascent::Bin records;
    vector<Extent> chunks;
    vector<L> delivered;
    Journal(const Nuclear& a,Arena& temp,Team& t,Budget b):
        total(a.stats.entries),workers(t.size()),budget(b),
        records(temp,min<L>(total*L(sizeof(T)),b.runs)),delivered(workers){}
    struct Producer {
        Journal& target;
        std::mutex& guard;
        const I worker;
        const L block;
        Fold<T> active;
        vector<T> sequence;
        L count=0;
        Producer(Journal& j,std::mutex& lock,I k):target(j),guard(lock),worker(k),
            block(max<L>(1,min(j.total,row_block))),active(block,j.budget.keys/j.workers){sequence.reserve(block);}
        void send(){
            const L n=L(sequence.size());if(!n)return;
            L at;
            {
                std::lock_guard<std::mutex> l(guard);
                at=target.records.allocate(n*L(sizeof(T)));
                target.chunks.push_back({at,n});
            }
            target.records.send(at,sequence.data(),n);sequence.clear();
        }
        void put(const T& x){sequence.push_back(x);if(L(sequence.size())==block)send();}
        void add(I owner,L peak,U units){
            ++count;active.add({Key(peak),owner,units},[&](const T& v){put(v);});
        }
        template<class Table,class Fn>void read(ascent::Network&,L,ascent::Surface& s,Requests& starts,Table&,Fn){
            starts.each([&](ascent::Origin q){add(q.owner,s.trace(s.t.world(q.pixel)),q.units);});
        }
        void close(){active.drain([&](const T& v){put(v);});send();target.delivered[worker]=count;}
    };
    Producer local(std::mutex& lock,I k){return Producer(*this,lock,k);}
    template<class Locate,class Emit>void visit(Stats& s,Locate locate,Emit emit)const{
        for(L v:delivered)s.entries+=v;
        require(s.entries==total,"incomplete nuclear incidence");
        for(const auto& e:chunks)s.atoms+=e.count;
        // A second reduction can avoid writing the sorted runs. If the
        // complete image already fits the sort buffer, use it directly.
        Fold<T> full(s.atoms>budget.runs/L(sizeof(T))?s.atoms:0,budget.keys);
        vector<T> page(min(total,row_block));
        for(const Extent& e:chunks){
            records.get(e.offset,page.data(),e.count);
            for(L j=0;j<e.count;++j){
                T& x=page[j];s.crossings+=x.peak<0;
                x.peak=Key(locate(x.peak));require(x.peak>=0,"unresolved nuclear walk");
                full.add(x,emit);
            }
        }
        full.drain(emit);
        s.blocks=L(chunks.size());s.spill=records.spilled/L(sizeof(T));s.spilled=bool(s.spill);
    }
};

template<bool joint>struct Order {
    template<class T>bool operator()(const T& a,const T& b)const noexcept{
        if constexpr(joint)if(a.owner!=b.owner)return a.owner<b.owner;
        return a.peak<b.peak;
    }
};
template<class T,bool joint,class Fn>void grouped(const Runs<T,Order<joint>>& records,Fn emit){
    T x{-1,-1,0};
    auto send=[&]{if(x.peak>=0)emit(x.peak,joint?x.owner:-1,x.units);};
    records.visit([&](const T& a){
        if(a.peak!=x.peak||(joint&&a.owner!=x.owner)){send();x=a;}
        else x.units+=a.units;
    });
    send();
}

// Binary64 addition of positive integer units cannot round until the
// running total exceeds its significand. Each marginal partitions a total
// strictly below 2^55, hence at most three values per marginal can require
// replay. Their original terms, not an integer-to-double shortcut, determine
// the result. One physical pass corrects all of them together.
struct Rounding {
    struct Excess {L peak;I owner;Q units,paid=0;D value=0.;};
    vector<Excess> inexact;
    const D unit;
    explicit Rounding(const Field& f):unit(f.weight?1./Mass::scale:1.){}
    template<class Ledger>void inspect(const Ledger& view){
        grouped(view,[&](L peak,I owner,Q units){
            if(units>significant)inexact.push_back({peak,owner,units});
        });
    }
    void replay(const Field& field,const Column* labels,Stats& s){
        if(inexact.empty())return;
        require(labels&&field.weight,"missing chronological incidence");
        Window rows(field);vector<I> hill(min(field.n,row_block));
        for(L i=0;i<field.n;i+=row_block){
            const L n=min(row_block,field.n-i);rows.load(i,n,nuclei|weights);labels->read(hill.data(),i,n);
            for(L j=0;j<n;++j){
                I k=rows.nucleus(j);if(k<0)continue;
                const U v=rows.units(j);
                for(auto& x:inexact)if(x.peak==hill[j]&&(x.owner<0||x.owner==k)){
                    x.value+=unit*D(v);x.paid+=v;
                }
                ++s.replayed;
            }
        }
        require(s.replayed==s.entries,"missing correction terms");
        for(const auto& x:inexact)require(x.units==x.paid,"missing charge in correction");
        s.corrected=L(inexact.size());
    }
    D mass(L peak,I owner,Q units)const{
        if(units<=significant)return D(units)*unit;
        for(const auto& v:inexact)if(v.peak==peak&&v.owner==owner)return v.value;
        throw std::logic_error("unresolved incidence total");
    }
};
struct NoReport {
    void peak(L)const{}
    void home(I,L)const{}
    NoReport ranks(const Column&)const{return {};}
};

template<class Key,class Dot,class Resolve,class Report>
Margins combine(const Field& field,const Nuclear& a,const Journal<Key>& rows,Arena& temp,
                Dot dot,Resolve locate,Report& result,const Column* labels=nullptr){
    Margins out;Stats& s=out.stats;
    using T=Atom<Key>;
    Runs<T,Order<true>> pairs(temp,rows.total,rows.budget.runs);
    Runs<T,Order<false>> points(temp,rows.total,rows.budget.summits);
    Q total=0;
    rows.visit(s,locate,[&](const T& q){
        points.add(q);pairs.add(q);total+=q.units;++s.records;
    });
    pairs.finish();points.finish();s.runs=pairs.runs()+points.runs();
    Rounding fix(field);
    if(total>significant){fix.inspect(pairs);fix.inspect(points);fix.replay(field,labels,s);}
    {
        Squares masses{bool(field.weight)};
        grouped(points,[&](L key,I owner,Q units){
            ++s.distinct;result.peak(key);masses.add(fix.mass(key,owner,units));
        });
        out.hills=masses.finish(dot,s,[&](auto put){
            grouped(points,[&](L k,I j,Q u){put(fix.mass(k,j,u));});
        })-a.alone;
    }
    I owner=-1;L winner=-1;D best=0.;Squares masses{bool(field.weight)};
    auto next=[&]{if(owner>=0)result.home(owner,winner);};
    grouped(pairs,[&](L key,I j,Q units){
        if(j!=owner){
            require(j==owner+1,"missing nuclear group");
            next();owner=j;winner=-1;best=0.;
        }
        D w=fix.mass(key,j,units);
        if(w>best){winner=key;best=w;}
        masses.add(w);
    });
    require(owner+1==field.nuclei&&winner>=0,"incomplete home table");next();
    s.occupied=masses.count;
    out.same=masses.finish(dot,s,[&](auto put){
        grouped(pairs,[&](L k,I j,Q u){put(fix.mass(k,j,u));});
    })-a.alone;
    return out;
}

template<class Dot,class Report>Margins ordered(const Field& f,const Column& labels,L peaks,const Nuclear& source,Dot dot,
                                     Arena& temp,Team& team,Report& table,Budget cap){
    require(peaks>0&&peaks<=INT32_MAX&&labels.n==f.n&&labels.bytes==4&&f.nuclei>0,"bad incidence table");
    Arena::Scope scope(temp);Journal<I> rows(source,temp,team,cap);std::mutex lock;
    team.each(f.n,[&](L lo,L hi,int worker){
        auto add=rows.local(lock,worker);
        Window w(f);vector<I> hill(min(hi-lo,row_block));
        for(L i=lo;i<hi;i+=row_block){
            const L n=min(hi-i,row_block);w.load(i,n,nuclei|weights);labels.read(hill.data(),i,n);
            for(L j=0;j<n;++j){
                const I k=w.nucleus(j);if(k<0)continue;
                const I v=hill[j];require(v>=0&&v<peaks,"summit outside range");
                add.add(k,v,w.units(j));
            }
        }
        add.close();
    });
    auto out=combine(f,source,rows,temp,dot,[](L v){return v;},table,&labels);
    out.stats.starts=f.n;return out;
}

// The width walk asks for measures, not a label vector on all rows.
// Close the face transitions with exactly the same directed graph as the
// ordinary ascent and then apply its global endpoint map to each atom.
template<class Coord,class Dot,class Report>
Margins evaluate(const Field& f,const ascent::Plan& plan,const Nuclear& a,Dot dot,Arena& temp,
                 const vector<int>& files,Team& workers,Report& report,Budget budget,ascent::Budget cap){
    Arena::Scope scope(temp);
    ascent::Network graph(plan,f.n,temp,cap);ascent::Stats stats;
    Journal<Coord> rows(a,temp,workers,budget);
    {
        ascent::Projection points(plan,f,cap,workers);
        ascent::generate<Coord>(f,points,graph,workers,files,cap,stats,rows);
    }
    ascent::Follow<Coord> direction{graph,stats,cap.indices};
    auto out=combine(f,a,rows,temp,dot,[&](L v){return direction.end(v);},report);
    out.stats.starts=stats.records;return out;
}
template<class Dot,class Report>
Margins correspondence(const Field& f,const ascent::Plan& p,const Nuclear& a,Dot dot,Arena& store,Arena& temp,
                       const vector<int>& files,Team& workers,Report& report,Budget budget={},ascent::Budget cap={}){
    p.check(f);require(!p.paired&&!p.rims,"unexpected subsidiary ascent channels");
    // If a partial sum could round, retain row tickets through the same
    // optical ascent. The same incidence operation accepts the resulting
    // ordered summit ranks and has the original terms available for replay.
    if(a.units>significant){
        Arena::Scope scope(store);auto paths=ascent::run(f,p,store,temp,files,workers,cap);
        auto table=report.ranks(paths.peaks);
        return ordered(f,paths.hill,paths.peaks.n,a,dot,temp,workers,table,budget);
    }
    if(p.hw()*p.depth<=INT32_MAX)return evaluate<I>(f,p,a,dot,temp,files,workers,report,budget,cap);
    return evaluate<L>(f,p,a,dot,temp,files,workers,report,budget,cap);
}

// In the assignment pass the global paths are already available. The
// input values are proven ordered summit ranks rather than pixel keys.
struct Homes {
    Column column;
    std::unique_ptr<Column::Buffer<I>> output;
    Homes(Arena& a,L n){
        if(n){column.create(a,n,4);output=std::make_unique<Column::Buffer<I>>(column);}
    }
    void peak(L)const{}
    void home(I,L key){if(output)output->append(I(key));}
    void finish(){if(output)output->finish(column.n);}
};

template<class Dot>Margins reduce(const Field& f,const Column& labels,L peaks,const Nuclear& source,Dot dot,
                                     Arena& store,Arena& temp,Team& team,bool save,Budget cap={}){
    Homes table(store,save?f.nuclei:0);
    auto out=ordered(f,labels,peaks,source,dot,temp,team,table,cap);
    table.finish();out.home=table.column;return out;
}
} // namespace septum_stream::incidence
