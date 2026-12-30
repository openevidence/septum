#pragma once
#include "stream_track.hpp"

namespace septum_stream::ascent {
using Check=array<L,4>;
struct Arrival {L peak;I same;};
struct Answer {I hill;B same;};
struct Wall {L peak;D seen,level;};
struct Roots {
    Column peaks,hill,own,level,again;
    Column walls,direct;
    Stats stats;
    Watch watch;
};

// Once all local charts have closed, a seam landing induces a function:
// (pixel, rail, need both witnesses) -> (terminal, expanded path length).
// The two tables share a single released spatial-index lease. An eviction
// loses no state: the graph is immutable and the full key is always tested.
template<class T>struct Follow {
    using C=Route<T>;
    struct Transfer {L pixel=-1,length=0;I request=0;C top{};};
    struct Block {L start=-1;array<B,4096> data;};
    const Network& g;
    Stats& stats;
    vector<Transfer> closed;
    vector<Block> blocks;
    Follow(const Network& graph,Stats& s,L bytes):g(graph),stats(s){
        if(g.map.spilled){
            blocks.resize(bytes/2/sizeof(Block::data));
            closed.resize((bytes-L(blocks.size()*sizeof(Block)))/sizeof(Transfer));
        }
    }
    // Addresses belong to disjoint, fully written extents. A block never
    // reaches beyond its own extent, even for a partial last record page.
    template<class R>R word(L at,L j,L count){
        require(j>=0&&j<count,"invalid seam index");
        if(at<0||blocks.empty())return g.map.read<R>(at,j);
        constexpr L width=sizeof(Block::data)/sizeof(R);static_assert(width>0);
        L first=j/width*width,offset=at+first*sizeof(R);
        Block& page=blocks[mix(Q(offset))%blocks.size()];
        if(page.start!=offset){
            g.disk.fetch(page.data.data(),min(width,count-first)*sizeof(R),offset);
            page.start=offset;
        }
        return load_word<R>(page.data.data()+(j-first)*sizeof(R));
    }
    C read(const Header& h,L j){
        if(!h.width)return word<C>(h.routes,j,h.keys);
        Q bits=h.width==4?Q(word<U>(h.routes,j,h.keys)):word<Q>(h.routes,j,h.keys);
        C row{};g.alphabet.read(h.base,bits,row);return row;
    }
    L walk(L at,I axis,C* summit){
        L limit=g.p.hw()*g.p.depth;
        while(at<0){
            require(--limit>=0,"ascent cycle");++stats.leaps;
            L into=~at;Header h=g.lookup(g.p.owner(into));
            U slot=h.keys?word<U>(h.ports,g.p.port(into),4*g.p.edge*g.p.depth):0;
            if(!slot){
                if(summit)summit->path.fill(T(into));
                return into;
            }
            auto c=read(h,L(slot)-1);at=c.path[axis];
            if(summit&&at>=0)*summit=read(h,c.terminal);
        }
        return at;
    }
    L end(L at,I axis=0,C* summit=nullptr){
        if(at>=0)return at;
        if(closed.empty())return walk(at,axis,summit);
        const I request=axis+(summit?3:0);
        Transfer& t=closed[mix(Q(~at)^mix(Q(request)))%closed.size()];
        if(t.pixel!=~at||t.request!=request){
            const L before=stats.leaps;
            L last=walk(at,axis,summit);
            t.pixel=~at;t.length=stats.leaps-before;t.request=request;
            if(summit)t.top=*summit;
            else t.top.path[axis]=T(last);
            return last;
        }
        stats.leaps+=t.length;
        if(summit)*summit=t.top;
        return t.top.path[axis];
    }
    Arrival answer(const Header& h,const C& c,Check& extra){
        if(!c.used)return {-1,0};
        ++stats.active;
        C top{};
        if(g.p.paired&&c.path[0]>=0)top=read(h,c.terminal);
        L p=end(c.path[0],0,g.p.paired?&top:nullptr);
        I score=0;
        if(g.p.paired){
            require(top.path[0]==p,"missing summit");
            for(I j=0;j<2;++j){
                extra[j]=end(c.path[j+1],j+1);extra[j+2]=end(top.path[j+1],j+1);
                score+=extra[j]==extra[j+2];
            }
        }
        return {p,score};
    }
};

// A peak keeps its whole global key even if most keys are missing. The
// sparse directory only brackets a binary search inside an exact page.
struct Sorted {
    static constexpr L step=4096/sizeof(L);
    Column keys;
    vector<L> all,index;
    void make(Runs<L>& points,Arena& store,L budget){
        points.finish();L peaks=0;
        auto each=[&](auto fn){L previous=-1;points.visit([&](L p){
            if(p!=previous){require(previous<p,"non-increasing summit");fn(p);previous=p;}
        });};
        each([&](L){++peaks;});
        require(peaks>0&&peaks<=INT32_MAX,"invalid summit count");
        keys.create(store,peaks,8);Column::Buffer<L> output(keys);
        bool direct=peaks<=budget/8;
        if(direct)all.reserve(peaks);else index.reserve((peaks+step-1)/step);
        L j=0;each([&](L p){
            if(direct)all.push_back(p);else if(j%step==0)index.push_back(p);
            ++j;output.append(p);
        });
        output.finish(peaks);
    }
    struct Reader {
        const Sorted& s;
        std::unique_ptr<ReadCache> cache;
        explicit Reader(const Sorted& roots):s(roots){
            if(s.all.empty())cache=std::make_unique<ReadCache>(s.keys,64,step*8);
        }
        I find(L p){
            const L *start=s.all.data();L begin=0,m=s.keys.n;
            if(cache){
                L j=std::upper_bound(s.index.begin(),s.index.end(),p)-s.index.begin()-1;
                require(j>=0,"key underflow");begin=j*step;m=min(m-begin,step);
                // Avoid pointer type-punning the byte buffer.
                const B* q=cache->get(begin);L lo=0,hi=m;
                while(lo<hi){L mid=(lo+hi)/2;if(load_word<L>(q+8*mid)<p)lo=mid+1;else hi=mid;}
                require(lo<m&&load_word<L>(q+8*lo)==p,"summit not found");return I(begin+lo);
            }
            auto* first=std::lower_bound(start,start+m,p);
            require(first!=start+m&&*first==p,"missing sorted summit");return I(first-start);
        }
    };
};

template<class Coord>void classify(const Network& g,Roots& out,Sorted& keys,Array<Answer>& labels,
                                   Column& witness,Arena& store,Arena& temp,Team& team,const Budget& b,bool verify){
    using C=Route<Coord>;
    const bool prove=verify&&g.p.paired;
    if(prove)witness.create(temp,g.positions,sizeof(Check));
    Arena::Scope used(temp);
    Array<Arrival> arrivals(temp,g.positions,b.answers/2);
    {
        Arena::Scope scope(temp);Runs<L> points(temp,g.positions,b.order);
        Follow<Coord> turn{g,out.stats,b.indices};
        constexpr L stride=4096;
        vector<C> batch(stride);vector<Arrival> ends(stride);vector<Check> evidence(prove?stride:0);
        for(L i=0;i<g.p.tiles();++i){
            Header h=g.lookup(i);
            for(L j=0;j<h.keys;j+=stride){
                L m=min(stride,h.keys-j);g.batch(h,batch.data(),m,j);
                for(L k=0;k<m;++k){
                    Check q{};ends[k]=turn.answer(h,batch[k],q);
                    if(prove)evidence[k]=q;
                    if(ends[k].peak>=0)points.add(ends[k].peak);
                }
                arrivals.store(h.offset+j,ends.data(),m);
                if(prove)witness.write(evidence.data(),h.offset+j,m);
            }
        }
        out.watch.measure();keys.make(points,store,b.peak);out.peaks=keys.keys;
    }
    out.watch.measure();
    team.each((g.positions+row_block-1)/row_block,[&](L first,L last,int){
        vector<Arrival> a(min(g.positions,row_block));vector<Answer> q(a.size());Sorted::Reader lookup(keys);
        for(L j=first;j<last;++j){
            L lo=j*row_block,m=min(row_block,g.positions-lo);arrivals.load(lo,a.data(),m);
            for(L k=0;k<m;++k)q[k]={a[k].peak<0?-1:lookup.find(a[k].peak),B(a[k].same)};
            labels.store(lo,q.data(),m);
        }
    });
    out.watch.measure();
}

// Keep a separate cache on each reader: this never writes a dirty page
// that could overwrite the producer's records in another worker.
template<class T>struct Look {
    const Array<T>& source;
    Column tail;
    std::unique_ptr<ReadCache> pages;
    explicit Look(const Array<T>& c):source(c),tail{&c.arena,c.offset,c.n-c.keep,I(sizeof(T))}{
        if(tail.n)pages=std::make_unique<ReadCache>(tail,128,4096);
    }
    T read(L i){
        require(i>=0&&i<source.n,"invalid record number");
        return i<source.keep?source.head[i]:load_word<T>(pages->get(i-source.keep));
    }
};
struct Moments {D seen,level;};
template<class Coord>void floors(const Network& g,const Sorted& keys,Array<D>& low,Roots& out,
                                  Arena& store,Arena& temp,const Budget& b,bool verify){
    if(!g.p.rims)return;
    Arena::Scope work(temp);
    Paged<Moments> total(temp,keys.keys.n,2*b.thresholds/3);
    Sorted::Reader find(keys);Follow<Coord> turn{g,out.stats,b.indices};
    std::unique_ptr<Column::Buffer<Wall>> proof;
    if(verify){
        out.walls.create(store,out.stats.rims,sizeof(Wall));
        proof=std::make_unique<Column::Buffer<Wall>>(out.walls);
    }
    vector<Rim> rows(min(out.stats.rims,row_block));
    for(L j=0;j<g.p.tiles();++j){
        Header h=g.lookup(j);
        for(L first=0;first<h.rims;first+=L(rows.size())){
            L m=min(h.rims-first,L(rows.size()));g.map.get(h.borders,rows.data(),m,first);
            for(L q=0;q<m;++q){
                const auto& v=rows[q];L peak=turn.end(v.hill);
                if(v.across!=another&&turn.end(v.across)==peak)continue;
                auto& a=total[find.find(peak)];a.seen+=v.seen;a.level+=v.level;
                if(proof)proof->append(Wall{peak,v.seen,v.level});
                ++out.stats.accepted;
            }
        }
    }
    if(proof){proof->finish(out.stats.accepted);out.walls.n=out.stats.accepted;}
    vector<D> values(min(row_block,keys.keys.n));
    for(L first=0;first<keys.keys.n;first+=row_block){
        const L m=min(row_block,keys.keys.n-first);
        for(L j=0;j<m;++j){auto v=total[first+j];values[j]=v.level/(v.seen>0.?v.seen:1.);}
        low.store(first,values.data(),m);
    }
}
inline F share(F height,D low)noexcept{
    // Same quantization as the own-hill statistic; exact binary units.
    constexpr D resolution=1048576.;
    return height>0.f?F(std::nearbyint(max(1.-low/max(D(height),1e-30),0.)*resolution)/resolution):0.f;
}
inline void gather(const Network& g,L n,Roots& out,const Array<Answer>& labels,const Array<D>& low,
                   const Column& more,Arena& store,Team& team){
    const bool wide=g.p.edge*g.p.edge*g.p.depth>page;
    const bool paired=g.p.paired,rims=g.p.rims;
    out.hill.create(store,n,4);
    if(rims){out.own.create(store,n,4);out.level.create(store,n,4);}
    if(paired)out.again.create(store,n,1);
    if(more)out.direct.create(store,n,sizeof(Check));
    vector<L> fragments(team.size(),0);
    team.each(g.fragment.size(),[&](L start,L end,int worker){
        const L cap=min(page,n),stride=1+wide+rims;
        vector<I> hill(cap);vector<F> own(rims?cap:0),level(own.size());vector<B> again(paired?cap:0);
        vector<Check> evidence(more?cap:0);
        vector<U> words(cap*stride);
        Look<Answer> index(labels);Look<D> threshold(low);
        std::unique_ptr<ReadCache> proofs;
        if(more)proofs=std::make_unique<ReadCache>(more,128,4096);
        L total=0;
        for(L block=start;block<end;++block){
            const L at=block*page,m=min(n-at,page);
            L seen=0;std::fill_n(hill.begin(),m,I(-1));
            for(L ref=g.fragment[block];ref!=vacant;){
                Piece v=g.tickets.read<Piece>(ref);ref=v.previous;++total;
                require(v.count>0&&v.count<=m-seen,"invalid ticket count");
                g.disk.fetch(words.data(),4*stride*v.count,v.at);
                auto h=g.lookup(v.tile);const U* x=words.data();
                for(L k=0;k<v.count;++k){
                    U word=*x++;L i=word%page,a=wide?*x++:word>>16;
                    require(i<m&&hill[i]<0&&a<h.keys,"missing or duplicate row ticket");
                    const L key=h.offset+a;auto z=index.read(key);
                    require(z.hill>=0&&z.hill<out.peaks.n,"unresolved hill");hill[i]=z.hill;
                    if(rims){F y=std::bit_cast<F>(*x++);level[i]=y;own[i]=share(y,threshold.read(z.hill));}
                    if(paired)again[i]=z.same;
                    if(more)evidence[i]=load_word<Check>(proofs->get(key));
                }
                seen+=v.count;
            }
            require(seen==m,"missing ascent replies");
            out.hill.write(hill.data(),at,m);
            if(rims){out.level.write(level.data(),at,m);out.own.write(own.data(),at,m);}
            if(paired)out.again.write(again.data(),at,m);
            if(more)out.direct.write(evidence.data(),at,m);
        }
        fragments[worker]=total;
    });
    for(L m:fragments)out.stats.fragments+=m;
}

template<class Coord>void compute(const Field& f,const Plan& p,const Budget& b,Arena& store,Arena& temp,
                                   const vector<int>& files,Team& team,Roots& out,bool verify){
    Network graph(p,f.n,temp,b);
    {
        Projection pixels(p,f,b,team);out.watch.measure();
        Tickets requests;
        generate<Coord>(f,pixels,graph,team,files,b,out.stats,requests);out.watch.measure();
    }
    Array<Answer> labels(temp,graph.positions,b.answers/2);
    Sorted keys;Column witness;
    classify<Coord>(graph,out,keys,labels,witness,store,temp,team,b,verify);
    Array<D> low(temp,p.rims?keys.keys.n:0,b.thresholds/3);
    floors<Coord>(graph,keys,low,out,store,temp,b,verify);out.watch.measure();
    gather(graph,f.n,out,labels,low,witness,store,team);out.watch.measure();
}
inline Roots run(const Field& f,const Plan& p,Arena& store,Arena& temp,const vector<int>& files,
                 Team& team,const Budget& b={},bool verify=false){
    Roots out;
    Arena::Scope scope(temp);p.check(f);
    if(p.hw()*p.depth<=INT32_MAX)compute<I>(f,p,b,store,temp,files,team,out,verify);
    else compute<L>(f,p,b,store,temp,files,team,out,verify);
    return out;
}
} // namespace septum_stream::ascent
