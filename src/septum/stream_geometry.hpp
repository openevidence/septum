#pragma once
#include <unordered_map>
#include "stream_order.hpp"
#include "stream_rank.hpp"

namespace septum_stream {
struct XY {
    D x=0,y=0;
    bool operator<(XY q)const noexcept{return x<q.x||(x==q.x&&y<q.y);}
    bool operator==(XY q)const noexcept{return x==q.x&&y==q.y;}
};
struct Bounds {
    static constexpr D inf=std::numeric_limits<D>::infinity();
    XY small{inf,inf},large{-inf,-inf};
    bool empty()const{return large.x<small.x;}
    void see(XY q){
        small.x=min(small.x,q.x);small.y=min(small.y,q.y);
        large.x=max(large.x,q.x);large.y=max(large.y,q.y);
    }
    void unite(const Bounds& b){if(!b.empty()){see(b.small);see(b.large);}}
    bool holds(XY p)const noexcept{return p.x>=small.x&&p.x<=large.x&&p.y>=small.y&&p.y<=large.y;}
    void enlarge(D r){small.x-=r;small.y-=r;large.x+=r;large.y+=r;}
};

// A five and ninety-five percent query of a sorted multiset, including
// linear interpolation on the same side of the midpoint as NumPy.
struct Marginal {
    std::array<L,4> ranks;
    std::array<D,4> points{};
    std::array<D,2> fraction;
    D first=0,last=0;
    L at=0,total;
    I k=0;
    explicit Marginal(L n):total(n){
        require(n>0,"empty marginal");
        for(I i=0;i<2;++i){
            const D r=D(n-1)*(i==0?.05:.95);
            const L j=L(r);
            ranks[2*i]=j;ranks[2*i+1]=min(j+1,n-1);fraction[i]=r-D(j);
        }
    }
    void take(D x,L count){
        if(count==0)return;
        if(!at)first=x;
        last=x;
        // A two-element support interlocks the two pairs of ranks.
        const L next=at+count;
        for(I j=0;j<4;++j)if(ranks[j]>=at&&ranks[j]<next)points[j]=x;
        at=next;
    }
    D quantile(I i)const{
        const D a=points[2*i],b=points[2*i+1],z=fraction[i];
        return z>=.5?b-(b-a)*(1-z):a+(b-a)*z;
    }
    D span()const{
        require(at==total,"incomplete marginal");
        D width=quantile(1)-quantile(0);
        return width>0?width:last-first;
    }
};

struct Distribution {
    L rows=0,occupied=0,singletons=0;
    std::unordered_map<I,L> hist;
    Bounds dense;
    void see(I count,bool repeated,bool final){
        ++occupied;
        if(final)singletons+=(count==1&&!repeated);
        else{hist[count]+=count;rows+=count;}
    }
    void unite(const Distribution& d){
        rows+=d.rows;occupied+=d.occupied;singletons+=d.singletons;dense.unite(d.dense);
        for(const auto& [j,n]:d.hist)hist[j]+=n;
    }
    D median(L n)const{
        require(rows==n&&n>0,"incomplete occupancy law");
        vector<std::pair<I,L>> order(hist.begin(),hist.end());
        std::sort(order.begin(),order.end());
        L length=0;I a=0;
        for(const auto& [k,m]:order){
            length+=m;
            if(!a&&length>(n-1)/2)a=k;
            if(length>n/2)return .5*(D(a)+D(k));
        }
        throw std::runtime_error("missing occupancy median");
    }
};

struct Scale {
    L n=0,unique=0,neighbors=0;
    XY span{};
    D gap=1,even=1;
    struct Level{D side,median;L occupied;bool keyed;};
    vector<Level> levels;
    template<class Support>void iterate(const Support& support){
        n=support.n;unique=support.unique;neighbors=n;
        if(n<2||unique<2)return;
        span=support.extent();
        gap=std::sqrt(max(span.x*span.y,1e-30)/D(unique));
        // These are the existing measurement law, not convergence or
        // bandwidth knobs of the disk representation.
        for(I j=0;j<16;++j){
            const D side=max(4*gap,1e-12);bool keyed;
            auto d=support.bins(side,false,nullptr,nullptr,keyed);
            const D m=d.median(unique);
            levels.push_back({side,m,d.occupied,keyed});
            D next=side/std::sqrt(max(m,1.));
            D ratio=next/max(gap,1e-30);gap=next;
            if(.95<=ratio&&ratio<=1.05)break;
        }
    }
    template<class Support>Bounds finish(const Support& support,const Axis* x=nullptr,const Axis* y=nullptr){
        if(n<2||unique<2){
            Bounds box;
            if(x){box.see({0.,0.});box.see({x->height,y->height});}
            return box;
        }
        const D side=max(4*gap,1e-12);bool keyed;
        auto d=support.bins(side,true,x,y,keyed);
        levels.push_back({side,0.,d.occupied,keyed});
        even=std::sqrt(D(d.occupied)*(side*side)/D(n));
        neighbors=n-d.singletons;
        if(!neighbors){
            neighbors=n;
            if(x){d.dense.see({0.,0.});d.dense.see({x->height,y->height});}
        }
        return d.dense;
    }
};

// If an axis is beyond signed 64-bit conversion, the array fallback in
// the CPU implementation maps it to the indefinite signed integer.
inline uint64_t cell_index(D x,D side){
    const D q=std::floor(x/side);
    return q>=-0x1p63&&q<0x1p63?uint64_t(L(q)):uint64_t(1)<<63;
}
inline constexpr uint64_t key_a=0x9E3779B97F4A7C15ULL,key_b=0xBF58476D1CE4E5B9ULL;
inline uint64_t occupied_key(XY p,D side){return (cell_index(p.y,side)*key_a)^(cell_index(p.x,side)+key_b);}

struct Marker {
    uint64_t bin;bool repeated;
    bool operator<(const Marker& x)const noexcept{return bin<x.bin;}
};
struct FramedMarker:Marker {XY p;};

template<class Record,class Visit>
Distribution group_keys(Arena& file,L n,D side,bool final,const Axis* x,const Axis* y,Visit visit,L memory){
    Arena::Scope scope(file);
    Runs<Record> keys(file,n,memory);
    visit([&](XY q,bool repeat){
        Record r{};r.bin=occupied_key(q,side);r.repeated=repeat;
        if constexpr(std::is_same_v<Record,FramedMarker>)r.p=q;
        keys.add(r);
    });
    keys.finish();
    Distribution d;
    I span=0;uint64_t previous=0;bool repeat=false;
    XY prior;
    std::unique_ptr<Axis::Read> u,v;
    if(x){u=std::make_unique<Axis::Read>(*x);v=std::make_unique<Axis::Read>(*y);}
    auto include=[&](XY p){d.dense.see({u->normalized(p.x),v->normalized(p.y)});};
    keys.visit([&](const Record& z){
        if(!span||z.bin!=previous){
            if(span)d.see(span,repeat,final);
            previous=z.bin;span=0;repeat=false;
        }
        ++span;repeat|=z.repeated;
        if constexpr(std::is_same_v<Record,FramedMarker>){
            if(span==1)prior=z.p;
            if(span==2)include(prior);
            if(span>1||z.repeated)include(z.p);
        }
    });
    if(span)d.see(span,repeat,final);
    return d;
}
template<class Visit>Distribution keyed(Arena& file,L n,D side,bool final,const Axis* x,const Axis* y,Visit fn,L mem){
    if(x)return group_keys<FramedMarker>(file,n,side,final,x,y,fn,mem);
    return group_keys<Marker>(file,n,side,final,x,y,fn,mem);
}

// Full coordinates for supports too wide for a compact rank map. A pair
// equal after binary64 normalization is a single site with a repeated bit.
struct Wide {
    Arena& file;
    const L memory;
    Runs<XY> points;
    L n=0,unique=0;
    Wide(Arena& f,L estimate,L mem):file(f),memory(mem),points(f,estimate,mem){}
    void add(XY p){points.add(p);}
    void seal(){
        points.finish();n=points.count();
        visit([&](XY,bool){++unique;});
    }
    template<class Fn>void visit(Fn fn)const{
        XY last;I count=0;
        points.visit([&](XY p){
            if(count&&!(p==last)){fn(last,count>1);count=0;}
            last=p;++count;
        });
        if(count)fn(last,count>1);
    }
    XY extent()const{
        Arena::Scope scope(file);
        Marginal a(unique),b(unique);Runs<D> y(file,unique,memory);
        visit([&](XY p,bool){a.take(p.x,1);y.add(p.y);});
        y.finish();y.visit([&](D q){b.take(q,1);});
        return {a.span(),b.span()};
    }
    Distribution bins(D side,bool final,const Axis* x,const Axis* y,bool& hash)const{
        hash=true;
        return keyed(file,unique,side,final,x,y,[&](auto fn){visit(fn);},memory);
    }
};

// Every observed normalized level, including rounding aliases of distinct
// raw values. The small lookup histogram only brackets an exact search.
struct Levels {
    vector<D> values;
    vector<I> first,group,count;
    L largest=0;
    I size()const noexcept{return I(values.size());}
    I bucket(D x)const noexcept{
        const D span=values.back();
        return span>0?I((x/span)*D(size())):0;
    }
    template<class T>Levels(const Measure<T>& m,const Axis& axis,D scale){
        values.reserve(size_t(m.distinct));first.reserve(size_t(m.distinct+1));
        L n=0;
        m.visit(axis.tail<0,[&](D x,L length){
            D v=axis.centered(x)/scale;
            require(std::isfinite(v)&&v>=0.,"invalid scaled level");
            if(values.empty()||values.back()!=v){
                if(n)largest=max(largest,n-first.back());
                values.push_back(v);first.push_back(I(n));
            }
            n+=length;
        });
        require(n==m.n&&size()>0,"missing measured level");
        largest=max(largest,n-first.back());first.push_back(I(n));
        group.assign(values.size()+2,0);count.assign(values.size(),0);
        for(D a:values)++group[bucket(a)+1];
        for(size_t j=1;j<group.size();++j)group[j]+=group[j-1];
    }
    I find(D x)const{
        I q=bucket(x);
        require(q>=0&&q<=size(),"invalid coordinate index");
        auto b=values.data();
        auto p=std::lower_bound(b+group[q],b+group[q+1],x);
        require(p!=b+group[q+1]&&*p==x,"unmeasured coordinate");
        return I(p-b);
    }
    D span(L n)const{
        Marginal a(n);
        for(I j=0;j<size();++j)a.take(values[j],count[j]);
        return a.span();
    }
};

// Vectors representing rank ranges have fixed byte extents known from the
// empirical X marginal, not guessed from an average point density.
struct Compact {
    static constexpr U repeat=U(1)<<31;
    struct Stripe{I lo,hi;};
    struct Head {std::atomic<L> next{0};};
    Arena& file;Team& team;
    const L n,work,external;
    Levels& x;Levels& y;
    Array<U> rows;
    vector<Stripe> stripes;
    I bits;
    L unique=0;

    template<class Read>
    Compact(Arena& scratch,Team& pool,L size,L block,L cache,L order_memory,Levels& u,Levels& v,Read read):
        file(scratch),team(pool),n(size),work(block),external(order_memory),x(u),y(v),rows(file,size,cache){
        bits=I(max<U>(1,std::bit_width(U(y.size()-1))));
        const L width=L(1)<<(32-bits);
        vector<I> slot(x.size());
        for(I i=0;i<x.size();){
            I j=i;
            while(j<x.size()&&j-i<width&&L(x.first[j+1])-x.first[i]<=work){slot[j]=I(stripes.size());++j;}
            require(j>i,"coordinate range exceeds work window");
            stripes.push_back({i,j});i=j;
        }
        const I count=I(stripes.size());vector<Head> heads(static_cast<size_t>(count));
        for(I j=0;j<count;++j)heads[j].next.store(x.first[stripes[j].lo]);
        // Reserve at most one page per stripe, at most 4 MiB per worker.
        const L chunk=min<L>(1024,max<L>(1,(1<<20)/count));
        team.each(n,[&](L lo,L hi,int){
            Raw<U> packet(local_array<U>(chunk*count));vector<I> amount(count);
            auto flush=[&](I j){
                L m=amount[j];if(!m)return;
                L at=heads[j].next.fetch_add(m,std::memory_order_relaxed);
                require(at+m<=x.first[stripes[j].hi],"wrong spatial mass");
                rows.store(at,packet.get()+j*chunk,m);amount[j]=0;
            };
            read(lo,hi,[&](XY q){
                I j=x.find(q.x),k=y.find(q.y),b=slot[j];
                packet[b*chunk+amount[b]++]=(U(j-stripes[b].lo)<<bits)|U(k);
                if(amount[b]==chunk)flush(b);
            });
            for(I j=0;j<count;++j)flush(j);
        });
        for(I j=0;j<count;++j)require(heads[j].next.load()==x.first[stripes[j].hi],"short spatial range");
        const U mask=(U(1)<<bits)-1;
        team.each(count,[&](L lo,L hi,int){
            L largest=0;
            for(L j=lo;j<hi;++j)largest=max<L>(largest,x.first[stripes[j].hi]-x.first[stripes[j].lo]);
            Raw<U> keys(local_array<U>(largest)),tmp(local_array<U>(largest));
            for(L j=lo;j<hi;++j){
                const auto r=stripes[j];
                const L start=x.first[r.lo],len=x.first[r.hi]-start;
                rows.load(start,keys.get(),len);order(keys.get(),tmp.get(),len,nullptr);
                for(I k=r.lo;k<r.hi;++k){
                    const L a=x.first[k]-start,b=x.first[k+1]-start;
                    require(a<b&&(keys[a]>>bits)==U(k-r.lo)&&(keys[b-1]>>bits)==U(k-r.lo),"wrong row marginal");
                    L z=a;
                    for(L t=a;t<b;){
                        L end=t+1;while(end<b&&keys[end]==keys[t])++end;
                        U id=keys[t]&mask;
                        std::atomic_ref<I>(y.count[id]).fetch_add(1,std::memory_order_relaxed);
                        keys[z++]=id|((end-t>1)?repeat:0);t=end;
                    }
                    x.count[k]=I(z-a);
                }
                rows.store(start,keys.get(),len);
            }
        });
        for(I k:x.count)unique+=k;
        L other=0;for(I k:y.count)other+=k;
        require(unique==other&&unique>0&&unique<=n,"distinct mass mismatch");
    }
    XY extent()const{return {x.span(unique),y.span(unique)};}
    template<class Fn>void visit(Fn fn)const{
        typename Array<U>::Reader read(rows);
        for(I j=0;j<x.size();++j){
            const I end=x.first[j]+x.count[j];
            for(I t=x.first[j];t<end;++t){
                U b=read[t];fn(XY{x.values[j],y.values[b&~repeat]},bool(b&repeat));
            }
        }
    }
    // Every high bit of B+column above this changing prefix is constant.
    // If no difference of two row multiples is smaller than the prefix
    // width on the 64-bit circle, distinct rows cannot share a cell key.
    bool direct(D side,I& height)const{
        D a=x.values.back()/side,b=y.values.back()/side;
        if(!(a>=0&&a<0x1p63&&b>=0&&b<D(work)))return false;
        uint64_t w=uint64_t(a);
        if(w>~key_b)return false;
        const unsigned skip=std::bit_width(key_b^(key_b+w));
        if(skip>=64)return false;
        const uint64_t unit=uint64_t(1)<<skip;
        height=I(b)+1;uint64_t z=0;
        for(I j=1;j<height;++j){z+=key_a;if(z<unit||uint64_t(-z)<unit)return false;}
        return true;
    }
    Distribution bins(D side,bool final,const Axis* col,const Axis* row,bool& hash)const{
        I height=0;hash=!direct(side,height);
        if(hash)return keyed(file,unique,side,final,col,row,[&](auto fn){visit(fn);},external);
        vector<I> start,cell(y.size());start.reserve(x.size()+1);start.push_back(0);
        L prev=L(x.values[0]/side);
        for(I j=1;j<x.size();++j){
            L q=L(x.values[j]/side);
            if(q!=prev)start.push_back(j);
            prev=q;
        }
        start.push_back(x.size());
        for(I j=0;j<y.size();++j)cell[j]=I(y.values[j]/side);
        vector<Distribution> stats(team.size());
        team.each(L(start.size())-1,[&](L lo,L hi,int k){
            typename Array<U>::Reader read(rows);
            vector<I> frequency(height),touched;
            touched.reserve(size_t(height));
            auto& d=stats[k];
            std::unique_ptr<Axis::Read> u,v;
            if(col){u=std::make_unique<Axis::Read>(*col);v=std::make_unique<Axis::Read>(*row);}
            for(L j=lo;j<hi;++j){
                const I a=start[j],b=start[j+1];
                for(I i=a;i<b;++i){
                    const I end=x.first[i]+x.count[i];
                    for(I t=x.first[i];t<end;++t){
                        U r=read[t];I c=cell[r&~repeat];I& f=frequency[c];
                        if(!f)touched.push_back(c);
                        if(final)f=(f||bool(r&repeat))?2:1;
                        else ++f;
                    }
                }
                if(col){
                    for(I i=a;i<b;++i){
                        const I end=x.first[i]+x.count[i];
                        const D xc=u->normalized(x.values[i]);
                        for(I t=x.first[i];t<end;++t){
                            U r=read[t]&~repeat;
                            if(frequency[cell[r]]>1)d.dense.see({xc,v->normalized(y.values[r])});
                        }
                    }
                }
                for(I c:touched){d.see(frequency[c],false,final);frequency[c]=0;}
                touched.clear();
            }
        });
        Distribution total;for(const auto& d:stats)total.unite(d);return total;
    }
};

// Source and scratch files are supplied by the caller. All windows here
// govern memory layout alone. Neither a molecule nor a vote is sampled.
struct Geography {
    Axis x,y;
    vector<D> horizontals,verticals;
    bool swap=false,compact=false,cropped=false;
    L n=0,kept=0,nx=0,ny=0,stripes=0,retained_bytes=0;
    D scale=1,room=0,lx=0,ly=0,gap=1,side=1;
    Scale original,limited;
    Bounds frame;
    XY origin;
    L rank_space=0,rank_load=0;
    struct Memory {
        L ranks=112LL<<20,cache=16LL<<20;
        L maps=160LL<<20,records=272LL<<20;
        L order=32LL<<20,block=1LL<<20,levels=0;
    };
    struct Fileset {int x,y,sx,sy;};
    template<class T,class Fn>void raw(const Fileset& f,L lo,L hi,Fn fn)const{
        constexpr L read_size=1<<16;
        Raw<T> a(local_array<T>(min(hi-lo,read_size))),b(local_array<T>(min(hi-lo,read_size)));
        for(L j=lo;j<hi;j+=read_size){
            const L m=min(hi-j,read_size);
            get(swap?f.y:f.x,a.get(),m,j);get(swap?f.x:f.y,b.get(),m,j);
            fn(j,m,a.get(),b.get());
        }
    }
    template<class T,class Fn>void normalized(const Fileset& f,L lo,L hi,Fn fn)const{
        raw<T>(f,lo,hi,[&](L,L m,const T* a,const T* b){
            for(L j=0;j<m;++j)fn(XY{x.centered(a[j])/scale,y.centered(b[j])/scale});
        });
    }
    template<class T,class Fn>void closed(const Fileset& f,L lo,L hi,Fn fn)const{
        Axis::Read u(x),v(y);
        raw<T>(f,lo,hi,[&](L i,L m,const T* a,const T* b){
            for(L j=0;j<m;++j)fn(i+j,XY{u(a[j]),v(b[j])});
        });
    }
    template<class T,class Fn>void each(const Fileset& f,L lo,L hi,Fn fn)const{
        closed<T>(f,lo,hi,[&](L j,XY p){
            if(!cropped)fn(j,p,true);
            else if(frame.holds(p))fn(j,XY{p.x-origin.x,p.y-origin.y},true);
            else fn(j,XY{},false);
        });
    }
    template<class T>void compute(const Fileset& f,L count,Team& team,Arena& scratch,Memory mem){
        require(count>0&&count<=INT32_MAX&&mem.block>0&&mem.maps>=0&&mem.records>=0&&mem.order>0,"invalid field capacity");
        Files unique;
        unique.check(f.x,count*sizeof(T));unique.check(f.y,count*sizeof(T));
        unique.check(f.sx,0);unique.check(f.sy,0);unique.check(scratch.file,0);
        kept=n=count;
        auto a=std::make_unique<Measure<T>>(f.x,f.sx,n,team,mem.ranks,mem.cache);
        x.plan(*a);
        auto b=std::make_unique<Measure<T>>(f.y,f.sy,n,team,mem.ranks,mem.cache);
        y.plan(*b);
        swap=y.spread>x.spread;
        if(swap){std::swap(x,y);std::swap(a,b);}
        scale=max(x.p95-x.p05,y.p95-y.p05);
        if(!(scale>0.)||!std::isfinite(scale))scale=max({x.width,y.width,1.});
        bool check_frame=false;
        auto survey=[&](const auto& support){
            original.iterate(support);
            room=original.gap*std::sqrt(D(n));
            x.close(*a,scale,room,false);y.close(*b,scale,room,false);
            D area=double(n)*original.gap*original.gap;
            check_frame=x.height*y.height>256.*max(area,1e-30);
            if(check_frame)frame=original.finish(support,&x,&y);
            else original.finish(support);
            rank_space=x.shifts->data.next()+y.shifts->data.next();
            rank_load=a->stats.source_load+b->stats.source_load+a->bank->fetched.load()+b->bank->fetched.load();
        };
        // Maps account for at most one level, two offsets, a rank count,
        // a coarse lookup and a grouping ordinal per input support point.
        const L tables=32*(a->distinct+b->distinct);
        if(tables<=mem.maps){
            Levels u(*a,x,scale),v(*b,y,scale);
            if(u.largest<=mem.block){
                compact=true;
                Arena::Scope hold(scratch);
                const L cache=max<L>(0,mem.records-tables);
                auto read=[&](L lo,L hi,auto load){normalized<T>(f,lo,hi,load);};
                Compact joint(scratch,team,n,mem.block,cache,mem.order,u,v,read);
                stripes=L(joint.stripes.size());retained_bytes=4*joint.rows.keep;
                survey(joint);
            }
        }
        if(!compact){
            Arena::Scope hold(scratch);
            Wide joint(scratch,n,mem.order);
            normalized<T>(f,0,n,[&](XY p){joint.add(p);});
            joint.seal();survey(joint);
        }
        // The rank dictionaries are optional lossless storage. If either
        // is too large, the file contains the literal pair of float bits.
        if(mem.levels&&(a->distinct+b->distinct+2)<=mem.levels){
            auto capture=[](const Measure<T>& src,const Axis& axis,vector<D>& out){
                out.reserve(src.distinct+1);Axis::Read read(axis);
                src.visit(false,[&](D raw,L){
                    const D coord=read(raw);
                    if(out.empty()||key(out.back())!=key(coord))out.push_back(coord);
                });
            };
            capture(*a,x,horizontals);capture(*b,y,verticals);
        }
        a.reset();b.reset();
        D width=x.height,height=y.height;
        if(check_frame&&original.neighbors>=32){
            require(!frame.empty(),"empty glass frame");
            frame.enlarge(room);
            L inside=0;Bounds actual;
            closed<T>(f,0,n,[&](L,XY p){if(frame.holds(p)){++inside;actual.see(p);}});
            if(inside>=32&&inside<n){
                cropped=true;kept=inside;origin=actual.small;
                width=actual.large.x-origin.x;height=actual.large.y-origin.y;
                Arena::Scope hold(scratch);
                Wide translated(scratch,kept,mem.order);
                each<T>(f,0,n,[&](L,XY q,bool kept_row){if(kept_row)translated.add(q);});
                translated.seal();require(translated.n==kept,"glass recrop conservation");
                limited.iterate(translated);limited.finish(translated);
            }
        }
        auto& used=cropped?limited:original;
        lx=D(F(width));ly=D(F(height));
        D box=std::sqrt(max(lx*ly,1e-30)/D(kept));
        gap=max({used.gap,used.even/16.,box/64.});
        side=max({4.*gap,used.even,box/4.});
        require(std::isfinite(side)&&side>0&&lx/side<0x1p63&&ly/side<0x1p63,"grid extent");
        nx=L(lx/side)+1;ny=L(ly/side)+1;
    }
};
} // namespace septum_stream
