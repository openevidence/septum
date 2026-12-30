#pragma once
#include "stream_pyramid.hpp"
namespace septum_stream::cut {

// A work group owns whole pages throughout each dyadic join level. Within
// that level a page can only be dirty in the one cache which owns its task.
struct Activity {
    L roots=0,visits=0,augments=0,repairs=0,joins=0,drop=0,cancel=0,positive=0;
    L loads=0,dirty=0,stack=0;
    void add(const Activity& z){
        roots+=z.roots;visits+=z.visits;augments+=z.augments;repairs+=z.repairs;joins+=z.joins;
        drop+=z.drop;cancel+=z.cancel;positive+=z.positive;loads+=z.loads;dirty+=z.dirty;stack+=z.stack;
    }
};
struct Progress:Activity {
    Shape g;bool spilled=false;
    D init=0,seed=0,join=0,post=0;
    L selected=0,gain=0,occupied=0,possible=0,window=0;bool compact=false;
    explicit Progress(Shape size):g(size){}
};
struct Orphans {
    Column disk;
    vector<I> buffer;
    L begin=0,n=0,capacity=0;
    Activity& stats;
    Orphans(Column col,L limit,Activity& count):disk(col),buffer(min(col.n,limit/4)),capacity(L(buffer.size())),stats(count){}
    void start(Shape g,const Tile& t){
        check(!n);begin=L(t.row)*g.w+L(t.col)*t.h;
        capacity=min<L>(L(t.h)*t.w,buffer.size());
    }
    void push(I i){
        if(n&&n%capacity==0){disk.write(buffer.data(),begin+n-capacity,capacity);++stats.stack;}
        buffer[n++%capacity]=i;
    }
    I pop(){
        I value=buffer[--n%capacity];
        if(n&&n%capacity==0)disk.read(buffer.data(),begin+n-capacity,capacity);
        return value;
    }
};

template<class V>struct Direct {
    using Node=V;
    V* base;
    const V& see(I i)const noexcept{return base[i];}
    V& edit(I i)const noexcept{return base[i];}
};

// Exact quotient of any nonnegative 31-bit coordinate. The reciprocal is
// rounded down, so the error in floor(x/d) is less than one prior to
// rounding. There is at most one correction, including at d=1.
struct Divisor {
    I d=1;
    uint64_t inv=1ULL<<32;
    explicit Divisor(I width=1):d(width),inv((1ULL<<32)/U(width)){}
    I split(I i)const noexcept{
        I q=I((U(i)*inv)>>32);
        return q+(i-q*d>=d);
    }
};

template<class V>struct State {
    static_assert(std::is_trivially_copyable_v<V>);
    Space room,catalog,bank;
    const Shape g;
    const I tile;
    Raw<V> nodes,packed;
    Column values,stack;
    I ph=0,pw=0,h=0,w=0;
    L cells=0,bytes=0,pages=0;
    Divisor width,vertical,horizontal;
    vector<I> rank;
    V blank;
    // A non-exposed pixel cannot carry flow. An aggregate may be
    // discarded only if its terminal and *all four* incident widths
    // vanish; an edge incoming from the preceding page still matters.
    template<class T>void scan(const Surface<T>& src){
        rank.resize(L(h)*w);
        room.mem.team.each(h,[&](L a,L b,int){
            for(L r=a;r<b;++r)for(I c=0;c<w;++c){
                const I y=I(r)*ph,x=c*pw;
                const I last=y+min(g.h-y,ph),end=x+min(g.w-x,pw);
                bool active=false;
                for(I i=y;i<last&&!active;++i){
                    if constexpr(std::is_same_v<T,Whole>){
                        const L row=L(i)*g.w;
                        auto at=[&](L col){return src.plane.at(row+col);};
                        active=x&&at(x-1).east;
                        for(I j=x;j<end&&!active;++j){
                            const Whole u=at(j);
                            active=u.value||u.east||u.south||(i==y&&i&&at(j-g.w).south);
                        }
                    }else{
                        const T* p=src.plane.direct+i*g.w;
                        for(I j=x;j<end&&!active;++j){
                            if constexpr(std::is_same_v<T,B>)active=p[j]!=empty;
                            else active=bool(p[j].seen);
                        }
                    }
                }
                rank[r*w+c]=active?1:0;
            }
        });
        for(I& v:rank)v=v?I(pages++):-1;
    }
    static I span(I tile){
        while(!(tile&1)&&L(tile)*tile*L(sizeof(V))>(1LL<<16))tile/=2;
        return tile;
    }
    static L page(Shape g,I tile){
        const I length=span(tile);
        return L(min(g.h,length))*min(g.w,length)*L(sizeof(V));
    }
    template<class T>explicit State(Memory& m,const Surface<T>& src):
        room(m),catalog(m),bank(m),g(src.size),tile(m.limit.edge),width(g.w){
        stack.create(m.scratch,g.n,sizeof(I));
        blank.reset(0);
        if(room.reserve(L(g.n)*sizeof(V))){nodes=local_array<V>(g.n);return;}
        // Approximately sixty-four KiB per page, rounded down to a
        // divisor of the seed edge. This is a physical transfer size.
        const I extent=span(tile);
        ph=min(g.h,extent);pw=min(g.w,extent);h=1+(g.h-1)/ph;w=1+(g.w-1)/pw;
        horizontal=Divisor(pw);vertical=Divisor(ph);
        cells=L(ph)*pw;bytes=cells*L(sizeof(V));
        require(bytes*2<=m.limit.cache,"cut cache cannot hold two pages");
        const L all=L(h)*w;
        if(src.plane.direct&&catalog.reserve(all*L(sizeof(I))))scan(src);
        else pages=all;
        if(pages&&bank.reserve(bytes*pages))packed=local_array<V>(cells*pages);
        else if(pages)values.create(m.scratch,cells*pages,sizeof(V));
    }
    L window()const noexcept{
        // One pair of transfer pages is necessary even for a completely
        // external graph. Larger caches borrow only idle resident space.
        const auto& m=room.mem;
        return max(2*bytes,min(m.limit.cache,m.limit.space-m.live));
    }
    L slot(L p)const noexcept{return rank.empty()?p:L(rank[p]);}
    L id(I y,I x)const noexcept{return slot(L(y/ph)*w+x/pw);}
    struct Address {L page;I item;};
    Address locate(I i)const noexcept{
        const I y=width.split(i),x=i-y*g.w;
        const I a=vertical.split(y),b=horizontal.split(x);
        return {slot(L(a)*w+b),(y-a*ph)*pw+(x-b*pw)};
    }
    bool needed(const Tile& t)const noexcept{
        if(rank.empty())return true;
        for(I y=0;y<t.h;y+=ph)for(I x=0;x<t.w;x+=pw)
            if(id(t.row+y,t.col+x)>=0)return true;
        return false;
    }
    // Parent links are compass directions; no queue member crosses from a
    // tile into another address space until its local search has drained.
    void seal(const Tile& t,const V* base,I stride,vector<V>& page){
        if(!packed)page.resize(cells);
        for(I y=0;y<t.h;y+=ph)for(I x=0;x<t.w;x+=pw){
            const L p=id(t.row+y,t.col+x);if(p<0)continue;
            const I rows=min(ph,t.h-y),cols=min(pw,t.w-x);
            V* dst=packed?packed.get()+p*cells:page.data();
            if(rows!=ph||cols!=pw)std::fill_n(dst,cells,blank);
            for(I j=0;j<rows;++j)std::copy_n(base+(y+j)*stride+x,cols,dst+j*pw);
            if(!packed)values.write(dst,p*cells,cells);
        }
    }
    void load(const Tile& t,V* base,I stride,vector<V>& page)const{
        if(!packed)page.resize(cells);
        for(I y=0;y<t.h;y+=ph)for(I x=0;x<t.w;x+=pw){
            const I rows=min(ph,t.h-y),cols=min(pw,t.w-x);
            const L p=id(t.row+y,t.col+x);
            if(p<0){
                for(I j=0;j<rows;++j)std::fill_n(base+(y+j)*stride+x,cols,blank);
                continue;
            }
            if(!packed)values.read(page.data(),p*cells,cells);
            const V* src=packed?packed.get()+p*cells:page.data();
            for(I j=0;j<rows;++j)std::copy_n(src+j*pw,cols,base+(y+j)*stride+x);
        }
    }
};

template<class V>struct Compact {
    using Node=V;
    const State<V>& store;
    const V& see(I i)const noexcept{
        auto a=store.locate(i);
        if(a.page<0)return store.blank;
        return store.packed[a.page*store.cells+a.item];
    }
    V& edit(I i){
        auto a=store.locate(i);check(a.page>=0);
        return store.packed[a.page*store.cells+a.item];
    }
};

// A reference expires at the next access. The residual forest copies
// scalar values across lookups, including when an augmentation changes pages.
template<class V,class Store=State<V>>class Cached {
    struct Slot {L page=-1;uint64_t touched=0;bool dirty=false;};
    const Store& store;
    Activity& stats;
    const L buckets;
    vector<Slot> table;
    Raw<V> data;
    uint64_t now=0;
    V* ptr(Slot& t){return data.get()+(&t-table.data())*store.cells;}
    void write(Slot& t){
        if(t.dirty){store.values.write(ptr(t),t.page*store.cells,store.cells);t.dirty=false;++stats.dirty;}
    }
    Slot& pull(L page){
        uint64_t q=uint64_t(page);q^=q>>16;q*=0x9e3779b97f4a7c15ULL;q^=q>>32;
        L h=2*L(q%uint64_t(buckets));
        Slot& a=table[h];Slot& b=table[h+1];
        Slot& t=a.page==page?a:b.page==page?b:a.touched<=b.touched?a:b;
        t.touched=++now;
        if(t.page!=page){
            write(t);t.page=page;store.values.read(ptr(t),page*store.cells,store.cells);++stats.loads;
        }
        return t;
    }
public:
    using Node=V;
    Cached(const Store& state,Activity& counter,L bytes):store(state),stats(counter),
        buckets(max<L>(1,min<L>(state.pages,bytes/state.bytes)/2)),
        table(2*buckets),data(local_array<V>(2*buckets*state.cells)){}
    const V& see(I i){
        auto a=store.locate(i);if(a.page<0)return store.blank;
        return ptr(pull(a.page))[a.item];
    }
    V& edit(I i){
        auto a=store.locate(i);check(a.page>=0);
        Slot& t=pull(a.page);t.dirty=true;return ptr(t)[a.item];
    }
    void flush(){for(auto& item:table)write(item);}
};
} // namespace septum_stream::cut
