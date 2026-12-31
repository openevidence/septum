#pragma once
#include <queue>
#include "stream_pages.hpp"
namespace septum_stream {

// File space belongs to a call. An inner pass can reuse its extents as soon
// as its last reader completes. Only the owner changes the allocator.
struct Arena {
    const int file;
    L next=0,high=0;
    std::atomic<L> read{0},written{0};
    explicit Arena(int fd):file(fd){}
    L book(L bytes){
        require(bytes>=0&&next<=INT64_MAX-bytes,"spill size overflow");
        const L at=next;next+=bytes;high=max(high,next);return at;
    }
    void send(const void* p,L n,L at){write_bytes(file,p,n,at);written.fetch_add(n,std::memory_order_relaxed);}
    void fetch(void* p,L n,L at){read_bytes(file,p,n,at);read.fetch_add(n,std::memory_order_relaxed);}
    struct Scope {
        Arena& owner;const L initial;
        explicit Scope(Arena& a):owner(a),initial(a.next){}
        ~Scope(){
            const L hi=owner.next;
            if(hi-initial>=(1LL<<20)){
                punch_dead_extent(owner.file,initial,hi);
                evict_clean(owner.file,initial,hi-initial);
            }
            owner.next=initial;
        }
    };
};

template<class T>struct Array {
    static_assert(std::is_trivially_copyable_v<T>);
    static constexpr L size=sizeof(T);
    Arena& arena;
    const L n,keep,offset;
    Raw<T> head;
    Array(Arena& a,L length,L capacity):arena(a),n(length),keep(min(length,capacity/size)),
        offset(a.book((n-keep)*size)),head(local_array<T>(keep)){}
    void store(L at,const T* p,L m){
        require(at>=0&&m>=0&&at<=n-m,"invalid array write");
        const L b=std::clamp<L>(keep-at,0,m);
        if(b)std::memcpy(head.get()+at,p,b*size);
        if(m>b)arena.send(p+b,(m-b)*size,offset+(at+b-keep)*size);
    }
    void load(L at,T* p,L m)const{
        require(at>=0&&m>=0&&at<=n-m,"invalid array read");
        const L b=std::clamp<L>(keep-at,0,m);
        if(b)std::memcpy(p,head.get()+at,b*size);
        if(m>b)arena.fetch(p+b,(m-b)*size,offset+(at+b-keep)*size);
    }
    struct Reader {
        static constexpr L chunk=(1<<18)/size;
        const Array& a;
        L lo=0,hi=0;
        Raw<T> page;
        explicit Reader(const Array& ar):a(ar){if(a.n>a.keep)page=local_array<T>(chunk);}
        const T& operator[](L j){
            if(j<a.keep)return a.head[j];
            if(j<lo||j>=hi){lo=j;hi=min(j+chunk,a.n);a.load(lo,page.get(),hi-lo);}
            return page[j-lo];
        }
    };
};

// General exact order for wide records. Each immutable run is sorted by the
// full key; a repeated scan starts each run at zero. Stable order for tied
// records, where needed, is expressed as a final source ordinal in the key.
template<class T,class Less=std::less<T>>class Runs {
    static_assert(std::is_trivially_copyable_v<T>);
    static constexpr L size=sizeof(T),page=max<L>(1,(1<<14)/size);
    struct Extent {L at,n;};
    struct Cursor {L left,at,i=0,n=0;T* ring;};
    Arena& arena;
    L cap,used=0,total=0;
    Less less;
    vector<Extent> files;
    Raw<T> buffer;
    bool ready=false;
    void spill(){
        if(!used)return;
        std::sort(buffer.get(),buffer.get()+used,less);
        L at=arena.book(used*size);arena.send(buffer.get(),used*size,at);
        files.push_back({at,used});used=0;
    }
public:
    Runs(Arena& a,L max_count,L memory=32LL<<20,Less order=Less{}):arena(a),
        cap(max<L>(1,min<L>(max_count,memory/size))),less(order),buffer(local_array<T>(cap)){}
    L count()const{return total;}
    L runs()const{return L(files.size());}
    void add(const T& t){
        require(!ready,"order already sealed");
        if(used==cap)spill();
        buffer[used++]=t;++total;
    }
    void finish(){
        if(!files.empty()){spill();buffer.reset();}
        else std::sort(buffer.get(),buffer.get()+used,less);
        ready=true;
    }
    template<class Fn>void visit(Fn fn)const{
        require(ready,"incomplete record order");
        if(files.empty()){
            for(L i=0;i<used;++i)fn(buffer[i]);
            return;
        }
        L m=L(files.size());
        Raw<T> ring(local_array<T>(m*page));
        vector<Cursor> cursors;
        cursors.reserve(size_t(m));
        auto after=[&](L a,L b){
            const Cursor& x=cursors[a];const Cursor& y=cursors[b];
            return less(y.ring[y.i],x.ring[x.i]);
        };
        std::priority_queue<L,vector<L>,decltype(after)> heap(after);
        auto advance=[&](L j){
            auto& c=cursors[j];
            if(c.i==c.n){
                if(!c.left)return;
                c.n=min(c.left,page);c.i=0;
                arena.fetch(c.ring,c.n*size,c.at);
                c.left-=c.n;c.at+=c.n*size;
            }
            heap.push(j);
        };
        for(L j=0;j<m;++j){
            cursors.push_back({files[j].n,files[j].at,0,0,ring.get()+j*page});
            advance(j);
        }
        L seen=0;
        while(!heap.empty()){
            L j=heap.top();heap.pop();auto& c=cursors[j];
            fn(c.ring[c.i++]);++seen;advance(j);
        }
        require(seen==total,"incomplete ordered traversal");
    }
};
} // namespace septum_stream
