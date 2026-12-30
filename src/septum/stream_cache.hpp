#pragma once
#include "stream_columns.hpp"

namespace septum_stream {
// A borrowed block survives exactly one worker traversal. Unlike a heap,
// the live maximum belongs to a single concrete scratch object and all
// pages are returned before the next phase starts.
template<class T>struct Pass {
    Raw<T> owner;
    L bound=0;
    T* acquire(L n,L maximum,bool clear){
        require(n>=0&&n<=maximum,"worker storage outside lease");
        if(n>bound){
            owner.reset();bound=min(maximum,L(std::bit_ceil(Q(n))));
            owner=local_array<T>(bound);
        }
        if(clear&&n)std::fill_n(owner.get(),n,T{});
        return owner.get();
    }
};

// A bounded random-access array. Its only writes are to the job's scratch
// extent. A returned reference expires at the next element lookup.
// Small arrays have no cache and can be filled by disjoint writers.
template<class T>class Paged {
    static_assert(std::is_trivially_copyable_v<T> && sizeof(T)<=4096);
    static constexpr L page=4096/sizeof(T);
    struct Link {I prev,next;L base;};
    vector<I> directory;
    vector<Link> links;
    I first=-1,last=-1;
    Raw<T> space;
    T* base=nullptr;
    Column disk;
    T& miss(L i){
        const L block=i/page;
        I k=directory[block];
        if(k<0){
            k=last;
            const L old=links[k].base;
            const L at=block*page;
            T* p=space.get()+k*page;
            if(old>=0){disk.write(p,old,min(page,n-old));directory[old/page]=-1;}
            disk.read(p,at,min(page,n-at));
            links[k].base=at;directory[block]=k;
        }
        if(first!=k){
            I left=links[k].prev,right=links[k].next;
            links[left].next=right;
            if(right>=0)links[right].prev=left;else last=left;
            links[k].next=first;links[k].prev=-1;links[first].prev=k;first=k;
        }
        return space[k*page+i%page];
    }
public:
    const L n;
    const bool direct;
    Paged(Arena& arena,L length,L memory,Pass<T>* reuse=nullptr,bool clear=true):n(length),direct(n<=memory/L(sizeof(T))){
        require(n>=0&&memory>=0,"invalid paging request");
        if(direct){
            if(reuse)base=reuse->acquire(n,memory/L(sizeof(T)),clear);
            else{
                if(clear)space=local_array<T,true>(size_t(n));else space=local_array<T>(size_t(n));
                base=space.get();
            }
            return;
        }
        const L slots=max<L>(1,memory/(page*sizeof(T)));
        const L count=(n+page-1)/page;
        require(slots<=INT32_MAX&&count<=INT32_MAX,"page directory outside supported range");
        disk.create(arena,n,sizeof(T));
        // Reclaimed temporary extents may contain an earlier array. Only
        // the last allocation is resized; all earlier extents stay live.
        if(::ftruncate(arena.file,disk.start)||::ftruncate(arena.file,arena.next))system_error();
        space=local_array<T>(slots*page);directory.assign(count,-1);
        links.resize(slots);
        for(I j=0;j<slots;++j)links[j]=Link{j-1,j+1<I(slots)?j+1:-1,-1};
        first=0;last=I(slots)-1;
    }
    T& operator[](L i){return direct?base[i]:miss(i);}
    T* data()noexcept{return base;}
};

// Read-only local search. Page addresses are a cache key, never an
// approximation to equality or to distance. Caller-supplied slot count
// changes rereads only. Interior columns may store compact unsigned codes.
class ReadCache {
    const Column& col;
    const L slots,rows;
    vector<B> data;
    vector<L> index;
public:
    ReadCache(const Column& c,L n,L bytes):col(c),slots(n),rows(max<L>(1,bytes/max(1,c.bytes))),
        data(n*rows*c.bytes),index(n,-1){require(n>0,"no cache lines");}
    const B* get(L i){
        L key=i/rows,slot=key%slots;
        B* p=data.data()+slot*rows*col.bytes;
        if(index[slot]!=key){
            const L start=key*rows;
            col.read(p,start,min(rows,col.n-start));index[slot]=key;
        }
        return p+(i%rows)*col.bytes;
    }
    Q operator[](L i){return load_code(get(i),col.bytes);}
};

// Offsets of all squares in the current y interval. A sweep along x
// reuses these offsets just as it reuses the points themselves. A band
// wider than the byte lease uses tagged pages, not a sequential cursor
// that rereads the entire directory for every single tile.
struct BandStarts {
    const Column& starts;
    const L bytes;
    Pass<I> rows;
    std::unique_ptr<ReadCache> pages;
    I* index=nullptr;
    L begin=0,end=0;
    BandStarts(const Field& f,L budget):starts(f.cells),bytes(budget){}
    void focus(L lo,L hi){
        require(lo>=0&&hi>=lo&&hi<starts.n,"invalid directory band");
        begin=lo;end=hi+1;
        if(end-begin<=bytes/4){
            pages.reset();index=rows.acquire(end-begin,bytes/4,false);starts.read(index,begin,end-begin);
        }else{
            index=nullptr;rows.owner.reset();rows.bound=0;
            if(!pages)pages=std::make_unique<ReadCache>(starts,max<L>(1,bytes/4096),4096);
        }
    }
    I offset(L j){
        require(j>=begin&&j<end,"square outside band");
        return index?index[j-begin]:load_word<I>(pages->get(j));
    }
};
} // namespace septum_stream
