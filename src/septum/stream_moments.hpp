#pragma once
#include "stream_signal.hpp"

namespace septum_stream::signal {
// A reduction is a set of disjoint page-sized vectors. Every molecular
// event contributes once to one scalar. Partial sums are integers; a page
// can move to its final destination before or after any other producer.
struct Reductions {
    static constexpr L span=4096/sizeof(Z);
    struct Owner {
        std::mutex lock;
        L merged=0,collisions=0;
    };
    const L count,segments,workers,slots;
    Array<Z> data;
    vector<B> active;
    std::unique_ptr<Owner[]> owners;
    Reductions(Arena& scratch,L n,L bytes,L threads):count(n),segments((n+span-1)/span),workers(threads),
        slots(max<L>(1,min(segments,bytes/2/L(sizeof(Z))/span/threads))),
        data(scratch,n,bytes/2),active(segments),owners(new Owner[threads]){}
    void reset(){std::fill(active.begin(),active.end(),B(0));}
    L extent(L page)const noexcept{return min(span,count-page*span);}
    void merge(L page,Z* block){
        Owner& o=owners[page%workers];std::lock_guard<std::mutex> guard(o.lock);
        const L at=page*span,n=extent(page);
        if(active[page]){
            if(at+n<=data.keep){
                Z* to=data.head.get()+at;
                for(L i=0;i<n;++i)to[i]+=block[i];
            }else{
                Z old[span];data.load(at,old,n);
                for(L i=0;i<n;++i)block[i]+=old[i];
                data.store(at,block,n);
            }
            ++o.collisions;
        }else{
            data.store(at,block,n);active[page]=1;
        }
        ++o.merged;
    }
    // Only called after all producers have closed. A key absent from this
    // round must not see any value from a previous round or scratch owner.
    void read(L page,Z* out)const{
        const L n=extent(page);
        if(active[page])data.load(page*span,out,n);else std::fill_n(out,n,Z(0));
    }
    struct Add {
        Reductions& table;
        Raw<Z> cells;
        vector<L> tags;
        explicit Add(Reductions& sums):table(sums),cells(local_array<Z>(table.slots*span)),tags(table.slots,-1){}
        void put(L index,Z value){
            const L page=index/span,slot=page%table.slots;
            Z* z=cells.get()+slot*span;
            if(tags[slot]!=page){
                if(tags[slot]>=0)table.merge(tags[slot],z);
                tags[slot]=page;std::fill_n(z,span,Z(0));
            }
            z[index%span]+=value;
        }
        void close(){
            for(L j=0;j<table.slots;++j)if(tags[j]>=0){
                table.merge(tags[j],cells.get()+j*span);tags[j]=-1;
            }
        }
    };
};
} // namespace septum_stream::signal
