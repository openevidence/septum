#pragma once
#include "stream_cache.hpp"
#include <fcntl.h>

namespace septum_stream::atlas {
// Files are opened and unlinked by the caller. Hold an independent file
// reference until the final view goes away. A view never retains a path.
struct Book {
    Arena area;
    explicit Book(int fd):area(::fcntl(fd,F_DUPFD_CLOEXEC,0)){
        if(area.file<0)system_error();
    }
    Book(const Book&)=delete;
    ~Book(){::close(area.file);}
};
using File=std::shared_ptr<Book>;
inline File lease(int fd){Files check;check.check(fd,0);return std::make_shared<Book>(fd);}

// The outstanding masks of every compartment share one memory allowance.
// The rest are read on demand from an immutable bit or ordered-key column.
struct Pool {L left=16LL<<20;};
using Budget=std::shared_ptr<Pool>;
struct Mask;
using Cover=std::shared_ptr<Mask>;
using Layer=std::pair<Cover,D>;
using Layers=vector<Layer>;
struct Mask {
    const File book;
    const Budget pool;
    const L h,w,z;
    bool sparse=false;
    Column payload;
    L used=0;
    vector<Q> cache;
    Mask(File src,Budget shared,L rows,L cols,L depth):book(src),pool(shared),h(rows),w(cols),z(depth){
        require(h>0&&w>0&&z>0&&h<=INT64_MAX/w/z,"invalid mask dimensions");
    }
    Mask(const Mask&)=delete;
    ~Mask(){pool->left+=L(cache.size())*8;}
    void stage(){
        if(payload.n<=pool->left/8){
            cache.resize(payload.n);pool->left-=payload.n*8;
            payload.read(cache.data(),0,payload.n);
        }
    }
    template<class Read>void pack(Read get){
        require(z==1,"nonplanar bit mask");
        const L n=h*w,blocks=(n-1)/64+1;
        payload.create(book->area,blocks,8);vector<Q> words(min(blocks,row_block/64));
        vector<B> flags(min(n,row_block));
        for(L lo=0;lo<n;lo+=row_block){
            L k=min(row_block,n-lo),m=(k+63)/64;get(flags.data(),lo,k);
            std::fill_n(words.begin(),m,Q(0));
            for(L i=0;i<k;++i)if(flags[i]){words[i/64]|=Q(1)<<(i%64);++used;}
            payload.write(words.data(),lo/64,m);
        }
        stage();
    }
    void keys(Column indices){
        require(indices.file==&book->area&&indices.bytes==8,"invalid mask indices");
        sparse=true;payload=indices;used=payload.n;stage();
    }
    struct Lookup {
        const Mask& m;
        std::unique_ptr<ReadCache> file;
        explicit Lookup(const Mask& view,L space=1LL<<19):m(view){
            if(m.cache.empty()&&m.used)file=std::make_unique<ReadCache>(m.payload,max<L>(1,space/4096),4096);
        }
        Q word(L i)const{return file?(*file)[i]:m.cache[i];}
        bool test(L key)const{
            if(!m.used)return false;
            if(!m.sparse)return (word(key/64)>>(key%64))&1;
            L lo=0,hi=m.used;
            while(lo<hi){L mid=lo+(hi-lo)/2;L a=L(word(mid));if(key<a)hi=mid;else if(key>a)lo=mid+1;else return true;}
            return false;
        }
    };
};
inline Cover plane(const Cover& tissue,File src,Arena& temp){
    if(tissue->z==1)return tissue;
    require(tissue->sparse,"invalid depth support");
    Arena::Scope scope(temp);L n=tissue->used,hw=tissue->h*tissue->w;
    Cover target=std::make_shared<Mask>(src,tissue->pool,tissue->h,tissue->w,1);
    Runs<L> order(temp,n);vector<L> part(min(n,row_block));
    for(L lo=0;lo<n;lo+=row_block){
        L m=min(row_block,n-lo);tissue->payload.read(part.data(),lo,m);
        for(L j=0;j<m;++j)order.add(part[j]%hw);
    }
    order.finish();Column compact;compact.create(src->area,n,8);Column::Buffer<L> next(compact);
    L last=-1,count=0;
    order.visit([&](L key){if(last!=key){last=key;next.append(key);++count;}});
    next.finish(count);compact.n=count;target->keys(compact);return target;
}
struct Exclusion {
    const Layers& sheets;
    struct Reader {
        struct Check {
            Mask::Lookup lookup;
            D side;
            Check(const Layer& q,L bytes):lookup(*q.first,bytes),side(q.second){
                require(side>0.&&std::isfinite(side)&&q.first->z==1,"invalid exclusion sheet");
            }
        };
        vector<Check> all;
        explicit Reader(const Layers& layers){
            L n=layers.size();all.reserve(n);for(auto& l:layers)all.emplace_back(l,(1LL<<18)/n);
        }
        static L index(D d,L n){return !(d>0.)?0:d>=D(n-1)?n-1:L(d);}
        bool holds(D y,D x)const{
            for(const auto& a:all){
                auto& m=a.lookup.m;L i=index(y/a.side,m.h),j=index(x/a.side,m.w);
                if(a.lookup.test(i*m.w+j))return true;
            }
            return false;
        }
    };
    Reader local()const{return Reader(sheets);}
    template<class V>bool open(V& blocked,L y,L y1,L x,L x1,D side)const{
        blocked.assign((y1-y)*(x1-x),0);if(sheets.empty())return true;
        bool any=false;auto view=local();L k=0;
        for(L i=y;i<y1;++i)for(L j=x;j<x1;++j){
            bool covered=view.holds((D(i)+.5)*side,(D(j)+.5)*side);
            blocked[k++]=B(covered);any|=!covered;
        }
        return any;
    }
};
} // namespace septum_stream::atlas
