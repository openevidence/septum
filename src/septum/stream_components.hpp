#pragma once
#include "stream_cut.hpp"
#include "stream_cache.hpp"

namespace septum_stream::cut {
struct Part {
    I parent=0,name=0;
    L up=0,down=0,no=0,outline=0;
};
using Feature=array<D,3>;

// A temporary name is born exactly where a selected site has neither a
// selected northern neighbor nor a selected western neighbor. Such names
// can merge only into an earlier name. A reverse pass accumulates counts,
// then a forward pass is already in order of first site in each component.
struct Components {
    const Plane<B>& code;
    Memory& mem;
    const Shape g;
    const L block;
    explicit Components(const Plane<B>& surface,Memory& m):code(surface),mem(m),g(surface.size),block(min<L>(g.w,row_block)){}
    L count(){
        vector<B> a(block),b(block);L result=0;
        for(I r=0;r<g.h;++r){
            B prior=empty;
            for(L at=L(r)*g.w,end=at+g.w;at<end;at+=block){
                L n=min(block,end-at);const B* p=code.direct?code.direct+at:a.data();
                const B* prev=code.direct&&r?p-g.w:b.data();
                if(!code.direct){code.fetch(a.data(),at,n);if(r)code.fetch(b.data(),at-g.w,n);}
                if(!r)std::fill_n(b.data(),n,empty);
                result+=L((prior>=off)&(p[0]<off)&(prev[0]>=off));
                for(L j=1;j<n;++j)result+=L((p[j-1]>=off)&(p[j]<off)&(prev[j]>=off));
                prior=p[n-1];
            }
        }
        return result;
    }
    template<class Table>static I find(Table& a,I k){
        for(;;){
            const I p=a[k].parent;
            if(p==k)return k;
            const I q=a[p].parent;
            if(p==q)return p;
            a[k].parent=q;k=q;
        }
    }
    template<class Table,class Sink>void scan(Table& labels,I total,Plane<I>* save,Sink& sink){
        Plane<I> prior(mem,Shape(1,g.w));
        vector<I> top(block),run(block);vector<B> data(block);
        I tail=0;
        for(I r=0;r<g.h;++r){
            I side=-1;
            for(L c=0;c<g.w;c+=block){
                const L n=min(block,g.w-c),at=L(r)*g.w+c;
                const B* p=code.direct?code.direct+at:data.data();
                if(!code.direct)code.fetch(data.data(),at,n);
                if(r)prior.fetch(top.data(),c,n);else std::fill_n(top.data(),n,-1);
                for(L j=0;j<n;++j){
                    const B z=p[j];I north=top[j];
                    if(z<off){
                        I next=max(side,north);
                        if(next<=0){next=++tail;check(tail<=total);labels[next].parent=next;}
                        else if(side>0&&north>0&&side!=north){
                            I a=find(labels,side),b=find(labels,north);
                            next=min(a,b);if(a!=b)labels[max(a,b)].parent=next;
                        }
                        Part& q=labels[next];q.up+=z%5;q.down+=(z/5)%5;q.no+=z/25;
                        q.outline+=(north==0)+(side==0);side=next;
                    }else if(z==off){
                        if(side>0)++labels[side].outline;
                        if(north>0)++labels[north].outline;
                        side=0;
                    }else side=-1;
                    top[j]=side;if(save)run[j]=max(0,side);
                }
                if(r+1<g.h)prior.store(top.data(),c,n);
                if(save)save->store(run.data(),at,n);
            }
        }
        check(tail==total);I unique=0;
        for(I i=tail;i>0;--i){
            const Part a=labels[i];check(a.parent>0&&a.parent<=i);
            if(a.parent==i)++unique;
            else{
                Part& b=labels[a.parent];b.up+=a.up;b.down+=a.down;b.no+=a.no;b.outline+=a.outline;
            }
        }
        sink.begin(1+L(unique),g);sink.add({});
        I named=0;
        for(I i=1;i<=tail;++i){
            const Part q=labels[i];
            if(q.parent==i){
                labels[i].name=++named;
                sink.add({D(min(q.up,q.down)),D(q.no),D(q.outline)});
            }else{
                I name=labels[q.parent].name;labels[i].name=name;
            }
        }
        check(named==unique);
        if(save){
            run.resize(min<L>(row_block,g.n));
            for(L first=0;first<g.n;first+=L(run.size())){
                L n=min<L>(g.n-first,run.size());save->fetch(run.data(),first,n);
                for(L j=0;j<n;++j)if(run[j])run[j]=labels[run[j]].name;
                sink.write(run.data(),first,n);
            }
        }
        sink.finish();
    }
    template<class Sink>void run(bool save,Sink& sink){
        Arena::Scope hold(mem.scratch);
        const L n=count();check(n<INT32_MAX);
        std::unique_ptr<Plane<I>> stamp;
        if(save)stamp=std::make_unique<Plane<I>>(mem,g);
        const L available=max<L>(0,mem.limit.space-mem.live);
        auto cap=min(available/2,L(sizeof(Part))*(n+1));
        Space room(mem);check(room.reserve(cap));
        Paged<Part> labels(mem.scratch,n+1,cap);
        if(labels.direct){Part* table=labels.data();scan(table,I(n),stamp.get(),sink);}
        else scan(labels,I(n),stamp.get(),sink);
    }
};

inline Price quantize(D positive,D negative,D unit,I beta){
    Price prices{};
    for(I a=0;a<=4;++a)for(I b=0;a+b<=4;++b)for(I n=0;a+b+n<=4;++n){
        const D p=std::nearbyint((positive*D(a+b)+negative*D(n))*unit);
        require(std::isfinite(p)&&std::abs(p)+4*L(beta)<=INT16_MAX,"cut score exceeds narrow word");
        prices[a+5*b+25*n]=S(p);
    }
    return prices;
}
} // namespace septum_stream::cut
