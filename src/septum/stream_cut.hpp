#pragma once
#include "stream_forest.hpp"

namespace septum_stream::cut {

template<class T,class V=Vertex<T>>struct Solve {
    using Mass=typename V::Mass;
    using Source=Surface<T>;
    using Parent=std::conditional_t<V::base,ShortFlux,Flux>;
    using W=std::conditional_t<std::is_same_v<T,B>,I,L>;
    const Source& input;
    Memory& mem;
    const Shape g;
    I beta,edge,lanes;
    State<V> state;
    vector<Activity> work;
    Progress& trace;
    Solve(const Source& src,Memory& memory,I price,Progress& account,I count):
        input(src),mem(memory),g(src.size),beta(price),edge(memory.limit.edge),lanes(count),state(mem,src),
        work(memory.team.size()),trace(account){
        trace.compact=bool(state.packed);trace.spilled=state.pages&&!state.nodes&&!state.packed;
        trace.occupied=state.pages;trace.possible=L(state.h)*state.w;
        trace.window=trace.spilled?state.window():0;
    }
    I share(I amount,I first,I last)const noexcept{
        if(!first)return 0;
        if(!last)return amount;
        if constexpr(V::base)return amount/2;
        else return I((L(amount)*first)/(first+last));
    }
    // For each physical face split in the same order on both sides. The
    // lower-indexed edge gets truncation towards zero on both sides.
    template<bool audit>void seed(const Tile& t,I y,I x,I idx,I w,const typename Source::Read& src,
        const typename Plane<Parent>::View& parent,Forest<Direct<V>>& job){
        const I v=y/2,u=x/2;
        const I flow[4]={parent(v,u)[0],x?-parent(v,u-1)[0]:0,parent(v,u)[1],y?-parent(v-1,u)[1]:0};
        Whole q[]={src.get(y,x),src.get(y,x+1),src.get(y+1,x+1),src.get(y+1,x)};
        Four<I> first={q[1].east,src.get(y,x-1).east,q[3].south,src.get(y-1,x).south};
        Four<I> last={q[2].east,src.get(y+1,x-1).east,q[2].south,src.get(y-1,x+1).south};
        constexpr I a[4]={1,0,3,0},b[4]={2,3,2,1},direction[4]={0,2,1,3};
        Four<W> p={W(q[0].value),W(q[1].value),W(q[2].value),W(q[3].value)};
        Four<W> c={W(beta*q[0].east),W(beta*q[1].south),W(beta*q[3].east),W(beta*q[0].south)};
        I f[4],h[4];
        for(I d=0;d<4;++d){
            f[d]=share(flow[d],first[d],last[d]);h[d]=flow[d]-f[d];
            if constexpr(audit)check(std::abs(f[d])<=first[d]*beta&&std::abs(h[d])<=last[d]*beta);
            p[a[d]]-=f[d];p[b[d]]-=h[d];
        }
        auto within=cycle(p,c);
        if constexpr(audit)certify_cycle(p,c,within);
        V* block[4]{};
        for(I j=0;j<4;++j){
            I row=I(j>=2),col=I(j==1||j==2),prev=(j+3)&3;
            if(y+row>=g.h||x+col>=g.w)continue;
            const I k=idx+w*row+col;
            auto& node=job.grid.edit(k);block[j]=&node;
            W e=p[j]-within[j]+within[prev];
            if constexpr(audit)check(e>=std::numeric_limits<Mass>::min()&&e<=std::numeric_limits<Mass>::max());
            node.reset(Mass(e));
            node.link(direction[j],I(c[j]),I(within[j]),false);
            node.link(direction[prev]^1,I(c[prev]),-I(within[prev]),false);
            if(e){job.push(k);++job.stats.roots;job.stats.positive+=max<W>(0,e);}
        }
        const bool sealed[4]={L(x)+2>=t.right(),x==t.col,L(y)+2>=t.bottom(),y==t.row};
        for(I d=0;d<4;++d){
            if(block[a[d]])block[a[d]]->link(d,beta*first[d],f[d],sealed[d]);
            if(block[b[d]])block[b[d]]->link(d,beta*last[d],h[d],sealed[d]);
        }
    }
    template<class Fn>void tasks(L rows,L cols,I workers,Fn run){
        const L ny=(g.h-1)/rows+1,nx=(g.w-1)/cols+1;
        std::atomic<L> next{0};
        mem.team.each(min<L>(nx*ny,workers),[&](L,L,int k){
            run(k,[&](auto one){
                for(L j;(j=next.fetch_add(1,std::memory_order_relaxed))<nx*ny;){
                    const I top=I((j/nx)*rows),left=I((j%nx)*cols);
                    Tile t{top,left,I(min<L>(g.h-top,rows)),I(min<L>(g.w-left,cols))};
                    one(t);
                }
            });
        });
    }
    template<bool audit>void project(const Plane<Parent>& flux){
        auto start=Time::now();
        tasks(edge,edge,lanes,[&](int k,auto each){
            typename Source::Read src(input);
            typename Plane<Parent>::View upper(flux);
            Orphans orphans(state.stack,mem.limit.orphans,work[k]);
            vector<V> page;Raw<V> local;
            const I w=state.nodes?g.w:min(g.w,edge);
            if(!state.nodes)local=local_array<V>(min(g.h,edge)*w);
            Direct<V> raw{state.nodes?state.nodes.get():local.get()};
            Forest<Direct<V>> job(raw,w,beta,orphans);
            each([&](const Tile& t){
                if(!state.needed(t))return;
                orphans.start(g,t);
                src.cover(t);upper.cover(t.row/2-1,t.col/2-1,(t.h+1)/2+1,(t.w+1)/2+1);
                const I index=state.nodes?t.row*g.w+t.col:0;
                for(I y=0;y<t.h;y+=2)for(I x=0;x<t.w;x+=2)
                    seed<audit>(t,t.row+y,t.col+x,index+y*w+x,w,src,upper,job);
                job.settle();
                if(!state.nodes)state.seal(t,raw.base,w,page);
            });
        });
        trace.seed=elapsed(start);
    }
    void join(){
        auto start=Time::now();
        for(L h=edge,w=edge;h<g.h||w<g.w;){
            const bool down=h==w;
            if(down)h*=2;else w*=2;
            const L count=I((g.h-1)/h+1)*L((g.w-1)/w+1);
            L nt=min<L>(count,lanes);
            if(trace.spilled)nt=min(nt,max<L>(1,trace.window/(2*state.bytes)));
            tasks(h,w,I(nt),[&](int k,auto each){
                auto weld=[&](auto& raw){
                    using Access=std::remove_reference_t<decltype(raw)>;
                    Orphans orphans(state.stack,mem.limit.orphans,work[k]);
                    Forest<Access> job(raw,g.w,beta,orphans);
                    each([&](const Tile& t){
                        orphans.start(g,t);
                        if(down){
                            if(h/2<t.h){I base=(t.row+I(h/2)-1)*g.w;for(I x=t.col;x<t.right();++x)job.expose(base+x,2);}
                        }else if(w/2<t.w){
                            I x=t.col+I(w/2)-1;for(I y=t.row;y<t.bottom();++y)job.expose(y*g.w+x,0);
                        }
                        job.settle();
                    });
                };
                if(state.nodes){Direct<V> raw{state.nodes.get()};weld(raw);}
                else if(trace.spilled){Cached<V> raw(state,work[k],trace.window/nt);weld(raw);raw.flush();}
                else{Compact<V> raw{state};weld(raw);}
            });
        }
        for(auto& v:work)trace.add(v);
        mem.stats.loads+=trace.loads;mem.stats.dirty+=trace.dirty;
        trace.join=elapsed(start);
    }

    // An independently checkable optimality certificate. Every selected
    // vertex is rooted at strictly positive residual along strictly
    // descending ranks. No positive residual edge leaves that set. This
    // proves equality with the canonical positive-reachable cut, ties too.
    void prove(){
        Activity activity;Orphans orphans(state.stack,mem.limit.orphans,activity);
        auto inspect=[&](auto& raw){
            using Access=std::remove_reference_t<decltype(raw)>;
            Forest<Access> net(raw,g.w,beta,orphans);
            typename Source::Read src(input);
            L primal=0,dual=0,total=0;
            for(I y=0;y<g.h;++y)for(I x=0;x<g.w;){
                const I len=I(min<L>(g.w-x,row_block));
                src.cover({y,x,1,len});
                for(I j=x;j<x+len;++j){
                    const I k=y*g.w+j;const auto v=raw.see(k);const auto q=src.get(y,j);
                    const I side=v.side(),p=v.parent();
                    check(v.next==idle&&side>=-1&&side<=1&&v.rank()>=0);
                    if(!side)check(!v.excess()&&p==unset);
                    else if(p==root)check(side*L(v.excess())>0&&v.rank()==0);
                    else{
                        check(v.excess()==0&&p<4&&v.active(p)&&net.capacity(k,p,-side)>0);
                        const auto& parent=raw.see(k+net.step[p]);
                        check(parent.side()==side&&parent.rank()<v.rank());
                    }
                    const I faces[]={q.east,src.get(y,j-1).east,q.south,src.get(y-1,j).south};
                    if(side==1){primal+=q.value;++total;}
                    dual+=max<L>(0,v.excess());L unary=v.excess();
                    for(I d=0;d<4;++d){
                        I c=faces[d]*beta;
                        check(v.active(d)==bool(c)&&v.present(d)==bool(c));
                        if(!c)continue;
                        I other=k+net.step[d];check(U(other)<U(g.n));
                        I f=net.capacity(k,d,1),r=net.capacity(other,d^1,1);
                        check(f>=0&&r>=0&&L(f)+r==2*L(c));
                        unary+=c-f;
                        auto other_side=raw.see(other).side();
                        if(side==1&&other_side!=1){primal-=c;check(!f);}
                        if(side==-1&&other_side!=-1)check(!r);
                    }
                    check(unary==q.value);
                }
                x+=len;
            }
            check(primal==dual&&dual==trace.positive-trace.cancel);
            trace.selected=total;trace.gain=dual;
        };
        if(state.nodes){Direct<V> raw{state.nodes.get()};inspect(raw);}
        else if(trace.spilled){Cached<V> raw(state,activity,trace.window);inspect(raw);}
        else{Compact<V> raw{state};inspect(raw);}
    }
    template<class Payload>void output(Plane<Payload>& dst){
        tasks(edge,edge,lanes,[&](int,auto each){
            vector<V> page;
            Raw<V> local;
            const I w=state.nodes?g.w:min(g.w,edge);
            if(!state.nodes)local=local_array<V>(min(g.h,edge)*w);
            auto base=state.nodes?state.nodes.get():local.get();
            vector<Payload> line(min(g.w,edge));
            typename Source::Read src(input);
            each([&](const Tile& t){
                src.cover(t);
                if(!state.nodes)state.load(t,local.get(),w,page);
                const I start=t.row*g.w+t.col;
                const V* first=base+(state.nodes?start:0);
                for(I r=0;r<t.h;++r){
                    const V* row=first+r*w;
                    for(I c=0;c<t.w;++c){
                        if constexpr(V::base)line[c]=src.mark(t.row+r,t.col+c,row[c].side()==1);
                        else{
                            using Q=typename Payload::value_type;
                            const Whole q=src.get(t.row+r,t.col+c);
                            line[c]={Q(q.east*beta-row[c].cap[0]),Q(q.south*beta-row[c].cap[2])};
                        }
                    }
                    dst.store(line.data(),start+r*g.w,t.w);
                }
            });
        });
    }
    template<bool audit,class Payload>void run(const Plane<Parent>& prior,Plane<Payload>& result){
        project<audit>(prior);join();auto at=Time::now();
        if constexpr(audit)prove();
        output(result);trace.post=elapsed(at);
    }
};

// The residual bank, the hierarchy above it, and parallel transfer
// buffers all occupy memory at the same instant. Plan from their actual
// shapes before allocating any level. A smaller workspace changes the
// representation or concurrency, never the membership of a task.
struct Flight {
    Space staging;
    I workers=1;
    bool compact=false;
    L magnitude=0;
    template<class T>Flight(Memory& mem,const Surface<T>& src):staging(mem){
        const auto g=src.size;
        const L left=mem.limit.space-mem.live,edge=mem.limit.edge,nt=mem.team.size();
        auto count=[](Shape s,size_t width){return L(s.n)*L(width);};
        const L stack=min(count(g,sizeof(I)),mem.limit.orphans);
        const L line=min<L>(edge,g.w)*L(sizeof(Flux));
        L native=count(g,sizeof(Vertex<T>))+count(g.coarser(),sizeof(ShortFlux));
        L levels=0;
        for(Shape cur=g;cur.n>1;){
            Shape target=cur.coarser();
            levels+=count(target,sizeof(Whole));
            const L in=count(target.coarser(),sizeof(Flux));
            const L out=count(target,cur.n==g.n?sizeof(ShortFlux):sizeof(Flux));
            native=max(native,levels+in+out+count(target,sizeof(Vertex<Whole>)));
            cur=target;
        }
        // Direct reads require neither copies of neighborhoods nor local
        // vertices. A projection and output have disjoint lifetimes.
        L step=max(stack,line);
        compact=!src.plane.direct||native+nt*step>left;
        if(compact){
            magnitude=std::is_same_v<T,B>?L(1)<<15:L(1)<<31;
            auto box=[](Shape s,L rows,L cols,size_t width){
                return min<L>(s.h,rows)*min<L>(s.w,cols)*L(width);
            };
            for(Shape cur=g;;cur=cur.coarser()){
                const bool base=cur.n==g.n;
                const size_t input=base?sizeof(T):sizeof(Whole);
                const size_t vertex=base?sizeof(Vertex<T>):sizeof(Vertex<Whole>);
                // Every local tree is a whole tile. The aperture is its
                // one-site rim; the parent supplies the inbound half-faces.
                const L area=box(cur,edge,edge,vertex);
                const L source=box(cur,edge+2,edge+2,input);
                const L parent=box(cur.coarser(),edge/2+1,edge/2+1,sizeof(Flux));
                const L page=base?max(State<Vertex<T>>::page(cur,I(edge)),State<Pixel>::page(cur,I(edge)))
                                 :State<Vertex<Whole>>::page(cur,I(edge));
                step=max({step,area+source+parent+page+max(stack,line),2*page+stack});
                if(cur.n==1)break;
                // Reduce reads an apron around a two-row strip. The
                // packed outgoing row need never exceed the native row.
                const L row=min<L>(cur.coarser().w,row_block);
                step=max(step,box(cur,4,2*row+2,input)+row*L(sizeof(Whole)));
            }
        }
        // At least one worker and one complete transfer unit are required
        // even when a caller requests entirely disk-backed storage.
        workers=I(min(nt,max<L>(1,left/step)));
        check(staging.reserve(min(left,L(workers)*step)));
    }
    Word format(Shape g,L span)const{return compact?Word(g,span,magnitude):Word{};}
};

template<bool audit,class T>void solve(Memory& m,const Surface<T>& src,I beta,Plane<B>& mask,vector<Progress>& trail){
    const auto g=src.size;
    require(beta>=0&&2*L(beta)<=INT16_MAX&&2*L(beta)*min(g.w,g.h)<INT32_MAX,"invalid cut price");
    check(g.h==mask.size.h&&g.w==mask.size.w);
    Arena::Scope lifetime(m.scratch);
    auto start=Time::now();
    Flight plan(m,src);L span=1;
    vector<std::unique_ptr<Plane<Whole>>> pyramid;
    for(Shape shape=g;shape.n>1;){
        shape=shape.coarser();span*=2;
        auto plane=std::make_unique<Plane<Whole>>(m,shape,plan.format(g,span));
        if(pyramid.empty())reduce(src,*plane,m.team,plan.workers);
        else reduce(Surface<Whole>(*pyramid.back()),*plane,m.team,plan.workers);
        pyramid.push_back(std::move(plane));
    }
    double init=elapsed(start);
    std::unique_ptr<Plane<Flux>> flux;
    std::unique_ptr<Plane<ShortFlux>> last;
    constexpr Flux initial{};constexpr ShortFlux base{};
    if(pyramid.empty())last=std::make_unique<Plane<ShortFlux>>(m,Shape(1,1),&base);
    else flux=std::make_unique<Plane<Flux>>(m,Shape(1,1),&initial);
    while(!pyramid.empty()){
        Surface<Whole> coarse(*pyramid.back());
        trail.emplace_back(coarse.size);auto& entry=trail.back();entry.init=init;init=0.;
        if(pyramid.size()==1){
            last=std::make_unique<Plane<ShortFlux>>(m,coarse.size);
            Arena::Scope work(m.scratch);
            Solve<Whole>(coarse,m,beta,entry,plan.workers).template run<audit>(*flux,*last);
        }else{
            auto next=std::make_unique<Plane<Flux>>(m,coarse.size);
            Arena::Scope work(m.scratch);
            Solve<Whole>(coarse,m,beta,entry,plan.workers).template run<audit>(*flux,*next);
            flux=std::move(next);
        }
        pyramid.pop_back();
    }
    flux.reset();trail.emplace_back(g);trail.back().init=init;
    if constexpr(std::is_same_v<T,B>){
        // Encoding buys no reduction in file transfers if the ordinary
        // directly indexed node array already fits in this workspace.
        const L left=m.limit.space-m.live;
        if(L(g.n)*L(sizeof(Vertex<B>))>left&&Pixel::fits(beta)){
            Solve<T,Pixel>(src,m,beta,trail.back(),plan.workers).template run<audit>(*last,mask);
            return;
        }
    }
    Solve<T>(src,m,beta,trail.back(),plan.workers).template run<audit>(*last,mask);
}
} // namespace septum_stream::cut
