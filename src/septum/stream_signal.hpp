#pragma once
#include "stream_ascent.hpp"

namespace septum_stream::signal {
using Z=__int128;
using ascent::Look;
// Limits on transferred and live bytes only. All paths implement the
// same arithmetic, including the literal fixed-point and grain units.
struct Budget {
    L directory=8LL<<20,query=1LL<<20,stripe=4LL<<20,sector=1LL<<20;
    L counts=32LL<<20,ordering=16LL<<20,values=112LL<<20,incidence=112LL<<20;
    L state=40LL<<20,each=72LL<<20,cost=12LL<<20,genes=12LL<<20;
};
struct Stats {
    ascent::Watch watch;
    L live=0,halo=0,bytes=0,total=0,charts=0,requests=0,chunks=0,largest=0,deep=0;
    L median_spill=0,paged=0,last=0,probed=0;
    L merges=0,again=0;
    L shared=0,closed=0,open=0,early=0,exported=0,packets=0,incidence=0;
    bool exact_wide=false;
    vector<std::array<D,4>> times;
};
struct Law {
    D pitch,window,tight;
    L h,w,depth,most;
    vector<D> k,kz;
    L m()const{return L(k.size())-1;}
    L mz()const{return depth>1?L(kz.size())-1:0;}
    D own()const noexcept{return k[0]*k[0]*kz[0];}
};
// The same rounded load and finite 2^48 accumulator guard as two_phases.
inline L fixed(D v,D scale)noexcept{
    constexpr D lim=0x1p48;
    D x=std::clamp(v*scale,-lim,lim);return L(x+(x<0.?-.5:.5));
}
struct Unit {};
struct Weighted {};
struct Empty {};
struct Row {};

// The raw image includes every contributing fringe, including observations
// owned by a different page. Only owners generate a retained sample.
struct Atom {U site,gene,key,mass,x,y;I row;};
struct Crossing {U key,gene,mass;F near;};
struct Chain {L at=-1,count=0;};
struct Page {
    Chain owners,fringe,cross,done;
    L n=0,m=0,packets=0,shared=0,closed=0;
};

// Geometry of a program. Two bits of padding around every stencil keep
// the bilinear apron strictly within a single owned row. A command fits
// the integer site, rail, and *two inclusive* 6-bit fractional weights
// into 32 bits by limiting only the physical size of one computation.
struct Shape {
    const Law& law;
    static constexpr U shift=14;
    static constexpr L capacity=1LL<<(32-shift);
    L tile,step,pad,width,rows,plane,slabs,tx,ty,jobs;
    explicit Shape(const Law& r):law(r){
        require(r.h>0&&r.w>0&&r.depth>0&&r.depth<=INT32_MAX&&r.pitch>0&&r.m()>=0&&
                !r.kz.empty()&&r.m()<capacity&&r.mz()<capacity,"bad optical program");
        pad=r.m()+1;
        // Largest power-of-two central square under the one-page index
        // with at least one complete axial stencil (including its apron).
        L z=min(r.depth,2*r.mz()+1);
        const L edge=L(std::sqrt(D(capacity/(2*z))))-2*pad-2;
        require(edge>0,"optical stencil outside pixel word");
        tile=L(std::bit_floor(Q(edge)));
        rows=tile+2*pad+2;width=2*rows;plane=rows*width;
        const L count=capacity/plane;
        step=count>=r.depth?r.depth:count-2*r.mz();
        require(step>=1,"insufficient axial slots");
        slabs=1+(r.depth-1)/step;tx=1+(r.w-1)/tile;ty=1+(r.h-1)/tile;
        require(tx<INT64_MAX/ty/slabs/L(sizeof(Page)),"optical directory overflow");jobs=tx*ty*slabs;
    }
};
struct Frame {
    const Shape& s;
    L r,c,lo,hi,first,end,h,w,words;
    Frame(const Shape& p,L tile):s(p){
        c=(tile%p.tx)*p.tile;r=(tile/p.tx%p.ty)*p.tile;
        lo=(tile/p.tx/p.ty)*p.step;hi=min(p.law.depth,lo+p.step);
        first=max<L>(0,lo-p.law.mz());end=min(p.law.depth,hi+p.law.mz());
        h=min(p.law.h-r,p.tile);w=min(p.law.w-c,p.tile);words=(end-first)*p.plane;
        require(words<=Shape::capacity&&h>0&&w>0,"invalid chart address");
    }
    U code(L x,L y,L layer,U rail,D u,D v)const{
        L base=(layer-first)*s.plane+(y+s.pad+1)*s.width+2*(x+s.pad+1)+rail;
        require(base>=0&&base+s.width+2<words,"outside chart guard");
        return U(base)<<Shape::shift|U(v*beam::unit+.5)<<7|U(u*beam::unit+.5);
    }
};

// Every active observation belongs to one hill and one of its two rails.
// Before compilation a hill stores its cardinality. A complete page owns
// that entry exclusively; the only writer zeros it. Entries left nonzero
// count *all* observations of hills crossing a physical page boundary.
struct Facts {
    Array<U> roster;
    Array<L> count;
    L genes=0,all=0,keys=0,live=0,largest=0,shared=0;
    D grain=1.,one=1048576.;
    Facts(const Field& f,const Column& hill,L groups,Arena& scratch,const Budget& b):
        roster(scratch,groups,b.counts),count(scratch,f.genes,b.genes/3){
        require(f.n>0&&f.n<=INT32_MAX&&groups>0&&groups<=INT32_MAX&&hill.n==f.n&&hill.bytes==4,
                "invalid phase geometry");
        if(f.weight){grain=Mass::scale;one=4096.;}
        Arena::Scope use(scratch);
        Paged<U> more(scratch,groups-roster.keep,b.counts/2);
        Paged<L> tail(scratch,f.genes-count.keep,b.genes/3);
        std::fill_n(roster.head.get(),roster.keep,U(0));std::fill_n(count.head.get(),count.keep,L(0));
        Window w(f);vector<I> cells(min(f.n,row_block));
        for(L at=0;at<f.n;at+=row_block){
            L n=min(row_block,f.n-at);w.load(at,n,Columns::genes|weights);hill.read(cells.data(),at,n);
            for(L j=0;j<n;++j){
                L g=w.gene(j),id=cells[j];
                require(g>=0&&g<f.genes&&id<groups,"invalid phase label");
                genes=max(genes,g+1);
                if(id<0)continue;
                L u=w.units(j);all+=u;largest=max(largest,u);++live;
                if(id<roster.keep)++roster.head[id];else ++more[id-roster.keep];
                if(g<count.keep)count.head[g]+=u;else tail[g-count.keep]+=u;
            }
        }
        auto append=[]<class T>(Array<T>& dst,Paged<T>& src){
            vector<T> out(min(row_block,src.n));
            for(L i=0;i<src.n;i+=row_block){
                L m=min(row_block,src.n-i);
                for(L j=0;j<m;++j)out[j]=src[i+j];
                dst.store(dst.keep+i,out.data(),m);
            }
        };
        append(roster,more);append(count,tail);
    }
    void retire(U hill){U zero=0;roster.store(hill,&zero,1);}
    void size_shared(L expected){
        typename Array<U>::Reader r(roster);
        for(L i=0;i<roster.n;++i){U n=r[i];if(n){keys+=2;shared+=n;}}
        require(shared==expected,"incomplete hill partition");
    }
    // Relabel shared hills by original ID. Only the compact submatrix
    // participates in repeated nonlocal mean and transpose reductions.
    template<class Fn>void address(Fn fn){
        vector<U> buf(min(row_block,roster.n));L index=0,offset=0;
        for(L i=0;i<roster.n;i+=row_block){
            const L m=min(row_block,roster.n-i);roster.load(i,buf.data(),m);
            for(L j=0;j<m;++j){
                U n=buf[j];
                if(n){fn(index,offset,n);buf[j]=U(index);index+=2;offset+=n;}
                else buf[j]=UINT32_MAX;
            }
            roster.store(i,buf.data(),m);
        }
        require(index==keys&&offset==shared,"invalid shared address space");
    }
};
struct Bank {
    const Shape shape;
    const Grid& grid;
    Arena& temp;
    Array<Page> directory;
    std::mutex guard;
    L live=0,halo=0,charts=0,largest=0,chunks=0,bytes=0,wide=0;
    L shared=0,closed=0,early=0,exported=0,packets=0;
    Bank(const Law& l,const Grid& g,Arena& a,const Budget& b):shape(l),grid(g),temp(a),directory(a,shape.jobs,b.directory){}
    template<class T>void push(Chain& head,const T* data,L n){
        static_assert(std::is_trivially_copyable_v<T>);
        if(!n)return;
        L data_bytes=L(sizeof(T))*n,at;
        {
            std::lock_guard<std::mutex> lock(guard);
            at=temp.book(data_bytes+sizeof(Chain));
            if constexpr(std::is_same_v<T,Atom>)early+=data_bytes+sizeof(Chain);
            else if constexpr(std::is_same_v<T,Crossing>||std::is_same_v<T,U>)exported+=data_bytes+sizeof(Chain);
            else{bytes+=data_bytes+sizeof(Chain);++chunks;}
        }
        temp.send(data,data_bytes,at);temp.send(&head,sizeof(Chain),at+data_bytes);head={at,n};
    }
    void publish(L id,Page v){
        if(v.n){
            std::lock_guard<std::mutex> lock(guard);
            live+=v.n;halo+=v.m;largest=max(largest,v.n+v.m);++charts;
            shared+=v.shared;closed+=v.closed;packets+=v.packets;
        }
        directory.store(id,&v,1);
    }
    Page read(L id)const{Page v;directory.load(id,&v,1);return v;}
};
// A chart with arbitrarily many records uses the same single page twice:
// before blur to append integral deposits and after blur to sample them.
template<class T>struct Block {
    const L cap;
    L n=0;
    Raw<T> data;
    explicit Block(L bytes):cap(max<L>(1,bytes/L(sizeof(T)))),data(local_array<T>(cap)){}
    T& add(Bank& s,Chain& out){if(n==cap){s.push(out,data.get(),n);n=0;}return data[n++];}
    template<class Visit>void walk(const Bank& a,Chain pos,Visit fn,bool replace=false){
        while(pos.count){
            require(pos.count<=cap&&pos.count>0&&pos.at>=0,"invalid program page");
            L bytes=pos.count*sizeof(T);a.temp.fetch(data.get(),bytes,pos.at);
            fn(data.get(),pos.count);
            if(replace)a.temp.send(data.get(),bytes,pos.at);
            a.temp.fetch(&pos,sizeof(pos),pos.at+bytes);
        }
    }
};

// Read all contributors in the possible cells once per band. Presence
// in a deposit halo must not make a row into a second query.
struct Supply {
    const Field& f;
    const Column& label;
    const L cap;
    Window source;
    BandStarts cells;
    vector<B> rail;
    vector<I> key;
    L lo=-1,hi=-1,begin=0,end=0;
    Supply(const Field& field,const Column& hill,const Budget& b):f(field),label(hill),
        cap(b.stripe/(f.coords.bytes+f.layers.bytes+f.gene.bytes+f.weight.bytes+5)),source(f),cells(f,b.stripe){}
    void load(L at,L n){
        source.load(at,n,xy|layer|weights|genes);key.resize(n);rail.resize(n);
        label.read(key.data(),at,n);f.half.read(rail.data(),at,n);
    }
    template<class Fn>void visit(const Frame& a,Fn fn){
        const auto& g=f.grid;const auto& s=a.s;const auto& l=s.law;
        auto offset=[&](L i,L n){return L(std::clamp(D(i)*l.pitch/g.side,0.,D(n)));};
        L left=max<L>(0,offset(a.c-s.pad,g.nx)-1),right=min(g.nx,offset(a.c+a.w+s.pad,g.nx)+2);
        L first=max<L>(0,offset(a.r-s.pad,g.ny)-1),last=min(g.ny,offset(a.r+a.h+s.pad,g.ny)+2);
        if(first>=last||left>=right)return;
        if(lo!=first||hi!=last){
            lo=first;hi=last;cells.focus(lo*g.nx,hi*g.nx);begin=cells.offset(lo*g.nx);end=cells.offset(hi*g.nx);
            if(end-begin<=cap)load(begin,end-begin);
        }
        bool local=end-begin<=cap;
        for(L r=lo;r<hi;++r){
            L cell=r*g.nx+left,at=cells.offset(cell),stop=cells.offset(r*g.nx+right);
            while(at<stop){
                L base=local?begin:at,next=local?stop:min(stop,at+row_block);
                if(!local)load(base,next-at);
                while(at<next){
                    L until=cells.offset(cell+1);
                    for(;at<min(until,next);++at){
                        L i=at-base;if(key[i]<0)continue;
                        L plane=l.depth>1?L(min(D(l.depth-1),source.z(i)*D(l.depth)+1.e-6)):0;
                        if(plane<a.first||plane>=a.end)continue;
                        auto [x,y]=source.position(i,cell);D px=D(x)/l.pitch,py=D(y)/l.pitch;
                        L col=L(px)-a.c,row=L(py)-a.r;
                        if(row< -s.pad||col< -s.pad||row>=a.h+s.pad||col>=a.w+s.pad)continue;
                        U address=a.code(col,row,plane,rail[i],px-D(L(px)),py-D(L(py)));
                        bool owner=col>=0&&col<a.w&&row>=0&&row<a.h&&plane>=a.lo&&plane<a.hi;
                        U ix=std::bit_cast<U>(x),iy=std::bit_cast<U>(y);
                        if(owner&&g.bytes<8){
                            U code=U(load_code(source.coords.data()+i*f.coords.bytes,f.coords.bytes));
                            const U radix=U(g.x.radix);
                            ix=U(g.x.offsets[cell%g.nx])+code%radix;
                            iy=U(g.y.offsets[cell/g.nx])+code/radix;
                        }
                        fn(Atom{address,U(source.gene(i)),2*U(key[i])+rail[i],source.units(i),ix,iy,I(at)},owner);
                    }
                    if(at==until)++cell;
                }
            }
        }
    }
};

// Independent additions here are deliberately not the paired taps of
// the ascent blur. The phase law has a different floating-point order.
template<class Acc>struct Image {
    const Shape& s;
    Raw<Acc> sum;
    Raw<D> tmp,vertical,result;
    explicit Image(const Shape& p):s(p),sum(local_array<Acc>(min(p.law.depth,p.step+2*p.law.mz())*p.plane)),
        tmp(local_array<D>(p.plane)),vertical(local_array<D>(p.plane)),result(local_array<D>(min(p.law.depth,p.step+2*p.law.mz())*p.plane)){}
    void clear(const Frame& a){std::fill_n(sum.get(),a.words,Acc(0));}
    void deposit(U site,Acc mass){
        Acc* p=sum.get()+(site>>Shape::shift);
        L u=site&127,v=(site>>7)&127;
        p[0]+=mass*(beam::unit-v)*(beam::unit-u);p[2]+=mass*(beam::unit-v)*u;
        p[s.width]+=mass*v*(beam::unit-u);p[s.width+2]+=mass*v*u;
    }
    // Sweep a contiguous strip in registers. The order of additions for
    // a sample is still center, minus one, plus one, minus two, plus two,
    // and so on; summing a symmetric pair first would change the result.
    static void taps(D* __restrict__ dst,const D* __restrict__ src,const D* __restrict__ k,L n,L step,L m){
        constexpr L words=4*64/sizeof(D);
        L at=0;
        for(;at+words<=n;at+=words){
            const D* p=src+at;
            D row[words];
            for(L j=0;j<words;++j)row[j]=k[0]*p[j];
            for(L q=1;q<=m;++q){
                const D* x=p-q*step;const D* y=p+q*step;
                for(L j=0;j<words;++j)row[j]+=k[q]*x[j];
                for(L j=0;j<words;++j)row[j]+=k[q]*y[j];
            }
            std::memcpy(dst+at,row,sizeof(row));
        }
        for(L j=at;j<n;++j)dst[j]=k[0]*src[j];
        for(L q=1;q<=m;++q){
            for(L j=at;j<n;++j)dst[j]+=k[q]*src[j-q*step];
            for(L j=at;j<n;++j)dst[j]+=k[q]*src[j+q*step];
        }
    }
    void blur(const Frame& a){
        const D* k=s.law.k.data();const L r0=s.pad+1,start=2*r0,w=s.width,m=s.law.m();
        const L left=start-2*m,right=start+2*(a.w+1)+2*m;
        D* __restrict__ t=tmp.get();D* __restrict__ b=vertical.get();
        for(L z=a.lo;z<a.hi;++z){
            const L idx=(z-a.first)*s.plane;
            auto scatter=[&](L layer,D tap,bool initial){
                const Acc* __restrict__ x=sum.get()+(layer-a.first)*s.plane;
                for(L r=r0-m;r<=r0+a.h+m;++r){
                    if(initial){for(L i=r*w+left;i<r*w+right;++i)t[i]=tap*D(x[i]);}
                    else{for(L i=r*w+left;i<r*w+right;++i)t[i]+=tap*D(x[i]);}
                }
            };
            scatter(z,s.law.depth>1?s.law.kz[0]:1.,true);
            for(L q=1;q<=s.law.mz();++q){
                if(z>=q)scatter(z-q,s.law.kz[q],false);
                if(z+q<s.law.depth)scatter(z+q,s.law.kz[q],false);
            }
            for(L r=r0;r<=r0+a.h;++r){
                const D* x=t+r*w;D* y=b+r*w;
                taps(y+left,x+left,k,right-left,w,m);
                D* __restrict__ out=result.get()+idx+r*w;
                taps(out+start,y+start,k,2*(a.w+1),2,m);
            }
        }
    }
    D sample(U site,D u,D v,D unit)const{
        const D* p=result.get()+((site>>Shape::shift)^1);
        return unit*((1.-v)*((1.-u)*p[0]+u*p[2])+v*((1.-u)*p[s.width]+u*p[s.width+2]));
    }
};
} // namespace septum_stream::signal
