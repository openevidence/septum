#pragma once
#include "stream_track.hpp"

namespace septum_stream::pass {
using ascent::Plan;
using ascent::Tile;
using ascent::Stats;
using ascent::Projection;
using ascent::Surface;
using ascent::FrameScratch;
using ascent::Watch;
constexpr L missing=INT64_MIN;
constexpr L denominator=beam::unit*beam::unit;
struct Limits {
    ascent::Budget chart;
    L index=12LL<<20,border=56LL<<20,local=4LL<<20,work=32LL<<20,basins=96LL<<20;
    bool replay=false;
};
struct Answer {
    L pairs=0,low=0,classes=0,exits=0,segments=0,records=0,reads=0,links=0,external=0,terms=0;
    bool replay=false;
    D pieces=0;
    Watch clock;
};
struct Term {
    L target,point,units;
    D top;
    bool operator<(const Term& b)const noexcept{return target==b.target?point<b.point:target<b.target;}
};
struct Link {
    L a,b;
    D height;
    void canonical(){if(a>b)std::swap(a,b);}
    bool operator<(const Link& p)const noexcept{
        if(a!=p.a)return a<p.a;
        return b!=p.b?b<p.b:height>p.height;
    }
};
struct Register {
    const Plan& p;
    Arena& disk;
    const L border;
    std::mutex guard;
    Array<L> tiles;
    ascent::Bin port;
    static L extent(const Plan& p){
        require(p.edge<=INT64_MAX/4/p.depth/8,"too many perimeter locations");
        return p.depth*4*p.edge;
    }
    Register(const Plan& grid,Arena& a,const Limits& b):p(grid),disk(a),border(extent(grid)),
        tiles(a,p.tiles(),b.index),port(a,b.border){}
    void seal(L tile,Paged<L>* rows){
        L at=missing;
        if(rows){
            {
                std::lock_guard<std::mutex> lock(guard);
                at=port.allocate(border*8);
            }
            if(rows->direct)port.send(at,rows->data(),border);
            else{
                vector<L> buffer(min(row_block,border));
                for(L i=0;i<border;i+=row_block){
                    L n=min(row_block,border-i);for(L k=0;k<n;++k)buffer[k]=(*rows)[i+k];
                    port.send(at,buffer.data(),n,i);
                }
            }
        }
        tiles.store(tile,&at,1);
    }
    L terminal(L q,Answer& count)const{
        while(q<0&&q!=missing){
            L x=~q,id=p.owner(x),a;tiles.load(id,&a,1);
            if(a==missing)return missing;
            q=port.read<L>(a,p.port(x));++count.exits;
        }
        return q;
    }
};
// A worker's partial basins and contacts are unordered. Blocks can be
// visited in either order: the global merge order is reconstructed from
// integer raster addresses, never from the order in which workers return.
template<class T>struct Mail {
    struct Page {L previous,size;};
    Register& reg;
    L last=-1,total=0,cap;
    vector<T> buf;
    Mail(Register& r,L memory):reg(r),cap(max<L>(1,memory/L(sizeof(T)))){buf.reserve(cap);}
    void flush(){
        if(buf.empty())return;
        Page tag{last,L(buf.size())};L bytes=tag.size*sizeof(T);
        {
            std::lock_guard<std::mutex> lock(reg.guard);
            last=reg.disk.book(bytes+sizeof(Page));
        }
        reg.disk.send(&tag,sizeof(Page),last);reg.disk.send(buf.data(),bytes,last+sizeof(Page));buf.clear();
    }
    void add(const T& x){if(L(buf.size())==cap)flush();buf.push_back(x);++total;}
    template<class Eval>void each(Eval fn){
        L n=0;
        for(auto p:buf){fn(p);++n;}
        for(L at=last;at>=0;){
            Page tag;reg.disk.fetch(&tag,sizeof(Page),at);buf.resize(tag.size);
            reg.disk.fetch(buf.data(),sizeof(T)*tag.size,at+sizeof(Page));at=tag.previous;
            for(auto p:buf){fn(p);++n;}
        }
        require(n==total,"incomplete separation record");vector<T>().swap(buf);
    }
};
struct Slot {L ordinal,units;D summit;};
struct Partial {
    Stats stats;
    Mail<Term> mass;
    Mail<Link> pairs;
    L segments=0;
    Partial(Register& index,const Limits& b):mass(index,b.local/8),pairs(index,b.local/8){}
};
struct Chart {
    Register& reg;
    Partial& out;
    bool replay;
    const Plan& p;
    const Limits& cap;
    Pass<Slot> sums;
    Pass<L> targets;
    Chart(Register& r,Partial& o,bool floating,const Limits& limits):reg(r),out(o),replay(floating),p(r.p),cap(limits){}
    static void join(Mail<Link>& dest,Runs<Link>& candidates){
        candidates.finish();Link prior{missing,missing,0.};
        candidates.visit([&](Link e){if(e.a!=prior.a||e.b!=prior.b){dest.add(e);prior=e;}});
    }
    void emit(L id,Surface& s,Arena& a){
        const Tile& t=s.t;
        const L stride=t.w+2,layer=(t.h+2)*stride,cells=layer*p.depth;
        Paged<Slot> local(a,cells,cap.local,&sums);
        Paged<L> side(a,reg.border,cap.local/4,&targets,false);
        for(L j=0;j<reg.border;++j)side[j]=missing;
        Runs<Link> pairs(a,5*t.count,cap.local);
        auto label=[&](L site,D value){
            L q=s.trace<true>(site);
            // A zero skirt may still climb. A stationary zero belongs
            // to no basin and cannot make two positive masses adjacent.
            return !value&&q==site?missing:q;
        };
        bool perimeter=false;
        for(L v=0;v<t.count;++v){
            L site=t.world(v),img=t.image(v),z=v/t.area,r=v%t.area/t.w,c=v%t.w;
            D value=s.density[img];L q=label(site,value);
            if(q==missing)continue;
            if(!r||!c||r+1==t.h||c+1==t.w){side[p.port(site)]=q;perimeter=true;}
            const L key=q<0?~q:q;
            const L ri=key%p.hw()/p.w-t.y+1,ci=key%p.w-t.x+1;
            require(ri>=0&&ri<=t.h+1&&ci>=0&&ci<=t.w+1,"invalid basin rim exit");
            auto& portion=local[key/p.hw()*layer+ri*stride+ci];
            if(!portion.ordinal)portion.ordinal=site+1;
            if(q==site)portion.summit=value;
            L amount=s.raw[img];
            if(replay){if(amount)out.mass.add(Term{q,site,amount,0.});}
            else portion.units+=amount;
            auto point=[&](L iz,L iy,L ix){
                if(z+iz>=p.depth||t.y+r+iy>=p.h||t.x+c+ix<0||t.x+c+ix>=p.w)return;
                L other=t.key(z+iz,r+iy,c+ix);D far=s.density[img+iz*t.full+iy*t.cols+ix];
                L u=label(other,far);
                if(u==q||u==missing)return;
                Link e{q,u,min(value,far)};e.canonical();pairs.add(e);
            };
            point(0,0,1);point(0,1,-1);point(0,1,0);point(0,1,1);point(1,0,0);
        }
        for(L j=0;j<cells;++j){
            Slot u=local[j];if(!u.ordinal)continue;
            L z=j/layer,r=j%layer/stride-1,c=j%stride-1,x=t.key(z,r,c);
            if(r<0||r>=t.h||c<0||c>=t.w)x=~x;
            out.mass.add({x,u.ordinal-1,u.units,u.summit});
        }
        reg.seal(id,perimeter?&side:nullptr);join(out.pairs,pairs);out.segments+=pairs.runs();
    }
};

struct Basin {L key,first,root;D height,mass;};
struct Visit {
    L first,index;
    bool operator<(const Visit& b)const noexcept{return first<b.first;}
};
struct Entry {
    L a,b,x,y;
    D value;
    bool operator<(const Entry& t)const noexcept{
        if(value!=t.value)return value>t.value;
        return x!=t.x?x<t.x:y<t.y;
    }
};
struct Catalog {
    Paged<Basin> data;
    Runs<Visit> raster;
    const D unit;
    L used=0;
    Catalog(Arena& a,const Limits& cap,L n,D threshold):data(a,n,cap.basins),raster(a,n,cap.work),unit(threshold){}
    void index(const Runs<Term>& src){
        Basin b{missing,0,0,0.,0.};
        auto save=[&]{
            if(!b.mass)return;
            require(b.height>0.&&b.key>=0&&used<data.n,"unresolved saddle location");
            raster.add({b.first,used});b.root=used;data[used]=b;++used;
        };
        src.visit([&](Term v){
            if(v.target!=b.key){save();b={v.target,v.point,0,0.,0.};}
            b.height=max(v.top,b.height);b.mass+=D(v.units)/D(denominator);
        });
        save();raster.finish();
    }
    L find(L key){
        if(key<0)return missing;
        L lo=0,hi=used;
        while(lo<hi){
            L mid=(lo+hi)/2;Basin e=data[mid];
            if(e.key<key)lo=mid+1;else if(e.key>key)hi=mid;else return e.mass>=unit?mid:missing;
        }
        return missing;
    }
    L root(L i){
        for(;;){L q=data[i].root;if(i==q)return i;L up=data[q].root;data[i].root=up;i=up;}
    }
    void decide(const Runs<Link>& edges,Arena& a,Answer& result,const Limits& cap){
        Runs<Entry> order(a,edges.count(),cap.work);L x=missing,y=missing;
        edges.visit([&](Link e){
            if(x==e.a&&y==e.b)return;
            x=e.a;y=e.b;
            Basin u=data[x],v=data[y];++result.pairs;
            if(2.*e.height<min(u.height,v.height)){++result.low;return;}
            if(u.first>v.first)std::swap(u,v);
            order.add({u.root,v.root,u.first,v.first,e.height});
        });
        order.finish();result.segments+=order.runs()+edges.runs()+raster.runs();
        order.visit([&](Entry e){
            L u=root(e.a),v=root(e.b);if(u==v)return;
            Basin left=data[u],right=data[v];if(2.*e.value<min(left.height,right.height))return;
            if(left.height<right.height){std::swap(left,right);std::swap(u,v);}
            data[u].mass+=right.mass;data[v].mass=0.;data[v].root=u;++result.links;
        });
        D total=0.,logarithm=0.;
        raster.visit([&](Visit v){D m=data[v.index].mass;if(m>0.){total+=m;logarithm+=m*std::log(m);}});
        result.pieces=total>0.?std::exp(std::log(total)-logarithm/total):0.;
    }
};
using Workers=vector<std::unique_ptr<Partial>>;
inline void generate(const Field& f,Register& reg,const vector<int>& files,Team& t,Workers& mail,
                     const Limits& cap,Answer& result){
    Projection view(reg.p,f,cap.chart,t);
    std::atomic<L> next{0};
    for(I j=0;j<t.size();++j)mail.emplace_back(std::make_unique<Partial>(reg,cap));
    t.each(t.size(),[&](L,L,int worker){
        auto& box=*mail[worker];auto& stats=box.stats;
        Arena a(files[worker]);ascent::Band band(view,f,cap.chart);
        FrameScratch work;Chart chart(reg,box,result.replay,cap);
        for(L row;(row=next.fetch_add(1,std::memory_order_relaxed))<reg.p.rows();){
            for(L j=row*reg.p.cols();j<(row+1)*reg.p.cols();++j){
                Arena::Scope scope(a);Tile tile(view,j);Surface s(tile,a,cap.chart,stats,work);
                ascent::Sequence starts(a,cap.chart.starts,f.n,work);
                L before=stats.incident;s.collect(band,starts);
                if(before==stats.incident){reg.seal(j,nullptr);continue;}
                s.blur();chart.emit(j,s,a);
            }
        }
    });
    for(auto& q:mail){
        result.records+=q->stats.records;result.segments+=q->segments;result.external+=q->stats.workspace;
        result.terms+=q->mass.total;result.reads+=q->pairs.total;
    }
    require(result.records==f.n,"omitted sources in saddle atlas");
}
inline Answer run(const Field& f,const Plan& grid,Arena& temp,const vector<int>& files,Team& t,Limits cap={}){
    require(!grid.paired&&!grid.rims&&L(files.size())>=t.size(),"invalid body contact field");grid.check(f);
    Answer result;Arena::Scope scope(temp);
    // Total numerator <=2^53 certifies that every possible grouping is exact.
    const L largest=f.weight?f.mass.quantize(f.mass.hi):1;
    result.replay=cap.replay||f.n>(L(1)<<53)/denominator/largest;
    Register reg(grid,temp,cap);Workers mail;
    generate(f,reg,files,t,mail,cap,result);result.clock.measure();
    std::unique_ptr<Catalog> groups;
    {
        Runs<Term> terms(temp,result.terms,cap.work);
        for(auto& part:mail)part->mass.each([&](Term v){
            v.target=reg.terminal(v.target,result);require(v.target>=0,"stationary gap at rising border");terms.add(v);
        });
        terms.finish();result.segments+=terms.runs();
        L count=0,last=missing;
        terms.visit([&](Term v){if(v.target!=last){last=v.target;++count;}});
        groups=std::make_unique<Catalog>(temp,cap,count,f.weight?Mass::scale:1.);groups->index(terms);
    }
    result.classes=groups->used;result.external+=!groups->data.direct;result.clock.measure();
    Runs<Link> edges(temp,result.reads,cap.work);
    for(auto& part:mail)part->pairs.each([&](Link v){
        v.a=reg.terminal(v.a,result);v.b=reg.terminal(v.b,result);
        if(v.a==v.b||v.a<0||v.b<0)return;
        v.a=groups->find(v.a);v.b=groups->find(v.b);
        if(v.a<0||v.b<0)return;
        v.canonical();edges.add(v);
    });
    reg.port.first.reset();edges.finish();result.clock.measure();
    groups->decide(edges,temp,result,cap);result.clock.measure();return result;
}
} // namespace septum_stream::pass
