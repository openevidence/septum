#pragma once
#include "stream_beam.hpp"
#include <chrono>

namespace septum_stream::ascent {
using std::array;
// All capacities below are byte leases. No cap changes a pixel, a path,
// a contour, or a layer. The edge length is the caller's physical tile:
// the rim statistic groups terms within precisely that tiling.
struct Budget {
    L dictionary=32LL<<20,registry=64LL<<20,directory=8LL<<20,answers=64LL<<20;
    L order=32LL<<20,peak=64LL<<20,thresholds=48LL<<20;
    L stripe=4LL<<20,starts=1LL<<20,field=8LL<<20,indices=6LL<<20;
};
struct Stats {
    L records=0,incident=0,tiles=0,classes=0,ports=0,steps=0,rims=0;
    L active=0,leaps=0,marked=0,accepted=0,fragments=0,hits=0;
    L workspace=0,boundary=0,requests=0,spill=0,glue=0,fold=0;
    L map_max=0,memo_max=0,rows_max=0,cohort_max=0;
    void unite(const Stats& s){
        records+=s.records;incident+=s.incident;tiles+=s.tiles;classes+=s.classes;ports+=s.ports;
        steps+=s.steps;rims+=s.rims;active+=s.active;leaps+=s.leaps;marked+=s.marked;
        accepted+=s.accepted;fragments+=s.fragments;hits+=s.hits;workspace+=s.workspace;
        map_max=max(map_max,s.map_max);memo_max=max(memo_max,s.memo_max);
        rows_max=max(rows_max,s.rows_max);cohort_max=max(cohort_max,s.cohort_max);
    }
};
struct Watch {
    using Clock=std::chrono::steady_clock;
    Clock::time_point start=Clock::now();
    vector<D> elapsed;
    void measure(){auto t=Clock::now();elapsed.push_back(std::chrono::duration<D>(t-start).count());start=t;}
};
struct MapShape {
    vector<L> gene_score;
    D usual=1.,most=0.,gain=0.,trust=0.;
    bool active()const noexcept{return !gene_score.empty();}
    D eval(D b,D v,D share)const noexcept{
        if(!(b>0.))return 0.;
        const D t=most+gain*v/(b+trust);
        return b/(b+usual*share)*(t+std::sqrt(t*t+1.));
    }
};
struct Plan {
    D pitch,dz;
    L h,w,depth,edge;
    vector<D> k,kz;
    bool single,paired,rims;
    MapShape shape{};
    L m()const noexcept{return L(k.size())-1;}
    L mz()const noexcept{return L(kz.size())-1;}
    L hw()const noexcept{return h*w;}
    L rows()const noexcept{return (h-1)/edge+1;}
    L cols()const noexcept{return (w-1)/edge+1;}
    L tiles()const noexcept{return rows()*cols();}
    L owner(L p)const{
        require(p>=0&&p<hw()*depth,"outside ascent surface");
        return (p%hw()/w/edge)*cols()+p%w/edge;
    }
    L port(L p)const{
        L y=p%hw()/w,x=p%w,i=y%edge,j=x%edge,base=(p/hw())*4*edge;
        if(!i)return base+j;
        if(i+1==edge||y+1==h)return base+edge+j;
        if(!j)return base+2*edge+i;
        require(j+1==edge||x+1==w,"nonperimeter crossing");
        return base+3*edge+i;
    }
    void check(const Field& f)const{
        require(h>0&&w>0&&depth>0&&depth<=INT32_MAX&&h<=INT64_MAX/w/depth&&
                edge>0&&edge<=INT32_MAX/depth/edge&&f.half.n==f.n&&
                pitch>0.&&dz>0.&&m()>=0&&mz()>=0&&(depth==1||f.layers),"invalid ascent grid");
        for(D x:k)require(x>0&&std::isfinite(x),"nonpositive lateral tap");
        for(D x:kz)require(x>0&&std::isfinite(x),"nonpositive axial tap");
    }
};
struct Pixel {L site,stamp;};
struct Border {L begin,end,first,last;};
struct Projection {
    const Plan& plan;
    const Grid& g;
    const beam::Sample sample;
    vector<Pixel> x,y;
    vector<I> z;
    explicit Projection(const Plan& p,const Field& f,const Budget& b,Team& t):
        plan(p),g(f.grid),sample(p.pitch,p.depth){
        p.check(f);
        const auto n=g.x.table.size()+g.y.table.size();
        if(g.bytes!=8&&n*sizeof(Pixel)<=size_t(b.dictionary)){
            auto index=[&](vector<Pixel>& table,const vector<F>& raw){
                table.resize(raw.size());
                t.each(L(raw.size()),[&](L i,L j,int){for(;i<j;++i)table[i]=project(raw[i]);});
            };
            index(x,g.x.table);index(y,g.y.table);
            if(p.depth>1&&g.z.table.size()*sizeof(I)+n*sizeof(Pixel)<=size_t(b.dictionary)){
                z.resize(g.z.table.size());for(size_t j=0;j<z.size();++j)z[j]=sample.height(g.z.table[j]);
            }
        }
    }
    L nearest(F a)const{
        D u=plan.single?D(F(a+F(.5*plan.pitch))/F(plan.pitch)):(D(a)+.5*plan.pitch)/plan.pitch;
        require(u>=0.&&u<0x1p63,"invalid rounded ascent coordinate");return L(u);
    }
    Pixel project(F a)const{
        const D raw=D(a)/plan.pitch;
        require(raw>=0&&raw<0x1p56,"invalid deposit coordinate");
        const L i=L(raw),u=L((raw-D(i))*beam::unit+.5);
        // u is allowed to equal unit. Do not carry early: the original
        // integer base determines whether the chart was visited at all.
        return {nearest(a),i*(2*beam::unit)+u};
    }
    // Invert the actual monotone floating-point addition and division,
    // not their continuous real inverse. This includes the rare point
    // whose float32 target falls outside its deposition rectangle.
    L split(L first,F cap,L length)const{
        if(!first)return 0;
        if(nearest(cap)<first)return length;
        U left=0,right=std::bit_cast<U>(cap);
        while(left<right){U mid=left+(right-left)/2;
            if(nearest(std::bit_cast<F>(mid))>=first)right=mid;else left=mid+1;
        }
        return min(length,L(D(std::bit_cast<F>(left))/g.side));
    }
    Border edge(L at,L width,L count,F cap)const{
        const L margin=plan.m()+1;
        auto bound=[&](L q){return L(std::clamp(D(q)*plan.pitch/g.side,0.,D(count)));};
        const L first=bound(at-margin-1),last=min(count,1+bound(at+width+margin));
        const L a=split(at,cap,count),b=min(count,1+split(at+width,cap,count));
        return {min(a,first),max(b,last),first,last};
    }
};
struct Tile {
    const Plan& p;
    L y,x,h,w,area,halo,rows,cols,full,count;
    Border across,down;
    Tile(const Projection& z,L j):p(z.plan),y(j/p.cols()*p.edge),x(j%p.cols()*p.edge),
        h(min(p.edge,p.h-y)),w(min(p.edge,p.w-x)),area(h*w),halo(p.m()+1),rows(h+2*halo),cols(w+2*halo),
        full(rows*cols),count(area*p.depth),across(z.edge(x,w,z.g.nx,F(z.g.lx))),down(z.edge(y,h,z.g.ny,F(z.g.ly))){
        require(h>0&&w>0&&count<=INT32_MAX&&full<=INT64_MAX/p.depth/128,"ascent chart overflow");
    }
    L key(L z,L r,L c)const noexcept{return z*p.hw()+(y+r)*p.w+x+c;}
    L center(L r,L c)const noexcept{return (r+halo)*cols+c+halo;}
    L image(L u)const noexcept{return (u/area)*full+center(u%area/w,u%w);}
    L world(L u)const noexcept{return key(u/area,u%area/w,u%w);}
    L lookup(L v)const noexcept{return v/p.hw()*area+(v%p.hw()/p.w-y)*w+v%p.w-x;}
};

// In a band's original physical cell order, rectangles have disjoint
// starting points but overlapping deposition halos. Stream excess rows.
struct Band {
    const Projection& map;
    const Field& f;
    const L limit;
    const bool paired,marked,scored;
    Window source;
    BandStarts cells;
    L lo=-1,hi=-1,begin=0,end=0;
    vector<B> rail;
    Band(const Projection& z,const Field& incoming,const Budget& cap,bool labels=false,bool need_gene=false):map(z),f(incoming),
        limit(cap.stripe/(f.coords.bytes+f.layers.bytes+f.weight.bytes+1+(labels?f.nucleus.bytes:0)+((need_gene||z.plan.shape.active())?f.gene.bytes:0))),
        paired(z.plan.paired),marked(labels),scored(need_gene||z.plan.shape.active()),source(f),cells(f,cap.stripe){}
    void load(L i,L n){
        source.load(i,n,xy|layer|weights|(marked?U(nuclei):0u)|(scored?U(genes):0u));
        if(paired){rail.resize(n);f.half.read(rail.data(),i,n);}
    }
    template<class Fn>void visit(const Tile& t,Fn fn){
        const Grid& g=f.grid;const auto a=t.across,b=t.down;
        if(b.begin>=b.end||a.begin>=a.end)return;
        if(lo!=b.begin||hi!=b.end){
            lo=b.begin;hi=b.end;cells.focus(lo*g.nx,hi*g.nx);begin=cells.offset(lo*g.nx);end=cells.offset(hi*g.nx);
            if(end-begin<=limit)load(begin,end-begin);
        }
        const bool enough=end-begin<=limit;
        for(L r=lo;r<hi;++r){
            L cell=r*g.nx+a.begin,at=cells.offset(cell),stop=cells.offset(r*g.nx+a.end);
            if(at==stop)continue;
            while(at<stop){
                L base=enough?begin:at,last=enough?stop:min(stop,at+row_block);
                if(!enough)load(base,last-base);
                while(at<last){
                    const L right=cells.offset(cell+1),c=cell-r*g.nx;
                    const bool deposits=c>=a.first&&c<a.last&&r>=b.first&&r<b.last;
                    for(;at<min(right,last);++at){
                        L i=at-base;Pixel x,y;
                        if(map.x.empty()){
                            auto [u,v]=source.position(i,cell);x=map.project(u);y=map.project(v);
                        }else{
                            const U code=U(load_code(source.coords.data()+i*g.bytes,g.bytes));
                            x=map.x[U(g.x.offsets[c])+code%U(g.x.radix)];
                            y=map.y[U(g.y.offsets[r])+code/U(g.x.radix)];
                        }
                        I z=0;
                        if(t.p.depth>1)z=map.z.empty()?map.sample.height(source.z(i)):map.z[load_code(source.layers.data()+i*f.layers.bytes,f.layers.bytes)];
                        fn(I(at),x,y,z,paired?rail[i]:0,source.units(i),deposits,marked?source.nucleus(i):-1,scored?source.gene(i):-1);
                    }
                    if(at==right)++cell;
                }
            }
        }
    }
};

// A stripe of incoming records is streamed into this temporary append-only
// sequence. No other allocation uses its scratch arena before seal().
struct Start {I row,pixel;};
struct Origin {I row,pixel,owner;U units;};
struct FrameScratch {
    Pass<L> sum,memo,here,slots;
    Pass<D> image,tmp,vertical;
    Pass<U> edge;
    Pass<Start> start;
    Pass<Origin> origin;
    vector<U> ticket;
};
template<class Event>struct Queue {
    static constexpr bool marked=std::is_same_v<Event,Origin>;
    Arena& file;
    const L cap,base;
    L n=0,written=0,buffered=0;
    Event* rows;
    Queue(Arena& a,L limit,L m,FrameScratch& storage):file(a),cap(max<L>(1,min(m,limit/L(sizeof(Event))))),
        base(a.next){
        if constexpr(marked)rows=storage.origin.acquire(cap,cap,false);
        else rows=storage.start.acquire(cap,cap,false);
    }
    void flush(){
        if(!buffered)return;
        const L bytes=buffered*sizeof(Event);const L at=file.book(bytes);
        require(at==base+written*L(sizeof(Event)),"interleaved local requests");
        file.send(rows,bytes,at);written+=buffered;buffered=0;
    }
    void append(I row,I pixel,I owner,L mass){
        if constexpr(marked)if(owner<0)return;
        if(buffered==cap)flush();
        if constexpr(marked)rows[buffered++]={row,pixel,owner,U(mass)};
        else rows[buffered++]={row,pixel};
        ++n;
    }
    void seal(){if(written)flush();}
    template<class Fn>void each(Fn fn){
        if(!written){for(L i=0;i<n;++i)fn(rows[i]);return;}
        for(L i=0;i<n;i+=cap){L m=min(n-i,cap);file.fetch(rows,m*sizeof(Event),base+i*sizeof(Event));
            for(L j=0;j<m;++j)fn(rows[j]);}
    }
};

using Sequence=Queue<Start>;

// The pooled channel and each held-out channel are rounded independently
// after smoothing. Sum the rail integers before the first floating tap.
struct Surface {
    const Tile& t;
    const Plan& p;
    L channels,raw_planes,raw_count,all_count,sites=0;
    Paged<L> raw,raw_score,memo,here;
    Paged<D> density;
    Stats& stats;
    FrameScratch& storage;
    Surface(const Tile& region,Arena& a,const Budget& b,Stats& counter,FrameScratch& memory):t(region),p(t.p),channels(p.paired?3:1),
        raw_planes(p.paired?2:1),raw_count(raw_planes*t.full*p.depth),all_count(t.full*p.depth*channels),
        raw(a,raw_count,b.field/4,&memory.sum),raw_score(a,p.shape.active()?raw_count:0,b.field/4),
        memo(a,channels*t.count,b.field/4,&memory.memo),
        here(a,p.rims?t.count:0,b.field/8,&memory.here),density(a,all_count,3*b.field/8,&memory.image,false),
        stats(counter),storage(memory){
        stats.workspace+=!raw.direct+(p.shape.active()&&!raw_score.direct)+!memo.direct+!here.direct+!density.direct;
        stats.map_max=max(stats.map_max,all_count);stats.memo_max=max(stats.memo_max,t.count*channels);
    }
    template<class T>void collect(Band& band,Queue<T>& starts){
        const bool has_sc=p.shape.active();
        band.visit(t,[&](I row,Pixel x,Pixel y,I z,B rail,L mass,bool hit,I owner,I gene){
            constexpr L step=beam::unit;
            L r=y.site-t.y,c=x.site-t.x;
            if(r>=0&&r<t.h&&c>=0&&c<t.w){
                L a=z*t.area+r*t.w+c;
                starts.append(row,I(a),owner,mass);++stats.records;
                if(p.rims){auto& v=here[a];sites+=v==0;beam::increase(v,mass);}
            }
            if(!hit)return;
            L i=y.stamp/(2*step)-t.y+t.halo,j=x.stamp/(2*step)-t.x+t.halo;
            if(i< -1||j< -1||i>=t.rows||j>=t.cols)return;
            ++stats.incident;
            L v=y.stamp%(2*step),u=x.stamp%(2*step),base=(raw_planes*z+rail)*t.full+i*t.cols+j;
            const L w00=(step-v)*(step-u),w01=(step-v)*u,w10=v*(step-u),w11=v*u;
            if(i>=0){
                if(j>=0)beam::increase(raw[base],mass*w00);
                if(j+1<t.cols)beam::increase(raw[base+1],mass*w01);
            }
            if(i+1<t.rows){
                if(j>=0)beam::increase(raw[base+t.cols],mass*w10);
                if(j+1<t.cols)beam::increase(raw[base+t.cols+1],mass*w11);
            }
            if(has_sc){
                const L sm=mass*p.shape.gene_score[gene];
                if(i>=0){
                    if(j>=0)beam::increase(raw_score[base],sm*w00);
                    if(j+1<t.cols)beam::increase(raw_score[base+1],sm*w01);
                }
                if(i+1<t.rows){
                    if(j>=0)beam::increase(raw_score[base+t.cols],sm*w10);
                    if(j+1<t.cols)beam::increase(raw_score[base+t.cols+1],sm*w11);
                }
            }
        });
        starts.seal();stats.rows_max=max(stats.rows_max,starts.n);
    }
    void apply_from(Paged<L>& src,D* dst,L rail,L z,D weight,bool initial){
        const L i=(z*raw_planes+max<L>(rail-1,0))*t.full;
        auto term=[&](L j,L amount){
            const D h=weight*D(amount);
            if(initial)dst[j]=h;else dst[j]+=h;
        };
        auto both=[&](L j,L a,L b){beam::increase(a,b);term(j,a);};
        if(src.direct){
            const L* line=src.data()+i;
            if(p.paired&&!rail){for(L j=0;j<t.full;++j)both(j,line[j],line[j+t.full]);}
            else for(L j=0;j<t.full;++j)term(j,line[j]);
        }else{
            for(L j=0;j<t.full;++j){L a=src[i+j];if(p.paired&&!rail)beam::increase(a,src[i+j+t.full]);term(j,a);}
        }
    }
    void blur_plane(Paged<L>& src,L s,L z,D* tmp,D* vertical){
        const L w=t.cols,h=t.rows,m=p.m();const D* k=p.k.data();
        apply_from(src,tmp,s,z,p.kz[0],true);
        for(L q=1;q<=p.mz();++q){
            if(z>=q)apply_from(src,tmp,s,z-q,p.kz[q],false);
            if(z+q<p.depth)apply_from(src,tmp,s,z+q,p.kz[q],false);
        }
        for(L r=m;r<h-m;++r){
            const D* __restrict__ row=tmp+r*w;D* __restrict__ out=vertical+r*w;
            for(L j=0;j<w;++j)out[j]=k[0]*row[j];
            for(L q=1;q<=m;++q){
                const D *up=row-q*w,*down=row+q*w;
                for(L j=0;j<w;++j)out[j]+=k[q]*(up[j]+down[j]);
            }
        }
    }
    void blur(){
        const L w=t.cols,h=t.rows,m=p.m(),g=t.halo;
        D* tmp=storage.tmp.acquire(t.full,t.full,false);D* vertical=storage.vertical.acquire(t.full,t.full,false);
        const D* k=p.k.data();const bool has_sc=p.shape.active();
        vector<D> vline(has_sc?w:0);
        for(L z=0;z<p.depth;++z)for(L s=0;s<channels;++s){
            blur_plane(raw,s,z,tmp,vertical);
            L offset=(s*p.depth+z)*t.full;
            for(L r=g-1;r<h-g+1;++r){
                const D* __restrict__ row=vertical+r*w;D* __restrict__ out=(density.direct?density.data()+offset:tmp)+r*w;
                for(L j=m;j<w-m;++j)out[j]=k[0]*row[j];
                for(L q=1;q<=m;++q)for(L j=m;j<w-m;++j)out[j]+=k[q]*(row[j-q]+row[j+q]);
                if(!density.direct)for(L j=m;j<w-m;++j)density[offset+r*w+j]=out[j];
            }
            if(has_sc){
                blur_plane(raw_score,s,z,tmp,vertical);
                const D share=(s==0)?1.:0.5;
                for(L r=g-1;r<h-g+1;++r){
                    const D* __restrict__ row=vertical+r*w;
                    for(L j=m;j<w-m;++j)vline[j]=k[0]*row[j];
                    for(L q=1;q<=m;++q)for(L j=m;j<w-m;++j)vline[j]+=k[q]*(row[j-q]+row[j+q]);
                    if(density.direct){
                        D* out=density.data()+offset+r*w;
                        for(L j=g-1;j<w-g+1;++j)out[j]=p.shape.eval(out[j],vline[j],share);
                    }else{
                        for(L j=g-1;j<w-g+1;++j){L idx=offset+r*w+j;density[idx]=p.shape.eval(density[idx],vline[j],share);}
                    }
                }
            }
        }
    }
    D height(L v){return density[t.image(v)];}
    // Positive replies are local global-pixel numbers, negative replies
    // are the complement of a single crossing. The predecessor chain of
    // a strictly uphill walk lives in already visited memo slots; it can
    // never be read as a prior answer by a later step of that walk.
    template<bool contacts=false>L trace(L pos,L rail=0){
        constexpr int dy[]={0,0,1,-1,1,1,-1,-1};
        constexpr int dx[]={1,-1,0,0,1,-1,1,-1};
        L z=pos/p.hw(),r=pos%p.hw()/p.w-t.y,c=pos%p.w-t.x;
        L head=0,answer=0;
        for(;;){
            if(r<0||c<0||r>=t.h||c>=t.w){answer=~t.key(z,r,c);break;}
            L q=(rail*p.depth+z)*t.area+r*t.w+c;
            auto& v=memo[q];if(v){answer=v<0?v:v-1;break;}
            v=head;head=q+1;++stats.steps;
            L center=(rail*p.depth+z)*t.full+t.center(r,c);
            D base=density[center],best=0.;L x=c,y=r,plane=z;
            for(I j=0;j<8;++j){
                const L rr=r+dy[j],cc=c+dx[j];
                if(t.y+rr<0||t.y+rr>=p.h||t.x+cc<0||t.x+cc>=p.w)continue;
                D rise=(density[center+dy[j]*t.cols+dx[j]]-base)*(j<4?1.:0.7071067811865476);
                if(rise>best){best=rise;x=cc;y=rr;}
            }
            // The complete pixel contact statistic and the molecular
            // trajectories have distinct historical axial tie orders.
            for(I j:{-1,1}){
                I d=contacts?-j:j;
                if(z+d<0||z+d>=p.depth)continue;
                D diff=density[center+d*t.full]-base;
                D rise=contacts?diff*(1./p.dz):diff/p.dz;
                if(rise>best){best=rise;x=c;y=r;plane=z+d;}
            }
            if(best<=0.){answer=t.key(z,r,c);break;}
            r=y;c=x;z=plane;
        }
        while(head){auto& step=memo[head-1];head=step;step=answer<0?answer:answer+1;}
        return answer;
    }
};

// Fixed key equality; hashing affects storage visits only. Always load a
// record by value before evicting another page in the same table.
inline Q mix(Q x)noexcept{
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
template<class T>struct Collection {
    L size=0;
    Paged<T> entry;
    Paged<L> slot;
    Collection(Arena& file,L bound,L budget,Pass<T>& entries,Pass<L>& slots):
        entry(file,bound,budget*2/3,&entries,false),slot(file,L(std::bit_ceil(Q(2*bound))),budget/3,&slots){}
    L insert(const T& key){
        L pos=L(key.hash()&Q(slot.n-1));
        for(;;){
            L& q=slot[pos];
            if(!q){require(size<entry.n,"too many local trajectories");entry[size]=key;q=size+1;return size++;}
            if(key.same(entry[q-1]))return q-1;
            pos=(pos+1)&(slot.n-1);
        }
    }
};
template<class Coord>struct Route {
    array<Coord,3> path{};
    I terminal=0,used=0;
    Q hash()const{return mix(Q(path[0])^mix(Q(path[1])^mix(Q(path[2]))));}
    bool same(const Route& other)const{return other.path==path;}
};
inline constexpr L another=INT64_MAX;
struct Rim {
    L hill,across;
    D seen,level;
    Q hash()const{return mix(Q(hill)^mix(Q(across)));}
    bool same(const Rim& other)const{return other.hill==hill&&other.across==across;}
};
// All chart replies are either internal terminals or pixels immediately
// outside one face (possibly a corner). The sign is encoded by that
// geometry. Store a whole triple in one word whenever it fits exactly.
struct Alphabet {
    const Plan& p;
    const L side,size;
    const I bits;
    const Q mask;
    explicit Alphabet(const Plan& plan):p(plan),side(p.edge+2),size(side*side),
        bits(std::bit_width(Q(size*p.depth-1))),mask((Q(1)<<bits)-1){}
    L bytes(L n)const{
        const L width=(p.paired?3:1)*bits+1+(p.paired&&n>1?std::bit_width(Q(n-1)):0);
        return width<=32?4:width<=64?8:0;
    }
    template<class Coord>Q write(const Tile& t,const Route<Coord>& q)const{
        Q word=Q(p.paired?q.terminal:0)*2+q.used;
        for(I j=p.paired?2:0;j>=0;--j){
            L a=q.path[j],v=a<0?~a:a;
            L x=v%p.w-t.x+1,y=v%p.hw()/p.w-t.y+1;
            require(x>=0&&x<side&&y>=0&&y<side&&
                    (a<0)==(!x||!y||x==side-1||y==side-1),"incorrect chart link");
            Q digit=Q(v/p.hw()*size+y*side+x);
            require(digit<=mask&&word<=(UINT64_MAX>>bits),"link beyond reply width");
            word=word<<bits|digit;
        }
        return word;
    }
    template<class Coord>void read(L origin,Q word,Route<Coord>& answer)const{
        for(I j=0;j<(p.paired?3:1);++j){
            const L digit=L(word&mask);word>>=bits;
            const L z=digit/size,i=digit%size/side,r=digit%side;
            const L a=z*p.hw()+origin+(i-1)*p.w+(r-1);
            answer.path[j]=Coord(!i||!r||i==side-1||r==side-1?~a:a);
        }
        answer.used=I(word&1);answer.terminal=I(word>>1);
    }
};
struct Header {
    L base=0,width=0;
    L routes=0,ports=0,borders=0,keys=0,rims=0,offset=0;
};
struct Piece {L tile,at,previous,count;};
constexpr L vacant=INT64_MIN;
constexpr L page=L(UINT16_MAX)+1;

// All at-once writes are allocated here. Each space is immutable once
// published. A negative reference indexes the resident prefix; a positive
// reference, file storage. Never form a pointer outside an owned extent.
struct Bin {
    Arena& file;
    const L size;
    Raw<B> first;
    L used=0,spilled=0;
    Bin(Arena& disk,L n):file(disk),size(n),first(local_array<B>(n)){}
    L allocate(L n){
        require(n>=0,"negative mapping");
        if(n<=size-used){L a=used;used+=n;return ~a;}
        spilled+=n;return file.book(n);
    }
    template<class T>void send(L at,const T* p,L n,L delta=0){
        if(!n)return;
        const L m=n*sizeof(T),off=delta*sizeof(T);
        if(at<0){require((~at)+off+m<=size,"resident write outside index");std::memcpy(first.get()+(~at)+off,p,m);}
        else file.send(p,m,at+off);
    }
    template<class T>void get(L at,T* p,L n,L delta=0)const{
        if(!n)return;
        const L m=n*sizeof(T),off=delta*sizeof(T);
        if(at<0){require((~at)+off+m<=size,"resident read outside index");std::memcpy(p,first.get()+(~at)+off,m);}
        else file.fetch(p,m,at+off);
    }
    template<class T>T read(L at,L i=0)const{T z{};get(at,&z,1,i);return z;}
};
struct Network {
    const Plan& p;
    Arena& disk;
    Alphabet alphabet;
    Array<Header> meta;
    Bin map,tickets;
    std::mutex guard;
    vector<L> fragment;
    L positions=0,bytes=0;
    Network(const Plan& g,L n,Arena& a,const Budget& b):p(g),disk(a),alphabet(g),meta(a,g.tiles(),b.directory),map(a,b.registry),
        tickets(a,b.directory),fragment((n+page-1)/page,vacant){}
    void add(L tile,L block,const U* data,L n,L length){
        L start,header;Piece v{};
        {
            std::lock_guard<std::mutex> lock(guard);
            start=disk.book(n*4);header=tickets.allocate(sizeof(Piece));
            v={tile,start,fragment[block],length};fragment[block]=header;bytes+=4*n;
        }
        tickets.send(header,&v,1);disk.send(data,n*4,start);
    }
    void allocate(Header& h,L total,L faces,L each){
        std::lock_guard<std::mutex> lock(guard);
        h.keys=total;h.offset=positions;positions+=total;
        h.ports=map.allocate(faces*sizeof(U));h.routes=map.allocate(each*total);
    }
    void allocate_borders(Header& h,L count){
        std::lock_guard<std::mutex> lock(guard);
        h.rims=count;h.borders=disk.book(count*sizeof(Rim));bytes+=count*sizeof(Rim);
    }
    template<class T>void publish(Paged<T>& rows,L n,L at){
        if(rows.direct)map.send(at,rows.data(),n);
        else{
            vector<T> buffer(min(n,row_block));
            for(L j=0;j<n;j+=row_block){
                L m=min(row_block,n-j);for(L i=0;i<m;++i)buffer[i]=rows[i+j];
                map.send(at,buffer.data(),m,j);
            }
        }
    }
    template<class Coord,class Word>void encode(Paged<Route<Coord>>& rows,const Header& h,const Tile& t,Word*){
        constexpr L chunk=2048;
        std::array<Word,chunk> buffer;
        for(L i=0;i<h.keys;i+=chunk){
            const L n=min(chunk,h.keys-i);
            for(L j=0;j<n;++j)buffer[j]=Word(alphabet.write(t,rows[i+j]));
            map.send(h.routes,buffer.data(),n,i);
        }
    }
    template<class Coord>void publish_routes(Paged<Route<Coord>>& rows,const Header& h,const Tile& t){
        if(h.width==4)encode(rows,h,t,static_cast<U*>(nullptr));
        else if(h.width==8)encode(rows,h,t,static_cast<Q*>(nullptr));
        else publish(rows,h.keys,h.routes);
    }
    template<class Coord>void batch(const Header& h,Route<Coord>* dst,L n,L start)const{
        if(!h.width){map.get(h.routes,dst,n,start);return;}
        auto read=[&]<class Word>(Word*){
            constexpr L chunk=2048;
            std::array<Word,chunk> words;
            for(L j=0;j<n;j+=chunk){
                const L m=min(chunk,n-j);map.get(h.routes,words.data(),m,start+j);
                for(L k=0;k<m;++k)alphabet.read(h.base,words[k],dst[j+k]);
            }
        };
        if(h.width==4)read(static_cast<U*>(nullptr));else read(static_cast<Q*>(nullptr));
    }
    Header lookup(L tile)const{Header h;meta.load(tile,&h,1);return h;}
};

struct Letter {
    Network& graph;
    L tile,block=-1,n=0;
    bool wide,levels;
    vector<U>& words;
    Letter(Network& g,L t,FrameScratch& s):graph(g),tile(t),wide(g.p.edge*g.p.edge*g.p.depth>page),
        levels(g.p.rims),words(s.ticket){words.clear();}
    void append(I row,I label,F height){
        L key=row/page;
        if(key!=block){flush();block=key;}
        if(wide){words.push_back(U(row)%page);words.push_back(U(label));}
        else{require(label>=0&&label<page,"local ticket overflow");words.push_back(U(row)%page|(U(label)<<16));}
        if(levels)words.push_back(std::bit_cast<U>(height));
        ++n;
    }
    void flush(){
        if(!n)return;
        graph.add(tile,block,words.data(),L(words.size()),n);words.clear();n=0;
    }
};

// Rims are ordered by the first occurrence of their *unresolved* pair.
// Delaying this aggregation until after linking can change a sum by ulps.
inline void borders(Network& g,Header& h,Surface& s,Arena& temp,const Budget& b,Pass<Rim>& rows){
    const auto& t=s.t;const auto& p=t.p;
    if(!p.rims||!s.sites)return;
    Collection<Rim> local(temp,(p.depth>1?6:4)*s.sites,b.indices,rows,s.storage.slots);
    s.stats.workspace+=!local.slot.direct+!local.entry.direct;
    for(L v=0;v<t.count;++v){
        L n=s.here[v];if(!n)continue;
        D mass=D(n);L at=t.world(v),a=s.trace(at);
        L image=t.image(v);D value=s.density[image];
        auto meet=[&](L to,L next){
            L other=s.trace(to);if(other==a)return;
            L j=local.insert(Rim{a,(a<0||other<0)?other:another,0.,0.});
            auto& z=local.entry[j];z.seen+=mass;z.level+=mass*.5*(value+s.density[image+next]);
        };
        if(at%p.w>0)meet(at-1,-1);
        if(at%p.w+1<p.w)meet(at+1,1);
        if(at%p.hw()/p.w>0)meet(at-p.w,-t.cols);
        if(at%p.hw()/p.w+1<p.h)meet(at+p.w,t.cols);
        if(at/p.hw()>0)meet(at-p.hw(),-t.full);
        if(at/p.hw()+1<p.depth)meet(at+p.hw(),t.full);
    }
    s.stats.rims+=local.size;g.allocate_borders(h,local.size);g.publish(local.entry,local.size,h.borders);
}

// All callers see the same chart and strict local uphill trajectories.
// The ordinary consumer records a ticket for each physical observation;
// sufficient-statistic consumers may retain terminal demands instead.
struct Tickets {
    using Requests=Sequence;
    Tickets local(std::mutex&,I)const{return {};}
    template<class Table,class Fn>void read(Network& g,L id,Surface& s,Sequence& starts,Table& nodes,Fn visit){
        Letter ticket(g,id,s.storage);
        starts.each([&](Start q){
            I k=visit(s.t.world(q.pixel));nodes.entry[k].used=1;
            ticket.append(q.row,k,g.p.rims?F(s.height(q.pixel)):0.f);
        });
        ticket.flush();
    }
    void close(){}
};

template<class Coord,class Event,class Receiver>void routes(Network& g,L id,Header& h,Queue<Event>& starts,Surface& s,
                                                            Arena& a,const Budget& b,Pass<Route<Coord>>& rows,Receiver& output){
    using C=Route<Coord>;
    const Tile& t=s.t;const auto& p=t.p;
    L faces=p.tiles()>1?4*p.edge*p.depth:0;
    Paged<U> edge(a,faces,b.indices/8,&s.storage.edge);
    const L bound=min(t.count,2*((starts.marked?0:starts.n)+faces));
    Collection<C> nodes(a,bound,b.indices*7/8,rows,s.storage.slots);
    s.stats.workspace+=!nodes.entry.direct+!nodes.slot.direct+!edge.direct;
    auto visit=[&](L point)->I{
        C r{};
        for(L i=0;i<s.channels;++i)r.path[i]=Coord(s.trace(point,i));
        return I(nodes.insert(r));
    };
    auto mark=[&](L v){
        L point=t.world(v);
        // Strict ascents can only enter positive density. A rim also
        // queries the neighboring pixel itself. A zero center with no
        // rising neighbor on the pooled channel is stationary on all three.
        if(s.height(v)<=0.&&(!p.rims||s.trace(point)==point))return;
        edge[p.port(point)]=U(visit(point))+1;++s.stats.ports;
    };
    if(faces)for(L z=0;z<p.depth;++z){
        L start=z*t.area;
        for(L c=0;c<t.w;++c){mark(start+c);if(t.h>1)mark(start+t.area-t.w+c);}
        for(L r=1;r+1<t.h;++r){mark(start+r*t.w);if(t.w>1)mark(start+r*t.w+t.w-1);}
    }
    output.read(g,id,s,starts,nodes,visit);
    if(p.paired)for(L j=0;j<nodes.size;++j){
        L peak=nodes.entry[j].path[0];if(peak<0)continue;
        I k=visit(peak);require(nodes.entry[k].path[0]==peak,"unstable summit");nodes.entry[j].terminal=k;
    }
    s.stats.classes+=nodes.size;s.stats.cohort_max=max(s.stats.cohort_max,nodes.size);
    h.base=t.key(0,0,0);h.width=g.alphabet.bytes(nodes.size);
    g.allocate(h,nodes.size,faces,h.width?h.width:L(sizeof(C)));
    g.publish(edge,faces,h.ports);g.publish_routes(nodes.entry,h,t);
}

template<class Coord,class Writer>void generate(const Field& f,const Projection& z,Network& g,Team& team,const vector<int>& files,
                                   const Budget& cap,Stats& count,Writer& writer){
    const auto& p=g.p;
    require(L(files.size())>=team.size(),"missing private worker scratch");
    std::atomic<L> next{0};vector<Stats> counters(team.size());
    team.each(team.size(),[&](L,L,int k){
        using Requests=typename Writer::Requests;
        Arena a(files[k]);Stats& v=counters[k];Band incoming(z,f,cap,Requests::marked);
        auto output=writer.local(g.guard,k);
        FrameScratch scratch;Pass<Route<Coord>> stationary;Pass<Rim> rims;
        for(L row;(row=next.fetch_add(1,std::memory_order_relaxed))<p.rows();){
            for(L id=row*p.cols();id<(row+1)*p.cols();++id){
                Arena::Scope work(a);Tile box(z,id);Header h;
                Surface surface(box,a,cap,v,scratch);
                Requests starts(a,cap.starts,f.n,scratch);
                L before=v.incident;surface.collect(incoming,starts);
                if(starts.n||before!=v.incident){
                    ++v.tiles;surface.blur();
                    {Arena::Scope scope(a);routes<Coord>(g,id,h,starts,surface,a,cap,stationary,output);}
                    if(v.incident!=before)borders(g,h,surface,a,cap,rims);
                }
                g.meta.store(id,&h,1);
            }
        }
        output.close();v.glue=a.high;
    });
    for(const auto& v:counters){count.unite(v);count.glue+=v.glue;}
    require(count.records==f.n,"uncovered ascent requests");
    count.requests=g.bytes;count.boundary=g.map.used;count.spill=g.map.spilled+g.tickets.spilled;
}

// Exact tile-streaming survey() matching field_accel.hpp::survey & reference.py::survey bit-for-bit!
inline std::array<D,4> survey(const Field& f,const Plan& p,const vector<L>& gene_score,D unit,D grain,Team& team,const vector<int>& files,const Budget& cap={}){
    require(L(gene_score.size())==f.genes&&unit>0.&&grain>0.,"invalid survey arguments");
    p.check(f);
    Projection proj(p,f,cap,team);
    vector<D> k2(p.k.size()),kz2(p.kz.size());
    for(size_t i=0;i<p.k.size();++i)k2[i]=p.k[i]*p.k[i];
    for(size_t i=0;i<p.kz.size();++i)kz2[i]=p.kz[i]*p.kz[i];
    const D one=1048576.0,part=D(beam::unit*beam::unit)*grain;
    const L m=p.m(),mz=p.mz();
    __extension__ using wide=__int128;
    std::array<wide,4> total{};std::mutex lock;std::atomic<L> next{0};
    team.each(team.size(),[&](L,L,int){
        std::array<wide,4> own{};
        Band incoming(proj,f,cap,false,true);
        vector<L> raw_m,raw_s;
        vector<D> B_buf,V_buf,R_buf,tmp,vert;
        struct MolPt{I z;L r,c,mass;I gene;};
        vector<MolPt> pts;
        for(L row;(row=next.fetch_add(1,std::memory_order_relaxed))<p.rows();){
            for(L id=row*p.cols();id<(row+1)*p.cols();++id){
                Tile box(proj,id);
                const L H=box.h+2*m,W=box.w+2*m,hw=H*W;
                raw_m.assign(size_t(p.depth*hw),0);
                raw_s.assign(size_t(p.depth*hw),0);
                pts.clear();
                bool any=false;
                incoming.visit(box,[&](I,Pixel x,Pixel y,I z,B,L mass,bool hit,I,I gene){
                    L rr=y.site-box.y,cc=x.site-box.x;
                    if(rr>=0&&rr<box.h&&cc>=0&&cc<box.w)pts.push_back({z,rr+m,cc+m,mass,gene});
                    if(!hit)return;
                    constexpr L step=beam::unit;
                    L i=y.stamp/(2*step)-box.y+m,j=x.stamp/(2*step)-box.x+m;
                    if(i<-1||j<-1||i>=H||j>=W)return;
                    any=true;
                    L v=y.stamp%(2*step),u=x.stamp%(2*step),base=z*hw+i*W+j;
                    const L w00=(step-v)*(step-u),w01=(step-v)*u,w10=v*(step-u),w11=v*u;
                    const L sm=mass*gene_score[gene];
                    if(i>=0){
                        if(j>=0){raw_m[base]+=mass*w00;raw_s[base]+=sm*w00;}
                        if(j+1<W){raw_m[base+1]+=mass*w01;raw_s[base+1]+=sm*w01;}
                    }
                    if(i+1<H){
                        if(j>=0){raw_m[base+W]+=mass*w10;raw_s[base+W]+=sm*w10;}
                        if(j+1<W){raw_m[base+W+1]+=mass*w11;raw_s[base+W+1]+=sm*w11;}
                    }
                });
                if(!any||pts.empty())continue;
                B_buf.resize(size_t(p.depth*hw));V_buf.resize(size_t(p.depth*hw));R_buf.resize(size_t(p.depth*hw));
                tmp.resize(size_t(hw));vert.resize(size_t(hw));
                auto blur3=[&](const vector<L>& src,vector<D>& dst,const vector<D>& kx,const vector<D>& kza){
                    for(L z=0;z<p.depth;++z){
                        for(L j=0;j<hw;++j)tmp[j]=kza[0]*D(src[z*hw+j]);
                        for(L q=1;q<=mz;++q){
                            if(z>=q)for(L j=0;j<hw;++j)tmp[j]+=kza[q]*D(src[(z-q)*hw+j]);
                            if(z+q<p.depth)for(L j=0;j<hw;++j)tmp[j]+=kza[q]*D(src[(z+q)*hw+j]);
                        }
                        for(L r=m;r<H-m;++r){
                            const D* row_p=tmp.data()+r*W;D* out_p=vert.data()+r*W;
                            for(L j=0;j<W;++j)out_p[j]=kx[0]*row_p[j];
                            for(L q=1;q<=m;++q){const D *up=row_p-q*W,*dn=row_p+q*W;for(L j=0;j<W;++j)out_p[j]+=kx[q]*(up[j]+dn[j]);}
                        }
                        for(L r=m;r<H-m;++r){
                            const D* row_p=vert.data()+r*W;D* out_p=dst.data()+z*hw+r*W;
                            for(L j=m;j<W-m;++j)out_p[j]=kx[0]*row_p[j];
                            for(L q=1;q<=m;++q)for(L j=m;j<W-m;++j)out_p[j]+=kx[q]*(row_p[j-q]+row_p[j+q]);
                        }
                    }
                };
                blur3(raw_m,B_buf,p.k,p.kz);
                blur3(raw_m,R_buf,k2,kz2);
                blur3(raw_s,V_buf,p.k,p.kz);
                for(const auto& pt:pts){
                    const size_t idx=size_t((pt.z*H+pt.r)*W+pt.c);
                    const wide k_w=wide(pt.mass);
                    const D n=B_buf[idx],mean=V_buf[idx]/n*unit;
                    own[0]+=k_w;
                    own[1]+=k_w*wide(std::nearbyint(part/n*one));
                    own[2]+=k_w*wide(std::nearbyint(mean*mean*one));
                    own[3]+=k_w*wide(std::nearbyint(part/n*(R_buf[idx]/n)*one));
                }
            }
        }
        std::lock_guard<std::mutex> hold(lock);
        for(int j=0;j<4;++j)total[j]+=own[j];
    });
    (void)files;
    std::array<D,4> out{};
    for(int j=0;j<4;++j)out[j]=D(total[j])/grain/(j?one:1.0);
    return out;
}

// Exact tile-streaming corners() matching field_accel.hpp::corners & reference.py::corners bit-for-bit!
inline std::pair<L,L> corners(const Field& f,const Plan& p,const vector<D>& far_k,const vector<L>& gene_score,D least,Team& team,const Budget& cap={}){
    const L m_near=p.m(),m_far=L(far_k.size())-1,mz=p.mz();
    require(L(gene_score.size())==f.genes&&m_far>=m_near,"invalid corners arguments");
    p.check(f);
    // Use a temporary Plan whose k has length far_k.size() so Tile halo covers m_far cleanly!
    Plan pfar=p;pfar.k=far_k;
    Projection proj(pfar,f,cap,team);
    const L rows_c=(p.h>1)?((p.h-2)/p.edge+1):0,cols_c=(p.w>1)?((p.w-2)/p.edge+1):0;
    std::atomic<L> next{0},out_b{0},out_c{0};
    if(!rows_c||!cols_c)return {0,0};
    team.each(team.size(),[&](L,L,int){
        L bulge=0,cave=0;
        Band incoming(proj,f,cap,false,true);
        vector<L> raw_m,raw_s;
        vector<D> S[4],tmp,vert;
        for(L trow;(trow=next.fetch_add(1,std::memory_order_relaxed))<rows_c;){
            for(L tcol=0;tcol<cols_c;++tcol){
                const L r0=trow*p.edge,c0=tcol*p.edge;
                const L r1=min(r0+p.edge,p.h-1),c1=min(c0+p.edge,p.w-1);
                if(r1<=r0||c1<=c0)continue;
                // Build exact Tile covering [r0, r1] x [c0, c1] (size (r1-r0+1) x (c1-c0+1)) with halo m_far!
                Tile box(proj,0);
                box.y=r0;box.x=c0;box.h=r1-r0+1;box.w=c1-c0+1;
                box.halo=m_far;box.rows=box.h+2*m_far;box.cols=box.w+2*m_far;
                box.area=box.h*box.w;box.full=box.rows*box.cols;box.count=box.area*p.depth;
                auto span=[&](L lo,L hi,L cells,D lim){
                    const D pitch=p.pitch,side=f.grid.side;
                    L a0=max<L>(0,L((D(lo-m_far)-1.5)*pitch/side)),a1=min(cells,L((D(hi+m_far)+1.5)*pitch/side)+1);
                    (void)lim;
                    return Border{a0,a1,a0,a1};
                };
                box.down=span(r0,r1+1,f.grid.ny,f.grid.ly);
                box.across=span(c0,c1+1,f.grid.nx,f.grid.lx);
                const L H=box.rows,W=box.cols,hw=H*W;
                raw_m.assign(size_t(p.depth*hw),0);
                raw_s.assign(size_t(p.depth*hw),0);
                bool any=false;
                incoming.visit(box,[&](I,Pixel x,Pixel y,I z,B,L mass,bool hit,I,I gene){
                    if(!hit)return;
                    constexpr L step=beam::unit;
                    L i=y.stamp/(2*step)-r0+m_far,j=x.stamp/(2*step)-c0+m_far;
                    if(i<-1||j<-1||i>=H||j>=W)return;
                    any=true;
                    L v=y.stamp%(2*step),u=x.stamp%(2*step),base=z*hw+i*W+j;
                    const L w00=(step-v)*(step-u),w01=(step-v)*u,w10=v*(step-u),w11=v*u;
                    const L sm=mass*gene_score[gene];
                    if(i>=0){
                        if(j>=0){raw_m[base]+=mass*w00;raw_s[base]+=sm*w00;}
                        if(j+1<W){raw_m[base+1]+=mass*w01;raw_s[base+1]+=sm*w01;}
                    }
                    if(i+1<H){
                        if(j>=0){raw_m[base+W]+=mass*w10;raw_s[base+W]+=sm*w10;}
                        if(j+1<W){raw_m[base+W+1]+=mass*w11;raw_s[base+W+1]+=sm*w11;}
                    }
                });
                if(!any)continue;
                for(auto& s:S)s.resize(size_t(p.depth*hw));
                tmp.resize(size_t(hw));vert.resize(size_t(hw));
                auto blur3=[&](const vector<L>& src,vector<D>& dst,const vector<D>& kx){
                    const L mk=L(kx.size())-1;
                    for(L z=0;z<p.depth;++z){
                        for(L j=0;j<hw;++j)tmp[j]=p.kz[0]*D(src[z*hw+j]);
                        for(L q=1;q<=mz;++q){
                            if(z>=q)for(L j=0;j<hw;++j)tmp[j]+=p.kz[q]*D(src[(z-q)*hw+j]);
                            if(z+q<p.depth)for(L j=0;j<hw;++j)tmp[j]+=p.kz[q]*D(src[(z+q)*hw+j]);
                        }
                        for(L r=m_far;r<m_far+box.h;++r){
                            const D* row_p=tmp.data()+r*W;D* out_p=vert.data()+r*W;
                            for(L j=m_far-mk;j<m_far+box.w+mk;++j)out_p[j]=kx[0]*row_p[j];
                            for(L q=1;q<=mk;++q){const D *up=row_p-q*W,*dn=row_p+q*W;for(L j=m_far-mk;j<m_far+box.w+mk;++j)out_p[j]+=kx[q]*(up[j]+dn[j]);}
                        }
                        for(L r=m_far;r<m_far+box.h;++r){
                            const D* row_p=vert.data()+r*W;D* out_p=dst.data()+z*hw+r*W;
                            for(L j=m_far;j<m_far+box.w;++j)out_p[j]=kx[0]*row_p[j];
                            for(L q=1;q<=mk;++q)for(L j=m_far;j<m_far+box.w;++j)out_p[j]+=kx[q]*(row_p[j-q]+row_p[j+q]);
                        }
                    }
                };
                blur3(raw_m,S[0],p.k);
                blur3(raw_m,S[1],far_k);
                blur3(raw_s,S[2],p.k);
                blur3(raw_s,S[3],far_k);
                for(L z=0;z<p.depth;++z)
                    for(L r=m_far;r<m_far+(r1-r0);++r)
                        for(L c=m_far;c<m_far+(c1-c0);++c){
                            int above=0;bool dense=true;
                            for(L idx:{(z*H+r)*W+c,(z*H+r)*W+c+1,(z*H+r+1)*W+c,(z*H+r+1)*W+c+1}){
                                dense=dense&&S[0][idx]>least;
                                above+=S[2][idx]*S[1][idx]>S[3][idx]*S[0][idx];
                            }
                            bulge+=dense&&above==1;
                            cave+=dense&&above==3;
                        }
            }
        }
        out_b+=bulge;out_c+=cave;
    });
    return {out_b.load(),out_c.load()};
}

} // namespace septum_stream::ascent
