#pragma once
#include "stream_beam.hpp"

namespace septum_stream::beam {
using std::array;
constexpr B unseen=255;
inline L ceil_div(L n,L k){return n/k+(n%k!=0);}

struct Stencil {
    const GridImage& view;
    const vector<D>& k;
    const vector<D>& kz;
    const L h,w,step,rad,tile,pool,m,mz,g,mid;
    const bool sparse,projected;
    L ny,nx,ty,tx,rows,cols,levels,samples,l0;
    array<L,4> ry,rx;
    array<D,4> sn,cs;
    vector<vector<L>> selected;
    vector<B> known;
    Stencil(const GridImage& src,L height,L width,const vector<D>& xy_kernel,const vector<D>& z_kernel,
            L spacing,L radius,L tile_edge,L block,bool volume,bool collapse):view(src),k(xy_kernel),kz(z_kernel),
        h(height),w(width),step(spacing),rad(radius),tile(tile_edge),pool(block),m(L(k.size())-1),
        mz(L(kz.size())-1),g(m+rad),mid(step/2),sparse(volume),projected(collapse){
        L layers=view.s.layers;
        require(h>0&&w>0&&m>=0&&mz>=0&&step>0&&step<=INT16_MAX&&rad>=mid&&rad>0,
                "invalid contour stencil");
        require(tile>0&&tile<=INT32_MAX&&pool>0&&tile%pool==0&&pool<=2&&tile*step+2*g+2<=INT16_MAX,
                "invalid contour tile");
        require(sparse||layers==1,"dense vote chart has one layer");
        require(layers>1||(kz.size()==1&&kz[0]==1.),"invalid flat kernel");
        ny=ceil_div(h,step);nx=ceil_div(w,step);ty=ceil_div(ny,tile);tx=ceil_div(nx,tile);
        rows=ceil_div(ny,pool);cols=ceil_div(nx,pool);
        l0=((layers-1)/2)%2;samples=(layers-l0+1)/2;levels=projected?1:ceil_div(samples,pool);
        require(rows<=INT64_MAX/cols/levels&&ty<=INT64_MAX/tx&&(sparse||rows*cols<=INT32_MAX),
                "contour lattice outside address range");
        // An integer carry can never skip a deposit. Only the horizontal
        // filter can be omitted at a phase that no comparison ever reads.
        selected.resize(step);known.assign(step*step,0);
        auto include=[&](L dy,L dx){
            L r=(g+mid+dy)%step,c=(g+mid+dx)%step;
            if(!known[r*step+c]){known[r*step+c]=1;selected[r].push_back(c);}
        };
        include(0,0);include(mid,0);include(-mid,0);include(0,mid);include(0,-mid);
        constexpr D pi=3.141592653589793;
        for(I p=0;p<4;++p){
            sn[p]=std::sin(p*pi/4.);cs[p]=std::cos(p*pi/4.);
            ry[p]=L(std::rint(rad*sn[p]));rx[p]=L(std::rint(rad*cs[p]));
            include(ry[p],rx[p]);include(-ry[p],-rx[p]);
        }
    }
};
struct Tile {
    const Stencil& s;
    const L id,r0,r1,c0,c1,top,bottom,left,right,ny,nx;
    Box box;
    Tile(const Stencil& plan,L n):s(plan),id(n),r0((id/s.tx)*s.tile),r1(min(r0+s.tile,s.ny)),
        c0((id%s.tx)*s.tile),c1(min(c0+s.tile,s.nx)),top(r0/s.pool),bottom(ceil_div(r1,s.pool)),
        left(c0/s.pool),right(ceil_div(c1,s.pool)),ny(bottom-top),nx(right-left),
        box(s.view.scene.f.grid,s.view.s.pitch,r0*s.step-s.g,c0*s.step-s.g,
            (r1-r0)*s.step+2*s.g,(c1-c0)*s.step+2*s.g){}
};
struct Hit {
    L key,up,dn,no;
    bool operator<(const Hit& b)const noexcept{return key<b.key;}
};
struct Survey {L tile;array<D,7> sums;};
struct Accum {
    L yes=0,no=0,split=0;bool active=false;
    D lift=0,bulk=0;
    B code()const{return active?B(yes+5*no+25*split):unseen;}
};
struct Fiber {
    bool incident=false;
    D top=0;
    L seen=0;
    array<D,7> sums{};
    vector<Hit> hits;
    vector<array<D,2>> moments;
    void clear(){incident=false;top=0;seen=0;sums={};hits.clear();moments.clear();}
};
struct Sheet {
    Column values,survey;
    L nx=0,ny=0,depth=0,across=0,seen=0,tiles=0,visits=0,hits=0,rereads=0,spills=0;
    array<L,3> counts{};
    bool sparse=false;
    D high=0,contrast=0;
    L bands=0,band_bytes=0,subdivided=0;
};

// A physical output row is never reordered by a worker. A raster wider
// than one staging band gets a temporary pass for its two ordered sums.
struct Rectangle {
    L top,left,cols;
    vector<B> code;
    vector<array<D,2>> pairs;
    void allocate(L row,L col,L h,L w){
        top=row;left=col;cols=w;
        code.assign(h*w,unseen);pairs.assign(h*w,{});
    }
    void put(L r,L c,const Accum& a){
        L i=(r-top)*cols+c-left;
        code[i]=a.code();pairs[i]={a.lift,a.bulk};
    }
};
struct Imprint {
    Column& table;
    Arena& store;
    vector<Survey> block;
    L limit;
    Imprint(Column& target,Arena& output,L tiles):table(target),store(output),limit(min(tiles,row_block)){
        table.create(store,0,sizeof(Survey));block.reserve(limit);
    }
    void save(){
        if(block.empty())return;
        L bytes=L(block.size())*L(sizeof(Survey));
        L at=store.book(bytes);
        require(at==table.start+table.n*L(sizeof(Survey)),"interleaved survey outputs");
        store.send(block.data(),bytes,at);table.n+=L(block.size());block.clear();
    }
    void add(L tile,const array<D,7>& sums){
        block.push_back(Survey{tile,sums});if(L(block.size())==limit)save();
    }
};
struct Scans {
    D lift=0.,bulk=0.;
    void add(const array<D,2>& m){lift+=m[0];bulk+=m[1];}
};
struct Flush {
    Runs<Hit>& ordered;
    Scans& sums;
    void spatial(Fiber& tile,bool serial,const Hit& value){
        ++tile.seen;if(serial)ordered.add(value);else tile.hits.push_back(value);
    }
    void axial(Fiber& tile,bool serial,D lift,D bulk){
        if(serial)sums.add({lift,bulk});else tile.moments.push_back({lift,bulk});
    }
};

struct Lens {
    Sites sites;
    vector<D> axial,vertical,blur;
    vector<Accum> bins;
    std::vector<B> closed;
    explicit Lens(const Scene& field):sites(field){}
    // No mixed accumulation across rails or across taps. A center sample
    // and the two arms of each symmetric tap have exactly their stock order.
    void convolve(const Tile& t,L z){
        const Stencil& s=t.s;const Box& b=t.box;
        const L h=b.h,w=2*b.w,levels=s.view.s.layers;
        sites.through(s.view,b,min(levels-1,z+s.mz));
        axial.resize(h*w);vertical.resize(h*w);blur.resize(h*w);
        const D* __restrict__ a=s.kz.data();
        const D* __restrict__ k=s.k.data();
        for(L r=0;r<h;++r){
            D* __restrict__ out=axial.data()+r*w;
            const L offset=(r+1)*sites.stride+2;
            const L* p=sites.at(z)+offset;
            for(L j=0;j<w;++j)out[j]=a[0]*D(p[j]);
            for(L i=1;i<=s.mz;++i){
                if(z>=i){
                    p=sites.at(z-i)+offset;
                    for(L j=0;j<w;++j)out[j]+=a[i]*D(p[j]);
                }
                if(z+i<levels){
                    p=sites.at(z+i)+offset;
                    for(L j=0;j<w;++j)out[j]+=a[i]*D(p[j]);
                }
            }
        }
        for(L r=s.m;r<h-s.m;++r){
            D* __restrict__ out=vertical.data()+r*w;
            const D* __restrict__ row=axial.data()+r*w;
            for(L j=0;j<w;++j)out[j]=k[0]*row[j];
            for(L i=1;i<=s.m;++i){
                const D *up=row-w*i,*down=row+w*i;
                for(L j=0;j<w;++j)out[j]+=k[i]*(up[j]+down[j]);
            }
            D* __restrict__ dst=blur.data()+r*w;
            for(L rem:s.selected[r%s.step]){
                const L first=s.m+(rem+s.step-s.m%s.step)%s.step;
                for(L x=first;x<b.w-s.m;x+=s.step){
                    auto value=horizontal(out+2*x,k,s.m);dst[2*x]=value[0];dst[2*x+1]=value[1];
                }
            }
        }
    }
    static array<D,2> horizontal(const D* p,const D* k,L m)noexcept{
        D a=k[0]*p[0],b=k[0]*p[1];
        for(L j=1;j<=m;++j){
            a+=k[j]*(p[-2*j]+p[2*j]);
            b+=k[j]*(p[1-2*j]+p[1+2*j]);
        }
        return {a,b};
    }
    array<D,2> other(const Tile& t,L r,L c)const noexcept{
        const auto& s=t.s;
        L p=2*(r*t.box.w+c);
        if(s.known[(r%s.step)*s.step+c%s.step])return {blur[p],blur[p+1]};
        return horizontal(vertical.data()+p,s.k.data(),s.m);
    }
    static I peak(D c,D x,D y)noexcept{return (c>x&&c>y)-(c<x&&c<y);}
    void sample(const Tile& t,Fiber& out){
        const Stencil& s=t.s;
        const L w=t.box.w,mid=s.mid;
        array<L,4> d{};
        for(L q=0;q<4;++q)d[q]=2*(w*s.ry[q]+s.rx[q]);
        D rises=0,levels=0,swells=0,stocks=0;
        for(L i=t.r0;i<t.r1;++i){
            const L gr=i*s.step+mid,r=gr-t.box.y;
            if(gr>=s.h)continue;
            for(L j=t.c0;j<t.c1;++j){
                const L at=(i/s.pool-t.top)*t.nx+j/s.pool-t.left;
                const L gc=j*s.step+mid,c=gc-t.box.x;
                if(gc>=s.w||closed[at])continue;
                const D* a=blur.data()+2*(r*w+c);const D* b=a+1;
                const D ca=a[0],cb=b[0];
                if(ca==0.&&cb==0.)continue;
                auto& cell=bins[at];cell.active=true;out.top=max(out.top,ca+cb);
                if(gr>=mid&&gr+mid<s.h&&gc>=mid&&gc+mid<s.w){
                    const L l=2*mid,h=2*mid*w;
                    const D ra=.25*(a[l]+a[-l]+a[h]+a[-h]);
                    const D rb=.25*(b[l]+b[-l]+b[h]+b[-h]);
                    swells+=(ca-ra)*(cb-rb);stocks+=ca*cb;
                }
                D gy=0.,gx=0.;
                for(I q=0;q<4;++q){
                    const L p=d[q];
                    const D u=(a[p]+b[p])-(a[-p]+b[-p]);
                    gy+=u*s.sn[q];gx+=u*s.cs[q];
                }
                const D e=std::sqrt(gy*gy+gx*gx);
                if(e>0.){gy/=e;gx/=e;}else{gy=0.;gx=1.;}
                const L dy=L(std::rint(s.rad*gx)),dx=L(std::rint(-s.rad*gy));
                if(gr+dy<0||gr-dy<0||gc+dx<0||gc-dx<0||gr+dy>=s.h||gr-dy>=s.h||gc+dx>=s.w||gc-dx>=s.w)continue;
                const auto up=other(t,r+dy,c+dx),dn=other(t,r-dy,c-dx);
                const D ea=.5*(up[0]+dn[0]),eb=.5*(up[1]+dn[1]);
                const D lift=(ca-ea)*(cb-eb),bulk=(ca+ea)*(cb+eb);
                rises+=lift;levels+=bulk;
                cell.lift+=lift;cell.bulk+=bulk;
                const I va=peak(ca,up[0],dn[0]),vb=peak(cb,up[1],dn[1]);
                if(va*vb<0){++cell.split;++out.sums[2];}
                else if(va==1&&vb==1){++cell.yes;++out.sums[0];}
                else if(va==-1&&vb==-1){++cell.no;++out.sums[1];}
            }
        }
        out.sums[3]+=rises;out.sums[4]+=levels;out.sums[5]+=swells;out.sums[6]+=stocks;
        if(s.sparse)out.moments.push_back({rises,levels});
    }
    void save(const Tile& t,Fiber& f,L layer,Rectangle* dest,Flush* sink,bool serial){
        const Stencil& s=t.s;
        for(L i=0;i<t.ny;++i)for(L j=0;j<t.nx;++j){
            auto& a=bins[i*t.nx+j];
            if(a.active){
                if(dest){dest->put(t.top+i,t.left+j,a);++f.seen;}
                else{
                    const L key=(layer*s.rows+t.top+i)*s.cols+t.left+j;
                    sink->spatial(f,serial,Hit{key,a.yes,a.no,a.split});
                }
            }
            a={};
        }
    }
    template<class Ground>void observe(const Tile& t,Fiber& out,const Ground& skip,Rectangle* dest,Flush* sink,bool serial=false,bool ready=false){
        const Stencil& s=t.s;out.clear();
        D edge=D(s.pool*s.step)*s.view.s.pitch;
        if(s.sparse){
            out.incident=sites.incident(s.view,t.box);
            if(!out.incident)return;
        }
        if(!skip.open(closed,t.top,t.bottom,t.left,t.right,edge))return;
        L before=sites.hits;
        out.incident=ready||sites.prepare(s.view,t.box,s.mz);
        if(!out.incident||(!ready&&s.view.s.layers==1&&sites.hits==before))return;
        bins.assign(t.nx*t.ny,{});
        for(L l=s.l0;l<s.view.s.layers;l+=2){
            convolve(t,l);sample(t,out);
            if(s.sparse&&serial){
                const auto& p=out.moments.back();sink->axial(out,true,p[0],p[1]);out.moments.clear();
            }
            if(l+2>=s.view.s.layers||(!s.projected&&(l/2+1)%s.pool==0))
                save(t,out,s.projected?0:l/2/s.pool,dest,sink,serial);
        }
    }
};

struct Chart {
    const Stencil& s;
    const Budget& budget;
    Arena &out,&tmp;
    Team& team;
    Sheet made;
    Scans scans;
    vector<Lens> worker;
    vector<Fiber> pages;
    Aperture band;
    Chart(const Stencil& plan,Arena& store,Arena& scratch):s(plan),budget(plan.view.scene.budget),out(store),tmp(scratch),team(plan.view.scene.team),band(plan.view.scene){
        require(&out!=&tmp,"aliased contour buffers");
        made.nx=s.cols;made.ny=s.rows;made.depth=s.levels;made.across=s.tx;made.sparse=s.sparse;
        const L workers=team.size();worker.reserve(workers);
        for(I i=0;i<workers;++i)worker.emplace_back(s.view.scene);
    }
    // For one spatial tile, the expensive operation can be the integer
    // scatter. Split that sum, not the order of any real convolution.
    template<class Ground>void tasks(const Ground& skip,L base,L n,Rectangle* dst,Flush* sink){
        pages.resize(n);
        if(s.tx*s.ty==1&&s.view.s.layers==1){
            Tile t(s,0);
            const L records=s.view.scene.f.n;
            const L cells=2*(t.box.h+2)*(t.box.w+2);
            const L nt=max<L>(1,min<L>(team.size(),records/cells));
            if(nt>1){
                team.each(nt,[&](L a,L b,int){
                    for(L i=a;i<b;++i)worker[i].sites.prepare(s.view,t.box,s.mz,records*i/nt,records*(i+1)/nt);
                });
                auto& total=worker[0].sites.raw;
                for(L i=1;i<nt;++i){
                    const auto& part=worker[i].sites.raw;
                    for(L j=0;j<cells;++j)increase(total[j],part[j]);
                }
                worker[0].observe(t,pages[0],skip,dst,sink,false,true);
                return;
            }
        }
        wave(skip,base,n,dst,sink,0);
    }
    template<class Ground>void wave(const Ground& skip,L base,L n,Rectangle* dst,Flush* sink,L index){
        if(!band.bind(Tile(s,base).box.top,Tile(s,base+n-1).box.bottom)){
            const L first=base/s.tx,last=(base+n-1)/s.tx;
            if(first<last){
                const L next=(first+(last-first+1)/2)*s.tx;
                ++band.divisions;
                wave(skip,base,next-base,dst,sink,index);
                wave(skip,next,base+n-next,dst,sink,index+next-base);
                return;
            }
        }
        for(auto& lens:worker){
            lens.sites.source.head.shared=band.starts;
            lens.sites.source.code.shared=band.words;
        }
        std::atomic<L> next=0;
        team.each(min<L>(n,team.size()),[&](L,L,int k){
            for(L j;(j=next.fetch_add(1,std::memory_order_relaxed))<n;)
                worker[k].observe(Tile(s,base+j),pages[index+j],skip,dst,sink);
        });
    }
    void record(Imprint& survey,L id,Fiber& tile){
        made.high=max(made.high,tile.top/D(unit*unit));made.seen+=tile.seen;
        if(!s.sparse||tile.incident){
            ++made.tiles;
            for(L k=0;k<3;++k)made.counts[k]+=L(tile.sums[k]);
            survey.add(id,tile.sums);
        }
    }
    template<class Ground>void dense(const Ground& skip){
        made.values.create(out,s.rows*s.cols,1);
        Imprint survey(made.survey,out,s.tx*s.ty);
        const L edge=s.tile/s.pool;
        const L per=edge*edge*(L(sizeof(array<D,2>))+1)+L(sizeof(Fiber));
        const L take=max<L>(1,budget.band/per);
        const L rows=max<L>(1,take/s.tx);
        Rectangle r;
        for(L head=0;head<s.ty;head+=rows){
            Arena::Scope wave(tmp);
            const L stop=min(s.ty,head+rows);
            const L y=head*edge,h=min(stop*edge,s.rows)-y;
            Column later;
            if(s.tx>take)later.create(tmp,s.cols*h,sizeof(array<D,2>));
            for(L col=0;col<s.tx;col+=take){
                const L x=col*edge,end=min(s.tx,col+take),w=min(end*edge,s.cols)-x;
                const L first=head*s.tx+col,n=(stop-head)*(end-col);
                r.allocate(y,x,h,w);tasks(skip,first,n,&r,nullptr);
                for(L j=0;j<n;++j)record(survey,first+j,pages[j]);
                if(!later){
                    made.values.write(r.code.data(),y*s.cols,h*w);
                    for(auto& z:r.pairs)scans.add(z);
                }else{
                    for(L j=0;j<h;++j){
                        const L dest=j*s.cols+x;
                        made.values.write(r.code.data()+j*w,y*s.cols+dest,w);
                        later.write(r.pairs.data()+j*w,dest,w);
                    }
                }
            }
            if(later){
                ++made.spills;
                const L cap=min(later.n,row_block);r.pairs.resize(cap);
                for(L at=0;at<later.n;at+=cap){
                    const L n=min(cap,later.n-at);later.read(r.pairs.data(),at,n);
                    for(L j=0;j<n;++j)scans.add(r.pairs[j]);
                }
            }
        }
        survey.save();
        require(made.tiles==s.tx*s.ty,"incomplete contour survey");
    }
    template<class Ground>void sparse(const Ground& skip){
        Arena::Scope life(tmp);
        Runs<Hit> ordered(tmp,s.rows*s.cols*s.levels,budget.sparse);
        Imprint survey(made.survey,out,s.tx*s.ty);
        Flush sink{ordered,scans};
        const L edge=s.tile/s.pool;
        const D per=sizeof(Fiber)+2.*(D(edge*edge)*sizeof(Hit)*D(s.levels)+D(s.samples)*sizeof(array<D,2>));
        const L step=max<L>(1,L(budget.band/per));
        const bool serial=per>budget.band;
        const L count=s.ty*s.tx;
        for(L at=0;at<count;at+=step){
            const L n=min(step,count-at);
            if(serial){pages.resize(1);worker[0].observe(Tile(s,at),pages[0],skip,nullptr,&sink,true);}
            else tasks(skip,at,n,nullptr,&sink);
            for(L j=0;j<n;++j){
                auto& tile=pages[j];record(survey,at+j,tile);
                for(const Hit& h:tile.hits)ordered.add(h);
                for(const auto& pair:tile.moments)scans.add(pair);
            }
        }
        survey.save();ordered.finish();made.spills+=ordered.runs();
        made.values.create(out,made.seen,sizeof(Hit));
        Column::Buffer<Hit> target(made.values);
        L previous=-1;
        ordered.visit([&](const Hit& hit){
            require(hit.key>previous,"duplicate volume voxel");
            previous=hit.key;target.append(hit);
        });
        target.finish(made.seen);
    }
    template<class Ground>Sheet run(const Ground& skip){
        if(s.sparse)sparse(skip);else dense(skip);
        made.contrast=scans.bulk>0.?scans.lift/scans.bulk:0.;
        for(auto& w:worker){made.visits+=w.sites.visits;made.hits+=w.sites.hits;made.rereads+=w.sites.flushes;}
        made.bands=band.refills;made.band_bytes=band.reads;made.subdivided=band.divisions;
        return made;
    }
};
} // namespace septum_stream::beam
