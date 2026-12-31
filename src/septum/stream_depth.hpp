#pragma once
#include "stream_contour.hpp"

namespace septum_stream::axial {
using Pair=std::array<D,2>;
using Score=std::array<L,4>;
using beam::GridImage;
using beam::Box;
using beam::Sites;

struct Plan {
    D pitch;
    L h,w,depth,step,rad,edge;
    vector<D> k,kz;
    L m()const noexcept{return L(k.size())-1;}
    L mz()const noexcept{return L(kz.size())-1;}
    L ny()const{return beam::ceil_div(h,step);}
    L nx()const{return beam::ceil_div(w,step);}
    L rows()const{return beam::ceil_div(ny(),edge);}
    L cols()const{return beam::ceil_div(nx(),edge);}
};

template<class Row>inline Pair smooth(const Plan& p,L z,Row sample){
    Pair value=sample(z);
    for(auto& a:value)a*=p.kz[0];
    for(L d=1;d<=min(p.depth,p.mz());++d){
        if(z<d&&z+d>=p.depth)continue;
        auto v=sample(z>=d?z-d:z+d);
        if(z>=d&&z+d<p.depth){auto hi=sample(z+d);v[0]+=hi[0];v[1]+=hi[1];}
        value[0]+=p.kz[d]*v[0];value[1]+=p.kz[d]*v[1];
    }
    return value;
}
inline void profile(const Field& f,const Plan& p,const beam::Sample& view,Array<Pair>& dst,Arena& temp,L workspace){
    Arena::Scope inner(temp);
    Paged<Pair> totals(temp,p.depth,workspace);
    Window data(f);vector<B> rail(min(f.n,row_block));
    // A large weighted plane may exceed 53 bits. Keep even that case in
    // the original observation order, with the original FP additions.
    for(L at=0;at<f.n;at+=row_block){
        L n=min(f.n-at,row_block);data.load(at,n,layer|weights);f.half.read(rail.data(),at,n);
        for(L i=0;i<n;++i)totals[view.height(data.z(i))][rail[i]]+=D(data.units(i));
    }
    vector<Pair> buf(min(p.depth,row_block));
    for(L at=0;at<p.depth;at+=row_block){
        L n=min(p.depth-at,row_block);
        for(L i=0;i<n;++i)buf[i]=smooth(p,at+i,[&](L z){return totals[z];});
        dst.store(at,buf.data(),n);
    }
}

struct Tile {
    L y,x,h,w;
    Box box;
    Tile(const GridImage& im,const Plan& p,L id):y(id/p.cols()*p.edge),x(id%p.cols()*p.edge),
        h(min(p.ny()-y,p.edge)),w(min(p.nx()-x,p.edge)),
        box(im.scene.f.grid,p.pitch,y*p.step-p.m(),x*p.step-p.m(),h*p.step+2*p.m(),w*p.step+2*p.m()){}
};

// Each true y-row contains all x phases, each phase contains both rails.
// Consecutive output locations at an arbitrary symmetric tap are consecutive
// pairs in the same phase; neither operand must be gathered per site.
struct Shape {
    L m=0,step=0,phase=0,span=0,origin=0;
    vector<L> horizontal,cols;
    L column(L x)const{return 2*((x%step)*phase+x/step);}
    void set(const Tile& t,const Plan& p){
        m=p.m();step=p.step;phase=beam::ceil_div(t.box.w+2,step);
        span=2*step*phase;origin=m+step/2+1;
        horizontal.resize(2*m+1);
        for(L j=0;j<=2*m;++j)horizontal[j]=column(j+origin-m);
        cols.resize(t.box.w+2);
        for(L j=0;j<t.box.w+2;++j)cols[j]=column(j);
    }
};

// A narrow plane is legal only for a proven upper bound on *all*
// deposited mass in a tile. Unbounded tilings use a checked wide plane.
template<class Word>struct Phases {
    Shape a;
    vector<Word> sums;
    vector<D> line;
    void prepare(const Tile& t,const Plan& p){
        a.set(t,p);sums.resize((t.box.h+2)*a.span);line.resize(a.span);
    }
    void add(L row,L col,L value){
        auto& v=sums[row*a.span+col];
        if constexpr(std::is_same_v<Word,I>)v+=I(value);
        else beam::increase(v,value);
    }
    void scatter(const beam::Stamp& e,L stride){
        const L y=e.index/stride,x=e.index%stride/2,rail=e.index&1;
        const L u=e.fraction%beam::unit,v=e.fraction/beam::unit;
        const L left=a.cols[x]+rail,right=a.cols[x+1]+rail;
        const L top=e.mass*(beam::unit-v),base=e.mass*v;
        add(y,left,top*(beam::unit-u));add(y,right,top*u);
        add(y+1,left,base*(beam::unit-u));add(y+1,right,base*u);
    }
    void row(const D* __restrict__ k,L y,L width,D* __restrict__ out)noexcept{
        const L pitch=a.span;
        const Word* __restrict__ p=sums.data()+(a.origin+y*a.step)*pitch;
        D* __restrict__ dst=line.data();
        for(L j=0;j<pitch;++j)dst[j]=k[0]*D(p[j]);
        for(L d=1;d<=a.m;++d){
            const Word* lo=p-d*pitch;const Word* hi=p+d*pitch;
            // Two nonnegative signed words always fit the unsigned sum.
            using Unsigned=std::make_unsigned_t<Word>;
            for(L j=0;j<pitch;++j)dst[j]+=k[d]*D(Unsigned(lo[j])+Unsigned(hi[j]));
        }
        const L* q=a.horizontal.data()+a.m;
        for(L j=0;j<width;++j)out[j]=k[0]*dst[q[0]+j];
        for(L d=1;d<=a.m;++d){
            const D* lo=dst+q[-d];const D* hi=dst+q[d];
            for(L j=0;j<width;++j)out[j]+=k[d]*(lo[j]+hi[j]);
        }
    }
    void plane(const GridImage& im,const Tile& t,Sites& bins,const Plan& p,L z,D* dest){
        if(bins.replay){
            // A large aperture has no stored list of deposits. Recover the
            // one integer plane directly and transpose it by the same index.
            bins.through(im,t.box,z);const L* values=bins.at(z);
            for(L y=0;y<t.box.h+2;++y)for(L x=0;x<t.box.w+2;++x){
                auto* q=sums.data()+y*a.span+a.cols[x];
                const L* u=values+y*bins.stride+2*x;
                q[0]=Word(u[0]);q[1]=Word(u[1]);
            }
        }else{
            if(bins.position==L(bins.stamps.size())||bins.stamps[bins.position].layer>z){
                std::fill_n(dest,2*t.h*t.w,0.);return;
            }
            std::fill(sums.begin(),sums.end(),Word{});
            while(bins.position<L(bins.stamps.size())&&bins.stamps[bins.position].layer==z)
                scatter(bins.stamps[bins.position++],bins.stride);
        }
        for(L i=0;i<t.h;++i)row(p.k.data(),i,2*t.w,dest+2*i*t.w);
    }
};
inline int sign(D a,D b,D c,D x,D y,D z){
    const D ab=a*y-b*x,ac=a*z-c*x;
    const int plus=(a>b)&(a>c)&(ab>0.)&(ac>0.);
    const int minus=(a<b)&(a<c)&(ab<0.)&(ac<0.);
    return plus-minus;
}
inline void test(const D* __restrict__ a,const D* __restrict__ b,const D* __restrict__ c,
                const Pair& x,const Pair& y,const Pair& z,L n,I* __restrict__ v){
    for(L j=0;j<n;++j){
        I u=sign(a[2*j],b[2*j],c[2*j],x[0],y[0],z[0]);
        I w=sign(a[2*j+1],b[2*j+1],c[2*j+1],x[1],y[1],z[1]);
        v[j]+=(u+w)==2;v[j+n]+=(u+w)==-2;v[j+2*n]+=(u*w<0);
    }
}
struct Ring {
    const GridImage& im;
    const Plan& p;
    Array<Pair>::Reader mid,before,after;
    Sites bins;
    Phases<I> narrow;
    Phases<L> wide;
    Score total{};
    vector<I> votes;
    vector<D> lateral,smoothed,nothing;
    Ring(const GridImage& scene,const Plan& g,const Array<Pair>& a):im(scene),p(g),
        mid(a),before(a),after(a),bins(im.scene){}
    template<class Word,class Observer>void count(const Tile& t,Phases<Word>& stage,Observer& point){
        const L area=t.h*t.w;
        const L na=min(p.depth,2*p.mz()+1),nb=min(p.depth,2*p.rad+1);
        stage.prepare(t,p);votes.assign(3*area,0);lateral.resize(2*na*area);smoothed.resize(2*nb*area);nothing.assign(2*area,0.);
        auto flat=[&](L q){return lateral.data()+q%na*(2*area);};
        auto full=[&](L q){return smoothed.data()+q%nb*(2*area);};
        const L border=((p.depth-1)/2)%2;
        L next=0;
        // Every layer is asked, those at the ends against an empty layer outside.
        auto ask=[&](L c){
            if(c<0||c%2!=border)return;
            const bool below=c>=p.rad,above=c+p.rad<p.depth;
            Pair x=mid[c],y{1.,1.},h{1.,1.};
            if(below)y=before[c-p.rad];
            if(above)h=after[c+p.rad];
            test(full(c),below?full(c-p.rad):nothing.data(),above?full(c+p.rad):nothing.data(),x,y,h,area,votes.data());
        };
        for(L z=0;z<p.depth;++z){
            while(next<=min(p.depth-1,z+p.mz())){
                stage.plane(im,t,bins,p,next,flat(next));
                point(false,next,flat(next));++next;
            }
            D* __restrict__ out=full(z);
            const D* __restrict__ base=flat(z);const D* k=p.kz.data();
            for(L j=0;j<2*area;++j)out[j]=k[0]*base[j];
            for(L d=1;d<=min(p.depth,p.mz());++d){
                if(z>=d&&z+d<p.depth){
                    const D* a=flat(z-d);const D* r=flat(z+d);
                    for(L j=0;j<2*area;++j)out[j]+=k[d]*(a[j]+r[j]);
                }else if(z>=d||z+d<p.depth){
                    const D* a=flat(z>=d?z-d:z+d);
                    for(L j=0;j<2*area;++j)out[j]+=k[d]*a[j];
                }
            }
            point(true,z,out);
            ask(z-p.rad);
        }
        for(L c=max<L>(0,p.depth-p.rad);c<p.depth;++c)ask(c);
        require(bins.position==L(bins.stamps.size()),"unused axial record");
        for(L i=0;i<t.h;++i)for(L j=0;j<t.w;++j){
            if((i+t.y)*p.step+p.step/2>=p.h||(j+t.x)*p.step+p.step/2>=p.w)continue;
            L a=i*t.w+j;
            for(L k=0;k<3;++k)total[k]+=votes[k*area+a];
            total[3]+=2*min(votes[a],votes[area+a]);
        }
    }
    template<class Observer>void observe(const Tile& t,Observer point){
        if(!bins.prepare(im,t.box,0))return;
        // Each deposit has at most 64² units per input mass. Cells in a
        // symmetric pair are disjoint parts of this same mass budget.
        const L limit=INT32_MAX/(beam::unit*beam::unit);
        const L terms=bins.replay?im.scene.f.n:L(bins.stamps.size());
        const L largest=im.scene.f.weight?L(Mass::maximum):1;
        if(terms<=limit/largest)count(t,narrow,point);
        else count(t,wide,point);
    }
};

struct Sweep {
    const GridImage& im;
    const Plan& p;
    Team& team;
    beam::Aperture band;
    vector<Ring> pack;
    Sweep(const GridImage& a,const Plan& grid,const Array<Pair>& values):im(a),p(grid),team(a.scene.team),band(a.scene){
        pack.reserve(team.size());for(I j=0;j<team.size();++j)pack.emplace_back(im,p,values);
    }
    void run(L first,L end){
        if(!band.bind(Tile(im,p,first).box.top,Tile(im,p,end-1).box.bottom)){
            const L row=first/p.cols(),last=(end-1)/p.cols();
            if(row!=last){
                const L mid=(row+(last-row+1)/2)*p.cols();
                run(first,mid);run(mid,end);return;
            }
        }
        std::atomic<L> next=first;
        team.each(min<L>(end-first,team.size()),[&](L,L,int k){
            auto& t=pack[k];t.bins.source.head.shared=band.starts;t.bins.source.code.shared=band.words;
            for(L j;(j=next.fetch_add(1,std::memory_order_relaxed))<end;)
                t.observe(Tile(im,p,j),[](bool,L,const D*){});
        });
    }
};
inline Score run(const beam::Scene& scene,const Plan& p,Arena& temp,L budget=16LL<<20){
    require(scene.axial&&p.pitch>0&&p.h>0&&p.w>0&&p.edge>0&&p.step>0&&p.rad>0&&p.m()>=0&&p.mz()>=0,
            "invalid axial grid");
    require(p.rows()<=INT64_MAX/p.cols(),"axial grid overflow");
    Arena::Scope work(temp);GridImage im(scene,beam::Sample(p.pitch,p.depth));
    Array<Pair> values(temp,p.depth,budget);profile(scene.f,p,im.s,values,temp,budget);
    Sweep sweep(im,p,values);sweep.run(0,p.rows()*p.cols());
    Score out{};for(auto& r:sweep.pack)for(L j=0;j<4;++j)out[j]+=r.total[j];return out;
}
} // namespace septum_stream::axial
