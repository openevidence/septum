#pragma once
#include "stream_near.hpp"
#include "stream_support.hpp"

namespace septum_stream::room {
struct Budget {L bits=8LL<<20;};
struct Interval {
    F lo=0.,high=0.;
    template<int Dim>void measure(const near::Atlas<Dim>& index,Team& team){
        if constexpr(Dim==3){
            const auto& f=index.f;
            vector<F> a(team.size(),std::numeric_limits<F>::infinity()),b(team.size(),-std::numeric_limits<F>::infinity());
            team.each(f.n,[&](L lo,L hi,int worker){
                Window w(f);
                for(L at=lo;at<hi;at+=row_block){
                    L n=min(row_block,hi-at);w.load(at,n,layer);
                    for(L j=0;j<n;++j){
                        F z=F(w.z(j)*index.depth);a[worker]=min(a[worker],z);b[worker]=max(b[worker],z);
                    }
                }
            });
            lo=*std::min_element(a.begin(),a.end());high=*std::max_element(b.begin(),b.end());
        }
    }
    D height()const{return D(high-lo);}
};
inline L count(D x){require(x>=0.&&x<D(INT64_MAX),"raster dimension");return L(x);}
inline L product(L m,L n){require(m>0&&n>0&&m<=INT64_MAX/n,"raster area");return m*n;}

// Divide stored support coordinates in double precision.
// Query centres are double before casting. The 3-by-3 dilation is an OR
// at read time; the sheet itself contains only actual support pixels.
struct Halo {
    const L rows,cols,words;
    Array<Q> packed;
    bool external;
    template<int Dim>Halo(const near::Atlas<Dim>& index,D width,Arena& scratch,Budget cap):
        rows(count(index.f.grid.ly/width)+3),cols(count(index.f.grid.lx/width)+3),
        words(1+(product(rows,cols)-1)/64),packed(scratch,words,cap.bits),external(packed.keep<words){
        Arena::Scope scope(scratch);Paged<Q> raw(scratch,words,cap.bits);
        auto bin=[&](F x){return count(D(x)/width)+1;};
        typename near::Atlas<Dim>::Read reader(index);
        for(L j=0;j<index.work.candidates;++j){
            auto v=reader.point(j);L r=bin(v.v[1]),c=bin(v.v[0]);
            require(r<rows&&c<cols,"raster support outside field");
            L k=r*cols+c;raw[k/64]|=Q(1)<<(k%64);
        }
        vector<Q> page(min(words,row_block));
        for(L j=0;j<words;j+=row_block){
            L n=min(words-j,row_block);
            for(L k=0;k<n;++k)page[k]=raw[j+k];
            packed.store(j,page.data(),n);
        }
    }
    struct Reader {
        Array<Q>::Reader data;
        const L stride;
        explicit Reader(const Halo& h):data(h.packed),stride(h.cols){}
        bool ask(L r,L c){
            for(L y=r-1;y<=r+1;++y){
                L at=y*stride+c;
                for(L i=at-1;i<=at+1;++i)if((data[i/64]>>(i%64))&1u)return true;
            }
            return false;
        }
    };
};
struct Lattice {
    const L rows,cols,planes,points;
    const D dx,dy,dz,z0;
    static L ticks(D length,D pitch){return max<L>(1,count(length/pitch));}
    Lattice(const Grid& g,const Interval& z,D pitch):
        rows(ticks(g.ly,pitch)),cols(ticks(g.lx,pitch)),planes(ticks(z.height(),pitch)),
        points(product(product(rows,cols),planes)),dx(g.lx/D(cols)),dy(g.ly/D(rows)),dz(z.height()/D(planes)),z0(z.lo){}
};
struct Measure {
    vector<L> counts;
    L skipped=0,blocked=0,asked=0,beyond=0,inner=0;
    explicit Measure(L length):counts(length+1){}
    void add(const Measure& m){
        skipped+=m.skipped;blocked+=m.blocked;asked+=m.asked;beyond+=m.beyond;inner+=m.inner;
        for(size_t j=0;j<counts.size();++j)counts[j]+=m.counts[j];
    }
    bool more()const{return skipped||beyond;}
};
struct Quiet {
    void operator()(const Measure&,const Lattice&,D,bool)const{}
};
// The physical raster uses double centres and binary32 radii and bins.
template<int Dim,class Spacing,class Observe=Quiet>
vector<D> sample(const near::Atlas<Dim>& index,const atlas::Layers& layers,D step,L last,
                 Spacing initial,Team& team,Arena& temp,Budget cap={},Observe observe={}){
    require(step>0.&&last>0,"invalid distance scale");
    const auto& g=index.f.grid;
    vector<D> answer(last+1);
    Interval z;z.measure(index,team);
    D pitch=initial(z.height()),inner=0.,outer=16.*pitch;
    L finest=0;
    require(pitch>0.&&std::isfinite(pitch),"invalid raster spacing");
    for(;;){
        Arena::Scope scope(temp);
        Lattice image(g,z,pitch);
        if(!finest)finest=image.points;
        Halo halo(index,outer,temp,cap);
        F low=F(inner),high=F(outer);
        vector<Measure> records(team.size(),Measure(last));
        const L per_line=max<L>(1,min<L>(image.cols,4096));
        const L cuts=near::div_up(image.cols,per_line);
        team.each(image.rows*cuts,[&](L lo,L hi,int worker){
            Halo::Reader check(halo);auto exclude=atlas::Exclusion{layers}.local();
            typename near::Atlas<Dim>::Read reader(index);auto& m=records[worker];
            for(L c=lo;c<hi;++c){
                const L i=c/cuts,begin=(c%cuts)*per_line,end=min(image.cols,begin+per_line);
                const D y=(D(i)+.5)*image.dy;
                const L r=count(y/outer)+1;
                require(r+1<halo.rows,"outside raster row");
                L old=-1;bool ask=false;
                for(L j=begin;j<end;++j){
                    const D x=(D(j)+.5)*image.dx;
                    const L b=count(x/outer)+1;
                    if(b!=old){
                        require(b+1<halo.cols,"outside raster column");
                        old=b;ask=check.ask(r,b);
                    }
                    if(!ask){m.skipped+=image.planes;continue;}
                    if(exclude.holds(y,x)){m.blocked+=image.planes;continue;}
                    m.asked+=image.planes;
                    for(L k=0;k<image.planes;++k){
                        const F q[3]={F(x),F(y),F(image.z0+(D(k)+.5)*image.dz)};
                        F distance=std::sqrt(F(index.nearest(reader,q).distance));
                        if(D(distance)>high){++m.beyond;continue;}
                        if(inner>0.&&D(distance)<=low){++m.inner;continue;}
                        D bin=D(distance/F(step));
                        ++m.counts[L(min(bin,D(last)))];
                    }
                }
            }
        });
        Measure sum(last);for(auto& r:records)sum.add(r);
        L accounted=sum.skipped+sum.blocked+sum.asked,kept=sum.beyond+sum.inner;
        D scale=D(finest)/D(image.points);
        for(L k=0;k<=last;++k){kept+=sum.counts[k];answer[k]+=D(sum.counts[k])*scale;}
        require(accounted==image.points&&kept==sum.asked,"missing raster position");
        observe(sum,image,pitch,halo.external);
        if(!sum.more()||outer>g.lx+g.ly+z.height())return answer;
        pitch*=2.;inner=outer;outer*=2.;
    }
}
} // namespace septum_stream::room
