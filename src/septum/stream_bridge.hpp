#pragma once
#include "stream_crown.hpp"

namespace septum_stream::bridge {
using Point=crown::Center;
struct Best {
    D square=std::numeric_limits<D>::infinity();
    D radius=std::numeric_limits<D>::infinity();
    template<int Axes>void offer(const Point& x,const Point& y)noexcept{
        if(&x==&y)return;
        D dx=y.x-x.x,dy=y.y-x.y,value=dx*dx+dy*dy;
        if constexpr(Axes==3){D dz=y.z-x.z;value+=dz*dz;}
        if(value<square||(value==square&&y.rms<radius)){square=value;radius=y.rms;}
    }
    D gap(const Point& p)const noexcept{
        D v=std::sqrt(square)-p.rms-radius;
        return v>0.?v:0.;
    }
};
// A split uses one exact center as its separating plane. A far side is
// eliminated only when the perpendicular distance exceeds the current
// radius strictly: an equally close neighbor may have a smaller RMS.
template<int Axes>struct Tree {
    static constexpr L line=64/sizeof(Point);
    static D at(const Point& a,int d)noexcept{return d==0?a.x:d==1?a.y:a.z;}
    static int next(int d)noexcept{return d+1==Axes?0:d+1;}
    static void divide(Point* a,L n,int d){
        if(n<=line)return;
        const L k=n/2;
        std::nth_element(a,a+k,a+n,[d](const Point& x,const Point& y){return at(x,d)<at(y,d);});
        divide(a,k,next(d));divide(a+k+1,n-k-1,next(d));
    }
    static void query(const Point* a,L n,int d,const Point& x,Best& best,D least)noexcept{
        // Even at zero distance a smaller radius can still win.
        if(!n||(best.square==0.&&best.radius<=least))return;
        if(n<=line){for(L j=0;j<n;++j)best.offer<Axes>(x,a[j]);return;}
        const L k=n/2;
        D diff=at(x,d)-at(a[k],d);best.offer<Axes>(x,a[k]);
        if(diff<0.){
            query(a,k,next(d),x,best,least);
            if(diff*diff<=best.square)query(a+k+1,n-k-1,next(d),x,best,least);
        }else{
            query(a+k+1,n-k-1,next(d),x,best,least);
            if(diff*diff<=best.square)query(a,k,next(d),x,best,least);
        }
    }
};
struct Budget {L live=204LL<<20,order=48LL<<20;};
struct Study {D gap=0.;L blocks=0,scans=0,external=0;};
template<int Axes,class Witness>
Study measure(const Column& centers,Arena& temp,Team& team,Witness trace,Budget b={}){
    Study s;const L m=centers.n;
    require(centers.bytes==sizeof(Point)&&m>=0&&m<=INT32_MAX,"invalid center table");
    if(m<2)return s;
    const bool fits=m<=b.live/L(sizeof(Point)+sizeof(Best));
    const L bound=fits?m:max<L>(1,b.live/L(2*sizeof(Point)+sizeof(Best)));
    const L blocks=1+(m-1)/bound,width=1+(m-1)/blocks;
    Arena::Scope hold(temp);Runs<D> gaps(temp,m,max<L>(b.order,1<<16));
    vector<Point> left(width),right(fits?0:width);
    vector<Best> near(width);
    for(L i=0;i<m;i+=width){
        ++s.blocks;L n=min(width,m-i);centers.read(left.data(),i,n);
        // Rotate the query block before the first search, never after
        // partial results have been associated with its coordinates.
        Tree<Axes>::divide(left.data(),n,0);
        std::fill_n(near.data(),n,Best{});
        for(L j=0;j<m;j+=width){
            ++s.scans;const L size=min(width,m-j);Point* a;
            if(j==i)a=left.data();
            else{
                centers.read(right.data(),j,size);a=right.data();
                Tree<Axes>::divide(a,size,0);
            }
            D least=a[0].rms;for(L k=1;k<size;++k)least=min(least,a[k].rms);
            team.each(n,[&](L lo,L hi,int){
                for(L k=lo;k<hi;++k)Tree<Axes>::query(a,size,0,left[k],near[k],least);
            });
        }
        for(L j=0;j<n;++j){D gap=near[j].gap(left[j]);trace(left[j],gap,near[j]);gaps.add(gap);}
    }
    gaps.finish();s.external=gaps.runs();L index=0;D a=0.,z=0.;
    gaps.visit([&](D v){if(index==(m-1)/2)a=v;if(index==m/2)z=v;++index;});
    require(index==m,"missing nuclear gap");s.gap=.5*(m%2?z:.5*(a+z));return s;
}
} // namespace septum_stream::bridge
