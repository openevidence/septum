#pragma once
#include "stream_columns.hpp"
#include <chrono>

namespace septum_stream::cut {
using std::array;
using S=int16_t;
using Time=std::chrono::steady_clock;
inline D elapsed(Time::time_point begin){return std::chrono::duration<D>(Time::now()-begin).count();}
inline void check(bool good){if(!good)throw std::logic_error("inconsistent cut or exposure");}
constexpr B empty=255,off=254;
struct Shape {
    I h,w,n;
    Shape(I rows,I columns):h(rows),w(columns),n(0){
        require(h>0&&w>0&&L(h)*w<INT32_MAX,"invalid cut geometry");n=h*w;
    }
    Shape coarser()const{return Shape(1+(h-1)/2,1+(w-1)/2);}
    bool has(I y,I x)const noexcept{return U(y)<U(h)&&U(x)<U(w);}
};
struct Tile {
    I row,col,h,w;
    I bottom()const noexcept{return row+h;}
    I right()const noexcept{return col+w;}
};
struct Limits {
    L space=384LL<<20,cache=40LL<<20,orphans=1LL<<17;
    I edge=256;
};
struct Count {
    L read=0,written=0,peak=0,slots=0,loads=0,dirty=0,spilled=0;
    array<L,3> classes{};
};
struct Memory {
    Arena& scratch;
    Team& team;
    const Limits limit;
    Count stats;
    L live=0;
    explicit Memory(Arena& a,Team& t,Limits cap):scratch(a),team(t),limit(cap){
        require(cap.space>=0&&cap.edge>=2&&!(cap.edge&1)&&cap.edge<INT16_MAX&&cap.orphans>=4&&cap.cache>0,
                "invalid cut workspace");
        stats.read=a.read.load();stats.written=a.written.load();
    }
    bool claim(L n){
        check(n>=0);
        if(n>limit.space-live){++stats.spilled;return false;}
        live+=n;stats.peak=max(stats.peak,live);return true;
    }
    Count finish(){
        Count r=stats;r.read=scratch.read.load()-stats.read;r.written=scratch.written.load()-stats.written;return r;
    }
};
struct Space {
    Memory& mem;L keep=0;
    explicit Space(Memory& m):mem(m){}
    Space(const Space&)=delete;Space& operator=(const Space&)=delete;
    bool reserve(L n){check(!keep);if(mem.claim(n)){keep=n;return true;}return false;}
    ~Space(){mem.live-=keep;}
};

template<class T>struct Plane {
    static_assert(std::is_trivially_copyable_v<T>);
    Space area;
    const Shape size;
    Column backing;
    Raw<T> owned;
    const T* direct=nullptr;
    explicit Plane(Memory& m,Shape shape,Column source={}):area(m),size(shape){
        if(source)require(source.n==size.n&&source.bytes==I(sizeof(T)),"wrong matrix column");
        if(area.reserve(L(size.n)*L(sizeof(T)))){
            owned=local_array<T>(size.n);direct=owned.get();
            if(source)source.read(owned.get(),0,size.n);
        }else if(source)backing=source;
        else backing.create(m.scratch,size.n,sizeof(T));
    }
    Plane(Memory& m,Shape shape,const T* host):area(m),size(shape),direct(host){check(host);}
    void fetch(T* p,L at,L n)const{
        if(direct)std::memcpy(p,direct+at,n*L(sizeof(T)));
        else backing.read(p,at,n);
    }
    void store(const T* p,L at,L n){
        check(n>=0&&at>=0&&at<=size.n-n);
        if(direct)std::memcpy(owned.get()+at,p,n*L(sizeof(T)));
        else backing.write(p,at,n);
    }
    struct View {
        const Plane& p;
        const T* data;
        I row=0,col=0,w;
        vector<T> cache;
        explicit View(const Plane& src):p(src),data(p.direct),w(p.size.w){}
        void cover(I y,I x,I h,I width){
            if(p.direct)return;
            row=max(0,y);col=max(0,x);
            I end=I(min<L>(p.size.h,L(y)+h));
            w=I(min<L>(p.size.w,L(x)+width))-col;
            check(row<end&&w>0);
            const size_t items=size_t(end-row)*w;
            if(cache.size()<items){vector<T>().swap(cache);cache.resize(items);}
            data=cache.data();
            if(w==p.size.w)p.fetch(cache.data(),L(row)*w,L(end-row)*w);
            else for(I j=row;j<end;++j)p.fetch(cache.data()+L(j-row)*w,L(j)*p.size.w+col,w);
        }
        const T& operator()(I y,I x)const noexcept{return data[(y-row)*w+(x-col)];}
    };
};
using Price=array<S,256>;
struct Unary {I value;I seen;};
struct Whole {L value;I east,south;};
using Flux=array<I,2>;
using ShortFlux=array<S,2>;

// A cell of level d is the clipped square of side 2^d in the base
// plane. Its unary is a sum over at most that area. A face, if the
// adjoining block exists, is a sum of at most its transverse side.
// This is an integer coordinate change on all possible inputs of the
// given shape and unary type, independent of the active pattern.
struct Word {
    L bias=0;
    I bits=0,width=sizeof(Whole);
    Q mask=0;
    Word()=default;
    Word(Shape base,L side,L magnitude){
        const L h=min<L>(side,base.h),w=min<L>(side,base.w);
        const L across=max(side<base.h?w:0,side<base.w?h:0);
        bias=h*w*magnitude;bits=I(std::bit_width(Q(across)));mask=(Q(1)<<bits)-1;
        // At most INT32_MAX-1 unit cells with absolute unary <=2^31.
        const I size=I(std::bit_width(2*Q(bias)))+2*bits;
        width=size<=16?2:size<=32?4:size<=64?8:sizeof(Whole);
    }
    Whole read(const B* in)const noexcept{
        if(width==sizeof(Whole))return load_word<Whole>(in);
        Q q=load_code(in,width);
        return {L(q>>(2*bits))-bias,I((q>>bits)&mask),I(q&mask)};
    }
    void write(B* out,Whole x)const noexcept{
        if(width==sizeof(Whole)){save_word(out,x);return;}
        Q q=(Q(x.value+bias)<<(2*bits))|(Q(x.east)<<bits)|Q(x.south);
        save_code(out,width,q);
    }
};

template<>struct Plane<Whole> {
    Space area;
    const Shape size;
    const Word word;
    Column backing;
    Raw<B> owned;
    const B* direct=nullptr;
    Plane(Memory& m,Shape shape,Word format):area(m),size(shape),word(format){
        const L bytes=L(size.n)*word.width;
        if(area.reserve(bytes)){owned=local_array<B>(bytes);direct=owned.get();}
        else backing.create(m.scratch,size.n,word.width);
    }
    Whole at(L i)const noexcept{return word.read(direct+i*word.width);}
    struct View {
        const Plane& p;
        const B* data;
        I row=0,col=0,w;
        Raw<B> cache;
        L length=0;
        explicit View(const Plane& src):p(src),data(p.direct),w(p.size.w){}
        void cover(I y,I x,I h,I width){
            if(p.direct)return;
            row=max(0,y);col=max(0,x);
            I end=I(min<L>(p.size.h,L(y)+h));
            w=I(min<L>(p.size.w,L(x)+width))-col;
            check(row<end&&w>0);
            const L bytes=L(end-row)*w*p.word.width;
            if(bytes>length){cache.reset();cache=local_array<B>(bytes);length=bytes;}
            if(w==p.size.w)p.backing.read(cache.get(),L(row)*w,L(end-row)*w);
            else for(I j=row;j<end;++j)
                p.backing.read(cache.get()+L(j-row)*w*p.word.width,L(j)*p.size.w+col,w);
            data=cache.get();
        }
        Whole operator()(I y,I x)const noexcept{return p.word.read(data+(L(y-row)*w+(x-col))*p.word.width);}
    };
};


template<class T>struct Surface {
    using Value=T;
    const Plane<T>& plane;
    const Shape size;
    const Price* costs;
    explicit Surface(const Plane<T>& v,const Price* rates=nullptr):plane(v),size(v.size),costs(rates){
        if constexpr(std::is_same_v<T,B>)check(rates);
    }
    struct Read {
        typename Plane<T>::View view;
        const Shape g;
        const Price* costs;
        explicit Read(const Surface& src):view(src.plane),g(src.size),costs(src.costs){}
        void cover(const Tile& t){view.cover(t.row-1,t.col-1,t.h+2,t.w+2);}
        bool seen(I y,I x)const noexcept{
            if(!g.has(y,x))return false;
            if constexpr(std::is_same_v<T,B>)return view(y,x)!=empty;
            else if constexpr(std::is_same_v<T,Unary>)return view(y,x).seen!=0;
            else return true;
        }
        Whole get(I y,I x)const noexcept{
            if constexpr(std::is_same_v<T,Whole>)return g.has(y,x)?view(y,x):Whole{};
            else{
                if(!seen(y,x))return {};
                I p;
                if constexpr(std::is_same_v<T,B>)p=(*costs)[view(y,x)];
                else p=view(y,x).value;
                return {p,seen(y,x+1),seen(y+1,x)};
            }
        }
        B mark(I y,I x,bool selected)const noexcept{
            if(!seen(y,x))return empty;
            if(!selected)return off;
            if constexpr(std::is_same_v<T,B>)return view(y,x);
            else return 0;
        }
    };
};

template<class T>void reduce(const Surface<T>& input,Plane<Whole>& target,Team& pool,I workers){
    const Shape g=target.size;
    const I nt=min(g.h,workers);
    pool.each(nt,[&](L a,L b,int){
        typename Surface<T>::Read src(input);
        const I count=I(min<L>(g.w,row_block));const L stride=target.word.width;
        Raw<B> packet;if(!target.direct)packet=local_array<B>(count*stride);
        for(I y=I(a*g.h/nt);y<I(b*g.h/nt);++y)for(I x=0;x<g.w;){
            const I len=min(g.w-x,count);
            const L at=L(y)*g.w+x;
            B* out=target.direct?target.owned.get()+at*stride:packet.get();
            src.cover({2*y,2*x,2,2*len});
            for(I j=0;j<len;++j){
                I r=2*y,c=2*(x+j);
                const auto u=src.get(r,c),v=src.get(r,c+1),w=src.get(r+1,c+1),z=src.get(r+1,c);
                target.word.write(out+j*stride,{u.value+v.value+w.value+z.value,v.east+w.east,z.south+w.south});
            }
            if(!target.direct)target.backing.write(out,at,len);
            x+=len;
        }
    });
}
} // namespace septum_stream::cut
