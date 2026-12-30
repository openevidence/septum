#pragma once
#include "stream_geometry.hpp"
#include "stream_observations.hpp"

namespace septum_stream {
using H=uint16_t;
using Q=uint64_t;

// Columns occupy disjoint regions of scratch. They have no implicit source
// array or mmap. Read and write quantities below are numbers of rows.
struct Column {
    Arena* file=nullptr;
    L start=0,n=0;
    I bytes=0;
    explicit operator bool()const noexcept{return bytes>0;}
    void create(Arena& f,L rows,I width){
        require(rows>=0&&width>=0&&(!width||rows<=INT64_MAX/width),"storage extent");
        file=&f;start=f.book(rows*width);n=rows;bytes=width;
    }
    void read(void* dst,L lo,L len)const{
        require(file&&lo>=0&&len>=0&&lo<=n-len,"outside column read");
        if(bytes&&len)file->fetch(dst,len*bytes,start+lo*bytes);
    }
    void write(const void* src,L lo,L len)const{
        require(file&&lo>=0&&len>=0&&lo<=n-len,"outside column write");
        if(bytes&&len)file->send(src,len*bytes,start+lo*bytes);
    }
    template<class T>struct Buffer {
        Column& col;
        L used=0,at=0;
        vector<T> values;
        explicit Buffer(Column& c,L first=0):col(c),at(first),values(min(c.n,row_block)){
            require(c.bytes==I(sizeof(T)),"wrong column type");
        }
        void flush(){if(used){col.write(values.data(),at,used);at+=used;used=0;}}
        void append(T u){values[used++]=u;if(used==L(values.size()))flush();}
        void finish(L expected){flush();require(at==expected,"incomplete destination column");}
    };
};

template<class T>inline T load_word(const void* src){T result;std::memcpy(&result,src,sizeof(T));return result;}
template<class T>inline void save_word(void* dst,T word){std::memcpy(dst,&word,sizeof(T));}
inline void save_code(B* dst,I bytes,Q z){
    if(bytes==2)save_word(dst,H(z));
    else if(bytes==4)save_word(dst,U(z));
    else save_word(dst,z);
}
inline Q load_code(const B* src,I bytes){
    if(bytes==2)return load_word<H>(src);
    if(bytes==4)return load_word<U>(src);
    return load_word<Q>(src);
}
inline I width_for(L range){return range<=L(UINT16_MAX)+1?2:range<=L(UINT32_MAX)+1?4:8;}

struct PlaneLevels {
    vector<F> table;
    vector<I> offsets;
    I radix=0;
    void set(const vector<D>& source,L size,D step,D offset,bool crop){
        table.reserve(source.size());
        for(D x:source){
            D u=crop?x-offset:x;
            if(u<0.||D(F(u))/step>=D(size))continue;
            table.push_back(F(u));
        }
        auto less=[](F a,F b){return key(a)<key(b);};
        std::sort(table.begin(),table.end(),less);
        table.erase(std::unique(table.begin(),table.end(),[](F a,F b){return key(a)==key(b);}),table.end());
        require(!table.empty()&&table.size()<INT32_MAX,"empty coordinate alphabet");
        offsets.resize(size_t(size+1),0);
        for(F v:table)++offsets[L(D(v)/step)+1];
        for(L i=1;i<=size;++i){radix=max(radix,offsets[i]);offsets[i]+=offsets[i-1];}
    }
    I find(L bin,F v)const{
        const F* base=table.data()+offsets[bin];
        const F* end=table.data()+offsets[bin+1];
        auto p=std::lower_bound(base,end,key(v),[](F a,U b){return key(a)<b;});
        require(p<end&&key(*p)==key(v),"missing cell coordinate");return I(p-base);
    }
    F decode(L bin,I j)const noexcept{return table[offsets[bin]+j];}
};

struct DepthLevels {
    vector<D> table;
    L planes=1;
    I bytes=0;
    template<class T>void set(Measure<T>& measured,Axis& axis,L room){
        if(measured.distinct<=1)return;
        axis.plan(measured);
        D span=axis.p95-axis.p05;
        axis.close(measured,1.,max(span>0?span:axis.width,1e-12),true);
        planes=axis.distinct;
        if(!(axis.height>0))return;
        bytes=8;
        if(axis.distinct+1>room)return;
        Axis::Read read(axis);table.reserve(axis.distinct+1);
        measured.visit(false,[&](D raw,L){
            D v=read(raw);
            if(table.empty()||key(v)!=key(table.back()))table.push_back(v);
        });
        std::sort(table.begin(),table.end(),[](D x,D y){return key(x)<key(y);});
        table.erase(std::unique(table.begin(),table.end(),[](D a,D b){return key(a)==key(b);}),table.end());
        bytes=width_for(table.size());
    }
    Q encode(D v)const{
        if(table.empty())return std::bit_cast<Q>(v);
        auto it=std::lower_bound(table.begin(),table.end(),key(v),[](D x,Q y){return key(x)<y;});
        require(it!=table.end()&&key(*it)==key(v),"missing depth");return Q(it-table.begin());
    }
    D decode(Q code)const{return table.empty()?std::bit_cast<D>(code):table[code];}
};

struct Grid {
    L nx=0,ny=0,cells=0;
    D side=0,scale=0,lx=0,ly=0;
    PlaneLevels x,y;
    DepthLevels z;
    I bytes=8;
    void set(Geography& g,L room){
        nx=g.nx;ny=g.ny;side=g.side;scale=g.scale;lx=g.lx;ly=g.ly;
        require(nx>0&&ny>0&&nx<INT64_MAX/ny,"invalid grid");cells=nx*ny;
        if(!g.horizontals.empty()&&nx+ny<=room){
            x.set(g.horizontals,nx,side,g.origin.x,g.cropped);
            y.set(g.verticals,ny,side,g.origin.y,g.cropped);
            bytes=width_for(L(x.radix)*y.radix);
            if(bytes==8){x=PlaneLevels{};y=PlaneLevels{};}
        }
        vector<D>().swap(g.horizontals);vector<D>().swap(g.verticals);
    }
    L cell(F a,F b)const noexcept{return min(L(D(b)/side),ny-1)*nx+min(L(D(a)/side),nx-1);}
    Q encode(L j,F a,F b)const{
        if(bytes==8)return Q(std::bit_cast<U>(a))|(Q(std::bit_cast<U>(b))<<32);
        return Q(x.find(j%nx,a))+Q(y.find(j/nx,b))*Q(x.radix);
    }
    std::pair<F,F> decode(L j,Q coord)const noexcept{
        if(bytes==8)return {std::bit_cast<F>(U(coord)),std::bit_cast<F>(U(coord>>32))};
        U c=U(coord),m=U(x.radix);
        return {x.decode(j%nx,I(c%m)),y.decode(j/nx,I(c/m))};
    }
};

// Accumulation order for the first frequency sort is the original row
// order. After the stable spatial transpose, it is that new order.
struct Mass {
    D middle=0,lo=0,hi=0,cap=0;
    bool normalized=false,by_gene=false,by_place=false;
    static constexpr D scale=256.;
    static constexpr D maximum=D(1<<24);
    void set(const Measure<D>& measure){
        L first=(measure.n-1)/2;
        Raw<Q> page(local_array<Q>(measure.stats.largest));Q words[2];
        measure.pull(first,measure.n/2-first+1,words,page.get());
        lo=value<D>(measure.pages.front().first);hi=value<D>(measure.pages.back().last);
        middle=(value<D>(words[0])+value<D>(words[measure.n/2-first]))*.5;
        if(!(middle>0.)||!std::isfinite(middle))middle=max(hi,1e-300);
        cap=middle*(maximum/scale);
        normalized=hi>std::numeric_limits<D>::max()/D(measure.n)||hi>cap;
    }
    bool varies(D first)const{return std::abs(lo-first)>1.e-12*std::abs(first)||std::abs(hi-first)>1.e-12*std::abs(first);}
    D norm(D w)const{return min(w,cap)/middle;}
    D frequency(D w)const{return normalized?norm(w):w;}
    U quantize(D w)const{return U(std::clamp(std::nearbyint(norm(w)*scale),1.,maximum));}
};

struct Field {
    std::shared_ptr<Grid> owner;
    Grid& grid;
    Field():owner(std::make_shared<Grid>()),grid(*owner){}
    explicit Field(const std::shared_ptr<Grid>& base):owner(base),grid(*owner){}
    Mass mass;
    L source=0,n=0,genes=0,nuclei=0;
    D gap=0,area=0,area_limit=0,core=0,tall=0;
    Column moments;
    bool collinear=false;
    Column cells,order,coords,layers,gene,nucleus,raw_weight,weight,names,often,half;
    void create(Arena& store){
        cells.create(store,grid.cells+1,4);order.create(store,n,4);
        coords.create(store,n,grid.bytes);layers.create(store,n,grid.z.bytes);
        gene.create(store,n,width_for(genes));
        nucleus.create(store,n,nuclei?width_for(nuclei+1):0);
        raw_weight.create(store,n,mass.by_place?8:0);
        weight.create(store,n,mass.by_place?4:0);
        often.create(store,genes,4);
    }
};
} // namespace septum_stream
