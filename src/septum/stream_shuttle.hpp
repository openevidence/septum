#pragma once
#include "stream_signal.hpp"

namespace septum_stream::signal {
// Linear addresses give a second exact representation of a chart sample.
// Reuse both the local lattice address and the *unrounded* binary64 fraction
// for each coordinate. No interpolation weight is stored in reduced precision.
struct AxisSample {D fraction;U site;};
struct AxisPalette {
    const PlaneLevels& all;
    const L start,limit,pad,step;
    const U shift;
    const D pitch;
    L lo=0,n=0;
    AxisSample* table=nullptr;
    AxisPalette(const PlaneLevels& coordinates,const Frame& f,bool column):
        all(coordinates),start(column?f.c:f.r),limit(start+(column?f.w:f.h)),pad(f.s.pad+1),
        step(column?2:f.s.width),shift(column?0:7),pitch(f.s.law.pitch){
        if(!all.table.empty()){
            const auto& t=all.table;
            auto less=[&](F v,L k){return L(D(v)/pitch)<k;};
            auto a=std::lower_bound(t.begin(),t.end(),start,less);
            auto b=std::lower_bound(a,t.end(),limit,less);
            lo=a-t.begin();n=b-a;
        }
    }
    AxisSample project(F x)const noexcept{
        D v=D(x)/pitch;L q=L(v);D frac=v-D(q);
        return {frac,(U(step*(q-start+pad))<<Shape::shift)|(U(frac*beam::unit+.5)<<shift)};
    }
    void fill(Pass<AxisSample>& data){
        table=data.acquire(n,L(UINT16_MAX)+1,false);
        for(L i=0;i<n;++i)table[i]=project(all.table[lo+i]);
    }
    U encode(U index)const{
        if(all.table.empty())return index;
        require(index>=lo&&index<lo+n,"coordinate outside local image");
        return table?U(index-lo):std::bit_cast<U>(all.table[index]);
    }
    AxisSample at(U code)const noexcept{return table?table[code]:project(std::bit_cast<F>(code));}
};
struct Location {D u,v;U site;};
struct Palette {
    AxisPalette x,y;
    const Frame& f;
    I depth,width=4;
    Palette(const Bank& a,const Frame& area,Pass<AxisSample>& col,Pass<AxisSample>& row):
        x(a.grid.x,area,true),y(a.grid.y,area,false),f(area),depth(f.hi-f.lo<=1?0:width_for(f.hi-f.lo)){
        if(x.n&&y.n&&max(x.n,y.n)<=L(UINT16_MAX)+1){width=2;x.fill(col);y.fill(row);}
    }
    U slab(U site)const noexcept{return U(L(site>>Shape::shift)/f.s.plane+f.first-f.lo);}
    Location point(U i,U j,U layer,U rail)const noexcept{
        const auto a=x.at(i),b=y.at(j);
        const U base=U((f.lo+layer-f.first)*f.s.plane+rail)<<Shape::shift;
        return {a.fraction,b.fraction,base+a.site+b.site};
    }
};

// Physical page format: a pair header followed by its first rail then
// the second. Closed groups also carry their two mass, area and median
// summaries. A crossing group instead carries one original global ID.
constexpr U local=UINT32_MAX;
struct Span {U id,first,last;};
struct Rail {L mass;D flat,median;};
struct Stripe {Rail row[2];};
struct Point {D u,v;U site,gene,mass;F near;I row;};

struct Writer {
    B* base;
    B* p;
    explicit Writer(B* bytes):base(bytes),p(bytes){}
    template<class T>void put(T item){save_word(p,item);p+=sizeof(T);}
    void value(U i,I width){save_code(p,width,i);p+=width;}
    L used()const noexcept{return p-base;}
};
struct Reader {
    const B* p;
    template<class T>T next(){T x=load_word<T>(p);p+=sizeof(T);return x;}
    U code(I width){U i=U(load_code(p,width));p+=width;return i;}
};

template<class Amount,class Proof>struct Format {
    static constexpr bool weighted=std::is_same_v<Amount,Weighted>;
    static constexpr bool observed=std::is_same_v<Proof,Row>;
    const I marker;
    const L cap,max_packet;
    Format(const Facts& p,const Budget& b):marker(width_for(p.genes)),
        cap(max<L>(1,b.stripe/L(sizeof(Atom)))),
        max_packet(cap*(L(sizeof(Span))+L(sizeof(Stripe))+2*4+4+marker+4*(weighted+observed+1))){}
    void write(Writer& out,const Palette& h,const Atom& atom,U x,U y,U layer,F near)const{
        out.value(x,h.width);out.value(y,h.width);
        if(h.depth)out.value(layer,h.depth);
        out.value(atom.gene,marker);
        if constexpr(weighted)out.put(atom.mass);
        out.put(near);
        if constexpr(observed)out.put(atom.row);
    }
    Point point(Reader& in,const Palette& h,U rail)const{
        const U x=in.code(h.width),y=in.code(h.width),z=h.depth?in.code(h.depth):0;
        auto a=h.point(x,y,z,rail);
        Point p{a.u,a.v,a.site,in.code(marker),1,0,0};
        if constexpr(weighted)p.mass=in.next<U>();
        p.near=in.next<F>();
        if constexpr(observed)p.row=in.next<I>();
        return p;
    }
};

// Keep only the bounded page in raw form. A chart with more than one
// page still has a single common blur; spilled owners are transcribed
// from the same accumulator after the last deposit has landed.
struct Fringe {U site,gene,mass;};
struct Frugal {U site,gene;};
inline D center(F* v,L n){
    if(!n)return 0.;
    F* mid=v+n/2;std::nth_element(v,mid,v+n);
    return n%2?D(*mid):.5*(D(*mid)+D(*std::max_element(v,mid)));
}

template<class Amount,class Proof>struct Compiler:Format<Amount,Proof> {
    using Base=Format<Amount,Proof>;
    using Deposit=std::conditional_t<Base::weighted,Fringe,Frugal>;
    const Facts& pop;
    Look<U> totals;
    Block<Atom> data;
    Block<Deposit> halo;
    Block<Crossing> across;
    Block<U> done;
    Raw<U> ids,tmp;
    Raw<F> values;
    Raw<B> packet;
    Pass<AxisSample> col,row;
    Compiler(const Facts& p,const Budget& b):Base(p,b),pop(p),totals(p.roster),data(b.stripe),
        halo(b.sector),across(b.query),done(this->cap*L(sizeof(U))),ids(local_array<U>(this->cap)),
        tmp(local_array<U>(this->cap)),values(local_array<F>(this->cap)),packet(local_array<B>(this->max_packet)){}
    // A stable byte radix permutation over the two-rail ID, not over
    // geometry. A constant digit needs no pass. No histogram truncation.
    U* group(const Atom* a,L n){
        U *x=ids.get(),*y=tmp.get();U diff=0;
        for(L i=0;i<n;++i){x[i]=U(i);diff|=a[i].key^a[0].key;}
        for(I shift=0;shift<32;shift+=8)if((diff>>shift)&255){
            U bins[256]={};auto part=[&](U k){return B(a[k].key>>shift);};
            for(L i=0;i<n;++i)++bins[part(x[i])];
            U sum=0;for(U& v:bins){U q=v;v=sum;sum+=q;}
            for(L i=0;i<n;++i)y[bins[part(x[i])]++]=x[i];
            std::swap(x,y);
        }
        return x;
    }
    template<class Acc>void pack(Bank& s,Page& page,const Palette& h,const Image<Acc>& image,D unit,const Atom* a,L n){
        U* order=group(a,n);Writer out(packet.get());const D own=s.shape.law.own();
        for(L lo=0;lo<n;){
            const U key=a[order[lo]].key&~U(1),id=key>>1;
            L middle=lo,hi;
            while(middle<n&&a[order[middle]].key==key)++middle;
            hi=middle;while(hi<n&&a[order[hi]].key==key+1)++hi;
            const L all=totals.read(id);
            require(hi>lo&&hi-lo<=all,"invalid summit cardinality");
            const bool close=hi-lo==all;
            out.put(Span{close?local:id,U(middle-lo),U(hi-middle)});
            B* summary=out.p;Stripe stripe;
            if(close){out.p+=sizeof(Stripe);done.add(s,page.done)=id;++page.closed;}
            else page.shared+=hi-lo;
            for(I rail=0;rail<2;++rail){
                const L left=rail?middle:lo,right=rail?hi:middle;
                Z area=0;L mass=0;
                for(L k=left;k<right;++k){
                    const auto& atom=a[order[k]];
                    U x=h.x.encode(atom.x),y=h.y.encode(atom.y),layer=h.slab(atom.site);
                    const auto loc=h.point(x,y,layer,rail);
                    require(loc.site==atom.site,"non-reversible optical address");
                    F near=F(image.sample(loc.site,loc.u,loc.v,unit));
                    this->write(out,h,atom,x,y,layer,near);
                    if(close){
                        mass+=atom.mass;area+=Z(atom.mass)*fixed(1./(near+own),pop.one);values[k-left]=near;
                    }else across.add(s,page.cross)=Crossing{atom.key,atom.gene,atom.mass,near};
                }
                if(close){
                    auto& r=stripe.row[rail];r.mass=mass;r.flat=area>0?D(mass)*pop.one/D(area):0.;
                    r.median=center(values.get(),right-left);
                }
            }
            if(close)save_word(summary,stripe);
            lo=hi;
        }
        require(out.used()<=this->max_packet,"bad recurrent byte count");
        s.push(page.owners,packet.get(),out.used());++page.packets;
    }
    template<class Acc>void encode(Bank& s,const Frame& a,L id,Image<Acc>& image,Supply& rows,D unit){
        Page page;Chain raw;data.n=halo.n=across.n=done.n=0;image.clear(a);
        rows.visit(a,[&](const Atom& p,bool owner){
            image.deposit(p.site,Acc(p.mass));
            if(owner){data.add(s,raw)=p;++page.n;}
            else{
                auto& cell=halo.add(s,page.fringe);cell.site=p.site;cell.gene=p.gene;
                if constexpr(Base::weighted)cell.mass=p.mass;
                ++page.m;
            }
        });
        if(!page.n){s.publish(id,{});return;}
        s.push(page.fringe,halo.data.get(),halo.n);image.blur(a);
        Palette palette(s,a,col,row);
        auto write=[&](const Atom* ptr,L n){pack(s,page,palette,image,unit,ptr,n);};
        write(data.data.get(),data.n);data.walk(s,raw,write);
        s.push(page.cross,across.data.get(),across.n);s.push(page.done,done.data.get(),done.n);
        s.publish(id,page);
    }
};

template<class Amount,class Proof,class Acc>void compile(const Field& f,const Column& label,Facts& p,Bank& out,
                                                         Team& t,const Budget& b){
    const auto& shape=out.shape;std::atomic<L> next{0};
    const D unit=1./(D(beam::unit*beam::unit)*p.grain);
    require(f.n==label.n&&label.bytes==4&&f.half.n==f.n&&bool(f.weight)==std::is_same_v<Amount,Weighted>&&
            (shape.law.depth==1||f.layers),"incomplete phase support");
    t.each(t.size(),[&](L,L,int){
        Supply input(f,label,b);Compiler<Amount,Proof> film(p,b);Image<Acc> image(shape);
        for(L r;(r=next.fetch_add(1,std::memory_order_relaxed))<shape.ty*shape.slabs;){
            for(L id=r*shape.tx;id<(r+1)*shape.tx;++id){
                Frame a(shape,id);film.encode(out,a,id,image,input,unit);
            }
        }
    });
    require(p.live==out.live,"unowned optical sample");
    Block<U> labels(max<L>(1,b.stripe/L(sizeof(Atom)))*L(sizeof(U)));
    L retired=0;
    for(L i=0;i<shape.jobs;++i)labels.walk(out,out.read(i).done,[&](const U* ids,L n){
        for(L j=0;j<n;++j)p.retire(ids[j]);
        retired+=n;
    });
    require(retired==out.closed,"missing closed address");
    p.size_shared(out.shared);
}

template<class Amount,class Proof>struct Replay:Format<Amount,Proof> {
    using Base=Format<Amount,Proof>;
    using Deposit=typename Compiler<Amount,Proof>::Deposit;
    Block<Deposit> fringe;
    Raw<B> bytes;
    Raw<Point> samples;
    Pass<AxisSample> col,row;
    Replay(const Facts& f,const Budget& b):Base(f,b),fringe(b.sector),bytes(local_array<B>(this->max_packet)),
        samples(local_array<Point>(this->cap)){}
    void load(const Bank& a,Chain pos){
        require(pos.count>0&&pos.count<=this->max_packet,"invalid optical page");
        a.temp.fetch(bytes.get(),pos.count,pos.at);
    }
    static void previous(const Bank& a,Chain& pos){a.temp.fetch(&pos,sizeof(Chain),pos.at+pos.count);}
    template<bool scatter,class DepositPoint>void decode(const Palette& p,L length,const DepositPoint& land){
        Reader src{bytes.get()};const B* end=src.p+length;L at=0;
        while(src.p<end){
            Span group=src.next<Span>();if(group.id==local)src.p+=sizeof(Stripe);
            const L n=L(group.first)+group.last;
            require(n&&n<=this->cap-at,"optical partition overflow");
            for(L j=0;j<n;++j){
                Point& q=samples[at++];q=this->point(src,p,U(j>=group.first));
                if constexpr(scatter)land(q);
            }
        }
        require(src.p==end,"invalid event extent");
    }
    template<class Use>void reduce(const Palette& p,L length,Use& use){
        const L stride=2*p.width+p.depth+this->marker+4*(1+Base::weighted+Base::observed);
        Reader src{bytes.get()};const B* end=src.p+length;L at=0;
        while(src.p<end){
            Span group=src.next<Span>();Stripe data{};
            if(group.id==local)data=src.next<Stripe>();
            use(group,data,samples.get()+at);
            L n=L(group.first)+group.last;src.p+=n*stride;at+=n;
        }
        require(src.p==end,"invalid paired support");
    }
    template<class Acc,class Load,class Use>void update(const Bank& bank,const Frame& a,const Page& page,Image<Acc>& image,
                                                      Load& look,bool initial,Use& use){
        Palette h(bank,a,col,row);
        auto land=[&](const Point& q){image.deposit(q.site,Acc(look(q.gene))*Acc(q.mass));};
        if(!initial){
            image.clear(a);
            for(Chain q=page.owners;q.count;previous(bank,q)){
                load(bank,q);decode<true>(h,q.count,land);
            }
            fringe.walk(bank,page.fringe,[&](const Deposit* points,L n){
                for(L i=0;i<n;++i){
                    const auto& q=points[i];Acc v=look(q.gene);
                    if constexpr(Base::weighted)v*=q.mass;
                    image.deposit(q.site,v);
                }
            });
            image.blur(a);
            if(page.packets==1){reduce(h,page.owners.count,use);return;}
        }
        for(Chain q=page.owners;q.count;previous(bank,q)){
            load(bank,q);decode<false>(h,q.count,land);reduce(h,q.count,use);
        }
    }
};
} // namespace septum_stream::signal
