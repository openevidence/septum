#pragma once
#include "stream_window.hpp"
#include "stream_cache.hpp"

namespace septum_stream::beam {
constexpr L unit=64;
constexpr I fractional=std::bit_width(U(unit-1));
static_assert(unit==(L(1)<<fractional));

// Raw square range in the field's own cell order. The one-pixel apron
// carries the fractional deposits of the next row and column.
struct Box {
    L x,y,w,h,left,right,top,bottom;
    Box(const Grid& g,D pitch,L row,L col,L height,L width):x(col),y(row),w(width),h(height){
        auto bound=[&](L q,L n){return L(std::clamp(D(q)*pitch/g.side,0.,D(n)));};
        left=bound(x-1,g.nx);right=min(g.nx,bound(x+w,g.nx)+1);
        top=bound(y-1,g.ny);bottom=min(g.ny,bound(y+h,g.ny)+1);
    }
};
struct Sample {
    D pitch,depth;
    L layers;
    I axis=0,phase=0;
    bool single=false;
    Sample(D px,L levels,D thick=0,I across=0,I first=0,bool narrow=false):
        pitch(px),depth(thick),layers(levels),axis(across),phase(first),single(narrow){
        require(px>0&&std::isfinite(px)&&layers>0&&layers<=INT32_MAX,"invalid chart geometry");
        require(axis>=0&&axis<=3&&phase>=0&&phase<=1,"invalid stripe axis");
    }
    L position(F raw)const{
        D v=D(raw)/pitch;
        require(v>=0.&&v<std::ldexp(1.,63-fractional)-1.,"chart rank overflow");
        const L base=L(v);
        return base*unit+L((v-D(base))*unit+.5);
    }
    B stripe(D raw)const noexcept{
        D v=single?D(F(raw)/F(pitch)):raw/pitch;
        return v>=0.&&v<std::ldexp(1.,63)?B(L(v)&3):0;
    }
    I height(D z)const noexcept{return I(min(D(layers-1),z*D(layers)+1.e-6));}
};

struct Budget {
    L resident=224LL<<20;
    L page=1LL<<16;
    L stamps=2LL<<20;
    L band=24LL<<20;
    L sparse=12LL<<20;
    bool literal=false;
};
struct Format {
    I bytes=0,xb=0,yb=0,zb=0,wb=0;
    U xa=0,ya=0,za=0;
    L cols=0,span=0,total=0;
    static U mask(I n)noexcept{return U((Q(1)<<n)-1);}
    void select(const Field& f,bool deep,bool literal,bool custom){
        const Grid& g=f.grid;
        if(g.bytes==8||literal||custom||(deep&&g.z.bytes==8))return;
        const I low=std::bit_width(U(g.x.radix-1));
        const I full=std::bit_width(U(g.x.table.size()-1));
        yb=std::bit_width(U(g.y.radix-1));
        zb=deep?I(std::bit_width(U(g.z.table.size()-1))):0;
        wb=f.weight?I(std::bit_width(f.mass.quantize(f.mass.hi))):0;
        const I others=1+yb+zb+wb;
        for(I size:{2,3,4,8}){
            if(low+others>8*size)continue;
            I bits=min(full,8*size-others);
            L take=min(g.nx,(L(1)<<bits)/g.x.radix);
            if(bits==full)take=g.nx;
            // Do not over-read an entire row for a narrow aperture merely
            // because enough rank bits are available. One cache line of
            // optical words per average physical directory entry.
            constexpr L line_bytes=64;
            const D per=D(f.n)*size/D(g.cells);
            take=min(take,max<L>(1,L(min<D>(g.nx,std::ceil(line_bytes/per)))));
            require(take>0,"no room for an optical column");
            L groups=1+(g.nx-1)/take;
            require(groups*g.ny<(INT64_MAX-size*f.n)/4,"excessive optical directory");
            L cost=f.n*size+4*(g.ny*groups+1);
            if(!bytes||cost<total){bytes=size;total=cost;span=take;cols=groups;xb=bits;}
        }
        if(bytes){xa=mask(xb);ya=mask(yb);za=mask(zb);}
    }
};

// A whole resident chart or the same rows on a regular file. A page is
// an execution detail only; the consumer always gets the exact range.
struct Deck {
    vector<B> body;
    Column disk;
    L n=0;
    I bytes=0;
    bool local()const noexcept{return !body.empty();}
    bool asleep=false;
    void release(Arena& a){
        if(!local())return;
        if(!disk){disk.create(a,n,bytes);disk.write(body.data(),0,n);}
        vector<B>().swap(body);asleep=true;
    }
    void recover(){
        if(!asleep)return;
        body.resize(n*bytes);disk.read(body.data(),0,n);asleep=false;
    }
    void create(Arena& a,L count,I width,bool memory){
        n=count;bytes=width;
        if(memory)body.resize(count*width);
        else disk.create(a,count,width);
    }
    void put(const void* src,L lo,L count){
        if(local())std::memcpy(body.data()+lo*bytes,src,size_t(count*bytes));
        else disk.write(src,lo,count);
    }
    struct Span {
        const B* bytes=nullptr;
        L begin=0,end=0;
    };
    struct Cursor {
        const Deck& deck;
        Span shared;
        L lo=0,hi=0,rows=0;
        vector<B> page;
        Cursor(const Deck& d,L budget):deck(d){
            if(!d.local()&&d.bytes){rows=min(d.n,max<L>(budget/d.bytes,1));page.resize(rows*d.bytes);}
        }
        const B* load(L start,L& m){
            if(deck.local())return deck.body.data()+start*deck.bytes;
            if(start>=shared.begin&&start<shared.end){
                m=min(m,shared.end-start);
                return shared.bytes+(start-shared.begin)*deck.bytes;
            }
            if(start<lo||start>=hi){
                lo=(start/rows)*rows;hi=min(deck.n,lo+rows);
                deck.disk.read(page.data(),lo,hi-lo);
            }
            m=min(m,hi-start);return page.data()+(start-lo)*deck.bytes;
        }
        I operator[](L i){L count=1;return load_word<I>(load(i,count));}
    };
};
struct Scene {
    const Field& f;
    const bool axial;
    Team& team;
    Budget budget;
    Column load;
    Format a;
    Deck directory,words;
    explicit Scene(const Field& field,bool deep,Team& mt,Arena& tmp,Budget cap={},Column signed_load={}):
        f(field),axial(deep&&bool(field.layers)),team(mt),budget(cap),load(signed_load){
        require(!load||(load.bytes==8&&load.n==f.n),"signed contour column");
        require(f.n>0&&f.n<=INT32_MAX&&f.half.n==f.n,"incomplete chart source");
        require(cap.resident>=0&&cap.band>0&&cap.stamps>=0&&cap.page>0,"negative worker capacity");
        a.select(f,axial,cap.literal,bool(load));
        if(!a.bytes){
            // Direct-coordinate gathers still have a spatial directory.
            if(f.cells.n<=cap.resident/4){
                directory.n=f.cells.n;directory.bytes=4;directory.disk=f.cells;
                directory.asleep=true;directory.recover();
            }
            return;
        }
        require(a.xb>=0&&a.xb<=31&&a.yb>=0&&a.yb<=31&&
                a.xb+a.yb+a.zb+a.wb<8*a.bytes,"invalid optical encoding");
        const L count=f.grid.ny*a.cols;
        const bool keep=4*(count+1)<=cap.resident;
        directory.create(tmp,count+1,4,keep);
        words.create(tmp,f.n,a.bytes,a.total<=cap.resident);
        encode();
    }
    L resident()const{return L(words.body.size())+L(directory.body.size());}
    void release(Arena& a){words.release(a);directory.release(a);}
    void recover(){directory.recover();words.recover();}
    void encode(){
        const Grid& g=f.grid;
        team.each(directory.n-1,[&](L lo,L hi,int){
            const L cap=min(row_block,hi-lo);
            vector<I> out(cap);CellCursor inputs(f);
            for(L at=lo;at<hi;at+=cap){
                L n=min(cap,hi-at);
                for(L k=0;k<n;++k){
                    L idx=at+k,r=idx/a.cols,group=idx%a.cols;
                    out[k]=I(inputs.offset(r*g.nx+group*a.span));
                }
                directory.put(out.data(),at,n);
            }
        });
        const I count=I(f.n);directory.put(&count,directory.n-1,1);
        team.each(f.n,[&](L lo,L hi,int){
            const L cap=min(row_block,hi-lo);
            vector<B> dst(cap*a.bytes),color(cap);Window tape(f);CellCursor cursor(f);
            for(L at=lo;at<hi;at+=cap){
                L n=min(cap,hi-at);
                tape.load(at,n,xy|weights|(axial?U(layer):0u));f.half.read(color.data(),at,n);
                L i=0;
                while(i<n){
                    L cell=cursor.at(at+i),end=min(cursor.next-at,n);
                    L r=cell/g.nx,c=cell%g.nx;
                    U origin=U(g.x.offsets[(c/a.span)*a.span]),first=U(g.x.offsets[c]);
                    U bound=U(g.y.offsets[r+1]-g.y.offsets[r]);
                    for(;i<end;++i){
                        Q q=load_code(tape.coords.data()+i*g.bytes,g.bytes);
                        U ax=first+U(q%g.x.radix),ay=U(q/g.x.radix);
                        Q az=axial?load_code(tape.layers.data()+i*g.z.bytes,g.z.bytes):0;
                        Q key=Q(ax-origin)|(Q(ay)<<a.xb)|(az<<(a.xb+a.yb));
                        if(f.weight)key|=Q(tape.units(i))<<(a.xb+a.yb+a.zb);
                        require(color[i]<2&&ax<U(g.x.offsets[c+1])&&ax-origin<=a.xa&&ay<bound&&az<=a.za&&
                            (key>>(8*a.bytes-1))==0,"optical rank overflow");
                        key=(key<<1)|color[i];
                        if(a.bytes==3){
                            B* dst3=dst.data()+i*3;
                            dst3[0]=B(key);dst3[1]=B(key>>8);dst3[2]=B(key>>16);
                        }else save_code(dst.data()+i*a.bytes,a.bytes,key);
                    }
                }
                words.put(dst.data(),at,n);
            }
        });
    }
};

// A shared immutable sliding window over the true source rows in a wave.
// Its two intervals have the same absolute addresses as the original
// columns. No worker can see a partially loaded span.
struct Aperture {
    const Scene& scene;
    const L available;
    Raw<B> buffer;
    Deck::Span starts,words;
    L refills=0,reads=0,divisions=0;
    explicit Aperture(const Scene& view):scene(view),available(view.budget.resident-view.resident()){}
    bool bind(L top,L bottom){
        starts={};words={};
        if(!scene.a.bytes||scene.words.local()||!available||bottom<=top)return true;
        const auto& d=scene.directory;
        const L left=top*scene.a.cols,right=bottom*scene.a.cols;
        const L index=d.local()?0:(right-left+1)*4;
        if(index>=available)return false;
        I first,last;
        if(d.local()){
            first=load_word<I>(d.body.data()+left*4);last=load_word<I>(d.body.data()+right*4);
        }else{d.disk.read(&first,left,1);d.disk.read(&last,right,1);}
        require(0<=first&&first<=last&&last<=scene.words.n,"invalid optical extent");
        const L bytes=L(last-first)*scene.a.bytes;
        if(index+bytes>available)return false;
        if(!buffer)buffer=local_array<B>(available);
        if(index){
            d.disk.read(buffer.get(),left,right-left+1);
            starts={buffer.get(),left,right+1};
        }
        if(bytes){
            scene.words.disk.read(buffer.get()+index,first,last-first);
            words={buffer.get()+index,first,last};
        }
        ++refills;reads+=index+bytes;return true;
    }
};

// A projection is cheap compared with a field. Every resident axis value
// passes through the original division once per width. A larger chart falls
// back to direct coordinates, not a smaller or rounded approximation.
struct GridImage {
    const Scene& scene;
    const Sample s;
    vector<U> x,y,z;
    vector<B> stripes;
    GridImage(const Scene& view,Sample sample):scene(view),s(sample){
        const auto& g=view.f.grid;
        require((s.layers==1||scene.axial)&&(s.axis!=3||scene.axial),"missing axial events");
        if(!view.a.bytes||max(g.lx,g.ly)/s.pitch>double((UINT32_MAX-unit)/unit))return;
        auto coordinates=[&](const vector<F>& values,vector<U>& ranks,I which){
            ranks.resize(values.size());
            if(s.axis==which)stripes.resize(values.size());
            view.team.each(L(values.size()),[&](L lo,L hi,int){
                for(L j=lo;j<hi;++j){
                    ranks[j]=U(s.position(values[j]));
                    if(s.axis==which)stripes[j]=s.stripe(values[j]);
                }
            });
        };
        coordinates(g.x.table,x,1);coordinates(g.y.table,y,2);
        if(view.axial&&(s.layers>1||s.axis==3)){
            const auto& levels=g.z.table;
            z.resize(levels.size());
            if(s.axis==3)stripes.resize(levels.size());
            for(L i=0;i<L(levels.size());++i){
                z[i]=U(s.height(levels[i]));
                if(s.axis==3)stripes[i]=s.stripe(levels[i]*s.depth);
            }
        }
    }
};

// The visitor receives (absolute row and column in fixed units, layer,
// rail, signed units). A false return means no event in the original
// spatial directory, even before testing the aperture and stripe.
struct Reader {
    const Scene& scene;
    Deck::Cursor head,code;
    CellCursor cursor;
    Window direct;
    vector<B> color;
    vector<L> custom;
    explicit Reader(const Scene& v):scene(v),head(v.directory,v.budget.page),code(v.words,v.budget.page),
        cursor(v.f),direct(v.f){}
    struct Present {
        void operator()(L,L,I,B,L)const{}
    };
    L offset(L i){
        return !scene.a.bytes&&scene.directory.local()?L(head[i]):cursor.offset(i);
    }
    template<class Fn>bool literal(const GridImage& image,const Box& box,L lo,L hi,Fn& fn){
        const Field& f=scene.f;const auto& g=f.grid;const Sample& s=image.s;
        bool found=false;
        const L cap=min(row_block,f.n);
        if(color.empty()){color.resize(cap);if(scene.load)custom.resize(cap);}
        for(L r=box.top;r<box.bottom;++r){
            const L begin=max(lo,offset(r*g.nx+box.left)),end=min(hi,offset(r*g.nx+box.right));
            if(begin>=end)continue;
            found=true;
            L square=r*g.nx+box.left;
            for(L at=begin;at<end;at+=cap){
                const L n=min(cap,end-at);
                direct.load(at,n,xy|weights|(scene.axial?U(layer):0u));
                f.half.read(color.data(),at,n);
                if(scene.load)scene.load.read(custom.data(),at,n);
                for(L j=0;j<n;++j){
                    if(g.bytes!=8)while(offset(square+1)<=at+j)++square;
                    const L cell=g.bytes==8?0:square;
                    auto [x,y]=direct.position(j,cell);
                    const D z=scene.axial?direct.z(j):0.;
                    B rail=color[j];
                    if(s.axis){
                        B phase=s.stripe(s.axis==1?D(x):s.axis==2?D(y):z*s.depth);
                        if((phase&1)!=s.phase)continue;
                        rail=phase>>1;
                    }
                    const L w=scene.load?custom[j]:L(direct.units(j));
                    fn(s.position(y),s.position(x),s.height(z),rail,w);
                }
            }
        }
        return found;
    }
    struct Trio {
        B lo,mid,hi;
        operator Q()const noexcept{return Q(lo)|(Q(mid)<<8)|(Q(hi)<<16);}
    };
    static_assert(sizeof(Trio)==3);
    template<class Word,bool weighted,bool stripe,class Fn>
    bool ranks(const GridImage& image,const Box& box,L lo,L hi,Fn& fn){
        const auto& g=scene.f.grid;const auto& a=scene.a;
        const U* x=image.x.data();const U* y=image.y.data();const U* z=image.z.data();
        const B* phase=image.stripes.data();const I axis=image.s.axis;
        const U left=U(g.x.offsets[box.left]),right=U(g.x.offsets[box.right]);
        const L begin=box.left/a.span,last=1+(box.right-1)/a.span;
        const I ym=a.xb+1,zm=ym+a.yb,wm=zm+a.zb;
        const U xa=a.xa,ya=a.ya,za=a.za;
        const bool deep=image.s.layers>1;
        bool found=false;
        for(L r=box.top;r<box.bottom;++r){
            const U y0=U(g.y.offsets[r]);
            const L line=r*a.cols;
            const L to=min<L>(hi,head[line+last]);
            L row=head[line+begin];
            if(row>=to||to<=lo)continue;
            for(L j=begin;j<last&&row<to;++j){
                L i=max(lo,row);row=head[line+j+1];const L end=min(to,row);
                if(i>=end)continue;
                const U x0=U(g.x.offsets[j*a.span]);
                while(i<end){
                    L n=end-i;const B* data=code.load(i,n);i+=n;
                    for(L k=0;k<n;++k){
                        const Q raw=load_word<Word>(data+k*sizeof(Word));
                        const U xx=x0+(U(raw>>1)&xa);
                        if(xx<left||xx>=right)continue;
                        if constexpr(std::is_same_v<Fn,Present>)return true;
                        const U yy=y0+(U(raw>>ym)&ya);
                        const U zz=za?(U(raw>>zm)&za):0;
                        found=true;
                        B rail=B(raw&1);
                        if constexpr(stripe){
                            B u=phase[axis==1?xx:axis==2?yy:zz];
                            if((u&1)!=image.s.phase)continue;
                            rail=u>>1;
                        }
                        L weight=1;
                        if constexpr(weighted)weight=L(raw>>wm);
                        fn(y[yy],x[xx],deep?I(z[zz]):0,rail,weight);
                    }
                }
            }
        }
        return found;
    }
    template<class Fn>bool visit(const GridImage& image,const Box& box,Fn fn,L lo=0,L hi=INT64_MAX){
        if(box.left>=box.right||box.top>=box.bottom||lo>=hi)return false;
        if(image.x.empty())return literal(image,box,lo,hi,fn);
        auto choose=[&]<class Word>(){
            auto weighted=[&]<bool load>(){
                return image.s.axis?ranks<Word,load,true>(image,box,lo,hi,fn):ranks<Word,load,false>(image,box,lo,hi,fn);
            };
            return scene.f.weight?weighted.template operator()<true>():weighted.template operator()<false>();
        };
        if(scene.a.bytes==2)return choose.template operator()<H>();
        if(scene.a.bytes==3)return choose.template operator()<Trio>();
        if(scene.a.bytes==4)return choose.template operator()<U>();
        return choose.template operator()<Q>();
    }
};

// A projected point has a single fractional stamp and up to four nonzero
// contributions. Zero marks leave the incidence of a sparse tile intact.
struct Stamp {L mass;I index,layer;U fraction;};
inline void increase(L& p,L v){
    if(__builtin_add_overflow(p,v,&p))throw std::overflow_error("density outside signed lattice");
}
struct Sites {
    Reader source;
    vector<L> raw;
    vector<Stamp> stamps;
    L stride=0,pixels=0,slots=0,keep_span=0,next=0,max_stamps=0,position=0;
    L visits=0,hits=0,flushes=0;
    bool replay=false;
    explicit Sites(const Scene& scene):source(scene){max_stamps=scene.budget.stamps/sizeof(Stamp);}
    L* at(L z){return raw.data()+(z%slots)*pixels;}
    bool incident(const GridImage& image,const Box& b){
        const L nx=source.scene.f.grid.nx;
        if(b.left>=b.right)return false;
        if(!image.x.empty())return source.visit(image,b,Reader::Present{});
        for(L j=b.top;j<b.bottom;++j){
            L k=j*nx;
            if(source.offset(k+b.right)>source.offset(k+b.left))return true;
        }
        return false;
    }
    static void put(L* p,L pitch,L v,L u,L wm){
        increase(p[0],wm*(unit-v)*(unit-u));increase(p[2],wm*(unit-v)*u);
        increase(p[pitch],wm*v*(unit-u));increase(p[pitch+2],wm*v*u);
    }
    struct Write {
        Sites& tile;
        const Box& b;
        L start,end;
        void operator()(L y,L x,I z,B rail,L w){
            ++tile.visits;
            if(z<start||z>=end||!w)return;
            L j=(x>>fractional)-b.x,i=(y>>fractional)-b.y;
            if(j< -1||i< -1||j>=b.w||i>=b.h)return;
            require(w>=INT64_MIN/(unit*unit)&&w<=INT64_MAX/(unit*unit),"signed mark overflow");
            L* out=tile.at(z)+(i+1)*tile.stride+(j+1)*2+rail;
            put(out,tile.stride,y&(unit-1),x&(unit-1),w);++tile.hits;
        }
    };
    struct Stage {
        Sites& tile;
        const Box& b;
        void operator()(L y,L x,I z,B rail,L w){
            ++tile.visits;
            if(!w||tile.replay)return;
            L j=(x>>fractional)-b.x,i=(y>>fractional)-b.y;
            if(j< -1||i< -1||j>=b.w||i>=b.h)return;
            require(w>=INT64_MIN/(unit*unit)&&w<=INT64_MAX/(unit*unit),"signed mark overflow");
            if(L(tile.stamps.size())>=tile.max_stamps){tile.replay=true;return;}
            I target=I((i+1)*tile.stride+2*(j+1)+rail);
            U fraction=U((y&(unit-1))*unit+(x&(unit-1)));
            tile.stamps.push_back(Stamp{w,target,z,fraction});
        }
    };
    void allocate(const Box& b,L span){
        require(b.h>=1&&b.w>=1&&b.w<=INT32_MAX/2-2&&b.h+2<=INT32_MAX/(2*(b.w+2)),"aperture too large");
        stride=2*(b.w+2);pixels=(b.h+2)*stride;slots=span;keep_span=span;next=position=0;replay=false;
        require(slots>0&&slots<=INT64_MAX/pixels/L(sizeof(L)),"axial aperture overflow");
        raw.resize(slots*pixels);
    }
    bool prepare(const GridImage& image,const Box& b,L radius,L lo=0,L hi=INT64_MAX){
        const L depth=image.s.layers;
        allocate(b,min(depth,2*radius+1));
        if(depth==1){
            std::fill(raw.begin(),raw.end(),0);next=1;
            return source.visit(image,b,Write{*this,b,0,1},lo,hi);
        }
        require(lo==0&&hi>=source.scene.f.n,"split axial read");
        stamps.clear();
        bool found=source.visit(image,b,Stage{*this,b});
        if(replay){
            ++flushes;stamps.clear();
            // When stamps overflow on deep 3D stacks, widen the axial ring buffer
            // up to the bounded tile budget so each replay pass fills a whole slab
            // of planes instead of rescanning all molecules once per z-plane.
            const L plane_bytes=pixels*L(sizeof(L));
            const L budget_bytes=source.scene.budget.stamps>0?max(source.scene.budget.stamps,L(8LL<<20)):0;
            if(plane_bytes>0&&budget_bytes>keep_span*plane_bytes){
                const L widened=min(depth,budget_bytes/plane_bytes);
                if(widened>slots){
                    slots=widened;
                    raw.resize(slots*pixels);
                }
            }
        }
        else std::sort(stamps.begin(),stamps.end(),[](auto& x,auto& y){return x.layer<y.layer;});
        return found;
    }
    void through(const GridImage& image,const Box& b,L last){
        if(next>last)return;
        require(last<image.s.layers,"invalid axial request");
        if(replay){
            const L live_lo=max<L>(0,last+1-keep_span);
            const L start=max(next,live_lo);
            const L stop=min(image.s.layers,max(last+1,live_lo+slots));
            for(L j=start;j<stop;++j)std::fill_n(at(j),pixels,0);
            source.visit(image,b,Write{*this,b,start,stop});
            next=stop;
            return;
        }
        next=max(next,last+1-slots);
        while(position<L(stamps.size())&&stamps[position].layer<next)++position;
        for(L j=next;j<=last;++j)std::fill_n(at(j),pixels,0);
        while(position<L(stamps.size())&&stamps[position].layer<=last){
            const Stamp& p=stamps[position++];
            put(at(p.layer)+p.index,stride,p.fraction>>fractional,p.fraction&(unit-1),p.mass);++hits;
        }
        next=last+1;
    }
};
} // namespace septum_stream::beam
