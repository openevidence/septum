#pragma once
#include "stream_window.hpp"
#include "stream_cache.hpp"
#include <bit>

namespace septum_stream::domain {
struct Limits {
    L masks=32LL<<20,labels=64LL<<20,sites=160LL<<20,signs=20LL<<20;
    L bins=32LL<<20,sorting=32LL<<20;
    bool literal=false;
};
struct Record {
    L left=0,kept_labels=0,selected=0,unique=0;
    L compact_bytes=0,requested_cells=0;
    bool active=false,disk=false,broad=false;
    Scale density;
};

// A bit represents acceptance in the preceding domain. Its rank is the
// new record number. Because the grid is unchanged and the incoming order
// is already stable in every cell, the new cell starts are these ranks at
// the old starts, including at empty cells and at the sentinel.
struct Word {
    Q bits;
    I local;
    I rank(unsigned j)const{return local+std::popcount(bits&((Q(1)<<j)-1));}
};
struct Selection {
    static constexpr L words=row_block/64;
    static_assert(row_block%64==0);
    const Field& f;
    Team& team;
    Array<Word> pattern;
    vector<I> start;
    explicit Selection(const Field& original,Team& workers,Arena& scratch,const Limits& cap):
        f(original),team(workers),pattern(scratch,(f.n+63)/64,cap.masks),start(1+(f.n+row_block-1)/row_block){}
    template<class Where>void mark(const Where& ground){
        team.each(L(start.size())-1,[&](L a,L b,int){
            auto reader=[&]() -> decltype(auto) {
                if constexpr(requires {ground.local();})return ground.local();
                else return (ground);
            };
            decltype(auto) view=reader();
            CellCursor cursor(f);Window source(f);vector<Word> mask(words);
            for(L i=a;i<b;++i){
                const L at=i*row_block,n=min(row_block,f.n-at);
                source.load(at,n,xy);I count=0;
                for(L j=0;j<n;j+=64){
                    Q bits=0;
                    for(L k=j;k<min(n,j+64);++k){
                        auto [x,y]=source.position(k,cursor.at(at+k));
                        bits|=Q(!view.holds(y,x))<<(k-j);
                    }
                    mask[j/64]={bits,count};count+=std::popcount(bits);
                }
                pattern.store(i*words,mask.data(),(n+63)/64);
                start[i+1]=count;
            }
        });
        for(L j=1;j<L(start.size());++j)start[j]+=start[j-1];
    }
    L total()const noexcept{return start.back();}
    void cells(Field& dest){
        const L blocks=(f.cells.n+row_block-1)/row_block;
        team.each(blocks,[&](L a,L b,int){
            vector<I> row(min(f.cells.n,row_block));Array<Word>::Reader source(pattern);
            for(L i=a;i<b;++i){
                L at=i*row_block,n=min(row_block,f.cells.n-at);f.cells.read(row.data(),at,n);
                for(L j=0;j<n;++j){
                    L old=row[j];
                    row[j]=old==f.n?start.back():start[old/row_block]+source[old/64].rank(old%64);
                }
                dest.cells.write(row.data(),at,n);
            }
        });
    }
    void columns(Field& dest){
        using Pair=std::pair<const Column*,Column*>;
        vector<Pair> use;
        auto add=[&](const Column& src,Column& dst){
            if(!src)return;
            dst.create(*dest.cells.file,dest.n,src.bytes);use.emplace_back(&src,&dst);
        };
        add(f.coords,dest.coords);add(f.order,dest.order);add(f.layers,dest.layers);
        add(f.gene,dest.gene);add(f.weight,dest.weight);add(f.raw_weight,dest.raw_weight);
        add(f.half,dest.half);
        team.each(L(start.size())-1,[&](L a,L b,int){
            vector<B> input(row_block*8),output(row_block*8);
            vector<Word> bitmap(words);vector<H> index(row_block);
            static_assert(row_block<=L(UINT16_MAX)+1);
            for(L i=a;i<b;++i){
                L keep=start[i+1]-start[i];if(!keep)continue;
                const L at=i*row_block,n=min(f.n-at,row_block);
                if(keep<n){
                    const L nw=(n+63)/64;pattern.load(i*words,bitmap.data(),nw);
                    L j=0;
                    for(L k=0;k<nw;++k)for(Q bits=bitmap[k].bits;bits;bits&=bits-1)index[j++]=H(64*k+std::countr_zero(bits));
                    require(j==keep,"incomplete projection");
                }
                for(auto [old,now]:use){
                    old->read(input.data(),at,n);
                    if(keep==n)now->write(input.data(),start[i],n);
                    else{
                        const I bytes=old->bytes;
                        auto copy=[&]<I width>(){
                            for(L j=0;j<keep;++j)std::memcpy(output.data()+j*width,input.data()+L(index[j])*width,width);
                        };
                        if(bytes==1)copy.template operator()<1>();
                        else if(bytes==2)copy.template operator()<2>();
                        else if(bytes==4)copy.template operator()<4>();
                        else{require(bytes==8,"bad record width");copy.template operator()<8>();}
                        now->write(output.data(),start[i],keep);
                    }
                }
            }
        });
    }
    struct Nucleus {D before=0,after=0;I next=0;};
    bool number(Field& dest,Arena& scratch,Arena& store,L population,const Limits& cap,Record& stat){
        if(!f.nucleus||!population)return true;    // of nuclei that nobody asks for nothing is kept
        Arena::Scope work(scratch);Paged<Nucleus> label(scratch,f.nuclei,cap.labels);
        stat.disk=!label.direct;
        Window view(f);vector<Word> mask(words);
        for(L lo=0;lo<f.n;lo+=row_block){
            const L n=min(f.n-lo,row_block);view.load(lo,n,nuclei|weights);
            pattern.load(lo/64,mask.data(),(n+63)/64);
            for(L k=0;k<n;++k){
                const I j=view.nucleus(k);
                if(j<0)continue;
                const D w=view.mass(k);auto& tag=label[j];tag.before+=w;
                if((mask[k/64].bits>>(k%64))&1)tag.after+=w;
            }
        }
        I count=0;
        for(I j=0;j<f.nuclei;++j){auto& u=label[j];if(2.*u.after>u.before)u.next=++count;}
        stat.kept_labels=count;
        if(count<population)return false;
        dest.nuclei=count;dest.names.create(store,count,8);
        Column::Buffer<L> names(dest.names);vector<L> old(min(row_block,f.nuclei));
        for(L i=0;i<f.nuclei;i+=row_block){
            L n=min(row_block,f.nuclei-i);f.names.read(old.data(),i,n);
            for(L k=0;k<n;++k)if(label[k+i].next)names.append(old[k]);
        }
        names.finish(count);
        const I bytes=width_for(dest.nuclei+1);dest.nucleus.create(store,total(),bytes);
        vector<B> next(row_block*bytes);
        for(L i=0;i+1<L(start.size());++i){
            if(start[i]==start[i+1])continue;
            const L at=i*row_block,n=min(f.n-at,row_block);
            view.load(at,n,nuclei);pattern.load(i*words,mask.data(),(n+63)/64);
            L end=0;
            for(L k=0;k<n;++k)if((mask[k/64].bits>>(k%64))&1){
                const I j=view.nucleus(k);I renamed=j<0?0:label[j].next;
                save_code(next.data()+bytes*end++,bytes,Q(renamed));stat.selected+=renamed>0;
            }
            require(end==start[i+1]-start[i],"nuclear selection changed");
            dest.nucleus.write(next.data(),start[i],end);
        }
        return true;
    }
};

// Remove coordinate duplicates *within* each old cell, not by another
// global sort. Equal pairs cannot occur in different cells. The physical
// address of a pair in a cell is a reversible local rank product.
template<class Symbol>struct Support {
    static constexpr Symbol skip=std::numeric_limits<Symbol>::max();
    const Field& f;
    const Grid& g;
    Arena& scratch;
    Team& team;
    const Limits& cap;
    L n,unique=0;
    vector<I> horizontal,vertical;
    Array<Symbol> symbols;
    Support(const Field& field,Arena& tmp,Team& workers,const Limits& mem):
        f(field),g(f.grid),scratch(tmp),team(workers),cap(mem),n(f.n),
        horizontal(g.x.table.size()),vertical(g.y.table.size()),symbols(tmp,f.n,mem.sites){
        const L dict=L(g.x.radix)*g.y.radix;
        require(dict>0&&dict<=skip,"bad support symbol");
        team.each(g.ny,[&](L first,L last,int){
            vector<L> previous(dict,-1);CellCursor cursor(f);
            const L begin=cursor.offset(first*g.nx),stop=cursor.offset(last*g.nx);
            vector<B> code(min(row_block,stop-begin)*f.coords.bytes);
            vector<Symbol> word(min(row_block,stop-begin));
            cursor.cell=first*g.nx;cursor.next=cursor.offset(cursor.cell+1);
            for(L at=begin;at<stop;at+=row_block){
                const L k=min(row_block,stop-at);f.coords.read(code.data(),at,k);
                for(L j=0;j<k;++j){
                    const U c=U(load_code(code.data()+j*f.coords.bytes,f.coords.bytes));
                    const L cell=cursor.at(at+j);
                    if(previous[c]==cell){word[j]=skip;continue;}
                    previous[c]=cell;word[j]=Symbol(c);
                    const auto [x,y]=indices(cell,c);
                    std::atomic_ref<I>(horizontal[x]).fetch_add(1,std::memory_order_relaxed);
                    std::atomic_ref<I>(vertical[y]).fetch_add(1,std::memory_order_relaxed);
                }
                symbols.store(at,word.data(),k);
            }
        });
        L other=0;
        for(I k:horizontal)unique+=k;
        for(I k:vertical)other+=k;
        require(unique>0&&unique<=n&&unique==other,"inconsistent inherited axes");
    }
    std::pair<U,U> indices(L cell,U c)const noexcept{
        const U z=U(g.x.radix);
        return {U(g.x.offsets[cell%g.nx])+c%z,U(g.y.offsets[cell/g.nx])+c/z};
    }
    XY extent()const{
        auto range=[&](const PlaneLevels& axis,const vector<I>& hist){
            Marginal m(unique);
            for(size_t j=0;j<hist.size();++j)if(hist[j])m.take(axis.table[j],hist[j]);
            return m.span();
        };
        return {range(g.x,horizontal),range(g.y,vertical)};
    }
    template<class Fn>void visit(L first,L last,Fn run)const{
        if(first>=last)return;
        CellCursor c(f);const L begin=c.offset(first*g.nx),stop=c.offset(last*g.nx);
        c.cell=first*g.nx;c.next=c.offset(c.cell+1);
        typename Array<Symbol>::Reader row(symbols);
        for(L j=begin;j<stop;++j){
            Symbol code=row[j];if(code==skip)continue;
            const auto [x,y]=indices(c.at(j),code);run(x,y);
        }
    }
    bool direct(D side,L& h,L& w)const{
        D lastx=D(g.x.table.back())/side,lasty=D(g.y.table.back())/side;
        const L memory=cap.bins/(L(sizeof(I))*team.size());
        if(lastx>=D(memory)||lasty>=D(memory))return false;
        h=L(lasty)+1;w=L(lastx)+1;
        // If distinct source-row multiples cannot differ only inside
        // the bits affected by a changing column then no cells collide.
        const unsigned bits=std::bit_width(key_b^(key_b+Q(w-1)));
        if(bits>=64)return false;
        const Q span=Q(1)<<bits;Q delta=0;
        for(L j=1;j<h;++j){delta+=key_a;if(delta<span||Q(-delta)<span)return false;}
        return true;
    }
    Distribution bins(D side,bool final,const Axis* col,const Axis* row,bool& sparse)const{
        require(!final&&!col&&!row,"unexpected isolation request");
        L h=0,w=0;sparse=!direct(side,h,w);
        if(sparse)return keyed(scratch,unique,side,false,nullptr,nullptr,[&](auto emit){
            visit(0,g.ny,[&](U x,U y){emit(XY{g.x.table[x],g.y.table[y]},false);});
        },cap.sorting);
        vector<I> xbins(horizontal.size()),ybins(vertical.size());
        for(size_t j=0;j<xbins.size();++j)xbins[j]=I(D(g.x.table[j])/side);
        for(size_t j=0;j<ybins.size();++j)ybins[j]=I(D(g.y.table[j])/side);
        const L rows=min((h+team.size()-1)/team.size(),cap.bins/(L(sizeof(I))*team.size()*w));
        const L bands=1+(h-1)/rows;
        vector<Distribution> counts(team.size());
        team.each(bands,[&](L a,L b,int k){
            vector<I> freq(rows*w);
            for(L j=a;j<b;++j){
                const L lo=j*rows,hi=min(h,lo+rows);
                const L v=std::lower_bound(ybins.begin(),ybins.end(),lo)-ybins.begin();
                const L u=std::lower_bound(ybins.begin()+v,ybins.end(),hi)-ybins.begin();
                if(v==u)continue;
                const auto& p=g.y.offsets;
                const L first=std::upper_bound(p.begin(),p.end(),v)-p.begin()-1;
                const L last=std::upper_bound(p.begin(),p.end(),u-1)-p.begin();
                visit(first,last,[&](U x,U y){
                    const L t=ybins[y];
                    if(t>=lo&&t<hi)++freq[(t-lo)*w+xbins[x]];
                });
                for(I& v:freq)if(v){counts[k].see(v,false,false);v=0;}
            }
        });
        Distribution d;for(const auto& it:counts)d.unite(it);
        return d;
    }
};

inline void gap(Field& dest,Team& workers,Arena& scratch,const Limits& cap,Record& proof){
    Arena::Scope temporary(scratch);
    const auto& g=dest.grid;L product=L(g.x.radix)*g.y.radix;
    auto aliases=[](const PlaneLevels& z){return z.table.size()>1&&z.table[0]==z.table[1];};
    if(!cap.literal&&g.bytes!=8&&product<=cap.signs/(8*workers.size())&&!aliases(g.x)&&!aliases(g.y)){
        auto run=[&]<class T>(){
            Support<T> data(dest,scratch,workers,cap);proof.density.iterate(data);
            proof.compact_bytes=data.symbols.keep*sizeof(T);
        };
        if(product<=UINT16_MAX)run.template operator()<H>();else run.template operator()<U>();
    }else{
        proof.broad=true;
        Wide data(scratch,dest.n,cap.sorting);Window w(dest);CellCursor cursor(dest);
        for(L lo=0;lo<dest.n;lo+=row_block){
            L n=min(row_block,dest.n-lo);w.load(lo,n,xy);
            for(L k=0;k<n;++k){auto [x,y]=w.position(k,cursor.at(lo+k));data.add({x,y});}
        }
        data.seal();proof.density.iterate(data);
    }
    proof.unique=proof.density.unique;dest.gap=proof.density.gap;
}

// Per-labelled-site moments are accumulated in row order even if a long
// site is interrupted by records in other cells. Never reorder products
// or use a pairwise reduction in place of the original bincount.
struct Center {
    D count,mass,x,y,z,sx,sy,sz;
    D radial()const noexcept{return std::hypot(sx,sy);}
};
struct Totals {
    D count=0,mass=0,x=0,y=0,z=0,xx=0,yy=0,zz=0;
    void put(D a,D b,D c,D w)noexcept{
        D wa=w*a,wb=w*b,wc=w*c;
        ++count;mass+=w;x+=wa;y+=wb;z+=wc;xx+=wa*a;yy+=wb*b;zz+=wc*c;
    }
    Center finish()const{
        require(mass>0,"empty nuclear label");
        D a=x/mass,b=y/mass,c=z/mass;
        return {count,mass,a,b,c,std::sqrt(max(xx/mass-a*a,0.)),std::sqrt(max(yy/mass-b*b,0.)),std::sqrt(max(zz/mass-c*c,0.))};
    }
};
inline D median(Runs<D>& ordered){
    ordered.finish();L m=ordered.count();
    if(!m)return 0.;
    L i=0;D a=0,b=0;
    ordered.visit([&](D x){if(i==(m-1)/2)a=x;if(i==m/2)b=x;++i;});
    require(i==m,"missing measurement");return (a+b)*.5;
}
inline void measure(Field& f,Arena& store,Arena& scratch,const Limits& cap,Record& record){
    if(!f.nucleus)return;
    f.moments.create(store,f.nuclei,sizeof(Center));
    Arena::Scope temp(scratch);
    Runs<D> radii(scratch,f.nuclei,cap.sorting),heights(scratch,f.nuclei,cap.sorting);
    Column::Buffer<Center> out(f.moments);
    Paged<Totals> sums(scratch,f.nuclei,cap.labels);record.disk|=!sums.direct;
    Window view(f);CellCursor cursor(f);
    for(L lo=0;lo<f.n;lo+=row_block){
        const L n=min(row_block,f.n-lo);view.load(lo,n,xy|layer|nuclei|weights);
        for(L j=0;j<n;++j){
            I k=view.nucleus(j);if(k<0)continue;
            auto [a,b]=view.position(j,cursor.at(lo+j));
            sums[k].put(a,b,view.z(j),view.mass(j));
        }
    }
    for(I j=0;j<f.nuclei;++j){
        Center c=sums[j].finish();out.append(c);
        D rad=c.radial();if(rad>0)radii.add(rad);if(c.sz>0)heights.add(c.sz);
    }
    out.finish(f.nuclei);
    f.core=std::sqrt(2.)*median(radii);f.tall=median(heights);
}
// Values are reduced in prior order and remain planar double columns.
inline Column sizes(const Field& f,Arena& scratch,Arena& store,L h,L w,D side,const Limits& cap){
    require(h>0&&w>0&&h<=INT64_MAX/w/16&&side>0&&f.moments,"invalid size grid");
    Arena::Scope work(scratch);const L sites=h*w;
    Paged<std::array<D,2>> area(scratch,sites,cap.bins);
    vector<Center> row(min(row_block,f.nuclei));
    for(L i=0;i<f.nuclei;i+=row_block){
        const L n=min(row_block,f.nuclei-i);f.moments.read(row.data(),i,n);
        for(L k=0;k<n;++k){
            const Center& u=row[k];L q=min(L(u.y/side),h-1)*w+min(L(u.x/side),w-1);
            auto& t=area[q];t[0]+=(u.sx*u.sx+u.sy*u.sy)*u.count;t[1]+=max(u.count-1.,0.);
        }
    }
    Column result;result.create(store,2*sites,sizeof(D));
    vector<D> a(min(sites,row_block)),b(a.size());
    for(L i=0;i<sites;i+=row_block){
        L n=min(row_block,sites-i);
        for(L j=0;j<n;++j){auto& z=area[i+j];a[j]=z[0];b[j]=z[1];}
        result.write(a.data(),i,n);result.write(b.data(),sites+i,n);
    }
    return result;
}

template<class Where>Record without(const Field& parent,Field& child,const Where& where,Team& team,
                                    Arena& store,Arena& scratch,L minimum,L population,const Limits& cap={}){
    require(parent.owner==child.owner&&parent.n>0&&parent.half,"non-parent field");
    Record proof;
    {
        Arena::Scope workspace(scratch);
        Selection subset(parent,team,scratch,cap);subset.mark(where);
        proof.left=subset.total();if(proof.left<minimum)return proof;
        if(!subset.number(child,scratch,store,population,cap,proof))return proof;
        child.n=proof.left;child.source=parent.source;child.genes=parent.genes;
        child.mass=parent.mass;child.often=parent.often;
        child.collinear=parent.collinear;child.area=parent.area;child.area_limit=parent.area_limit;
        child.cells.create(store,parent.cells.n,4);
        subset.cells(child);subset.columns(child);
    }
    gap(child,team,scratch,cap,proof);
    measure(child,store,scratch,cap,proof);
    proof.active=true;return proof;
}
} // namespace septum_stream::domain
