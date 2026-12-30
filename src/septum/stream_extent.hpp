#pragma once
#include "stream_contour.hpp"
#include "stream_support.hpp"

namespace septum_stream::extent {
using atlas::Cover;
using atlas::Mask;
using atlas::File;
struct Grid {
    L rows,cols,units,block;
    D pitch;
    bool single;
    L column_count()const noexcept{return beam::ceil_div(cols,block);}
    L pixel(F a,L length)const noexcept{
        D p=single?D(F(a+F(.5*pitch))/F(pitch)):(D(a)+.5*pitch)/pitch;
        return min(L(p)/units,length-1);
    }
    L block_key(F x,F y)const noexcept{return pixel(y,rows)/block*column_count()+pixel(x,cols)/block;}
    template<class Read>void squares(L key,Read point)const{
        L stride=column_count();
        L row=(key/stride)*block,col=(key%stride)*block;
        for(L r=row;r<min(rows,row+block);++r)
            for(L c=col;c<min(cols,col+block);++c)point(r-row,r*cols+c);
    }
};
struct Budget {L order=40LL<<20,sites=192LL<<20;};
struct Audit {
    L tags=0,blocks=0,free=0,regions=0,kept=0,filled=0,runs=0;
    bool disk=false;
};
// Traverse one monotonically increasing key stream per row of the
// pooling aperture. Hidden and empty places contribute no votes.
struct Read {
    const beam::Sheet& chart;
    ReadCache input;
    L next=0;
    explicit Read(const beam::Sheet& q):chart(q),input(q.values,4,1<<15){}
    beam::Hit at(L key){
        if(chart.sparse){
            while(next<chart.values.n){
                const auto v=load_word<beam::Hit>(input.get(next));
                if(v.key>key)break;
                ++next;if(v.key==key)return v;
            }
        }else{
            B v=*input.get(key);
            if(v!=beam::unseen)return {key,L(v%5),L(v/5%5),L(v/25)};
        }
        return {key,0,0,0};
    }
};
struct Key {
    const Column& column;
    L next=0;
    ReadCache cache;
    explicit Key(const Column& src):column(src),cache(src,2,1<<15){}
    bool left()const{return next<column.n;}
    L value(){return L(cache[next]);}
    bool has(L query){
        while(left()&&value()<query)++next;
        return left()&&value()==query;
    }
};
inline Column unclaimed(const Field& f,const Grid& g,const Mask& original,Arena& temp,const Budget& b,Audit& a){
    Column out;out.create(temp,f.n,8);Column::Buffer<L> result(out);
    Arena::Scope scope(temp);Runs<L> order(temp,f.n,b.order);
    L last=-1;Window view(f);CellCursor cursor(f);
    for(L lo=0;lo<f.n;lo+=row_block){
        L n=min(row_block,f.n-lo);view.load(lo,n,nuclei|xy);
        for(L j=0;j<n;++j)if(view.nucleus(j)>=0){
            ++a.tags;
            auto [x,y]=view.position(j,cursor.at(lo+j));
            L key=g.block_key(x,y);if(key!=last)order.add(key);last=key;
        }
    }
    order.finish();a.runs+=order.runs();last=-1;
    vector<Key> frontier;
    if(original.sparse)for(L i=0;i<g.block;++i)frontier.emplace_back(original.payload);
    Mask::Lookup current(original);
    order.visit([&](L key){
        if(key==last)return;
        ++a.blocks;last=key;
        bool taken=false;
        g.squares(key,[&](L i,L position){taken|=original.sparse?frontier[i].has(position):current.test(position);});
        if(!taken){result.append(key);++a.free;}
    });
    result.finish(a.free);out.n=a.free;return out;
}
struct Node {
    L up,dn,no;
    I root;
    bool win;
    void take(L u,L d,L n)noexcept{up+=u;dn+=d;no+=n;}
};
struct Components {
    Paged<Node> data;
    L count=0;
    Components(Arena& scratch,L n,L cap):data(scratch,n,cap){}
    I root(I id){
        for(;;){
            I parent=data[id].root;
            if(parent==id)return id;
            I next=data[parent].root;data[id].root=next;id=next;
        }
    }
    void join(I x,I y){
        I lo=root(x),hi=root(y);if(lo==hi)return;
        if(lo>hi)std::swap(lo,hi);
        Node z=data[hi];data[hi].root=lo;data[lo].take(z.up,z.dn,z.no);--count;
    }
    void merge(const Column& keys,const beam::Sheet& chart,const Grid& g){
        vector<Read> cursor;for(L i=0;i<g.block;++i)cursor.emplace_back(chart);
        Key here(keys),above(keys);L last=-1,width=g.column_count();
        for(I i=0;i<keys.n;++i,++here.next){
            L k=here.value();Node v{0,0,0,i,false};
            g.squares(k,[&](L j,L pos){auto t=cursor[j].at(pos);v.take(t.up,t.dn,t.no);});
            data[i]=v;++count;
            if(k%width&&k==last+1)join(i,i-1);
            if(k>=width&&above.has(k-width))join(i,I(above.next));
            last=k;
        }
        require(count>=1&&count<=keys.n,"invalid component table");
    }
    void decide(D yes,D no){
        D price=2.*std::log(double(max<L>(count,2)));
        for(I i=0;i<data.n;++i){
            auto v=data[i];if(v.root!=i)continue;
            data[i].win=(2.*yes*D(min(v.up,v.dn))+no*D(v.no)>price);
        }
    }
};
inline Cover add(Cover input,File output,const Grid& g,const Column& keys,Components& c,
                 Arena& temp,const Budget& b,Audit& a){
    Runs<L> cells(temp,min(g.rows*g.cols,keys.n*g.block*g.block),b.order);
    Key here(keys);
    for(I i=0;i<keys.n;++i,++here.next){
        I root=c.root(i);if(!c.data[root].win)continue;
        ++a.kept;g.squares(here.value(),[&](L,L position){cells.add(position);});
    }
    if(!a.kept)return input;
    cells.finish();a.runs+=cells.runs();a.filled=cells.count();
    auto dst=std::make_shared<Mask>(output,input->pool,g.rows,g.cols,1);
    if(input->sparse){
        Column joined;joined.create(output->area,input->used+cells.count(),8);
        Column::Buffer<L> out(joined);Key old(input->payload);
        cells.visit([&](L i){
            while(old.left()&&old.value()<i){out.append(old.value());++old.next;}
            out.append(i);
        });
        while(old.left()){out.append(old.value());++old.next;}
        out.finish(joined.n);dst->keys(joined);
    }else{
        Column selected;selected.create(temp,cells.count(),8);Column::Buffer<L> out(selected);
        cells.visit([&](L i){out.append(i);});out.finish(cells.count());
        Mask::Lookup read(*input);Key active(selected);
        dst->pack([&](B* block,L first,L n){
            for(L i=0;i<n;++i)block[i]=read.test(first+i)||active.has(first+i);
        });
    }
    require(dst->used==input->used+a.filled,"overlapping tissue extension");
    return dst;
}
inline Cover extend(const Field& f,const beam::Sheet& q,Cover input,File output,const Grid& g,
                    D yes,D no,Arena& temp,Audit& a,Budget b={}){
    require(f.nucleus&&q.depth==1&&input&&input->z==1&&input->h==g.rows&&input->w==g.cols&&
            q.nx==g.cols&&q.ny==g.rows&&g.block>0&&g.units>0&&g.pitch>0.&&
            (q.sparse?q.values.bytes==sizeof(beam::Hit):(q.values.bytes==1&&q.values.n==g.rows*g.cols)),
            "invalid planar evidence");
    if(!input->used)return input;
    Arena::Scope lease(temp);
    Column keys=unclaimed(f,g,*input,temp,b,a);
    if(!keys.n)return input;
    Components c(temp,keys.n,b.sites);a.disk=!c.data.direct;
    c.merge(keys,q,g);a.regions=c.count;c.decide(yes,no);
    return add(input,output,g,keys,c,temp,b,a);
}
} // namespace septum_stream::extent
