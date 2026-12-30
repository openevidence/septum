#pragma once
#include "stream_contour.hpp"
#include "stream_tournament.hpp"

namespace septum_stream::voxel {
using beam::Hit;
using cut::Rate;
using cut::Rules;
using Wide=__int128_t;
// Bytes leased to one live pass, never a limit on the support or on
// the number of faces inspected. Site, order and path leases are disjoint.
struct Budget {
    L sites=204LL<<20,queue=20LL<<20,roster=42LL<<20,order=24LL<<20;
    L layers=12LL<<20,parent=24LL<<20;
};
struct Result {
    cut::Audit chart;
    vector<D> scores;
    vector<Wide> energy;
    Column keys;
    I winner=-1;
    D value=0;
    Wide exact=0;
    L accepted=0,joins=0,loads=0,spills=0,largest=0,work=0,rounds=0;
};
struct Shape {
    L z,y,x,area;
    explicit Shape(L deep,L rows,L cols):z(deep),y(rows),x(cols){
        require(x>0&&y>0&&z>0&&x<=INT64_MAX/y/z,"invalid volume dimensions");area=x*y;
    }
    Shape reduce(L k)const{return Shape(beam::ceil_div(z,k),beam::ceil_div(y,k),beam::ceil_div(x,k));}
    L cell(L key,I step,const Shape& pool)const noexcept{
        return (key/area/step*pool.y+(key%area/x)/step)*pool.x+key%x/step;
    }
    L adjacent(L key,L dz,L dy,L dx)const noexcept{
        L i=key/area+dz,j=(key%area)/x+dy,k=key%x+dx;
        if(i<0||i>=z||j<0||j>=y||k<0||k>=x)return -1;
        return (i*y+j)*x+k;
    }
};
struct Table {
    Shape shape;
    Column data;
    I size()const{return I(data.n);}
    void check()const{
        require(data.n>=0&&data.n<=INT32_MAX-6&&data.bytes==I(sizeof(Hit)),"invalid sparse population");
    }
    cut::Audit totals()const{
        check();cut::Audit q;vector<Hit> block(min(data.n,row_block));L previous=-1,all=0;
        for(L first=0;first<data.n;first+=row_block){
            L n=min(row_block,data.n-first);data.read(block.data(),first,n);
            for(L i=0;i<n;++i){
                auto v=block[i];require(v.key>previous&&v.key<shape.z*shape.area,"invalid active face order");
                previous=v.key;
                for(L x:{v.up,v.dn,v.no}){require(x>=0&&x<=INT64_MAX-all,"invalid active count");all+=x;}
                q.up+=v.up;q.dn+=v.dn;q.split+=v.no;++q.seen;q.largest=max(q.largest,v.up+v.dn+v.no);
            }
        }
        return q;
    }
    struct Read {
        const Table& table;
        const Hit* direct;
        std::unique_ptr<ReadCache> cache;
        explicit Read(const Table& t,const Hit* base=nullptr):table(t),direct(base){
            if(!base)cache=std::make_unique<ReadCache>(t.data,8,1<<15);
        }
        Hit at(L i){return direct?direct[i]:load_word<Hit>(cache->get(i));}
        L key(L i){return direct?direct[i].key:load_word<L>(cache->get(i));}
    };
};
inline Table reduce(const Table& src,I block,Paged<I>& owner,Arena& temp,const Budget& cap,Result& out){
    require(block>0,"nonpositive reduction");
    Table dst{src.shape.reduce(block),{}};
    dst.data.create(temp,src.size(),sizeof(Hit));
    Arena::Scope lease(temp);
    struct Block {
        Hit v;I row;
        bool operator<(const Block& b)const noexcept{return v.key<b.v.key||(v.key==b.v.key&&row<b.row);}
    };
    Runs<Block> order(temp,src.size(),cap.order);Table::Read read(src);
    for(I j=0;j<src.size();++j){
        Hit v=read.at(j);v.key=src.shape.cell(v.key,block,dst.shape);order.add({v,j});
    }
    order.finish();out.spills+=order.runs();
    Hit pivot{-1,0,0,0};Column::Buffer<Hit> write(dst.data);I m=0;
    order.visit([&](Block p){
        auto v=p.v;
        if(v.key!=pivot.key){
            if(pivot.key>=0)write.append(pivot);
            pivot=v;++m;
        }else{pivot.up+=v.up;pivot.dn+=v.dn;pivot.no+=v.no;}
        owner[p.row]=m-1;
    });
    if(pivot.key>=0)write.append(pivot);
    write.finish(m);dst.data.n=m;
    return dst;
}
inline L gain(const Hit& v,const Rate& r,I unit){
    D x=std::nearbyint((r[0]*(D(v.up)+D(v.dn))+r[1]*D(v.no))*D(unit));
    require(std::abs(x)<=0x1p53,"inexact volume capacity");return L(x);
}
// One positive residual per physical face. A vertex with a nonzero
// terminal is a root, so its terminal and its tree distance never coexist.
// Presence bits distinguish holes from closed seams. The two high bits of
// the mask hold an exterior or interior terminal inherited from refinement.
struct Site {
    static constexpr bool base=true;
    static constexpr I root=6,unset=8;
    I link[4],state,next;
    H cap[3];
    B tree,live,faces,u,v,w;
    void set(I s,I p){tree=B(16*(s+1)+p);}
    I side()const{return (tree>>4)-1;}
    I parent()const{return tree&15;}
    void change(I p){tree=B((tree&48)|p);}
    I rank()const{return parent()==root?0:state;}
    void rank(I r){state=r;}
    I excess()const{return parent()==root?state:0;}
    bool drain(I f){state-=f;return !state;}
    I forward(I k)const{return cap[k];}
    void change_flow(I k,I f){cap[k]=H(I(cap[k])+f);}
    bool active(I d)const{return live&(1<<d);}
    bool present(I d)const{return faces&(1<<d);}
    void open(I d){live|=B(1<<d);}
    I peer(I i,I d)const{return d<2?i+(d?-1:1):link[d-2];}
    void pack(const Hit& h,int pin){
        if(pin)faces|=B(pin>0?64:128);
        // The escape never rounds large counts. The source remains in key
        // order, as are all reads of an escaped three-channel record.
        if(h.up>=255||h.dn>255||h.no>255)u=255;
        else{u=B(h.up);v=B(h.dn);w=B(h.no);}
    }
    Hit votes(Table::Read& data,I i)const{
        return u==255?data.at(i):Hit{0,L(u),L(v),L(w)};
    }
    L price(const Hit& h,const Rate& r,const Rules& rules)const{
        return (faces&192)?((faces&64)?L(rules.pin):-L(rules.pin)):gain(h,r,rules.unit);
    }
};
static_assert(sizeof(Site)==36);

// Independent offset streams meet at every actual full-resolution edge.
// Horizontally adjacent keys must also be adjacent ranks.
struct Offset {
    Table::Read source;
    I pos=0;
    explicit Offset(const Table& t):source(t){}
    I match(L key){
        while(pos<source.table.size()&&source.key(pos)<key)++pos;
        return pos<source.table.size()&&source.key(pos)==key?pos:-1;
    }
};
struct Board {
    const I n;
    const L cells,bytes,pages;
    Raw<Site> nodes;
    Column values,stack;
    Site blank{};
    struct Address {L page,item;};
    Address locate(I i)const noexcept{return {i/cells,i%cells};}
    Board(Arena& tmp,L room,I count,I workers):n(count),
        cells(L(std::bit_floor(Q(max<L>(1,min<L>(4096/sizeof(Site),room/workers/2/sizeof(Site))))))),
        bytes(cells*sizeof(Site)),pages((n+cells-1)/cells){
        stack.create(tmp,n,sizeof(I));
        if(n<=room/L(sizeof(Site)))nodes=local_array<Site>(n);
        else values.create(tmp,pages*cells,sizeof(Site));
    }
    void compile(const Table& t,Paged<I>* owner,Paged<int8_t>* flags,Result& out){
        Table::Read row(t);Offset above(t),below(t),back(t),front(t);
        std::unique_ptr<Column::Buffer<Site>> file;
        if(!nodes)file=std::make_unique<Column::Buffer<Site>>(values);
        const Shape& g=t.shape;L prev=-1;
        for(I i=0;i<n;++i){
            const Hit h=row.at(i);const L key=h.key,x=key%g.x,y=key/g.x%g.y,z=key/g.area;
            Site s{};
            if(x&&prev==key-1){s.faces|=2;++out.joins;}
            if(x+1<g.x&&i+1<n&&row.key(i+1)==key+1)s.faces|=1;
            auto connect=[&](I d,I j){
                if(j<0)return;
                s.faces|=B(1<<d);s.link[d-2]=j;
                out.joins+=d&1;
            };
            if(y+1<g.y)connect(2,below.match(key+g.x));
            if(y)connect(3,above.match(key-g.x));
            if(z+1<g.z)connect(4,front.match(key+g.area));
            if(z)connect(5,back.match(key-g.area));
            s.pack(h,flags?(*flags)[(*owner)[i]]:0);prev=key;
            if(nodes)nodes[i]=s;else file->append(s);
        }
        if(file){
            for(L j=n;j<values.n;++j)file->append(blank);
            file->finish(values.n);++out.loads;
        }
        out.largest=max<L>(out.largest,n);
    }
};

// A range is owned until its forest is quiescent and all writes complete.
// Ranges on one level never share a physical graph page or an orphan slot.
struct Local {
    using Node=Site;
    Site* base;I offset;
    const Site& see(I i)const noexcept{return base[i-offset];}
    Site& edit(I i)const noexcept{return base[i-offset];}
};
struct Graph {
    const Table& t;
    const Rules& rules;
    const I n,b;
    Team& team;
    const Budget& cap;
    Result& out;
    const L lease;
    Board board;
    cut::Activity activity;
    L colors=0;
    Graph(const Table& q,const Rules& r,Arena& tmp,const Budget& budget,Result& target,
          Team& staff,Paged<I>* owner=nullptr,Paged<int8_t>* flags=nullptr):t(q),rules(r),n(t.size()),b(r.edge),
        team(staff),cap(budget),out(target),lease(cap.sites+cap.roster+cap.queue),board(tmp,lease,n,team.size()){
        require(n>0&&b>=0&&b<32768,"invalid sparse edge");
        board.compile(t,owner,flags,out);
    }
    I base(L raw)const noexcept{
        const L limit=L(6)*b+1;return I(std::clamp(raw,-limit,limit));
    }
    template<class Fn>void range(I start,I end,L bytes,cut::Activity& account,bool persist,Fn job){
        if(board.nodes){Local all{board.nodes.get(),0};job(all);return;}
        if(end-start<=bytes/L(sizeof(Site))){
            auto data=local_array<Site>(end-start);
            board.values.read(data.get(),start,end-start);++account.loads;
            Local block{data.get(),start};job(block);
            if(persist){board.values.write(data.get(),start,end-start);++account.dirty;}
            return;
        }
        cut::Cached<Site,Board> window(board,account,bytes);job(window);
        if(persist)window.flush();
    }
    template<class Grid>void seed(cut::Forest<Grid,6>& forest,const Rate& r,I start,I end){
        auto& raw=forest.grid;
        Table::Read input(t);
        for(I i=start;i<end;++i){
            Site s=raw.see(i);const auto votes=s.votes(input,i);
            const L g=s.price(votes,r,rules);
            s.next=cut::idle;s.state=base(g);s.live=0;
            for(I d=0;d<6;++d){
                if(!(d&1))s.cap[d>>1]=H(b);
                if(!s.present(d))continue;
                I j=s.peer(i,d);if(j<start||j>=end)continue;
                s.open(d);
                if(!(d&1)||!s.state)continue;
                auto& other=raw.edit(j);I f=0;
                if(s.state>0&&other.state<0)f=min({b,s.state,-other.state});
                if(s.state<0&&other.state>0)f=-min({b,-s.state,other.state});
                other.change_flow(d>>1,f);other.state+=f;s.state-=f;
            }
            raw.edit(i)=s;
        }
        for(I i=start;i<end;++i){
            auto& s=raw.edit(i);I e=s.state;
            s.set((e>0)-(e<0),e?Site::root:Site::unset);
            if(e){++forest.stats.roots;forest.stats.positive+=max(e,0);forest.push(i);}
        }
    }
    template<class Grid>void join(cut::Forest<Grid,6>& forest,I start,I mid,I end){
        if(mid==end)return;
        // At most stride-1 other occupied keys lie strictly between a
        // pair of opposite ends. Even very long sparse edges cannot
        // cross a seam from an earlier position than this interval.
        const L strides[]={1,t.shape.x,t.shape.area};
        const L extents[]={t.shape.x,t.shape.y,t.shape.z};
        for(I k=0;k<3;++k)if(extents[k]>1){
            I first=I(max<L>(start,mid-strides[k]));I d=2*k;
            for(I i=first;i<mid;++i){
                const auto s=forest.grid.see(i);
                if(!s.present(d))continue;
                I j=s.peer(i,d);
                if(j>=mid&&j<end)forest.expose(i,d);
            }
        }
    }
    void balance(const Rate& r){
        const I nt=team.size();vector<cut::Activity> history(nt);
        const L rows=max<L>(1,min(beam::ceil_div(board.pages,nt),lease/nt/board.bytes))*board.cells;
        for(L width=rows;;width*=2){
            L count=beam::ceil_div(n,width);L workers=min<L>(nt,count);
            team.each(count,[&](L a,L last,int k){
                auto& h=history[k];cut::Orphans stack(board.stack,max<L>(4,cap.queue/workers),h);
                for(L j=a;j<last;++j){
                    const I start=I(j*width),end=I(min<L>(n,start+width));
                    const I mid=I(min<L>(end,start+width/2));
                    if(width!=rows&&mid==end)continue;
                    range(start,end,lease/workers,h,true,[&](auto& raw){
                        stack.start(cut::Shape(1,n),{0,start,1,end-start});
                        using Grid=std::remove_reference_t<decltype(raw)>;
                        cut::Forest<Grid,6> flow(raw,1,b,stack);
                        if(width==rows)seed(flow,r,start,end);
                        else join(flow,start,mid,end);
                        flow.settle();
                    });
                }
            });
            ++out.rounds;if(count==1)break;
        }
        activity={};for(const auto& h:history)activity.add(h);
        out.work+=activity.visits;
    }
    template<class Grid>static I leader(Grid& raw,I i){
        for(;;){
            I j=raw.see(i).next;if(j==i)return i;
            I k=raw.see(j).next;if(k==j)return j;
            raw.edit(i).next=k;i=k;
        }
    }
    // The primal uses the original (not saturated) unary. For each arc
    // verify conservation, forest linkage, and closed reachability of
    // the positive and negative sets. This fixes the source-minimum tie.
    // Once checked, the idle queue word becomes a component parent and
    // the no-longer-needed active mask becomes a count of exterior faces.
    Wide solve(const Rate& r,bool label){
        balance(r);Wide primal=0,dual=0;colors=0;
        range(0,n,lease,activity,label,[&](auto& raw){
            Table::Read data(t);
            for(I i=0;i<n;++i){
                const Site s=raw.see(i);I sign=s.side(),parent=s.parent(),root=i;
                const L g=s.price(s.votes(data,i),r,rules);
                I e=s.excess(),unary=e,rim=0;
                cut::check(s.next==cut::idle&&s.live==(s.faces&63));
                if(!sign)cut::check(parent==Site::unset);
                else if(parent==Site::root)cut::check(sign*e>0);
                else cut::check(parent<6&&s.active(parent)&&s.rank()>0);
                if(sign==1){primal+=g;if(label)++colors;}
                for(I d=0;d<6;++d)if(s.active(d)){
                    const I j=s.peer(i,d);cut::check(j>=0&&j<n);
                    const Site t=raw.see(j);
                    cut::check(t.present(d^1)&&t.peer(j,d^1)==i);
                    const I f=d&1?2*b-t.forward(d/2):s.forward(d/2);
                    cut::check(f>=0&&f<=2*b);unary+=b-f;
                    if(d==parent)cut::check(t.side()==sign&&t.rank()<s.rank()&&(sign>0?f<2*b:f>0));
                    if(sign==1&&t.side()!=1){cut::check(!f);primal-=b;++rim;}
                    if(sign==-1&&t.side()!=-1)cut::check(f==2*b);
                    if(label&&(d&1)&&sign==1&&t.side()==1){
                        I id=leader(raw,j);
                        if(id==root)continue;
                        --colors;
                        if(root==i)root=id;
                        else{raw.edit(max(root,id)).next=min(root,id);root=min(root,id);}
                    }
                }
                cut::check(unary==base(g));dual+=max<L>(0,L(e)+g-unary);
                if(label&&sign==1){auto& p=raw.edit(i);p.next=root;p.live=B(rim);}
            }
        });
        cut::check(dual==primal&&colors>=0);
        return primal;
    }
    D score(const Rate& r,Arena& tmp,Paged<B>* selected){
        if(!colors){out.loads+=activity.loads;return 0.;}
        Arena::Scope scope(tmp);
        struct Sum {L up,dn,no,outline;};
        Paged<Sum> sums(tmp,colors,cap.queue);
        Paged<B> good(tmp,selected?colors:0,cap.layers);
        cut::Gains ordered;ordered.start(tmp,colors);
        D value=0.;
        range(0,n,lease,activity,false,[&](auto& raw){
            I seen=0;Table::Read src(t);
            for(I i=0;i<n;++i){
                const Site s=raw.see(i);if(s.side()!=1)continue;
                const I id=s.next==i?++seen:-raw.see(s.next).next;
                cut::check(id>0&&id<=colors);
                raw.edit(i).next=-id;
                const Hit h=s.votes(src,i);auto& x=sums[id-1];
                x.up+=h.up;x.dn+=h.dn;x.no+=h.no;x.outline+=s.live;
            }
            cut::check(seen==colors);
            for(I k=0;k<seen;++k){
                auto q=sums[k];
                D v=2.*r[0]*D(min(q.up,q.dn))+r[1]*D(q.no)-rules.perimeter*D(q.outline)-rules.need;
                if(v>0.)ordered.push(v);
                if(selected)good[k]=B(v>0.);
            }
            value=ordered.done();
            if(selected&&value>out.value){
                for(I i=0;i<n;++i){
                    const Site s=raw.see(i);(*selected)[i]=s.side()==1?good[-s.next-1]:0;
                }
            }
        });
        out.loads+=activity.loads;return value;
    }
    template<class F>void positive(F put){
        range(0,n,lease,activity,false,[&](auto& raw){
            Table::Read input(t);
            for(I i=0;i<n;++i)if(raw.see(i).side()==1)put(input.at(i));
        });
        out.loads+=activity.loads;
    }
};

inline void compare(const Table& t,const Rules& rule,Paged<B>* selected,Arena& temp,const Budget& cap,Result& out,Team& team){
    Arena::Scope local(temp);
    Graph graph(t,rule,temp,cap,out,team);
    for(I k=0;k<I(rule.rates.size());++k){
        Rate r=rule.rates[k];out.energy[k]=graph.solve(r,true);
        D v=graph.score(r,temp,selected);out.scores[k]=v;
        if(v>out.value){out.value=v;out.winner=k;}
    }
}
inline void surround(const Table& t,Paged<B>& chosen,Paged<int8_t>& flag){
    Table::Read row(t),other(t);const auto& g=t.shape;
    for(L dz=-1;dz<=1;++dz){
        if(g.z==1&&dz)continue;
        for(L dy=-1;dy<=1;++dy)for(L dx=-1;dx<=1;++dx){
            I j=0;
            for(I i=0;i<t.size();++i){
                L target=g.adjacent(row.key(i),dz,dy,dx);if(target<0)continue;
                while(j<t.size()&&other.key(j)<target)++j;
                if(j<t.size()&&other.key(j)==target&&chosen[j])++flag[i];
            }
        }
    }
    for(I i=0;i<t.size();++i){
        L key=row.key(i),z=key/g.area,y=key%g.area/g.x,x=key%g.x;
        L all=(1+(x>0)+(x+1<g.x))*(1+(y>0)+(y+1<g.y))*(1+(z>0)+(z+1<g.z));
        auto& v=flag[i];v=v==all?1:v==0?-1:0;
    }
}
inline void refine(const Table& t,const Rules& rule,Paged<I>& owner,Paged<int8_t>& flag,Arena& temp,
                   const Budget& cap,Result& out,Team& team){
    Arena::Scope scope(temp);Graph graph(t,rule,temp,cap,out,team,&owner,&flag);
    out.exact=graph.solve(rule.rates[out.winner],false);
    Column::Buffer<L> ordered(out.keys);L kept=0;
    graph.positive([&](Hit row){
        out.accepted+=row.up+row.dn+row.no;ordered.append(row.key);++kept;
    });
    ordered.finish(kept);out.keys.n=kept;
}
inline Result run(const Table& t,const Rules& rule,bool save,I block,Arena& store,Arena& temp,Team& team,Budget cap={}){
    require(!rule.rates.empty()&&rule.rates.size()<=INT32_MAX&&rule.edge>=0&&rule.edge<32768&&rule.unit>0,
            "invalid sparse rate book");
    Arena::Scope scope(temp);Result out;out.chart=t.totals();
    out.scores.assign(rule.rates.size(),0.);out.energy.resize(rule.rates.size());
    if(save)out.keys.create(store,t.size(),8);
    if(!out.chart.count()){out.keys.n=0;return out;}
    if(!save){compare(t,rule,nullptr,temp,cap,out,team);return out;}
    Paged<I> owner(temp,t.size(),cap.parent);
    Table pooled=reduce(t,block,owner,temp,cap,out);auto totals=pooled.totals();
    require(totals.up==out.chart.up&&totals.dn==out.chart.dn&&totals.split==out.chart.split,"lost volume votes");
    Paged<B> chosen(temp,pooled.size(),cap.layers);
    compare(pooled,rule,&chosen,temp,cap,out,team);
    if(out.winner<0){out.keys.n=0;return out;}
    Paged<int8_t> flags(temp,pooled.size(),cap.layers);
    surround(pooled,chosen,flags);
    refine(t,rule,owner,flags,temp,cap,out,team);
    return out;
}
inline Result run(const beam::Sheet& q,const Rules& r,bool save,I step,Arena& store,Arena& temp,Team& team,Budget cap={}){
    require(q.sparse&&q.values.n==q.seen,"invalid sparse contour");
    Table t{Shape(q.depth,q.ny,q.nx),q.values};return run(t,r,save,step,store,temp,team,cap);
}
} // namespace septum_stream::voxel
