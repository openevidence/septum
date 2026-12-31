#pragma once
#include "stream_pages.hpp"

namespace septum_stream {
// An ordered empirical measure. The file stores raw ordered keys or
// (key,multiplicity) pairs, whichever is shorter, independently per page.
// At most two pages of capacity d per run are charged to a merge slab on
// average. In the worst case a slab contains R starts and can overlap only
// one earlier page from each of R runs, so it too is at most 2*R*d long.
template<class T>struct Measure {
    using W=Key<T>;
    static constexpr L unit=sizeof(W);
    struct Edge {
        W key;L rank;
        bool operator<(const Edge& v)const{return key<v.key||(key==v.key&&rank<v.rank);}
    };
    struct Page {
        // Before the merge, begin is global offset of the sorted run plus
        // local rank. After the merge, it is the actual global rank.
        W first,last;L begin,at;I n,stored,different;
        Edge low()const{return {first,begin};}
        Edge high()const{return {last,begin+n-1};}
        L end()const{return begin+n;}
        bool pairs()const{return stored<n;}
    };
    struct Tally {
        L runs=0,step=0,slabs=0,segments=0,largest=0;
        L source=0,source_spill=0,source_load=0;
    } stats;
    const int input,file;
    const L n,room,cap;
    Team& team;
    std::unique_ptr<Spool> bank;
    vector<Page> pages;
    L distinct=0;
    D middle=0;

    static D as_double(W w)noexcept{return D(value<T>(w));}
    static Page deposit(Spool& disk,const W* x,W* tmp,L count,L base){
        require(count>0&&count<=INT32_MAX,"bad rank page size");
        I k=1,m=0;W prev=x[0];I span=1;
        auto flush=[&]{
            if(m+2<count){tmp[m++]=prev;tmp[m++]=W(span);}
            else m=I(count);
        };
        for(L j=1;j<count;++j){
            W w=x[j];
            if(w!=prev){
                k+=as_double(w)!=as_double(prev);
                flush();span=1;prev=w;
            }else ++span;
        }
        flush();
        L a=disk.append(m<count?tmp:x,m*unit);
        return {x[0],x[count-1],base,a,I(count),m,k};
    }
    static L slice(const Page& p,const Spool& disk,W* dst,W* tmp,Edge low,Edge high){
        // A cut is a page start. The ordinal of another page is therefore
        // wholly on one side of the cut, even if its keys overlap the cut.
        if(!(p.low()<high)||p.high()<low)return 0;
        disk.load(tmp,p.stored*unit,p.at);
        L n=0;
        if(!p.pairs()){
            const W* a=tmp;const W* b=tmp+p.stored;
            if(p.low()<low)a=p.begin<low.rank?std::upper_bound(a,b,low.key):std::lower_bound(a,b,low.key);
            if(!(p.high()<high))b=p.begin<high.rank?std::upper_bound(a,b,high.key):std::lower_bound(a,b,high.key);
            std::copy(a,b,dst);return b-a;
        }
        for(I j=0;j<p.stored;j+=2){
            Edge e{tmp[j],p.begin};
            if(e<low)continue;
            if(!(e<high))break;
            L m=L(tmp[j+1]);std::fill_n(dst+n,m,e.key);n+=m;
        }
        return n;
    }
    void merge(vector<Page>& stream,W* a,W* b){
        // Partition every key by (key, source run, local ordinal). These
        // boundaries choose execution units only, never a scientific rank.
        const L runs=stats.runs, count=L(stream.size());
        vector<Edge> starts(count);
        for(L j=0;j<count;++j)starts[j]=stream[j].low();
        std::sort(starts.begin(),starts.end());
        vector<Edge> fences;
        for(L i=0;i<count;i+=runs)fences.push_back(starts[i]);
        stats.slabs=L(fences.size());
        fences.push_back({std::numeric_limits<W>::max(),n});
        vector<vector<I>> joins(size_t(stats.slabs));
        auto index=[&](Edge e){return std::upper_bound(fences.begin(),fences.end(),e)-fences.begin()-1;};
        for(L j=0;j<count;++j){
            const Page& p=stream[j];
            const L start=index(p.low()),end=index(p.high());
            require(start>=0&&end<stats.slabs,"rank edge outside merge");
            for(L g=start;g<=end;++g)joins[g].push_back(I(j));
        }
        auto out=std::make_unique<Spool>(file,bank->next(),room);
        pages.resize(size_t(stats.slabs));
        team.each(stats.slabs,[&](L lo,L hi,int k){
            L span=cap/team.size();W* x=a+k*span;W* y=b+k*span;
            for(L g=lo;g<hi;++g){
                require(L(joins[g].size())<=2*runs,"rank merge bound");
                L len=0;
                for(I j:joins[g]){
                    const Page& p=stream[j];
                    require(len+p.n<=span,"rank merge slab overflow");
                    len+=slice(p,*bank,x+len,y,fences[g],fences[g+1]);
                }
                require(len&&len<=span,"empty or invalid merge");
                order(x,y,len,nullptr);
                pages[g]=deposit(*out,x,y,len,0);
            }
        });
        L u=0;
        for(auto& p:pages){p.begin=u;u+=p.n;}
        require(u==n,"rank merge conservation");
        stats.source=bank->size.load();stats.source_spill=bank->bytes();stats.source_load=bank->fetched.load();
        bank=std::move(out);
    }
    Measure(int raw,int scratch,L length,Team& workers,L window,L cache):input(raw),file(scratch),n(length),
        room(cache),cap(window/unit),team(workers){
        require(n>0&&n<=INT32_MAX&&cap>0&&cap<=INT32_MAX&&room>=0,"invalid coordinate capacity");
        Files f;f.check(input,n*unit);f.check(file,0);
        stats.runs=(n+cap-1)/cap;
        stats.step=cap/(2*stats.runs*team.size());
        require(stats.step>=1,"rank buffer too small");
        bank=std::make_unique<Spool>(file,0,room);
        {
            Raw<W> a(local_array<W>(min(n,cap))),b(local_array<W>(min(n,cap)));
            vector<Page> src;
            for(L at=0;at<n;at+=cap){
                const L len=min(cap,n-at);
                team.each(len,[&](L lo,L hi,int){
                    get(input,a.get()+lo,hi-lo,at+lo);
                    for(L j=lo;j<hi;++j){
                        const T v=std::bit_cast<T>(a[j]);
                        require(std::isfinite(v),"nonfinite coordinate");
                        a[j]=key(v);
                    }
                });
                order(a.get(),b.get(),len,&team);
                const L m=(len+stats.step-1)/stats.step,k=L(src.size());
                src.resize(size_t(k+m));
                team.each(m,[&](L lo,L hi,int){
                    for(L i=lo;i<hi;++i){
                        const L j=i*stats.step;
                        src[k+i]=deposit(*bank,a.get()+j,b.get()+j,min(stats.step,len-j),at+j);
                    }
                });
            }
            stats.segments=L(src.size());
            if(stats.runs>1)merge(src,a.get(),b.get());
            else{pages=std::move(src);stats.slabs=L(pages.size());}
        }
        L rank=0;
        for(auto& p:pages){
            require(p.begin==rank&&(!rank||p.first>=(&p-1)->last),"unsorted measure");
            if(rank&&as_double(p.first)==as_double((&p-1)->last))--p.different;
            distinct+=p.different;rank+=p.n;
            stats.largest=max<L>(stats.largest,p.n);
        }
        require(rank==n&&distinct>0,"incomplete coordinate support");
        middle=0.5*(select_distinct((distinct-1)/2)+select_distinct(distinct/2));
    }
    const Page* lookup(L j)const{
        require(j>=0&&j<n,"rank outside measured support");
        auto it=std::upper_bound(pages.begin(),pages.end(),j,[](L i,const Page& p){return i<p.begin;});
        return &*std::prev(it);
    }
    D select_distinct(L k)const{
        for(const Page& p:pages){
            if(k>=p.different){k-=p.different;continue;}
            D prev=p.begin?as_double((&p-1)->last):-std::numeric_limits<D>::infinity();
            Raw<W> tmp(local_array<W>(p.stored));bank->load(tmp.get(),p.stored*unit,p.at);
            for(I i=0;i<p.stored;i+=1+int(p.pairs())){
                D u=as_double(tmp[i]);
                if(u!=prev&&k--==0)return u;
                prev=u;
            }
        }
        throw std::runtime_error("missing distinct rank");
    }
    // Scratch capacity is the largest page; the slice can straddle pages.
    void pull(L lo,L len,W* dst,W* tmp)const{
        const Page* p=lookup(lo);
        require(len>=0&&lo+len<=n,"bad rank interval");
        for(L end=lo+len;lo<end;++p){
            L stop=min(end,p->end());
            if(!p->pairs())bank->load(dst,(stop-lo)*unit,p->at+(lo-p->begin)*unit);
            else{
                bank->load(tmp,p->stored*unit,p->at);
                L a=p->begin,m=0;
                for(I j=0;j<p->stored&&a<stop;j+=2){
                    L z=a+L(tmp[j+1]),s=max(lo,a),t=min(stop,z);
                    if(t>s){std::fill_n(dst+m,t-s,tmp[j]);m+=t-s;}
                    a=z;
                }
                require(m==stop-lo,"corrupt packed rank page");
            }
            dst+=stop-lo;lo=stop;
        }
    }
    template<class Fn>void visit(bool reverse,Fn fn)const{
        Raw<W> tmp(local_array<W>(stats.largest));
        for(L j=0;j<L(pages.size());++j){
            const auto& p=pages[reverse?pages.size()-1-j:j];
            bank->load(tmp.get(),p.stored*unit,p.at);
            int step=1+int(p.pairs());
            for(I i=0;i<p.stored;i+=step){
                I k=reverse?p.stored-i-step:i;
                fn(as_double(tmp[k]),p.pairs()?L(tmp[k+1]):1);
            }
        }
    }
};

struct Moments {
    D sum=0,squares=0;
    Moments operator+(Moments u)const noexcept{return {sum+u.sum,squares+u.squares};}
};

// Opposite rank intervals from an empirical measure are reduced by the
// actual NumPy 8-lane, 128-element pairwise tree. Scheduling entire subtrees
// in parallel changes neither a single parent nor the order of any sum.
template<class T>Moments paired(const Key<T>* x,const Key<T>* y,L n,D mid){
    if(n>128){
        const L left=n/2/8*8;
        return paired<T>(x,y+n-left,left,mid)+paired<T>(x+left,y,n-left,mid);
    }
    auto at=[&](L i){
        D a=Measure<T>::as_double(x[i])-mid,b=Measure<T>::as_double(y[n-1-i])-mid;
        return Moments{a+b,a*a+b*b};
    };
    Moments s{-0.,-0.};L i=0;
    if(n>=8){
        Moments v[8];
        for(L j=0;j<8;++j)v[j]=at(j);
        for(i=8;i+8<=n;i+=8)for(L j=0;j<8;++j)v[j]=v[j]+at(i+j);
        s=((v[0]+v[1])+(v[2]+v[3]))+((v[4]+v[5])+(v[6]+v[7]));
    }
    for(;i<n;++i)s=s+at(i);
    return s;
}

template<class T>Moments summarize(const Measure<T>& f){
    using W=Key<T>;
    struct Node {L rank,len,left=-1,right=-1;Moments value{};};
    // _axis sums one _parts slice at a time. Split only below those
    // parent nodes and add their completed values in the original order.
    constexpr L slice=L(1)<<18;
    const L space=min(min(f.n,slice),max<L>(128,f.cap/(2*f.team.size())));
    vector<Node> nodes;
    vector<L> leaves;
    auto descend=[&](auto& self,L lo,L size)->L{
        const L j=L(nodes.size());nodes.push_back({lo,size});
        if(size<=space){leaves.push_back(j);return j;}
        const L cut=size/2/8*8;
        const L a=self(self,lo,cut),b=self(self,lo+cut,size-cut);
        nodes[j].left=a;nodes[j].right=b;return j;
    };
    vector<L> roots;
    for(L i=0;i<f.n;i+=slice)roots.push_back(descend(descend,i,min(f.n-i,slice)));
    f.team.each(L(leaves.size()),[&](L lo,L hi,int){
        Raw<W> memory(local_array<W>(2*space+f.stats.largest));
        W* a=memory.get();W* b=a+space;W* scratch=b+space;
        for(L i=lo;i<hi;++i){
            Node& p=nodes[leaves[i]];
            f.pull(p.rank,p.len,a,scratch);
            f.pull(f.n-p.rank-p.len,p.len,b,scratch);
            p.value=paired<T>(a,b,p.len,f.middle);
        }
    });
    for(L i=L(nodes.size());i-->0;){
        auto& p=nodes[i];
        if(p.left>=0)p.value=nodes[p.left].value+nodes[p.right].value;
    }
    Moments total{};
    for(L i:roots)total=total+nodes[i].value;
    return total;
}

// The prefix amount removed is a function of ordered position, not of
// input order. The comparison is strict: a point at the lower endpoint of
// a removed gap still belongs to the preceding interval.
class Shifts {
    struct Segment{D lower,prefix;};
    static constexpr I block=4096;
    struct Page{D top,prior;L at,n;};
    vector<Page> pages;
    vector<Segment> next;
    D prior=0;
public:
    Spool data;
    L count=0;
    Shifts(int fd,L at,L cache):data(fd,at,cache){next.reserve(block);}
    void flush(){
        if(next.empty())return;
        const L m=L(next.size());
        L at=data.append(next.data(),m*sizeof(Segment));
        pages.push_back({next.back().lower,prior,at,m});
        prior=next.back().prefix;next.clear();
    }
    void record(D x,D shift){
        next.push_back({x,shift});++count;
        if(next.size()==size_t(block))flush();
    }
    struct Read {
        const Shifts& source;
        const Page* held=nullptr;
        Raw<Segment> memory;
        explicit Read(const Shifts& s):source(s){if(s.count)memory=local_array<Segment>(block);}
        D operator()(D x){
            const auto& v=source.pages;
            auto p=std::lower_bound(v.begin(),v.end(),x,[](const Page& b,D y){return b.top<y;});
            if(p==v.end())return source.prior;
            if(held!=&*p){source.data.load(memory.get(),p->n*sizeof(Segment),p->at);held=&*p;}
            auto a=memory.get();
            auto b=std::lower_bound(a,a+p->n,x,[](Segment z,D y){return z.lower<y;});
            return b==a?p->prior:(b-1)->prefix;
        }
    };
};

struct Axis {
    L size=0,distinct=0;
    D middle=0,tail=0,spread=0,offset=0,p05=0,p95=0,width=0;
    D scale=1,room=0,minimum=0,height=0;
    bool axial=false;
    std::unique_ptr<Shifts> shifts;
    D centered(D v)const noexcept{
        const D u=v-middle;
        return (tail<0?-u:u)-offset;
    }
    struct Read {
        const Axis& axis;Shifts::Read shift;
        explicit Read(const Axis& a):axis(a),shift(*a.shifts){}
        D operator()(D value){return normalized(axis.centered(value)/axis.scale);}
        D normalized(D u){
            if(axis.shifts->count)u-=shift(u);
            u-=axis.minimum;
            return axis.axial&&axis.height>0?u/axis.height:u;
        }
    };
    template<class T>void plan(const Measure<T>& m){
        size=m.n;distinct=m.distinct;middle=m.middle;
        const Moments moments=summarize(m);
        tail=moments.sum;spread=moments.squares;
        require(std::isfinite(tail)&&std::isfinite(spread)&&std::isfinite(middle),"coordinate moments out of range");
        D a=m.as_double(m.pages.front().first),b=m.as_double(m.pages.back().last);
        offset=tail<0?-(b-middle):a-middle;
        width=centered(tail<0?a:b);
        Raw<Key<T>> temp(local_array<Key<T>>(m.stats.largest));
        // The full-axis scale is computed on median-centered sorted
        // values *before* orientation and translation. It is distinct
        // from the later percentile on unique occupied sites.
        // Both ends are found alike, so that a mirrored axis has the same
        // extent to the last bit.
        auto quantile=[&](bool top){
            const D r=D(5*(size-1))/D(5+95);const L j=L(r),k=min<L>(2,size-j);const D z=r-D(j);
            Key<T> x[2];m.pull(top?size-j-k:j,k,x,temp.get());
            const D out=m.as_double(x[top?k-1:0])-middle,in=m.as_double(x[top?0:k-1])-middle;
            return out+z*(in-out);
        };
        p05=quantile(false);p95=quantile(true);
    }
    template<class T>void close(const Measure<T>& m,D factor,D limit,bool depth){
        require(std::isfinite(factor)&&factor>0&&std::isfinite(limit)&&limit>=0&&m.n==size,"invalid normalization");
        scale=factor;room=limit;axial=depth;
        shifts=std::make_unique<Shifts>(m.file,m.bank->next(),min<L>(m.room,1<<20));
        D x=0,shift=0,largest=0;bool first=true;
        m.visit(tail<0,[&](D u,L){
            D v=centered(u)/factor;
            require(std::isfinite(v)&&v>=x,"coordinate range");
            D span=v-x;
            if(!first&&limit>0&&span>limit){
                shift+=span-limit;shifts->record(x,shift);
            }
            const D here=shift?v-shift:v;
            if(first){minimum=largest=here;first=false;}
            else{minimum=min(minimum,here);largest=max(largest,here);}
            x=v;
        });
        shifts->flush();height=largest-minimum;
        require(std::isfinite(height),"closed coordinate range");
    }
};
} // namespace septum_stream
