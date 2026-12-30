#pragma once
#include "stream_window.hpp"
#include "stream_cache.hpp"

namespace septum_stream::split {
struct Storage {
    L labels=24LL<<20,work=24LL<<20,histogram=8LL<<20;
    L cells_and_postings=236LL<<20;
    L max_local=4LL<<20;
    bool literal=false;
};
struct Stats {
    L cut=0,row[2]{},place=0,peak=0,largest_mass=1;
    bool axis[2]{},paged[2]{},masses=false;
    L sites[2]{},rows[2]{},absent[2]{},secondary[2]{};
    int bytes[2]{};
    bool external_labels=false;
    bool exact[2]{},homogeneous[2]{true,true};
    L occupied[2]{},largest[2]{},before[2]{},links[2]{},stored[2]{};
    std::array<L,4> predicted{};
};

struct Gene {
    D total;
    I n[2],begin,end,cursor;
    B x[2],y[2][2],where[2];
    U mass[2];
};
struct Post {
    U square;
    void set(L j,U){square=U(j);}
    U weight()const noexcept{return 1;}
};
struct MassPost {
    U square,mass;
    void set(L j,U w){square=U(j);mass=w;}
    U weight()const noexcept{return mass;}
};
struct LongPost {
    L square;U mass;
    void set(L j,U w){square=j;mass=w;}
    U weight()const noexcept{return mass;}
};
struct Counts {
    I n[2],links[2];
    I end;
    Q weights;
    U mass[2];
    B where[2];
    static U combine(U a,U b)noexcept{return !a?b:!b||a==b?a:UINT32_MAX;}
};
struct Slice {
    L begin=0,end=0;
    L first[2]{},limit[2]{},low[2]{},high[2]{};
};


struct Decision {
    D near[2]{},own=0,all=0;
    bool present=false;
    void observe(D zero,D one,D total,D count,D self){
        near[0]+=count*zero;near[1]+=count*one;
        own+=count*count-self;all+=count*total-self;present=true;
    }
    B choose(D* held,D weight)const{
        if(!present)return 3;
        const B k=(all==0.||2.*own>all)?2:B(near[0]!=near[1]?near[1]<near[0]:held[1]<held[0]);
        held[0]+=(k==2?.5:k==0?1.:0.)*weight;
        held[1]+=(k==2?.5:k==1?1.:0.)*weight;
        return k;
    }
};

// Integer storage represents twice the two rail masses, one times the
// total. The extra factor is exact. An uncertifiable bound uses double
// and the same ordering of additions and half units as the CPU kernel.
template<class T>struct Site {
    T sum,z[2],o[2];
    static constexpr bool literal=std::is_same_v<T,D>;
    void count(U v){sum+=T(v);}
    void score(Decision& d,I axis,D c,D self)const{
        const D scale=literal?1.:.5;
        d.observe(D(z[axis])*scale,D(o[axis])*scale,D(sum),c,self);
    }
    void take(I axis,B k,D weight){
        const D amount=literal?weight:2.*weight;
        z[axis]+=T(amount*(k==2?.5:k==0?1.:0.));
        o[axis]+=T(amount*(k==2?.5:k==1?1.:0.));
    }
};

// At a square with just one molecule, its contribution to own, all and
// both neighbor sums is exactly zero. A gene can still be present only
// there; held mass and the in/out-of-domain decision must include it.
// At all other squares the two rails enter the choice by their difference.
// The difference receives +m, -m or zero on every earlier assignment.
struct Current {
    L own=0,all=0,delta=0;
    void add(L mass,L previous,L total,L flow)noexcept{
        own+=2*mass*previous;
        all+=mass*(total-mass);
        delta+=mass*flow;
    }
    B assign(bool present,D held[2],D mass)const{
        Decision vote;
        vote.present=present;vote.own=D(own);vote.all=D(all);vote.near[1]=D(delta);
        return vote.choose(held,mass);
    }
};
template<class T>struct Node {T total,x,y;};

struct Problem {
    const Field& f;
    Team& team;
    Arena& temp;
    const Storage budget;
    Stats stats;
    Paged<Gene> data;
    vector<Counts> by_worker;
    vector<I> often;
    bool parallel=false;
    explicit Problem(const Field& field,Team& t,Arena& scratch,Storage cap):f(field),team(t),temp(scratch),budget(cap),data(temp,f.genes,cap.labels){
        require(f.n>0&&f.genes>0,"missing split incidence");
        stats.external_labels=!data.direct;
        if(f.weight){stats.masses=true;stats.largest_mass=f.mass.quantize(f.mass.hi);}
    }
    struct Domain {
        L lo,width,divide,count;
        L local(L cell,L nx)const noexcept{return (cell/nx)*width+cell%nx-lo;}
    };
    Domain region(I half)const noexcept{
        L low=half?stats.cut:0,high=half?f.grid.nx:stats.cut,width=high-low;
        return Domain{low,width,stats.row[half]*width,width*f.grid.ny};
    }
    void cut(){
        const L nx=f.grid.nx,ny=f.grid.ny;
        Arena::Scope scope(temp);Paged<I> count(temp,nx,budget.histogram);
        vector<I> ptr(min(row_block,f.grid.cells)+1);
        for(L a=0;a<f.grid.cells;a+=row_block){
            const L n=min(row_block,f.grid.cells-a);f.cells.read(ptr.data(),a,n+1);
            L column=a%nx;
            for(L k=0;k<n;++k){
                I len=ptr[k+1]-ptr[k];stats.peak=max(stats.peak,L(len));
                count[column]+=len;if(++column==nx)column=0;
            }
        }
        L middle=0;
        for(L have=0;middle<nx&&2*have<f.n;++middle)have+=count[middle];
        stats.cut=nx>=2?std::clamp<L>(middle,1,nx-1):0;
        for(L k=0;k<stats.cut;++k)stats.rows[0]+=count[k];
        stats.rows[1]=f.n-stats.rows[0];
        for(I k=0;k<2;++k){
            const L lo=k?stats.cut:0,hi=k?nx:stats.cut,target=stats.rows[k];
            L row=0,have=0;CellCursor cursor(f);
            for(;row<ny&&2*have<target;++row){
                const L start=cursor.offset(row*nx+lo);have+=cursor.offset(row*nx+hi)-start;
            }
            stats.row[k]=ny>=2?std::clamp<L>(row,1,ny-1):0;
        }
    }
    template<class Fn>void input(L lo,L hi,Fn fn)const{
        Window w(f);CellCursor cursor(f);
        for(L a=lo;a<hi;a+=row_block){
            const L n=min(row_block,hi-a);w.load(a,n,Columns::genes|Columns::weights);
            for(L j=0;j<n;++j){
                L cell=cursor.at(a+j);I half=I(cell%f.grid.nx>=stats.cut);
                fn(w.gene(j),w.units(j),cell,half);
            }
        }
    }
    vector<Slice> partition;
    L largest_gene=0;
    template<class Fn>void workers(Fn fn){
        team.each(team.size(),[&](L,L,int k){fn(k,partition[k],by_worker.data()+k*f.genes);});
    }
    // Worker boundaries are decided in molecule order, moved to the
    // start of a square. Empty or skewed slices need no special split.
    void plan(){
        partition.resize(team.size());CellCursor cursor(f);
        for(I k=1;k<team.size();++k){
            L at=f.n*k/team.size();cursor.seek(at);
            partition[k].begin=partition[k-1].end=cursor.offset(cursor.cell);
        }
        partition.back().end=f.n;
    }
    template<class Fn>void visit(const Slice& range,Fn fn)const{
        Window w(f);CellCursor cursor(f);
        L next=range.begin;I side=0,sector=0;bool active=false;
        for(L at=range.begin;at<range.end;at+=row_block){
            L n=min(row_block,range.end-at);w.load(at,n,Columns::genes|Columns::weights);
            for(L j=0;j<n;++j){
                L i=at+j;bool first=i==next;
                if(first){
                    L cell=cursor.at(i);next=cursor.next;active=next>i+1;
                    side=I(cell%f.grid.nx>=stats.cut);
                    sector=I(cell/f.grid.nx>=stats.row[side]);
                }
                fn(w.gene(j),w.units(j),side,sector,first,active);
            }
        }
        require(next==range.end,"split spatial square");
    }
    void collect(){
        plan();
        workers([&](int,Slice& range,Counts* part){
            L sum=0;
            visit(range,[&](I g,U m,I h,I y,bool first,bool active){
                auto& u=part[g];++u.n[h];u.weights+=m;u.where[h]|=B(1u<<y);
                if(active){
                    if(first){sum=0;++range.limit[h];range.low[h]+=!y;}
                    sum+=m;range.high[h]=max(range.high[h],sum);
                    ++u.links[h];u.mass[h]=Counts::combine(u.mass[h],m);
                }
            });
        });
        for(auto& a:partition)for(int h=0;h<2;++h){
            a.first[h]=stats.occupied[h];stats.occupied[h]+=a.limit[h];
            stats.before[h]+=a.low[h];stats.largest[h]=max(stats.largest[h],a.high[h]);
        }
        for(L g=0;g<f.genes;++g){
            auto& x=data[g];
            for(I k=0;k<team.size();++k){
                auto& c=by_worker[k*f.genes+g];x.total+=D(c.weights);
                for(I h=0;h<2;++h){
                    x.n[h]+=c.n[h];x.where[h]|=c.where[h];stats.links[h]+=c.links[h];
                    x.mass[h]=Counts::combine(x.mass[h],c.mass[h]);
                    if(x.mass[h]==UINT32_MAX)stats.homogeneous[h]=false;
                }
            }
            largest_gene=max(largest_gene,L(x.total));
        }
    }
    void inventory(){
        const L n=f.genes;
        parallel=data.direct&&n*team.size()<=budget.work/L(sizeof(Counts))&&f.n*stats.largest_mass<=(1LL<<53);
        if(parallel){
            by_worker.resize(size_t(n*team.size()));
            collect();
        }else input(0,f.n,[&](I g,U m,L,I h){auto& x=data[g];++x.n[h];x.total+=D(m);});
        for(L g=0;g<n;++g){
            auto& x=data[g];
            for(I h=0;h<2;++h){
                x.x[h]=3;x.y[h][0]=x.y[h][1]=2;
                if(!x.n[h])++stats.absent[h];
                if(x.n[h]&&!x.n[1-h]){stats.axis[h]=true;stats.secondary[h]+=x.n[h];}
            }
        }
        if(n*L(sizeof(I))<=budget.histogram){often.resize(n);f.often.read(often.data(),0,n);}
    }
    template<class Entry>void posts(I h,Domain d,Paged<Entry>& points){
        L at=0;
        for(L g=0;g<f.genes;++g){
            auto& x=data[g];x.begin=x.cursor=I(at);at+=x.n[h];x.end=I(at);
            if(parallel){
                I p=x.begin;
                for(I k=0;k<team.size();++k){auto& v=by_worker[k*f.genes+g].n[h];I n=v;v=p;p+=n;}
                require(p==x.end,"bad incidence prefix");
            }
        }
        require(at==stats.rows[h],"bad half size");
        if(parallel&&points.direct){
            auto* entries=points.data();
            workers([&](int,Slice& range,Counts* local){
                input(range.begin,range.end,[&](I g,U m,L cell,I which){
                    if(which==h)entries[local[g].n[h]++].set(d.local(cell,f.grid.nx),m);
                });
            });
        }else{
            input(0,f.n,[&](I g,U m,L cell,I which){
                if(which==h){I p=data[g].cursor++;points[p].set(d.local(cell,f.grid.nx),m);}
            });
        }
    }

    template<class Cell,class Entry>void decide(I h,Domain region,Paged<Cell>& sites,Paged<Entry>& points){
        const bool train_y=stats.axis[h];
        // The total is accumulated in gene-number order, not in priority
        // order. They need not agree on a second weighting pass.
        for(L i=0;i<points.n;++i){const Entry e=points[i];sites[e.square].count(e.weight());}
        D held[3][2]{};
        vector<I> priority(min(f.genes,row_block));
        for(L j=0;j<f.genes;++j){
            if(often.empty()&&j%row_block==0)f.often.read(priority.data(),j,min(row_block,f.genes-j));
            const I g=often.empty()?priority[j%row_block]:often[j];
            auto& gene=data[g];
            if(!gene.n[h])continue;
            Decision balance[3];
            auto group=[&](auto apply){
                for(I i=gene.begin;i<gene.end;){
                    const L square=points[i].square;
                    I k=i;D c=0.,self=0.;
                    while(k<gene.end){
                        const Entry next=points[k];if(L(next.square)!=square)break;
                        D m=D(next.weight());c+=m;self+=m*m;++k;
                    }
                    apply(sites[square],1+I(square>=region.divide),c,self);i=k;
                }
            };
            group([&](Cell& site,I y,D c,D self){
                site.score(balance[0],0,c,self);
                if(train_y)site.score(balance[y],1,c,self);
            });
            B x=gene.x[h]=balance[0].choose(held[0],gene.total);
            if(train_y)for(I q=0;q<2;++q)gene.y[h][q]=balance[1+q].choose(held[1+q],gene.total);
            group([&](Cell& site,I y,D c,D){
                site.take(0,x,c);if(train_y)site.take(1,gene.y[h][y-1],c);
            });
        }
    }
    template<class C,class P>void train(I h,Domain d){
        using Cell=Site<C>;
        const L cap=budget.cells_and_postings;
        const L for_cells=min(d.count*L(sizeof(Cell)),max(cap/2,cap-stats.rows[h]*L(sizeof(P))));
        Paged<Cell> sites(temp,d.count,for_cells);
        Paged<P> points(temp,stats.rows[h],cap-for_cells);
        stats.bytes[h]=sizeof(C);stats.paged[h]=!sites.direct||!points.direct;
        posts(h,d,points);decide(h,d,sites,points);
    }
    // The spatial rank of a collision increases in both training domains,
    // so the y membership is one boundary even after omitting singletons.
    // Tentative prefixes are in worker order and are disjoint on disk.
    void offsets(I h){
        L at=0;
        for(I g=0;g<f.genes;++g){
            auto& x=data[g];x.begin=I(at);
            for(I k=0;k<team.size();++k){
                auto& p=by_worker[k*f.genes+g];
                const I n=p.links[h];p.links[h]=I(at);at+=n;p.end=I(at);
            }
            x.end=I(at);
        }
        require(at==stats.links[h],"incidence length changed");
    }
    template<class T,class P>void record(I h,Paged<Node<T>>& work,Array<P>& event,L depth){
        offsets(h);
        auto scan=[&](int,Slice& range,Counts* part){
            Raw<P> bank;
            vector<I> fill;
            if(depth){bank=local_array<P>(f.genes*depth);fill.resize(f.genes);}
            auto send=[&](I g){
                I& at=part[g].links[h];
                if(fill[g])event.store(at,bank.get()+depth*g,fill[g]);
                at+=fill[g];fill[g]=0;
            };
            L id=range.first[h]-1;
            visit(range,[&](I g,U m,I half,I,bool first,bool active){
                if(!active||h!=half)return;
                id+=first;
                auto& total=work[id].total;total=T(L(total)+m);
                I& at=part[g].links[h];
                if(!depth||at<event.keep)event.head[at++].set(id,m);
                else{
                    bank[depth*g+fill[g]++].set(id,m);
                    if(fill[g]==depth)send(g);
                }
            });
            require(id+1==range.first[h]+range.limit[h],"missing collision");
            for(I g=0;g<f.genes;++g){
                if(depth)send(g);
                require(part[g].links[h]==part[g].end,"incomplete incidence");
            }
        };
        if(work.direct)workers(scan);
        else for(I k=0;k<team.size();++k)scan(k,partition[k],by_worker.data()+k*f.genes);
    }
    template<class T,class P>void act(I h,Paged<Node<T>>& work,const Array<P>& event){
        const bool axis=stats.axis[h];
        D held[3][2]{};
        vector<I> priority(min(f.genes,row_block));
        const L samples=min(event.n,row_block);
        auto page=local_array<P>(samples);
        for(L j=0;j<f.genes;++j){
            if(often.empty()&&j%row_block==0)f.often.read(priority.data(),j,min(row_block,f.genes-j));
            const I g=often.empty()?priority[j%row_block]:often[j];
            auto& x=data[g];if(!x.n[h])continue;
            Current vote[3];
            const L lo=x.begin,len=x.end-lo;
            const P* addr=nullptr;
            if(len&&x.end<=event.keep)addr=event.head.get()+lo;
            else if(len&&len<=samples){event.load(lo,page.get(),len);addr=page.get();}
            auto loop=[&](auto use){
                auto block=[&](const P* ptr,L n){
                    for(L k=0;k<n;++k){
                        const L id=ptr[k].square;
                        L m=x.mass[h];
                        if constexpr(std::is_same_v<P,MassPost>)m=ptr[k].mass;
                        use(work[id],id,m,I(id>=stats.before[h]));
                    }
                };
                if(addr)block(addr,len);
                else for(L k=0;k<len;k+=samples){
                    L n=min(samples,len-k);event.load(lo+k,page.get(),n);block(page.get(),n);
                }
            };
            L previous=-1,c=0;
            loop([&](const Node<T>& p,L id,L m,I y){
                if(id!=previous){previous=id;c=0;}
                vote[0].add(m,c,p.total,p.x);
                if(axis)vote[1+y].add(m,c,p.total,p.y);
                c+=m;
            });
            const B b=x.x[h]=vote[0].assign(true,held[0],x.total);
            if(axis)for(I q=0;q<2;++q)x.y[h][q]=vote[1+q].assign(x.where[h]&(1<<q),held[1+q],x.total);
            auto flow=[](B code,L m){return code==1?m:code==0?-m:0;};
            loop([&](Node<T>& p,L,L m,I y){
                p.x=T(L(p.x)+flow(b,m));
                if(axis)p.y=T(L(p.y)+flow(x.y[h][y],m));
            });
        }
    }
    template<class T,class P>void current(I h){
        using Cell=Node<T>;
        const L cap=budget.cells_and_postings;
        const L cells=min(cap,stats.occupied[h]*L(sizeof(Cell)));
        const L avail=cap-cells,events=stats.links[h]*L(sizeof(P));
        const L bins=f.genes*team.size();
        const L block=events<=avail?0:max<L>(1,min(row_block,avail/2/L(sizeof(P))/bins));
        const L keep=max<L>(0,avail-block*bins*L(sizeof(P)));
        Paged<Cell> work(temp,stats.occupied[h],cells);
        Array<P> points(temp,stats.links[h],keep);
        stats.bytes[h]=sizeof(T);stats.paged[h]=!work.direct||points.keep!=points.n;
        stats.stored[h]=points.keep;
        record(h,work,points,block);act(h,work,points);
    }
    // Every product on one rail is a half-integer. Prefixes of each
    // positive sum, and its input products, are all exactly representable
    // if twice the total possible magnitude is <= 2^53. Otherwise retain
    // both rails and the original order of binary64 operations.
    bool certified(I h){
        return parallel&&!budget.literal&&largest_gene&&stats.largest[h]<=(1LL<<52)/largest_gene;
    }
    void current(I h){
        stats.exact[h]=true;
        auto run=[&]<class T>(){
            if(stats.homogeneous[h])current<T,Post>(h);else current<T,MassPost>(h);
        };
        const L m=stats.largest[h];
        if(m<=INT8_MAX)run.template operator()<int8_t>();
        else if(m<=INT16_MAX)run.template operator()<int16_t>();
        else if(m<=INT32_MAX)run.template operator()<I>();
        else run.template operator()<L>();
    }
    void train(I h){
        Domain d=region(h);stats.sites[h]=d.count;
        if(!stats.rows[h])return;
        Arena::Scope scope(temp);
        if(certified(h)){current(h);return;}
        auto pass=[&]<class C>(){
            if(d.count-1>UINT32_MAX)train<C,LongPost>(h,d);
            else if(f.weight)train<C,MassPost>(h,d);
            else train<C,Post>(h,d);
        };
        L bound=2*stats.peak*stats.largest_mass;
        if(budget.literal||bound>(1LL<<53))pass.template operator()<D>();
        else if(bound<=UINT8_MAX)pass.template operator()<B>();
        else if(bound<=UINT16_MAX)pass.template operator()<H>();
        else if(bound<=UINT32_MAX)pass.template operator()<U>();
        else pass.template operator()<Q>();
    }
    static B select(const Gene& gene,I h,I lower){
        B opposite=gene.x[1-h];return opposite==3?gene.y[h][1-lower]:opposite;
    }
    void reconcile(){
        for(L j=0;j<f.genes;++j){
            auto& g=data[j];
            if(g.x[0]<3&&g.x[1]<3&&(g.x[0]==2||g.x[1]==2))g.x[0]=g.x[1]=2;
            for(I k=0;k<2;++k)if(g.y[k][0]>=2||g.y[k][1]>=2)g.y[k][0]=g.y[k][1]=2;
        }
    }
    B choice(I gene,L cell){
        const I h=I(cell%f.grid.nx>=stats.cut);
        return select(data[gene],h,I(cell/f.grid.nx>=stats.row[h]));
    }

    struct Position {
        L cell,index;F x,y;
        bool before(const Position& p)const noexcept{return y!=p.y?y<p.y:(x!=p.x?x<p.x:index<p.index);}
    };
    struct Local {
        Problem& problem;
        const Grid& grid;
        ReadCache starts,coords,labels;
        Local(Problem& p,L slots):problem(p),grid(p.f.grid),starts(p.f.cells,slots,4096),coords(p.f.coords,slots,4096),labels(p.f.gene,slots,4096){}
        Position point(L cell,L index){
            auto [x,y]=grid.decode(cell,coords[index]);return Position{cell,index,x,y};
        }
        Position nearest(I gene,Position q){
            const L nx=grid.nx,ny=grid.ny,a=q.cell%nx,b=q.cell/nx;
            D best=std::numeric_limits<D>::infinity();Position pick=q;
            auto look=[&](L v,L u){
                if(v<0||v>=ny||u<0||u>=nx)return;
                L cell=v*nx+u;
                const L lo=starts[cell],hi=starts[cell+1];
                for(L j=lo;j<hi;++j){
                    if(j==q.index)continue;
                    auto z=point(cell,j);
                    D dx=D(z.x)-q.x,dy=D(z.y)-q.y,distance=dx*dx+dy*dy;
                    if(distance<best){best=distance;pick=q;}
                    if(distance==best&&I(labels[j])==gene&&(pick.index==q.index||z.before(pick)))pick=z;
                }
            };
            for(L r=0;r<=max(nx,ny);++r){
                const D reach=D(r-1)*grid.side;
                if(r&&reach*reach>best)break;
                for(L y=max<L>(0,b-r);y<=min(ny-1,b+r);++y){
                    if(y==b-r||y==b+r){for(L x=max<L>(0,a-r);x<=min(nx-1,a+r);++x)look(y,x);}
                    else{look(y,a-r);look(y,a+r);}
                }
            }
            return pick;
        }
        B terminal(I gene,Position a){
            Position b=nearest(gene,a);
            while(a.index!=b.index){
                B fixed=problem.choice(gene,b.cell);
                if(fixed<2)return fixed;
                Position c=nearest(gene,b);
                if(c.index==a.index){if(b.before(a))a=b;break;}
                a=b;b=c;
            }
            D size=4.*problem.f.gap;
            return B((L(a.x/size)+L(a.y/size))&1);
        }
    };
    void render(Column& dst,Column* initial){
        vector<std::array<L,4>> count(team.size());
        auto worker=[&](L a,L b,int k){
            const L cap=min(row_block,b-a);CellCursor cursor(f);Window w(f);
            vector<B> out(cap),before(initial?cap:0);std::unique_ptr<Local> search;
            for(L at=a;at<b;at+=cap){
                const L n=min(cap,b-at);w.load(at,n,Columns::genes);
                for(L i=0;i<n;++i){
                    const L cell=cursor.at(at+i);const I g=w.gene(i);const B h=choice(g,cell);
                    ++count[k][h];if(initial)before[i]=h;
                    if(h<2)out[i]=h;
                    else{
                        require(h==2,"untrained side");
                        if(!search)search=std::make_unique<Local>(*this,max<L>(1,budget.max_local/(3*4096)));
                        out[i]=search->terminal(g,search->point(cell,at+i));
                    }
                }
                dst.write(out.data(),at,n);
                if(initial)initial->write(before.data(),at,n);
            }
        };
        if(data.direct)team.each(f.n,worker);else worker(0,f.n,0);
        for(auto p:count)for(int i=0;i<4;++i)stats.predicted[i]+=p[i];
        stats.place=stats.predicted[2];
    }
    void solve(Column& dst,Column* initial=nullptr){
        cut();inventory();train(0);train(1);reconcile();render(dst,initial);
    }
};
inline Stats run(Field& f,Arena& out,Arena& scratch,Team& t,Storage cap={},Column* initial=nullptr){
    if(!f.half)f.half.create(out,f.n,1);
    if(initial)initial->create(out,f.n,1);
    Arena::Scope scope(scratch);Problem p(f,t,scratch,cap);p.solve(f.half,initial);return p.stats;
}
} // namespace septum_stream::split
