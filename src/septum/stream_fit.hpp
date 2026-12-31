#pragma once
#include "stream_moments.hpp"
#include "stream_shuttle.hpp"

namespace septum_stream::signal {
struct Group {
    U begin,count;
    L mass;
    D flat,median;
};
struct Count {
    U begin,n;
    L units;
    Z area;
};
// Each row contributes one marker. Its mass can affect both products of
// the matrix but never the number of observations in a median.
struct Marker {U gene,amount;};
template<class T>T token(U gene,U mass){
    if constexpr(std::is_same_v<T,Marker>)return {gene,mass};
    else{require(U(T(gene))==gene&&mass==1,"truncated marker");return T(gene);}
}
template<class T>Marker decode(T t){
    if constexpr(std::is_same_v<T,Marker>)return t;
    else return {U(t),1};
}
inline D median(Paged<F>& data,L from,L n,vector<F>& temp,Arena& disk,Stats& stats){
    if(!n)return 0.;
    if(n<=L(temp.size())){
        for(L j=0;j<n;++j)temp[j]=data[from+j];
        F* lo=temp.data(),*mid=lo+n/2;std::nth_element(lo,mid,lo+n);
        return n%2?D(*mid):.5*(D(*mid)+D(*std::max_element(lo,mid)));
    }
    ++stats.median_spill;Arena::Scope help(disk);
    Runs<F> sorted(disk,n,L(temp.size())*4);
    for(L j=0;j<n;++j)sorted.add(data[from+j]);
    sorted.finish();L i=0;D a=0.,b=0.;
    sorted.visit([&](F v){if(i==(n-1)/2)a=v;if(i==n/2)b=v;++i;});
    return .5*(a+b);
}

template<class T>struct Incidence {
    Facts& pop;
    Array<Group> rows;
    Array<T> markers;
    const Array<L>& count;
    explicit Incidence(Facts& p,Arena& disk,const Budget& b):pop(p),rows(disk,p.keys,b.state*2/3),
        markers(disk,p.shared,b.incidence),count(p.count){}
    // Only the joint degree is needed. Place the first rail from the
    // left and the second rail from the right. Products below are exact
    // integers; the only other row operation is an order statistic.
    void make(const Bank& program,Arena& scratch,const Budget& b,Stats& stats){
        const D own=program.shape.law.own();
        Arena::Scope phase(scratch);
        Paged<Count> counts(scratch,pop.keys,b.counts);
        Paged<F> values(scratch,pop.shared,b.values);
        stats.paged+=!counts.direct+!values.direct;
        pop.address([&](L base,L start,U n){
            counts[base].begin=U(start);counts[base+1].begin=U(start+n);
        });
        L read=0,maximum=0;
        {
            Arena::Scope work(scratch);
            Paged<T> spill(scratch,pop.shared-markers.keep,b.counts/2);
            stats.paged+=!spill.direct;
            Look<U> address(pop.roster);Block<Crossing> part(b.query);
            for(L i=0;i<program.shape.jobs;++i){
                const auto page=program.read(i);
                part.walk(program,page.cross,[&](const Crossing* events,L n){
                    for(L j=0;j<n;++j){
                        const Crossing& q=events[j];const U base=address.read(q.key>>1);
                        require(base<pop.keys,"shared event of closed group");
                        const U rail=q.key&1;auto& g=counts[base+rail];
                        const U at=rail?--g.begin:g.begin++;
                        require(at<pop.shared,"event outside incidence row");
                        ++g.n;maximum=max(maximum,L(g.n));g.units+=q.mass;
                        g.area+=Z(q.mass)*fixed(1./(q.near+own),pop.one);
                        values[at]=q.near;T token_id=token<T>(q.gene,q.mass);
                        if(at<markers.keep)markers.head[at]=token_id;else spill[at-markers.keep]=token_id;
                    }
                    read+=n;
                });
            }
            require(read==pop.shared,"lost cross-page events");
            if(spill.n){
                vector<T> batch(min(row_block,spill.n));
                for(L j=0;j<spill.n;j+=row_block){L n=min(row_block,spill.n-j);
                    for(L k=0;k<n;++k)batch[k]=spill[j+k];
                    markers.store(j+markers.keep,batch.data(),n);
                }
            }
        }
        vector<Group> batch(min(pop.keys,row_block));L base=0;
        vector<F> shelf(max<L>(1,min(maximum,b.ordering/4)));
        for(L i=0;i<pop.keys;i+=row_block){
            L n=min(pop.keys-i,row_block);
            for(L j=0;j<n;++j){
                Count c=counts[i+j];
                require(c.begin==base+(((i+j)&1)?0:c.n),"incomplete paired rail");
                D flat=c.area>0?D(c.units)*pop.one/D(c.area):0.;
                batch[j]={U(base),c.n,c.units,flat,median(values,base,c.n,shelf,scratch,stats)};base+=c.n;
            }
            rows.store(i,batch.data(),n);
        }
        require(base==pop.shared,"incomplete key transpose");
        stats.incidence=pop.shared*L(sizeof(T))+pop.keys*L(sizeof(Group)+sizeof(D)+sizeof(Z))+
                        pop.roster.n*L(sizeof(U))+count.n*L(sizeof(L))+program.shape.jobs*L(sizeof(Page));
    }
};
struct Gene {
    D lean,old,noise,step;
    L pull;
};
struct Fit {
    Column lean;
    L rounds=0;
    D r1=0.,r0=0.,nu=.5,size=0.;
    Stats stats;
};
struct Partial {
    Paged<Z> cost;
    Z a=0,b=0,c=0;
    L probed=0;
    Partial(Arena& temp,const Facts& f,const Budget& b,int count):
        cost(temp,2*f.genes,b.cost/count){}
    void clear(){a=b=0;}
};
struct Compare {
    std::unique_ptr<ReadCache> raw,phase;
    L n=0,frame=0;
    Compare(const Column& oracle,L rows,L step):n(rows),frame(step){
        if(oracle){
            require(oracle.bytes==4&&n>0&&n<=oracle.n/(frame+1),"phase verification length");
            if(frame==1)raw=std::make_unique<ReadCache>(oracle,128,4096);
            phase=std::make_unique<ReadCache>(oracle,128,4096);
        }
    }
    template<class T>void test(const T& e,F s){
        require(phase&&e.row>=0&&e.row<n,"missing phase reference");
        if(raw)require(load_word<U>(raw->get(e.row))==std::bit_cast<U>(e.near),"near reference mismatch");
        require(load_word<U>(phase->get(frame*n+e.row))==std::bit_cast<U>(s),"phase reference mismatch");
    }
};

struct Solve {
    const Facts& p;
    const Law& law;
    const Bank& table;
    Fit& model;
    Team& team;
    const Budget& b;
    Array<Gene> genes;
    Array<D> means;
    Reductions sums;
    vector<std::unique_ptr<Partial>> part;
    Solve(const Facts& pop,const Bank& prog,Arena& scratch,Fit& fit,Team& t,const Budget& cap):
        p(pop),law(prog.shape.law),table(prog),model(fit),team(t),b(cap),genes(scratch,p.genes,b.genes*2/3),
        means(scratch,p.keys,b.state/3),sums(scratch,p.keys,b.each,t.size()){
        model.stats.paged+=sums.data.keep<p.keys;
        for(int i=0;i<t.size();++i){
            part.push_back(std::make_unique<Partial>(scratch,p,b,t.size()));
            model.stats.paged+=!part.back()->cost.direct;
        }
    }
    template<class T>void multiply(const Incidence<T>& matrix){
        team.each(p.keys,[&](L lo,L hi,int){
            Array<Group>::Reader row(matrix.rows);typename Array<T>::Reader labels(matrix.markers);
            Look<Gene> score(genes);vector<D> batch(min(hi-lo,row_block));
            while(lo<hi){
                const L n=min(hi-lo,row_block);
                for(L j=0;j<n;++j){
                    Group g=row[lo+j];Z sum=0;
                    for(L i=g.begin;i<L(g.begin)+g.count;++i){
                        Marker t=decode(labels[i]);sum+=Z(t.amount)*score.read(t.gene).pull;
                    }
                    batch[j]=g.mass>0?D(sum)/(D(g.mass)*p.one):0.;
                }
                means.store(lo,batch.data(),n);lo+=n;
            }
        });
    }
    template<class T>void transpose(const Incidence<T>& matrix){
        team.each(sums.segments,[&](L lo,L hi,int k){
            Array<Group>::Reader row(matrix.rows);typename Array<T>::Reader labels(matrix.markers);
            auto& cost=part[k]->cost;Z buffer[Reductions::span];
            for(L page=lo;page<hi;++page){
                const L n=sums.extent(page);sums.read(page,buffer);
                for(L j=0;j<n;++j){
                    const Group g=row[page*Reductions::span+j];
                    L even=g.mass>0?fixed(D(buffer[j])/(D(g.mass)*p.one),p.one):0;
                    for(L x=g.begin;x<L(g.begin)+g.count;++x){
                        Marker t=decode(labels[x]);cost[2*L(t.gene)+1]+=Z(t.amount)*even;
                    }
                }
            }
        });
    }
    template<class Amount,class Proof,class Acc>void observe(const Array<Group>& groups,L n,const Column& reference,bool initial){
        const D odds=std::log(model.nu/(1.-model.nu)),step=model.r1-model.r0,rise=std::exp(model.r1)-std::exp(model.r0);
        const D unit=1./(D(beam::unit*beam::unit)*p.one*p.grain),own=law.own();
        sums.reset();std::atomic<L> next{0};
        team.each(team.size(),[&](L,L,int k){
            auto& dst=*part[k];dst.clear();Reductions::Add deposit(sums);
            Compare proof(reference,n,initial?1:model.rounds+2);
            Look<Gene> gain(genes);Look<D> pull(means);Look<Group> row(groups);Look<U> address(p.roster);
            Replay<Amount,Proof> film(p,b);Image<Acc> image(table.shape);
            auto load=[&](I g){return gain.read(g).pull;};
            auto apply=[&](Span group,const Stripe& info,const Point* data){
                const bool closed=group.id==local;
                const U id=closed?0:address.read(group.id);
                require(closed||id<p.keys,"missing shared summit");
                const Point* const mid=data+group.first;
                const Point* const ends[3]={data,mid,mid+group.last};
                for(I rail=0;rail<2;++rail){
                    const Point *start=ends[rail],*end=ends[rail+1];
                    if(start==end)continue;
                    const U key=id+U(rail);
                    D mean=0.;Rail r;
                    if(closed){
                        r=info.row[rail];
                        // The other rail's pull uses the current frozen
                        // genes, not estimates already changed this round.
                        if(!initial){
                            const I other=rail^1;const L mass=info.row[other].mass;
                            Z sum=0;
                            for(auto q=ends[other];q<ends[other+1];++q)sum+=Z(q->mass)*load(q->gene);
                            if(mass)mean=D(sum)/(D(mass)*p.one);
                        }
                    }else{
                        const Group g=row.read(key);r={g.mass,g.flat,g.median};
                        if(!initial)mean=pull.read(key^1);
                    }
                    Z total=0;
                    for(auto at=start;at<end;++at){
                        const Point& q=*at;const Z mass=q.mass;F s;
                        if(initial){D u=r.median;s=q.near>u?1.f:(q.near<u?0.f:.5f);}
                        else{
                            const D v=image.sample(q.site,q.u,q.v,unit);
                            const D u=v-q.near*mean+q.near*step-r.flat*rise;
                            s=F(1./(1.+std::exp(-(odds+law.window*u))));
                        }
                        if constexpr(std::is_same_v<Proof,Row>){proof.test(q,s);++dst.probed;}
                        const Z inside=mass*fixed(s,p.one);const D fraction=r.flat/(q.near+own);
                        total+=inside;dst.cost[2*L(q.gene)]+=inside;
                        dst.b+=mass*fixed(s*fraction,p.one);
                        if(initial)dst.c+=mass*fixed(fraction,p.one);
                    }
                    dst.a+=total;
                    if(closed){
                        L even=r.mass>0?fixed(D(total)/(D(r.mass)*p.one),p.one):0;
                        for(auto q=start;q<end;++q)dst.cost[2*L(q->gene)+1]+=Z(q->mass)*even;
                    }else deposit.put(key,total);
                }
            };
            for(L id;(id=next.fetch_add(1,std::memory_order_relaxed))<table.shape.jobs;){
                auto pg=table.read(id);
                if(!pg.n)continue;
                Frame area(table.shape,id);film.update(table,area,pg,image,load,initial,apply);
            }
            deposit.close();
        });
    }

    // Floating scalar reductions must visit all genes in their original
    // increasing-number order. Reordering is allowed only for exact sums.
    bool scores(const Array<L>& count,bool initial){
        const D all=max(D(p.all),1.),u=1./(p.one*p.grain),few=.5;
        D middle=0.;Z ia=0,ib=0,ic=0;
        for(const auto& d:part){ia+=d->a;ib+=d->b;ic+=d->c;}
        vector<Gene> batch(min(p.genes,row_block));
        Array<L>::Reader weight(count);
        for(L j=0;j<p.genes;j+=row_block){
            L n=min(row_block,p.genes-j);if(!initial)genes.load(j,batch.data(),n);
            for(L i=0;i<n;++i){
                Z inside=0,even=0;L g=i+j;
                for(auto& d:part){
                    Z& x=d->cost[2*g];inside+=x;x=0;
                    Z& y=d->cost[2*g+1];even+=y;y=0;
                }
                auto& v=batch[i];v.old=initial?0.:v.lean;v.pull=0;if(initial)v.step=0.;
                const D c=D(weight[g])/p.grain,a=D(inside)*u,e=D(even)*u;
                v.lean=std::log((a+few)/(e+few))-std::log((c-a+few)/(c-e+few));
                v.noise=1./max(a,few)+1./max(c-a,few);
                middle+=D(weight[g])/all*v.lean;
            }
            genes.store(j,batch.data(),n);
        }
        D moved=0.,onward=0.,size=0.;L max_pull=0;
        for(L j=0;j<p.genes;j+=row_block){
            L n=min(row_block,p.genes-j);genes.load(j,batch.data(),n);
            for(L i=0;i<n;++i){
                auto& v=batch[i];v.lean=std::nearbyint((v.lean-middle)*1048576.)/1048576.;
                const D c=D(weight[i+j])/all;
                if(!initial){
                    const D d=v.lean-v.old;moved+=c*d*d;onward+=c*d*v.step;v.step=d;
                    size+=c*(v.lean*v.lean+v.noise);
                }
            }
            genes.store(j,batch.data(),n);
        }
        const bool settled=!initial&&moved<=law.tight*law.tight*size;
        // Each half learns from the other, so the weights may swing for
        // ever. Where they turn back they go half the way.
        const bool back=!settled&&model.rounds+1<law.most&&onward<0.;
        for(L j=0;j<p.genes;j+=row_block){
            L n=min(row_block,p.genes-j);genes.load(j,batch.data(),n);
            for(L i=0;i<n;++i){
                auto& v=batch[i];if(back)v.lean=std::nearbyint((v.old+.5*v.step)*1048576.)/1048576.;
                v.pull=fixed(v.lean,p.one);max_pull=max(max_pull,std::abs(v.pull));
            }
            genes.store(j,batch.data(),n);
        }
        const D tiny=1./p.one,a=D(ia)/p.one,x=D(ib)/p.one,c=D(ic)/p.one;
        model.r1=std::log(max(a,tiny)/max(x,tiny));
        model.r0=std::log(max(D(p.all)-a,tiny)/max(c-x,tiny));
        model.nu=min(max(x/max(c,tiny),tiny),1.-tiny);
        // Point count times absolute maximum single contribution also
        // bounds every intermediate signed sum and any possible ordering.
        model.stats.exact_wide=Z(max_pull)*p.largest*table.largest*beam::unit*beam::unit>INT64_MAX;
        return settled;
    }
    void finish(const Array<L>& count,Arena& destination){
        D spread=0.,gain=0.,size=0.;L met=0;
        const D all=max(D(p.all),1.);
        Array<L>::Reader weight(count);Array<Gene>::Reader state(genes);
        for(L g=0;g<p.genes;++g){
            const auto& v=state[g];spread+=D(weight[g])/all*(v.lean*v.lean-v.noise);
        }
        if(spread>0.)for(L g=0;g<p.genes;++g){
            if(weight[g]<=0)continue;
            const auto& v=state[g];const D f=spread/v.noise;
            gain+=.5*(v.lean*v.lean/v.noise*f/(1.+f)-std::log1p(f));++met;
        }
        if(gain<=.5*std::log(D(max<L>(met,1))))spread=0.;
        model.lean.create(destination,p.genes,8);Column::Buffer<D> output(model.lean);
        for(L g=0;g<p.genes;++g){
            const auto& v=state[g];
            D lean=spread>0.?std::nearbyint(v.lean*spread/(spread+v.noise)*1048576.)/1048576.:0.;
            size+=D(weight[g])/all*lean*lean;output.append(lean);
        }
        output.finish(p.genes);model.size=std::sqrt(size);
        for(auto& d:part)model.stats.probed+=d->probed;
    }
    template<class Amount,class Proof,class T>void fit(const Incidence<T>& matrix,Arena& destination,L n,const Column& reference){
        auto now=[](){return ascent::Watch::Clock::now();};
        auto span=[](auto x,auto y){return std::chrono::duration<D>(y-x).count();};
        for(bool seed=true;;seed=false){
            auto s0=now();if(!seed)multiply(matrix);auto s1=now();
            if(!model.stats.exact_wide)observe<Amount,Proof,L>(matrix.rows,n,reference,seed);
            else observe<Amount,Proof,Z>(matrix.rows,n,reference,seed);
            auto s2=now();transpose(matrix);auto s3=now();bool settled=scores(matrix.count,seed);auto s4=now();
            model.stats.times.push_back({span(s0,s1),span(s1,s2),span(s2,s3),span(s3,s4)});
            if(!seed){++model.rounds;if(settled||model.rounds>=law.most)break;}
        }
        for(L i=0;i<sums.workers;++i){
            model.stats.merges+=sums.owners[i].merged;
            model.stats.again+=sums.owners[i].collisions;
        }
        finish(matrix.count,destination);
    }
};

template<class T,class Amount,class Proof>void train(const Field& f,Facts& p,const Bank& bank,
                                                   Arena& store,Arena& scratch,Team& t,const Budget& b,Fit& fit,const Column& oracle){
    Incidence<T> matrix(p,scratch,b);
    matrix.make(bank,scratch,b,fit.stats);fit.stats.watch.measure();
    Solve solver(p,bank,scratch,fit,t,b);solver.template fit<Amount,Proof>(matrix,store,f.n,oracle);
    fit.stats.watch.measure();
}
template<class Proof>Fit execute(const Field& f,const Column& hill,L peaks,const Law& law,Arena& store,Arena& temp,
                                 Team& t,const Budget& b,const Column& oracle){
    Fit model;Stats& v=model.stats;
    Arena::Scope use(temp);Facts p(f,hill,peaks,temp,b);
    Bank program(law,f.grid,temp,b);v.watch.measure();
    if(f.weight)compile<Weighted,Proof,Z>(f,hill,p,program,t,b);
    else compile<Unit,Proof,L>(f,hill,p,program,t,b);
    v.live=program.live;v.halo=program.halo;v.bytes=program.bytes;v.total=p.all;v.charts=program.charts;
    v.shared=p.shared;v.open=p.keys/2;v.closed=program.closed;v.packets=program.packets;
    v.early=program.early;v.exported=program.exported;
    v.requests=program.shape.jobs;v.chunks=program.chunks;v.largest=program.largest;v.deep=program.shape.step;
    v.watch.measure();
    if(f.weight)train<Marker,Weighted,Proof>(f,p,program,store,temp,t,b,model,oracle);
    else if(p.genes<=L(UINT16_MAX)+1)train<H,Unit,Proof>(f,p,program,store,temp,t,b,model,oracle);
    else train<U,Unit,Proof>(f,p,program,store,temp,t,b,model,oracle);
    if(oracle)require(oracle.n==f.n*(model.rounds+2)&&v.probed==v.live*(model.rounds+1),"incomplete phase proof");
    return model;
}
inline Fit run(const Field& f,const Column& hill,L peaks,const Law& law,Arena& store,Arena& temp,Team& t,
               const Budget& b={},const Column& oracle={}){
    if(oracle)return execute<Row>(f,hill,peaks,law,store,temp,t,b,oracle);
    return execute<Empty>(f,hill,peaks,law,store,temp,t,b,oracle);
}
} // namespace septum_stream::signal
