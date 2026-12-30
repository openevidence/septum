#pragma once
#include "stream_near.hpp"
#include "stream_extent.hpp"

namespace septum_stream::disk {
struct Budget {
    L balls=64LL<<20,order=56LL<<20,genes=24LL<<20,outputs=68LL<<20;
    near::Budget tree{32LL<<20,144LL<<20,28LL<<20,28LL<<20,4096};
};
struct Plan {
    extent::Grid grid;
    D side,depth,ball;
    L least;
};
struct Signed {
    D in,out;
    D value()const noexcept{return in-out;}
};
struct Evidence {
    L row,col;
    D occupancy,x,y;
};
struct Result {
    Column data;
    L centers=0,eligible=0,selected=0,spill=0,runs=0,inspected=0;
    std::array<L,2> both{},votes{};
};
struct Count {
    I inside,outside;
    void add(bool outer)noexcept{if(outer)++outside;else ++inside;}
    I same()const noexcept{return min(inside,outside);}
};
struct Ball {
    D x,y,z,radius;
    I n,self,core;
    Count count[2];
    L row(const extent::Grid& g)const noexcept{return min(L((y+.5*g.pitch)/g.pitch)/g.units,g.rows-1);}
    L col(const extent::Grid& g)const noexcept{return min(L((x+.5*g.pitch)/g.pitch)/g.units,g.cols-1);}
    L block(const extent::Grid& g)const noexcept{return row(g)/g.block*g.column_count()+col(g)/g.block;}
    D occupancy()const noexcept{return max(0.,2.*(D(self)/D(max(core,I(1))))-1.);}
};
struct Pick {F distance;I id;};
struct Mark {
    Q group;
    D z;
    F distance,x,y;
    I gene;
    // The original stable final tie is immaterial: both records then
    // contribute exactly the same gene to the same side of this disk.
    bool operator<(const Mark& v)const noexcept{
        if(group!=v.group)return group<v.group;
        if(distance!=v.distance)return distance<v.distance;
        if(x!=v.x)return x<v.x;
        if(y!=v.y)return y<v.y;
        if(z!=v.z)return z<v.z;
        return gene<v.gene;
    }
};
struct Event {
    L block;
    I gene,label,order;
    bool operator<(const Event& v)const noexcept{
        if(block!=v.block)return block<v.block;
        return gene<v.gene;
    }
};
struct Credit {
    I rank,label;
    D value;
    I place()const noexcept{return rank<0?~rank:rank;}
    bool operator<(const Credit& v)const noexcept{return place()<v.place();}
};
using Profile=std::array<Signed,2>;
using Counts=std::array<Count,2>;
struct Select {
    const Field& f;
    const Plan& s;
    const Budget& b;
    Arena& temp;
    Team& team;
    Result& q;
    Paged<Ball> centers;
    Select(const Field& field,const Plan& plan,const Budget& cap,Arena& scratch,Team& workers,Result& r):
        f(field),s(plan),b(cap),temp(scratch),team(workers),q(r),centers(temp,f.nuclei,b.balls){
        q.centers=f.nuclei;q.spill+=!centers.direct;
    }
    template<class Send>void tagged(Send send){
        Window w(f);CellCursor where(f);
        for(L j=0;j<f.n;j+=row_block){
            L n=min(f.n-j,row_block);w.load(j,n,xy|nuclei|(s.depth>0.?U(layer):0u));
            for(L i=0;i<n;++i){
                I label=w.nucleus(i);if(label<0)continue;
                auto [x,y]=w.position(i,where.at(j+i));D z=s.depth>0.?w.z(i)*s.depth:0.;
                send(centers[label],D(x),D(y),z);
            }
        }
    }
    bool measure(){
        if(f.nuclei<s.least)return false;
        // This estimator uses unweighted *spots*, even when the image of
        // the field is weighted. Radius is the second central moment.
        tagged([](Ball& c,D x,D y,D z){++c.n;c.x+=x;c.y+=y;c.z+=z;});
        for(I i=0;i<f.nuclei;++i){
            auto& c=centers[i];require(c.n>0,"missing labeled spot");
            c.x/=c.n;c.y/=c.n;c.z/=c.n;q.eligible+=c.n>=2;
        }
        if(q.eligible<s.least)return false;
        tagged([](Ball& c,D x,D y,D z){x-=c.x;y-=c.y;z-=c.z;c.radius+=x*x+y*y+z*z;});
        for(I i=0;i<f.nuclei;++i){auto& c=centers[i];c.radius=s.ball*c.radius/c.n;}
        return true;
    }
    void focus(Field& dst){
        const auto& raw=f.grid;auto& g=dst.grid;g.side=s.side;g.lx=raw.lx;g.ly=raw.ly;
        g.nx=1+L(g.lx/g.side);g.ny=1+L(g.ly/g.side);g.cells=g.nx*g.ny;
        require(g.nx>0&&g.ny>0&&g.cells<=INT32_MAX,"invalid centroid chart");
        g.bytes=8;g.z.bytes=s.depth>0.?8:0;
        const L m=q.eligible;dst.n=m;dst.nuclei=f.nuclei;
        dst.cells.create(temp,g.cells+1,4);dst.coords.create(temp,m,8);
        dst.layers.create(temp,m,g.z.bytes);dst.nucleus.create(temp,m,4);
        Arena::Scope scratch(temp);
        struct Center {
            I square,label;
            F x,y;D z;
            bool operator<(const Center& a)const noexcept{
                return square==a.square?label<a.label:square<a.square;
            }
        };
        Runs<Center> sorted(temp,m,b.order);
        for(I k=0;k<f.nuclei;++k){
            Ball v=centers[k];if(v.n<2)continue;
            F x=F(v.x),y=F(v.y);sorted.add({I(g.cell(x,y)),k,x,y,v.z});
        }
        sorted.finish();q.runs+=sorted.runs();
        Column::Buffer<I> start(dst.cells),id(dst.nucleus);Column::Buffer<Q> place(dst.coords);
        std::unique_ptr<Column::Buffer<D>> z;
        if(dst.layers)z=std::make_unique<Column::Buffer<D>>(dst.layers);
        I cell=0,rows=0;
        sorted.visit([&](Center v){
            while(cell<=v.square){start.append(rows);++cell;}
            place.append(g.encode(v.square,v.x,v.y));id.append(v.label+1);if(z)z->append(v.z);++rows;
        });
        for(;cell<=g.cells;++cell)start.append(rows);
        start.finish(g.cells+1);place.finish(m);id.finish(m);if(z)z->finish(m);
    }
    template<int Dim>void nearest(const Column& response,const Field& cloud,const vector<int>& files){
        near::Atlas<Dim> tree(cloud,cloud.nucleus,Dim==3?1.:0.,temp,files,team,b.tree);
        q.spill+=tree.work.external;require(tree.work.candidates==q.eligible,"missing centroid");
        team.each(f.n,[&](L lo,L hi,int){
            Window src(f);CellCursor cursor(f);vector<Pick> values(min(hi-lo,row_block));
            typename near::Atlas<Dim>::Read read(tree);
            for(L j=lo;j<hi;j+=row_block){
                L n=min(hi-j,row_block);src.load(j,n,xy|(Dim==3?U(layer):0u));
                for(L k=0;k<n;++k){
                    auto [x,y]=src.position(k,cursor.at(j+k));
                    const F pt[3]={x,y,Dim==3?F(src.z(k)*s.depth):0.f};
                    const auto hit=tree.nearest(read,pt);
                    require(hit.id>=0,"missing nearest disk");values[k]={F(hit.distance),hit.id};
                }
                response.write(values.data(),j,n);
            }
        });
    }
    Column claims(const vector<int>& files){
        Column out;out.create(temp,f.n,sizeof(Pick));Arena::Scope scope(temp);
        Field cloud;focus(cloud);
        if(s.depth>0.)nearest<3>(out,cloud,files);else nearest<2>(out,cloud,files);
        return out;
    }
    void sort(const Column& claims,Runs<Mark>& sorted){
        Window src(f);CellCursor cursor(f);vector<Pick> picked(min(row_block,f.n));vector<B> half(picked.size());
        for(L j=0;j<f.n;j+=row_block){
            L n=min(f.n-j,row_block);src.load(j,n,xy|genes|nuclei|(s.depth>0.?U(layer):0u));
            f.half.read(half.data(),j,n);claims.read(picked.data(),j,n);
            for(L k=0;k<n;++k){
                const auto [d,id]=picked[k];auto& v=centers[id];
                if(D(d)<=v.radius){++v.core;v.self+=src.nucleus(k)==id;}
                const I side=half[k];require(side<2,"bad gene half");
                const bool outer=D(d)>v.radius;v.count[side].add(outer);
                auto [x,y]=src.position(k,cursor.at(j+k));
                Q code=(Q(id)<<2)|(Q(side)<<1)|Q(outer);
                sorted.add({code,s.depth>0.?src.z(k):0.,d,x,y,src.gene(k)});
            }
        }
        sorted.finish();q.runs+=sorted.runs();q.inspected=sorted.count();
        for(I i=0;i<f.nuclei;++i){
            auto v=centers[i];
            for(I j=0;j<2;++j){I m=v.count[j].same();q.both[j]+=m>0;q.votes[j]+=m;}
        }
    }
    void nominate(const Column& replies,Runs<Event>& picked,Paged<Counts>& total){
        Runs<Mark> entries(temp,f.n,b.order);sort(replies,entries);
        Q previous=UINT64_MAX;L left=0,block=0;
        entries.visit([&](Mark a){
            const I part=I((a.group>>1)&1);const bool outer=a.group&1;
            const I owner=I(a.group>>2);
            if(a.group!=previous){
                previous=a.group;Ball v=centers[owner];left=q.both[part]>=s.least?v.count[part].same():0;
                block=v.block(s.grid)*2+part;
            }
            if(!left)return;
            --left;total[a.gene][part].add(outer);
            picked.add({block,a.gene,outer?~owner:owner,I(q.selected++)});
        });
        L expected=0;
        for(I rail=0;rail<2;++rail)if(q.both[rail]>=s.least)expected+=2*q.votes[rail];
        require(expected==q.selected&&q.inspected==f.n,"unbalanced disk selection");
        picked.finish();q.runs+=picked.runs();
    }
    // Equal numbers selected on both sides of each center imply equal
    // denominators both globally and after deleting any complete block.
    void credits(Runs<Event>& chosen,Paged<Counts>& global,Runs<Credit>& result){
        if(!chosen.count()){result.finish();return;}
        Column marginals,held;
        marginals.create(temp,chosen.count(),sizeof(Count));held.create(temp,chosen.count(),4);
        Column::Buffer<Count> pair(marginals);Column::Buffer<I> count(held);
        Count group{},area{};I gene=-1;L key=-1,pairs=0,blocks=0;
        auto close_gene=[&]{pair.append(group);group={};++pairs;};
        auto close_area=[&]{
            require(area.inside==area.outside,"inconsistent held block");count.append(area.inside);area={};++blocks;
        };
        chosen.visit([&](Event a){
            if(key!=a.block||gene!=a.gene){
                if(gene>=0)close_gene();
                if(key>=0&&key!=a.block)close_area();
                key=a.block;gene=a.gene;
            }
            group.add(a.label<0);area.add(a.label<0);
        });
        close_gene();close_area();pair.finish(pairs);count.finish(blocks);marginals.n=pairs;held.n=blocks;
        ReadCache local(marginals,2,1<<15),denom(held,2,1<<15);
        L i=0,j=0;key=-1;gene=-1;D value=0.,den=0.;
        chosen.visit([&](Event a){
            const I half=I(a.block&1);
            if(key!=a.block||gene!=a.gene){
                if(key!=a.block)den=max(1.,D(q.votes[half]-load_word<I>(denom.get(j++))));
                auto cnt=load_word<Count>(local.get(i++));auto g=global[a.gene][half];
                D common=(D(g.inside)+g.outside)/D(2*q.votes[half]);
                D more=D(g.inside-cnt.inside)/den,less=D(g.outside-cnt.outside)/den;
                value=common>0.?(more-less)/max(common,1e-30):0.;key=a.block;gene=a.gene;
            }
            result.add({half?~a.order:a.order,a.label,value});
        });
        require(i==pairs&&j==blocks,"lost block-gene counts");result.finish();q.runs+=result.runs();
    }
    void write(Paged<Profile>& sums,bool active){
        Column::Buffer<Evidence> writer(q.data);
        for(I i=0;i<f.nuclei;++i){
            if(!active){writer.append({});continue;}
            auto& a=centers[i];auto& v=sums[i];
            writer.append({a.row(s.grid),a.col(s.grid),a.occupancy(),v[0].value(),v[1].value()});
        }
        writer.finish(f.nuclei);
    }
    void replay(const vector<int>& files){
        if(!measure()){Paged<Profile> blank(temp,0,0);write(blank,false);return;}
        Column replies=claims(files);
        Runs<Credit> ledger(temp,f.n,b.order);
        {
            Paged<Counts> total(temp,f.genes,b.genes);q.spill+=!total.direct;
            Runs<Event> picks(temp,f.n,b.order);
            nominate(replies,picks,total);
            credits(picks,total,ledger);
        }
        Paged<Profile> sums(temp,f.nuclei,b.outputs);q.spill+=!sums.direct;
        L seen=0;
        ledger.visit([&](Credit v){
            require(v.place()==seen++,"missing marker score");
            bool outer=v.label<0;
            auto& by=sums[outer?~v.label:v.label][v.rank<0];
            if(outer)by.out+=v.value;else by.in+=v.value;
        });
        require(seen==q.selected,"incomplete marker totals");
        write(sums,true);
    }
};
inline Result analyze(const Field& f,const Plan& plan,Arena& scratch,const vector<int>& files,Team& team,
                      Budget cap={}){
    require(f.n>=0&&f.n<=INT32_MAX&&f.nuclei<=f.n&&plan.least>0&&plan.side>0.&&plan.ball>0.&&
            plan.grid.block>0&&plan.grid.units>0&&plan.grid.pitch>0&&plan.grid.rows>0&&plan.grid.cols>0&&
            plan.grid.rows<=INT64_MAX/2/plan.grid.cols&&(plan.depth==0.||(plan.depth>0.&&f.layers)),
            "invalid spatial evidence");
    Result result;result.data.create(scratch,f.nuclei,sizeof(Evidence));
    Arena::Scope scope(scratch);
    Select gather(f,plan,cap,scratch,team,result);gather.replay(files);
    return result;
}
} // namespace septum_stream::disk
