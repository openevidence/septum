#pragma once
#include "stream_support.hpp"
#include "stream_layout.hpp"
#include "stream_domain.hpp"
#include "stream_pass.hpp"
#include "stream_depth.hpp"
#include "stream_light.hpp"
#include "stream_settle.hpp"
#include "stream_volume.hpp"

namespace septum_stream::atlas {
using std::shared_ptr;
using std::make_shared;
struct Job {
    Team team;
    Compiler source;
    vector<int> files;
    Budget shared=make_shared<Pool>();
    std::unique_ptr<publish::Answers> answers;
    Job(Storage input,I threads,vector<int> scratch):team(threads),source(input,Capacity{},team),files(std::move(scratch)){
        require(L(files.size())>=team.size(),"missing team scratch files");
    }
    template<class T,class Test>void start(Input data,OutputColumns columns,Test line){
        source.build<T>(data,columns,line);
        auto& c=source;
        answers=std::make_unique<publish::Answers>(c.store,c.prep.source,c.prep.data.n,c.prep.inverse,publish::Budget{},team);
        if(!c.prep.active||c.field.collinear)return;
        split::run(c.field,c.store,c.scratch,team);
        domain::Record info;domain::measure(c.field,c.store,c.scratch,{},info);
    }
    bool active()const{return source.prep.active&&!source.field.collinear;}
    publish::Report finish(int cells,int post){
        require(bool(answers),"inactive output");
        vector<int> dead;
        dead.reserve(2+files.size());
        dead.push_back(source.store.file);
        dead.push_back(source.scratch.file);
        for(int fd:files)dead.push_back(fd);
        auto report=answers->finish(team,source.scratch,cells,post,&dead);answers.reset();return report;
    }
};
using Session=shared_ptr<Job>;
struct Frame;
using FieldRef=shared_ptr<Frame>;
struct Frame {
    Session run;
    File holder;
    FieldRef base;
    std::unique_ptr<Field> data;
    explicit Frame(Session c,File own={}):run(c),holder(own){}
    const Field& at()const{return data?*data:run->source.field;}
    const Field& physical()const{return base?base->at():at();}
    Arena& temp()const{return run->source.scratch;}
    vector<D> gene_mass(){
        const auto& f=at();vector<D> held(size_t(f.genes),0.);
        Window w(f);
        for(L lo=0;lo<f.n;lo+=row_block){
            const L n=min(row_block,f.n-lo);w.load(lo,n,genes|weights);
            for(L j=0;j<n;++j)held[size_t(w.gene(j))]+=w.mass(j);
        }
        return held;
    }
    template<class Exp>static FieldRef relight_map(FieldRef self,const vector<D>& lean_vec,File storage,Exp exp){
        const auto& f=self->at();
        signal::Fit fit;fit.size=1.;
        Arena::Scope within(self->temp());
        fit.lean.create(self->temp(),L(lean_vec.size()),8);
        fit.lean.write(lean_vec.data(),0,L(lean_vec.size()));
        light::Budget cap;light::Report note;
        auto changed=make_shared<Frame>(self->run,storage);changed->base=self;
        changed->data=std::make_unique<Field>(light::relight(f,fit,exp,storage->area,self->temp(),self->run->team,cap,note,false));
        return changed;
    }
    FieldRef restrict(const Layers& excluded,L least,L population,File owned)const{
        require(!base,"an optical transform cannot replace physical observations");
        auto child=make_shared<Frame>(run,owned);child->data=std::make_unique<Field>(at().owner);
        auto proof=domain::without(at(),*child->data,Exclusion{excluded},run->team,owned->area,temp(),least,population);
        return proof.active?child:FieldRef{};
    }
    auto header()const{
        auto& f=at();auto& g=f.grid;L above=0;vector<L> names(min(row_block,f.nuclei));
        for(L i=0;i<f.nuclei;i+=row_block){
            L n=min(row_block,f.nuclei-i);f.names.read(names.data(),i,n);
            for(L j=0;j<n;++j)above=max(above,names[j]);
        }
        return std::make_tuple(f.n,f.gap,g.lx,g.ly,g.scale,g.z.planes,bool(f.layers),f.nuclei,f.core,f.tall,above,bool(f.weight),g.side);
    }
};
// A complete width request. Aperture, taps and the choice of support
// are always supplied by the common field law, never by storage policy.
struct Lens {
    D pitch;
    L h,w,z,step,rad,edge,block;
    vector<D> k,kz;
    bool sparse;
    signal::Law phase(D area,D tight,L limit)const{return {pitch,area,tight,h,w,z,limit,k,kz};}
};
inline std::array<D,4> survey_map(Frame& fr,const Lens& l,const vector<L>& gene_score,D unit,D grain){
    ascent::Plan grid{l.pitch,1.,l.h,l.w,l.z,l.edge,l.k,l.kz,false,false,false,{}};
    return ascent::survey(fr.at(),grid,gene_score,unit,grain,fr.run->team,fr.run->files);
}
inline std::pair<L,L> corners_map(Frame& fr,const Lens& l,const vector<D>& far_k,const vector<L>& gene_score,D least){
    ascent::Plan grid{l.pitch,1.,l.h,l.w,l.z,l.edge,l.k,l.kz,false,false,false,{}};
    return ascent::corners(fr.at(),grid,far_k,gene_score,least,fr.run->team);
}
struct View {
    File memory;
    FieldRef source;
    beam::Scene scene;
    View(FieldRef f,File storage):memory(storage),source(f),scene(f->at(),true,f->run->team,memory->area){}
    void rest(){scene.release(memory->area);}
    axial::Score depth(const Lens& p,L radius,L tile){
        scene.recover();return axial::run(scene,{p.pitch,p.h,p.w,p.z,p.step,radius,tile,p.k,p.kz},source->temp());
    }
    auto apart(const Lens& p,D dz){
        // Residual observations already excluded every sheet by their
        // original coordinates. An additional stable pass is the identity.
        rest();
        L side=max<L>(1,L(std::sqrt(double((L(1)<<16)/p.z))));
        ascent::Plan grid{p.pitch,dz,p.h,p.w,p.z,side,p.k,p.kz,false,false,false};
        auto q=pass::run(source->at(),grid,source->temp(),source->run->files,source->run->team);
        return std::make_tuple(q.pairs,q.low,q.pieces);
    }
};
using Optical=shared_ptr<View>;
struct Image {
    File memory;
    beam::Sheet q;
    L block;
    bool full;
    Image(const Optical& deck,const Lens& p,bool save,const Layers& ground,D depth,I axis,I phase,bool single,File storage):
        memory(storage),block(p.block),full(save){
        deck->scene.recover();
        beam::GridImage points(deck->scene,beam::Sample(p.pitch,p.z,depth,axis,phase,single));
        beam::Stencil grid(points,p.h,p.w,p.k,p.kz,p.step,p.rad,p.edge,full?1:p.block,p.sparse,!full||p.z==1);
        q=beam::Chart(grid,memory->area,deck->source->temp()).run(Exclusion{ground});
    }
    auto header()const{return std::make_tuple(q.ny,q.nx,q.depth,q.seen,q.contrast,q.counts);}
    template<class Fn>auto dense(const Session& job,const Optical& deck,bool solve,Fn operation)const{
        require(!q.sparse&&q.depth==1&&q.values.n<INT32_MAX,"invalid rectangular chart");
        auto& temp=job->source.scratch;Arena::Scope transient(temp);
        cut::Shape g(I(q.ny),I(q.nx));cut::Limits cap;
        if(deck){
            L live=deck->scene.resident();
            L required=L(g.n)*(2+L(sizeof(cut::Vertex<B>)))+L(g.coarser().n)*L(sizeof(cut::ShortFlux));
            if(full)required=max(required,L(g.n)*L(2+sizeof(cut::Vertex<cut::Unary>)+sizeof(cut::Unary)));
            if(solve&&required+live>cap.space)deck->rest();
            cap.space=max<L>(0,cap.space-deck->scene.resident());
        }
        cut::Memory space(temp,job->team,cap);cut::Plane<B> source(space,g,q.values);
        return operation(space,source);
    }
};
using Survey=shared_ptr<Image>;

// The chart owns the original pooled votes. A pending score must not
// hold the coordinate index (or any case-specific field) in memory.
struct Offer {
    Survey image;
    Session job;
    std::weak_ptr<View> index;
    cut::Rules law;
    cut::Envelope proof;
    Offer(Survey chart,Optical view,const cut::Rules& rates):
        image(chart),job(view->source->run),index(view),law(rates){
        require(!image->full,"expected pooled evidence");
        proof=image->dense(job,view,false,[&](cut::Memory& m,const cut::Plane<B>& p){
            return cut::estimate(m,law,p);
        });
        const auto& counts=chart->q.counts;
        require(proof.chart.up==counts[0]&&proof.chart.dn==counts[1]&&proof.chart.split==counts[2],"incomplete votes");
    }
    D upper()const{return proof.peak();}
    D value()const{
        return image->dense(job,index.lock(),true,[&](cut::Memory& m,const cut::Plane<B>& p){
            cut::Outcome result;cut::compete(m,law,result,p,nullptr,&proof);return result.value;
        });
    }
};

struct Score {
    Cover mask;
    D value=0.;
    I winner=-1;
    L hits=0;
    template<class Result>void accept(const Result& d,const beam::Sheet& q){
        require(d.chart.up==q.counts[0]&&d.chart.dn==q.counts[1]&&d.chart.split==q.counts[2],"incomplete vote table");
        value=d.value;winner=d.winner;hits=d.accepted;
    }
    Score(Optical view,Survey image,const cut::Rules& rules,File destination){
        const auto& q=image->q;
        if(image->full)mask=make_shared<Mask>(destination,view->source->run->shared,q.ny,q.nx,q.depth);
        if(q.sparse){
            // Neither the vertices nor their integer capacities change
            // when the source directory is released ahead of the solve.
            auto& source=*view->source;
            if(q.values.n*(L(sizeof(voxel::Site))+16)+view->scene.resident()>cut::Limits{}.space)view->rest();
            auto d=voxel::run(q,rules,image->full,I(image->block),destination->area,source.temp(),source.run->team);
            if(mask)mask->keys(d.keys);
            accept(d,q);
        }else image->dense(view->source->run,view,true,[&](cut::Memory& space,const cut::Plane<B>& source){
            cut::Outcome result;
            if(image->full){
                cut::Plane<B> final(space,source.size);cut::tissue(space,rules,result,source,final);
                mask->pack([&](B* dst,L i,L n){final.fetch(dst,i,n);});
            }else cut::compete(space,rules,result,source,nullptr);
            accept(result,q);
        });
    }
};

struct Trace {
    File book;
    FieldRef frame;
    ascent::Plan grid;
    ascent::Roots paths;
    Column alive;
    Trace(FieldRef f,File storage,const Cover& mask,const Lens& l,D dz,L planes,D place,bool single,bool paired,bool rims,
          vector<L> gene_score={},vector<D> shape_vec={}):
        book(storage),frame(f),grid{l.pitch,dz,l.h,l.w,l.z,l.edge,l.k,l.kz,single,paired,rims,{}}{
        if(!gene_score.empty()){
            require(shape_vec.size()==4,"invalid map shape");
            grid.shape={std::move(gene_score),shape_vec[0],shape_vec[1],shape_vec[2],shape_vec[3]};
        }
        auto& job=*f->run;
        paths=ascent::run(f->at(),grid,storage->area,f->temp(),job.files,job.team);
        require(mask&&mask->used&&place>0.&&planes>0,"missing support");
        alive.create(storage->area,paths.peaks.n,1);
        L hw=grid.hw(),origin=((planes-1)/2)%2;
        job.team.each(paths.peaks.n,[&](L a,L b,int){
            Mask::Lookup probe(*mask);vector<L> keys(min(b-a,row_block));vector<B> flags(keys.size());
            for(L i=a;i<b;i+=row_block){
                L n=min(b-i,row_block);paths.peaks.read(keys.data(),i,n);
                for(L j=0;j<n;++j){
                    L key=keys[j];
                    L r=min(L(D(key%hw/grid.w)/place),mask->h-1);
                    L c=min(L(D(key%grid.w)/place),mask->w-1);
                    L z=0;
                    if(planes>1&&mask->sparse){
                        L level=min(L((D(key/hw)+.5)*D(planes)/D(grid.depth)),planes-1);
                        z=min((level+1-origin)/2,(planes-1-origin)/2);
                    }
                    require(z>=0&&z<mask->z,"invalid tissue plane");
                    flags[j]=B(probe.test((z*mask->h+r)*mask->w+c));
                }
                alive.write(flags.data(),i,n);
            }
        });
    }
    auto expression(const Lens& l,D area,D tight,L limit){
        auto& job=*frame->run;auto& temp=frame->temp();auto& stage=book->area;
        Arena::Scope within(stage);const auto& f=frame->at();
        auto kept=settle::retained(paths,alive,stage,temp,32LL<<20,job.team);
        L count=paths.peaks.n;auto law=l.phase(area,tight,limit);
        auto fit=signal::run(f,kept,count,law,stage,temp,job.team);
        vector<D> lean_vec(size_t(fit.lean.n),0.);
        if(fit.lean.n>0)fit.lean.read(lean_vec.data(),0,fit.lean.n);
        auto held_vec=frame->gene_mass();
        return std::make_tuple(fit.rounds,fit.size,std::exp(fit.r1-fit.r0),fit.nu,std::move(lean_vec),std::move(held_vec));
    }
    auto sheet_stats(I coarse,I grid_k,I far_max){
        return sheet_z::sf_stats(frame->physical(),paths.hill,alive,coarse,grid_k,far_max,frame->temp());
    }
    L label(L fresh,I far,I fine,D floor,const vector<D>& tall,const vector<D>& mine,
            vector<D> z0={},D sig_z=0.,D px_z=0.5,I hz=0,vector<B> keep_rz={}){
        auto& job=*frame->run;
        require(grid.paired&&grid.rims&&job.answers,"incomplete held-out comparison");
        Arena::Scope scope(frame->temp());
        sheet_z::Spec sheet{std::move(z0),sig_z,px_z,hz,std::move(keep_rz)};
        auto d=settle::assign(frame->physical(),grid,paths,alive,fresh,{far,fine,floor},tall,mine,sheet,*job.answers,frame->temp(),job.team);
        return fresh+d.live;
    }
};
using Map=shared_ptr<Trace>;
} // namespace septum_stream::atlas
