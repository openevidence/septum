#pragma once
#include "stream_priority.hpp"
#include <chrono>

namespace septum_stream {
struct Storage {
    int sx,sy,sz,sw,crop_z,crop_w;
    int scratch,store;
};

// Memory policy only. Every path sorts by (cell, source ordinal), with
// the same original observations and the same frequency accumulators.
struct Capacity {
    L order=32LL<<20,levels=Geography::Memory{}.maps/32,genes=1LL<<19,priors=1LL<<20;
    L directory=40LL<<20,blocks=208LL<<20,packet=1LL<<17;
    Geography::Memory geometry;
    Preparation::Memory preparation;
};
struct Steps {
    using Clock=std::chrono::steady_clock;
    Clock::time_point last=Clock::now();
    vector<D> times;
    void stop(){auto t=Clock::now();times.push_back(std::chrono::duration<D>(t-last).count());last=t;}
};
struct Transpose {
    L source=0,kept=0,record=0,spooled=0,max_group=0,oversize=0,groups=0;
    I mode=0;
    L gene_spills=0,nuclear_spills=0,frequency_spills=0;
    bool gene_disk=false,nuclear_disk=false,frequency_disk=false;
    Steps steps;
};

struct Row {
    L cell;
    Q xy,z;
    D w;
    I row,gene,prior;
    bool operator<(const Row& q)const noexcept{return cell<q.cell||(cell==q.cell&&row<q.row);}
};

// A stripe buffer is the only form in which all the columns are together.
// The final file is columnar, so a width pass never reads labels or ordinals.
struct Emit {
    static constexpr I count=6;
    Field& f;
    const std::array<Column*,count> target;
    const I width;
    explicit Emit(Field& field):f(field),target{&f.order,&f.coords,&f.layers,&f.gene,&f.nucleus,&f.raw_weight},
        width(2+4+f.coords.bytes+f.layers.bytes+f.gene.bytes+f.nucleus.bytes+f.raw_weight.bytes){}
    void pack(B* rec,const Row& r)const{
        save_word(rec,H(r.cell));rec+=2;
        save_word(rec,r.row);rec+=4;
        save_code(rec,f.coords.bytes,r.xy);rec+=f.coords.bytes;
        if(f.layers){save_code(rec,f.layers.bytes,r.z);rec+=f.layers.bytes;}
        save_code(rec,f.gene.bytes,r.gene);rec+=f.gene.bytes;
        if(f.nucleus){save_code(rec,f.nucleus.bytes,L(r.prior)+1);rec+=f.nucleus.bytes;}
        if(f.raw_weight)save_word(rec,r.w);
    }
    Row unpack(L base,const B* rec)const{
        Row r{};r.cell=base+load_word<H>(rec);rec+=2;
        r.row=load_word<I>(rec);rec+=4;
        r.xy=load_code(rec,f.coords.bytes);rec+=f.coords.bytes;
        if(f.layers){r.z=load_code(rec,f.layers.bytes);rec+=f.layers.bytes;}
        r.gene=I(load_code(rec,f.gene.bytes));rec+=f.gene.bytes;
        if(f.nucleus){r.prior=I(load_code(rec,f.nucleus.bytes))-1;rec+=f.nucleus.bytes;}
        if(f.raw_weight)r.w=load_word<D>(rec);
        return r;
    }
    struct Window {
        const Emit& emit;
        vector<B> columns;
        std::array<B*,count> out{};
        explicit Window(const Emit& e):emit(e){}
        void size(L n){
            columns.resize(n*(emit.width-2));
            L at=0;
            for(I k=0;k<count;++k){out[k]=columns.data()+at;at+=n*emit.target[k]->bytes;}
        }
        void put(L j,const B* r){
            r+=2;
            for(I k=0;k<count;++k){
                const I bytes=emit.target[k]->bytes;
                if(bytes){std::memcpy(out[k]+j*bytes,r,bytes);r+=bytes;}
            }
        }
        void flush(L begin,L n){
            for(I k=0;k<count;++k)if(*emit.target[k])emit.target[k]->write(out[k],begin,n);
        }
    };
    template<class Visit>void sorted(L low,L high,L begin,L end,Visit visit,L capacity)const{
        require(low<=high&&begin<=end,"negative sort interval");
        Column::Buffer<I> starts(f.cells,low);L address=low,at=begin,used=0;
        const L cap=min({capacity,max<L>(1,end-begin),row_block});
        Window w(*this);w.size(cap);
        std::array<B,64> packed{};
        require(width<=I(packed.size()),"invalid record width");
        L last=-1;I prev=-1;
        visit([&](const Row& r){
            require(r.cell>=low&&r.cell<high&&(r.cell>last||(r.cell==last&&r.row>prev)),"unstable spatial order");
            last=r.cell;prev=r.row;
            while(address<=r.cell){starts.append(I(at));++address;}
            pack(packed.data(),r);w.put(used++,packed.data());++at;
            if(used==cap){w.flush(at-used,used);used=0;}
        });
        if(used)w.flush(at-used,used);
        require(at==end,"incomplete spatial ordering");
        while(address<high){starts.append(I(at));++address;}
        starts.finish(high);
    }
};

template<class T>struct Source {
    const Input& d;
    const Geography& g;
    const Geography::Fileset& files;
    const Field& field;
    const Axis& axial;
    const L cap;
    vector<T> x,y,z;
    vector<L> prior;
    vector<I> gene,small;
    vector<D> mass;
    Axis::Read read_x,read_y;
    std::unique_ptr<Axis::Read> read_z;
    Source(const Input& data,const Geography& geo,const Geography::Fileset& xy,const Field& f,const Axis& depth,L packet):
        d(data),g(geo),files(xy),field(f),axial(depth),cap(min(packet,d.n)),x(cap),y(cap),
        z(f.grid.z.bytes?cap:0),prior(d.prior>=0&&d.large_prior?cap:0),gene(cap),small(d.prior>=0&&!d.large_prior?cap:0),
        mass(d.weight>=0?cap:0),read_x(g.x),read_y(g.y){
            if(f.grid.z.bytes)read_z=std::make_unique<Axis::Read>(axial);
        }
    template<class Fn>void read(L lo,L n,bool with_z,Fn fn){
        require(n<=cap,"source buffer overflow");
        get(g.swap?files.y:files.x,x.data(),n,lo);get(g.swap?files.x:files.y,y.data(),n,lo);
        get(d.gene,gene.data(),n,lo);
        if(!prior.empty())get(d.prior,prior.data(),n,lo);
        if(!small.empty())get(d.prior,small.data(),n,lo);
        if(!mass.empty())get(d.weight,mass.data(),n,lo);
        if(with_z&&read_z)get(d.z,z.data(),n,lo);
        for(L j=0;j<n;++j){
            XY p{read_x(x[j]),read_y(y[j])};
            if(g.cropped){if(!g.frame.holds(p))continue;p.x-=g.origin.x;p.y-=g.origin.y;}
            const L name=!prior.empty()?prior[j]:!small.empty()?L(small[j]):0;
            fn(j,p,gene[j],name,mass.empty()?1.:mass[j],with_z&&read_z?(*read_z)(z[j]):0.);
        }
    }
    template<class Fn>void all(Fn fn){
        for(L lo=0;lo<d.n;lo+=cap)read(lo,min(cap,d.n-lo),false,[&](L j,XY p,I gene,L name,D w,D){fn(lo+j,p,gene,name,w);});
    }
};

// Divide the source into disjoint intervals in *original* ordinal order.
// The retained support of an interval need not itself be contiguous.  Its
// entries for a given high cell digit are contiguous in the transpose.
struct Intervals {
    static constexpr L range=L(1)<<std::numeric_limits<H>::digits;
    L groups=0,n=0,shards=0,shard=0,next=0;
    vector<I> index;
    L edge(L s)const noexcept{return s*n/shards;}
    void start(L cells,L rows,L parts,L bytes){
        n=rows;shards=min(rows,parts);next=edge(1);
        groups=(cells-1)/range+1;
        // Include both the prefix and each writer's current position and
        // buffered count. There is no table indexed by source packet.
        if(groups<=(bytes-L(sizeof(I)))/(shards*3*L(sizeof(I))))
            index.resize(size_t(groups*shards+1));
    }
    void mark(L row,L cell)noexcept{
        if(index.empty())return;
        while(row>=next)next=edge(++shard+1);
        ++index[(cell/range)*shards+shard+1];
    }
    void finish(L kept){
        if(index.empty())return;
        L sum=0;
        for(I& offset:index){sum+=offset;require(sum<=kept,"invalid retained prefix");offset=I(sum);}
        require(sum==kept,"missing retained prefix");
    }
    L begin(L group,L s=0)const noexcept{return index[group*shards+s];}
    L size(L group)const noexcept{return begin(group+1)-begin(group);}
    struct Batch {
        const Intervals& owner;
        const L s,chunk;
        const Emit& emit;
        Column& spool;
        vector<I> pos,used;
        Raw<B> staging;
        Batch(const Intervals& v,L i,L rows,const Emit& e,Column& c):owner(v),s(i),chunk(rows),emit(e),spool(c),
            pos(v.groups),used(v.groups),staging(local_array<B>(v.groups*rows*e.width)){
            for(L j=0;j<v.groups;++j)pos[j]=I(v.begin(j,i));
        }
        B* block(L j){return staging.get()+j*chunk*emit.width;}
        void flush(L j){
            I n=used[j];if(!n)return;
            require(L(pos[j])+n<=owner.begin(j,s+1),"too many records in an ordinal interval");
            spool.write(block(j),pos[j],n);pos[j]+=n;used[j]=0;
        }
        void put(const Row& r){
            const L j=r.cell/range;
            emit.pack(block(j)+L(used[j])*emit.width,r);
            if(++used[j]==chunk)flush(j);
        }
        void close(){
            for(L k=0;k<owner.groups;++k){
                flush(k);require(pos[k]==owner.begin(k,s+1),"missing records from an ordinal interval");
            }
        }
    };
};

struct Compiler {
    const Storage storage;
    const Capacity limit;
    Team& team;
    Arena scratch,store;
    Preparation prep;
    Geography geo;
    Geography::Fileset files{};
    Axis axial;
    Field field;
    Transpose stats;
    std::unique_ptr<Numbered> genes;
    std::unique_ptr<LabelOrder> nuclei;
    Intervals bands;
    Compiler(Storage s,Capacity cap,Team& t):storage(s),limit(cap),team(t),scratch(s.scratch),store(s.store){
        require(limit.packet>0&&limit.order>0&&limit.levels>=0&&limit.blocks>0,"invalid execution capacity");
    }
    template<class T>void auxiliaries(){
        const Input& d=prep.data;
        int depth=d.z,weight=d.weight;
        if(geo.cropped&&(depth>=0||weight>=0)){
            Writer<T> z(depth>=0?storage.crop_z:-1);Writer<D> w(weight>=0?storage.crop_w:-1);
            vector<T> zs(min(d.n,row_block));vector<D> ws(min(d.n,row_block));
            for(L lo=0;lo<d.n;lo+=row_block){
                L n=min(row_block,d.n-lo);
                if(depth>=0)get(depth,zs.data(),n,lo);
                if(weight>=0)get(weight,ws.data(),n,lo);
                geo.each<T>(files,lo,lo+n,[&](L j,XY,bool keep){
                    if(keep){if(depth>=0)z.append(zs[j-lo]);if(weight>=0)w.append(ws[j-lo]);}
                });
            }
            if(depth>=0){z.finish(geo.kept);depth=storage.crop_z;}
            if(weight>=0){w.finish(geo.kept);weight=storage.crop_w;}
        }
        if(depth>=0){
            Measure<T> m(depth,storage.sz,field.n,team,limit.geometry.ranks,limit.geometry.cache);
            field.grid.z.set(m,axial,limit.levels);
        }
        if(weight>=0){
            Measure<D> m(weight,storage.sw,field.n,team,limit.geometry.ranks,limit.geometry.cache);
            field.mass.set(m);
        }
    }
    template<class T>Source<T> reader()const{return Source<T>(prep.data,geo,files,field,axial,limit.packet);}
    template<class T>void identify(){
        const Input& d=prep.data;
        auto rows=reader<T>();const bool weighted=d.weight>=0;
        genes=std::make_unique<Numbered>(prep.last_gene,limit.genes);
        nuclei=std::make_unique<LabelOrder>(prep.last_prior,limit.priors,limit.order);
        bands.start(field.grid.cells,d.n,team.size(),limit.directory);
        Triangle witnesses;L count=0,best=INT64_MAX;
        rows.all([&](L ordinal,XY p,I gene,L id,D weight){
            witnesses.see(p);
            F x=F(p.x),y=F(p.y);
            const L cell=field.grid.cell(x,y);
            bands.mark(ordinal,cell);
            if(weighted){
                if(!count)field.mass.by_gene=field.mass.varies(weight);
                if(cell<best){best=cell;field.mass.by_place=field.mass.varies(weight);}
            }
            genes->see(gene,x,y,field.mass.by_gene?field.mass.frequency(weight):1.);
            if(id)nuclei->see(id,x,y,0.);
            ++count;
        });
        require(count==field.n,"source retention mismatch");
        witnesses.test(field);bands.finish(field.n);
        genes->complete(scratch,geo.n,limit.order,[&](auto put){
            rows.all([&](L j,XY p,I gene,L,D w){put(Token{gene,field.mass.by_gene?field.mass.frequency(w):1.,F(p.x),F(p.y),I(j)});});
        },[](L,I){});
        field.genes=genes->count;
        field.names.create(store,min(geo.kept,prep.last_prior),8);
        Column::Buffer<L> names(field.names);
        nuclei->complete(scratch,geo.n,limit.order,[&](auto put){
            rows.all([&](L j,XY p,I,L id,D){if(id)put(Token{id,0.,F(p.x),F(p.y),I(j)});});
        },[&](L name,I){names.append(name);});
        names.finish(nuclei->count);field.nuclei=nuclei->count;field.names.n=field.nuclei;
        stats.gene_spills=genes->spills;stats.nuclear_spills=nuclei->spills;
        stats.gene_disk=genes->external;stats.nuclear_disk=nuclei->external;
    }
    template<class T,class Fn>void records(Source<T>& rows,L lo,L count,Fn fn)const{
        Numbered::Read a(*genes);LabelOrder::Read b(*nuclei);a.page(lo,count);b.page(lo,count);
        auto& grid=field.grid;
        rows.read(lo,count,true,[&](L j,XY p,I gene,L id,D w,D depth){
            F x=F(p.x),y=F(p.y);L cell=grid.cell(x,y);
            const I g=a.at(gene,j),nuc=id?b.at(id,j):-1;
            require(g>=0&&g<field.genes&&(!id||(nuc>=0&&nuc<field.nuclei)),"ranked label outside domain");
            fn(Row{cell,grid.encode(cell,x,y),grid.z.bytes?grid.z.encode(depth):0,w,I(lo+j),g,nuc});
        });
    }

    template<class T>void transpose(){
        constexpr L span=Intervals::range;
        const Input& d=prep.data;
        const L width=field.grid.cells,groups=bands.groups,nt=bands.shards;
        const L packet=min(d.n,limit.packet),bytes=limit.blocks/nt;
        Emit emit(field);const I stride=emit.width;
        stats.source=d.n;stats.kept=field.n;stats.record=stride;stats.groups=groups;
        const auto seal=[&]{const I n=I(field.n);field.cells.write(&n,width,1);};
        const L page=min(row_block,bytes/stride/groups);
        if(bands.index.empty()||!page){
            stats.mode=1;
            Runs<Row> order(scratch,field.n,limit.order);
            auto r=reader<T>();
            for(L at=0;at<d.n;at+=packet)records(r,at,min(packet,d.n-at),[&](Row row){order.add(row);});
            order.finish();stats.spooled=order.runs()?L(sizeof(Row))*field.n:0;
            stats.steps.stop();
            emit.sorted(0,width,0,field.n,[&](auto fn){order.visit(fn);},packet);
            seal();return;
        }
        // Every output interval is written in increasing source order, even
        // if another interval reaches the same cell and finishes first.
        Column spool;spool.create(scratch,field.n,stride);
        team.each(nt,[&](L lo,L hi,int){
            auto source=reader<T>();
            for(L i=lo;i<hi;++i){
                Intervals::Batch batch(bands,i,page,emit,spool);
                const L end=bands.edge(i+1);
                for(L at=bands.edge(i);at<end;at+=packet)
                    records(source,at,min(packet,end-at),[&](const Row& r){batch.put(r);});
                batch.close();
            }
        });
        stats.spooled=stride*field.n;stats.steps.stop();
        const L per=2*stride-2;
        const L regular=bytes/per,largest=limit.blocks/per;
        L maximum=0;vector<L> extra;
        for(L j=0;j<groups;++j){
            const L n=bands.size(j);stats.max_group=max(stats.max_group,n);
            if(n>regular)extra.push_back(j);else maximum=max(maximum,n);
        }
        stats.oversize=extra.size();
        auto assemble=[&](L k,Emit::Window& out,B* data,I* positions){
            const L low=k*span,cells=min(width-low,span),n=bands.size(k),base=bands.begin(k);
            if(n)spool.read(data,base,n);
            std::fill_n(positions,cells,0);
            for(L j=0;j<n;++j)++positions[load_word<H>(data+j*stride)];
            I at=I(base);
            for(L i=0;i<cells;++i){I m=positions[i];positions[i]=at;at+=m;}
            require(at==base+n,"invalid low digit histogram");
            field.cells.write(positions,low,cells);
            for(L j=0;j<n;++j){
                const B* src=data+j*stride;
                const L pos=positions[load_word<H>(src)]++-base;
                out.put(pos,src);
            }
            if(n)out.flush(base,n);
        };
        std::atomic<L> next(0);
        team.each(min(groups,nt),[&](L,L,int){
            Emit::Window out(emit);out.size(max<L>(1,maximum));
            vector<B> data(maximum*stride);vector<I> positions(min(width,span));
            for(L k;(k=next.fetch_add(1,std::memory_order_relaxed))<groups;)
                if(bands.size(k)<=regular)assemble(k,out,data.data(),positions.data());
        });
        // A concentrated band first borrows the whole staging area. Only a
        // band exceeding that allocation requires independent sorted runs.
        for(L k:extra){
            const L low=k*span,n=bands.size(k),base=bands.begin(k);
            if(n<=largest){
                Emit::Window out(emit);out.size(n);vector<B> data(n*stride);vector<I> positions(min(width,span));
                assemble(k,out,data.data(),positions.data());
            }else{
                Arena::Scope scope(scratch);
                Runs<Row> order(scratch,n,limit.order);vector<B> data(packet*stride);
                for(L i=0;i<n;i+=packet){
                    L take=min(n-i,packet);spool.read(data.data(),base+i,take);
                    for(L j=0;j<take;++j)order.add(emit.unpack(low,data.data()+j*stride));
                }
                order.finish();
                emit.sorted(low,min(low+span,width),base,base+n,[&](auto fn){order.visit(fn);},packet);
            }
        }
        seal();
    }

    // Reproduce the second frequency ranking after spatial transposition.
    // The rank is identity only when both accumulations count whole rows.
    void reweigh(){
        auto& f=field;
        Column::Buffer<I> ordered(f.often);
        if(!f.mass.by_place&&!f.mass.by_gene){
            for(I i=0;i<f.genes;++i)ordered.append(i);
            ordered.finish(f.genes);return;
        }
        Numbered again(f.genes-1,limit.genes);
        auto visit=[&](auto fn,bool quantize){
            const L cap=min(f.n,row_block);
            vector<B> ids(cap*f.gene.bytes),pos(cap*f.coords.bytes);
            vector<U> weights(cap);vector<D> values(cap);
            vector<I> first(row_block);
            L last=0,cell=-1,until=0;
            for(L lo=0;lo<f.n;lo+=cap){
                const L size=min(cap,f.n-lo);
                f.gene.read(ids.data(),lo,size);f.coords.read(pos.data(),lo,size);
                if(f.raw_weight)f.raw_weight.read(values.data(),lo,size);
                for(L j=0;j<size;++j){
                    while(lo+j>=last){
                        ++cell;
                        if(cell>=until){
                            const L n=min(row_block,f.grid.cells-cell);
                            require(n>0,"incomplete spatial starts");
                            f.cells.read(first.data(),cell+1,n);until=cell+n;
                        }
                        last=first[cell%row_block];
                    }
                    auto [x,y]=f.grid.decode(cell,load_code(pos.data()+j*f.coords.bytes,f.coords.bytes));
                    const I gene=I(load_code(ids.data()+j*f.gene.bytes,f.gene.bytes));
                    const D w=f.raw_weight?f.mass.frequency(values[j]):1.;
                    if(quantize&&f.weight)weights[j]=f.mass.quantize(values[j]);
                    fn(Token{gene,w,x,y,I(lo+j)});
                }
                if(quantize&&f.weight)f.weight.write(weights.data(),lo,size);
            }
        };
        visit([&](const Token& t){again.see(t.name,t.x,t.y,t.weight);},true);
        again.complete(scratch,f.n,limit.order,[&](auto put){visit(put,false);},[&](L name,I){ordered.append(I(name));});
        ordered.finish(f.genes);stats.frequency_spills=again.spills;stats.frequency_disk=again.external;
    }

    void trim(){
        if(::ftruncate(scratch.file,0))system_error();
        scratch.next=0;
    }
    template<class T,class Test>void build(Input data,OutputColumns out,Test projection){
        Files guard;
        for(int fd:{out.code,out.x,out.y,out.gene,out.z,out.prior,out.weight,out.back,storage.sx,storage.sy,storage.sz,storage.sw,
                    storage.crop_z,storage.crop_w,storage.scratch,storage.store})guard.check(fd,0);
        prep.compile<T>(data,out,scratch,limit.preparation);stats.steps.stop();
        field.source=prep.source;
        if(!prep.active)return;
        const auto& d=prep.data;
        files={d.x,d.y,storage.sx,storage.sy};
        auto m=limit.geometry;m.levels=limit.levels;
        trim();geo.compute<T>(files,d.n,team,scratch,m);stats.steps.stop();trim();
        field.grid.set(geo,limit.levels);field.n=geo.kept;field.gap=geo.gap;
        auxiliaries<T>();stats.steps.stop();
        identify<T>();stats.steps.stop();
        if(field.area<=field.area_limit)field.collinear=projection(*this);
        stats.steps.stop();
        field.create(store);transpose<T>();stats.steps.stop();
        genes.reset();nuclei.reset();bands=Intervals{};trim();
        reweigh();stats.steps.stop();trim();
    }
};
} // namespace septum_stream
