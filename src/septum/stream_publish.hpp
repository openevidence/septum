#pragma once
#include "stream_columns.hpp"
#include <fcntl.h>
#include <mutex>
#include <unistd.h>

namespace septum_stream::publish {
inline int sync_data(int fd) noexcept {
#ifdef __APPLE__
    if (::fcntl(fd, F_FULLFSYNC) == 0) return 0;
    return ::fsync(fd);
#else
    int rc = ::fdatasync(fd);
    if (rc == 0) evict_clean(fd, 0, 0);
    return rc;
#endif
}
struct Budget {
    L staging=48LL<<20,windows=144LL<<20,count=64LL<<20,order=32LL<<20;
};
struct Report {
    L blocks=0,assignments=0,unique=0,positive=0,repeats=0,max_id=0;
    bool joined=false,external=false;
};
struct Value {L cell;D post;};
struct Request {I row,raw;};
// Four machine-independent words hold the ID and posterior bits. Use
// memcpy for both so no unaligned load or padding affects the stream.
struct Claim {
    I row;
    B record[16];
    Value get()const noexcept{return load_word<Value>(record);}
    static Claim set(I j,Value v)noexcept{Claim c;c.row=j;save_word(c.record,v);return c;}
};
static_assert(sizeof(Claim)==20&&sizeof(Value)==16);
struct Link {L at,n;};
struct Ranges {
    L n,rows,count;
    Ranges(L records,L memory,I threads):n(records){
        require(n>=0&&n<=INT32_MAX&&threads>0,"invalid answer population");
        rows=L(std::bit_floor(Q(max<L>(1,memory/(L(threads)*16)))));
        count=n?(n-1)/rows+1:0;
    }
    L last(L j)const{return min(rows,n-rows*j);}
};
// The file may hold other columns between successive insertions. Within a
// transaction the emitted addresses are disjoint. Between transactions the
// addresses may overlap and the first positive answer must win.
//
// Each destination window owns a reverse chain of extents. Producers append
// contiguous batches to its current extent, not to a global arrival log.
// Extents grow geometrically up to one transfer page. Only reservations need
// mutual exclusion; the contents occupy disjoint bytes. The next transaction
// starts after every writer completes, so reverse *record* order (also within
// an extent) implements the original chronological precedence exactly.
template<class Entry>struct Partition {
    struct Cursor {
        std::mutex gate;
        Link current{-1,0};
        L capacity=0;
    };
    const Ranges range;
    Arena& arena;
    const L each,bytes,limit,buffer;
    vector<Cursor> windows;
    L segments=0,records=0;
    Partition(Arena& file,L rows,const Budget& b,I threads):range(rows,b.windows,threads),arena(file),
        each(max<L>(1,min<L>(row_block,b.staging/max<L>(1,threads*range.count)/L(sizeof(Entry))))),
        bytes(sizeof(Link)+each*sizeof(Entry)),limit(each*max<L>(1,min(row_block,range.rows)/each)),
        buffer(sizeof(Link)+limit*sizeof(Entry)),windows(range.count){}
    struct Batch {
        Partition& p;
        std::atomic<L>& frontier;
        L segments=0,total=0;
        Raw<B> blocks;
        vector<I> count;
        explicit Batch(Partition& owner,std::atomic<L>& next):p(owner),frontier(next),
                blocks(local_array<B>(p.range.count*p.bytes)),count(p.range.count,0){}
        void flush(L j){
            I n=count[j];if(!n)return;
            B* data=blocks.get()+j*p.bytes;
            L offset,length=n*L(sizeof(Entry));
            {
                Cursor& c=p.windows[j];std::lock_guard lock(c.gate);
                if(c.current.n+n>c.capacity){
                    c.capacity=min(p.limit,max(p.each,2*c.capacity));
                    const L size=sizeof(Link)+c.capacity*sizeof(Entry);
                    offset=frontier.fetch_add(size,std::memory_order_relaxed);
                    require(offset>=0&&offset<=INT64_MAX-size,"answer stream too long");
                    save_word(data,c.current);length+=sizeof(Link);
                    c.current={offset,0};++segments;
                }else{
                    data+=sizeof(Link);
                    offset=c.current.at+sizeof(Link)+c.current.n*sizeof(Entry);
                }
                c.current.n+=n;
            }
            p.arena.send(data,length,offset);count[j]=0;total+=n;
        }
        void push(Entry e){
            require(e.row>=0&&e.row<p.range.n,"invalid answer address");
            const L j=e.row/p.range.rows;I& n=count[j];
            save_word(blocks.get()+j*p.bytes+sizeof(Link)+n*sizeof(Entry),e);
            if(++n==p.each)flush(j);
        }
        void complete(){for(L j=0;j<p.range.count;++j)flush(j);}
    };
    template<class T>void add(Team& team,L n,T put){
        std::atomic<L> next{arena.next};vector<std::array<L,2>> charges(team.size());
        team.each(n,[&](L lo,L hi,int i){
            Batch batch(*this,next);put(lo,hi,i,batch);batch.complete();charges[i]={batch.segments,batch.total};
        });
        arena.book(next.load()-arena.next);
        for(auto a:charges){segments+=a[0];records+=a[1];}
    }
    template<class T>void scan(L j,B* bytes_out,T pull)const{
        L left=segments;
        for(Link part=windows[j].current;part.at>=0;part=load_word<Link>(bytes_out)){
            require((left--)>0&&part.n>0&&part.n<=limit,"invalid answer extent");
            arena.fetch(bytes_out,sizeof(Link)+part.n*sizeof(Entry),part.at);
            for(L i=part.n;i-- > 0;){
                Entry e=load_word<Entry>(bytes_out+sizeof(Link)+i*sizeof(Entry));
                require(e.row>=0&&e.row/range.rows==j,"answer in wrong partition");pull(e);
            }
        }
    }
};
struct View {
    const Partition<Claim>& reply;
    vector<B> records;
    vector<L> cells;
    vector<D> post;
    L start=0,size=0,overlap=0;
    explicit View(const Partition<Claim>& p):reply(p),records(p.buffer),cells(min(p.range.n,p.range.rows)),post(cells.size()){}
    void load(L j){
        start=reply.range.rows*j;size=reply.range.last(j);
        std::fill_n(cells.data(),size,0);std::fill_n(post.data(),size,0.);
        // Reverse chronological transactions, unconditional overwrite:
        // first positive claim wins, including across unrelated fields.
        reply.scan(j,records.data(),[&](Claim e){
            const L k=e.row-start;Value a=e.get();
            require(a.cell>0&&a.post>=0.&&a.post<=1.,"invalid physical assignment");
            overlap+=cells[k]!=0;cells[k]=a.cell;post[k]=a.post;
        });
    }
};
struct Answers {
    const Budget budget;
    const L physical;
    const int inverse;
    Partition<Claim> claims;
    Report report;
    Answers(Arena& store,L source,L unique,int back,const Budget& cap,Team& team):
        budget(cap),physical(source),inverse(back),claims(store,back>=0?unique:source,budget,team.size()){
        require(physical>=0&&physical<=INT32_MAX&&(inverse<0||(unique>0&&physical>unique)),"invalid representative inverse");
    }
    template<class Fn>void insert(Team& team,L n,Fn emit){
        vector<L> maximum(team.size());
        claims.add(team,n,[&](L lo,L hi,int worker,auto& sink){
            L mx=0;
            emit(lo,hi,worker,[&](I row,L cell,D p){
                if(!cell)return;
                require(cell>0&&p>=0.&&p<=1.,"invalid candidate cell");
                sink.push(Claim::set(row,{cell,p}));mx=max(mx,cell);
            });
            maximum[worker]=mx;
        });
        for(L v:maximum)report.max_id=max(report.max_id,v);
    }
    void expand(Team& team,Arena& temp,Partition<Claim>& raw){
        report.joined=true;
        Partition<Request> requests(temp,claims.range.n,budget,team.size());
        requests.add(team,physical,[&](L a,L b,int,auto& send){
            vector<I> source(min(b-a,row_block));
            for(L j=a;j<b;j+=row_block){
                L m=min(b-j,row_block);get(inverse,source.data(),m,j);
                for(L k=0;k<m;++k)send.push({source[k],I(j+k)});
            }
        });
        require(requests.records==physical,"not all rows requested");
        vector<L> checked(team.size()),again(team.size());
        raw.add(team,requests.range.count,[&](L lo,L hi,int k,auto& batch){
            View v(claims);vector<B> chunk(requests.buffer);L total=0;
            for(L j=lo;j<hi;++j){
                v.load(j);
                requests.scan(j,chunk.data(),[&](Request r){
                    L i=r.row-v.start;++total;
                    if(v.cells[i])batch.push(Claim::set(r.raw,{v.cells[i],v.post[i]}));
                });
            }
            checked[k]=total;again[k]=v.overlap;
        });
        L count=0;for(L n:checked)count+=n;
        require(count==physical,"incomplete duplicate expansion");
        for(L n:again)report.repeats+=n;
        report.blocks+=requests.segments+raw.segments;
    }

    void deliver(const Partition<Claim>& source,Team& team,Arena& temp,int cells,int posterior){
        const bool direct=report.max_id/64<budget.count/8;
        report.external=!direct;
        vector<Q> presence(direct?report.max_id/64+1:0,0);
        vector<L> positive(team.size()),overlaps(team.size());
        team.each(source.range.count,[&](L lo,L hi,int k){
            View v(source);L used=0;
            for(L j=lo;j<hi;++j){
                v.load(j);
                for(L i=0;i<v.size;++i)if(v.cells[i]){
                    L id=v.cells[i];++used;
                    if(direct){
                        Q mask=Q(1)<<(id%64);std::atomic_ref<Q> active(presence[id/64]);
                        if(!(active.load(std::memory_order_relaxed)&mask))active.fetch_or(mask,std::memory_order_relaxed);
                    }
                }
                put(cells,v.cells.data(),v.size,v.start);put(posterior,v.post.data(),v.size,v.start);
            }
            positive[k]=used;overlaps[k]=v.overlap;
        });
        for(L n:positive)report.positive+=n;
        for(L n:overlaps)report.repeats+=n;
        if(direct){for(auto x:presence)report.unique+=std::popcount(x);}
        else{
            Runs<L> keys(temp,report.positive,budget.order);
            vector<L> buffer(min(physical,row_block));
            for(L first=0;first<physical;first+=row_block){
                L n=min(physical-first,row_block);get(cells,buffer.data(),n,first);
                // Collapse within each complete publication page before
                // joining pages. Do not allocate by the largest label.
                std::sort(buffer.begin(),buffer.begin()+n);
                L last=0;for(L j=0;j<n;++j)if(buffer[j]!=last){last=buffer[j];keys.add(last);}
            }
            keys.finish();L last=0;
            keys.visit([&](L id){if(id!=last){++report.unique;last=id;}});
        }
    }
    Report finish(Team& team,Arena& temp,int cells,int posterior,const vector<int>* dead_fds=nullptr){
        Files check;check.check(cells,0);check.check(posterior,0);
        report.blocks+=claims.segments;report.assignments=claims.records;
        {
            Arena::Scope working(temp);
            if(inverse>=0){
                check.check(inverse,physical*4);
                Partition<Claim> raw(temp,physical,budget,team.size());
                expand(team,temp,raw);deliver(raw,team,temp,cells,posterior);
            }else deliver(claims,team,temp,cells,posterior);
        }
        require(report.positive<=physical&&report.unique<=report.positive,"invalid assignment count");
        // Discard dead unlinked temporary scratch extents before fdatasync so
        // ext4/APFS journal commits do not flush gigabytes of doomed scratch pages.
        if(dead_fds){
            for(int fd:*dead_fds){
                if(fd>=0){if(::ftruncate(fd,0)!=0){}}
            }
        }
        if(sync_data(cells)||sync_data(posterior))system_error();
        Files done;done.check(cells,physical*8);done.check(posterior,physical*8);return report;
    }
};
} // namespace septum_stream::publish
