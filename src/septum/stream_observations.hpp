#pragma once
#include <unordered_map>
#include "stream_order.hpp"

namespace septum_stream {
// A regular binary file per column; a negative descriptor means absent.
// X, Y and Z use the same source precision. Codes are 32-bit after prep;
// outside labels are never converted through floating point.
struct Input {
    int x=-1,y=-1,gene=-1,z=-1,prior=-1,weight=-1;
    bool large_gene=false,large_prior=true;
    L n=0;
};
struct OutputColumns {
    int code,x,y,gene,z,prior,weight,back;
};

inline constexpr L row_block=1<<15;

template<class T>struct Writer {
    const int file;
    L start=0,used=0;
    Raw<T> block;
    explicit Writer(int fd):file(fd){if(fd>=0)block=local_array<T>(row_block);}
    void append(T v){
        block[used++]=v;
        if(used==row_block)flush();
    }
    void flush(){if(used){put(file,block.get(),used,start);start+=used;used=0;}}
    void finish(L expected){flush();require(start==expected,"wrong column length");}
};

struct Labels {
    const int file;
    const bool large;
    Raw<L> data;
    Raw<I> small;
    Labels(int fd,bool wide):file(fd),large(wide),data(local_array<L>(row_block)){
        if(!wide)small=local_array<I>(row_block);
    }
    void read(L lo,L len){
        if(file<0){std::fill_n(data.get(),len,0);return;}
        if(large)get(file,data.get(),len,lo);
        else{
            get(file,small.get(),len,lo);
            for(L j=0;j<len;++j)data[j]=small[j];
        }
    }
    L operator[](L j)const noexcept{return data[j];}
};

struct Ordinal {
    I row,code;
    bool operator<(const Ordinal& q)const noexcept{return row<q.row;}
};
struct Named {
    L name;I row;
    bool operator<(const Named& q)const noexcept{return name<q.name||(name==q.name&&row<q.row);}
};
inline void restore(Runs<Ordinal>& sorted,int fd,L n){
    sorted.finish();Writer<I> writer(fd);L next=0;
    sorted.visit([&](Ordinal q){
        require(q.row==next,"missing or repeated row");++next;writer.append(q.code);
    });
    writer.finish(n);
}

// Label compression must precede weighted tuple comparison. Numeric order
// alone is not enough: the tuple compares the native bytes of the code.
struct Numbering {
    L lo=INT64_MAX,hi=-1,upper=-1;
    bool disk=false;
    template<class Fn>void names(const Input& data,Fn fn)const{
        Labels lab(data.gene,data.large_gene);
        for(L j=0;j<data.n;j+=row_block){
            L n=min(row_block,data.n-j);lab.read(j,n);
            for(L i=0;i<n;++i)fn(lab[i],I(j+i));
        }
    }
    void apply(Input& data,int dest,Arena& scratch,L memory,L dictionary){
        const bool dense=hi-lo<4*data.n+1024;
        if(dense)upper=hi-lo;
        if(dense&&lo==0&&!data.large_gene)return;
        require(!dense||hi-lo<=INT32_MAX,"gene code outside signed range");
        std::unordered_map<L,I> codes;
        if(!dense){
            names(data,[&](L key,I){
                if(disk)return;
                codes.emplace(key,0);
                if(L(codes.size())>dictionary)disk=true;
            });
        }
        if(disk){
            std::unordered_map<L,I>().swap(codes);
            Arena::Scope scope(scratch);
            Runs<Named> a(scratch,data.n,memory);
            names(data,[&](L k,I i){a.add({k,i});});a.finish();
            Runs<Ordinal> b(scratch,data.n,memory);
            L last=-1;I value=-1;
            a.visit([&](const Named& q){
                if(q.name!=last){last=q.name;++value;}
                b.add({q.row,value});
            });
            restore(b,dest,data.n);upper=value;
        }else{
            if(!dense){
                vector<L> keys;keys.reserve(codes.size());
                for(const auto& e:codes)keys.push_back(e.first);
                std::sort(keys.begin(),keys.end());upper=L(keys.size())-1;
                for(L j=0;j<L(keys.size());++j)codes.at(keys[j])=I(j);
            }
            Writer<I> out(dest);
            names(data,[&](L k,I){out.append(dense?I(k-lo):codes.at(k));});
            out.finish(data.n);
        }
        data.gene=dest;data.large_gene=false;
    }
};

struct Check {
    Numbering genes;
    D lo_x=std::numeric_limits<D>::infinity(),hi_x=-lo_x,lo_y=lo_x,hi_y=-lo_x;
    D max_weight=0;
    L max_prior=0;
    template<class T>void inspect(Input& data,const OutputColumns& result,Arena& scratch){
        const L n=data.n;
        require(n>=0&&n<INT32_MAX,"input row count outside supported range");
        Files files;
        files.check(data.x,n*sizeof(T));files.check(data.y,n*sizeof(T));
        files.check(data.gene,n*(data.large_gene?8:4));
        if(data.z>=0)files.check(data.z,n*sizeof(T));
        if(data.prior>=0)files.check(data.prior,n*(data.large_prior?8:4));
        if(data.weight>=0)files.check(data.weight,n*8);
        files.check(scratch.file,0);
        for(int f:{result.code,result.x,result.y,result.gene,result.z,result.prior,result.weight,result.back})files.check(f,0);
        Raw<T> x(local_array<T>(row_block)),y(local_array<T>(row_block)),z(local_array<T>(row_block));
        Raw<D> w(local_array<D>(row_block));
        Labels g(data.gene,data.large_gene),p(data.prior,data.large_prior);
        for(L j=0;j<n;j+=row_block){
            const L m=min(row_block,n-j);
            get(data.x,x.get(),m,j);get(data.y,y.get(),m,j);
            if(data.z>=0)get(data.z,z.get(),m,j);
            if(data.weight>=0)get(data.weight,w.get(),m,j);
            g.read(j,m);p.read(j,m);
            for(L i=0;i<m;++i){
                require(std::isfinite(x[i])&&std::isfinite(y[i])&&(data.z<0||std::isfinite(z[i])),"nonfinite coordinate");
                require(g[i]>=0&&p[i]>=0,"negative label");
                lo_x=min(lo_x,D(x[i]));hi_x=max(hi_x,D(x[i]));lo_y=min(lo_y,D(y[i]));hi_y=max(hi_y,D(y[i]));
                genes.lo=min(genes.lo,g[i]);genes.hi=max(genes.hi,g[i]);max_prior=max(max_prior,p[i]);
                if(data.weight>=0){
                    require(std::isfinite(w[i])&&w[i]>0,"invalid positive weight");
                    max_weight=max(max_weight,w[i]);
                }
            }
        }
        if(!max_prior)data.prior=-1;
    }
};

// np.unique views the columns as uninterpreted bytes. The zero signs of
// the keys are normalized, but the first representative keeps its own.
struct Observation {
    std::array<uint64_t,5> words{};
    D weight=0;
    I ordinal=0;
    B negative=0;
    void axis(I j,D x){
        if(x==0&&std::signbit(x))negative|=B(U(1)<<j);
        words[j]=std::bit_cast<uint64_t>(x+0.);
    }
    D axis(I j)const{return negative&(U(1)<<j)?-0.:std::bit_cast<D>(words[j]);}
    int compare(const Observation& q)const noexcept{return std::memcmp(words.data(),q.words.data(),5*sizeof(uint64_t));}
    bool operator<(const Observation& q)const noexcept{
        const int c=compare(q);return c<0||(c==0&&ordinal<q.ordinal);
    }
};
struct Preparation {
    Input data;
    L source=0,unique=0,last_gene=-1,last_prior=0;
    int inverse=-1;
    bool active=false,spilled=false;
    D divisor=1;
    L run_count=0;
    struct Memory {L order=64LL<<20,dictionary=1LL<<19;};
    template<class T>void compile(Input raw,const OutputColumns& out,Arena& scratch,Memory mem){
        Check guard;guard.inspect<T>(raw,out,scratch);
        source=raw.n;data=raw;
        if(raw.n<32||guard.hi_x<=guard.lo_x||guard.hi_y<=guard.lo_y)return;
        guard.genes.apply(data,out.code,scratch,mem.order,mem.dictionary);
        spilled=guard.genes.disk;last_gene=guard.genes.upper;last_prior=guard.max_prior;
        if(data.weight<0){active=true;unique=source;return;}
        Arena::Scope scope(scratch);
        Runs<Observation> sorted(scratch,source,mem.order);
        {
            Raw<T> x(local_array<T>(row_block)),y(local_array<T>(row_block)),z(local_array<T>(row_block));
            Raw<D> w(local_array<D>(row_block));
            Raw<I> g(local_array<I>(row_block));
            Labels prior(data.prior,data.large_prior);
            for(L j=0;j<source;j+=row_block){
                const L m=min(row_block,source-j);
                get(data.x,x.get(),m,j);get(data.y,y.get(),m,j);
                if(data.z>=0)get(data.z,z.get(),m,j);
                get(data.weight,w.get(),m,j);get(data.gene,g.get(),m,j);prior.read(j,m);
                for(L i=0;i<m;++i){
                    Observation r;
                    r.axis(0,x[i]);r.axis(1,y[i]);r.words[2]=uint64_t(g[i]);
                    if(data.z>=0)r.axis(3,z[i]);
                    r.words[4]=uint64_t(prior[i]);r.ordinal=I(j+i);r.weight=w[i];
                    sorted.add(r);
                }
            }
        }
        sorted.finish();run_count=sorted.runs();
        Observation head;
        sorted.visit([&](const Observation& row){if(!unique||row.compare(head)){++unique;head=row;}});
        if(unique<32)return;
        active=true;
        if(unique==source)return;
        // Only a collapse uses the lexicographic representative order and
        // global scaling. Distinct weighted rows retain their source order.
        const D limit=std::numeric_limits<D>::max()/D(source);
        divisor=guard.max_weight>limit?guard.max_weight/limit:1.;
        Writer<T> x(out.x),y(out.y),z(data.z>=0?out.z:-1);
        Writer<I> g(out.gene);Writer<L> p(data.prior>=0?out.prior:-1);Writer<D> w(out.weight);
        Runs<Ordinal> back(scratch,source,mem.order);
        D sum=0;I group=-1;
        auto send=[&]{
            x.append(T(head.axis(0)));y.append(T(head.axis(1)));g.append(I(head.words[2]));
            if(data.z>=0)z.append(T(head.axis(3)));
            if(data.prior>=0)p.append(L(head.words[4]));
            w.append(sum);
        };
        sorted.visit([&](const Observation& row){
            if(group<0||row.compare(head)){
                if(group>=0)send();
                head=row;++group;sum=0;
            }
            sum+=row.weight/divisor;back.add({row.ordinal,group});
        });
        send();x.finish(unique);y.finish(unique);g.finish(unique);w.finish(unique);
        if(data.z>=0)z.finish(unique);
        if(data.prior>=0)p.finish(unique);
        require(group+1==unique,"incomplete representative set");
        restore(back,out.back,source);inverse=out.back;
        data={out.x,out.y,out.gene,data.z>=0?out.z:-1,data.prior>=0?out.prior:-1,out.weight,false,true,unique};
    }
};
} // namespace septum_stream
