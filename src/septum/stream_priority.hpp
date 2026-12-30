#pragma once
#include "stream_columns.hpp"

namespace septum_stream {
// One occurrence of a name. The last sort term (ordinal) defines the
// sequence of additions even for weights whose totals differ by one ulp.
struct Token {
    L name;
    D weight;
    F x,y;
    I ordinal;
    bool operator<(const Token& q)const noexcept{
        return name<q.name||(name==q.name&&ordinal<q.ordinal);
    }
};
struct Sum {
    D total=0;
    F x=std::numeric_limits<F>::infinity(),y=x;
    void add(F u,F v,D w){x=min(x,u);y=min(y,v);total+=w;}
    int compare(const Sum& b)const noexcept{
        if(total!=b.total)return total>b.total?-1:1;
        if(x!=b.x)return x<b.x?-1:1;
        return (y>b.y)-(y<b.y);
    }
};
struct Priority {
    Sum sum;
    L name;
    I first,n;
    bool operator<(const Priority& q)const noexcept{
        const int c=sum.compare(q.sum);return c?c<0:name<q.name;
    }
};

// A nuclear key contains no abundance term. Two coordinate minima
// suffice; the source ID itself is the last tiebreak in both paths.
struct Corner {
    F x=std::numeric_limits<F>::infinity(),y=x;
    void add(F u,F v,D){x=min(x,u);y=min(y,v);}
    int compare(const Corner& b)const noexcept{
        if(x!=b.x)return x<b.x?-1:1;
        return (y>b.y)-(y<b.y);
    }
};

template<class Value>struct OrderedNames {
    L maximum=0,limit=0,count=0,spills=0;
    bool dense=false,external=false;
    vector<Value> score;
    vector<I> number;
    std::unordered_map<L,I> slots;
    Column all;
    // A compact direct index has its own bounded lease. One half covers
    // all keys, the other half the forward and inverse permutations.
    explicit OrderedNames(L highest,L capacity,L per_half=0):maximum(highest),limit(capacity),
        dense(highest<max(capacity,per_half/L(max(sizeof(Value),2*sizeof(I))))){
        require(highest>=0&&capacity>0,"empty numbering domain");
        if(dense)score.resize(size_t(highest+1));
    }
    void see(L id,F x,F y,D weight){
        if(external)return;
        if(dense){score[id].add(x,y,weight);return;}
        auto [p,new_id]=slots.emplace(id,I(score.size()));
        if(new_id){
            if(L(score.size())>=limit){
                external=true;
                vector<Value>().swap(score);std::unordered_map<L,I>().swap(slots);
                return;
            }
            score.push_back(Value{});
        }
        score[p->second].add(x,y,weight);
    }
    // For a sparse ID namespace we must break equality by ID not by its
    // insertion position in the dictionary. Only observed labels occur.
    template<class Fn>void rank(Fn publish){
        vector<L> labels;
        if(!dense){labels.resize(slots.size());for(auto& p:slots)labels[p.second]=p.first;}
        vector<I> order;order.reserve(score.size());
        for(I i=0;i<I(score.size());++i)if(std::isfinite(score[i].x))order.push_back(i);
        auto name=[&](I k){return dense?L(k):labels[k];};
        std::sort(order.begin(),order.end(),[&](I a,I b){
            const int c=score[a].compare(score[b]);return c?c<0:name(a)<name(b);
        });
        count=L(order.size());number.resize(score.size(),-1);
        for(I j=0;j<count;++j){number[order[j]]=j;publish(name(order[j]),j);}
        vector<Value>().swap(score);
    }
    template<class Produce,class Publish>
    void complete(Arena& temp,L source,L blocks,Produce produce,Publish publish){
        if(!external){rank(publish);return;}
        // A giant namespace is inverted through consecutive slices of one
        // file. It is never used as an allocation size or a float label.
        all.create(temp,source,4);Arena::Scope scope(temp);
        Runs<Priority> order(temp,source,blocks);
        Column ordinals;ordinals.create(temp,source,4);
        {
            Runs<Token> grouped(temp,source,blocks);
            produce([&](Token t){grouped.add(t);});
            grouped.finish();spills+=grouped.runs();
            Column::Buffer<I> out(ordinals);
            Priority p{{},-1,0,0};I seen=0;
            grouped.visit([&](const Token& t){
                if(p.name!=t.name){if(p.n)order.add(p);p=Priority{{},t.name,seen,0};}
                p.sum.add(t.x,t.y,t.weight);++p.n;out.append(t.ordinal);++seen;
            });
            if(p.n)order.add(p);
            out.finish(seen);
        }
        order.finish();spills+=order.runs();
        Runs<Ordinal> inverse(temp,source,blocks);
        vector<I> buffer(min(row_block,source));
        order.visit([&](const Priority& p){
            const I label=I(count++);publish(p.name,label);
            for(L j=0;j<p.n;j+=row_block){
                const L n=min(row_block,p.n-j);
                ordinals.read(buffer.data(),L(p.first)+j,n);
                for(L i=0;i<n;++i)inverse.add({buffer[i],label});
            }
        });
        inverse.finish();spills+=inverse.runs();
        Column::Buffer<I> result(all);L at=0;
        inverse.visit([&](Ordinal t){
            require(t.row>=at&&t.row<source,"invalid name permutation");
            while(at<t.row){result.append(-1);++at;}
            result.append(t.code);++at;
        });
        while(at<source){result.append(-1);++at;}
        result.finish(source);
    }
    struct Read {
        const OrderedNames& owner;
        vector<I> values;
        explicit Read(const OrderedNames& m):owner(m){}
        void page(L start,L size){
            if(owner.external){values.resize(size);owner.all.read(values.data(),start,size);}
        }
        I at(L id,L within)const{
            if(owner.external)return values[within];
            return owner.number[owner.dense?I(id):owner.slots.at(id)];
        }
    };
};

using Numbered=OrderedNames<Sum>;
using LabelOrder=OrderedNames<Corner>;

// Four pairs of opposite support directions give up to eight actual
// observations. A single sufficiently large triangle certifies that no
// direction can have the small projected energy of a collinear field.
struct Triangle {
    std::array<XY,8> support{};
    std::array<D,8> top{};
    D extent=0;
    Triangle(){top.fill(-std::numeric_limits<D>::infinity());}
    void see(XY p){
        const D u[]={p.x,-p.x,p.y,-p.y,p.x+p.y,-p.x-p.y,p.x-p.y,p.y-p.x};
        for(I k=0;k<8;++k)if(u[k]>top[k]){top[k]=u[k];support[k]=p;}
        extent=max(extent,max(p.x,p.y));
    }
    void test(Field& field)const{
        const D n=D(field.n),u=std::numeric_limits<D>::epsilon();
        field.area_limit=32./std::sqrt(n)+128.*u;
        if(extent<std::sqrt(std::numeric_limits<D>::min())||
           extent>std::sqrt(std::numeric_limits<D>::max()/n)/4.)return;
        for(auto a:support)for(auto b:support)for(auto c:support){
            const D x=a.x/extent,y=a.y/extent;
            D area=(b.x/extent-x)*(c.y/extent-y)-(b.y/extent-y)*(c.x/extent-x);
            field.area=max(field.area,std::abs(area));
        }
    }
};
} // namespace septum_stream
