#pragma once
#include "stream_residual.hpp"

namespace septum_stream::cut {
constexpr I idle=-2,end=-1;
constexpr B root=4,loose=5,unset=6;

// On the base grid an undirected link costs beta. Store only its residual
// capacity in the positive coordinate direction. At coarser scales link
// costs differ, so the two residuals are stored explicitly.
template<class T>struct Vertex {
    static constexpr bool base=!std::is_same_v<T,Whole>;
    using Mass=std::conditional_t<std::is_same_v<T,B>,S,std::conditional_t<base,I,L>>;
    using Arc=std::conditional_t<base,S,I>;
    I next,level;
    Mass e;
    Arc cap[base?2:4];
    B links,node;
    void reset(Mass value){
        *this={};next=idle;e=value;set((e>0)-(e<0),e?root:unset);
    }
    I rank()const noexcept{return level;}
    void rank(I v)noexcept{level=v;}
    Mass excess()const noexcept{return e;}
    bool drain(I f)noexcept{e-=f;return !e;}
    I forward(I k)const noexcept{return cap[k];}
    void change_flow(I k,I amount)noexcept{cap[k]+=amount;}
    I side()const noexcept{return I(node>>3)-1;}
    I parent()const noexcept{return I(node&7);}
    void set(I sign,I p)noexcept{node=B((sign+1)*8+p);}
    void change(I p)noexcept{node=B((node&~7)|p);}
    bool present(I d)const noexcept{return (links&(16<<d))!=0;}
    bool active(I d)const noexcept{return (links&(1<<d))!=0;}
    void open(I d)noexcept{links|=B(1<<d);}
    void link(I d,I amount,I sent,bool sealed){
        if(!amount)return;
        links|=B(16<<d);if(!sealed)open(d);
        if constexpr(base){if(!(d&1))cap[d>>1]=Arc(amount-sent);}
        else cap[d]=amount-sent;
    }
};
static_assert(sizeof(Vertex<B>)==16);

// A root has depth zero. Every other node has zero terminal mass, even
// while it awaits a replacement parent. The same signed word therefore
// stores the entire depth or the entire excess without a precision change.
// For an ordinary pixel only the two positive-axis arcs need a capacity;
// their complements are 2*beta minus that same word. An unused value
// distinguishes an absent arc from a sealed, saturated arc during joins.
struct Pixel {
    using Mass=S;
    static constexpr bool base=true;
    static constexpr I arc_bits=(std::numeric_limits<U>::digits-5-4)/2;
    static constexpr I absent=(1<<arc_bits)-1;
    static constexpr bool fits(I beta){return 2*L(beta)<absent;}
    I next,state;
    U east:arc_bits,south:arc_bits,node:5,live:4;
    I side()const noexcept{return I(node>>3)-1;}
    I parent()const noexcept{return I(node&7);}
    void set(I sign,I p)noexcept{node=U((sign+1)*8+p);}
    void change(I p)noexcept{node=(node&~7u)|U(p);}
    void reset(Mass e)noexcept{
        next=idle;state=e;east=south=absent;live=0;set((e>0)-(e<0),e?root:unset);
    }
    I rank()const noexcept{return parent()==root?0:state;}
    void rank(I v)noexcept{state=v;}
    Mass excess()const noexcept{return parent()==root?S(state):S(0);}
    bool drain(I f)noexcept{state-=f;return !state;}
    I forward(I k)const noexcept{return k?I(south):I(east);}
    void change_flow(I k,I amount)noexcept{
        if(k)south=U(I(south)+amount);else east=U(I(east)+amount);
    }
    bool active(I d)const noexcept{return (live&(1u<<d))!=0;}
    bool present(I d)const noexcept{return d&1?active(d):forward(d>>1)!=absent;}
    void open(I d)noexcept{live|=1u<<d;}
    void link(I d,I amount,I sent,bool sealed){
        if(!amount)return;
        if(!sealed)open(d);
        if(!d)east=U(amount-sent);else if(d==2)south=U(amount-sent);
    }
};
static_assert(sizeof(Pixel)==3*sizeof(I));


// The front is a FIFO of vertices, not edges. Orphan repair is a LIFO of
// vertices with the same side but no legal parent. A canceled root or a
// tight parent arc can detach one vertex exactly once before repair.
template<class Access,I Degree=4>struct Forest {
    static constexpr I root=Degree,loose=Degree+1,unset=Degree+2;
    I peer(I i,I d){
        if constexpr(Degree==4)return i+step[d];
        else return grid.see(i).peer(i,d);
    }
    using V=typename Access::Node;
    Access& grid;
    const I step[4],twice;
    Orphans& todo;
    Activity& stats;
    I front=end,back=end;
    Forest(Access& table,I width,I beta,Orphans& unlinked):grid(table),step{1,-1,width,-width},
        twice(2*beta),todo(unlinked),stats(todo.stats){}
    void push(I i){
        if(grid.see(i).next!=idle)return;
        if(back==end)front=i;else grid.edit(back).next=i;
        back=i;grid.edit(i).next=end;
    }
    I pop(){
        I i=front;auto& a=grid.edit(i);front=a.next;a.next=idle;
        if(front==end)back=end;
        return i;
    }
    I capacity(I i,I d,I side){
        if constexpr(V::base){
            const I j=(d&1)?peer(i,d):i;
            I p=grid.see(j).forward(d>>1);
            return bool(d&1)==(side<0)?p:twice-p;
        }else return side>0?grid.see(i).cap[d]:grid.see(peer(i,d)).cap[d^1];
    }
    void move(I i,I d,I amount){
        if constexpr(V::base){
            if(d&1)grid.edit(peer(i,d)).change_flow(d>>1,amount);
            else grid.edit(i).change_flow(d>>1,-amount);
        }else{
            grid.edit(i).cap[d]-=amount;
            grid.edit(peer(i,d)).cap[d^1]+=amount;
        }
    }
    void detach(I i){grid.edit(i).change(loose);todo.push(i);}
    void repair(){
        while(todo.n){
            const I i=todo.pop();++stats.repairs;
            const auto a=grid.see(i);const I s=a.side();I best=a.rank(),p=loose;
            for(I d=0;d<Degree&&best;++d){
                if(!a.active(d)||!capacity(i,d,-s))continue;
                const auto& q=grid.see(peer(i,d));
                if(q.side()==s&&q.rank()<best){best=q.rank();p=d;}
            }
            if(p!=loose){grid.edit(i).change(p);continue;}
            grid.edit(i).set(0,unset);++stats.drop;
            for(I d=0;d<Degree;++d){
                if(!a.active(d))continue;
                const I j=peer(i,d);const auto b=grid.see(j);const I other=b.side();
                if(other==s&&b.parent()==(d^1))detach(j);
                if(other&&capacity(j,d^1,other)>0)push(j);
            }
        }
    }
    I margin(I i,I sign,I room){
        for(;;){
            const auto& a=grid.see(i);I d=a.parent();
            if(d==root)return I(min<L>(room,sign*L(a.excess())));
            check(d<Degree);room=min(room,capacity(i,d,-sign));i=peer(i,d);
        }
    }
    void through(I i,I s,I f){
        for(;;){
            const I d=grid.see(i).parent();
            if(d==root){auto& q=grid.edit(i);if(q.drain(f*s))detach(i);return;}
            move(i,d,-s*f);if(!capacity(i,d,-s))detach(i);i=peer(i,d);
        }
    }
    void send(I i,I d){
        I j=peer(i,d),f=margin(j,-1,margin(i,1,capacity(i,d,1)));check(f>0);
        move(i,d,f);through(i,1,f);through(j,-1,f);
        ++stats.augments;stats.cancel+=f;repair();
    }
    void settle(){
        while(front!=end){
            I i=pop();++stats.visits;const auto a=grid.see(i);I s=a.side();
            if(!s)continue;
            for(I d=0;d<Degree;++d){
                if(!a.active(d)||!capacity(i,d,s))continue;
                I j=peer(i,d);I b=grid.see(j).side();
                if(!b){
                    check(a.rank()<INT32_MAX);
                    auto& v=grid.edit(j);v.set(s,d^1);v.rank(a.rank()+1);push(j);
                }else if(s!=b){
                    if(s>0)send(i,d);else send(j,d^1);
                    if(grid.see(i).side())push(i);
                    break;
                }
            }
        }
        check(back==end&&todo.n==0);
    }
    void expose(I i,I d){
        auto a=grid.see(i);if(!a.present(d))return;
        I j=peer(i,d);const auto b=grid.see(j);
        // Every seam is opened from its positive coordinate owner.
        check(!(d&1)&&!a.active(d)&&!b.active(d^1));
        grid.edit(i).open(d);grid.edit(j).open(d^1);++stats.joins;
        if(a.side()!=b.side()){if(a.side())push(i);if(b.side())push(j);}
    }
};

// Circulation clockwise around a four-cycle. The composition of the four
// projections has the form clip(x+sum(p),lo,hi). Start at a fixed point.
template<class W>using Four=array<W,4>;
template<class W>inline Four<W> route(const Four<W>&p,const Four<W>&c){
    W total=p[0]+p[1]+p[2]+p[3];
    W f=total>=0?c[3]:-c[3];
    for(I i=0;i<4;++i)f=std::clamp(f+p[i],-c[i],c[i]);
    Four<W> x;
    for(I i=0;i<4;++i)x[i]=f=std::clamp(f+p[i],-c[i],c[i]);
    return x;
}
template<class W>inline Four<W> cycle(const Four<W>&p,const Four<W>&c){
    Four<W> y={p[0],p[3],p[2],p[1]},v={c[3],c[2],c[1],c[0]};
    Four<W> a=route(p,c),b=route(y,v),x;
    // Rounding the same way on every edge preserves all integral difference
    // constraints on the signs of the residuals. C++20 arithmetic shift.
    for(I i=0;i<4;++i)x[i]=(a[i]-b[3-i])>>1;
    return x;
}
template<class W>inline void certify_cycle(const Four<W>&p,const Four<W>&c,const Four<W>&x){
    W gain=0,dual=0;
    for(I i=0;i<4;++i){
        check(-c[i]<=x[i]&&x[i]<=c[i]);
        dual+=max<W>(0,p[i]+x[(i+3)&3]-x[i]);
    }
    for(I m=1;m<16;++m){
        W q=0;
        for(I i=0;i<4;++i){I a=(m>>i)&1,b=(m>>((i+1)&3))&1;q+=p[i]*a-c[i]*(a^b);}
        gain=max(gain,q);
    }
    check(dual==gain);
}
} // namespace septum_stream::cut
