#pragma once
#include "stream_domain.hpp"

namespace septum_stream::near {
struct Budget {
    L directory=56LL<<20,values=224LL<<20,bands=48LL<<20,readers=40LL<<20;
    L packet=4096;
};
struct Numbers {
    L scale=0,boxes=0,candidates=0,spilled=0,oversize=0,largest=0;
    bool external=false;
};
struct Hit {
    D distance=std::numeric_limits<D>::infinity();I id=-1;
    bool before(Hit b)const noexcept{return distance<b.distance||(distance==b.distance&&id<b.id);}
};
// A molecule of a given nucleus belongs to that nucleus, even when a
// different one has points at zero distance. Otherwise compare the true
// minima first, then their label ordinals; never compare rounded outputs.
template<bool Two>struct Best {
    Hit first,next;
    const I given;
    explicit Best(I owner):given(owner){if(owner>=0)first={0.,owner};}
    Hit limit(I uniform=-1)const noexcept{
        if constexpr(!Two)return first;
        return uniform>=0&&uniform==first.id?first:next;
    }
    void offer(Hit v)noexcept{
        if constexpr(!Two){if(v.before(first))first=v;return;}
        if(v.id==first.id){if(v.before(first))first=v;return;}
        if(v.before(next)){
            next=v;
            if(given<0&&next.before(first))std::swap(first,next);
        }
    }
};
struct Reply {F first,second;I id,other;};
inline Reply pack(const Best<true>& r)noexcept{
    return {F(r.first.distance),F(r.next.distance),r.first.id,r.next.id};
}

template<int Dim>struct Point {F v[Dim];I id;};
template<int Dim>struct Box {
    F lo[Dim]{},hi[Dim]{};
    // Empty, single label (bitwise complement), or the least of several.
    I key=INT32_MIN,end=0;
    bool empty()const noexcept{return key==INT32_MIN;}
    I least()const noexcept{return key<0?~key:key;}
    I only()const noexcept{return key<0?~key:-1;}
    void merge(I mark,const F* a,const F* b)noexcept{
        if(empty()){
            key=mark;for(int k=0;k<Dim;++k){lo[k]=a[k];hi[k]=b[k];}
        }else{
            if(mark!=key)key=min(least(),mark<0?~mark:mark);
            for(int k=0;k<Dim;++k){lo[k]=min(lo[k],a[k]);hi[k]=max(hi[k],b[k]);}
        }
    }
    void put(const Point<Dim>& p)noexcept{merge(~p.id,p.v,p.v);}
    void put(const Box& p)noexcept{if(!p.empty())merge(p.key,p.lo,p.hi);}
    template<int Axes>Hit bound(const D* p)const noexcept{
        D d=0.;
        for(int k=0;k<Axes;++k){
            D gap=max(0.,max(D(lo[k])-p[k],p[k]-D(hi[k])));d+=gap*gap;
        }
        return {d,least()};
    }
};
struct Strip {
    vector<F> left,right;
    static constexpr F inf=std::numeric_limits<F>::infinity();
    explicit Strip(L n):left(n+1,-inf),right(n+1,inf){}
    void include(L at,F lo,F hi)noexcept{
        left[at+1]=max(left[at+1],hi);right[at]=min(right[at],lo);
    }
    void finish(){
        for(L i=1;i<L(left.size());++i)left[i]=max(left[i],left[i-1]);
        for(L i=L(right.size())-1;i>0;--i)right[i-1]=min(right[i-1],right[i]);
    }
    D beyond(L at,D v)const noexcept{return min(v-D(left[at]),D(right[at+1])-v);}
};
template<int Dim>struct Level {
    const L rows,cols;
    vector<Box<Dim>> boxes;
    Strip x,y;
    Level(L h,L w):rows(h),cols(w),boxes(h*w),x(w),y(h){}
    void finish(Level* parent){
        for(L i=0;i<rows;++i)for(L j=0;j<cols;++j){
            const auto& t=boxes[i*cols+j];if(t.empty())continue;
            x.include(j,t.lo[0],t.hi[0]);y.include(i,t.lo[1],t.hi[1]);
            if(parent)parent->boxes[(i/2)*parent->cols+j/2].put(t);
        }
        x.finish();y.finish();
    }
    L start(L k)const noexcept{return k?boxes[k-1].end:0;}
};

// The nuclear column always stores ordinal+1; zero means no seed. A
// restricted or reconstituted support may use a separate column of that
// same form, without mutating the physical observations.
struct Codes {
    const Column& names;
    vector<B> buffer;
    explicit Codes(const Column& src):names(src),buffer(min(names.n,row_block)*names.bytes){}
    void read(L lo,L n){names.read(buffer.data(),lo,n);}
    I operator[](L i)const noexcept{return names?I(load_code(buffer.data()+i*names.bytes,names.bytes))-1:-1;}
};
inline L div_up(L n,L width)noexcept{return 1+(n-1)/width;}

template<int Dim>struct Atlas {
    using P=Point<Dim>;
    using Region=Level<Dim>;
    const Field& f;
    const Column names;
    const D depth;
    const Budget cap;
    const I nt;
    Numbers work;
    vector<Region> hierarchy;
    Column disk;
    Raw<P> data;
    vector<B> linear;
    L stride=1;
    static constexpr L leaf=max<L>(1,64/L(sizeof(P)));
    Atlas(const Field& field,const Column& seed,D height,Arena& temp,const vector<int>& files,Team& team,
          Budget room={}):f(field),names(seed),depth(height),cap(room),nt(team.size()){
        require((Dim==2||(Dim==3&&depth>0.&&f.layers))&&seed.n==f.n&&(!seed||seed.bytes==2||seed.bytes==4)&&
                L(files.size())>=nt&&cap.packet>0,"invalid candidate source");
        L h,w;
        for(;;){
            h=div_up(f.grid.ny,stride);w=div_up(f.grid.nx,stride);
            L bytes=0;
            for(L i=h,j=w;;i=div_up(i,2),j=div_up(j,2)){
                bytes+=i*j*L(sizeof(Box<Dim>))+(i+j+2)*8;
                if(i==1&&j==1)break;
            }
            if(bytes<=cap.directory||(h==1&&w==1))break;
            stride*=2;
        }
        work.scale=stride;
        for(;;){
            hierarchy.emplace_back(h,w);work.boxes+=h*w;
            if(h==1&&w==1)break;
            h=div_up(h,2);w=div_up(w,2);
        }
        census(team);
        if(!work.candidates)return;
        if(work.candidates<=cap.values/L(sizeof(P)))data=local_array<P>(work.candidates);
        else{disk.create(temp,work.candidates,sizeof(P));work.external=true;}
        build(team,files);
        for(L i=0;i<L(hierarchy.size());++i)
            hierarchy[i].finish(i+1<L(hierarchy.size())?&hierarchy[i+1]:nullptr);
    }
    L mark(L row)const{
        const L index=min(f.grid.ny,row*stride)*f.grid.nx;
        I first;f.cells.read(&first,index,1);return first;
    }
    void census(Team& team){
        auto& base=hierarchy[0];
        team.each(base.rows,[&](L a,L b,int){
            CellCursor cell(f);Codes code(names);
            for(L i=a;i<b;++i){
                L stop=mark(i+1);
                for(L j=mark(i);j<stop;j+=row_block){
                    L n=min(row_block,stop-j);code.read(j,n);
                    for(L k=0;k<n;++k)if(code[k]>=0){
                        L x=(cell.at(j+k)%f.grid.nx)/stride;
                        ++base.boxes[i*base.cols+x].end;
                    }
                }
            }
        });
        for(auto& t:base.boxes){
            work.largest=max(work.largest,L(t.end));work.candidates+=t.end;
            require(work.candidates<=f.n,"duplicate seeds");t.end=I(work.candidates);
        }
        linear.assign(base.boxes.size(),B(0));
    }
    static int next(int axis)noexcept{return axis+1==Dim?0:axis+1;}
    static void divide(P* points,L n,int axis){
        if(n<=leaf)return;
        L k=n/2;
        std::nth_element(points,points+k,points+n,[=](const P& p,const P& q){return p.v[axis]<q.v[axis];});
        divide(points,k,next(axis));divide(points+k+1,n-k-1,next(axis));
    }
    static P coordinate(F x,F y,D z,D height,I id)noexcept{
        P p;p.v[0]=x;p.v[1]=y;p.id=id;
        if constexpr(Dim==3)p.v[2]=F(z*height);
        return p;
    }
    void build(Team& team,const vector<int>& files){
        auto& base=hierarchy[0];
        vector<L> spilled(nt),huge(nt);
        team.each(base.rows,[&](L a,L b,int worker){
            Arena scratch(files[worker]);CellCursor cell(f);Window reader(f);Codes code(names);
            vector<I> offset(base.cols);
            const L room=cap.bands/nt/2,chunk=max<L>(1,min(row_block,room/L(sizeof(P))));
            vector<P> pages;
            for(L i=a;i<b;++i){
                Arena::Scope within(scratch);
                L first=i*base.cols,lo=base.start(first),hi=base.start(first+base.cols);
                if(hi==lo)continue;
                for(L x=0;x<base.cols;++x)offset[x]=I(base.start(first+x));
                std::unique_ptr<Paged<P>> buffered;
                P* local=data?data.get()+lo:nullptr;
                if(!local){
                    buffered=std::make_unique<Paged<P>>(scratch,hi-lo,room,nullptr,false);
                    local=buffered->data();spilled[worker]+=!buffered->direct;
                }
                L stop=mark(i+1);
                for(L j=mark(i);j<stop;j+=row_block){
                    L n=min(row_block,stop-j);code.read(j,n);reader.load(j,n,xy|(Dim==3?U(layer):0u));
                    for(L k=0;k<n;++k){
                        I id=code[k];if(id<0)continue;
                        L slot=cell.at(j+k),x=slot%f.grid.nx/stride,idx=offset[x]++;
                        auto [px,py]=reader.position(k,slot);
                        P v=coordinate(px,py,Dim==3?reader.z(k):0.,depth,id);
                        auto& t=base.boxes[first+x];require(idx<t.end,"incomplete seed census");
                        t.put(v);
                        if(local)local[idx-lo]=v;else (*buffered)[idx-lo]=v;
                    }
                }
                for(L x=0;x<base.cols;++x){
                    L key=first+x,start=base.start(key),end=base.boxes[key].end,m=end-start;
                    require(offset[x]==end,"incomplete seed band");if(!m)continue;
                    if(local)divide(local+(start-lo),m,0);
                    else if(m<=room/L(sizeof(P))){
                        pages.resize(m);
                        for(L t=0;t<m;++t)pages[t]=(*buffered)[start-lo+t];
                        divide(pages.data(),m,0);disk.write(pages.data(),start,m);
                    }else{
                        linear[key]=1;++huge[worker];pages.resize(chunk);
                        for(L l=start;l<end;l+=chunk){
                            L n=min(chunk,end-l);
                            for(L t=0;t<n;++t)pages[t]=(*buffered)[l-lo+t];
                            disk.write(pages.data(),l,n);
                        }
                    }
                }
                if(!data&&local)disk.write(local,lo,hi-lo);
            }
        });
        for(I i=0;i<nt;++i){work.spilled+=spilled[i];work.oversize+=huge[i];}
    }
    struct Read {
        const Atlas& tree;
        std::unique_ptr<ReadCache> cache;
        explicit Read(const Atlas& a):tree(a){
            if(a.disk)cache=std::make_unique<ReadCache>(a.disk,max<L>(1,a.cap.readers/a.nt/4096),4096);
        }
        P point(L i)const{return tree.data?tree.data[i]:load_word<P>(cache->get(i));}
    };
    template<int Axes,bool Two>struct Query {
        const Read& read;
        const L skip;
        D q[Axes];
        Best<Two> best;
        Query(const Read& r,const F* pos,I given=-1,L excluded=-1):read(r),skip(excluded),best(given){
            for(int k=0;k<Axes;++k)q[k]=D(pos[k]);
        }
        void consider(P p,L idx){
            if(idx==skip||p.id==best.given)return;
            D value=0.;
            for(int d=0;d<Axes;++d){D delta=D(p.v[d])-q[d];value+=delta*delta;}
            best.offer({value,p.id});
        }
        void scan(L left,L right){for(L j=left;j<right;++j)consider(read.point(j),j);}
        void visit(L left,L right,int axis){
            L n=right-left;
            if(n<=leaf){scan(left,right);return;}
            L mid=left+n/2;auto p=read.point(mid);consider(p,mid);
            D delta=axis<Axes?D(p.v[axis])-q[axis]:0.;
            if(delta>=0.){
                visit(left,mid,next(axis));if(delta*delta<=best.limit().distance)visit(mid+1,right,next(axis));
            }else{
                visit(mid+1,right,next(axis));if(delta*delta<=best.limit().distance)visit(left,mid,next(axis));
            }
        }
        void group(L j){
            const auto& tree=read.tree;auto& base=tree.hierarchy[0];const auto& t=base.boxes[j];
            if(t.empty()||!t.template bound<Axes>(q).before(best.limit(t.only())))return;
            L lo=base.start(j);
            if(tree.linear[j])scan(lo,t.end);else visit(lo,t.end,0);
        }
        void descend(L x,L y,L level,L skip_child){
            const auto& grid=read.tree.hierarchy[level];
            struct Item {Hit score;L at;};
            Item list[4];int n=0;
            for(L r=y*2;r<min(y*2+2,grid.rows);++r){
                for(L c=x*2;c<min(x*2+2,grid.cols);++c){
                    L k=r*grid.cols+c;
                    if(k==skip_child)continue;
                    const auto& b=grid.boxes[k];if(b.empty())continue;
                    Hit v=b.template bound<Axes>(q);
                    if(!v.before(best.limit(b.only())))continue;
                    int j=n++;
                    while(j&&v.before(list[j-1].score)){list[j]=list[j-1];--j;}
                    list[j]={v,k};
                }
            }
            for(int i=0;i<n;++i){
                L k=list[i].at;
                if(!list[i].score.before(best.limit(grid.boxes[k].only())))continue;
                if(level)descend(k%grid.cols,k/grid.cols,level-1,-1);
                else group(k);
            }
        }
        void ascend(L x,L y){
            const auto& tree=read.tree;
            if(!tree.work.candidates)return;
            group(y*tree.hierarchy[0].cols+x);
            for(L j=0;j+1<L(tree.hierarchy.size());++j){
                const auto& grid=tree.hierarchy[j];
                const D gap=min(grid.x.beyond(x,q[0]),grid.y.beyond(y,q[1]));
                if(gap>0.&&gap*gap>best.limit().distance)break;
                L k=y*grid.cols+x;x/=2;y/=2;descend(x,y,j,k);
            }
        }
    };
    // Self-exclusion needs no inverse permutation. Its two outputs are
    // counts, so use each of the indexed points in turn as the query.
    std::pair<L,L> compare(Team& team)const{
        vector<std::pair<L,L>> all(nt);
        auto& base=hierarchy[0];
        team.each(work.candidates,[&](L lo,L hi,int worker){
            Read view(*this);L flat=0,tall=0;
            auto it=std::upper_bound(base.boxes.begin(),base.boxes.end(),lo,
                         [](L i,const Box<Dim>& b){return i<b.end;});
            for(L i=lo;i<hi;++i){
                while(i>=it->end)++it;
                L k=it-base.boxes.begin(),x=k%base.cols,y=k/base.cols;
                auto p=view.point(i);
                Query<2,false> xy(view,p.v,-1,i);xy.ascend(x,y);flat+=xy.best.first.id==p.id;
                if constexpr(Dim==3){
                    Query<3,false> xyz(view,p.v,-1,i);xyz.ascend(x,y);tall+=xyz.best.first.id==p.id;
                }
            }
            all[worker]={flat,Dim==3?tall:flat};
        });
        L a=0,b=0;for(auto [x,y]:all){a+=x;b+=y;}return {a,b};
    }
    Hit nearest(const Read& view,const F* pos)const{
        Query<Dim,false> q(view,pos);
        L k=f.grid.cell(pos[0],pos[1]);
        q.ascend(k%f.grid.nx/stride,k/f.grid.nx/stride);
        return q.best.first;
    }
    template<class Visibility,class Consume>void assign(Team& team,Visibility visible,Consume consume)const{
        team.each(f.n,[&](L lo,L hi,int worker){
            CellCursor cell(f);Codes labels(names);Window reader(f);Read view(*this);
            L len=min({hi-lo,cap.packet,row_block});
            vector<B> flags(len);vector<Reply> out(len);
            for(L i=lo;i<hi;i+=len){
                L n=min(len,hi-i);labels.read(i,n);reader.load(i,n,xy|(Dim==3?U(layer):0u));
                visible(worker,i,n,flags.data());
                for(L j=0;j<n;++j){
                    I given=labels[j];
                    if(!flags[j]){out[j]=pack(Best<true>(given));continue;}
                    L k=cell.at(i+j);auto [x,y]=reader.position(j,k);
                    P p=coordinate(x,y,Dim==3?reader.z(j):0.,depth,given);
                    Query<Dim,true> q(view,p.v,given);
                    q.ascend(k%f.grid.nx/stride,k/f.grid.nx/stride);
                    out[j]=pack(q.best);
                }
                consume(worker,i,n,out.data());
            }
        });
    }
};
} // namespace septum_stream::near
