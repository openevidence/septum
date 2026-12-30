#pragma once
#include "stream_columns.hpp"

namespace septum_stream {
struct CellCursor {
    const Column& starts;
    vector<I> page;
    L lo=0,hi=0,cell=-1,next=0;
    explicit CellCursor(const Field& f):starts(f.cells),page(min(row_block,f.cells.n)){}
    L offset(L j){
        if(j<lo||j>=hi){lo=j;hi=min(starts.n,j+L(page.size()));starts.read(page.data(),j,hi-lo);}
        return page[j-lo];
    }
    // Lookup a new row by binary search, then walk the adjacent cells.
    void seek(L row){
        L a=0,b=starts.n-1;
        while(b-a>1){L c=a+(b-a)/2;I n;starts.read(&n,c,1);if(n<=row)a=c;else b=c;}
        cell=a;next=offset(b);
    }
    L at(L row){
        if(row>=next){
            if(cell<0&&row>0)seek(row);
            while(row>=next){++cell;require(cell+1<starts.n,"missing cell offset");next=offset(cell+1);}
        }
        return cell;
    }
};

enum Columns : U {
    ord=1,xy=2,layer=4,genes=8,nuclei=16,weights=32,all=63
};
struct Window {
    const Field& f;
    vector<B> coords,layers,codes,sites;
    vector<I> order;
    vector<U> weight;
    explicit Window(const Field& field):f(field){}
    void load(L start,L n,U use){
        auto read=[&](const Column& c,vector<B>& data){data.resize(n*c.bytes);if(c)c.read(data.data(),start,n);};
        if(use&ord){order.resize(n);f.order.read(order.data(),start,n);}
        if(use&xy)read(f.coords,coords);
        if(use&layer)read(f.layers,layers);
        if(use&genes)read(f.gene,codes);
        if(use&nuclei)read(f.nucleus,sites);
        if((use&weights)&&f.weight){weight.resize(n);f.weight.read(weight.data(),start,n);}
    }
    std::pair<F,F> position(L j,L cell)const noexcept{
        return f.grid.decode(cell,load_code(coords.data()+j*f.coords.bytes,f.coords.bytes));
    }
    D z(L j)const noexcept{
        return f.layers?f.grid.z.decode(load_code(layers.data()+j*f.layers.bytes,f.layers.bytes)):0.;
    }
    I gene(L j)const noexcept{return I(load_code(codes.data()+j*f.gene.bytes,f.gene.bytes));}
    I nucleus(L j)const noexcept{return f.nucleus?I(load_code(sites.data()+j*f.nucleus.bytes,f.nucleus.bytes))-1:-1;}
    U units(L j)const noexcept{return f.weight?weight[j]:1;}
    D mass(L j)const noexcept{return f.weight?D(weight[j])/Mass::scale:1.;}
};
} // namespace septum_stream
