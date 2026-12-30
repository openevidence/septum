#pragma once
#include <pybind11/numpy.h>
#include "stream_disk.hpp"

namespace septum_stream::disk {
namespace py=pybind11;
// Keep the scalar likelihood fit, and in particular its transcendental
// functions and reductions, identical to the array implementation.
inline py::tuple records(const Result& v){
    L n=v.data.n;py::array_t<L> row(n),col(n);
    py::array_t<D> occupied(n),a(n),b(n);
    vector<Evidence> part(min(n,row_block));
    for(L j=0;j<n;j+=row_block){
        L m=min(n-j,row_block);v.data.read(part.data(),j,m);
        for(L i=0;i<m;++i){
            auto p=part[i];row.mutable_data()[j+i]=p.row;col.mutable_data()[j+i]=p.col;
            occupied.mutable_data()[j+i]=p.occupancy;
            a.mutable_data()[j+i]=p.x;b.mutable_data()[j+i]=p.y;
        }
    }
    return py::make_tuple(row,col,occupied,a,b);
}
} // namespace septum_stream::disk
