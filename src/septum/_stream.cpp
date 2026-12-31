// The file implementation uses the same scalar decisions as solver.py.
// Only columns, working sets, and the physical kernels live in this module.
#include <pybind11/stl.h>
#include <pybind11/numpy.h>
#include "stream_prior.hpp"

namespace septum_stream::atlas {
namespace py=pybind11;
using Unlocked=py::call_guard<py::gil_scoped_release>;
template<class T>auto start(std::array<int,24> f,vector<int> private_files,L n,bool long_gene,bool long_prior,I nt,
                            py::object straight){
    Input data{f[0],f[1],f[2],f[3],f[4],f[5],long_gene,long_prior,n};
    OutputColumns columns{f[6],f[7],f[8],f[9],f[10],f[11],f[12],f[13]};
    Storage storage{f[14],f[15],f[16],f[17],f[18],f[19],f[20],f[21]};
    Files only;
    for(L i=6;i<L(f.size());++i)only.check(f[i],0);
    for(int fd:private_files)only.check(fd,0);
    auto job=make_shared<Job>(storage,nt,std::move(private_files));
    {
        py::gil_scoped_release off;
        job->start<T>(data,columns,[&](const Compiler& view){
            Writer<D> x(f[22]),y(f[23]);
            view.geo.each<T>(view.files,0,view.geo.n,[&](L,XY p,bool keep){if(keep){x.append(p.x);y.append(p.y);}});
            x.finish(view.field.n);y.finish(view.field.n);
            py::gil_scoped_acquire lock;return straight(view.field.n).cast<bool>();
        });
    }
    return std::make_pair(job,job->active()?make_shared<Frame>(job):FieldRef{});
}
Cover copy_mask(Session job,File target,py::array_t<bool,py::array::c_style> data){
    require(data.ndim()==2,"an exclusion mask is planar");
    auto q=make_shared<Mask>(target,job->shared,data.shape(0),data.shape(1),1);
    const bool* src=data.data();
    py::gil_scoped_release off;
    q->pack([&](B* dst,L at,L n){for(L i=0;i<n;++i)dst[i]=B(src[i+at]);});return q;
}
// Error-free addition leaves the discarded low bits as a second value.
// Inserting from least to most significant maintains a non-overlapping
// expansion; pass just those limbs to math.fsum for its final rounding.
struct Terms {
    vector<D> parts;
    void add(D x){
        size_t n=0;
        for(D y:parts){
            if(std::abs(x)<std::abs(y))std::swap(x,y);
            D high=x+y,low=y-(high-x);
            if(low)parts[n++]=low;
            x=high;
        }
        parts.resize(n);
        if(x)parts.push_back(x);
    }
};
py::tuple power(const Image& chart){
    const auto& q=chart.q;const L n=q.survey.n;
    Terms swell,stock;
    {
        py::gil_scoped_release off;vector<beam::Survey> rows(min(row_block,n));
        for(L i=0;i<n;i+=row_block){
            L m=min(row_block,n-i);q.survey.read(rows.data(),i,m);
            for(L j=0;j<m;++j){swell.add(rows[j].sums[5]);stock.add(rows[j].sums[6]);}
        }
    }
    return py::make_tuple(swell.parts,stock.parts);
}
auto expression(Trace& map,const Lens& grid,D area,D tight,L limit){
    py::gil_scoped_release off;
    return map.expression(grid,area,tight,limit);
}
FieldRef relight_frame(FieldRef fr,const vector<D>& lean_vec,py::object exp,File storage){
    py::gil_scoped_release off;
    return Frame::relight_map(std::move(fr),lean_vec,storage,[&](D* raw,L n){
        py::gil_scoped_acquire lock;py::array_t<D> data(n,raw,py::none());exp(data,data);
    });
}
// Which places, told in squares of a planar mask, lie on it.
py::array_t<bool> stands(const Mask& mask,py::array_t<D,py::array::c_style> row,py::array_t<D,py::array::c_style> col){
    require(mask.z==1&&row.ndim()==1&&col.ndim()==1&&row.size()==col.size(),"invalid places");
    py::array_t<bool> out(row.size());const Mask::Lookup look(mask);
    for(L i=0;i<row.size();++i)out.mutable_at(i)=look.test(std::clamp(L(row.at(i)),L(0),mask.h-1)*mask.w+std::clamp(L(col.at(i)),L(0),mask.w-1));
    return out;
}
void expose(py::module_& m){
    py::class_<Book,File>(m,"Book");m.def("lease",&lease);
    py::class_<Job,Session>(m,"Job")
        .def("mask",&copy_mask)
        .def("plane",[](Job& s,const Cover& src,File dst){return plane(src,dst,s.source.scratch);},Unlocked{})
        .def("finish",[](Job& s,int cell,int post){return s.finish(cell,post).unique;},Unlocked{});
    m.def("start32",&start<F>);m.def("start64",&start<D>);
    guide::bind(m);
    py::class_<Ruler,shared_ptr<Ruler>>(m,"Ruler")
        .def(py::init<FieldRef,py::object>())
        .def_property_readonly("own",[](const Ruler& r){return r.groups.own;})
        .def("measure",&Ruler::measure);
    py::class_<Frame,FieldRef>(m,"Frame")
        .def("header",&Frame::header,Unlocked{})
        .def("restrict",&Frame::restrict,Unlocked{})
        .def("compare",&compare,Unlocked{})
        .def("rows",&rows)
        .def("survey_map",&survey_map,Unlocked{})
        .def("corners_map",&corners_map,Unlocked{})
        .def("gene_mass",&Frame::gene_mass,Unlocked{})
        .def("relight",&relight_frame)
;
    py::class_<Mask,Cover>(m,"Mask").def("any",[](Mask& m){return m.used>0;}).def("holds",&stands);
    py::class_<Lens>(m,"Lens").def(py::init<D,L,L,L,L,L,L,L,vector<D>,vector<D>,bool>());
    py::class_<cut::Rules>(m,"Price").def(py::init<vector<cut::Rate>,D,D,I,I,I>());
    py::class_<View,Optical>(m,"View")
        .def(py::init<FieldRef,File>(),Unlocked{})
        .def("rest",&View::rest,Unlocked{})
        .def("depth",&View::depth,Unlocked{})
        .def("apart",&View::apart,Unlocked{});
    py::class_<Offer>(m,"Offer")
        .def(py::init<Survey,Optical,const cut::Rules&>(),Unlocked{})
        .def_property_readonly("upper",&Offer::upper)
        .def("value",&Offer::value,Unlocked{});
    py::class_<Image,Survey>(m,"Image")
        .def(py::init<Optical,Lens,bool,Layers,D,I,I,bool,File>(),Unlocked{})
        .def("header",&Image::header)
        .def("power",&power)
        .def("measure",[](Survey chart,Optical view,const cut::Rules& prices,File dst){
            Score s(view,chart,prices,dst);return std::make_tuple(s.mask,s.value,s.winner,s.hits);
        },Unlocked{});
    py::class_<Trace,Map>(m,"Trace")
        .def(py::init<FieldRef,File,Cover,Lens,D,L,D,bool,bool,bool,vector<L>,vector<D>>(),
             py::arg("frame"),py::arg("storage"),py::arg("mask"),py::arg("lens"),py::arg("dz"),
             py::arg("planes"),py::arg("place"),py::arg("single"),py::arg("paired"),py::arg("rims"),
             py::arg("gene_score")=vector<L>{},py::arg("shape")=vector<D>{},Unlocked{})
        .def("expression",&expression)
        .def("propose",&propose)
        .def("summits",&summits)
        .def("rows",&hill_rows)
        .def("sheet_stats",&Trace::sheet_stats,Unlocked{})
        .def("label",&Trace::label,py::arg("fresh"),py::arg("far"),py::arg("fine"),py::arg("floor"),
             py::arg("tall"),py::arg("mine"),py::arg("z0")=vector<D>{},py::arg("sig_z")=0.,
             py::arg("px_z")=0.5,py::arg("hz")=0,py::arg("keep_rz")=vector<B>{},Unlocked{});
}
} // namespace septum_stream::atlas
PYBIND11_MODULE(_stream,m){septum_stream::atlas::expose(m);}
