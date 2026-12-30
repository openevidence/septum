#pragma once
#include "stream_atlas.hpp"
#include "stream_markers.hpp"
#include "stream_vouch.hpp"
#include "stream_guided.hpp"

namespace septum_stream::atlas {
namespace py=pybind11;
struct Ruler {
    FieldRef f;
    incidence::Nuclear groups;
    Ruler(FieldRef source,py::object dot):f(source){
        py::gil_scoped_release go;groups=incidence::first(f->at(),guide::Squares{dot});
    }
    auto measure(const Lens& lens,D dz,bool single,py::object dot){
        const auto& field=f->at();auto& run=*f->run;
        py::gil_scoped_release go;
        ascent::Plan p{lens.pitch,dz,lens.h,lens.w,lens.z,lens.edge,lens.k,lens.kz,single,false,false};
        incidence::NoReport report;
        auto m=incidence::correspondence(field,p,groups,guide::Squares{dot},run.source.store,f->temp(),run.files,run.team,report);
        return std::make_pair(m.same,m.hills);
    }
};
inline auto compare(Frame& f,D depth){
    if(depth==0.)return std::pair<L,L>{};
    Arena::Scope scope(f.temp());auto& job=*f.run;
    near::Atlas<3> search(f.at(),f.at().nucleus,depth,f.temp(),job.files,job.team);
    return search.compare(job.team);
}
inline auto markers(Frame& f,const extent::Grid& g,D side,D depth,D ball,L least){
    Arena::Scope scope(f.temp());disk::Result records;
    {
        py::gil_scoped_release go;auto& run=*f.run;
        records=disk::analyze(f.at(),{g,side,depth,ball,least},f.temp(),run.files,run.team);
    }
    return disk::records(records);
}
inline auto silent(Frame& f,const extent::Grid& g,guide::Picks y,guide::Picks x,
                   guide::Values a,guide::Values b,const cut::Rules& r,I least,File target){
    require(y.ndim()==1&&x.ndim()==1&&a.ndim()==1&&b.ndim()==1&&x.size()==y.size()&&
            y.size()==a.size()&&a.size()==b.size()&&a.size()==f.at().nuclei,"invalid silent evidence");
    vouch::Votes v{y.data(),x.data(),a.data(),b.data(),L(a.size())};
    vouch::Law law{r.unit,r.edge,r.pin,r.perimeter,r.need,least};vouch::Audit summary;
    py::gil_scoped_release go;auto& job=*f.run;
    auto result=vouch::tissue(f.at(),g,v,law,f.temp(),job.team,target,job.shared,summary);
    return std::make_tuple(result,summary.voters,summary.sum,summary.gain);
}
inline Cover extend(const Image& image,Frame& f,const extent::Grid& grid,Cover mask,File output,D yes,D no){
    extent::Audit stats;
    return extent::extend(f.at(),image.q,mask,output,grid,yes,no,f.temp(),stats);
}
inline guide::Group propose(Map map){
    auto& f=*map->frame;auto& job=*f.run;
    require(job.answers&&map->grid.rims&&f.at().nuclei>0,"missing nuclear support");
    guide::Site src{map,f.at(),map->grid,map->paths,map->alive,map->book->area,f.temp(),job.team,job.files,*job.answers};
    return make_shared<guide::Round>(src);
}
} // namespace septum_stream::atlas
