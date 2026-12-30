#pragma once
#include <algorithm>
#include <cmath>

namespace septum_rings {
// A radial distance bin is one eighth of a cell width.  The sampling
// pitch is at least half a width; choose the dimensional measure only
// after establishing whether the specimen is thicker than one pitch.
inline double pitch(double lx, double ly, double height, double step, double n) {
    const double flat = std::max(4.0 * step, std::sqrt(lx * ly / n));
    return height > flat ? std::max(4.0 * step, std::cbrt(lx * ly * height / n)) : flat;
}
}  // namespace septum_rings
