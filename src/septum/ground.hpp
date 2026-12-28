// Places that are left out of a count of votes: tissue that an earlier search has found.
#pragma once

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace ground {

namespace py = pybind11;

// One sheet per search, over even squares: a mask over all of them, or the sorted numbers of those that hold tissue.
struct
#if defined(__GNUC__) || defined(__clang__)
    __attribute__((visibility("hidden")))
#endif
Ground {
    struct Sheet {
        const bool* mask;
        const int64_t* keys;
        int64_t count, h, w;
        double side;
    };
    std::vector<py::array> owners;
    std::vector<Sheet> sheets;

    explicit Ground(const py::tuple& given) {
        owners.reserve(given.size());
        sheets.reserve(given.size());
        for (const auto& item : given) {
            const auto t = item.cast<py::tuple>();
            if (t.size() != 4) {
                throw std::invalid_argument("bad sheet of tissue");
            }
            const auto of = t[0].cast<py::array>();
            Sheet s{nullptr, nullptr, static_cast<int64_t>(of.size()), t[1].cast<int64_t>(), t[2].cast<int64_t>(), t[3].cast<double>()};
            const bool dense = of.dtype().kind() == 'b';
            if (!(of.flags() & py::array::c_style) || !std::isfinite(s.side) || !(s.side > 0.0) || s.h < 1 || s.w < 1 ||
                s.h > std::numeric_limits<int64_t>::max() / s.w ||
                (dense && s.count != s.h * s.w) ||
                (!dense && !py::isinstance<py::array_t<int64_t>>(of))) {
                throw std::invalid_argument("bad sheet of tissue");
            }
            if (dense) s.mask = static_cast<const bool*>(of.data());
            else s.keys = static_cast<const int64_t*>(of.data());
            owners.push_back(of);
            sheets.push_back(s);
        }
    }

    bool holds(double y, double x) const {
        const auto to_idx = [](double v, int64_t lim) -> int64_t {
            if (!(v > 0.0)) return 0;
            if (v >= static_cast<double>(lim - 1)) return lim - 1;
            return static_cast<int64_t>(v);
        };
        for (const auto& s : sheets) {
            const double ry = std::floor(y / s.side);
            const double rx = std::floor(x / s.side);
            const int64_t r = to_idx(ry, s.h);
            const int64_t c = to_idx(rx, s.w);
            const int64_t k = r * s.w + c;
            if (s.mask ? s.mask[k] : std::binary_search(s.keys, s.keys + s.count, k)) return true;
        }
        return false;
    }

    // Marks the blocks of a tile that are left out; false if no block is left.
    bool open(std::vector<uint8_t>& out, int64_t i0, int64_t i1, int64_t j0, int64_t j1, double side) const {
        out.assign(static_cast<size_t>((i1 - i0) * (j1 - j0)), 0);
        if (sheets.empty()) return true;
        bool any = false;
        size_t at = 0;
        for (int64_t i = i0; i < i1; ++i) {
            for (int64_t j = j0; j < j1; ++j, ++at) {
                out[at] = holds((static_cast<double>(i) + 0.5) * side, (static_cast<double>(j) + 0.5) * side);
                any = any || !out[at];
            }
        }
        return any;
    }
};

}  // namespace ground
