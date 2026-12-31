from __future__ import annotations

import os
import sys
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class _PybindInclude:
    def __str__(self) -> str:
        import pybind11
        return pybind11.get_include()


class OptionalBuildExt(build_ext):
    def build_extensions(self) -> None:
        is_msvc = self.compiler.compiler_type == "msvc"
        for ext in self.extensions:
            if is_msvc:
                ext.extra_compile_args = ["/O2", "/std:c++20", "/fp:strict"]
                ext.extra_link_args = []
            else:
                # Python's own flags ask for debug symbols, which make the libraries sixteen times as large: none here, and none linked in.
                ext.extra_compile_args = ["-O3", "-g0", "-ffp-contract=off", "-std=c++20", "-Wall", "-Wextra", "-fvisibility=hidden", "-pthread"]
                ext.extra_link_args = ["-pthread", "-Wl,-x" if sys.platform == "darwin" else "-Wl,--strip-all"]
        if self.parallel is None and not is_msvc:
            self.parallel = min(len(self.extensions), os.cpu_count() or 1)
        super().build_extensions()

    def build_extension(self, ext: Extension) -> None:
        if os.environ.get("SEPTUM_PURE_PYTHON", "0") == "1":
            return
        try:
            super().build_extension(ext)
        except Exception as exc:
            if os.environ.get("SEPTUM_ALLOW_PURE_PYTHON", "0") != "1":
                raise RuntimeError(
                    f"Failed to compile SEPTUM C++20 extension ({exc}). "
                    "Install a C++20 compiler, or set SEPTUM_ALLOW_PURE_PYTHON=1 to opt into the slow Python/NumPy backend."
                ) from exc
            print(f"warning: skipping C++20 extension ({exc}) because SEPTUM_ALLOW_PURE_PYTHON=1", file=sys.stderr)


_EXT_SPECS = (
    (
        "septum._core",
        "src/septum/_core.cpp",
        [
            "src/septum/team.hpp",
            "src/septum/dual_cut.hpp",
            "src/septum/ground.hpp",
            "src/septum/vote_packets.hpp",
            "src/septum/field_accel.hpp", "src/septum/field_assign.hpp", "src/septum/frontier_3d.hpp", "src/septum/volume_cut.hpp",
            "src/septum/passage.hpp",
            "src/septum/two_phases.hpp",
            "src/septum/crowd.hpp",
            "src/septum/rings.hpp",
        ],
    ),
    (
        "septum._stain",
        "src/septum/_stain.cpp",
        [
            "src/septum/team.hpp",
        ],
    ),
)

if sys.platform.startswith(("linux", "darwin")):
    from glob import glob
    _EXT_SPECS = _EXT_SPECS + ((
        "septum._stream", "src/septum/_stream.cpp",
        ["src/septum/team.hpp", "src/septum/direct.hpp", *sorted(glob("src/septum/stream_*.hpp"))],
    ),)

ext_modules = []
for mod_name, rel_src, deps in _EXT_SPECS:
    if os.path.isfile(rel_src):
        ext_modules.append(
            Extension(
                mod_name,
                sources=[rel_src],
                depends=[p for p in deps if os.path.isfile(p)],
                include_dirs=[_PybindInclude()],
                language="c++",
            )
        )

setup(
    ext_modules=ext_modules,
    cmdclass={"build_ext": OptionalBuildExt},
)
