"""Is an installed wheel whole?  Run by itself, with nothing but NumPy and the wheel: `python tests/wheel_smoke.py`."""
from __future__ import annotations

import importlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

import septum


def tissue(seed: int = 0) -> tuple[np.ndarray, ...]:
    """A hundred round cells of five kinds, each kind with genes of its own."""
    rng = np.random.default_rng(seed)
    cell = np.repeat(np.arange(100), 80)
    x, y = (18.0 * (v + 0.5) + rng.normal(0.0, 3.0, cell.size) for v in (cell % 10, cell // 10))
    return x, y, (cell % 5 * 10 + rng.integers(0, 14, cell.size)).astype(np.int32), cell


def main() -> None:
    folder = Path(septum.__file__).resolve().parent
    modules = [Path(importlib.import_module(f"septum.{name}").__file__) for name in ("_core", "_stain", "_stream")]
    size = sum(p.stat().st_size for p in modules) / 2 ** 20
    assert size < 10.0, f"compiled modules take {size:.1f} MiB: debug symbols were not left out"
    assert not [p.name for p in folder.iterdir() if p.suffix in (".hpp", ".cpp")], "C++ sources are not for wheels"
    if sys.platform.startswith("linux"):
        for p in modules:
            linked = subprocess.run(["ldd", str(p)], capture_output=True, text=True).stdout
            assert not any(v in linked for v in ("libomp", "libgomp", "libiomp")), linked

    x, y, gene, _ = tissue()
    a = septum.segment(x, y, gene, n_threads=2)
    assert 80 <= a.n_cells <= 130, a.n_cells
    assert "scipy" not in sys.modules
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        for name, v in (("x", x), ("y", y), ("g", gene)):
            v.tofile(root / name)
        b = septum.segment_stream(*(septum.Column(root / n, v.dtype) for n, v in (("x", x), ("y", y), ("g", gene))), output=root / "out", n_threads=2)
        assert np.array_equal(a.cell_id, b.cell_id) and np.array_equal(a.posterior, b.posterior)
        del b
        table = root / "tiny.csv"
        table.write_text("x,y,gene\n" + "".join(f"{p!r},{q!r},g{g}\n" for p, q, g in zip(x.tolist(), y.tolist(), gene.tolist())))
        for how in ([], ["--stream"]):
            out = root / ("cli" + "".join(how))
            subprocess.run([sys.executable, "-m", "septum.cli", str(table), "-o", str(out), *how], check=True)
            assert json.loads((out / "summary.json").read_text())["n_cells"] == a.n_cells
    rng = np.random.default_rng(1)
    assert septum.segment(rng.uniform(0.0, 200.0, 20000), rng.uniform(0.0, 200.0, 20000), rng.integers(0, 60, 20000), n_threads=2).n_cells == 0
    print(f"septum {septum.__version__}: whole; compiled modules take {size:.1f} MiB")


if __name__ == "__main__":
    main()
