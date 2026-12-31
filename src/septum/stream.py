"""Disk-backed observations for the shared field segmentation law."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
import hashlib
import math
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory, TemporaryFile
import time
import warnings
from typing import Any

import numpy as np


def _c_aligned(a, dtype=None):
    return np.require(a, dtype=dtype, requirements=('C', 'A'))

from . import _core as kernels
from . import _stream as native
from . import solver as S
from ._blas_guard import single_thread_blas
from .result import SegmentationResult
from .stream_guide import Population


@dataclass(frozen=True)
class Column:
    """A dense, headerless, native-endian file with one scalar per row."""
    path: str | os.PathLike
    dtype: object


class _Ground:
    """Every excluded sheet belongs to a specific physical pitch."""
    def __init__(self, work, sheets=()):
        self.work, self.sheets = work, sheets

    def add(self, tissue, side: float) -> "_Ground":
        w = self.work
        if isinstance(tissue, native.Mask):
            mask = w.job.plane(tissue, w.lease())
        else:
            mask = w.job.mask(w.lease(), _c_aligned(tissue, dtype=np.bool_))
        return _Ground(w, self.sheets + ((mask, float(side)),))

    def none(self) -> "_Ground":
        return _Ground(self.work)

    def holds(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        out = np.zeros(y.size, dtype=np.bool_)
        for mask, side in self.sheets:
            out |= mask.holds(y / side, x / side)
        return out


def _single(pitch: float) -> bool:
    return (np.ones(1, dtype=np.float32) / pitch).dtype == np.float32


def _price(counts):
    size = sum(counts)
    need = 2.0 * math.log(max(size, 2))
    costs = [(math.log(2.0 * r) / S.SHARED, math.log(2.0 * (1.0 - r)) / S.SHARED) for r in S.RATES]
    perimeter = math.log(S.MU)
    law = native.Price(costs, perimeter, need, S.NAT, round(perimeter * S.NAT), 1000 * S.NAT)
    return size, need, law


def _decide(chart, view, target, counts, full: bool):
    size, need, law = _price(counts)
    no = counts[2]
    mask, log_e, k, hits = chart.measure(view, law, target)
    info = dict(
        votes=size,
        rate=1.0 - no / max(size, 1),
        need=need,
        log_e=log_e,
        rate_tissue=S.RATES[k] if k >= 0 else 0.5,
    )
    if full and k >= 0:
        info["accepted"] = hits / max(size, 1)
    return mask, info


class _Physical:
    """A stable spatial order on disk and its current (possibly reweighted) image."""
    K = kernels

    def __init__(self, work, frame, ground: _Ground, depth: float = 0.0):
        self.work = work
        self.frame = frame
        self.gone = ground
        self.deck = None
        self._orig_frame = None
        self.forget_nuclei()
        self.depth = float(depth)
        (self.n, self.gap, self.Lx, self.Ly, self.scale, self.planes, axial,
         self.seeds, self.core, self.tall, self.last, self.weighted, self.side) = frame.header()
        self.nuc = frame if self.seeds else None
        self.Z = frame if axial else None
        self.threads = work.threads

    def blocks(self):
        """The molecules in their order, a quarter of a million at a time, as a field in memory has them."""
        for i in range(0, self.n, 1 << 18):
            yield self.frame.rows(i, min(1 << 18, self.n - i))

    def scratch(self, shape: tuple[int, ...], dtype) -> np.ndarray:
        with self.work.temporary() as f:
            return np.memmap(f, dtype=dtype, mode="w+", shape=shape)

    def view(self):
        if self.deck is None:
            self.deck = native.View(self.frame, self.work.lease())
        return self.deck

    def rest(self) -> None:
        self.deck = None

    def lens(self, s: float, L: int, pixels: int = S.COARSE, sparse: bool | None = None, px_override: float = 0.0):
        px = px_override if px_override > 0.0 else (s / float(pixels))
        h, w = S._lattice_shape(self, px)
        step = S.GRID * pixels
        if sparse is None:
            sites = ((h + step - 1) // step) * ((w + step - 1) // step)
            sparse = L > 1 or sites > 4 * self.n
        edge = S.TILE if pixels == S.COARSE else (256 if L == 1 else 64)
        kz = S._kernel(1.0) if L > 1 else [1.0]
        return native.Lens(px, h, w, L, step, S.RING * pixels, edge, S.BLOCK,
                           S._kernel(s / px), kz, sparse)

    def exposure(self, s: float, L: int, full: bool, sparse: bool | None = None, axis: int = 0, phase: int = 0):
        q = self.lens(s, L, sparse=sparse)
        single = axis in (1, 2) and _single(s / float(S.COARSE))
        return native.Image(self.view(), q, full, self.gone.sheets, self.depth, axis, phase,
                            single, self.work.lease())

    def summary(self, s: float, L: int, sparse: bool, defer: bool):
        q = self.exposure(s, L, False, sparse)
        _, _, _, seen, contrast, counts = q.header()
        if seen * (S.BLOCK ** 2) < S.POPULATION:
            return None
        swell, stock = map(math.fsum, q.power())
        power = swell / stock if stock > 0.0 else 0.0
        contrast = max(float(contrast), 0.0)
        if sparse or not defer:
            _, ev = _decide(q, self.view(), self.work.lease(), counts, False)
            score = ev["log_e"] / float(L)
            return [score, contrast, power, score, None]
        if sum(counts):
            offer = native.Offer(q, self.view(), _price(counts)[2])
            if offer.upper > 0.0:
                return [None, contrast, power, offer.upper, offer.value]
        return [0.0, contrast, power, 0.0, None]

    def tissue(self, s: float, L: int):
        """Where the votes at width s tell of cells, and what there is to tell."""
        q = self.exposure(s, L, True)
        mask, told = _decide(q, self.view(), self.work.lease(), q.header()[5], True)
        self.rest()
        return mask, told

    def ballot(self, s: float, L: int) -> tuple[int, int]:
        """How many votes at width s agree, and how many do not."""
        up, dn, no = self.exposure(s, L, False).header()[5]
        return up + dn, no

    def mask(self, tissue: np.ndarray):
        return self.work.job.mask(self.work.lease(), tissue)

    def stripes(self, s: float, L: int, is_3d: bool, pitch: float, sparse: bool):
        for axis in range(1, 3 + int(is_3d)):
            for phase in (0, 1):
                q = self.exposure(s, L, False, sparse, axis, phase)
                _, _, _, seen, _, counts = q.header()
                if seen:
                    _, ev = _decide(q, self.view(), self.work.lease(), counts, False)
                    yield ev["log_e"] / float(L)

    def depth_votes(self, s: float, L: int):
        return self.view().depth(self.lens(s, L), S.RING, 16)

    def passages(self, s: float, L: int):
        return self.view().apart(self.lens(s, L), float(S.COARSE))

    def without(self, ground: _Ground) -> "_Physical | None":
        frame = self.frame.restrict(ground.sheets, 32, S.POPULATION if self.nuc is not None else 0, self.work.lease())
        return _Physical(self.work, frame, ground, 0.0) if frame is not None else None

    def nuclear_depth(self):
        self.rest()
        return self.tall, self.frame.compare

    def nuclear_pairs(self):
        self.rest()
        request = native.Ruler(self.frame, np.dot)

        def visit(w: float, L: int):
            lens = self.lens(w, L, S.FINE)
            return request.measure(lens, float(S.FINE), _single(w / float(S.FINE)), np.dot)

        return request.own, visit

    def forget_nuclei(self) -> None:
        self._gene_score: list[int] = []
        self._shape: tuple[float, float, float, float] | tuple = ()

    def look_for_nuclei(self, lean: np.ndarray, s: float, L: int, held: np.ndarray | None = None) -> tuple[int, int]:
        lens = self.lens(s, L)
        px = s / float(S.COARSE)
        k = S._kernel(S.COARSE)
        kz = S._kernel(1.0) if L > 1 else np.array([1.0])
        unit = S._WEIGHT_SCALE if self.weighted else 1.0
        h_arr = np.asarray(self.frame.gene_mass() if held is None else held, dtype=np.float64)
        lean = np.asarray(lean, dtype=np.float64)
        genes, h_arr = h_arr.size, h_arr[:lean.size]      # the rarest genes may be missing in this part of the field
        denom = float(h_arr.sum())
        if denom > 0.0:
            lean = lean - float(h_arr @ lean) / denom
        g_score = np.rint(lean * S.SCORE).astype(np.int64).tolist() + [0] * (genes - lean.size)
        count, area, square, chance = self.frame.survey_map(lens, g_score, 1.0 / S.SCORE, unit)
        one = 4096.0 * unit * (k[0] ** 2 + 2.0 * float((k[1:] ** 2).sum())) ** 2 * (kz[0] ** 2 + 2.0 * float((kz[1:] ** 2).sum()))
        far_k = S._kernel(S.WIDER * s / px).tolist()
        bulge, cave = self.frame.corners_map(lens, far_k, g_score, one)
        var = float(h_arr @ (lean * lean)) / float(h_arr.sum())
        spread = (square - var * chance) / count
        if spread > 0.0:
            sure = math.erf(max(bulge - cave, 0) / math.sqrt(2.0 * max(bulge + cave, 1)))
            self._gene_score = g_score
            self._shape = (4096.0 * unit * count / area / px ** 2, S.MOST, sure / (math.sqrt(spread) * S.SCORE), var / spread * one / px ** 2)
        else:
            self.forget_nuclei()
        return int(bulge), int(cave)

    def _stand(self, r: dict[str, Any], width: float, pair: bool) -> None:
        planes = r["planes"]
        L = S._layers(self, width) if planes > 1 else 1
        px_ov = S._rung(self, width) / float(S.FINE) if self.seeds else 0.0
        grid = self.lens(width, L, S.FINE, px_override=px_ov)
        px = px_ov if px_ov > 0.0 else (width / float(S.FINE))
        sigma_px = width / px
        place = S.GRID * (r["s"] / px)
        if self._gene_score and self._shape:
            usual, most, gain, trust = self._shape
            g_sc, sh_v = self._gene_score, [usual * px * px, most, gain, trust * px * px]
        else:
            g_sc, sh_v = [], []
        r["hill"] = native.Trace(
            self.frame, self.work.lease(), r["tissue"], grid, sigma_px,
            planes, place, _single(px), pair, pair or bool(self.seeds), g_sc, sh_v,
        )
        r["L"], r["width"] = L, width

    def trace(self, s: float, L: int, nuclear: float = 0.0, wide: float = 0.0, need_rims: bool = False, lean: np.ndarray | None = None, found=None) -> dict[str, Any]:
        r = S._support(self, s, L, nuclear, found)
        self.K.trim_heap()
        if "tissue" in r:
            if lean is not None:
                if self._orig_frame is not None:
                    self.frame = self._orig_frame
                    self._orig_frame = None
                    self.rest()
                self.look_for_nuclei(lean, wide, S._layers(self, wide) if L > 1 else 1)
            self._stand(r, wide or nuclear or r["s"], need_rims)
        return r

    def reweight(self, r: dict[str, Any], w: float) -> tuple[np.ndarray, dict[str, Any]]:
        L = r["L"]
        lens = self.lens(r["s"], L)
        area = 4.0 * math.pi * S.COARSE ** 2 * (2.0 * math.sqrt(math.pi) if L > 1 else 1.0)
        rounds, spread, ratio, share, lean_list, held_list = r["hill"].expression(lens, area, S.TIGHT, 1000)
        r["hill"] = None
        lean = np.asarray(lean_list, dtype=np.float64)
        held = np.asarray(held_list, dtype=np.float64)
        info = dict(rounds=int(rounds), spread=float(spread), density_ratio=float(ratio), share=float(share), bulge=0, cave=0)
        if spread <= 0.0:
            self._stand(r, r["width"], True)
            return lean, info
        bulge, cave = self.look_for_nuclei(lean, w, L, held=held)
        self.forget_nuclei()
        info.update(bulge=max(bulge, cave), cave=min(bulge, cave))
        if cave > bulge:
            lean, info["density_ratio"], info["share"] = -lean, 1.0 / info["density_ratio"], 1.0 - info["share"]
        self._orig_frame = self.frame
        self.frame = self.frame.relight(lean.tolist(), np.exp, self.work.lease())
        self.rest()
        return lean, info

    def assign(self, r: dict[str, Any], s: float, L: int, note: dict[str, Any], cell, post, fresh: int) -> tuple[int, int]:
        if self.nuc is None:
            hills = r["hill"]
            peak, alive, tall, first, last, layer, row, px = hills.summits()
            own, note["between_cells"] = S._between(self.K, self.n, lambda i, j: hills.rows(peak, alive, tall, S.GRAIN, i, j - i), (first, last),
                                              S._places_of(peak, layer, row, px, s), alive, np.asarray(self.frame.gene_mass()), self.work.threads)
            if L == 1 and self.Z is not None:
                z0, sig_z, px_z, hz, g0, g1 = hills.sheet_stats(S.COARSE, S.GRID, S.FAR)
                keep_rz = S._sheet_z_keep_rz(g0, g1, px_z, hz)
                return hills.label(fresh, S.FAR, S.FINE, 1e-6, tall, own, z0, sig_z, px_z, hz, keep_rz), 0
            return hills.label(fresh, S.FAR, S.FINE, 1e-6, tall, own), 0
        lean = None
        for turn in ("narrow", "wide", "nuclear"):   # as in `_deal`, on hills and molecules that are kept on disk
            L = r["L"]
            run = Population(self, r["hill"].propose(), s, L)
            if not run.kept:
                return fresh, 0
            top, tall, many, alive, held = run.hills()
            given = many > 0
            shown, dark = S._sites(self, r, top, alive, given)
            step = s / 8.0
            told = run.near(step, places=turn != "nuclear")
            if turn != "nuclear":
                law = run.learned(step, S._outweigh(held, given, alive & ~given & ~dark), *told)
            if turn == "wide":
                self.look_for_nuclei(lean, s, L)
                if self._shape:
                    run = r["hill"] = None
                    self._stand(r, s, False)
                    continue
            sure, q_given = S._missing_probability(self.K, self.threads, top, tall, *run.unstained(law["told"], many), many, shown, dark)
            if turn != "narrow":
                break
            lean = S._taught(*run.by_gene())
            run = r["hill"] = None
            s = r.pop("width_at")(q_given)
            self._stand(r, s, False)
        note.update(nuclei_given=q_given, width=float(s * self.scale), layers=int(L), dim=(3 if int(L) > 1 else 2))
        if dark.any():
            note["without_nuclei"] = dict(hills=float(dark[alive].mean()), cells=float(shown[dark].mean()), alike=r["places"][1] is True)
        return run.finish(law, step, sure, note, fresh)


def _straight(x, y, n: int) -> bool:
    a, b = (np.fromfile(v, dtype=np.float64, count=n) for v in (x, y))
    if a.size != n or b.size != n:
        raise EOFError("incomplete normalized axes")
    a -= float(np.mean(a))
    b -= float(np.mean(b))
    xx, yy, xy = float(np.dot(a, a)), float(np.dot(b, b)), float(np.dot(a, b))
    th = 0.5 * math.atan2(2.0 * xy, xx - yy)
    c, s = math.cos(th), math.sin(th)
    p = q = 0.0
    for sl in S._parts(n):
        along = c * a[sl] + s * b[sl]
        p += float(np.dot(along, along))
        across = -s * a[sl] + c * b[sl]
        q += float(np.dot(across, across))
    return p <= 0.0 or q * (float(n) * float(n)) <= p


class _Work:
    def __init__(self, directory: Path, threads: int):
        self.folder, self.threads = directory, threads

    def temporary(self):
        return TemporaryFile(dir=self.folder, buffering=0)

    def lease(self):
        with self.temporary() as f:
            return native.lease(f.fileno())

    def solve(self, files, kinds, n: int, cells, post) -> dict[str, Any]:
        t0 = time.time()
        info = S._empty(int(n), "cpu")
        with ExitStack() as stage:
            scratch = [stage.enter_context(self.temporary()) for _ in range(18)]
            private = [stage.enter_context(self.temporary()).fileno() for _ in range(self.threads)]
            start = native.start32 if kinds[0].itemsize == 4 else native.start64
            run, root = start(
                files + [f.fileno() for f in scratch],
                private, n,
                kinds[2].itemsize == 8,
                kinds[4] is not None and kinds[4].itemsize == 8,
                self.threads,
                lambda count: _straight(*scratch[-2:], count),
            )
            self.job = run
            if root is not None:
                f = _Physical(self, root, _Ground(self))
                S._populations([f], None, None, f.last + 1, f.seeds, info, t0, kinds[3] is not None)
            info["n_cells"] = run.finish(cells.fileno(), post.fileno())
        if n:
            info["t"] = round(time.time() - t0, 4)
            return info
        return {k: info[k] for k in ("n_tx", "n_cells", "dim", "backend", "converged", "nan_count")}


def _open(stack: ExitStack, columns):
    files, kinds = [], []
    n = None
    for k, value in enumerate(columns):
        if value is None:
            if k < 3:
                raise TypeError("x, y and gene_id are required")
            files.append(-1)
            kinds.append(None)
            continue
        if not isinstance(value, Column):
            raise TypeError("provide one Column(path, dtype) per physical column")
        dtype = np.dtype(value.dtype)
        if k in (2, 4):
            valid = dtype in (np.dtype("i4"), np.dtype("i8"))
        elif k == 5:
            valid = dtype == np.dtype("f8")
        else:
            valid = dtype in (np.dtype("f4"), np.dtype("f8")) and (not k or dtype == kinds[0])
        if not valid:
            raise ValueError("use matching native f4 or f8 coordinates, i4 or i8 labels and f8 weights")
        fd = stack.enter_context(open(value.path, "rb")).fileno()
        length, remaining = divmod(os.fstat(fd).st_size, dtype.itemsize)
        if remaining or (n is not None and length != n):
            raise ValueError("all input columns must contain the same number of complete scalars")
        n = length
        files.append(fd)
        kinds.append(dtype)
    return files, kinds, n


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)



def _sha256_column_file(col: Column | None, canon_dtype: np.dtype, *, chunk_elems: int = 524_288) -> str:
    """Stream exact SHA-256 leaf digest matching result._sha256_array() in O(4 MiB) RAM."""
    if col is None:
        return hashlib.sha256(b"none").hexdigest()
    p = Path(col.path)
    src_dt = np.dtype(col.dtype)
    n = p.stat().st_size // src_dt.itemsize
    le_dt = canon_dtype.newbyteorder("<")
    h = hashlib.sha256()
    h.update(f"({n},)".encode("ascii"))
    h.update(le_dt.str.encode("ascii"))
    with p.open("rb") as fh:
        rem = n
        while rem > 0:
            take = min(rem, chunk_elems)
            buf = np.fromfile(fh, dtype=src_dt, count=take)
            if buf.size == 0:
                break
            arr = _c_aligned(buf, dtype=le_dt)
            if arr.dtype.kind == "f":
                arr = _c_aligned(arr + 0.0, dtype=le_dt)
            h.update(memoryview(arr).cast("B"))
            rem -= buf.size
    return h.hexdigest()


def _streaming_provenance(
    cols: tuple[Column | None, ...],
    out_target: Path,
    info: dict[str, Any],
    threads: int = 1,
) -> dict[str, Any]:
    """Compute exact septum_provenance/v1 Merkle SHA-256 over binary columns in O(4 MiB) RAM."""
    from . import __version__
    xc, yc, gc, zc, pc, wc = cols
    has_pr = bool(info.get("has_prior", info.get("n_prior", 0)))
    if not has_pr and pc is not None:
        with Path(pc.path).open("rb") as fh:
            while True:
                buf = np.fromfile(fh, dtype=pc.dtype, count=524_288)
                if buf.size == 0:
                    break
                if bool(np.any(buf > 0)):
                    has_pr = True
                    break
    mode = "prior_guided" if has_pr else "stain_free"
    dim = int(info.get("dim", 3 if zc is not None else 2))
    n_cells = int(info["n_cells"])
    n_tx = int(info["n_tx"])
    orig_g_sha = Path(gc.path).parent / "g_orig.sha256" if gc is not None else None
    have_g_sha = orig_g_sha is not None and orig_g_sha.exists()
    cid_col = Column(out_target / "cell_id", np.int64) if (out_target / "cell_id").exists() else None
    post_col = Column(out_target / "posterior", np.float64) if (out_target / "posterior").exists() else None

    def _hash_cid() -> tuple[str, int]:
        if n_tx == 0:
            return hashlib.sha256(b"(0,)<i8").hexdigest(), 0
        h_c = hashlib.sha256()
        h_c.update(f"({n_tx},)".encode("ascii"))
        h_c.update(np.dtype("<i8").str.encode("ascii"))
        assigned = 0
        with Path(cid_col.path).open("rb") as fh:
            rem = n_tx
            while rem > 0:
                buf = np.fromfile(fh, dtype=np.int64, count=min(rem, 524_288))
                if buf.size == 0:
                    break
                assigned += int(np.count_nonzero(buf > 0))
                le = _c_aligned(buf, dtype=np.dtype("<i8"))
                h_c.update(memoryview(le).cast("B"))
                rem -= buf.size
        return h_c.hexdigest(), assigned

    jobs = {
        "x": lambda: _sha256_column_file(xc, np.dtype("<f8")),
        "y": lambda: _sha256_column_file(yc, np.dtype("<f8")),
        "z": lambda: _sha256_column_file(zc, np.dtype("<f8")),
        "g": (lambda: orig_g_sha.read_text().strip()) if have_g_sha else (lambda: _sha256_column_file(gc, np.dtype("<i8"))),
        "w": lambda: _sha256_column_file(wc, np.dtype("<f8")),
        "p_in": lambda: _sha256_column_file(pc, np.dtype("<i8")),
        "c": _hash_cid,
        "p": (lambda: hashlib.sha256(b"(0,)<f8").hexdigest()) if n_tx == 0 else (lambda: _sha256_column_file(post_col, np.dtype("<f8"))),
    }
    max_w = max(1, min(int(threads), len(jobs)))
    if hasattr(os, "sched_getaffinity"):
        try:
            max_w = min(max_w, max(1, len(os.sched_getaffinity(0))))
        except OSError:
            pass
    if max_w > 1 and n_tx >= 65_536:
        with ThreadPoolExecutor(max_workers=max_w) as ex:
            futs = {k: ex.submit(fn) for k, fn in jobs.items()}
            res_h = {k: f.result() for k, f in futs.items()}
    else:
        res_h = {k: fn() for k, fn in jobs.items()}
    in_hash = hashlib.sha256("|".join([res_h["x"], res_h["y"], res_h["z"], res_h["g"], res_h["w"], res_h["p_in"]]).encode("ascii")).hexdigest()
    c_h, n_assigned = res_h["c"]
    p_h = res_h["p"]
    info["assigned_fraction"] = float(n_assigned / n_tx) if n_tx > 0 else 0.0
    out_hash = hashlib.sha256(f"{c_h}|{p_h}".encode("ascii")).hexdigest()
    merkle = hashlib.sha256(
        f"septum_provenance:v1|{__version__}|{mode}|{dim}|{n_cells}|{n_tx}|{in_hash}|{out_hash}".encode("ascii")
    ).hexdigest()
    return {
        "schema": "septum_provenance/v1",
        "version": str(__version__),
        "mode": mode,
        "dim": dim,
        "backend": "stream",
        "n_cells": n_cells,
        "n_molecules": n_tx,
        "input_sha256": in_hash,
        "output_sha256": out_hash,
        "merkle_sha256": merkle,
    }


def _decode_stream_val(v: Any) -> str | None:
    if v is None:
        return None
    if isinstance(v, (bytes, bytearray)):
        return v.decode("utf-8", errors="replace")
    if isinstance(v, (float, np.floating)) and np.isnan(v):
        return None
    s = str(v)
    return s


def _parse_overlaps_mask(raw: np.ndarray) -> np.ndarray:
    """Parse Xenium overlaps_nucleus column matching io.py::load_transcripts()."""
    if raw.dtype == np.bool_:
        return raw.astype(np.bool_, copy=False)
    if np.issubdtype(raw.dtype, np.integer):
        return raw == 1
    if np.issubdtype(raw.dtype, np.floating):
        return (~np.isnan(raw)) & (raw == 1.0)
    ov = np.zeros(len(raw), dtype=np.bool_)
    for i, v in enumerate(raw):
        if isinstance(v, (bool, np.bool_)):
            ov[i] = bool(v)
            continue
        if isinstance(v, (int, np.integer)):
            ov[i] = (int(v) == 1)
            continue
        if isinstance(v, (float, np.floating)):
            ov[i] = (not np.isnan(v)) and (float(v) == 1.0)
            continue
        sv = _decode_stream_val(v)
        if sv is None:
            continue
        tok = sv.strip().lower()
        if tok in ("true", "1", "1.0"):
            ov[i] = True
        elif tok not in ("false", "0", "0.0", ""):
            try:
                if float(tok) == 1.0:
                    ov[i] = True
            except ValueError:
                pass
    return ov


def _renumber(path: Path, dtype, number: np.ndarray) -> None:
    """Replaces every number in a column on disk by what `number` holds for it."""
    with path.open("r+b") as f:
        while True:
            at = f.tell()
            v = np.fromfile(f, dtype=dtype, count=1 << 21)
            if not v.size:
                return
            f.seek(at)
            number[v].astype(dtype).tofile(f)
            f.seek(at + v.nbytes)


def _stage_file_to_columns(input_path: str | os.PathLike, stage_dir: Path,
                           prior_col: str | None = None,
                           use_prior: bool = True,
                           x_col: str | None = None,
                           y_col: str | None = None,
                           z_col: str | None = None,
                           gene_col: str | None = None,
                           weight_col: str | None = None,
                           min_qv: float | None = 20.0,
                           filter_controls: bool = True,
                           pixel_size_um: float | None = None,
                           z_step_um: float | None = None) -> tuple[tuple[Column | None, ...], list[str] | None]:
    """Stream .parquet, .pbx, .npz, or .csv into dense native binary Column files with active-gene compaction."""
    from .io import _UNASSIGNED_STRS, _check_scales, _no_pbx_columns, is_control_gene, load_transcripts
    _check_scales(min_qv, pixel_size_um, z_step_um)
    unassigned_set = set(_UNASSIGNED_STRS)
    p_str = str(input_path)
    p = Path(p_str)
    # Stream Parquet row-groups directly without materializing full table!
    if p.suffix.lower() == ".parquet" and p.exists():
        import pyarrow.parquet as pq
        pf = pq.ParquetFile(p)
        names = set(pf.schema_arrow.names)
        def _pick(explicit, cands, label, required=False):
            if explicit is not None:
                if explicit not in names:
                    raise ValueError(f"Requested {label} column {explicit!r} not in {sorted(names)}")
                return explicit
            for c in cands:
                if c in names:
                    return c
            if required:
                raise ValueError(f"Could not infer {label} column from {sorted(names)}")
            return None
        xc = _pick(x_col, ("x", "x_location", "global_x", "x_global_px", "X"), "x", required=True)
        yc = _pick(y_col, ("y", "y_location", "global_y", "y_global_px", "Y"), "y", required=True)
        zc = _pick(z_col, ("z", "z_location", "global_z", "z_global_px", "Z"), "z", required=False)
        gc = _pick(gene_col, ("gene", "feature_name", "target", "gene_name", "gene_id", "barcode_id"), "gene", required=True)
        wc = _pick(weight_col, ("weight", "count", "umi", "weights"), "weight", required=False)
        pc: str | None = None
        ov_col: str | None = None
        if use_prior:
            pc = _pick(prior_col, ("prior_cell_id", "nucleus_id"), "prior", required=False)
            if pc is None and "overlaps_nucleus" in names and "cell_id" in names:
                pc = "cell_id"
                ov_col = "overlaps_nucleus"
        qv_col = "qv" if (min_qv is not None and "qv" in names) else None
        xy_is_px = xc in ("x_global_px", "y_global_px") or yc in ("x_global_px", "y_global_px")
        if xy_is_px and zc is not None and pixel_size_um is None:
            warnings.warn(
                f"Auto-detected pixel coordinates ({xc}, {yc}) alongside Z column '{zc}' without pixel_size_um; "
                "pass pixel_size_um (e.g., 0.12028 for CosMx 1K/6K) and z_step_um (e.g., 0.8) to align XY and Z units.",
                UserWarning, stacklevel=3,
            )
        tx_col = "transcript_id" if "transcript_id" in names else None
        cols_read: list[str] = []
        for c in (xc, yc, zc, gc, pc, ov_col, wc, qv_col, tx_col):
            if c is not None and c not in cols_read:
                cols_read.append(c)
        import pyarrow as pa
        fx = (stage_dir / "x.f64").open("wb")
        fy = (stage_dir / "y.f64").open("wb")
        fz = (stage_dir / "z.f64").open("wb") if zc else None
        fg = (stage_dir / "g.i32").open("wb")
        fp = (stage_dir / "p.i64").open("wb") if pc else None
        fw = (stage_dir / "w.f64").open("wb") if wc else None
        fri = (stage_dir / "source_row_index.i64").open("wb")
        tx_writer = None
        tx_schema = None
        if tx_col is not None:
            tx_field = pf.schema_arrow.field(tx_col)
            tx_schema = pa.schema([("transcript_id", tx_field.type)])
            tx_writer = pq.ParquetWriter(str(stage_dir / "transcript_id.parquet"), tx_schema, compression="zstd")
        gene_map: dict[Any, int] = {}
        gene_names: list[str] = []
        prior_map: dict[str, int] = {}
        raw_offset = 0
        n_dropped_qv = 0
        n_dropped_controls = 0
        try:
            for batch in pf.iter_batches(batch_size=2_000_000, columns=cols_read):
                g_raw = batch.column(gc).to_numpy(zero_copy_only=False)
                n_b = len(g_raw)
                batch_off = raw_offset
                raw_offset += n_b
                keep = np.ones(n_b, dtype=np.bool_)
                if qv_col is not None:
                    qv_v = _c_aligned(batch.column(qv_col).to_numpy(zero_copy_only=False), dtype=np.float64)
                    ok_qv = np.isfinite(qv_v) & (qv_v >= float(min_qv))
                    n_dropped_qv += int(np.sum(~ok_qv))
                    keep &= ok_qv
                is_int_g = np.issubdtype(g_raw.dtype, np.integer)
                g_strs: list[str] | None = None
                if not is_int_g:
                    g_strs = []
                    for i, v in enumerate(g_raw):
                        if not keep[i]:
                            g_strs.append("")
                            continue
                        sv = _decode_stream_val(v)
                        if sv is None:
                            raise ValueError(f"Gene column {gc!r} contains missing values.")
                        if filter_controls and is_control_gene(sv):
                            keep[i] = False
                            n_dropped_controls += 1
                            g_strs.append("")
                        else:
                            g_strs.append(sv)
                if not np.any(keep):
                    continue
                all_k = bool(np.all(keep))
                xv = _c_aligned(batch.column(xc).to_numpy(zero_copy_only=False), dtype=np.float64)
                yv = _c_aligned(batch.column(yc).to_numpy(zero_copy_only=False), dtype=np.float64)
                if not all_k:
                    xv = np.ascontiguousarray(xv[keep])
                    yv = np.ascontiguousarray(yv[keep])
                if pixel_size_um is not None:
                    xv = xv * float(pixel_size_um)
                    yv = yv * float(pixel_size_um)
                xv.tofile(fx); yv.tofile(fy)
                if fz is not None:
                    zv = _c_aligned(batch.column(zc).to_numpy(zero_copy_only=False), dtype=np.float64)
                    if not all_k:
                        zv = np.ascontiguousarray(zv[keep])
                    if z_step_um is not None:
                        zv = zv * float(z_step_um)
                    zv.tofile(fz)
                if is_int_g:
                    gk = g_raw if all_k else g_raw[keep]
                    for u in np.unique(gk):
                        ku = int(u)
                        if ku not in gene_map:
                            gene_map[ku] = len(gene_names)
                            gene_names.append(str(ku))
                    g_out = np.array([gene_map[int(v)] for v in gk], dtype=np.int32)
                else:
                    assert g_strs is not None
                    n_k = int(keep.sum()) if not all_k else n_b
                    g_out = np.empty(n_k, dtype=np.int32)
                    pos_o = 0
                    for i in range(n_b):
                        if not keep[i]:
                            continue
                        sv = g_strs[i]
                        gid = gene_map.get(sv)
                        if gid is None:
                            gid = len(gene_names)
                            gene_map[sv] = gid
                            gene_names.append(sv)
                        g_out[pos_o] = gid
                        pos_o += 1
                g_out.tofile(fg)
                if fp is not None:
                    p_raw = batch.column(pc).to_numpy(zero_copy_only=False)
                    ov_mask = _parse_overlaps_mask(batch.column(ov_col).to_numpy(zero_copy_only=False)) if ov_col is not None else None
                    if not all_k:
                        p_raw = p_raw[keep]
                        if ov_mask is not None:
                            ov_mask = ov_mask[keep]
                    if ov_col is None and p_raw.dtype == np.bool_:
                        raise ValueError(f"Prior column {pc!r} is boolean; expected integer or string cell IDs.")
                    if ov_col is None and np.issubdtype(p_raw.dtype, np.integer):
                        if np.issubdtype(p_raw.dtype, np.unsignedinteger) and p_raw.size and int(p_raw.max()) > np.iinfo(np.int64).max:
                            raise ValueError(f"Prior column {pc!r} has IDs exceeding int64 range.")
                        np.maximum(_c_aligned(p_raw, dtype=np.int64), 0).tofile(fp)
                    elif ov_col is None and np.issubdtype(p_raw.dtype, np.floating):
                        vals = _c_aligned(p_raw, dtype=np.float64)
                        if np.any(np.isinf(vals)):
                            raise ValueError(f"Prior column {pc!r} contains non-finite values.")
                        is_un = np.isnan(vals) | (vals <= 0.0)
                        p_out = np.zeros(len(vals), dtype=np.int64)
                        if np.any(~is_un):
                            pos_vals = vals[~is_un]
                            if np.any(np.floor(pos_vals) != pos_vals) or np.any(pos_vals >= float(1 << 63)):
                                raise ValueError(f"Float prior column {pc!r} contains non-integer or out-of-range IDs.")
                            p_out[~is_un] = pos_vals.astype(np.int64)
                        p_out.tofile(fp)
                    else:
                        p_out = np.zeros(len(p_raw), dtype=np.int64)
                        for i, v in enumerate(p_raw):
                            if ov_mask is not None and not ov_mask[i]:
                                continue
                            sv = _decode_stream_val(v)
                            if sv is None or sv in unassigned_set:
                                continue
                            pid = prior_map.get(sv)
                            if pid is None:
                                pid = len(prior_map) + 1
                                prior_map[sv] = pid
                            p_out[i] = pid
                        p_out.tofile(fp)
                if fw is not None:
                    wv = _c_aligned(batch.column(wc).to_numpy(zero_copy_only=False), dtype=np.float64)
                    (wv if all_k else np.ascontiguousarray(wv[keep])).tofile(fw)
                if all_k:
                    np.arange(batch_off, batch_off + n_b, dtype=np.int64).tofile(fri)
                else:
                    (batch_off + np.flatnonzero(keep)).astype(np.int64).tofile(fri)
                if tx_writer is not None and tx_col is not None:
                    tx_arr = batch.column(tx_col)
                    if not all_k:
                        tx_arr = tx_arr.filter(pa.array(keep))
                    tx_writer.write_table(pa.table({"transcript_id": tx_arr}, schema=tx_schema))
            if tx_writer is not None and raw_offset == 0:
                tx_writer.write_table(pa.table({"transcript_id": pa.array([], type=tx_schema.field(0).type)}, schema=tx_schema))
        finally:
            if tx_writer is not None:
                tx_writer.close()
            for fh in (fx, fy, fz, fg, fp, fw, fri):
                if fh is not None:
                    fh.close()
        if prior_map:
            # Cells named by text are numbered in the order of their names, as in memory.
            number = np.zeros(len(prior_map) + 1, dtype=np.int64)
            for i, name in enumerate(sorted(prior_map), 1):
                number[prior_map[name]] = i
            _renumber(stage_dir / "p.i64", np.int64, number)
        (stage_dir / "filter_stats.json").write_text(
            json.dumps({"n_dropped_qv": n_dropped_qv, "n_dropped_controls": n_dropped_controls}),
            encoding="utf-8",
        )
        return (
            Column(stage_dir / "x.f64", np.float64),
            Column(stage_dir / "y.f64", np.float64),
            Column(stage_dir / "g.i32", np.int32),
            Column(stage_dir / "z.f64", np.float64) if fz is not None else None,
            Column(stage_dir / "p.i64", np.int64) if fp is not None else None,
            Column(stage_dir / "w.f64", np.float64) if fw is not None else None,
        ), gene_names

    # .npz direct loader (zero pandas/pyarrow!)
    if p.suffix.lower() == ".npz" and p.exists():
        with np.load(p, allow_pickle=True) as d:
            ks = set(d.files)
            def _pick_npz(explicit, cands, label, required=False):
                if explicit is not None:
                    if explicit not in ks:
                        raise ValueError(f"Requested {label} key {explicit!r} not in {sorted(ks)}")
                    return explicit
                for c in cands:
                    if c in ks:
                        return c
                if required:
                    raise ValueError(f"Could not infer {label} key from {sorted(ks)}")
                return None
            xk = _pick_npz(x_col, ("x", "X", "x_location", "global_x"), "x", required=True)
            yk = _pick_npz(y_col, ("y", "Y", "y_location", "global_y"), "y", required=True)
            zk = _pick_npz(z_col, ("z", "Z", "z_location", "global_z"), "z", required=False)
            gk = _pick_npz(gene_col, ("gene_id", "g", "gene", "barcode_id"), "gene", required=True)
            pk = _pick_npz(prior_col, ("prior_cell_id", "prior", "nuc_id", "cell_id"), "prior", required=False) if use_prior else None
            wk = _pick_npz(weight_col, ("weights", "weight", "w"), "weight", required=False)
            data = dict(
                x=np.array(d[xk]), y=np.array(d[yk]), z=(np.array(d[zk]) if zk else None), gene_id=np.array(d[gk]),
                prior_cell_id=(np.array(d[pk]) if pk else None), weights=(np.array(d[wk]) if wk else None),
                gene_names=(list(d["gene_names"]) if "gene_names" in ks else None),
            )
    elif __import__("septum._pbx", fromlist=["is_pbx_source"]).is_pbx_source(p_str):
        from ._pbx import iter_pbx_chunks
        _no_pbx_columns(x_col, y_col, z_col, gene_col, weight_col)
        unit_xy, unit_z = (1.0 if v is None else float(v) for v in (pixel_size_um, z_step_um))
        meta, chunks = iter_pbx_chunks(p_str, prior_col=(prior_col if use_prior else None))
        fx = (stage_dir / "x.f64").open("wb")
        fy = (stage_dir / "y.f64").open("wb")
        fz = (stage_dir / "z.f64").open("wb") if meta["has_z"] else None
        fg_raw = (stage_dir / "g_raw.i32").open("wb")
        fp = (stage_dir / "p.i64").open("wb") if meta["has_prior"] else None
        fw = (stage_dir / "w.f64").open("wb")
        fri = (stage_dir / "source_row_index.i64").open("wb")
        used = np.zeros(max(int(meta["n_genes"]), 1), dtype=bool)
        control = np.array([filter_controls and is_control_gene(g) for g in meta["gene_names"]], dtype=np.bool_)
        n_rows = n_dropped_controls = 0
        try:
            for xc, yc, zc, gc, pc, wc in chunks:
                rows = np.arange(n_rows, n_rows + gc.size, dtype=np.int64)
                n_rows += gc.size
                if control.any() and gc.size:
                    keep = ~control[gc]
                    n_dropped_controls += int(keep.size - keep.sum())
                    xc, yc, zc, gc, pc, wc, rows = (None if v is None else np.ascontiguousarray(v[keep]) for v in (xc, yc, zc, gc, pc, wc, rows))
                rows.tofile(fri)
                (xc * unit_xy).tofile(fx); (yc * unit_xy).tofile(fy)
                if fz is not None and zc is not None: (zc * unit_z).tofile(fz)
                gc.tofile(fg_raw)
                if gc.size:
                    mx = int(gc.max())
                    if mx >= used.size:
                        used = np.pad(used, (0, mx - used.size + 1))
                    used[gc] = True
                if fp is not None and pc is not None: pc.tofile(fp)
                wc.tofile(fw)
        finally:
            for fh in (fx, fy, fz, fg_raw, fp, fw, fri):
                if fh is not None: fh.close()
        (stage_dir / "filter_stats.json").write_text(json.dumps({"n_dropped_qv": 0, "n_dropped_controls": n_dropped_controls}), encoding="utf-8")
        active_ids = np.flatnonzero(used)
        remap = np.full(used.size, -1, dtype=np.int32)
        remap[active_ids] = np.arange(active_ids.size, dtype=np.int32)
        g_raw_p = stage_dir / "g_raw.i32"
        g_out_p = stage_dir / "g.i32"
        with g_raw_p.open("rb") as fin, g_out_p.open("wb") as fout:
            while True:
                buf = np.fromfile(fin, dtype=np.int32, count=2_000_000)
                if buf.size == 0:
                    break
                remap[buf].tofile(fout)
        (stage_dir / "g_orig.sha256").write_text(_sha256_column_file(Column(g_raw_p, np.int32), np.dtype("<i8")))
        g_raw_p.unlink()
        raw_gnames = meta["gene_names"]
        gnames = [raw_gnames[int(i)] if int(i) < len(raw_gnames) else str(int(i)) for i in active_ids]
        return (
            Column(stage_dir / "x.f64", np.float64),
            Column(stage_dir / "y.f64", np.float64),
            Column(g_out_p, np.int32),
            Column(stage_dir / "z.f64", np.float64) if fz is not None else None,
            Column(stage_dir / "p.i64", np.int64) if fp is not None else None,
            Column(stage_dir / "w.f64", np.float64),
        ), gnames
    else:
        # .csv via zero-SciPy load_transcripts + active-gene compaction!
        data = load_transcripts(
            p_str,
            x_col=x_col,
            y_col=y_col,
            z_col=z_col,
            gene_col=gene_col,
            prior_col=prior_col,
            weight_col=weight_col,
            min_qv=min_qv,
            filter_controls=filter_controls,
            pixel_size_um=pixel_size_um,
            z_step_um=z_step_um,
        )
    x = _c_aligned(data["x"], dtype=np.float64)
    y = _c_aligned(data["y"], dtype=np.float64)
    z = _c_aligned(data["z"], dtype=np.float64) if data.get("z") is not None else None
    g = _c_aligned(data["gene_id"], dtype=np.int32)
    pr = _c_aligned(data["prior_cell_id"], dtype=np.int64) if (use_prior and data.get("prior_cell_id") is not None) else None
    wt = _c_aligned(data["weights"], dtype=np.float64) if data.get("weights") is not None else None

    x.tofile(stage_dir / "x.f64")
    y.tofile(stage_dir / "y.f64")
    g.tofile(stage_dir / "g.i32")
    if z is not None: z.tofile(stage_dir / "z.f64")
    if pr is not None: pr.tofile(stage_dir / "p.i64")
    if wt is not None: wt.tofile(stage_dir / "w.f64")
    if data.get("source_row_index") is not None:
        _c_aligned(data["source_row_index"], dtype=np.int64).tofile(stage_dir / "source_row_index.i64")
    if data.get("transcript_id") is not None:
        tx_vals = data["transcript_id"]
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
            pq.write_table(pa.table({"transcript_id": pa.array(tx_vals)}), stage_dir / "transcript_id.parquet", compression="zstd")
        except ImportError:
            with (stage_dir / "transcript_id.txt").open("w", encoding="utf-8", newline="") as ftx:
                for v in np.asarray(tx_vals).tolist():
                    ftx.write(str(v).replace("\n", " ").replace("\r", " ") + "\n")
    (stage_dir / "filter_stats.json").write_text(
        json.dumps({"n_dropped_qv": int(data.get("n_dropped_qv", 0)), "n_dropped_controls": int(data.get("n_dropped_controls", 0))}),
        encoding="utf-8",
    )
    return (
        Column(stage_dir / "x.f64", np.float64),
        Column(stage_dir / "y.f64", np.float64),
        Column(stage_dir / "g.i32", np.int32),
        Column(stage_dir / "z.f64", np.float64) if z is not None else None,
        Column(stage_dir / "p.i64", np.int64) if pr is not None else None,
        Column(stage_dir / "w.f64", np.float64) if wt is not None else None,
    ), data.get("gene_names")


def segment_stream(
    x: Column | str | os.PathLike,
    y: Column | str | os.PathLike | None = None,
    gene_id: Column | None = None,
    z: Column | None = None,
    prior_cell_id: Column | None = None,
    weights: Column | None = None,
    *,
    output: str | os.PathLike | None = None,
    scratch: str | os.PathLike | None = None,
    x_col: str | None = None,
    y_col: str | None = None,
    z_col: str | None = None,
    gene_col: str | None = None,
    prior_col: str | None = None,
    weight_col: str | None = None,
    use_prior: bool = True,
    min_qv: float | None = 20.0,
    filter_controls: bool = True,
    pixel_size_um: float | None = None,
    z_step_um: float | None = None,
    n_threads: int = 0,
) -> SegmentationResult:
    """Segment all spatial transcripts using disk-backed observation columns.

    Accepts EITHER:
      1. High-level file path: ``segment_stream(input_path, output_dir, ...)``
         for ``.parquet``, ``.pbx`` (local or HTTP Range URL), ``.npz``, or ``.csv``.
      2. Low-level zero-copy columns: ``segment_stream(Column(x), Column(y), Column(gene),
         z=..., prior_cell_id=..., weights=..., output=output_dir, scratch=..., n_threads=...)``.
    """
    from . import resolve_threads
    n_threads = resolve_threads(n_threads)

    file_mode = isinstance(x, (str, os.PathLike))
    if file_mode:
        if output is None and isinstance(y, (str, os.PathLike)):
            output = y
            y = None
        if output is None:
            raise TypeError("output directory is required when calling segment_stream(input_path, output_dir)")
    elif output is None:
        raise TypeError("output directory is required")

    destination = Path(output)
    published = False
    gene_names = None
    with single_thread_blas(), ExitStack() as opened:
        destination.mkdir(mode=0o700)
        try:
            folder = destination if scratch is None else Path(scratch)
            folder.mkdir(parents=True, exist_ok=True)
            target = destination / "columns"
            with TemporaryDirectory(dir=folder) as work:
                stage = Path(work)
                if file_mode:
                    in_dir = stage / "in"
                    in_dir.mkdir()
                    cols, gene_names = _stage_file_to_columns(
                        x, in_dir, prior_col=prior_col, use_prior=use_prior,
                        x_col=x_col, y_col=y_col, z_col=z_col, gene_col=gene_col, weight_col=weight_col,
                        min_qv=min_qv, filter_controls=filter_controls, pixel_size_um=pixel_size_um, z_step_um=z_step_um,
                    )
                else:
                    cols = (x, y, gene_id, z, prior_cell_id, weights)
                args = _open(opened, cols)
                out_stage = destination / f".stage_{os.getpid()}"
                out_stage.mkdir(mode=0o700)
                try:
                    with (out_stage / "cell_id").open("x+b") as cells, (out_stage / "posterior").open("x+b") as post:
                        info = _Work(folder, int(n_threads)).solve(*args, cells, post)
                    if file_mode:
                        import shutil as _shutil
                        sri_src = in_dir / "source_row_index.i64"
                        if sri_src.is_file():
                            _shutil.move(str(sri_src), str(out_stage / "source_row_index"))
                            info["source_row_index_file"] = str(target / "source_row_index")
                        for tx_fn in ("transcript_id.parquet", "transcript_id.txt"):
                            tx_src = in_dir / tx_fn
                            if tx_src.is_file():
                                _shutil.move(str(tx_src), str(out_stage / tx_fn))
                                info["transcript_id_file"] = str(target / tx_fn)
                                break
                        fs_src = in_dir / "filter_stats.json"
                        if fs_src.is_file():
                            fstats = json.loads(fs_src.read_text(encoding="utf-8"))
                            info["n_dropped_qv"] = int(fstats.get("n_dropped_qv", 0))
                            info["n_dropped_controls"] = int(fstats.get("n_dropped_controls", 0))
                        # What was read stays beside the result, so that a table of it can be written without reading the file again.
                        kept = {"x": cols[0], "y": cols[1], "gene_id": cols[2], "z": cols[3]}
                        for name, col in kept.items():
                            if col is not None:
                                _shutil.move(str(col.path), str(out_stage / name))
                                kept[name] = Column(target / name, col.dtype)
                                info[name + "_file"] = str(target / name)
                        cols = (kept["x"], kept["y"], kept["gene_id"], kept["z"], *cols[4:])
                        for note in in_dir.glob("g_orig.sha256"):
                            _shutil.move(str(note), str(out_stage / note.name))
                    kernels.trim_heap()
                    _sync(out_stage)
                    out_stage.rename(target)
                    published = True
                    _sync(destination)
                    info["provenance"] = _streaming_provenance(cols, target, info, threads=n_threads)
                    (target / "g_orig.sha256").unlink(missing_ok=True)
                except Exception:
                    import shutil
                    shutil.rmtree(out_stage, ignore_errors=True)
                    raise
            _sync(destination.parent)
        finally:
            if not published:
                try:
                    destination.rmdir()
                except OSError:
                    pass

    def read(name: str, dtype):
        if not info["n_tx"]:
            return np.empty(0, dtype=dtype)
        return np.memmap(target / name, dtype=dtype, mode="r")

    return SegmentationResult(
        cell_id=read("cell_id", np.int64),
        posterior=read("posterior", np.float64),
        diagnostics=info,
        polygons=None,
        gene_names=gene_names,
    )
