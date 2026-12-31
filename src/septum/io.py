"""Input loaders for standard subcellular spatial transcriptomics formats."""
from __future__ import annotations

import os
import warnings
from pathlib import Path
from typing import Any

import numpy as np

_UNASSIGNED_STRS = (
    "", "0", "-1", "0.0", "-1.0", "UNASSIGNED", "None", "nan", "NaN", "NA", "<NA>",
)


def _check_scales(min_qv: float | None, pixel_size_um: float | None, z_step_um: float | None) -> None:
    """Refuse numbers that would silently drop every molecule or collapse the coordinates."""
    if min_qv is not None and not np.isfinite(float(min_qv)):
        raise ValueError(f"min_qv must be a finite number or None, got {min_qv!r}")
    for name, value in (("pixel_size_um", pixel_size_um), ("z_step_um", z_step_um)):
        if value is not None and not (np.isfinite(float(value)) and float(value) > 0.0):
            raise ValueError(f"{name} must be a finite number above 0, got {value!r}")


def _decode_str_with_missing(series, pd) -> tuple[np.ndarray, np.ndarray]:
    """Decode a pandas Series to a pure-str object array and boolean missing mask."""
    n = len(series)
    if n == 0:
        return np.empty(0, dtype=object), np.empty(0, dtype=np.bool_)
    is_na = series.isna().to_numpy(dtype=np.bool_)
    out = np.full(n, "", dtype=object)
    valid = ~is_na
    if not np.any(valid):
        return out, is_na

    non_null = series.loc[valid]
    if isinstance(non_null.dtype, pd.CategoricalDtype):
        cats = np.array(
            [
                c.decode("utf-8") if isinstance(c, (bytes, bytearray)) else str(c)
                for c in non_null.cat.categories
            ],
            dtype=object,
        )
        arr = cats[non_null.cat.codes.to_numpy()]
    else:
        inferred = pd.api.types.infer_dtype(non_null, skipna=True)
        if inferred == "string":
            arr = non_null.to_numpy(dtype=object)
        elif inferred == "bytes":
            if non_null.dtype == object:
                arr = non_null.str.decode("utf-8").to_numpy(dtype=object)
            else:
                raw = non_null.to_numpy(dtype=object)
                arr = np.array([v.decode("utf-8") for v in raw], dtype=object)
        elif non_null.dtype == object:
            raw = non_null.to_numpy(dtype=object)
            arr = np.array(
                [v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in raw],
                dtype=object,
            )
        else:
            arr = non_null.astype(str).to_numpy(dtype=object)
    out[valid] = arr
    return out, is_na


def _load_finite_float_col(df, col: str, label: str) -> np.ndarray:
    arr = df[col].to_numpy(dtype=np.float64, na_value=np.nan)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} column '{col}' contains missing or non-finite values.")
    return arr



def _encode_pbx_prior_column(raw: Any, n_cells: int, col_label: str) -> np.ndarray:
    """Map a per-cell PBX column (integer, float, string, or category) to non-negative int64 IDs."""
    arr = np.asarray(raw)
    if arr.ndim != 1 or arr.shape[0] != n_cells:
        raise ValueError(f"PBX prior column '{col_label}' must be 1D of length {n_cells}, got {arr.shape}.")
    if arr.dtype.kind == "b":
        raise ValueError(f"Prior column '{col_label}' is boolean; expected integer or string cell IDs.")
    if arr.dtype.kind in ("i", "u"):
        if arr.dtype.kind == "u" and arr.size > 0 and int(arr.max()) > np.iinfo(np.int64).max:
            raise ValueError(f"Prior column '{col_label}' has IDs exceeding int64 range.")
        # Shift 0-based non-negative cluster codes? No: preserve positive integer IDs and map <= 0 -> 0,
        # unless all values are >= 0 categorical codes; wait: integer cluster IDs in PBX are often 0..K-1!
        # Map every non-negative integer deterministically to positive IDs when column is 0-based, or keep >0:
        out = np.zeros(n_cells, dtype=np.int64)
        valid = arr >= 0
        if np.any(valid):
            _, inv = np.unique(arr[valid], return_inverse=True)
            out[valid] = inv + 1
        return out
    if arr.dtype.kind == "f":
        vals = arr.astype(np.float64, copy=False)
        if np.any(np.isinf(vals)):
            raise ValueError(f"Prior column '{col_label}' contains non-finite values.")
        is_un = np.isnan(vals) | (vals < 0.0)
        out = np.zeros(n_cells, dtype=np.int64)
        if np.any(~is_un):
            pos = vals[~is_un]
            if np.any(np.floor(pos) != pos) or np.any(pos >= float(1 << 63)):
                raise ValueError(f"Float prior column '{col_label}' contains non-integer or out-of-range IDs.")
            _, inv = np.unique(pos.astype(np.int64), return_inverse=True)
            out[~is_un] = inv + 1
        return out
    # String / bytes / object categories
    strs = np.array(
        [
            "" if v is None else (v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v))
            for v in arr.tolist()
        ],
        dtype=object,
    )
    un = np.isin(strs, _UNASSIGNED_STRS)
    out = np.zeros(n_cells, dtype=np.int64)
    if np.any(~un):
        _, inv = np.unique(strs[~un], return_inverse=True)
        out[~un] = inv + 1
    return out


def load_pbx(
    path: str | os.PathLike[str],
    prior_col: str | None = None,
    *,
    filter_controls: bool = True,
    pixel_size_um: float | None = None,
    z_step_um: float | None = None,
    force_gene_fallback: bool = False,
) -> dict[str, Any]:
    """Load a Panbiota ``.pbx`` file or HTTP(S) Range URL into weighted spatial transcript arrays.

    Reads physical ``cell/spatial`` 2D/3D coordinates (rejecting embedding-only ``cell/xy`` files),
    expands strictly positive sparse ``counts`` entries to weighted transcript
    rows compatible with :func:`septum.segment`, reads ``gene/name`` (falling
    back to ``gene/id``), and optionally maps ``prior_col`` (for example
    ``"cell/cluster"``, ``"cell/domain"``, or ``"cell"`` for 1-based cell index)
    to positive ``int64`` prior labels. Uses pure NumPy + stdlib ``zlib`` with
    zero SciPy dependency. Control probes are left out as for every other format
    (``filter_controls``), and ``source_row_index`` numbers the positive entries of
    the file, cell by cell, before that.
    """
    _check_scales(None, pixel_size_um, z_step_um)
    from ._pbx import PbxError, PbxReader, _try_panbiota_atlas_open

    src = os.fspath(path)
    if not src.lower().startswith(("http://", "https://")) and not Path(src).is_file():
        raise FileNotFoundError(f"PBX file not found: {src}")

    # Optional delegation to panbiota_atlas.PbxFile when installed and no fallback forced
    ext_reader = None if force_gene_fallback else _try_panbiota_atlas_open(src)
    if ext_reader is not None:
        try:
            with ext_reader as pf:
                coords = pf.spatial() if hasattr(pf, "spatial") else None
                if coords is None:
                    raise PbxError(
                        f"PBX file {src!r} lacks physical spatial coordinates (cell/spatial); "
                        "dissociated embedding-only cell/xy files cannot be segmented."
                    )
                coords = np.asarray(coords, dtype=np.float64)
                n_cells = int(coords.shape[0])
                if coords.ndim != 2 or coords.shape[1] < 2:
                    raise ValueError(f"PBX spatial coordinates must have shape (N, >=2), got {coords.shape}.")
                if not np.all(np.isfinite(coords[:, : min(3, coords.shape[1])])):
                    raise ValueError("PBX spatial coordinates contain non-finite values.")
                gnames = list(pf.gene_names()) if hasattr(pf, "gene_names") else None
                if not gnames and hasattr(pf, "gene_ids"):
                    gnames = list(pf.gene_ids())
                # Stream pure-NumPy cell chunks without importing scipy
                if hasattr(pf, "iter_cell_chunks"):
                    c_list, g_list, v_list = [], [], []
                    for chunk in pf.iter_cell_chunks():
                        a, b, indptr, idx, vals = chunk[:5]
                        if len(vals) == 0:
                            continue
                        sizes = np.diff(indptr) if len(indptr) == (b - a + 1) else indptr
                        c_list.append(np.repeat(np.arange(a, b, dtype=np.int64), np.asarray(sizes, dtype=np.int64)))
                        g_list.append(np.asarray(idx, dtype=np.int32))
                        v_list.append(np.asarray(vals, dtype=np.float64))
                    if c_list:
                        cell_idx = np.concatenate(c_list)
                        gene_idx = np.concatenate(g_list)
                        vals_arr = np.concatenate(v_list)
                    else:
                        cell_idx = np.empty(0, dtype=np.int64)
                        gene_idx = np.empty(0, dtype=np.int32)
                        vals_arr = np.empty(0, dtype=np.float64)
                else:
                    raise RuntimeError("fallback_to_builtin_reader")
                prior_cell = None
                if prior_col is not None:
                    cname = prior_col[5:] if prior_col.startswith("cell/") else prior_col
                    avail = set(pf.cell_columns) if hasattr(pf, "cell_columns") else set()
                    if cname in avail:
                        prior_cell = _encode_pbx_prior_column(pf.cell_column(cname), n_cells, prior_col)
                    elif cname.lower() in ("cell", "cell_index", "cell_id"):
                        prior_cell = np.arange(1, n_cells + 1, dtype=np.int64)
                    else:
                        raise ValueError(f"PBX prior column {prior_col!r} not found; available: {sorted(avail)}")
        except RuntimeError:
            ext_reader = None

    if ext_reader is None:
        with PbxReader(src) as r:
            coords = r.spatial()
            if coords is None:
                raise PbxError(
                    f"PBX file {src!r} lacks physical spatial coordinates (cell/spatial); "
                    "dissociated embedding-only cell/xy files cannot be segmented."
                )
            coords = np.asarray(coords, dtype=np.float64)
            if coords.ndim != 2 or coords.shape[0] != r.n_cells or coords.shape[1] < 2:
                raise ValueError(
                    f"PBX spatial coordinates must have shape ({r.n_cells}, >=2), got {coords.shape}."
                )
            if not np.all(np.isfinite(coords[:, : min(3, coords.shape[1])])):
                raise ValueError("PBX spatial coordinates contain non-finite values.")
            gnames = r.gene_names()
            cell_idx, gene_idx, vals_arr = r.read_counts_coo(force_gene_fallback=force_gene_fallback)
            prior_cell = None
            if prior_col is not None:
                cname = prior_col[5:] if prior_col.startswith("cell/") else prior_col
                if cname in r.cell_columns:
                    prior_cell = _encode_pbx_prior_column(r.cell_column(cname), r.n_cells, prior_col)
                elif cname.lower() in ("cell", "cell_index", "cell_id"):
                    prior_cell = np.arange(1, r.n_cells + 1, dtype=np.int64)
                else:
                    raise ValueError(
                        f"PBX prior column {prior_col!r} not found; available: {sorted(r.cell_columns)}"
                    )

    if vals_arr.size > 0:
        if not np.all(np.isfinite(vals_arr)) or float(vals_arr.min()) < 0.0:
            raise ValueError("PBX counts contain negative or non-finite values.")
        pos_mask = vals_arr > 0.0
        if not np.all(pos_mask):
            cell_idx = cell_idx[pos_mask]
            gene_idx = gene_idx[pos_mask]
            vals_arr = vals_arr[pos_mask]

    names = [str(g) for g in (gnames or [])]
    source_row_index = np.arange(cell_idx.size, dtype=np.int64)
    control = np.array([is_control_gene(g) for g in names], dtype=np.bool_) if filter_controls else np.zeros(0, dtype=np.bool_)
    if control.any() and gene_idx.size:
        keep = ~control[gene_idx]
        cell_idx, gene_idx, vals_arr, source_row_index = cell_idx[keep], gene_idx[keep], vals_arr[keep], source_row_index[keep]
        n_dropped_controls = int(keep.size - cell_idx.size)
    else:
        n_dropped_controls = 0

    unit_xy, unit_z = (1.0 if v is None else float(v) for v in (pixel_size_um, z_step_um))
    x_arr = coords[cell_idx, 0].astype(np.float64, copy=True) * unit_xy
    y_arr = coords[cell_idx, 1].astype(np.float64, copy=True) * unit_xy
    z_arr = coords[cell_idx, 2].astype(np.float64, copy=True) * unit_z if coords.shape[1] >= 3 else None
    prior_arr = prior_cell[cell_idx].astype(np.int64, copy=True) if prior_cell is not None else None
    return {
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "gene_id": gene_idx.astype(np.int32, copy=False),
        "gene_names": names,
        "prior_cell_id": prior_arr,
        "weights": vals_arr.astype(np.float64, copy=False),
        "source_row_index": source_row_index,
        "n_dropped_qv": 0,
        "n_dropped_controls": n_dropped_controls,
    }


def _no_pbx_columns(*columns: str | None) -> None:
    """A .pbx file has fixed places for coordinates, genes and counts; only the prior can be chosen."""
    named = [f"{k}={v!r}" for k, v in zip(("x_col", "y_col", "z_col", "gene_col", "weight_col"), columns) if v is not None]
    if named:
        raise ValueError(f"{', '.join(named)} cannot be chosen in a .pbx file: it stores coordinates, genes and counts in fixed places.")


_CONTROL_GENE_PREFIXES = (
    "negcontrolprobe",
    "negcontrolcodeword",
    "unassignedcodeword",
    "deprecatedcodeword",
    "blank_",
    "blank-",
    "negprb",
    "systemcontrol",
)


def is_control_gene(name: str) -> bool:
    """Return True if a transcript feature name is a non-biological control or blank codeword."""
    low = str(name).strip().lower()
    return low.startswith(_CONTROL_GENE_PREFIXES)


def _read_csv(pd, path, **how):
    """pandas.read_csv with every number right to the last bit, as Python and the readers without pandas give it.

    Before pandas 3.1 this has to be asked for; from then on it is so, and asking is deprecated."""
    if tuple(int(v) for v in pd.__version__.split(".")[:2]) < (3, 1):
        how["float_precision"] = "round_trip"
    return pd.read_csv(path, **how)


def _load_visium_hd_dir(
    root: Path,
    *,
    filter_controls: bool = True,
) -> dict[str, Any]:
    """Load a 10x Visium HD binned output directory (e.g. square_002um) into weighted spatial rows."""
    import pandas as pd

    h5_candidates = [
        root / "filtered_feature_bc_matrix.h5",
        root / "raw_feature_bc_matrix.h5",
    ]
    h5_path = next((p for p in h5_candidates if p.is_file()), None)
    if h5_path is None:
        raise FileNotFoundError(f"Visium HD directory {root} lacks filtered_feature_bc_matrix.h5 or raw_feature_bc_matrix.h5")
    pos_candidates = [
        root / "spatial" / "tissue_positions.parquet",
        root / "spatial" / "tissue_positions.csv",
        root / "spatial" / "tissue_positions_list.csv",
    ]
    pos_path = next((p for p in pos_candidates if p.is_file()), None)
    if pos_path is None:
        raise FileNotFoundError(f"Visium HD directory {root} lacks spatial/tissue_positions.parquet or .csv")

    if pos_path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        pos_df = pq.read_table(pos_path).to_pandas()
    else:
        pos_df = _read_csv(pd, pos_path)
    bc_col = "barcode" if "barcode" in pos_df.columns else pos_df.columns[0]
    bcs_pos = np.array([v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in pos_df[bc_col].tolist()], dtype=object)

    sf_path = root / "spatial" / "scalefactors_json.json"
    um_per_px: float | None = None
    if sf_path.is_file():
        import json
        sf = json.loads(sf_path.read_text(encoding="utf-8"))
        if "microns_per_pixel" in sf and float(sf["microns_per_pixel"]) > 0:
            um_per_px = float(sf["microns_per_pixel"])
        elif "spot_diameter_fullres" in sf and float(sf["spot_diameter_fullres"]) > 0:
            bin_um = 2.0 if "002" in root.name else (8.0 if "008" in root.name else 2.0)
            um_per_px = bin_um / float(sf["spot_diameter_fullres"])
    if "pxl_col_in_fullres" in pos_df.columns and "pxl_row_in_fullres" in pos_df.columns:
        scale = um_per_px if um_per_px is not None else 1.0
        px_x = pos_df["pxl_col_in_fullres"].to_numpy(dtype=np.float64) * scale
        px_y = pos_df["pxl_row_in_fullres"].to_numpy(dtype=np.float64) * scale
    elif "array_col" in pos_df.columns and "array_row" in pos_df.columns:
        bin_um = 2.0 if "002" in root.name else (8.0 if "008" in root.name else 2.0)
        px_x = pos_df["array_col"].to_numpy(dtype=np.float64) * bin_um
        px_y = pos_df["array_row"].to_numpy(dtype=np.float64) * bin_um
    else:
        raise ValueError(f"Could not find spatial coordinates in {pos_path}")
    bc_to_xy = {str(b): (float(xv), float(yv)) for b, xv, yv in zip(bcs_pos, px_x, px_y)}

    import h5py
    with h5py.File(h5_path, "r") as hf:
        grp = hf["matrix"] if "matrix" in hf else hf[next(iter(hf.keys()))]
        data_arr = np.asarray(grp["data"][:], dtype=np.float64)
        indices = np.asarray(grp["indices"][:], dtype=np.int32)
        indptr = np.asarray(grp["indptr"][:], dtype=np.int64)
        barcodes = [v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in grp["barcodes"][:]]
        feat = grp["features"] if "features" in grp else grp
        raw_g = feat["name"][:] if "name" in feat else feat["id"][:]
        raw_gnames = [v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else str(v) for v in raw_g]

    n_bins = len(barcodes)
    bx = np.full(n_bins, np.nan, dtype=np.float64)
    by = np.full(n_bins, np.nan, dtype=np.float64)
    for i, b in enumerate(barcodes):
        xy = bc_to_xy.get(b)
        if xy is not None:
            bx[i], by[i] = xy
    counts_per_bin = np.diff(indptr)
    bin_idx = np.repeat(np.arange(n_bins, dtype=np.int64), counts_per_bin)
    x_arr = bx[bin_idx]
    y_arr = by[bin_idx]
    valid = np.isfinite(x_arr) & np.isfinite(y_arr) & (data_arr > 0.0)
    n_dropped_ctrl = 0
    if filter_controls:
        ctrl_gene = np.array([is_control_gene(gn) for gn in raw_gnames], dtype=np.bool_)
        if np.any(ctrl_gene):
            is_ctrl_row = ctrl_gene[indices]
            n_dropped_ctrl = int(np.sum(valid & is_ctrl_row))
            valid &= ~is_ctrl_row
    x_arr = np.ascontiguousarray(x_arr[valid], dtype=np.float64)
    y_arr = np.ascontiguousarray(y_arr[valid], dtype=np.float64)
    w_arr = np.ascontiguousarray(data_arr[valid], dtype=np.float64)
    g_raw = indices[valid]
    if g_raw.size:
        ug, g_compact = np.unique(g_raw, return_inverse=True)
        gene_names = [raw_gnames[int(i)] for i in ug]
        gene_id = g_compact.astype(np.int32)
    else:
        gene_names = []
        gene_id = np.empty(0, dtype=np.int32)
    return {
        "x": x_arr,
        "y": y_arr,
        "z": None,
        "gene_id": gene_id,
        "gene_names": gene_names,
        "prior_cell_id": None,
        "weights": w_arr,
        "n_dropped_qv": 0,
        "n_dropped_controls": n_dropped_ctrl,
    }



def _arrow_str_col(col) -> tuple[np.ndarray, np.ndarray]:
    """Decode a PyArrow ChunkedArray/Array of string/binary/scalar values to (str array, is_missing)."""
    raw = col.to_pylist()
    na = np.zeros(len(raw), dtype=np.bool_)
    out: list[str] = []
    for i, v in enumerate(raw):
        if v is None:
            na[i] = True
            out.append("")
        elif isinstance(v, (bytes, bytearray, memoryview)):
            out.append(bytes(v).decode("utf-8", errors="replace"))
        else:
            s = str(v)
            if isinstance(v, float) and np.isnan(v):
                na[i] = True
                out.append("")
            else:
                out.append(s)
    return np.asarray(out, dtype=object), na


def _arrow_float_col(col, name: str, label: str) -> np.ndarray:
    """Convert a PyArrow column to finite float64 NumPy array, rejecting missing/non-finite values."""
    import pyarrow as pa
    if pa.types.is_boolean(col.type):
        raise ValueError(f"{label} column '{name}' cannot be boolean.")
    if col.null_count > 0:
        raise ValueError(f"{label} column '{name}' contains missing or non-finite values.")
    try:
        arr = np.asarray(col.to_numpy(zero_copy_only=False), dtype=np.float64)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"{label} column '{name}' must be numeric.") from exc
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} column '{name}' contains missing or non-finite values.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _load_parquet_arrow(
    p: Path,
    *,
    x_col: str | None,
    y_col: str | None,
    z_col: str | None,
    gene_col: str | None,
    prior_col: str | None,
    weight_col: str | None,
    min_qv: float | None,
    filter_controls: bool,
    pixel_size_um: float | None,
    z_step_um: float | None,
    x_cands: list[str],
    y_cands: list[str],
    z_cands: list[str],
    g_cands: list[str],
    p_cands: list[str],
    w_cands: list[str],
) -> dict[str, Any]:
    """Pure-PyArrow column-projected Parquet reader (zero pandas dependency, minimal peak RAM)."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    def _pick(avail: set[str], explicit, candidates, label, required=True):
        if explicit is not None:
            if explicit not in avail:
                raise ValueError(f"Requested {label} column '{explicit}' not in {sorted(avail)}")
            return explicit
        for c in candidates:
            if c in avail:
                return c
        if required:
            raise ValueError(f"Could not infer {label} column from {sorted(avail)}")
        return None

    schema_cols = set(pq.read_schema(p).names)
    xc = _pick(schema_cols, x_col, x_cands, "x")
    yc = _pick(schema_cols, y_col, y_cands, "y")
    zc = _pick(schema_cols, z_col, z_cands, "z", required=False)
    gc = _pick(schema_cols, gene_col, g_cands, "gene")
    pc = _pick(schema_cols, prior_col, p_cands, "prior", required=False)
    wc = _pick(schema_cols, weight_col, w_cands, "weight", required=False)

    xy_is_px = xc in ("x_global_px", "y_global_px") or yc in ("x_global_px", "y_global_px")
    if xy_is_px and zc is not None and pixel_size_um is None:
        warnings.warn(
            f"Auto-detected pixel coordinates ({xc}, {yc}) alongside Z column '{zc}' without pixel_size_um; "
            "pass pixel_size_um (e.g., 0.12028 for CosMx 1K/6K) and z_step_um (e.g., 0.8) to align XY and Z units.",
            UserWarning, stacklevel=3,
        )

    need: list[str] = []
    for c in (xc, yc, zc, gc, pc, wc):
        if c is not None and c not in need:
            need.append(c)
    use_xenium_ov = pc is None and "overlaps_nucleus" in schema_cols and "cell_id" in schema_cols
    if use_xenium_ov:
        for c in ("overlaps_nucleus", "cell_id"):
            if c not in need:
                need.append(c)
    has_qv = min_qv is not None and "qv" in schema_cols
    if has_qv and "qv" not in need:
        need.append("qv")
    has_tx_id = "transcript_id" in schema_cols
    if has_tx_id and "transcript_id" not in need:
        need.append("transcript_id")

    tbl = pq.read_table(p, columns=need)
    n_rows = int(tbl.num_rows)
    n_dropped_qv = 0
    n_dropped_controls = 0
    keep = np.ones(n_rows, dtype=np.bool_)

    if has_qv and n_rows > 0:
        qv_col = tbl.column("qv")
        qv_arr = np.asarray(
            [np.nan if v is None else float(v) for v in qv_col.to_pylist()]
            if qv_col.null_count > 0 else qv_col.to_numpy(zero_copy_only=False),
            dtype=np.float64,
        )
        ok_qv = np.isfinite(qv_arr) & (qv_arr >= float(min_qv))
        n_dropped_qv = int(np.sum(~ok_qv))
        keep &= ok_qv
        tbl = tbl.drop(["qv"])

    g_str, g_na = _arrow_str_col(tbl.column(gc))
    if np.any(g_na & keep):
        raise ValueError(f"Gene column '{gc}' contains missing values.")
    if filter_controls and n_rows > 0:
        is_ctrl = np.array([is_control_gene(s) if keep[i] else False for i, s in enumerate(g_str)], dtype=np.bool_)
        n_dropped_controls = int(np.sum(is_ctrl))
        keep &= ~is_ctrl
    tbl = tbl.drop([gc])

    if not np.all(keep):
        source_row_index = np.flatnonzero(keep).astype(np.int64)
        tbl = tbl.filter(pa.array(keep))
        g_str = g_str[keep]
    else:
        source_row_index = np.arange(n_rows, dtype=np.int64)
    n_kept = int(tbl.num_rows)
    gene_names, gene_id = np.unique(g_str, return_inverse=True)

    prior = None
    if pc is not None:
        pcol = tbl.column(pc)
        pt = pcol.type
        if pa.types.is_boolean(pt):
            raise ValueError(f"Prior column '{pc}' is boolean; expected integer or string cell IDs.")
        if pa.types.is_integer(pt):
            if pa.types.is_unsigned_integer(pt):
                arr_u = np.asarray(pcol.fill_null(0).to_numpy(zero_copy_only=False))
                if arr_u.size and int(arr_u.max()) > np.iinfo(np.int64).max:
                    raise ValueError(f"Prior column '{pc}' has IDs exceeding int64 range.")
                prior = arr_u.astype(np.int64)
            else:
                prior = np.maximum(np.asarray(pcol.fill_null(0).to_numpy(zero_copy_only=False), dtype=np.int64), 0)
        elif pa.types.is_floating(pt):
            vals = np.asarray(
                [np.nan if v is None else float(v) for v in pcol.to_pylist()]
                if pcol.null_count > 0 else pcol.to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            if np.any(np.isinf(vals)):
                raise ValueError(f"Prior column '{pc}' contains non-finite values.")
            is_un = np.isnan(vals) | (vals <= 0.0)
            prior = np.zeros(n_kept, dtype=np.int64)
            if np.any(~is_un):
                pos_vals = vals[~is_un]
                if np.any(np.floor(pos_vals) != pos_vals) or np.any(pos_vals >= float(1 << 63)):
                    raise ValueError(f"Float prior column '{pc}' contains non-integer or out-of-range IDs.")
                prior[~is_un] = pos_vals.astype(np.int64)
        else:
            ps, ps_na = _arrow_str_col(pcol)
            un = ps_na | np.isin(ps, _UNASSIGNED_STRS)
            prior = np.zeros(n_kept, dtype=np.int64)
            if np.any(~un):
                _, inv = np.unique(ps[~un], return_inverse=True)
                prior[~un] = inv + 1
        tbl = tbl.drop([pc])
    elif use_xenium_ov:
        ov_col = tbl.column("overlaps_nucleus")
        ot = ov_col.type
        if pa.types.is_boolean(ot):
            ov = np.asarray(ov_col.fill_null(False).to_numpy(zero_copy_only=False), dtype=np.bool_)
        elif pa.types.is_integer(ot) or pa.types.is_floating(ot):
            ov_v = np.asarray(
                [np.nan if v is None else float(v) for v in ov_col.to_pylist()]
                if ov_col.null_count > 0 else ov_col.to_numpy(zero_copy_only=False),
                dtype=np.float64,
            )
            ov = ov_v == 1.0
        else:
            ov_str, ov_na = _arrow_str_col(ov_col)
            ov = np.zeros(n_kept, dtype=np.bool_)
            for idx_o, raw in enumerate(ov_str):
                if ov_na[idx_o]:
                    continue
                tok = raw.strip().lower()
                if tok in ("true", "1", "1.0"):
                    ov[idx_o] = True
                elif tok not in ("false", "0", "0.0", ""):
                    try:
                        if float(tok) == 1.0:
                            ov[idx_o] = True
                    except ValueError:
                        pass
        cs, cs_na = _arrow_str_col(tbl.column("cell_id"))
        un = (~ov) | cs_na | np.isin(cs, _UNASSIGNED_STRS)
        prior = np.zeros(n_kept, dtype=np.int64)
        if np.any(~un):
            _, inv = np.unique(cs[~un], return_inverse=True)
            prior[~un] = inv + 1
        tbl = tbl.drop(["overlaps_nucleus", "cell_id"])

    x_arr = _arrow_float_col(tbl.column(xc), xc, "Coordinate")
    tbl = tbl.drop([xc])
    y_arr = _arrow_float_col(tbl.column(yc), yc, "Coordinate")
    tbl = tbl.drop([yc])
    if pixel_size_um is not None:
        x_arr = x_arr * float(pixel_size_um)
        y_arr = y_arr * float(pixel_size_um)
    z_arr = None
    if zc is not None:
        z_arr = _arrow_float_col(tbl.column(zc), zc, "Coordinate")
        tbl = tbl.drop([zc])
        if z_step_um is not None:
            z_arr = z_arr * float(z_step_um)
    weights = None
    if wc is not None:
        weights = _arrow_float_col(tbl.column(wc), wc, "Weight")
        tbl = tbl.drop([wc])
    tx_id = None
    if has_tx_id:
        tcol = tbl.column("transcript_id")
        if pa.types.is_string(tcol.type) or pa.types.is_large_string(tcol.type) or pa.types.is_binary(tcol.type):
            tx_id, _ = _arrow_str_col(tcol)
        else:
            tx_id = np.asarray(tcol.to_numpy(zero_copy_only=False))
    del tbl
    out: dict[str, Any] = {
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "gene_id": gene_id.astype(np.int32),
        "gene_names": [str(g) for g in gene_names],
        "prior_cell_id": prior,
        "weights": weights,
        "source_row_index": source_row_index,
        "n_dropped_qv": n_dropped_qv,
        "n_dropped_controls": n_dropped_controls,
    }
    if tx_id is not None:
        out["transcript_id"] = tx_id
    return out

# What a table of text may say for "nothing here" (as pandas reads it).
_MISSING = frozenset((
    "", "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND", "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None",
    "n/a", "nan", "null",
))


class _Words:
    """A column of text: every different word once, and the number of the word in every row."""

    def __init__(self) -> None:
        self.number: dict[str, int] = {}
        self.rows: list[np.ndarray] = []

    def add(self, column: list[str]) -> None:
        number = self.number
        self.rows.append(np.fromiter((number.setdefault(w, len(number)) for w in column), dtype=np.int64, count=len(column)))

    def read(self) -> tuple[str, np.ndarray, np.ndarray, np.ndarray]:
        """The kind of the column (int, float, bool or str), the value of every word, which words say nothing, and the words by row."""
        words = list(self.number)
        missing = np.array([w.strip() in _MISSING for w in words], dtype=np.bool_)
        full = [w for w, m in zip(words, missing) if not m]
        rows = np.concatenate(self.rows) if self.rows else np.empty(0, dtype=np.int64)
        for kind, cast in (("int", int), ("float", float), ("bool", lambda w: {"true": True, "false": False}[w.strip().lower()])):
            if not full or "_" in "".join(full):
                break
            try:
                values = [cast(w) for w in full]
            except (ValueError, KeyError):
                continue
            if kind == "int" and missing.any():
                kind, values = "float", [float(v) for v in values]
            out = np.empty(len(words), dtype=object)
            out[~missing] = values
            return kind, out, missing, rows
        out = np.empty(len(words), dtype=object)
        out[:] = words
        return "str", out, missing, rows

    def text(self) -> tuple[np.ndarray, np.ndarray]:
        """Every row as text, a number written as a number is, and which rows say nothing."""
        _, values, missing, rows = self.read()
        words = np.array(["" if m else str(v) for v, m in zip(values, missing)], dtype=object)
        return words[rows] if words.size else np.empty(0, dtype=object), missing[rows] if words.size else np.empty(0, dtype=np.bool_)


def _text_rows(p: Path, tab: bool, notes: bool):
    """The rows of a table of text, packed (.gz, .bz2, .xz) or not, the header first."""
    import csv

    pack = p.suffix.lower()
    if pack == ".zst":
        raise ValueError(f"{p.name}: reading .zst text needs pandas and zstandard; unpack it first, or run: pip install \"septum[io]\" zstandard")
    opener = open
    if pack in (".gz", ".bz2", ".xz"):
        opener = __import__({".gz": "gzip", ".bz2": "bz2", ".xz": "lzma"}[pack]).open
    with opener(p, "rt", encoding="utf-8-sig", newline="") as f:
        lines = (line for line in f if not line.startswith("#")) if notes else f
        try:
            for row in csv.reader(lines, delimiter="\t" if tab else ","):
                if row:
                    yield row
        except (EOFError, csv.Error, OSError) as exc:
            raise ValueError(f"{p.name} is not a readable table of text: {exc}") from exc


def _load_text(p: Path, tab: bool, notes: bool, pick, min_qv: float | None, filter_controls: bool, pixel_size_um: float | None, z_step_um: float | None) -> dict[str, Any]:
    """A table of text with nothing but the standard library: the same arrays that pandas gives, half a million rows at a time."""
    from itertools import islice

    source = _text_rows(p, tab, notes)
    head = next(source, None)
    if head is None:
        raise ValueError(f"{p.name} is empty.")
    xc, yc, zc, gc, pc, wc = pick(set(head))
    own = pc is None and "overlaps_nucleus" in head and "cell_id" in head
    at = {name: head.index(name) for name in head}
    numbers: dict[str, list[np.ndarray]] = {c: [] for c in (xc, yc, zc, wc, "qv" if min_qv is not None and "qv" in at else None) if c is not None}
    words = {c: _Words() for c in ((gc, pc) if pc else (gc, "overlaps_nucleus", "cell_id") if own else (gc,))}
    tx: list[str] | None = [] if "transcript_id" in at else None

    def number(w: str) -> float:
        return float("nan") if w.strip() in _MISSING else float(w)

    n = 0
    while block := list(islice(source, 1 << 19)):
        if any(len(r) != len(head) for r in block):
            bad = next(r for r in block if len(r) != len(head))
            raise ValueError(f"{p.name}: a row has {len(bad)} fields where the header has {len(head)}: {bad[:6]}")
        n += len(block)
        for c, parts in numbers.items():
            try:
                parts.append(np.fromiter((number(r[at[c]]) for r in block), dtype=np.float64, count=len(block)))
            except ValueError as exc:
                raise ValueError(f"Column '{c}' must be numeric: {exc}") from exc
        for c, w in words.items():
            w.add([r[at[c]] for r in block])
        if tx is not None:
            tx += [r[at["transcript_id"]] for r in block]

    def joined(c: str) -> np.ndarray:
        return np.concatenate(numbers[c]) if numbers[c] else np.empty(0, dtype=np.float64)

    keep = np.ones(n, dtype=np.bool_)
    n_dropped_qv = n_dropped_controls = 0
    if "qv" in numbers and n:
        qv = joined("qv")
        ok = np.isfinite(qv) & (qv >= float(min_qv))
        n_dropped_qv = int((~ok).sum())
        keep &= ok
    genes, missing = words[gc].text()
    if np.any(missing & keep):
        raise ValueError(f"Gene column '{gc}' contains missing values.")
    if filter_controls and n:
        which, back = np.unique(genes, return_inverse=True)
        control = np.array([is_control_gene(g) for g in which], dtype=np.bool_)[back] & keep
        n_dropped_controls = int(control.sum())
        keep &= ~control
    gene_names, gene_id = np.unique(genes[keep], return_inverse=True)

    def named(ids: np.ndarray, on: np.ndarray) -> np.ndarray:
        """Numbers for the cells that are named by text, in the order of their names."""
        out = np.zeros(ids.size, dtype=np.int64)
        if on.any():
            out[on] = np.unique(ids[on], return_inverse=True)[1] + 1
        return out

    prior = None
    if pc is not None:
        kind, values, missing, rows = words[pc].read()
        if kind == "bool":
            raise ValueError(f"Prior column '{pc}' is boolean; expected integer or string cell IDs.")
        if kind == "str":
            ids, missing = words[pc].text()
            prior = named(ids, ~(missing | np.isin(ids, _UNASSIGNED_STRS)))
        else:
            used = np.zeros(len(values), dtype=np.bool_)
            used[rows[keep]] = True
            code = np.zeros(len(values), dtype=np.int64)
            for i, v in enumerate(values):
                if missing[i] or not used[i] or v != v:
                    continue
                if v in (float("inf"), float("-inf")):
                    raise ValueError(f"Prior column '{pc}' contains non-finite values.")
                if v > 0:
                    if v != int(v) or v >= 1 << 63:
                        raise ValueError(f"Prior column '{pc}' contains non-integer or out-of-range IDs.")
                    code[i] = int(v)
            prior = code[rows]
        prior = prior[keep]
    elif own:
        kind, values, missing, rows = words["overlaps_nucleus"].read()

        def inside(v: Any) -> bool:
            word = str(v).strip().lower()
            try:
                return word == "true" or word != "false" and float(word) == 1.0
            except ValueError:
                return False

        over = np.array([not m and inside(v) for v, m in zip(values, missing)], dtype=np.bool_)[rows] if n else np.empty(0, dtype=np.bool_)
        ids, missing = words["cell_id"].text()
        prior = named(ids[keep], (over & ~missing & ~np.isin(ids, _UNASSIGNED_STRS))[keep])

    def coordinates(c: str | None, label: str, unit: float | None) -> np.ndarray | None:
        if c is None:
            return None
        v = joined(c)[keep]
        if not np.all(np.isfinite(v)):
            raise ValueError(f"{label} column '{c}' contains missing or non-finite values.")
        return v if unit is None else v * float(unit)

    out: dict[str, Any] = {
        "x": coordinates(xc, "Coordinate", pixel_size_um),
        "y": coordinates(yc, "Coordinate", pixel_size_um),
        "z": coordinates(zc, "Coordinate", z_step_um),
        "gene_id": gene_id.astype(np.int32),
        "gene_names": [str(g) for g in gene_names],
        "prior_cell_id": prior,
        "weights": coordinates(wc, "Weight", None),
        "source_row_index": np.flatnonzero(keep).astype(np.int64),
        "n_dropped_qv": n_dropped_qv,
        "n_dropped_controls": n_dropped_controls,
    }
    if tx is not None:
        try:
            out["transcript_id"] = np.array([int(v) for v in tx], dtype=np.int64)[keep]
        except (ValueError, OverflowError):
            out["transcript_id"] = np.array(tx, dtype=object)[keep]
    return out


def load_transcripts(
    path: str | os.PathLike[str],
    x_col: str | None = None,
    y_col: str | None = None,
    z_col: str | None = None,
    gene_col: str | None = None,
    prior_col: str | None = None,
    weight_col: str | None = None,
    *,
    min_qv: float | None = 20.0,
    filter_controls: bool = True,
    pixel_size_um: float | None = None,
    z_step_um: float | None = None,
) -> dict[str, Any]:
    """Load Parquet, CSV/TSV, Stereo-seq .gem/.gem.gz, Visium HD dir, or Panbiota .pbx into arrays for :func:`septum.segment`.

    Auto-detects standard Xenium, CosMx, MERFISH, Stereo-seq, Visium HD, and PBX v1 layouts when omitted.
    By default filters Xenium low-quality detections (``qv < 20`` when a ``qv`` column exists) and
    non-biological control/blank codewords (pass ``min_qv=None, filter_controls=False`` for raw rows).
    """
    from ._pbx import is_pbx_source

    _check_scales(min_qv, pixel_size_um, z_step_um)
    if is_pbx_source(path):
        _no_pbx_columns(x_col, y_col, z_col, gene_col, weight_col)
        return load_pbx(path, prior_col=prior_col, filter_controls=filter_controls, pixel_size_um=pixel_size_um, z_step_um=z_step_um)

    p = Path(path)
    if p.is_dir():
        return _load_visium_hd_dir(p, filter_controls=filter_controls)
    if not p.is_file():
        raise FileNotFoundError(f"Transcript file not found: {p}")

    x_cands = ["x", "x_location", "global_x", "x_global_px"]
    y_cands = ["y", "y_location", "global_y", "y_global_px"]
    z_cands = ["z", "z_location", "global_z"]
    g_cands = ["gene", "feature_name", "target", "gene_name", "geneID"]
    p_cands = ["prior_cell_id", "nucleus_id"]
    w_cands = ["weight", "count", "umi", "MIDCount", "MIDCounts", "UMICount"]

    if p.suffix.lower() == ".parquet":
        return _load_parquet_arrow(
            p,
            x_col=x_col, y_col=y_col, z_col=z_col,
            gene_col=gene_col, prior_col=prior_col, weight_col=weight_col,
            min_qv=min_qv, filter_controls=filter_controls,
            pixel_size_um=pixel_size_um, z_step_um=z_step_um,
            x_cands=x_cands, y_cands=y_cands, z_cands=z_cands,
            g_cands=g_cands, p_cands=p_cands, w_cands=w_cands,
        )

    suffixes = [s.lower() for s in p.suffixes]
    is_gem = bool(suffixes) and (
        suffixes[-1] == ".gem"
        or (len(suffixes) >= 2 and suffixes[-2] == ".gem" and suffixes[-1] in (".gz", ".bz2", ".xz", ".zst"))
    )
    is_tsv = is_gem or (
        bool(suffixes) and (
            suffixes[-1] == ".tsv"
            or (len(suffixes) >= 2 and suffixes[-2] == ".tsv" and suffixes[-1] in (".gz", ".bz2", ".xz", ".zst"))
        )
    )

    def _pick_from(avail: set[str], explicit, candidates, label, required=True):
        if explicit is not None:
            if explicit not in avail:
                raise ValueError(f"Requested {label} column '{explicit}' not in {sorted(avail)}")
            return explicit
        for c in candidates:
            if c in avail:
                return c
        if required:
            raise ValueError(f"Could not infer {label} column from {sorted(avail)}")
        return None

    def pick(cols: set[str]) -> tuple[str | None, ...]:
        xc = _pick_from(cols, x_col, x_cands, "x")
        yc = _pick_from(cols, y_col, y_cands, "y")
        zc = _pick_from(cols, z_col, z_cands, "z", required=False)
        gc = _pick_from(cols, gene_col, g_cands, "gene")
        pc = _pick_from(cols, prior_col, p_cands, "prior", required=False)
        wc = _pick_from(cols, weight_col, w_cands, "weight", required=False)
        if (xc in ("x_global_px", "y_global_px") or yc in ("x_global_px", "y_global_px")) and zc is not None and pixel_size_um is None:
            warnings.warn(
                f"Auto-detected pixel coordinates ({xc}, {yc}) alongside Z column '{zc}' without pixel_size_um; "
                "pass pixel_size_um (e.g., 0.12028 for CosMx 1K/6K) and z_step_um (e.g., 0.8) to align XY and Z units.",
                UserWarning, stacklevel=3,
            )
        return xc, yc, zc, gc, pc, wc

    try:
        import pandas as pd
    except ImportError:
        return _load_text(p, is_tsv, is_gem, pick, min_qv, filter_controls, pixel_size_um, z_step_um)

    df = _read_csv(pd, p, sep="\t" if is_tsv else ",", comment="#" if is_gem else None)
    cols = set(df.columns)
    xc, yc, zc, gc, pc, wc = pick(cols)

    n_dropped_qv = 0
    n_dropped_controls = 0
    keep = np.ones(len(df), dtype=np.bool_)
    if min_qv is not None and "qv" in cols and len(df) > 0:
        qv_vals = df["qv"].to_numpy(dtype=np.float64, na_value=np.nan)
        ok_qv = np.isfinite(qv_vals) & (qv_vals >= float(min_qv))
        n_dropped_qv = int(np.sum(~ok_qv))
        keep &= ok_qv

    g_str, g_na = _decode_str_with_missing(df[gc], pd)
    if np.any(g_na & keep):
        raise ValueError(f"Gene column '{gc}' contains missing values.")
    if filter_controls and len(g_str) > 0:
        is_ctrl = np.array([is_control_gene(s) if keep[i] else False for i, s in enumerate(g_str)], dtype=np.bool_)
        n_dropped_controls = int(np.sum(is_ctrl))
        keep &= ~is_ctrl

    n_raw_rows = int(len(keep))
    if not np.all(keep):
        source_row_index = np.flatnonzero(keep).astype(np.int64)
        df = df.loc[keep].reset_index(drop=True)
        g_str = g_str[keep]
    else:
        source_row_index = np.arange(n_raw_rows, dtype=np.int64)
    gene_names, gene_id = np.unique(g_str, return_inverse=True)

    prior = None
    if pc is not None:
        raw_p = df[pc]
        if pd.api.types.is_bool_dtype(raw_p.dtype):
            raise ValueError(
                f"Prior column '{pc}' is boolean; expected integer or string cell IDs."
            )
        if pd.api.types.is_integer_dtype(raw_p.dtype):
            if pd.api.types.is_unsigned_integer_dtype(raw_p.dtype):
                mx = raw_p.max(skipna=True)
                if pd.notna(mx) and int(mx) > np.iinfo(np.int64).max:
                    raise ValueError(f"Prior column '{pc}' has IDs exceeding int64 range.")
            prior = np.maximum(raw_p.fillna(0).to_numpy(dtype=np.int64), 0)
        elif pd.api.types.is_float_dtype(raw_p.dtype):
            vals = raw_p.to_numpy(dtype=np.float64, na_value=np.nan)
            if np.any(np.isinf(vals)):
                raise ValueError(f"Prior column '{pc}' contains non-finite values.")
            is_un = np.isnan(vals) | (vals <= 0.0)
            prior = np.zeros(len(df), dtype=np.int64)
            if np.any(~is_un):
                pos_vals = vals[~is_un]
                if np.any(np.floor(pos_vals) != pos_vals) or np.any(pos_vals >= float(1 << 63)):
                    raise ValueError(
                        f"Float prior column '{pc}' contains non-integer or out-of-range IDs."
                    )
                prior[~is_un] = pos_vals.astype(np.int64)
        else:
            ps, ps_na = _decode_str_with_missing(raw_p, pd)
            un = ps_na | np.isin(ps, _UNASSIGNED_STRS)
            prior = np.zeros(len(df), dtype=np.int64)
            if np.any(~un):
                _, inv = np.unique(ps[~un], return_inverse=True)
                prior[~un] = inv + 1
    elif "overlaps_nucleus" in cols and "cell_id" in cols:
        ov_s = df["overlaps_nucleus"]
        if pd.api.types.is_bool_dtype(ov_s.dtype):
            ov = ov_s.fillna(False).to_numpy(dtype=np.bool_)
        elif pd.api.types.is_numeric_dtype(ov_s.dtype):
            ov = ov_s.to_numpy(dtype=np.float64, na_value=np.nan) == 1.0
        else:
            ov_str, ov_na = _decode_str_with_missing(ov_s, pd)
            ov = np.zeros(len(ov_str), dtype=np.bool_)
            for idx_o, raw in enumerate(ov_str):
                if ov_na[idx_o]:
                    continue
                tok = raw.strip().lower()
                if tok in ("true", "1", "1.0"):
                    ov[idx_o] = True
                elif tok not in ("false", "0", "0.0", ""):
                    try:
                        if float(tok) == 1.0:
                            ov[idx_o] = True
                    except ValueError:
                        pass
            del ov_str, ov_na
        cs, cs_na = _decode_str_with_missing(df["cell_id"], pd)
        un = (~ov) | cs_na | np.isin(cs, _UNASSIGNED_STRS)
        prior = np.zeros(len(df), dtype=np.int64)
        if np.any(~un):
            _, inv = np.unique(cs[~un], return_inverse=True)
            prior[~un] = inv + 1

    x_arr = _load_finite_float_col(df, xc, "Coordinate")
    y_arr = _load_finite_float_col(df, yc, "Coordinate")
    if pixel_size_um is not None:
        x_arr = x_arr * float(pixel_size_um)
        y_arr = y_arr * float(pixel_size_um)
    z_arr = _load_finite_float_col(df, zc, "Coordinate") if zc is not None else None
    if z_arr is not None and z_step_um is not None:
        z_arr = z_arr * float(z_step_um)
    weights = _load_finite_float_col(df, wc, "Weight") if wc is not None else None
    tx_id = df["transcript_id"].to_numpy() if "transcript_id" in cols else None
    out: dict[str, Any] = {
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "gene_id": gene_id.astype(np.int32),
        "gene_names": [str(g) for g in gene_names],
        "prior_cell_id": prior,
        "weights": weights,
        "source_row_index": source_row_index,
        "n_dropped_qv": n_dropped_qv,
        "n_dropped_controls": n_dropped_controls,
    }
    if tx_id is not None:
        out["transcript_id"] = tx_id
    return out
