"""Input loaders for standard subcellular spatial transcriptomics formats."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np

_UNASSIGNED_STRS = (
    "", "0", "-1", "0.0", "-1.0", "UNASSIGNED", "None", "nan", "NaN", "NA", "<NA>",
)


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
    force_gene_fallback: bool = False,
) -> dict[str, Any]:
    """Load a Panbiota ``.pbx`` file or HTTP(S) Range URL into weighted spatial transcript arrays.

    Reads ``cell/spatial`` (falling back to ``cell/xy``) for 2D/3D coordinates,
    expands strictly positive sparse ``counts`` entries to weighted transcript
    rows compatible with :func:`septum.segment`, reads ``gene/name`` (falling
    back to ``gene/id``), and optionally maps ``prior_col`` (for example
    ``"cell/cluster"``, ``"cell/domain"``, or ``"cell"`` for 1-based cell index)
    to positive ``int64`` prior labels. Uses pure NumPy + stdlib ``zlib`` with
    zero SciPy dependency.
    """
    from ._pbx import PbxReader, _try_panbiota_atlas_open

    src = os.fspath(path)
    if not src.lower().startswith(("http://", "https://")) and not Path(src).is_file():
        raise FileNotFoundError(f"PBX file not found: {src}")

    # Optional delegation to panbiota_atlas.PbxFile when installed and no fallback forced
    ext_reader = None if force_gene_fallback else _try_panbiota_atlas_open(src)
    if ext_reader is not None:
        try:
            with ext_reader as pf:
                coords = pf.spatial() if hasattr(pf, "spatial") else None
                if coords is None and hasattr(pf, "xy"):
                    coords = pf.xy()
                if coords is None:
                    raise ValueError(f"PBX file {src!r} contains neither 'cell/spatial' nor 'cell/xy'.")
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
                coords = r.xy()
            if coords is None:
                raise ValueError(f"PBX file {src!r} contains neither 'cell/spatial' nor 'cell/xy'.")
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

    x_arr = coords[cell_idx, 0].astype(np.float64, copy=True)
    y_arr = coords[cell_idx, 1].astype(np.float64, copy=True)
    z_arr = coords[cell_idx, 2].astype(np.float64, copy=True) if coords.shape[1] >= 3 else None
    prior_arr = prior_cell[cell_idx].astype(np.int64, copy=True) if prior_cell is not None else None
    return {
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "gene_id": gene_idx.astype(np.int32, copy=False),
        "gene_names": [str(g) for g in (gnames or [])],
        "prior_cell_id": prior_arr,
        "weights": vals_arr.astype(np.float64, copy=False),
    }


def load_transcripts(
    path: str | os.PathLike[str],
    x_col: str | None = None,
    y_col: str | None = None,
    z_col: str | None = None,
    gene_col: str | None = None,
    prior_col: str | None = None,
    weight_col: str | None = None,
) -> dict[str, Any]:
    """Load a Parquet, CSV/TSV, or Panbiota ``.pbx`` file (or HTTP(S) ``.pbx`` URL) into arrays for :func:`septum.segment`.

    Auto-detects standard Xenium, CosMx, MERFISH, and PBX v1 layouts when omitted.
    """
    from ._pbx import is_pbx_source

    if is_pbx_source(path):
        return load_pbx(path, prior_col=prior_col)

    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Transcript file not found: {p}")

    import pandas as pd
    suffixes = [s.lower() for s in p.suffixes]
    is_tsv = bool(suffixes) and (
        suffixes[-1] == ".tsv"
        or (len(suffixes) >= 2 and suffixes[-2] == ".tsv" and suffixes[-1] in (".gz", ".bz2", ".xz", ".zst"))
    )
    if p.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq
        df = pq.read_table(p).to_pandas()
    elif is_tsv:
        df = pd.read_csv(p, sep="\t")
    else:
        df = pd.read_csv(p)

    cols = set(df.columns)

    def pick(explicit, candidates, label, required=True):
        if explicit is not None:
            if explicit not in cols:
                raise ValueError(f"Requested {label} column '{explicit}' not in {sorted(cols)}")
            return explicit
        for c in candidates:
            if c in cols:
                return c
        if required:
            raise ValueError(f"Could not infer {label} column from {sorted(cols)}")
        return None

    xc = pick(x_col, ["x", "x_location", "global_x", "x_global_px"], "x")
    yc = pick(y_col, ["y", "y_location", "global_y", "y_global_px"], "y")
    zc = pick(z_col, ["z", "z_location", "global_z"], "z", required=False)
    gc = pick(gene_col, ["gene", "feature_name", "target", "gene_name"], "gene")
    pc = pick(prior_col, ["prior_cell_id", "nucleus_id"], "prior", required=False)
    wc = pick(weight_col, ["weight", "count", "umi"], "weight", required=False)

    g_str, g_na = _decode_str_with_missing(df[gc], pd)
    if np.any(g_na):
        raise ValueError(f"Gene column '{gc}' contains missing values.")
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
    z_arr = _load_finite_float_col(df, zc, "Coordinate") if zc is not None else None
    weights = _load_finite_float_col(df, wc, "Weight") if wc is not None else None
    return {
        "x": x_arr,
        "y": y_arr,
        "z": z_arr,
        "gene_id": gene_id.astype(np.int32),
        "gene_names": [str(g) for g in gene_names],
        "prior_cell_id": prior,
        "weights": weights,
    }
