"""Core zero-tuning Bayesian spatial transcript-to-cell segmentation solver.

Formulates assignment as sparse log-domain unbalanced Optimal Transport with
an unconstrained extracellular Poisson background sink, product-of-experts
anisotropic spatial geometry, bounded leave-one-out mean-field Potts KDE
coupling, and a Marchenko-Pastur hierarchical Empirical-Bayes Dirichlet-
Multinomial gene model with regularized nuclear/cytoplasmic compartment shifts.
"""
from __future__ import annotations
from typing import Any

from concurrent.futures import ThreadPoolExecutor
import math
import os
import threading
import warnings
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss as _leggauss
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.special import gammaln, polygamma

from . import reference as _ref_mod

try:
    from . import _core as _cpp_mod
except Exception:
    _cpp_mod = None

_EPS = 1e-12
_F64_INFO = np.finfo(np.float64)


def _pow2_scale(v: float) -> float:
    """Exact IEEE-754 power-of-two scaling factor keeping v / scale in O(1)."""
    _, exp = math.frexp(v)
    exp = min(max(exp, _F64_INFO.minexp), _F64_INFO.maxexp - 1)
    return math.ldexp(1.0, exp)


def _clamp_overflow(v: float) -> float:
    """Clamp genuine float64 overflow to finfo.max while preserving NaN."""
    return math.copysign(float(_F64_INFO.max), v) if math.isinf(v) else v


_MAD_TO_STD = 1.4826022185076024
_V_MAD_GAMMA10 = 0.102624  # (1.482602 * MAD(ln Gamma(10)))^2
_SD_NORM_ORD2_4 = 0.6003793329  # exact sd(Z_(2:4)) for i.i.d. N(0, 1) (Godwin 1949; replaces 0.60)
_VALID_BACKENDS = ("auto", "cpu", "cuda", "reference")

# Dimensionless algorithmic constants (each audited in METHOD.md)
_K_GRAPH = 20
_K_DENS = 10
_K_MESO = 400
_K_REG_TX = 20000.0
_M_MAX_CAP = 8000
_K_CAND = 10
_K_ANC = 64
_K_REG_MAX = 1024
_SURFACE_OFFSET = 1.0
_GL_ORDER = 32
_STEINER_LEFT_H = 24.0
_STEINER_RIGHT_H = 36.0
_STEINER_EXP_CUT = 40.0
_STEINER_BISECT_STEPS = 32
_STEINER_CHUNK = 8192
_GL_T_RAW, _GL_W_RAW = _leggauss(_GL_ORDER)
_GL_T = np.ascontiguousarray(0.5 * (_GL_T_RAW + 1.0), dtype=np.float64)
_GL_W = np.ascontiguousarray(0.5 * _GL_W_RAW, dtype=np.float64)
_K_PROBE = 400
_G_TOP_MP = 384
_K_TYPES_MAX = 24
_AREA_PCT = 95.0
_W_PRIOR_SIG = 0.15
_W_REG_BG = 0.02
_MAX_OUTER = 250
_MAX_SINK = 16
_SINK_TOL = 1e-4
_FLIP_TOL = 1e-3
_DELTA_CLIP = 3.0
_KNN_CHUNK = 65_536


def _sigmoid_clamped(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, x))))


def _shell_log_r2(vals: np.ndarray, r0: float) -> np.ndarray:
    """Compute shell log-mean-square statistic in the unchunked reference operation order."""
    return np.log(np.maximum(np.mean((vals / r0) ** 2, axis=1), 1e-12))


def _run_chunked_pool(n: int, chunk: int, n_threads: int, fn) -> None:
    """Run fn(s0, s1, q_workers) over disjoint slices with bounded in-flight memory.

    When running in parallel, spawns a single ThreadPoolExecutor with q_workers=1
    per subchunk (sub = max(1, chunk // nt)) to avoid nested SciPy/OpenMP thread-pool
    respawns across chunks and keep glibc heap buffers warm.
    """
    if n <= 0:
        return
    nt_req = max(1, int(n_threads))
    nt = min(nt_req, os.cpu_count() or nt_req)
    if nt <= 1 or n <= chunk:
        for s0 in range(0, n, chunk):
            fn(s0, min(n, s0 + chunk), nt_req)
        return
    sub = max(1, chunk // nt)
    n_workers = min(nt, (n + sub - 1) // sub)
    next_idx = [0]
    lock = threading.Lock()

    def _worker() -> None:
        while True:
            with lock:
                s0 = next_idx[0]
                if s0 >= n:
                    return
                s1 = min(n, s0 + sub)
                next_idx[0] = s1
            try:
                fn(s0, s1, 1)
            except BaseException:
                with lock:
                    next_idx[0] = n
                raise

    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        futs = [ex.submit(_worker) for _ in range(n_workers)]
        try:
            for fut in futs:
                fut.result()
        finally:
            with lock:
                next_idx[0] = n


def _query_knn_with_shell_buf_chunked(
    tree: cKDTree,
    pts: np.ndarray,
    k_out: int,
    k_b_stat: int,
    n_threads: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
    """Query k_b_stat+1 neighbors once in bounded chunks.

    Retains the first k_out+1 distance/index columns plus only the big-shell
    distance tail beyond k_out so shell log-mean-square statistics can be
    computed in the unchunked reference operation order after r0 is known
    without a second cKDTree query.
    """
    n = pts.shape[0]
    d_out = np.empty((n, k_out + 1), dtype=np.float64)
    nn_out = np.empty((n, k_out + 1), dtype=_index_dtype(n))
    b_lo = k_b_stat // 2 + 1
    b_hi = k_b_stat + 1
    # When b_hi <= k_out + 1, the big-shell slice already fits in d_out.
    # For normal n >= 41, k_out = 20 and b_lo = 21 == k_out + 1 (zero overlap).
    b_tail_start = max(b_lo, k_out + 1)
    b_raw = np.empty((n, b_hi - b_tail_start), dtype=np.float64) if b_hi > b_tail_start else None
    chunk = max(1, int(_KNN_CHUNK))

    def _run_chunk(s0: int, s1: int, q_workers: int) -> None:
        dc, nnc = tree.query(pts[s0:s1], k=k_b_stat + 1, workers=q_workers)
        if dc.ndim == 1:
            dc, nnc = dc[:, None], nnc[:, None]
        d_out[s0:s1] = dc[:, : k_out + 1]
        nn_out[s0:s1] = nnc[:, : k_out + 1]
        if b_raw is not None:
            b_raw[s0:s1] = dc[:, b_tail_start:b_hi]

    _run_chunked_pool(n, chunk, n_threads, _run_chunk)
    return d_out, nn_out, b_raw


def _compute_shell_log_r2_chunked(
    d_out: np.ndarray,
    b_raw: np.ndarray | None,
    k_s_stat: int,
    k_b_stat: int,
    r0: float,
    *,
    n_threads: int = 1,
    scale_d_out: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute shell log-mean-square statistics in bounded chunks in the unchunked order."""
    n = d_out.shape[0]
    k_out_cols = d_out.shape[1]
    ys = np.empty(n, dtype=np.float64)
    yb = np.empty(n, dtype=np.float64)
    s_lo = k_s_stat // 2 + 1
    s_hi = k_s_stat + 1
    b_lo = k_b_stat // 2 + 1
    b_hi = k_b_stat + 1
    chunk = max(1, int(_KNN_CHUNK))

    def _run_chunk(s0: int, s1: int, _q_workers: int) -> None:
        ys[s0:s1] = _shell_log_r2(d_out[s0:s1, s_lo:s_hi], r0)
        if b_raw is None:
            b_vals = d_out[s0:s1, b_lo:b_hi]
        elif b_lo >= k_out_cols:
            b_vals = b_raw[s0:s1]
        else:
            b_vals = np.concatenate((d_out[s0:s1, b_lo:k_out_cols], b_raw[s0:s1]), axis=1)
        yb[s0:s1] = _shell_log_r2(b_vals, r0)
        if scale_d_out:
            d_out[s0:s1] /= r0

    _run_chunked_pool(n, chunk, n_threads, _run_chunk)
    return ys, yb


def _satterthwaite_upper_shape(k: int) -> float:
    """Exact Welch-Satterthwaite Gamma shape of mean(r_j^2) over j = floor(k/2)+1..k under 2D Poisson."""
    a0 = k // 2
    s1 = s2 = 0.0
    for m in range(1, k + 1):
        c = float(min(k - a0, k - m + 1))
        s1 += c
        s2 += c * c
    return (s1 * s1) / max(s2, _EPS)


def _select_kernels(backend: str, n: int):
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"Unsupported backend '{backend}'; choose from {_VALID_BACKENDS}.")
    if backend == "reference":
        return _ref_mod, "reference"
    if _cpp_mod is None:
        warnings.warn(
            "SEPTUM compiled C++20 extension (_core) is unavailable; using the slow pure-Python "
            "reference backend. Reinstall with a C++20 compiler or pass backend='reference' to silence.",
            RuntimeWarning,
            stacklevel=3,
        )
    cpu_k = _cpp_mod if _cpp_mod is not None else _ref_mod
    cpu_name = "cpu_cpp20" if _cpp_mod is not None else "cpu_reference"
    if backend == "cpu":
        return cpu_k, cpu_name
    from . import cuda_backend
    if backend == "cuda":
        return cuda_backend.CudaKernels(cpu_k), "cuda_fp64"
    # "auto": prefer compiled C++20 (faster without host-device PCIe round-trips); use CUDA if no C++ ext.
    if _cpp_mod is None and cuda_backend.is_available() and n >= 150_000:
        return cuda_backend.CudaKernels(cpu_k), "cuda_fp64"
    return cpu_k, cpu_name


def _canonicalize_prior_ids(
    prior_raw: np.ndarray,
    xn: np.ndarray,
    yn: np.ndarray,
    zc: np.ndarray | None,
    w: np.ndarray,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Map positive prior IDs to 1..C sorted by (mean_x, mean_y, mean_z, -mass).

    Returns ``(canonical_ids, n_prior, orig_id_by_canon)`` where ``orig_id_by_canon[c - 1]``
    gives the original caller-supplied prior ID for canonical cell ``c``.
    """
    if _cpp_mod is not None and len(prior_raw) < np.iinfo(np.int32).max:
        depth = zc if zc is not None else np.broadcast_to(np.float64(0.0), prior_raw.shape)
        return _cpp_mod.prior_order(prior_raw, xn, yn, depth, w, _EPS)
    pos = prior_raw > 0
    if not np.any(pos):
        return np.zeros_like(prior_raw, dtype=np.int32), 0, np.empty(0, dtype=np.int64)
    uniq, inv = np.unique(prior_raw[pos], return_inverse=True)
    c_cnt = uniq.shape[0]
    w_pos = w[pos]
    mass = np.bincount(inv, weights=w_pos, minlength=c_cnt)
    mx = np.bincount(inv, weights=w_pos * xn[pos], minlength=c_cnt) / np.maximum(mass, _EPS)
    my = np.bincount(inv, weights=w_pos * yn[pos], minlength=c_cnt) / np.maximum(mass, _EPS)
    mz = (
        np.bincount(inv, weights=w_pos * zc[pos], minlength=c_cnt) / np.maximum(mass, _EPS)
        if zc is not None
        else np.zeros(c_cnt, dtype=np.float64)
    )
    order = np.lexsort((-mass, mz, my, mx))
    remap = np.empty(c_cnt, dtype=np.int32)
    remap[order] = np.arange(1, c_cnt + 1, dtype=np.int32)
    orig_by_canon = uniq[order].astype(np.int64)
    out = np.zeros_like(prior_raw, dtype=np.int32)
    out[pos] = remap[inv]
    return out, int(c_cnt), orig_by_canon



def _hw_offdiag_z_from_X(X_sp: sp.csr_matrix) -> float:
    """Exact Huber-White self-normalized off-diagonal (a != b) cross-gene co-expression Z (nc >= 2).

    Uses variance-stabilized inverse-frequency weights u_g = 1 / sqrt(p_g + 1/G) (matching the
    square root of SEPTUM's TF-IDF gene weighting) with exact cyclic trace identity O(min(nc, G)^2).
    Suppresses exact and jittered same-gene optical duplicate fake nuclei at moderate
    densities and nucleus counts (with zero arbitrary minimum-nucleus cutoff beyond nc >= 2,
    ng >= 2, and exact invariance to uniform positive rescaling of transcript weights).
    """
    if X_sp.shape[0] < 2 or X_sp.shape[1] < 2 or X_sp.nnz < 2:
        return 0.0
    Nc0 = np.asarray(X_sp.sum(axis=1)).ravel()
    Dg0 = np.asarray(X_sp.sum(axis=0)).ravel()
    act_g = Dg0 > 0.0
    act_c = Nc0 > 0.0
    ng = int(np.count_nonzero(act_g))
    nc = int(np.count_nonzero(act_c))
    if ng < 2 or nc < 2:
        return 0.0
    X_sub = X_sp[act_c][:, act_g]
    if ng > 1024 and nc > 1024:
        dg_s = np.asarray(X_sub.sum(axis=0)).ravel()
        top_g = np.argsort(-dg_s, kind="mergesort")[:1024]
        X_sub = X_sub[:, top_g]
        ng = 1024
    X = X_sub.toarray().astype(np.float64, copy=False)
    Nc = X.sum(axis=1)
    Dg = X.sum(axis=0)
    Ntot = float(Nc.sum())
    if Ntot <= 0.0:
        return 0.0
    p = Dg / Ntot
    om = 1.0 - float(np.sum(p * p))
    if om <= 1e-9:
        return 0.0
    # Reuse two rectangular workspaces in place without mutating caller-owned X.
    U = np.array(X, dtype=np.float64, copy=True)
    U2 = np.empty_like(U)
    np.multiply(Nc[:, None], p[None, :], out=U2)
    np.subtract(U, U2, out=U)
    np.multiply(U, U, out=U2)
    wc = np.sum(U2, axis=1) / om
    u = 1.0 / np.sqrt(p + 1.0 / float(ng))
    U *= u[None, :]
    q = p * u
    np.multiply(U, U, out=U2)
    q2 = q * q
    w2 = wc * wc
    if nc <= ng:
        G = U @ U.T
        uq = U @ q
        sw = float(np.sum(wc))
        qq = float(np.sum(q2))
        T_aa = np.sum(U2, axis=0) + sw * q2
        sum_T2 = (
            float(np.sum(G * G))
            + 2.0 * sw * float(np.sum(uq * uq))
            + (sw * sw) * (qq * qq)
            - float(np.sum(T_aa * T_aa))
        )
        del G
        s2_c = np.sum(U2, axis=1)
        cross = np.outer(wc, q2)
        np.add(U2, cross, out=cross)
        np.square(cross, out=cross)
        sum_V = float(np.sum(s2_c * s2_c + 2.0 * wc * (uq * uq) + w2 * (qq * qq))) - float(np.sum(cross))
        v_aa = np.sum(cross, axis=0)
        del cross
        S_off = sum_T2 - sum_V
        U *= q[None, :]
        M1 = U2 @ U2.T
        sw2 = float(np.sum(w2))
        q4 = float(np.sum(q2 * q2))
        U *= np.sqrt(2.0 * np.maximum(wc, 0.0))[:, None]
        Bw = U
        t_v2 = (
            float(np.sum(M1 * M1))
            + float(np.sum((Bw @ Bw.T) ** 2))
            + 2.0 * float(np.sum((U2 @ Bw.T) ** 2))
            + 2.0 * sw2 * (float(np.sum((U2 @ q2) ** 2)) + float(np.sum((Bw @ q2) ** 2)))
            + (sw2 * sw2) * (q4 * q4)
            - float(np.sum(v_aa * v_aa))
        )
    else:
        T = U.T @ U + float(np.sum(wc)) * np.outer(q, q)
        np.fill_diagonal(T, 0.0)
        Uq = U * q[None, :]
        V = U2.T @ U2 + 2.0 * (Uq.T * wc[None, :]) @ Uq + float(np.sum(w2)) * np.outer(q2, q2)
        np.fill_diagonal(V, 0.0)
        S_off = float(np.sum(T * T - V))
        t_v2 = float(np.sum(V * V))
    if t_v2 <= 1e-18:
        return 0.0
    return float(S_off / math.sqrt(4.0 * t_v2))

def _compute_prior_dm_significance(
    prior: np.ndarray, g: np.ndarray, w: np.ndarray, n_pr: int, n_genes: int
) -> tuple[float, float]:
    """Kish-weighted Cochran-Pearson Dirichlet-Multinomial overdispersion z-score and ICC."""
    if n_pr < 2 or n_genes <= 1:
        return 0.0, 0.0
    pos = prior > 0
    w_in = w[pos]
    g_in = g[pos]
    c_in = (prior[pos] - 1).astype(np.int32)
    tot_w = float(np.sum(w_in))
    if tot_w <= 0.0:
        return 0.0, 0.0
    cnt_c = np.bincount(c_in, weights=w_in, minlength=n_pr)
    w2_in = w_in * w_in
    w2_c = np.bincount(c_in, weights=w2_in, minlength=n_pr)
    tot_w2 = float(np.sum(w2_in))
    p_in = np.bincount(g_in, weights=w_in, minlength=n_genes) / tot_w
    keep_g = p_in > 0.0
    g_eff = int(np.sum(keep_g))
    if g_eff <= 1:
        return 0.0, 0.0
    mat = sp.coo_matrix((w_in, (c_in, g_in)), shape=(n_pr, n_genes), dtype=np.float64).tocsr()
    inv_p = np.zeros(n_genes, dtype=np.float64)
    inv_p[keep_g] = 1.0 / p_in[keep_g]
    c2_sum = float(np.sum(cnt_c * cnt_c))
    s_obs = float(np.sum((mat.data * mat.data) * inv_p[mat.indices]) - c2_sum)
    e0 = float(g_eff - 1) * (tot_w2 - c2_sum * (tot_w2 / (tot_w * tot_w)))
    denom = float(g_eff - 1) * float(np.sum(np.maximum(cnt_c * cnt_c - w2_c, 0.0)))
    if denom <= 0.0 or e0 <= 0.0:
        return 0.0, 0.0
    c_pos = int(np.sum(cnt_c > 0))
    df = max(1.0, float(c_pos - 1) * float(g_eff - 1))
    se = (e0 / df) * math.sqrt(2.0 * df)
    return (s_obs - e0) / max(se, _EPS), max(0.0, (s_obs - e0) / denom)




def _compute_local_annulus_reach(
    pts2_n: np.ndarray,
    prior_c: np.ndarray,
    s_eff_i: np.ndarray,
    mx2: np.ndarray,
    my2: np.ndarray,
    k_d: int,
    n_pr: int,
    nt: int,
    d_kd_pre: np.ndarray | None = None,
    anc_c0: np.ndarray | None = None,
    unanc_xy: np.ndarray | None = None,
    raw_out: list | None = None,
    planar=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Local area-conserving disk-annulus reach (W_c, g_loc) in normalized coordinates."""
    if n_pr <= 0 or pts2_n.shape[0] <= 1:
        return np.zeros(max(n_pr, 0), dtype=np.float64), np.zeros(max(n_pr, 0), dtype=np.float64)
    n = pts2_n.shape[0]
    if planar is not None:
        uid = planar.uid
        u_n = len(planar.xy)
        if u_n <= 1:
            return np.zeros(n_pr, dtype=np.float64), np.zeros(n_pr, dtype=np.float64)
        mult = np.bincount(uid, minlength=u_n).astype(np.float64)
    else:
        x = pts2_n[:, 0]; y = pts2_n[:, 1]
        ord_e = np.lexsort((y, x))
        xs, ys = x[ord_e], y[ord_e]
        diff = np.empty(n, dtype=np.bool_); diff[0] = True
        diff[1:] = (xs[1:] != xs[:-1]) | (ys[1:] != ys[:-1])
        uid_s = np.cumsum(diff) - 1
        uid = np.empty(n, dtype=np.int64); uid[ord_e] = uid_s
        u_n = int(uid_s[-1]) + 1
        if u_n <= 1:
            return np.zeros(n_pr, dtype=np.float64), np.zeros(n_pr, dtype=np.float64)
        mult = np.bincount(uid, minlength=u_n).astype(np.float64)
        ux = xs[diff]; uy = ys[diff]

    kk = min(max(int(k_d), 1), u_n - 1)
    if d_kd_pre is not None and u_n == n:
        a_site: np.ndarray | None = None
        a_tx = (d_kd_pre * d_kd_pre) / float(kk)
    else:
        if planar is not None:
            planar.terminal(kk + 1)
            a_site = (planar.distance ** 2) / float(kk)
        else:
            du, _ = cKDTree(np.column_stack([ux, uy])).query(np.column_stack([ux, uy]), k=kk + 1, workers=nt)
            a_site = (du[:, kk] ** 2) / float(kk)
        a_tx = a_site[uid] / mult[uid]

    pos = prior_c > 0
    inv_p = (prior_c[pos] - 1).astype(np.int64)
    A_nuc = np.bincount(inv_p, weights=a_tx[pos], minlength=n_pr).astype(np.float64)
    un_key = inv_p * (u_n + 1) + uid[pos]
    _, un_idx = np.unique(un_key, return_index=True)
    U_nuc = np.bincount(inv_p[un_idx], minlength=n_pr).astype(np.float64)
    g_raw = np.sqrt(np.maximum(A_nuc, 0.0) / np.maximum(U_nuc, 1.0))

    np_m = ~pos
    B_raw = np.zeros(n_pr, dtype=np.float64)
    has_np = bool(np.any(np_m)) and bool(np.any(pos))
    if has_np:
        if anc_c0 is not None:
            own = np.clip(anc_c0[np_m].astype(np.int64) - 1, 0, n_pr - 1)
        else:
            _, ix_a = cKDTree(pts2_n[pos]).query(pts2_n[np_m], k=1, workers=nt)
            own = inv_p[ix_a]
        w_site_np = s_eff_i[np_m] if a_site is None else (s_eff_i[np_m] / mult[uid[np_m]])
        if unanc_xy is not None and unanc_xy.shape[0] > 0:
            cen2 = np.column_stack([mx2, my2])
            d_u, i_u = cKDTree(unanc_xy).query(pts2_n[np_m], k=1, workers=nt)
            d_ac = np.linalg.norm(pts2_n[np_m] - cen2[own], axis=1)
            closer_u = d_u < d_ac
            cnt_u = np.bincount(i_u[closer_u], weights=w_site_np[closer_u], minlength=unanc_xy.shape[0])
            ok_u = cnt_u >= float(max(kk, float(np.median(U_nuc))))
            if np.any(ok_u):
                d_u, _ = cKDTree(unanc_xy[ok_u]).query(pts2_n[np_m], k=1, workers=nt)
                keep_a = d_ac <= d_u
            else:
                keep_a = np.ones(d_ac.shape[0], dtype=np.bool_)
            np_idx = np.nonzero(np_m)[0][keep_a]
            own = own[keep_a]
        else:
            np_idx = np.nonzero(np_m)[0]
        a_med = max(float(np.median(A_nuc)), _EPS)
        cap_own = np.maximum(A_nuc[own], a_med)
        if a_site is None:
            a_np = np.minimum(a_tx[np_idx], cap_own)
        else:
            u_np = uid[np_idx]
            a_np = np.minimum(a_site[u_np], cap_own) / mult[u_np]
        B_raw = np.bincount(own, weights=s_eff_i[np_idx] * a_np, minlength=n_pr)

    _cnn_save = None
    if n_pr >= 12:
        k_lim = min(n_pr, _K_REG_MAX)
        _, cnn = cKDTree(np.column_stack([mx2, my2])).query(np.column_stack([mx2, my2]), k=k_lim, workers=nt)
        if raw_out is not None:
            _cnn_save = np.ascontiguousarray(cnn, dtype=np.int64)
        scales: list[int] = []
        ks = 12
        while ks <= k_lim:
            scales.append(ks)
            ks *= 2
        if scales and 2 * k_lim >= 3 * scales[-1] and k_lim > scales[-1]:
            scales.append(k_lim)
        sd_log = math.sqrt(float(polygamma(1, max(kk, 1)))) * math.sqrt(0.5 * math.pi)
        z_lep = math.sqrt(2.0 * math.log(float(max(len(scales) * len(scales), 2))))
        lA = np.log(np.maximum(A_nuc, _EPS))
        lB = np.log(np.maximum(B_raw, _EPS))
        lG = np.log(np.maximum(g_raw, _EPS))
        b_pos = B_raw > 0.0
        if planar is not None and _cpp_mod is not None:
            crit = np.zeros((len(scales), len(scales)), dtype=np.float64)
            for j in range(1, len(scales)):
                se_ann = sd_log / math.sqrt(float(scales[j] - scales[j - 1]))
                for t in range(j):
                    se_d = math.sqrt((sd_log * sd_log) / float(scales[t]) + se_ann * se_ann)
                    crit[j, t] = z_lep * se_d
            cur_A, cur_B, cur_G = _cpp_mod.planar_medians(
                cnn, np.asarray(scales, dtype=np.int64), crit, lA, lB, lG, b_pos, nt
            )
        else:
            def _med_b(cols: np.ndarray) -> np.ndarray:
                msk = b_pos[cols]
                out = lB.copy()
                any_ok = np.any(msk, axis=1)
                if np.any(any_ok):
                    c_ok = cols[any_ok]
                    out[any_ok] = np.nanmedian(np.where(msk[any_ok], lB[c_ok], np.nan), axis=1)
                return out
            k0 = scales[0]
            cur_A = np.median(lA[cnn[:, :k0]], axis=1)
            cur_B = _med_b(cnn[:, :k0])
            cur_G = np.median(lG[cnn[:, :k0]], axis=1)
            alive = np.ones(n_pr, dtype=np.bool_)
            hist_A = [cur_A]; hist_B = [cur_B]
            for si in range(len(scales) - 1):
                ka = scales[si]; kb = scales[si + 1]
                ann_A = np.median(lA[cnn[:, ka:kb]], axis=1)
                ann_B = _med_b(cnn[:, ka:kb])
                se_ann = sd_log / math.sqrt(float(kb - ka))
                for sj in range(si + 1):
                    se_d = math.sqrt((sd_log * sd_log) / float(scales[sj]) + se_ann * se_ann)
                    alive &= (np.abs(ann_A - hist_A[sj]) <= z_lep * se_d) & (np.abs(ann_B - hist_B[sj]) <= z_lep * se_d)
                if not np.any(alive):
                    break
                nxt_A = np.median(lA[cnn[:, :kb]], axis=1)
                nxt_B = _med_b(cnn[:, :kb])
                cur_A = np.where(alive, nxt_A, cur_A)
                cur_B = np.where(alive, nxt_B, cur_B)
                cur_G = np.where(alive, np.median(lG[cnn[:, :kb]], axis=1), cur_G)
                hist_A.append(nxt_A); hist_B.append(nxt_B)
        A_loc = np.exp(cur_A)
        g_loc = np.exp(cur_G)
        B_loc = np.where(b_pos, np.exp(cur_B), 0.0)
    else:
        A_loc = A_nuc.copy()
        B_loc = B_raw.copy()
        g_loc = g_raw.copy()

    if raw_out is not None and has_np:
        raw_out.extend([A_nuc, B_raw, int(kk), _cnn_save])
    R_loc = np.sqrt(np.maximum(A_loc, _EPS))
    W_c = np.sqrt(R_loc * R_loc + np.maximum(B_loc, 0.0)) - R_loc if has_np else np.zeros(n_pr, dtype=np.float64)
    return W_c, g_loc



def _row_wmedian(vals: np.ndarray, wts: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    """Exact vectorized lower-weighted median per row with zero-weight fallback."""
    ord_i = np.argsort(vals, axis=1)
    vs = np.take_along_axis(vals, ord_i, axis=1)
    ws = np.take_along_axis(wts, ord_i, axis=1)
    cs = np.cumsum(ws, axis=1)
    tot = cs[:, -1]
    out = fallback.copy()
    ok = tot > _EPS
    if np.any(ok):
        hit = np.argmax(cs[ok] >= 0.5 * tot[ok, None], axis=1)
        out[ok] = vs[ok, hit]
    return out


def _weighted_lepski_chunk(
    lA: np.ndarray,
    lB: np.ndarray,
    b_pos: np.ndarray,
    cnn_c: np.ndarray,
    W_c: np.ndarray,
    lA_i: np.ndarray,
    lB_i: np.ndarray,
    scales: list[int],
    sd_log: float,
    z_lep: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Chunked dyadic Lepski weighted log-median for (A_nuc, B_raw) with Kish n_eff."""
    m = cnn_c.shape[0]
    def _ws(slc: slice) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        cols = cnn_c[:, slc]
        wA = W_c[:, slc]
        wB = np.where(b_pos[cols], wA, 0.0)
        mA = _row_wmedian(lA[cols], wA, lA_i)
        mB = _row_wmedian(lB[cols], wB, lB_i)
        nA = np.maximum(np.sum(wA, axis=1) ** 2 / np.maximum(np.sum(wA * wA, axis=1), _EPS), 1.0)
        nB = np.maximum(np.sum(wB, axis=1) ** 2 / np.maximum(np.sum(wB * wB, axis=1), _EPS), 1.0)
        return mA, mB, nA, nB
    k0 = scales[0]
    cA, cB, cnA, cnB = _ws(slice(0, k0))
    alive = np.ones(m, dtype=np.bool_)
    hA = [(cA, cnA)]; hB = [(cB, cnB)]
    for si in range(len(scales) - 1):
        ka, kb = scales[si], scales[si + 1]
        aA, aB, anA, anB = _ws(slice(ka, kb))
        for sj in range(si + 1):
            pA, pnA = hA[sj]; pB, pnB = hB[sj]
            alive &= (np.abs(aA - pA) <= z_lep * sd_log * np.sqrt(1.0 / pnA + 1.0 / anA))
            alive &= (np.abs(aB - pB) <= z_lep * sd_log * np.sqrt(1.0 / pnB + 1.0 / anB))
        if not np.any(alive):
            break
        nA, nB, nnA, nnB = _ws(slice(0, kb))
        cA = np.where(alive, nA, cA)
        cB = np.where(alive, nB, cB)
        cnB = np.where(alive, nnB, cnB)
        hA.append((nA, nnA)); hB.append((nB, nnB))
    return cA, cB, cnB


def _repool_type_aware_reach(
    A_nuc: np.ndarray,
    B_raw: np.ndarray,
    kk: int,
    nt: int,
    q_pr: np.ndarray,
    cnn: np.ndarray,
    kernels: Any = None,
) -> np.ndarray:
    """Cell-type-aware Lepski pooling of fixed upfront (A_nuc, B_raw) vs spatial pool via C++ threads."""
    n_pr = int(A_nuc.shape[0])
    k_lim = int(cnn.shape[1])
    scales: list[int] = []
    ks = 12
    while ks <= k_lim:
        scales.append(ks); ks *= 2
    if scales and 2 * k_lim >= 3 * scales[-1] and k_lim > scales[-1]:
        scales.append(k_lim)
    sd_log = math.sqrt(float(polygamma(1, max(kk, 1)))) * math.sqrt(0.5 * math.pi)
    z_lep = math.sqrt(2.0 * math.log(float(max(len(scales) * len(scales), 2))))
    z_t = math.sqrt(2.0 * math.log(float(max(n_pr, 2))))
    lA = np.ascontiguousarray(np.log(np.maximum(A_nuc, _EPS)), dtype=np.float64)
    lB = np.ascontiguousarray(np.log(np.maximum(B_raw, _EPS)), dtype=np.float64)
    b_pos = np.ascontiguousarray(B_raw > 0.0, dtype=np.uint8)
    Qn = np.ascontiguousarray(q_pr / np.maximum(np.linalg.norm(q_pr, axis=1, keepdims=True), _EPS), dtype=np.float64)
    if kernels is not None and hasattr(kernels, "repool_type_aware_reach"):
        sc_arr = np.asarray(scales, dtype=np.int64)
        return kernels.repool_type_aware_reach(lA, lB, b_pos, cnn, Qn, sc_arr, sd_log, z_lep, z_t, _EPS, int(nt))
    # Pure-NumPy reference fallback (exact parity with C++ kernel)
    b_bool = b_pos.astype(np.bool_)
    out_W = np.zeros(n_pr, dtype=np.float64)
    for s0 in range(0, n_pr, 2048):
        e0 = min(s0 + 2048, n_pr)
        cnn_c = cnn[s0:e0]; lAi = lA[s0:e0]; lBi = lB[s0:e0]
        W_sp = np.ones((e0 - s0, k_lim), dtype=np.float64)
        W_ty = np.clip(np.einsum("ik,ijk->ij", Qn[s0:e0], Qn[cnn_c]), 0.0, 1.0)
        sA, sB, snB = _weighted_lepski_chunk(lA, lB, b_bool, cnn_c, W_sp, lAi, lBi, scales, sd_log, z_lep)
        tA, tB, tnB = _weighted_lepski_chunk(lA, lB, b_bool, cnn_c, W_ty, lAi, lBi, scales, sd_log, z_lep)
        vB = sd_log * sd_log * (1.0 / tnB + 1.0 / snB)
        wt = np.where((tnB >= 12.0) & (np.abs(tB - sB) > z_t * np.sqrt(vB)), 1.0, 0.0)
        cA = (1.0 - wt) * sA + wt * tA; cB = (1.0 - wt) * sB + wt * tB
        Rl = np.sqrt(np.maximum(np.exp(cA), _EPS))
        out_W[s0:e0] = np.sqrt(Rl * Rl + np.where(b_bool[s0:e0], np.exp(cB), 0.0)) - Rl
    return out_W


def _truncated_steiner_moments(
    R_c: np.ndarray,
    W_c: np.ndarray,
    h_c: np.ndarray,
    eta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute log(Z_1(eta) / (2*pi)) and E_{p_1(eta)}[r] for p_1(r) ~ (R + r) exp(-eta r) sigmoid((W - r) / h).

    Uses 3-segment split Gauss-Legendre quadrature (32 nodes per segment) on [0, a, W, L], where
    L = min(W + _STEINER_RIGHT_H * h, _STEINER_EXP_CUT / eta) (or W + _STEINER_RIGHT_H * h when
    eta == 0) and a = clip(W - _STEINER_LEFT_H * h, 0, L), in warning-free log-space.
    """
    h = np.maximum(h_c, 1e-4)
    W = np.maximum(W_c, 0.0)
    R = np.maximum(R_c, 0.0)
    L = np.maximum(W + _STEINER_RIGHT_H * h, 1e-6)
    if eta > 0.0:
        L = np.minimum(L, _STEINER_EXP_CUT / eta)
    a = np.clip(W - _STEINER_LEFT_H * h, 0.0, L)
    bm = np.clip(W, a, L)
    d2 = bm - a
    d3 = L - bm
    r = np.concatenate(
        [a[:, None] * _GL_T[None, :], a[:, None] + d2[:, None] * _GL_T[None, :], bm[:, None] + d3[:, None] * _GL_T[None, :]],
        axis=1,
    )
    w = np.concatenate(
        [a[:, None] * _GL_W[None, :], d2[:, None] * _GL_W[None, :], d3[:, None] * _GL_W[None, :]],
        axis=1,
    )
    x = (r - W[:, None]) / h[:, None]
    spv = np.maximum(x, 0.0) + np.log1p(np.exp(-np.abs(x)))
    lp = (-eta * r if eta > 0.0 else 0.0) - spv
    m = np.max(lp, axis=1, keepdims=True)
    wt = w * (R[:, None] + r) * np.exp(lp - m)
    s0 = np.sum(wt, axis=1)
    log_z1 = m[:, 0] + np.log(np.maximum(s0, 1e-300))
    er = np.sum(wt * r, axis=1) / np.maximum(s0, 1e-300)
    return log_z1, er


def _solve_truncated_steiner_params(
    R_c: np.ndarray,
    b0: float,
    W_c: np.ndarray,
    h_c: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute per-cell (surf_eta_c, surf_off_c) for the truncated 2D Steiner shell.

    Unanchored cells (h_c <= 0) keep exact untruncated eta = 1 / b0 and offset _SURFACE_OFFSET.
    Anchored cells (h_c > 0) solve the constrained non-negative MLE eta >= 0 matching the median
    shell mean E_{p_1(eta)}[r] = m_1(b0) via _STEINER_BISECT_STEPS bisection steps in dimensionless
    u = eta * b0 in [0, 1] (yielding exact eta == 0 when flat), and set per-cell offset
    _SURFACE_OFFSET + ln(Z_0(b0) / Z_1(eta)) with exact closed-form Z_0(b0) / (2*pi) = b0 * (R + 0.5 * W + b0).
    """
    bv = max(float(b0), 1e-4)
    eta0 = 1.0 / bv
    eta_c = np.full(R_c.shape[0], eta0, dtype=np.float64)
    off_c = np.full(R_c.shape[0], _SURFACE_OFFSET, dtype=np.float64)
    act = np.flatnonzero(h_c > 0.0)
    if act.size == 0:
        return eta_c, off_c
    Rm = np.array([float(np.median(R_c[act]))], dtype=np.float64)
    Wm = np.array([float(np.median(W_c[act]))], dtype=np.float64)
    hm = np.array([float(np.median(h_c[act]))], dtype=np.float64)
    m1 = bv * (1.0 + bv / max(float(Rm[0]) + bv, 1e-4))
    _, er_u = _truncated_steiner_moments(Rm, Wm, hm, 0.0)
    if float(er_u[0]) <= m1:
        eta = 0.0
    else:
        _, er_0 = _truncated_steiner_moments(Rm, Wm, hm, eta0)
        if float(er_0[0]) >= m1:
            eta = eta0
        else:
            lo_u, hi_u = 0.0, 1.0
            for _ in range(_STEINER_BISECT_STEPS):
                mid_u = 0.5 * (lo_u + hi_u)
                _, er_m = _truncated_steiner_moments(Rm, Wm, hm, mid_u * eta0)
                if float(er_m[0]) > m1:
                    lo_u = mid_u
                else:
                    hi_u = mid_u
            eta = 0.5 * (lo_u + hi_u) * eta0
    eta_c[act] = eta
    for start in range(0, act.size, _STEINER_CHUNK):
        idx = act[start:start + _STEINER_CHUNK]
        Ra = R_c[idx]
        lz1, _ = _truncated_steiner_moments(Ra, W_c[idx], h_c[idx], eta)
        lz0 = np.log(np.maximum(bv * (Ra + 0.5 * W_c[idx] + bv), 1e-300))
        off_c[idx] = _SURFACE_OFFSET + (lz0 - lz1)
    return eta_c, off_c

def _build_clipped_nuclear_hulls(
    pts2_n: np.ndarray,
    prior_c: np.ndarray,
    n_pr: int,
    nt: int,
    kernels=None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build per-nucleus 2D convex hulls and invalidate any hull containing a foreign nuclear anchor."""
    if n_pr <= 0 or pts2_n.shape[0] == 0:
        return (np.zeros(1, dtype=np.int64), np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64), np.empty(0, dtype=np.bool_))
    kmod = kernels if kernels is not None else (_cpp_mod if _cpp_mod is not None else _ref_mod)
    pos = prior_c > 0
    if not np.any(pos):
        return (np.zeros(n_pr + 1, dtype=np.int64), np.empty(0, dtype=np.float64),
                np.empty(0, dtype=np.float64), np.zeros(n_pr, dtype=np.bool_))
    ap_idx = np.nonzero(pos)[0]
    ap_c = (prior_c[ap_idx] - 1).astype(np.int64)
    ord_a = np.argsort(ap_c, kind="mergesort")
    ap_idx = ap_idx[ord_a]; ap_c = ap_c[ord_a]
    anc_x = np.ascontiguousarray(pts2_n[ap_idx, 0], dtype=np.float64)
    anc_y = np.ascontiguousarray(pts2_n[ap_idx, 1], dtype=np.float64)
    nuc_ip = np.searchsorted(ap_c, np.arange(n_pr + 1, dtype=np.int64)).astype(np.int64)
    hip, hx, hy, hcx, hcy, hrad, hval = kmod.build_convex_hulls_2d(anc_x, anc_y, nuc_ip, n_pr, nt)
    if n_pr >= 2 and np.any(hval):
        rmax_all = float(np.max(hrad))
        if rmax_all > 0.0:
            cen = np.column_stack([hcx, hcy])
            cen_t = cKDTree(cen)
            # Exact symmetric overlap query: d(i, j) <= r_i + r_j with r_i >= r_j implies d(i, j) <= 2 * r_i.
            # Querying only 2 * r_i keeps neighbor lists O(C) even when an outlier nucleus spans the slide.
            nbr_lists = cen_t.query_ball_point(cen, 2.0 * hrad + 1e-9, workers=nt)
            ii_parts: list[np.ndarray] = []
            jj_parts: list[np.ndarray] = []
            for i_c in range(n_pr):
                lst = nbr_lists[i_c]
                if len(lst) <= 1:
                    continue
                js = np.asarray(lst, dtype=np.int32)
                ri = hrad[i_c]
                keep = (hrad[js] < ri) | ((hrad[js] == ri) & (js > i_c))
                if not np.any(keep):
                    continue
                js = js[keep]
                dx_c = hcx[js] - hcx[i_c]
                dy_c = hcy[js] - hcy[i_c]
                rsum = ri + hrad[js] + 1e-9
                ov = (dx_c * dx_c + dy_c * dy_c) <= (rsum * rsum)
                if np.any(ov):
                    js = js[ov]
                    ii_parts.append(np.full(js.size, i_c, dtype=np.int32))
                    jj_parts.append(js)
            if ii_parts:
                ii_all = np.concatenate(ii_parts)
                jj_all = np.concatenate(jj_parts)
                row_e = np.concatenate([ii_all, jj_all])
                col_e = np.concatenate([jj_all, ii_all])
                ord_e = np.lexsort((col_e, row_e))
                row_e = row_e[ord_e]
                nb_idx = col_e[ord_e].astype(np.int32, copy=False)
                nb_ip = np.searchsorted(row_e, np.arange(n_pr + 1, dtype=np.int32)).astype(np.int64)
            else:
                nb_ip = np.zeros(n_pr + 1, dtype=np.int64)
                nb_idx = np.empty(0, dtype=np.int32)
            hval = kmod.validate_convex_hulls_2d(hip, hx, hy, hrad, hval, anc_x, anc_y, nuc_ip, nb_ip, nb_idx, n_pr, nt)
    return hip, hx, hy, hval


def _compute_local_prior_dm_z(
    prior: np.ndarray,
    g: np.ndarray,
    w: np.ndarray,
    mx: np.ndarray,
    my: np.ndarray,
    eval_idx: np.ndarray,
    n_pr: int,
    n_genes: int,
    k_loc: int,
    n_threads: int,
) -> np.ndarray:
    """Exact chunked sparse-matmul Kish-weighted DM z-score on each nucleus's k_loc nearest nuclei."""
    out = np.zeros(n_pr, dtype=np.float64)
    if eval_idx.size == 0 or n_pr < 2 or n_genes <= 1 or k_loc < 2:
        return out
    pos = prior > 0
    if not np.any(pos):
        return out
    w_in = w[pos]
    g_in = g[pos]
    c_in = (prior[pos] - 1).astype(np.int32)
    X = sp.coo_matrix((w_in, (c_in, g_in)), shape=(n_pr, n_genes), dtype=np.float64).tocsr()
    X.sum_duplicates()
    X.eliminate_zeros()
    X2 = X.multiply(X)
    cnt_c = np.asarray(X.sum(axis=1), dtype=np.float64).ravel()
    w2_c = np.bincount(c_in, weights=w_in * w_in, minlength=n_pr)
    c2_c = cnt_c * cnt_c
    pos_c = (cnt_c > 0.0).astype(np.float64)
    cents = np.column_stack([mx, my])
    k_q = min(int(k_loc), n_pr)
    _, nn = cKDTree(cents).query(cents[eval_idx], k=k_q, workers=n_threads)
    if k_q == 1:
        nn = nn[:, None]
    chunk = 256
    for s0 in range(0, eval_idx.size, chunk):
        s1 = min(s0 + chunk, eval_idx.size)
        blk = nn[s0:s1]
        m = blk.shape[0]
        rows = np.repeat(np.arange(m, dtype=np.int32), k_q)
        cols = blk.ravel().astype(np.int32)
        A = sp.csr_matrix((np.ones(rows.size, dtype=np.float64), (rows, cols)), shape=(m, n_pr))
        S1 = (A @ X).tocsr()
        S2 = (A @ X2).tocsr()
        S1.eliminate_zeros()
        S1_inv = S1.copy()
        S1_inv.data = 1.0 / np.maximum(S1_inv.data, _EPS)
        tot_w = A @ cnt_c
        tot_w2 = A @ w2_c
        c2_sum = A @ c2_c
        cp = A @ pos_c
        ge = np.diff(S1.indptr).astype(np.float64)
        rsum = np.asarray(S2.multiply(S1_inv).sum(axis=1), dtype=np.float64).ravel()
        s_obs = tot_w * rsum - c2_sum
        e0 = (ge - 1.0) * (tot_w2 - c2_sum * (tot_w2 / np.maximum(tot_w * tot_w, _EPS)))
        df = np.maximum(1.0, (cp - 1.0) * np.maximum(ge - 1.0, 0.0))
        valid = (ge > 1.0) & (cp > 1.0) & (tot_w > 0.0) & (e0 > 0.0)
        if np.any(valid):
            se = (e0[valid] / df[valid]) * np.sqrt(2.0 * df[valid])
            out[eval_idx[s0:s1][valid]] = (s_obs[valid] - e0[valid]) / np.maximum(se, _EPS)
    return out


def _fit_cell_type_hierarchy(
    X: sp.csr_matrix,
    cell_mass: np.ndarray,
    active: np.ndarray,
    p_global: np.ndarray,
    alpha_knn: float,
    s_gene: float,
) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Deterministic Marchenko-Pastur hierarchical multinomial-mixture EB gene model."""
    n_cells, n_genes = X.shape
    if n_genes <= 1 or s_gene <= 1e-6 or n_cells < 4:
        return np.ones((n_cells, 1), dtype=np.float64), p_global[None, :].copy(), max(alpha_knn, 1e6), 1

    good = active & (cell_mass >= 5.0)
    idx_good = np.nonzero(good)[0]
    c_act = idx_good.shape[0]
    if c_act < 6:
        return np.ones((n_cells, 1), dtype=np.float64), p_global[None, :].copy(), max(alpha_knn, 10.0), 1

    Xg = X[idx_good]
    ng = cell_mass[idx_good]
    p_safe = np.maximum(p_global, _EPS)

    Xg_sq = Xg.copy()
    Xg_sq.data = Xg_sq.data * Xg_sq.data
    inv_ng = 1.0 / np.maximum(ng, 1.0)
    col_sum_sq = np.asarray(Xg_sq.multiply(inv_ng[:, None]).sum(axis=0)).ravel()
    col_sum = np.asarray(Xg.sum(axis=0)).ravel()
    total_ng = float(np.sum(ng))
    p_emp = col_sum / max(total_ng, 1.0)
    chi2_g = np.maximum((col_sum_sq - total_ng * p_emp * p_emp) / np.maximum(p_emp + 1.0 / n_genes, _EPS), 0.0)

    g_top = min(n_genes, _G_TOP_MP)
    sel = np.lexsort((-p_emp, -chi2_g))[:g_top] if n_genes > g_top else np.arange(n_genes, dtype=np.int32)

    Xs = Xg[:, sel].toarray()
    ps = np.maximum(p_emp[sel], 1.0 / max(total_ng, float(n_genes)))
    ps /= np.sum(ps)
    ns = Xs.sum(axis=1)
    Z = (Xs - ns[:, None] * ps[None, :]) / np.sqrt(np.maximum(ns, 1.0)[:, None] * ps[None, :] + 1.0)
    Z -= Z.mean(axis=0, keepdims=True)
    cov = (Z.T @ Z) / float(c_act)
    cov = 0.5 * (cov + cov.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = eigvals[::-1]
    eigvecs = eigvecs[:, ::-1]

    mp_edge = (1.0 + math.sqrt(float(g_top) / float(c_act))) ** 2
    r_mp = int(np.sum(eigvals > mp_edge))
    k_types = max(1, min(r_mp + 1, _K_TYPES_MAX, c_act // 3))

    if k_types == 1:
        phi = p_safe[None, :].copy()
        phi /= phi.sum(axis=1, keepdims=True)
        return np.ones((n_cells, 1), dtype=np.float64), phi, max(alpha_knn, 1.0), 1

    r_use = min(k_types, eigvecs.shape[1])
    U = Z @ eigvecs[:, :r_use]
    u_norm = np.linalg.norm(U, axis=1)
    Un = U / np.maximum(u_norm, _EPS)[:, None]

    # Deterministic farthest-point seeding (invariant to eigenvector signs & gene/row permutations)
    seeds = np.empty(k_types, dtype=np.int64)
    first = int(np.argmax(u_norm))
    seeds[0] = first
    min_d2 = np.maximum(0.0, 2.0 - 2.0 * (Un @ Un[first]))
    for k in range(1, k_types):
        min_d2[seeds[:k]] = -1.0
        nxt = int(np.argmax(min_d2))
        seeds[k] = nxt
        min_d2 = np.minimum(min_d2, np.maximum(0.0, 2.0 - 2.0 * (Un @ Un[nxt])))

    alpha_prior = min(max(alpha_knn, 10.0), 500.0)
    assign = np.argmax(Un @ Un[seeds].T, axis=1)
    phi = np.empty((k_types, n_genes), dtype=np.float64)
    pi_k = np.full(k_types, 1.0 / k_types, dtype=np.float64)
    for k in range(k_types):
        mk = assign == k
        cnt_k = np.asarray(Xg[mk].sum(axis=0)).ravel() if np.any(mk) else np.zeros(n_genes, dtype=np.float64)
        prof = cnt_k + alpha_prior * p_safe
        phi[k] = prof / np.sum(prof)

    scale_c = alpha_prior / (alpha_prior + ng)
    qg = np.full((c_act, k_types), 1.0 / k_types, dtype=np.float64)
    for _ in range(10):
        log_phi = np.log(np.maximum(phi, _EPS))
        logits = (Xg @ log_phi.T) * scale_c[:, None] + np.log(np.maximum(pi_k, 1e-6))[None, :]
        logits -= np.max(logits, axis=1, keepdims=True)
        ew = np.exp(logits)
        qg = ew / np.maximum(ew.sum(axis=1, keepdims=True), 1e-300)
        pi_k = (qg.sum(axis=0) + 1.0) / (float(c_act) + float(k_types))
        counts_k = qg.T @ Xg + alpha_prior * p_safe[None, :]
        phi = counts_k / np.maximum(counts_k.sum(axis=1, keepdims=True), 1e-300)

    log_phi = np.log(np.maximum(phi, _EPS))
    scale_all = alpha_prior / (alpha_prior + np.maximum(cell_mass, 0.0))
    logits_all = (X @ log_phi.T) * scale_all[:, None] + np.log(np.maximum(pi_k, 1e-6))[None, :]
    logits_all -= np.max(logits_all, axis=1, keepdims=True)
    ew_all = np.exp(logits_all)
    q_all = ew_all / np.maximum(ew_all.sum(axis=1, keepdims=True), 1e-300)

    mu_s = np.maximum(qg @ phi[:, sel], 1.0 / max(total_ng, float(n_genes)))
    mu_s /= mu_s.sum(axis=1, keepdims=True)
    s_res = float(np.sum(((Xs - ns[:, None] * mu_s) ** 2) / mu_s))
    e_res = float(max(g_top - 1, 1)) * float(np.sum(ns)) * max(1.0 - float(k_types) / float(c_act), 0.1)
    d_res = float(max(g_top - 1, 1)) * float(np.sum(ns * np.maximum(ns - 1.0, 0.0)))
    rho_within = max(0.0, (s_res - e_res) / max(d_res, 1.0)) * s_gene
    alpha_within = min(max((1.0 - rho_within) / max(rho_within, 1e-5), 5.0), 1e6)
    return q_all, phi, alpha_within, k_types


def _half_decay_radius(radii: list[float], vals: list[float]) -> float:
    v0 = vals[0]
    v_floor = max(0.0, min(vals[-1], v0))
    span = v0 - v_floor
    if span <= _EPS:
        return max(1.0, radii[min(2, len(radii) - 1)])
    target = v_floor + 0.5 * span
    for idx in range(1, len(vals)):
        if vals[idx] <= target:
            vp, vc = vals[idx - 1], vals[idx]
            frac = (vp - target) / max(vp - vc, _EPS)
            return max(
                1.0,
                math.exp(math.log(max(radii[idx - 1], 1e-6)) + frac * (math.log(max(radii[idx], 1e-6)) - math.log(max(radii[idx - 1], 1e-6)))),
            )
    return max(1.0, radii[-1])



def _wquant_1d(vals: np.ndarray, weights: np.ndarray, q: float, fallback: float, kmod=None) -> float:
    if vals.size == 0 or weights.size != vals.size:
        return fallback
    w_all = np.ascontiguousarray(weights, dtype=np.float64)
    _dsum = kmod.deterministic_sum_1d if kmod is not None else (lambda a: float(np.sum(a)))
    tot = float(_dsum(w_all))
    if not (math.isfinite(tot) and tot > 1e-12):
        return fallback
    qf = min(max(float(q), 0.0), 1.0)
    if qf <= 0.0:
        pos = w_all > 0.0
        return float(np.min(vals[pos])) if np.any(pos) else fallback
    if qf >= 1.0:
        pos = w_all > 0.0
        return float(np.max(vals[pos])) if np.any(pos) else fallback
    if float(np.min(w_all)) == float(np.max(w_all)):
        n_v = vals.size
        idx = max(0, min(int(math.ceil(qf * n_v)) - 1, n_v - 1))
        return float(np.partition(vals, idx)[idx])
    v = vals
    w = w_all
    tgt = qf * tot
    while v.size > 64:
        piv = float(np.partition(v, v.size // 2)[v.size // 2])
        lt = v < piv
        w_lt = float(_dsum(np.ascontiguousarray(w[lt], dtype=np.float64))) if np.any(lt) else 0.0
        if tgt <= w_lt and np.any(lt):
            v = v[lt]
            w = w[lt]
            continue
        eq = v == piv
        w_eq = float(_dsum(np.ascontiguousarray(w[eq], dtype=np.float64)))
        if tgt <= w_lt + w_eq:
            return piv
        gt = v > piv
        if not np.any(gt):
            return piv
        tgt -= (w_lt + w_eq)
        v = v[gt]
        w = w[gt]
    o = np.argsort(v, kind="mergesort")
    cs = np.cumsum(w[o])
    return float(v[o[min(int(np.searchsorted(cs, tgt)), o.size - 1)]])

def _estimate_correlation_radius(
    coords: np.ndarray,
    g: np.ndarray,
    p_global: np.ndarray,
    log_lam_s: np.ndarray,
    s_gene: float,
    n_threads: int,
    k_probe_req: int | None = None,
    sig_w: np.ndarray | None = None,
) -> float:
    """Data-driven spatial/gene half-decay correlation scale (multi-octave coarse probe + local O(2)-invariant query selection)."""
    n = coords.shape[0]
    k_target = max(_K_PROBE, int(k_probe_req)) if k_probe_req is not None else _K_PROBE
    k_phys = min(k_target, n - 1)
    if k_phys < 12:
        return 1.5
    if sig_w is None:
        # Multi-octave self-stopping coarse cell-radius probe:
        # steps through 2^d = 4x area-thinned (2x radius-doubling) octaves until local density
        # and trigamma-gated gene autocorrelation half-decay, with no hardcoded transcript ceiling.
        kp_0 = min(_K_PROBE, n - 1)
        if kp_0 < 12:
            return 1.5
        cx_0 = float(np.mean(coords[:, 0]))
        cy_0 = float(np.mean(coords[:, 1]))
        r2_0 = np.round((coords[:, 0] - cx_0) ** 2 + (coords[:, 1] - cy_0) ** 2, 10)
        rad_ord_0 = np.argsort(r2_0, kind="mergesort")
        q_0 = (
            np.sort(rad_ord_0[np.linspace(0, n - 1, _M_MAX_CAP, dtype=np.int64)]).astype(np.int64)
            if n > _M_MAX_CAP
            else np.arange(n, dtype=np.int64)
        )
        mean_ll_0 = float(np.mean(log_lam_s))
        var_ll_0 = max(float(np.var(log_lam_s)), _EPS)
        ll_c0 = log_lam_s - mean_ll_0
        # Exact 2D homogeneous Poisson variance of log(lam_{k_d}): trigamma(k_d) = pi^2/6 - sum_{m=1}^{k_d-1} 1/m^2
        psi1_kd = (math.pi * math.pi) / 6.0 - sum(1.0 / float(m * m) for m in range(1, _K_DENS))
        r_ex = max(0.0, (var_ll_0 - psi1_kd) / psi1_kd)
        w_dens = (r_ex * r_ex) / (1.0 + r_ex * r_ex)
        n_g0 = p_global.shape[0]
        do_g0 = n_g0 > 1 and w_dens > 1e-6
        if do_g0:
            wg_0 = 1.0 / (p_global + 1.0 / float(n_g0))
            e0_0 = float(np.sum((p_global ** 2) * wg_0))
            gq_0 = g[q_0]
            wgq_0 = wg_0[gq_0]
        rad_all: list[float] = []
        vg_all: list[float] = []
        rd_oct0 = 1.5
        vd_init = 0.0
        vg_init = 0.0
        oct_s = 1
        while (n // oct_s) > kp_0 + 1:
            n_ref = n // oct_s
            if n_ref <= kp_0 + 1:
                break
            if oct_s == 1:
                th_0 = None
                tr_0 = cKDTree(coords)
            else:
                th_0 = np.sort(rad_ord_0[np.linspace(0, n - 1, n_ref, dtype=np.int64)]).astype(np.int64)
                tr_0 = cKDTree(coords[th_0])
            e_st = max(1, int(math.ceil(float(_K_DENS) / float(oct_s))))
            ed_0: list[int] = []
            ec_0 = e_st
            while ec_0 <= kp_0 + 1:
                if not ed_0 or ec_0 > ed_0[-1]:
                    ed_0.append(ec_0)
                ec_0 *= 2
            if not ed_0 or ed_0[-1] < kp_0 + 1:
                ed_0.append(kp_0 + 1)
            if len(ed_0) < 3:
                break
            dq_0, nnq_0 = tr_0.query(coords[q_0], k=kp_0 + 1, workers=n_threads)
            if th_0 is not None:
                nnq_0 = th_0[nnq_0]
            rad_l: list[float] = []
            vd_l: list[float] = []
            vg_l: list[float] = []
            for a, b in zip(ed_0[:-1], ed_0[1:]):
                cnt_ab = max(b - a, 1)
                mid = (a + b) // 2
                r_m = dq_0[:, mid] if (cnt_ab & 1) else 0.5 * (dq_0[:, mid - 1] + dq_0[:, mid])
                rad_l.append(float(np.mean(r_m)))
                vd_l.append(max(0.0, float(np.mean(ll_c0[q_0] * ll_c0[nnq_0[:, a:b]].mean(axis=1)) / var_ll_0)))
                if do_g0:
                    vg_l.append(max(0.0, float(np.mean(wgq_0 * (g[nnq_0[:, a:b]] == gq_0[:, None]).mean(axis=1)) - e0_0)))
            if oct_s == 1:
                rd_oct0 = _half_decay_radius(rad_l, vd_l)
                vd_init = vd_l[0]
                if do_g0:
                    vg_init = vg_l[0]
                    rad_all.extend(rad_l)
                    vg_all.extend(vg_l)
            elif do_g0:
                r_prev = rad_all[-1] if rad_all else 0.0
                for rr, vv in zip(rad_l, vg_l):
                    if rr > r_prev * 1.05:
                        rad_all.append(rr)
                        vg_all.append(vv)
            # Expand to coarser octaves only when local density already decayed (excludes macroscopic
            # 2-region tissue-vs-noise-box plateaus) while gene correlation remains above half-peak.
            vd_decayed = (vd_init <= 0.0) or (vd_l[-1] <= 0.5 * vd_init)
            if not (do_g0 and vg_init > 0.0 and vd_decayed and w_dens * vg_l[-1] > 0.5 * vg_init):
                break
            oct_s *= 4
        if do_g0 and vg_init > 0.0 and len(rad_all) >= 2:
            return max(rd_oct0, w_dens * _half_decay_radius(rad_all, vg_all))
        return rd_oct0

    if float(np.sum(sig_w)) <= 1e-6:
        return 1.5
    sw_tot = float(np.sum(sig_w))
    max_w = float(np.max(sig_w))
    inv_sw = 1.0 / sw_tot
    q_all = np.nonzero(sig_w > 1e-3 * max_w)[0].astype(np.int64)
    if q_all.size > _M_MAX_CAP:
        # Local O(2)/shift/scale-invariant query selection via unique-site |cos(v1, v2)|,
        # breaking exact ties (e.g. regular pixel/bin grids at |cos| = 0) by evenly spaced radial rank
        # so queries span the entire tissue uniformly rather than clumping into array-order strips.
        _xy = coords[:, :2]
        _same_xy = (_xy[1:, 0] == _xy[:-1, 0]) & (_xy[1:, 1] == _xy[:-1, 1]) if n > 1 else np.zeros(0, dtype=bool)
        if np.any(_same_xy):
            _f_xy = np.empty(n, dtype=bool)
            _f_xy[0] = True
            _f_xy[1:] = ~_same_xy
            _inv_xy = np.cumsum(_f_xy, dtype=np.int64) - 1
            _u_xy = _xy[_f_xy]
            _q_u = np.unique(_inv_xy[q_all])
            if _u_xy.shape[0] >= 3 and _q_u.size > 0:
                _, _nn3 = cKDTree(_u_xy).query(_u_xy[_q_u], k=3, workers=n_threads)
                _p0 = _u_xy[_q_u]
                _v1 = _u_xy[_nn3[:, 1]] - _p0
                _v2 = _u_xy[_nn3[:, 2]] - _p0
                _ca_u = np.abs(_v1[:, 0] * _v2[:, 0] + _v1[:, 1] * _v2[:, 1]) / np.maximum(
                    np.hypot(_v1[:, 0], _v1[:, 1]) * np.hypot(_v2[:, 0], _v2[:, 1]), 1e-18
                )
                _sc_u = np.ones(_u_xy.shape[0], dtype=np.float64)
                _sc_u[_q_u] = _ca_u
                _score = _sc_u[_inv_xy[q_all]]
            else:
                _score = np.zeros(q_all.size, dtype=np.float64)
        else:
            _, _nn3 = cKDTree(_xy).query(_xy[q_all], k=3, workers=n_threads)
            _p0 = _xy[q_all]
            _v1 = _xy[_nn3[:, 1]] - _p0
            _v2 = _xy[_nn3[:, 2]] - _p0
            _ca = np.abs(_v1[:, 0] * _v2[:, 0] + _v1[:, 1] * _v2[:, 1]) / np.maximum(
                np.hypot(_v1[:, 0], _v1[:, 1]) * np.hypot(_v2[:, 0], _v2[:, 1]), 1e-18
            )
            _score = _ca
        _kth = float(np.partition(_score, _M_MAX_CAP)[_M_MAX_CAP])
        _lt = np.nonzero(_score < _kth - 1e-12)[0]
        _eq = np.nonzero(np.abs(_score - _kth) <= 1e-12)[0]
        _need = _M_MAX_CAP - _lt.size
        if _eq.size > _need and _need > 0:
            _cx_q = float(np.dot(sig_w, coords[:, 0])) * inv_sw
            _cy_q = float(np.dot(sig_w, coords[:, 1])) * inv_sw
            _eq_idx = q_all[_eq]
            _r2_eq = np.round((coords[_eq_idx, 0] - _cx_q) ** 2 + (coords[_eq_idx, 1] - _cy_q) ** 2, 10)
            _eq_r = _eq[np.argsort(_r2_eq, kind="mergesort")]
            _eq_pick = _eq_r[np.linspace(0, _eq_r.size - 1, _need, dtype=np.int64)]
            q_all = np.sort(q_all[np.concatenate([_lt, _eq_pick])]).astype(np.int64)
        else:
            q_all = np.sort(q_all[np.argpartition(_score, _M_MAX_CAP)[:_M_MAX_CAP]]).astype(np.int64)
    mean_ll = float(np.dot(sig_w, log_lam_s)) * inv_sw
    var_ll = max(float(np.dot(sig_w, (log_lam_s - mean_ll) ** 2)) * inv_sw, _EPS)
    if q_all.size == 0:
        return 1.5

    stride_p = max(1, int(math.ceil(float(k_phys) / float(_K_MESO))))
    if stride_p > 1 and n > 2 * _K_MESO:
        cx_m = float(np.dot(sig_w, coords[:, 0])) * inv_sw
        cy_m = float(np.dot(sig_w, coords[:, 1])) * inv_sw
        r2 = np.round((coords[:, 0] - cx_m) ** 2 + (coords[:, 1] - cy_m) ** 2, 10)
        rad_ord = np.argsort(r2, kind="mergesort")
        th_p = np.sort(rad_ord[np.linspace(0, n - 1, max(_K_MESO, n // stride_p), dtype=np.int64)]).astype(np.int64)
        kp = min(int(math.ceil(float(k_phys) / float(stride_p))), th_p.size - 1)
        ref_tree = cKDTree(coords[th_p])
    else:
        th_p = None
        kp = k_phys
        ref_tree = cKDTree(coords)

    e_start = max(1, int(math.ceil(float(_K_DENS) / float(stride_p))))
    edges = []
    e_cur = e_start
    while e_cur <= kp + 1:
        if not edges or e_cur > edges[-1]:
            edges.append(e_cur)
        e_cur *= 2
    if not edges or edges[-1] < kp + 1:
        edges.append(kp + 1)
    if len(edges) < 3:
        dq0, _ = ref_tree.query(coords[q_all[:min(4096, q_all.size)]], k=kp + 1, workers=n_threads)
        return max(1.0, float(np.median(dq0[:, -1])))

    n_sh = len(edges) - 1
    do_gene = p_global.shape[0] > 1 and s_gene > 1e-6
    if do_gene:
        n_genes = p_global.shape[0]
        wg = 1.0 / (p_global + 1.0 / float(n_genes))
        e0 = float(np.sum((p_global ** 2) * wg))

    ll_c = log_lam_s - mean_ll
    sum_w = 0.0
    sum_r = np.zeros(n_sh, dtype=np.float64)
    sum_d = np.zeros(n_sh, dtype=np.float64)
    sum_g = np.zeros(n_sh, dtype=np.float64) if do_gene else None
    chunk = 2048
    for s0 in range(0, q_all.size, chunk):
        qi = q_all[s0:s0 + chunk]
        dq, nnq = ref_tree.query(coords[qi], k=kp + 1, workers=n_threads)
        if th_p is not None:
            nnq = th_p[nnq]
        wc = sig_w[qi]
        sum_w += float(np.sum(wc))
        w_vqc = wc * ll_c[qi]
        if do_gene:
            gqc = g[qi]
            w_wgqc = wc * wg[gqc]
        for j, (a, b) in enumerate(zip(edges[:-1], edges[1:])):
            cnt_ab = max(b - a, 1)
            inv_ba = 1.0 / float(cnt_ab)
            mid = (a + b) // 2
            r_med = dq[:, mid] if (cnt_ab & 1) else 0.5 * (dq[:, mid - 1] + dq[:, mid])
            sum_r[j] += float(np.dot(wc, r_med))
            sum_d[j] += float(np.dot(w_vqc, ll_c[nnq[:, a:b]].sum(axis=1))) * inv_ba
            if do_gene:
                sum_g[j] += float(np.dot(w_wgqc, (g[nnq[:, a:b]] == gqc[:, None]).sum(axis=1))) * inv_ba
    del ref_tree, q_all, ll_c

    inv_w = 1.0 / max(sum_w, _EPS)
    radii = [float(sum_r[j] * inv_w) for j in range(n_sh)]
    vals_d = [max(0.0, float((sum_d[j] * inv_w) / var_ll)) for j in range(n_sh)]
    r_dens_c = _half_decay_radius(radii, vals_d)
    if do_gene:
        vals_g = [max(0.0, float(sum_g[j] * inv_w) - e0) for j in range(n_sh)]
        r_gene_c = _half_decay_radius(radii, vals_g)
        return max(1.0, s_gene * r_gene_c + (1.0 - s_gene) * r_dens_c)
    return r_dens_c

def _discover_density_peaks(
    kernels,
    coords: np.ndarray,
    log_lam_s: np.ndarray,
    lam: np.ndarray,
    nn: np.ndarray,
    prior: np.ndarray,
    h_mode: float,
    r_nuc_med: float,
    lam_thresh: np.ndarray,
    kappa_prior: float,
    n_threads: int,
    g: np.ndarray | None = None,
    ws: np.ndarray | None = None,
    p_global: np.ndarray | None = None,
    s_gene: float = 0.0,
) -> np.ndarray:
    """Discover non-maximum-suppressed local density peaks above local ``lam_thresh``."""
    is_max, _ = nn.cover(log_lam_s, prior) if hasattr(nn, "cover") else kernels.find_local_maxima_and_prior_cover(nn, log_lam_s, prior, n_threads)
    cand_idx = np.nonzero(is_max & (lam > lam_thresh))[0]
    if cand_idx.size == 0:
        return np.empty(0, dtype=np.int64)
    cand_idx = cand_idx[np.lexsort((cand_idx, -log_lam_s[cand_idx]))]

    # Suppress peaks only within a prior nucleus's own core (never an entire neighbor-cell spacing away)
    if kappa_prior > 1e-6 and np.any(prior > 0):
        r_pr_sup = kappa_prior * max(2.0 * r_nuc_med, 1.0 * h_mode)
        dp, _ = cKDTree(coords[prior > 0]).query(coords[cand_idx], k=1, workers=n_threads)
        cand_idx = cand_idx[dp > r_pr_sup]
        if cand_idx.size == 0:
            return np.empty(0, dtype=np.int64)

    r_nms = max(h_mode, 1.0)
    pk_pts = coords[cand_idx]
    pk_tree = cKDTree(pk_pts)
    nbrs = pk_tree.query_ball_tree(pk_tree, r=r_nms)

    # Poisson-debiased TF-IDF Neighborhood Composition Vector (NCV) bilateral NMS in stain-free mode:
    # suppresses peak b under higher peak a iff d(a, b) <= r_nms * ((1 - s_gene) + s_gene * rho_ncv(a, b)).
    # Smoothly reduces to exact spatial NMS as s_gene -> 0; reuses existing nn (zero new scale constant).
    m_ncv = None
    use_ncv = (
        g is not None
        and ws is not None
        and p_global is not None
        and s_gene > 1e-6
        and p_global.shape[0] > 1
        and not np.any(prior > 0)
    )
    if use_ncv:
        n_genes = p_global.shape[0]
        m_pk = cand_idx.shape[0]
        k_use = nn.shape[1]
        idf = 1.0 / np.sqrt(np.maximum(p_global, 1.0 / float(n_genes)))
        if np.unique(coords[:, :2], axis=0).shape[0] < coords.shape[0]:
            _, u_idx, inv_u = np.unique(np.round(coords, 10), axis=0, return_index=True, return_inverse=True)
            nu = u_idx.shape[0]
            ku = min(k_use, nu)
            _, nb_u = cKDTree(coords[u_idx]).query(pk_pts, k=ku, workers=n_threads)
            if ku == 1:
                nb_u = nb_u[:, None]
            s_site = sp.csr_matrix((ws * idf[g], (inv_u, g)), shape=(nu, n_genes), dtype=np.float64)
            s_site.sum_duplicates()
            b_site = np.bincount(inv_u, weights=ws * (idf[g] ** 2), minlength=nu)
            w_site = np.bincount(inv_u, weights=ws, minlength=nu)
            a_nb = sp.csr_matrix(
                (np.ones(m_pk * ku, dtype=np.float64), (np.repeat(np.arange(m_pk, dtype=np.int32), ku), nb_u.ravel())),
                shape=(m_pk, nu),
            )
            mat = (a_nb @ s_site).tocsr()
            w_tot_pk = np.sum(w_site[nb_u], axis=1)
            bias_diag = np.sum(b_site[nb_u], axis=1)
        else:
            nn_pk = nn.rows(cand_idx) if hasattr(nn, "rows") else nn[cand_idx]
            rows = np.repeat(np.arange(m_pk, dtype=np.int32), k_use)
            nb_flat = nn_pk.ravel()
            mat = sp.csr_matrix((ws[nb_flat] * idf[g[nb_flat]], (rows, g[nb_flat])), shape=(m_pk, n_genes), dtype=np.float64)
            mat.sum_duplicates()
            w_tot_pk = np.sum(ws[nn_pk], axis=1)
            bias_diag = np.sum(ws[nn_pk] * (idf[g[nn_pk]] ** 2), axis=1)
        norm2 = np.asarray(mat.multiply(mat).sum(axis=1)).ravel()
        sig2 = (norm2 - bias_diag) / np.maximum(w_tot_pk * np.maximum(w_tot_pk - 1.0, 1.0), 1e-12)
        raw_u = norm2 / np.maximum(w_tot_pk * w_tot_pk, 1e-12)
        denom = w_tot_pk * np.sqrt(np.maximum(sig2, raw_u / np.maximum(w_tot_pk, 1.0) + 1e-12))
        inv_d = np.divide(1.0, denom, out=np.zeros_like(denom), where=denom > 1e-12)
        m_ncv = (sp.diags(inv_d) @ mat).tocsr()

    suppressed = np.zeros(cand_idx.shape[0], dtype=np.bool_)
    kept = []
    for a in range(cand_idx.shape[0]):
        if suppressed[a]:
            continue
        kept.append(int(cand_idx[a]))
        if m_ncv is None:
            for b in nbrs[a]:
                if b > a:
                    suppressed[b] = True
        else:
            bs = [b for b in nbrs[a] if b > a and not suppressed[b]]
            if not bs:
                continue
            bs_arr = np.asarray(bs, dtype=np.int64)
            dists = np.linalg.norm(pk_pts[bs_arr] - pk_pts[a], axis=1)
            sims = np.clip(np.asarray((m_ncv[bs_arr] @ m_ncv[a].T).toarray()).ravel(), 0.0, 1.0)
            h_eff = r_nms * ((1.0 - s_gene) + s_gene * sims)
            hit_b = dists <= h_eff
            if np.any(hit_b):
                suppressed[bs_arr[hit_b]] = True
    return np.asarray(kept, dtype=np.int64)


def _merge_compatible_peak_cells(
    kernels,
    nn: np.ndarray,
    log_lam_s: np.ndarray,
    cid: np.ndarray,
    cand: np.ndarray,
    Pfg: np.ndarray,
    d_surf: np.ndarray,
    has_surf: np.ndarray,
    X_cg: sp.csr_matrix,
    cell_mass: np.ndarray,
    m_nuc_c: np.ndarray,
    active: np.ndarray,
    p_global: np.ndarray,
    alpha_0: float,
    kappa_prior: float,
    k_d: int,
    use_gene: bool,
    n_threads: int,
) -> int:
    """Deterministically merge adjacent unanchored cells when DM Bayes factor > 0 across a non-valley bridge."""
    n_cells = active.shape[0]
    if n_cells < 2:
        return 0
    elig = active & ((kappa_prior * m_nuc_c) < 1.5)
    if int(np.sum(elig)) < 1:
        return 0
    act_m = cell_mass[active & (cell_mass > 0.0)]
    if act_m.size == 0:
        return 0
    act_pr = cell_mass[active & (~elig) & (cell_mass > 0.0)]
    if act_pr.size > 0:
        m_ref = kappa_prior * float(np.median(act_pr)) + (1.0 - kappa_prior) * float(np.median(act_m))
    else:
        m_ref = float(np.median(act_m))
    max_merged_mass = 2.0 * m_ref
    # Smoothly disables the prior-absorption guard when prior trust kappa_prior -> 0.
    half_cell_mass = m_ref / max(2.0 * kappa_prior, 1e-6)
    psi_d = float(polygamma(1, k_d))

    n = cid.shape[0]
    cell_peak = np.full(n_cells, -1e9, dtype=np.float64)
    pos_idx = np.nonzero(cid > 0)[0]
    if pos_idx.size > 0:
        np.maximum.at(cell_peak, cid[pos_idx] - 1, log_lam_s[pos_idx])

    nbr = nn[:, 1 : k_d + 1]
    ca = np.repeat(cid, k_d)
    cb = cid[nbr.ravel()]
    keep = (ca > 0) & (cb > 0) & (ca != cb)
    if not np.any(keep):
        return 0
    ca_k = ca[keep]
    cb_k = cb[keep]
    ia = (np.minimum(ca_k, cb_k) - 1).astype(np.int64)
    ib = (np.maximum(ca_k, cb_k) - 1).astype(np.int64)
    # Never merge two concordant prior-anchored nuclei; allow unanchored fragments to merge into a matching cell
    ek = elig[ia] | elig[ib]
    if not np.any(ek):
        return 0
    ia = ia[ek]
    ib = ib[ek]
    rows_e = np.repeat(np.arange(n, dtype=np.int64), k_d)[keep][ek]
    cols_e = nbr.ravel()[keep][ek]
    bridge_ll = 0.5 * (log_lam_s[rows_e] + log_lam_s[cols_e])

    pair_key = ia * np.int64(n_cells) + ib
    order = np.argsort(pair_key, kind="mergesort")
    pk_s = pair_key[order]
    bl_s = bridge_ll[order]
    starts = np.concatenate(([0], np.nonzero(pk_s[1:] != pk_s[:-1])[0] + 1))
    ends = np.append(starts[1:], pk_s.shape[0])
    counts = ends - starts
    u_keys = pk_s[starts]
    u_a = (u_keys // np.int64(n_cells)).astype(np.int64)
    u_b = (u_keys % np.int64(n_cells)).astype(np.int64)

    a_vec = max(min(alpha_0, 200.0), 5.0) * p_global
    a_sum = float(np.sum(a_vec))
    lg_asum = float(gammaln(a_sum))
    lml_cache: dict[int, float] = {}

    def _dm_lml(ind: np.ndarray, dat: np.ndarray) -> float:
        av = a_vec[ind]
        return lg_asum - float(gammaln(a_sum + float(np.sum(dat)))) + float(np.sum(gammaln(av + dat) - gammaln(av)))

    def _get_lml(ci: int) -> float:
        v = lml_cache.get(ci)
        if v is None:
            s0, s1 = X_cg.indptr[ci], X_cg.indptr[ci + 1]
            v = _dm_lml(X_cg.indices[s0:s1], X_cg.data[s0:s1])
            lml_cache[ci] = v
        return v

    candidates = []
    for idx in range(u_keys.shape[0]):
        ec = int(counts[idx])
        if ec < 8:
            continue
        a, b = int(u_a[idx]), int(u_b[idx])
        both_elig = bool(elig[a] and elig[b])
        if cell_mass[a] + cell_mass[b] > max_merged_mass:
            continue
        # Do not absorb a full-sized (>= m_ref / 2) unanchored cell into an adjacent prior-anchored cell.
        min_ab = min(float(cell_mass[a]), float(cell_mass[b]))
        if (not both_elig) and min_ab >= half_cell_mass:
            continue
        # Extreme-value saddle depth for max(log_lam_s) over min(m_a, m_b) / k_d Gamma(k_d) disks.
        saddle_drop = math.sqrt(psi_d * 2.0 * math.log(max(min_ab / float(k_d), math.e)))
        if float(np.median(bl_s[starts[idx] : ends[idx]])) < min(cell_peak[a], cell_peak[b]) - saddle_drop:
            continue
        if use_gene:
            rs = (X_cg[a] + X_cg[b]).tocsr()
            bf = _dm_lml(rs.indices, rs.data) - _get_lml(a) - _get_lml(b)
            if bf <= 0.0:
                continue
            score_m = bf + 0.1 * float(ec)
        else:
            score_m = float(ec)
        # Coalesce unanchored fragments into whole cells before testing absorption into prior-anchored cells.
        candidates.append((0 if both_elig else 1, -score_m, a, b))

    if not candidates:
        return 0
    candidates.sort()
    parent = np.arange(n_cells, dtype=np.int64)
    comp_mass = cell_mass.copy()

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    merged = 0
    for _, _, a, b in candidates:
        ra, rb = _find(a), _find(b)
        if ra == rb or ((not elig[ra]) and (not elig[rb])) or comp_mass[ra] + comp_mass[rb] > max_merged_mass:
            continue
        if (elig[ra] != elig[rb]) and min(float(comp_mass[ra]), float(comp_mass[rb])) >= half_cell_mass:
            continue
        if (not elig[rb]) and elig[ra]:
            ra, rb = rb, ra
        elif (elig[ra] == elig[rb]) and (comp_mass[rb] > comp_mass[ra] or (comp_mass[rb] == comp_mass[ra] and rb < ra)):
            ra, rb = rb, ra
        parent[rb] = ra
        comp_mass[ra] += comp_mass[rb]
        active[rb] = False
        merged += 1

    if merged == 0:
        return 0
    for ci in range(n_cells):
        parent[ci] = _find(ci)
    kernels.remap_merged_candidates(cand, Pfg, d_surf, has_surf, parent, n_threads)
    return merged


def _compute_gene_reliability(
    X_cg: sp.csr_matrix,
    cell_mass: np.ndarray,
    active: np.ndarray,
    q_type: np.ndarray,
    phi_type: np.ndarray,
    s_gene: float,
) -> np.ndarray:
    """Data-derived per-gene reliability beta_g in [0, 1] with zero tuning constants.

    Replaces the plug-in ``max(1 - exp(-I_g), JS)`` estimator (which inflated rare
    singleton/negative-control probes via ``1 / n_c`` variance in Pearson ``T_g`` and
    unpenalized KL) with the exact Dirichlet-Multinomial spike-and-slab posterior
    probability ``w_g = P(H_1 | C_{:,g})`` comparing ``H_1: DM(N_g, K * pi)`` (unit-mean
    one-pseudocount-per-type concentration) against ``H_0: Multinomial(N_g, pi)``,
    multiplied for ``K > 1`` by the prevalence-invariant contraharmonic depletion exclusivity
    ``sum_k pi_k d_{k,g}^2 / sum_k pi_k d_{k,g}`` where ``d_{k,g} = max(0, 1 - P(type=k | g) / pi_k)``
    is the per-type depletion (contraharmonic mean of depletion, in [0, 1]). For ``K = 1``, uses the
    matching sparse cell-level DM Bayes factor ``DM(N_g, C * pi_cell)`` vs
    ``Multinomial(N_g, pi_cell)``. A continuous ramp ``clip(N_g - 1, 0, 1)`` zeroes genes
    with ``<= 1`` effective transcript (zero degrees of freedom for overdispersion).
    """
    n_genes = X_cg.shape[1]
    if n_genes <= 1 or s_gene <= 1e-6:
        return np.zeros(n_genes, dtype=np.float64)
    idx_g = np.nonzero(active & (cell_mass >= 5.0))[0]
    c_act = idx_g.shape[0]
    if c_act < 4:
        return np.ones(n_genes, dtype=np.float64)

    qg = q_type[idx_g]
    ng = cell_mass[idx_g]
    Xg = X_cg[idx_g]
    k_types = phi_type.shape[0]
    c_kg = np.asarray(qg.T @ Xg, dtype=np.float64)
    n_g = c_kg.sum(axis=0)
    m_k = c_kg.sum(axis=1)
    m_tot = max(float(m_k.sum()), _EPS)
    dof_w = np.clip(n_g - 1.0, 0.0, 1.0)

    if k_types > 1:
        pi_k = np.maximum(m_k / m_tot, _EPS)
        pi_k /= np.sum(pi_k)
        a_t = float(k_types)
        ap = a_t * pi_k[:, None]
        ln_bf_t = (
            float(gammaln(a_t))
            - gammaln(a_t + n_g)
            + np.sum(gammaln(ap + c_kg) - gammaln(ap) - c_kg * np.log(pi_k[:, None]), axis=0)
        )
        w_t = dof_w / (1.0 + np.exp(-np.clip(ln_bf_t, -50.0, 50.0)))
        r_kg = c_kg / np.maximum(n_g[None, :], _EPS)
        dep_kg = np.maximum(0.0, 1.0 - r_kg / pi_k[:, None])
        dep_num = np.sum(pi_k[:, None] * (dep_kg * dep_kg), axis=0)
        dep_den = np.sum(pi_k[:, None] * dep_kg, axis=0)
        excl = np.where(dep_den > _EPS, dep_num / np.maximum(dep_den, _EPS), 0.0)
        return np.ascontiguousarray(np.clip(excl, 0.0, 1.0) * w_t, dtype=np.float64)

    # K = 1: exact sparse cell-level DM Bayes factor (only nonzero entries contribute).
    pi_c = np.maximum(ng / m_tot, _EPS)
    pi_c /= np.sum(pi_c)
    a_c = float(c_act)
    ap_c = a_c * pi_c
    Xg_coo = Xg.tocoo()
    rows, cols, vals = Xg_coo.row, Xg_coo.col, Xg_coo.data
    contrib = gammaln(ap_c[rows] + vals) - gammaln(ap_c[rows]) - vals * np.log(pi_c[rows])
    ln_bf_c = float(gammaln(a_c)) - gammaln(a_c + n_g) + np.bincount(cols, weights=contrib, minlength=n_genes)
    w_c = dof_w / (1.0 + np.exp(-np.clip(ln_bf_c, -50.0, 50.0)))
    return np.ascontiguousarray(w_c, dtype=np.float64)

def _update_cell_gene_norms(
    X: sp.csr_matrix,
    m_nuc_c: np.ndarray,
    m_cyto_c: np.ndarray,
    q_type: np.ndarray,
    phi_type: np.ndarray,
    m_nuc_g: np.ndarray,
    m_cyto_g: np.ndarray,
    alpha_within: float,
    active: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    n_cells = X.shape[0]
    if float(np.max(np.abs(m_nuc_g - 1.0))) < 1e-6:
        return np.ones(n_cells, dtype=np.float64), np.ones(n_cells, dtype=np.float64)
    base_n = q_type @ (phi_type @ m_nuc_g)
    base_c = q_type @ (phi_type @ m_cyto_g)
    obs_n = np.asarray(X @ m_nuc_g).ravel()
    obs_c = np.asarray(X @ m_cyto_g).ravel()
    avg_den = np.maximum(m_nuc_c + m_cyto_c + alpha_within, _EPS)
    z_n = np.where(active, np.clip((obs_n + alpha_within * base_n) / avg_den, 0.1, 10.0), 1.0)
    z_c = np.where(active, np.clip((obs_c + alpha_within * base_c) / avg_den, 0.1, 10.0), 1.0)
    return z_n, z_c


def _merge_split_rows(cols: tuple[np.ndarray | None, ...], w: np.ndarray):
    """Merge rows that agree on every column, before any sort key is computed from their weights.

    Returns ``(first, w_merged, inv)``: the first input row of each merged row in input order, its summed weight, and
    each input row's merged row. Returns ``None`` when all rows differ. Sums are correctly rounded, so 0.1 + 0.2 + 0.7
    gives exactly the weight 1.0 in any row order.
    """
    keys = [c for c in cols if c is not None]
    order = np.lexsort(keys)
    new = np.zeros(order.size, dtype=bool)
    new[:1] = True
    for c in keys:
        cs = c[order]
        new[1:] |= cs[1:] != cs[:-1]
    start = np.flatnonzero(new)
    if start.size == order.size:
        return None
    first = np.minimum.reduceat(order, start)
    w_s = w[order]
    w_m = np.add.reduceat(w_s, start)
    stop = np.append(start[1:], order.size)
    for k in np.flatnonzero(np.logical_or.reduceat(w_s != np.floor(w_s), start) & (stop - start > 1)):
        w_m[k] = math.fsum(w_s[start[k] : stop[k]].tolist())
    by_input = np.argsort(first)
    rank = np.empty(start.size, dtype=np.int64)
    rank[by_input] = np.arange(start.size)
    inv = np.empty(order.size, dtype=np.int64)
    inv[order] = rank[np.cumsum(new) - 1]
    return first[by_input], w_m[by_input], inv


def _canonicalize_axes(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map median-centered coordinates to one axis order and sign shared by all 8 axis flips and quarter turns.

    Equidistant neighbors on pixel or bin grids are resolved by row order and KD-tree traversal, which both
    follow the signed axes. Moments are summed over sorted values, so they ignore row order, and first moments
    pair opposite ranks, so they negate exactly with the axis. A zero or tied moment keeps the given axes.
    """
    def _first(v: np.ndarray) -> float:
        s = np.sort(w * v)
        return float(np.sum(s + s[::-1]))

    def _second(v: np.ndarray) -> float:
        return float(np.sum(np.sort(w * (v * v))))

    # 0.0 - v rather than -v, so zeros stay positive
    if _first(x) < 0.0:
        x = 0.0 - x
    if _first(y) < 0.0:
        y = 0.0 - y
    return (y, x) if _second(y) > _second(x) else (x, y)



def _index_dtype(n: int):
    # Query IDs lie in [0, n); leave room for index n used by SciPy for a miss.
    return np.int32 if n <= np.iinfo(np.int32).max else np.int64


def _compact_graph(pts: np.ndarray, k: int, nt: int):
    """Keep all k neighbors in query order with compact int32 indices when n fits."""
    n = len(pts)
    tree = cKDTree(pts)
    dist = np.empty((n, k), dtype=np.float64)
    nn = np.empty((n, k), dtype=_index_dtype(n))

    def run(a: int, b: int, workers: int) -> None:
        d, ix = tree.query(pts[a:b], k=k, workers=workers)
        dist[a:b] = d.reshape(b - a, k)
        nn[a:b] = ix.reshape(b - a, k)

    _run_chunked_pool(n, _KNN_CHUNK, nt, run)
    return dist, nn


def _local_fields(tree, pts: np.ndarray, k: int, loc: np.ndarray, peak: np.ndarray, scale: np.ndarray, nt: int):
    """Broadcast local null fields in chunks without materializing full N-by-k temporaries."""
    loc = 1.0 - np.clip(loc, 0.0, 1.0 - _EPS)
    peak = 1.0 - np.clip(peak, 0.0, 1.0 - _EPS)
    n = len(pts)
    s = np.empty(n, dtype=np.float64)
    p = np.empty_like(s)
    lam = np.empty_like(s)

    def run(a: int, b: int, workers: int) -> None:
        ix = tree.query(pts[a:b], k=k, workers=workers)[1].reshape(b - a, k)
        s[a:b] = 1.0 - np.prod(loc[ix], axis=1)
        p[a:b] = 1.0 - np.prod(peak[ix], axis=1)
        lam[a:b] = scale[ix[:, 0]]

    _run_chunked_pool(n, _KNN_CHUNK, nt, run)
    return s, p, lam


class _Planar:
    """Exact 2D unique-site neighbor index using SciPy cKDTree + C++20 sparse site products."""

    def __init__(self, pts: np.ndarray, k: int, nt: int):
        x = pts[:, 0]
        y = pts[:, 1]
        self.sorted = bool(np.all((x[:-1] < x[1:]) | ((x[:-1] == x[1:]) & (y[:-1] <= y[1:]))))
        if self.sorted:
            start = np.r_[True, (x[1:] != x[:-1]) | (y[1:] != y[:-1])]
            if np.any(
                (~start[1:])
                & (
                    (np.signbit(x[1:]) != np.signbit(x[:-1]))
                    | (np.signbit(y[1:]) != np.signbit(y[:-1]))
                )
            ):
                self.xy, self.uid = np.unique(pts, axis=0, return_inverse=True)
                self.uid = self.uid.ravel()
            else:
                self.xy = pts[start] if not np.all(start) else pts
                self.uid = np.cumsum(start, dtype=np.int32) - 1
        else:
            self.xy, self.uid = np.unique(pts, axis=0, return_inverse=True)
            self.uid = self.uid.ravel()
        self.k = min(k, len(self.xy) - 1)
        self.nt = nt
        self.tree = None
        self.full = self.short = self.distance = None
        self.span = 0

    def terminal(self, count: int):
        if self.span != count:
            self.rank(count)
            self.span = count
        return self.distance

    def rank(self, count: int):
        if count == 3 and self.short is not None and self.short.shape[1] == 3:
            return self.short
        if self.full is None:
            size = self.k + 1 if len(self.xy) < len(self.uid) else count
            size = min(len(self.xy), max(count, size))
            n_u = len(self.xy)
            if self.tree is None:
                self.tree = cKDTree(self.xy)
            rows = np.empty((n_u, size), dtype=np.int32)
            kth = np.empty(n_u, dtype=np.float64)
            for lo in range(0, n_u, _KNN_CHUNK):
                hi = min(n_u, lo + _KNN_CHUNK)
                dd, ii = self.tree.query(self.xy[lo:hi], k=size, workers=self.nt)
                if size == 1:
                    dd = dd[:, None]
                    ii = ii[:, None]
                rows[lo:hi] = ii
                kth[lo:hi] = dd[:, -1]
            short = rows[:, :3] if size > 3 else rows
            self.full, self.short, self.distance = rows, short, kth
        if count == 3 and self.short.shape[1] == 3:
            return self.short
        if count != self.full.shape[1]:
            raise ValueError("rank was not included in this planar packet")
        return self.full

    def sums(self, z: np.ndarray, w: np.ndarray, signal: np.ndarray) -> tuple[float, float]:
        n = len(self.xy)
        k = self.k
        if n <= k + 1:
            return 0.0, 0.0
        nn = self.rank(k + 1)
        X = sp.csr_matrix((w, (self.uid, z)), shape=(n, len(signal)))
        X.sum_duplicates()
        mass = np.asarray(X.sum(axis=1)).ravel()
        R, W = _cpp_mod.planar_products(nn, X.indptr, X.indices, X.data, mass, signal, self.nt)
        more = np.flatnonzero(np.diff(X.indptr) > 1)
        for a in range(0, len(more), _KNN_CHUNK):
            i = more[a : a + _KNN_CHUNK]
            col = nn[i, 1:].ravel()
            row = np.repeat(np.arange(len(i), dtype=np.int32), k)
            A = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(len(i), n))
            R[i] = X[i].multiply(A @ X).dot(signal)
        return float(R.sum()), float(W.sum())


def _site_sums(pts: np.ndarray, g: np.ndarray, w: np.ndarray, weights: np.ndarray, k: int, nt: int) -> tuple[float, float]:
    """Chunked sparse site-mixture homophily fallback when C++ planar index is unavailable."""
    xy, inv = np.unique(pts, axis=0, return_inverse=True)
    n = len(xy)
    if n <= k + 1:
        return 0.0, 0.0
    tree = cKDTree(xy)
    X = sp.csr_matrix((w, (inv, g)), shape=(n, len(weights)), dtype=np.float64)
    X.sum_duplicates()
    sums = np.asarray(X.sum(axis=1)).ravel()
    R = np.empty(n, dtype=np.float64)
    W = np.empty_like(R)
    for a in range(0, n, _KNN_CHUNK):
        b = min(n, a + _KNN_CHUNK)
        nn = tree.query(xy[a:b], k=k + 1, workers=nt)[1]
        col = nn[:, 1:].ravel().astype(_index_dtype(n))
        row = np.repeat(np.arange(b - a, dtype=np.int32), k)
        A = sp.csr_matrix((np.ones(len(row)), (row, col)), shape=(b - a, n))
        R[a:b] = X[a:b].multiply(A @ X).dot(weights)
        W[a:b] = sums[a:b] * (A @ sums)
    return float(R.sum()), float(W.sum())


class _NativeGraph:
    def __init__(self, p: np.ndarray, k: int, wide: int | None, nt: int, kernels):
        self.nt = nt
        self.kernels = kernels
        if wide:
            self.dist, self.rank, self.tail = _query_knn_with_shell_buf_chunked(cKDTree(p), p, k - 1, wide - 1, nt)
        else:
            self.dist, self.rank = _compact_graph(p, k, nt)
            self.tail = None
        self.shape = self.rank.shape

    def shells(self, u: int, inner: int, outer: int, scale: float):
        z = _compute_shell_log_r2_chunked(self.dist, self.tail, inner, outer, scale, n_threads=self.nt, scale_d_out=True)
        self.tail = None
        return z

    def unit(self, factor: float, divide: bool = False) -> None:
        if divide:
            self.dist /= factor
        else:
            self.dist *= factor

    def radius(self, r: int) -> np.ndarray:
        return self.dist[:, r].copy()

    def moments(self, g, w, prob, r, z=None, median: float = 0.0):
        if z is not None:
            return self.kernels.z_split_homophily_sums(self.rank, z, g, w, prob, r, median, self.nt)
        return self.kernels.pearson_homophily_sums(self.rank, g, w, prob, r, self.nt)

    def cover(self, value, label):
        return self.kernels.find_local_maxima_and_prior_cover(self.rank, value, label, self.nt)

    def density(self, w, r, h):
        return self.kernels.compute_density_and_smooth(self.dist, self.rank, w, r, h, self.nt)

    def owners(self, seeds, fixed, r):
        return self.kernels.seed_peak_owners(seeds, self.rank, fixed, r)

    def rows(self, idx, offset: int = 0, count: int | None = None):
        return self.rank[idx, offset : None if count is None else offset + count]

    def close(self) -> None:
        self.rank = self.dist = self.tail = None


def _segment_single(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    g_arr: np.ndarray,
    z_arr: np.ndarray | None,
    pr_arr: np.ndarray | None,
    w_arr: np.ndarray,
    backend: str,
    n_threads: int,
    preserve_prior_ids: bool = False,
    return_p0: bool = False,
):
    """Run exact single-tile SEPTUM segmentation on validated arrays."""
    n = x_arr.shape[0]
    merged = _merge_split_rows((pr_arr, g_arr, z_arr, y_arr, x_arr), w_arr)
    if merged is not None and merged[0].size >= 3:  # below 3 rows the solver returns early, without its usual diagnostics
        first, w_m, inv = merged
        *per_row, diag = _segment_single(
            x_arr[first], y_arr[first], g_arr[first], None if z_arr is None else z_arr[first],
            None if pr_arr is None else pr_arr[first], w_m, backend, n_threads, preserve_prior_ids, return_p0,
        )
        return (*(v[inv] for v in per_row), {**diag, "n_tx": n})
    kernels, backend_used = _select_kernels(backend, n)
    nt = max(1, int(n_threads))

    def _pack_ret(c_out, p_out, p0_out, d_out):
        return (c_out, p_out, p0_out, d_out) if return_p0 else (c_out, p_out, d_out)

    if n < 3:
        return _pack_ret(
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            {"n_tx": n, "n_cells": 0, "backend": backend_used, "converged": True, "nan_count": 0},
        )

    if kernels is _cpp_mod and n < np.iinfo(np.int32).max:
        g_compact = kernels.encoded(g_arr)
    else:
        _, g_compact = np.unique(g_arr, return_inverse=True)
        g_compact = g_compact.astype(np.int32)
    del g_arr
    n_genes = int(g_compact.max()) + 1
    g_freq = np.bincount(g_compact, weights=w_arr, minlength=n_genes)

    # Pre-scale raw coordinates unconditionally by an exact power of two so centering never overflows
    raw_max_xy = max(float(np.max(np.abs(x_arr))), float(np.max(np.abs(y_arr))))
    if raw_max_xy <= 0.0:
        return _pack_ret(
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            {"n_tx": n, "n_cells": 0, "backend": backend_used, "converged": True, "nan_count": 0, "degenerate_coords": True},
        )
    pre_scale_xy = _pow2_scale(raw_max_xy)
    x_pre = x_arr / pre_scale_xy
    y_pre = y_arr / pre_scale_xy
    del x_arr, y_arr

    # Translation-invariant centering
    x_c = x_pre - float(np.median(np.unique(x_pre)))
    y_c = y_pre - float(np.median(np.unique(y_pre)))
    del x_pre, y_pre
    max_abs_xy = max(float(np.max(np.abs(x_c))), float(np.max(np.abs(y_c))))
    if max_abs_xy <= 0.0:
        return _pack_ret(
            np.zeros(n, dtype=np.int64),
            np.ones(n, dtype=np.float64),
            np.ones(n, dtype=np.float64),
            {"n_tx": n, "n_cells": 0, "backend": backend_used, "converged": True, "nan_count": 0, "degenerate_coords": True},
        )
    post_scale_xy = _pow2_scale(max_abs_xy)
    x_s = x_c / post_scale_xy
    y_s = y_c / post_scale_xy
    del x_c, y_c
    x_s, y_s = _canonicalize_axes(x_s, y_s, w_arr)
    span_xy = math.hypot(float(np.ptp(x_s)), float(np.ptp(y_s)))

    has_z_input = z_arr is not None and bool(np.min(z_arr) < np.max(z_arr))
    if has_z_input:
        z_pre_scale = _pow2_scale(float(np.max(np.abs(z_arr))))
        z_pre = z_arr / z_pre_scale
        z_c = z_pre - float(np.median(np.unique(z_pre)))
        del z_pre
    else:
        z_pre_scale = 1.0
        z_c = np.zeros(n, dtype=np.float64)
    del z_arr
    has_prior = pr_arr is not None and bool(np.any(pr_arr > 0))

    # Canonical row ordering: injective relabel- & permutation-invariant gene spatial signature
    # prevents ties when multiple equal-frequency genes share identical binned (x, y) coordinates.
    inv_gf = 1.0 / np.maximum(g_freq, _EPS)
    g_mx = np.round(np.bincount(g_compact, weights=w_arr * x_s, minlength=n_genes) * inv_gf / span_xy, 10)
    g_my = np.round(np.bincount(g_compact, weights=w_arr * y_s, minlength=n_genes) * inv_gf / span_xy, 10)
    g_mr2 = np.round(
        np.bincount(g_compact, weights=w_arr * (x_s * x_s + y_s * y_s), minlength=n_genes) * inv_gf / (span_xy * span_xy),
        10,
    )
    # Exact duplicate rows may differ only in prior label; break those ties by geometry-canonical prior IDs.
    pr_key = _canonicalize_prior_ids(pr_arr, x_s, y_s, z_c, w_arr)[0] if has_prior else np.zeros(n, dtype=np.int32)
    g_freq_r = np.round(g_freq, 10)
    if kernels is _cpp_mod:
        row_order = kernels.canonical(x_s, y_s, z_c, g_compact, g_freq_r, g_mx, g_my, g_mr2, pr_key, w_arr, nt)
    else:
        row_order = np.lexsort((w_arr, pr_key, g_mr2[g_compact], g_my[g_compact], g_mx[g_compact], g_freq_r[g_compact], z_c, y_s, x_s))
    del pr_key
    xs = np.ascontiguousarray(x_s[row_order], dtype=np.float64)
    del x_s
    ys = np.ascontiguousarray(y_s[row_order], dtype=np.float64)
    del y_s
    if has_z_input:
        zs_raw = z_c[row_order]
        z_max_abs = float(np.max(np.abs(zs_raw)))
        _, e_max = math.frexp(z_max_abs)
        e_max = min(max(e_max, _F64_INFO.minexp), _F64_INFO.maxexp - 1)
        z_unit_scale = math.ldexp(1.0, e_max)
        z_std_unit = float(np.std(zs_raw / z_unit_scale))
        _, e_std = math.frexp(z_std_unit) if z_std_unit > 0.0 else (0.0, 0)
        e_post = min(max(e_max + e_std, _F64_INFO.minexp), _F64_INFO.maxexp - 1)
        z_post_scale = math.ldexp(1.0, e_post)
        zn = np.ascontiguousarray(zs_raw / z_post_scale, dtype=np.float64)
        del zs_raw
    else:
        z_post_scale = 1.0
        zn = None
    gs = np.ascontiguousarray(g_compact[row_order], dtype=np.int32)
    ws = np.ascontiguousarray(w_arr[row_order], dtype=np.float64)
    prs_raw = np.ascontiguousarray(pr_arr[row_order], dtype=np.int64) if has_prior else np.zeros(n, dtype=np.int64)
    del pr_arr, w_arr, z_c, g_compact
    # O(N) post-lexsort coalescing of identical (x, y, [z], gene, prior) records (summing weights):
    # zero extra sort, zero extra struct memory, exact split-row invariance (ARI = 1.0 even for unequal splits).
    _coal_inv_s = None
    _n_orig_s = n
    if n > 1:
        _same = (xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1]) & (gs[1:] == gs[:-1])
        if zn is not None:
            _same &= (zn[1:] == zn[:-1])
        if has_prior:
            _same &= (prs_raw[1:] == prs_raw[:-1])
        if np.any(_same):
            _first = np.empty(n, dtype=bool)
            _first[0] = True
            _first[1:] = ~_same
            _coal_inv_s = np.cumsum(_first, dtype=np.int64) - 1
            _n_u = int(_coal_inv_s[-1]) + 1
            xs = np.ascontiguousarray(xs[_first], dtype=np.float64)
            ys = np.ascontiguousarray(ys[_first], dtype=np.float64)
            if zn is not None:
                zn = np.ascontiguousarray(zn[_first], dtype=np.float64)
            gs = np.ascontiguousarray(gs[_first], dtype=np.int32)
            prs_raw = np.ascontiguousarray(prs_raw[_first], dtype=np.int64)
            ws = np.bincount(_coal_inv_s, weights=ws, minlength=_n_u).astype(np.float64)
            n = _n_u
            del _first
        del _same
    w_tot = float(kernels.deterministic_sum_1d(ws))

    # 2D unique-site detection for exact scale/density on binned assays (e.g. Visium HD)
    k_g = min(_K_GRAPH, n - 1)
    k_d = min(_K_DENS, k_g)
    pts2_raw = np.ascontiguousarray(np.column_stack([xs, ys]), dtype=np.float64)
    has_dup_xy = bool(np.any((xs[1:] == xs[:-1]) & (ys[1:] == ys[:-1])))
    if has_dup_xy:
        # Canonical order is already lexicographic in (xs, ys).
        start = np.r_[True, (xs[1:] != xs[:-1]) | (ys[1:] != ys[:-1])]
        site_inv = np.cumsum(start, dtype=np.int64) - 1
        u_pts = pts2_raw[start]
        del start
        n_sites = u_pts.shape[0]
        if n_sites < n and n_sites >= 3:
            w_site = np.ascontiguousarray(np.bincount(site_inv, weights=ws, minlength=n_sites), dtype=np.float64)
            ks_g = min(_K_GRAPH, n_sites - 1)
            ks_d = min(_K_DENS, ks_g)
            ks_b = min(2 * ks_g, n_sites - 1)
            k_s_stat = min(max(2, ks_d // 2), ks_g)
            k_b_stat = ks_b
            gu = _NativeGraph(u_pts, ks_g + 1, k_b_stat + 1, nt, kernels)
            r0 = float(np.median(gu.radius(ks_d)))
            if r0 <= 0.0:
                r0 = span_xy / math.sqrt(float(n_sites))
            ys_u, yb_u = gu.shells(ks_g + 1, k_s_stat, k_b_stat, r0)
            lam_u, log_lam_su = gu.density(w_site, ks_d, 1.0)
            lam2 = np.ascontiguousarray(lam_u[site_inv], dtype=np.float64)
            log_lam2_s = np.ascontiguousarray(log_lam_su[site_inv], dtype=np.float64)
            rk_stat = gu.radius(ks_d)
            rk_stat_n = rk_stat[site_inv]
            log_r2_s_n = np.ascontiguousarray(ys_u[site_inv], dtype=np.float64)
            log_r2_b_n = np.ascontiguousarray(yb_u[site_inv], dtype=np.float64)
            k_d_stat = ks_d
            n_stat = n_sites
            gu.close()
            del gu, ys_u, yb_u, lam_u, log_lam_su, u_pts, site_inv, w_site
        else:
            has_dup_xy = False

    if not has_dup_xy:
        k_s_stat = min(max(2, k_d // 2), k_g)
        k_b_stat = min(2 * k_g, n - 1)
        g2 = _NativeGraph(pts2_raw, k_g + 1, k_b_stat + 1, nt, kernels)
        rk_raw = g2.radius(k_d)
        r0 = float(np.median(rk_raw))
        if r0 <= 0.0:
            pos_rk = rk_raw[rk_raw > 0.0]
            r0 = float(np.median(pos_rk)) if pos_rk.size > 0 else span_xy / math.sqrt(float(n))
        log_r2_s_n, log_r2_b_n = g2.shells(k_g + 1, k_s_stat, k_b_stat, r0)
        del rk_raw
        lam2, log_lam2_s = g2.density(ws, k_d, 1.0)
        rk_stat = g2.radius(k_d)
        rk_stat_n = rk_stat
        k_d_stat = k_d
        n_stat = n
    else:
        g2 = _NativeGraph(pts2_raw, k_g + 1, None, nt, kernels)
        g2.unit(r0, divide=True)

    xn = xs / r0
    yn = ys / r0
    r0_diag = _clamp_overflow((r0 * post_scale_xy) * pre_scale_xy)

    area_i = ws / np.maximum(lam2, _EPS)
    area_cap = float(np.percentile(area_i, _AREA_PCT))
    area_capped = np.ascontiguousarray(np.minimum(area_i, area_cap), dtype=np.float64)
    eff_area = max(float(kernels.deterministic_sum_1d(area_capped)), _EPS)
    lam_ref = w_tot / eff_area

    # 3. Local inhomogeneous-Poisson null calibration (quadratic multi-scale Fano ratio + pair-excluded MMD^2)
    log_r2 = 2.0 * np.log(np.maximum(rk_stat, 1e-6))
    log_r2_n = np.ascontiguousarray(2.0 * np.log(np.maximum(rk_stat_n, 1e-6)), dtype=np.float64)
    psi1 = _V_MAD_GAMMA10 if k_d_stat == 10 else float(polygamma(1, k_d_stat))
    psi_s = float(polygamma(1, _satterthwaite_upper_shape(k_s_stat)))
    psi_b = float(polygamma(1, _satterthwaite_upper_shape(k_b_stat)))
    mad_lr = _MAD_TO_STD * float(np.median(np.abs(log_r2 - float(np.median(log_r2)))))
    v_obs_rob = mad_lr * mad_lr
    n_eff_s = max(float(n_stat) / float(k_d_stat), 2.0)
    z_crit = math.sqrt(2.0 * math.log(max(n_eff_s, float(n_genes), 20.0)))
    z_crit_loc = math.sqrt(2.0 * math.log(max(float(n), float(n_genes), 20.0)))

    p_global = g_freq / max(w_tot, _EPS)
    if n_genes > 1:
        wg = np.ascontiguousarray(1.0 / (p_global + 1.0 / float(n_genes)), dtype=np.float64)
        s_edge, w_edge, w2_edge = g2.moments(gs, ws, wg, k_d)
        mu_p = float(np.sum((p_global ** 2) * wg))
        e_edge = w_edge * mu_p
        var_p = float(np.sum((p_global ** 2) * (wg ** 2)) - mu_p * mu_p)
        v_edge = 2.0 * w2_edge * max(var_p, 1e-18)
        z_gene = (s_edge - e_edge) / math.sqrt(max(v_edge, 1e-18))
        denom_rho = w_edge * float(np.sum(p_global * (1.0 - p_global) * wg))
        rho_raw = max(0.0, (s_edge - e_edge) / max(denom_rho, 1e-18))
    else:
        wg = np.ones(1, dtype=np.float64)
        var_p = 0.0
        z_gene = 0.0
        rho_raw = 0.0

    # Canonicalize prior IDs before computing local-maxima prior coverage
    if has_prior:
        prior_c, n_pr, orig_prior_by_canon = _canonicalize_prior_ids(prs_raw, xn, yn, zn, ws)
    else:
        prior_c, n_pr, orig_prior_by_canon = np.zeros(n, dtype=np.int32), 0, np.empty(0, dtype=np.int64)

    del prs_raw, g_freq
    is_max2, _ = g2.cover(log_lam2_s, prior_c)
    m_idx = np.nonzero(is_max2)[0].astype(np.int64)
    del is_max2, _
    if m_idx.size == 0:
        m_idx = np.arange(0, n, max(1, n // 64), dtype=np.int64)

    # SO(2)-invariant centroid and principal axis of normalized (xn, yn)
    xm_g = float(kernels.deterministic_sum_1d(xn)) / float(n)
    ym_g = float(kernels.deterministic_sum_1d(yn)) / float(n)
    dx_g = xn - xm_g
    dy_g = yn - ym_g
    cxx = float(kernels.deterministic_sum_1d(dx_g * dx_g))
    cyy = float(kernels.deterministic_sum_1d(dy_g * dy_g))
    cxy = float(kernels.deterministic_sum_1d(dx_g * dy_g))
    tr_c = 0.5 * (cxx + cyy)
    df_c = 0.5 * (cxx - cyy)
    rd_c = math.hypot(df_c, cxy)
    if rd_c > 1e-12 * (tr_c + 1e-30):
        ux, uy = ((df_c + rd_c), cxy) if df_c >= 0.0 else (-cxy, (df_c - rd_c))
        inv_u = 1.0 / math.hypot(ux, uy)
        ux *= inv_u
        uy *= inv_u
    else:
        ux, uy = 1.0, 0.0

    pts2_n = np.ascontiguousarray(np.column_stack([xn, yn]), dtype=np.float64)
    # Cap candidate maxima evaluated by k_meso via SO(2)-invariant radial-rank striding (O(1) on huge tiles)
    r2_all = np.round(dx_g * dx_g + dy_g * dy_g, 10)
    if m_idx.size > _M_MAX_CAP:
        ro_m = np.argsort(r2_all[m_idx], kind="mergesort")
        m_idx = np.sort(m_idx[ro_m[np.linspace(0, m_idx.size - 1, _M_MAX_CAP, dtype=np.int64)]])

    # Compute 2D prior geometry early so f_cov, paired annulus contrast, and k_meso scale with physical cell size
    if n_pr > 0:
        pr_pos2 = np.nonzero(prior_c > 0)[0]
        inv_p2 = prior_c[pr_pos2] - 1
        w_pr_2d = np.bincount(inv_p2, weights=ws[pr_pos2], minlength=n_pr)
        w_pr_tot2 = float(kernels.deterministic_sum_1d(w_pr_2d))
        mx2 = np.bincount(inv_p2, weights=ws[pr_pos2] * xn[pr_pos2], minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
        my2 = np.bincount(inv_p2, weights=ws[pr_pos2] * yn[pr_pos2], minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
        r_nuc_2d = max(float(np.median(np.hypot(xn[pr_pos2] - mx2[inv_p2], yn[pr_pos2] - my2[inv_p2]))), 0.5)
        r2_pt2 = (xn[pr_pos2] - mx2[inv_p2]) ** 2 + (yn[pr_pos2] - my2[inv_p2]) ** 2
        r2_c = np.bincount(inv_p2, weights=ws[pr_pos2] * r2_pt2, minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
        r_outer_pr = np.sqrt(2.0 * np.maximum(r2_c, 0.25))
        scale_est = max(0.85 * w_tot, w_pr_tot2) / max(w_pr_tot2, _EPS)
        m_cell_est = float(np.median(w_pr_2d)) * scale_est
    else:
        pr_pos2 = np.empty(0, dtype=np.int64)
        w_pr_2d = np.empty(0, dtype=np.float64)
        r_nuc_2d = 0.0
        r_outer_pr = np.empty(0, dtype=np.float64)
        h_pre = _estimate_correlation_radius(pts2_n, gs, p_global, log_lam2_s, 0.0, nt)
        m_cell_est = max(100.0, math.pi * h_pre * h_pre * lam_ref)

    # Self-scaling cell-density-adaptive mesoscale window (~3 cells, lower-bounded by _K_MESO)
    k_meso_phys = min(max(_K_MESO, int(round(3.0 * m_cell_est))), max(_K_MESO, n - 1))
    stride_m = max(1, int(math.ceil(float(k_meso_phys) / float(_K_MESO))))
    if stride_m > 1 and n > 2 * _K_MESO:
        rad_order = np.argsort(r2_all, kind="mergesort")
        th_idx = np.sort(rad_order[::stride_m]).astype(np.int64)
        if th_idx.size <= _K_MESO:
            th_idx = None
    else:
        th_idx = None

    if th_idx is not None:
        tree_meso = cKDTree(pts2_n[th_idx])
        k_q = min(_K_MESO, th_idx.size - 1)
        thin_scale = float(n) / float(th_idx.size)
        k_meso_eff = min(float(k_q) * thin_scale, float(n - 1))
    else:
        tree_meso = cKDTree(pts2_n)
        k_q = min(_K_MESO, n - 1)
        thin_scale = 1.0
        k_meso_eff = float(k_q)

    n_m = m_idx.shape[0]
    z_sp_m = np.empty(n_m, dtype=np.float64)
    z_gn_m = np.empty(n_m, dtype=np.float64)
    lam_meso_m = np.empty(n_m, dtype=np.float64)
    do_gene_loc = n_genes > 1
    chunk_m = 4096
    for s0 in range(0, n_m, chunk_m):
        s1 = min(n_m, s0 + chunk_m)
        mi_c = np.ascontiguousarray(m_idx[s0:s1], dtype=np.int64)
        dm_c, nnm_c = tree_meso.query(pts2_n[mi_c], k=k_q + 1, workers=nt)
        if th_idx is not None:
            nnm_orig = th_idx[nnm_c]
            nnm_orig[:, 0] = mi_c
            dm_c = np.ascontiguousarray(dm_c, dtype=np.float64)
            nnm_c = np.ascontiguousarray(nnm_orig, dtype=np.int64)
        else:
            dm_c = np.ascontiguousarray(dm_c, dtype=np.float64)
            nnm_c = np.ascontiguousarray(nnm_c, dtype=np.int64)
        zsp_c, zgn_c, lm_c, _ = kernels.local_null_statistics(
            xn, yn, ws, log_r2_s_n, log_r2_n, log_r2_b_n, gs, wg, mi_c, dm_c, nnm_c,
            k_s_stat, k_b_stat, psi_s, psi_b, thin_scale, var_p, ux, uy, do_gene_loc, nt,
        )
        z_sp_m[s0:s1] = zsp_c
        z_gn_m[s0:s1] = zgn_c
        lam_meso_m[s0:s1] = lm_c * thin_scale

    # Null standardization: z_sp_m uses the analytical Cochran-DOF Fisher-z scaling without empirical offset/divisor;
    # 2nd-order-stat MMD^2 z_gn has mean <= 0 across all G (up to zero-inflated G=5000) and sd ~ 0.58.
    # Regional-median Stouffer pooling is outlier- and step-proof via the CLT-Gaussian sample median.
    z_sp_s = z_sp_m
    z_gn_s = z_gn_m / _SD_NORM_ORD2_4

    m_tree = cKDTree(pts2_n[m_idx])
    tx_per_m = max(float(n) / max(float(n_m), 1.0), 1.0)
    k_cap = max(12, min(400, int(round(0.15 * n_m))))
    k_reg_sp = int(np.clip(round(_K_REG_TX / tx_per_m), min(12, n_m), min(k_cap, n_m)))
    k_reg_gn = int(np.clip(round(1.5 * _K_REG_TX / tx_per_m), min(12, n_m), min(k_cap, n_m))) if do_gene_loc else 0
    k_reg_q = max(k_reg_sp, k_reg_gn)
    if k_reg_sp >= 12 and n_m >= 12:
        _, nm_reg = m_tree.query(pts2_n[m_idx], k=k_reg_q, workers=nt)
        n_ind_sp = max((float(k_reg_sp) * tx_per_m) / max(k_meso_eff, 1.0), 1.0)
        z_med_sp = np.median(z_sp_s[nm_reg[:, :k_reg_sp]], axis=1) * math.sqrt(2.0 * n_ind_sp / math.pi)
        if do_gene_loc and k_reg_gn >= 12:
            n_ind_gn = max((float(k_reg_gn) * tx_per_m) / max(k_meso_eff, 1.0), 1.0)
            z_med_gn = np.median(z_gn_s[nm_reg[:, :k_reg_gn]], axis=1) * math.sqrt(2.0 * n_ind_gn / math.pi)
        else:
            z_med_gn = z_gn_m
    else:
        z_med_sp = np.zeros_like(z_sp_m)
        z_med_gn = np.zeros_like(z_gn_m)

    s_sp_pt = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_sp_m) ** 2 - z_crit_loc ** 2), -50.0, 50.0)))
    s_gn_pt = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_gn_m) ** 2 - z_crit_loc ** 2), -50.0, 50.0)))
    if k_reg_sp >= 12 and n_m >= 12:
        s_sp_rg = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_med_sp) ** 2 - z_crit_loc ** 2), -50.0, 50.0)))
        s_gn_rg = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_med_gn) ** 2 - z_crit_loc ** 2), -50.0, 50.0))) if (do_gene_loc and k_reg_gn >= 12) else np.zeros_like(s_gn_pt)
    else:
        s_sp_rg = np.zeros_like(s_sp_pt)
        s_gn_rg = np.zeros_like(s_gn_pt)
    s_sp_m = 1.0 - (1.0 - s_sp_pt) * (1.0 - s_sp_rg)
    s_gn_m = 1.0 - (1.0 - s_gn_pt) * (1.0 - s_gn_rg)
    s_loc_m = 1.0 - (1.0 - s_sp_m) * (1.0 - s_gn_m)

    # Smoothly broadcast local null field to all N molecules via noisy-OR over k_b nearest maxima (SO(2) invariant)
    k_b = min(12, n_m)
    z_crit_m = math.sqrt(2.0 * math.log(max(float(n_m), float(n_genes), 20.0)))
    s_gn_pt_m = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_gn_m) ** 2 - z_crit_m ** 2), -50.0, 50.0)))
    s_loc_i, s_gn_pk_i, lam_meso_i = _local_fields(m_tree, pts2_n, k_b, s_loc_m, s_gn_pt_m, lam_meso_m, nt)
    bf_gate_loc_i = np.minimum(0.0, np.log(np.maximum(s_loc_i, _EPS) / np.maximum(1.0 - s_loc_i, _EPS)))
    del tree_meso, m_tree

    # Global summary diagnostics derived strictly from local statistics (no separate global switch)
    z_space = float(np.max(np.maximum(z_sp_m, z_med_sp))) if n_m > 0 else 0.0
    s_space = float(np.max(s_sp_m)) if n_m > 0 else 0.0
    s_gene_loc_max = float(np.max(s_gn_m)) if n_m > 0 else 0.0
    s_gene_glob = _sigmoid_clamped(0.5 * (max(0.0, z_gene) ** 2 - z_crit ** 2))
    s_gene = s_gene_loc_max
    rho_knn = s_gene * rho_raw
    alpha_knn = (1.0 - rho_knn) / max(rho_knn, 1e-6)
    v_excess = max(0.0, v_obs_rob - psi1)
    r_dens = s_space * v_excess / max(v_excess + psi1, _EPS)
    s_signal = float(np.max(s_loc_m)) if n_m > 0 else 0.0
    _w_sig = np.ascontiguousarray(ws * s_loc_i, dtype=np.float64)
    _sw_sig = float(kernels.deterministic_sum_1d(_w_sig))
    can_index = kernels is _cpp_mod and n < np.iinfo(np.int32).max
    planar = None
    if _sw_sig > 1e-12:
        _r_fac = _wquant_1d(rk_stat_n, _w_sig, 0.5, 1.0, kernels)
        if _r_fac > 1e-9 and abs(_r_fac - 1.0) > 1e-9:
            _inv_f = 1.0 / _r_fac
            r0 *= _r_fac
            r0_diag = _clamp_overflow((r0 * post_scale_xy) * pre_scale_xy)
            xn *= _inv_f
            yn *= _inv_f
            pts2_n *= _inv_f
            g2.unit(_inv_f)
            rk_stat_n = np.ascontiguousarray(rk_stat_n * _inv_f, dtype=np.float64)
            lam_meso_i = np.ascontiguousarray(lam_meso_i * (_r_fac * _r_fac), dtype=np.float64)
            if n_pr > 0:
                mx2 *= _inv_f
                my2 *= _inv_f
                r_nuc_2d = max(float(np.median(np.hypot(xn[pr_pos2] - mx2[inv_p2], yn[pr_pos2] - my2[inv_p2]))), 0.5)
                r2_pt2 = (xn[pr_pos2] - mx2[inv_p2]) ** 2 + (yn[pr_pos2] - my2[inv_p2]) ** 2
                r2_c = np.bincount(inv_p2, weights=ws[pr_pos2] * r2_pt2, minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
                r_outer_pr = np.sqrt(2.0 * np.maximum(r2_c, 0.25))
            if has_dup_xy:
                lam2 = np.ascontiguousarray(lam2 * (_r_fac * _r_fac), dtype=np.float64)
                log_lam2_s = np.ascontiguousarray(log_lam2_s + 2.0 * math.log(_r_fac), dtype=np.float64)
            else:
                lam2, log_lam2_s = g2.density(ws, k_d, 1.0)
        _area_all = ws / np.maximum(lam2, _EPS)
        _ac_sig = _wquant_1d(_area_all, _w_sig, _AREA_PCT / 100.0, float(np.percentile(_area_all, _AREA_PCT)), kernels)
        area_capped = np.ascontiguousarray(np.minimum(_area_all, _ac_sig), dtype=np.float64)
        del _area_all
        lam_ref = _sw_sig / max(float(kernels.deterministic_sum_1d(np.ascontiguousarray(s_loc_i * area_capped, dtype=np.float64))), _EPS)
        _lr2 = 2.0 * np.log(np.maximum(rk_stat_n, 1e-6))
        _ml = _wquant_1d(_lr2, _w_sig, 0.5, 0.0, kernels)
        _md = _wquant_1d(np.abs(_lr2 - _ml), _w_sig, 0.5, 0.0, kernels)
        del _lr2
        v_obs_rob = (_MAD_TO_STD * _md) ** 2
        v_excess = max(0.0, v_obs_rob - psi1)
        r_dens = s_space * v_excess / max(v_excess + psi1, _EPS)
        p_global = np.bincount(gs, weights=_w_sig, minlength=n_genes).astype(np.float64) / max(_sw_sig, _EPS)
        if n_genes > 1 and s_gene > 1e-6:
            _wg_s = np.ascontiguousarray(1.0 / (p_global + 1.0 / float(n_genes)), dtype=np.float64)
            if has_dup_xy:
                if can_index:
                    planar = _Planar(pts2_n, k_d, nt)
                    _se_r, _we_r = planar.sums(gs, _w_sig, _wg_s)
                else:
                    _se_r, _we_r = _site_sums(pts2_n, gs, _w_sig, _wg_s, k_d, nt)
            else:
                _se_r, _we_r, _ = g2.moments(gs, _w_sig, _wg_s, k_d)
            if _we_r > 0.0:
                _mup_r = float(np.sum((p_global ** 2) * _wg_s))
                _dr_r = _we_r * float(np.sum(p_global * (1.0 - p_global) * _wg_s))
                rho_raw = max(0.0, (_se_r - _we_r * _mup_r) / max(_dr_r, 1e-18))
                rho_knn = s_gene * rho_raw
                alpha_knn = (1.0 - rho_knn) / max(rho_knn, 1e-6)

    # Prior concordance kappa_prior: strictly local per-nucleus signal + local k=_K_ANC Kish-weighted DM gene concordance
    # (local 64-nucleus density+DM test gated smoothly by tissue-wide off-diagonal cross-gene Huber-White Z).
    if n_pr > 0:
        pr_tree2 = cKDTree(pts2_n[pr_pos2])
        s_pr_loc_c = np.bincount(inv_p2, weights=ws[pr_pos2] * s_loc_i[pr_pos2], minlength=n_pr) / np.maximum(w_pr_2d, _EPS)
        z_crit_pr = z_crit
        need_dm = np.nonzero(s_pr_loc_c < 0.999999)[0]
        if need_dm.size > 0 and n_pr >= 2 and n_genes > 1:
            z_dm_c = _compute_local_prior_dm_z(prior_c, gs, ws, mx2, my2, need_dm, n_pr, n_genes, min(_K_ANC, n_pr), nt)
            s_pr_gene_c = 1.0 / (1.0 + np.exp(-np.clip(0.5 * (np.maximum(0.0, z_dm_c) ** 2 - z_crit_pr ** 2), -50.0, 50.0)))
        else:
            s_pr_gene_c = np.zeros(n_pr, dtype=np.float64)
        # Gate local gene-DM evidence smoothly by tissue-wide cross-gene Huber-White signal
        # (suppresses exact/jittered same-gene optical duplicates while preserving small-tissue power).
        _X_pr_hw = sp.csr_matrix((ws[pr_pos2], (inv_p2, gs[pr_pos2])), shape=(n_pr, n_genes), dtype=np.float64)
        _X_pr_hw.sum_duplicates()
        z_pr_dm = _hw_offdiag_z_from_X(_X_pr_hw)
        _z_crit_hw = math.sqrt(2.0 * math.log(max(2.0, float(n_pr) / float(_K_ANC))))
        _s_hw_glob = _sigmoid_clamped(0.5 * (max(0.0, z_pr_dm) ** 2 - _z_crit_hw ** 2))
        s_pr_ev_c = 1.0 - (1.0 - s_pr_loc_c) * (1.0 - _s_hw_glob * s_pr_gene_c)
        s_pr_gene = _s_hw_glob
        s_pr_ev = float(np.sum(w_pr_2d * s_pr_ev_c) / max(w_pr_tot2, _EPS))
        hi_mask = log_lam2_s[m_idx] >= float(np.median(log_lam2_s[m_idx]))
        hi_idx = np.nonzero(hi_mask)[0] if np.any(hi_mask) else np.arange(n_m)
        d_m_pr, _ = pr_tree2.query(pts2_n[m_idx[hi_idx]], k=1, workers=nt)
        cov_hi = (d_m_pr <= max(2.0 * r_nuc_2d, 1.0)).astype(np.float64)
        sw_hi = s_loc_m[hi_idx]
        sw_sum = float(np.sum(sw_hi))
        f_cov = float(np.sum(cov_hi * sw_hi) / sw_sum) if sw_sum > _EPS else float(np.mean(cov_hi))
        if s_pr_gene > s_gene and s_pr_ev > 1e-6:
            s_gene = max(s_gene, s_pr_ev * s_pr_gene * s_gene_glob)
            rho_knn = s_gene * rho_raw
            alpha_knn = (1.0 - rho_knn) / max(rho_knn, 1e-6)
        kappa_prior = float(np.clip(s_pr_ev * f_cov * ((1.0 - s_gene) + s_gene * s_pr_gene), 0.0, 0.99))
    else:
        s_pr_loc_c = np.empty(0, dtype=np.float64)
        s_pr_ev_c = np.empty(0, dtype=np.float64)
        f_cov = 0.0
        z_pr_dm = 0.0
        s_pr_ev = 0.0
        kappa_prior = 0.0

    if planar is None and can_index and (n_pr or has_dup_xy):
        planar = _Planar(pts2_n, k_d, nt)
    # Continuous anisotropic z scaling on dimensionless unit-std zn (invariant to axial units)
    w_z_n = 0.0
    w_z = 0.0
    if has_z_input and zn is not None:
        w_z_pr_n = 0.0
        if n_pr >= 2 and kappa_prior > 1e-6:
            pos = prior_c > 0
            inv_p = prior_c[pos] - 1
            wp = ws[pos]
            w_sum_p = np.bincount(inv_p, weights=wp, minlength=n_pr)
            w_p_tot = float(np.sum(w_sum_p))
            cx_p = np.bincount(inv_p, weights=wp * xn[pos], minlength=n_pr) / np.maximum(w_sum_p, _EPS)
            cy_p = np.bincount(inv_p, weights=wp * yn[pos], minlength=n_pr) / np.maximum(w_sum_p, _EPS)
            cz_p = np.bincount(inv_p, weights=wp * zn[pos], minlength=n_pr) / np.maximum(w_sum_p, _EPS)
            var_xy_in = 0.5 * float(np.sum(wp * ((xn[pos] - cx_p[inv_p]) ** 2 + (yn[pos] - cy_p[inv_p]) ** 2))) / max(w_p_tot, _EPS)
            var_z_in = float(np.sum(wp * (zn[pos] - cz_p[inv_p]) ** 2)) / max(w_p_tot, _EPS)
            vx_p = 0.5 * np.bincount(inv_p, weights=wp * ((xn[pos] - cx_p[inv_p]) ** 2 + (yn[pos] - cy_p[inv_p]) ** 2), minlength=n_pr) / np.maximum(w_sum_p, _EPS)
            k_ov = min(_K_DENS, n_pr - 1)
            dxy_p, cnn = cKDTree(np.column_stack([cx_p, cy_p])).query(np.column_stack([cx_p, cy_p]), k=k_ov + 1, workers=nt)
            if k_ov == 1:
                dxy_p = dxy_p.reshape(n_pr, -1); cnn = cnn.reshape(n_pr, -1)
            is_self = cnn == np.arange(n_pr, dtype=cnn.dtype)[:, None]
            w_ov = np.where(is_self, 0.0, np.exp(-0.5 * (dxy_p * dxy_p) / np.maximum(vx_p[:, None] + vx_p[cnn], _EPS)))
            dz_nbr = cz_p[:, None] - cz_p[cnn]
            ev_w = s_pr_ev_c if s_pr_ev_c.size == n_pr else np.ones(n_pr, dtype=np.float64)
            k_pair = ev_w[:, None] * ev_w[cnn] * w_ov
            kp_sum = float(np.sum(k_pair))
            f_ov_z = min(kp_sum / max(float(np.sum(ev_w * ev_w)), _EPS), 1.0)
            var_z_b = (0.5 * float(np.sum(k_pair * dz_nbr * dz_nbr)) / kp_sum) if kp_sum > _EPS else 0.0
            icc_z = f_ov_z * (var_z_b / max(var_z_b + var_z_in, _EPS))
            if var_z_in > _EPS and var_xy_in > _EPS:
                w_z_pr_n = icc_z * math.sqrt(var_xy_in / var_z_in)

        w_z_sf_n = 0.0
        if n_genes > 1 and s_gene > 1e-6:
            stride = max(1, n // 5000)
            if stride == 1:
                sub_i = np.arange(n, dtype=np.int64)
            else:
                sub_i = np.argsort(r2_all, kind="mergesort")[::stride].astype(np.int64)
            dz_med = float(np.median(np.abs(zn[sub_i, None] - zn[g2.rows(sub_i, 1, k_d)])))
            if dz_med > _EPS:
                wg = np.ascontiguousarray(1.0 / (p_global + 1.0 / float(n_genes)), dtype=np.float64)
                sc, wc_v, w2c, sf, wf_v, w2f = g2.moments(gs, ws, wg, k_d, zn, dz_med)
                wc_s, wf_s = max(wc_v, _EPS), max(wf_v, _EPS)
                rc, rf = sc / wc_s, sf / wf_s
                mu_p = float(np.sum((p_global ** 2) * wg))
                var_p = max(float(np.sum((p_global ** 2) * (wg ** 2)) - mu_p * mu_p), 1e-18)
                se_d = math.sqrt(2.0 * var_p * (w2c / (wc_s * wc_s) + w2f / (wf_s * wf_s)))
                z_zg = (rc - rf) / max(se_d, _EPS)
                s_zg = _sigmoid_clamped(0.5 * (max(0.0, z_zg) ** 2 - z_crit ** 2))
                if rc > rf:
                    icc_z_sf = float(np.clip((rc - rf) / max(rc - mu_p, _EPS), 0.0, 1.0))
                    sig_z_sf = max(dz_med * _MAD_TO_STD / math.sqrt(2.0), _EPS)
                    w_z_sf_n = s_zg * icc_z_sf * ((1.0 / math.sqrt(2.0)) / sig_z_sf)

        w_z_n = kappa_prior * w_z_pr_n + (1.0 - kappa_prior) * w_z_sf_n
        w_z = _clamp_overflow((w_z_n / z_post_scale) / z_pre_scale)

    d2_kd_pre = g2.radius(k_d) if n_pr > 0 else None
    if has_z_input and zn is not None and w_z_n > 1e-6:
        coords = np.ascontiguousarray(np.column_stack([xn, yn, zn * w_z_n]), dtype=np.float64)
        del xn, yn, zn, pts2_n, log_lam2_s
        g2.close()
        graph = _NativeGraph(coords, k_g + 1, None, nt, kernels)
        kd_radius = graph.radius(k_d)
        h_kde = max(_wquant_1d(kd_radius, _w_sig, 0.5, float(np.median(kd_radius)), kernels), 1e-6)
        _, log_lam_s = graph.density(ws, k_d, h_kde)
        del kd_radius
    else:
        coords = np.ascontiguousarray(np.column_stack([xn, yn]), dtype=np.float64)
        del xn, yn, zn, pts2_n
        graph, h_kde, log_lam_s = g2, 1.0, log_lam2_s
    del g2, dx_g, dy_g, r2_all

    dim = coords.shape[1]
    pi_0 = 0.5
    lam_bg_0 = max(lam_ref * math.exp(-math.sqrt(max(v_obs_rob, 0.0))), _EPS)
    lam_bg_loc = lam_bg_0
    lam_bg = max(pi_0 * lam_ref, _EPS)
    log_lam_med = _wquant_1d(np.log(np.maximum(lam2, _EPS)), _w_sig, 0.5, float(np.median(np.log(np.maximum(lam2, _EPS)))), kernels)

    if n_pr > 0:
        pos = prior_c > 0
        inv_p = prior_c[pos] - 1
        wp = ws[pos]
        w_pr_c = np.bincount(inv_p, weights=wp, minlength=n_pr)
        mu_pr = np.zeros((n_pr, dim), dtype=np.float64)
        for dd in range(dim):
            mu_pr[:, dd] = np.bincount(inv_p, weights=wp * coords[pos, dd], minlength=n_pr) / np.maximum(w_pr_c, _EPS)
        r_nuc_med = max(float(np.median(np.linalg.norm(coords[pos] - mu_pr[inv_p], axis=1))), 0.5 * h_kde)
        if n_pr >= 2:
            cd_pr, _ = cKDTree(mu_pr).query(mu_pr, k=2, workers=nt)
            d_nuc_nn1 = float(np.median(cd_pr[:, 1]))
        else:
            d_nuc_nn1 = 2.0 * r_nuc_med
        d_nuc_scale = max(d_nuc_nn1, 2.0 * r_nuc_med)
    else:
        w_pr_c = np.empty(0, dtype=np.float64)
        mu_pr = np.empty((0, dim), dtype=np.float64)
        r_nuc_med = 0.0
        d_nuc_scale = 0.0

    # Smooth continuous scale blending (no kappa_prior cliff)
    h_mode_sf = _estimate_correlation_radius(coords, gs, p_global, log_lam_s, s_gene, nt, k_probe_req=int(round(2.0 * m_cell_est)), sig_w=s_loc_i)
    if n_pr > 0:
        h_mode_pr = max(1.5 * r_nuc_med, 1.5 * h_kde)
        h_mode = kappa_prior * h_mode_pr + (1.0 - kappa_prior) * h_mode_sf
        sig_pr = max(1.25 * r_nuc_med, h_kde)
        sig_sf = max(0.85 * h_mode, h_kde)
        sigma_iso = kappa_prior * sig_pr + (1.0 - kappa_prior) * sig_sf
        sigma_surf_0 = kappa_prior * max(0.75 * r_nuc_med, 0.75 * h_kde) + (1.0 - kappa_prior) * sigma_iso
    else:
        h_mode = h_mode_sf
        sigma_iso = max(0.85 * h_mode, h_kde)
        sigma_surf_0 = sigma_iso
    sigma_surf = sigma_surf_0

    # Single continuous local peak threshold: smoothly blends from lam_bg (stain-free) to
    # expression-coherence-gated local contrast as kappa_prior -> 1. Peaks with enclosed 4-quadrant
    # MMD^2 evidence (s_gn_pk_i -> 1) only need lam2 > lam_bg (recovering packed 84%-coverage and
    # sparse 0.3x-0.5x nucleus-less cells); transcriptionally flat regions require the Gamma(k_d)
    # excess over mesoscale intensity lam_meso_i * exp(z_crit_loc * sqrt(psi_1(k_d))).
    if n_pr > 0 and kappa_prior > 1e-6:
        lam_meso_ex = lam_meso_i * math.exp(z_crit_loc * math.sqrt(psi1))
        lam_pk_pr = (1.0 - s_gn_pk_i) * np.maximum(lam_bg, lam_meso_ex) + s_gn_pk_i * lam_bg
        lam_pk_base = (1.0 - kappa_prior) * lam_bg + kappa_prior * lam_pk_pr
    else:
        lam_pk_base = lam_bg
    lam_pk_thresh = np.ascontiguousarray(lam_pk_base * np.exp(-bf_gate_loc_i), dtype=np.float64)
    pk_seeds = _discover_density_peaks(
        kernels, coords, log_lam_s, lam2, graph, prior_c, h_mode, r_nuc_med, lam_pk_thresh, kappa_prior, nt,
        g=gs, ws=ws, p_global=p_global, s_gene=s_gene,
    )
    n_pk = pk_seeds.shape[0]
    n_cells = n_pr + n_pk

    if n_cells == 0:
        return _pack_ret(
            np.zeros(_n_orig_s, dtype=np.int64),
            np.ones(_n_orig_s, dtype=np.float64),
            np.ones(_n_orig_s, dtype=np.float64),
            {
                "n_tx": int(_n_orig_s), "n_genes": n_genes, "n_cells": 0, "n_prior_cells": 0, "n_peak_seeds": 0,
                "n_types": 1, "dim": dim, "backend": backend_used, "r0": float(r0_diag),
                "k_meso_phys": int(k_meso_phys), "w_z": float(w_z),
                "z_space": float(z_space), "z_gene": float(z_gene), "s_space": float(s_space),
                "s_gene": float(s_gene), "s_signal": float(s_signal), "kappa_prior": 0.0,
                "n_outer": 0, "max_outer": _MAX_OUTER, "converged": True, "final_flip_frac": 0.0,
                "nan_count": 0,
            },
        )

    mu_init = np.empty((n_cells, dim), dtype=np.float64)
    if n_pr > 0:
        mu_init[:n_pr] = mu_pr
    if n_pk > 0:
        mu_init[n_pr:] = coords[pk_seeds]

    k_cand = min(_K_CAND, n_cells)
    cen_tree = cKDTree(mu_init)
    if n_pr > 0:
        anc_mask = prior_c > 0
        anc_pts = coords[anc_mask]
        anc_labels = prior_c[anc_mask]
        k_anc = min(_K_ANC, anc_pts.shape[0])
        anc_tree = cKDTree(anc_pts)
        anc_d0 = np.empty(n, dtype=np.float64)
        anc_c0 = np.empty(n, dtype=np.int32)
        has_anc = True
    else:
        anc_labels = None
        k_anc = 0
        anc_tree = None
        anc_d0 = None
        anc_c0 = None
        has_anc = False

    cand = np.empty((n, k_cand), dtype=np.int32)
    d_surf = np.empty((n, k_cand), dtype=np.float64)
    has_surf = np.empty((n, k_cand), dtype=np.bool_)
    chunk_c = max(1, int(_KNN_CHUNK))
    empty_ad = np.empty((1, 1), dtype=np.float64)
    empty_ac = np.empty((1, 1), dtype=np.int32)

    def _assemble_chunk(s0: int, s1: int, q_workers: int) -> None:
        cd_c, ci_c = cen_tree.query(coords[s0:s1], k=k_cand, workers=q_workers)
        if k_cand == 1:
            cd_c, ci_c = cd_c[:, None], ci_c[:, None]
        cd_c = np.ascontiguousarray(cd_c, dtype=np.float64)
        cc_c = np.ascontiguousarray(ci_c + 1, dtype=np.int32)
        if has_anc:
            ad_c, ai_c = anc_tree.query(coords[s0:s1], k=k_anc, workers=q_workers)
            if k_anc == 1:
                ad_c, ai_c = ad_c[:, None], ai_c[:, None]
            ad_c = np.ascontiguousarray(ad_c, dtype=np.float64)
            ac_c = np.ascontiguousarray(anc_labels[ai_c], dtype=np.int32)
            anc_d0[s0:s1] = ad_c[:, 0]
            anc_c0[s0:s1] = ac_c[:, 0]
        else:
            ad_c = empty_ad
            ac_c = empty_ac
        cand[s0:s1], d_surf[s0:s1], has_surf[s0:s1] = kernels.build_initial_candidates(
            ad_c, ac_c, cd_c, cc_c, prior_c[s0:s1], k_cand, has_anc, q_workers
        )

    _run_chunked_pool(n, chunk_c, nt, _assemble_chunk)
    del cen_tree, anc_tree, anc_labels
    if has_anc:
        del anc_mask, anc_pts

    if n_pr > 0 and s_pr_ev > 1e-6:
        r_env = max(1.5 * d_nuc_scale, 1.5 * sigma_iso, 1.0)
        env_pr = np.exp(-0.5 * (anc_d0 / r_env) ** 2)
        s_eff_i = 1.0 - (1.0 - s_loc_i) * (1.0 - np.minimum(0.999999, s_pr_ev_c[anc_c0 - 1] * (0.5 + 0.5 * kappa_prior) * env_pr))
    else:
        s_eff_i = s_loc_i
    anc_c0_save = anc_c0 if (n_pr > 0 and kappa_prior > 1e-6) else None
    del anc_d0, anc_c0
    bf_gate_i = np.ascontiguousarray(
        np.minimum(0.0, np.log(np.maximum(s_eff_i, _EPS) / np.maximum(1.0 - s_eff_i, _EPS))),
        dtype=np.float64,
    )

    P0 = np.ones(n, dtype=np.float64)
    Pfg = np.zeros((n, k_cand), dtype=np.float64)
    if n_pr > 0:
        pr_pos = prior_c > 0
        kp_i = kappa_prior * s_pr_ev_c[prior_c[pr_pos] - 1]
        Pfg[pr_pos, 0] = kp_i
        P0[pr_pos] = 1.0 - kp_i
    if n_pk > 0:
        seed_owner = graph.owners(pk_seeds, n_pr, k_d)
        for s in range(k_cand):
            hit = (seed_owner > 0) & (cand[:, s] == seed_owner)
            if np.any(hit):
                rem = np.maximum(1.0 - Pfg[hit, 0], 0.0)
                Pfg[hit, 1:] = 0.0
                Pfg[hit, s] = 0.8 * rem
                P0[hit] = 0.2 * rem

    active = np.ones(n_cells, dtype=np.bool_)
    if n_pr > 0:
        w_pr_tot = max(float(np.sum(w_pr_c)), 1.0)
        exp_fg = max(w_tot * 0.85, w_pr_tot)
        scale_pr = exp_fg / w_pr_tot
        var_size = max(float(np.var(np.log(np.maximum(w_pr_c, 1.0)))), 0.25)
        med_wpr = max(float(np.median(w_pr_c)), 1.0)
        cyto_shell = max(scale_pr - 1.0, 0.5) * med_wpr
        headroom = math.exp(min(math.sqrt(var_size), 1.5))
        b_cap_pr = headroom * np.maximum(w_pr_c + cyto_shell, 10.0)
    else:
        var_size = 0.5
        b_cap_pr = np.empty(0, dtype=np.float64)

    avg_cell_mass = max(w_tot / max(float(n_cells), 1.0), 10.0)
    b_cap = np.full(n_cells, 2.0 * avg_cell_mass, dtype=np.float64)
    if n_pr > 0:
        b_cap[:n_pr] = b_cap_pr
    gamma_ot = 1.0 / (1.0 + var_size)
    b_prior_bonus = math.log((1.0 + kappa_prior) / max(1.0 - kappa_prior, 1e-3))
    min_cell_mass_base = max(3.0, 0.5 * float(k_d))
    min_cell_mass = min_cell_mass_base
    min_mass_pr = (1.0 - kappa_prior) * min_cell_mass_base + kappa_prior * 1.0

    m_nuc_g = np.ones(n_genes, dtype=np.float64)
    m_cyto_g = np.ones(n_genes, dtype=np.float64)
    p_bg = p_global.copy()
    k_types = 1
    alpha_within = max(alpha_knn, 5.0)
    q_type = np.ones((n_cells, 1), dtype=np.float64)
    phi_type = p_global[None, :].copy()
    use_gene = n_genes > 1 and s_gene > 1e-6

    v_dual = np.zeros(n_cells, dtype=np.float64)
    prev_cid = np.zeros(n, dtype=np.int64)
    n_outer_done = 0
    n_merges_total = 0
    converged = False
    final_flip = 1.0
    empty_1d = np.empty(1, dtype=np.float64)
    empty_2d = np.empty((1, 1), dtype=np.float64)
    eye_d = np.eye(dim, dtype=np.float64)

    r_outer_glob = math.sqrt(2.0) * max(r_nuc_2d, 0.5)
    r_outer_c = np.full(n_cells, r_outer_glob, dtype=np.float64)
    if n_pr > 0:
        r_outer_c[:n_pr] = r_outer_pr
    pts2_use = coords if dim == 2 else np.ascontiguousarray(coords[:, :2], dtype=np.float64)
    annulus_W_med = 0.0
    annulus_g_med = 0.0
    surf_w_c = np.zeros(n_cells, dtype=np.float64)
    surf_tau_c = np.zeros(n_cells, dtype=np.float64)
    _raw_ab: list = []
    _g_med_ok = False
    if n_pr > 0 and kappa_prior > 1e-6:
        W_pr, g_loc = _compute_local_annulus_reach(
            pts2_use, prior_c, s_eff_i, mx2, my2, k_d, n_pr, nt,
            d_kd_pre=d2_kd_pre, anc_c0=anc_c0_save,
            unanc_xy=(pts2_use[pk_seeds] if pk_seeds.size > 0 else None),
            raw_out=_raw_ab,
            planar=planar,
        )
        annulus_W_med = float(np.median(W_pr)) * float(r0_diag)
        g_med = float(np.median(g_loc))
        annulus_g_med = g_med * float(r0_diag)
        if g_med > 0.0:
            _g_med_ok = True
            surf_w_c[:n_pr] = W_pr
            surf_tau_c[:n_pr] = np.maximum(g_loc * math.sqrt(0.5 * math.pi), 1e-4)
    sigma_surf_init = float(sigma_surf_0)
    del anc_c0_save, d2_kd_pre, planar
    h_ip = np.zeros(1, dtype=np.int64); h_x = np.empty(0, dtype=np.float64)
    h_y = np.empty(0, dtype=np.float64); h_val = np.empty(0, dtype=np.bool_)
    dz_empty = np.empty((1, 1), dtype=np.float64)
    boundary = None
    force_projection = False

    def _apply_hull_d_surf() -> None:
        if boundary is not None:
            boundary.apply(cand, d_surf, has_surf, nt)
            return
        if n_pr <= 0 or not np.any(h_val):
            return
        if dim == 3:
            for a in range(0, n, _KNN_CHUNK):
                b = min(n, a + _KNN_CHUNK)
                dz_mat = np.zeros((b - a, k_cand), dtype=np.float64)
                c = cand[a:b]
                ri, si = np.nonzero((c >= 1) & (c <= n_pr))
                dz_mat[ri, si] = np.abs(coords[a + ri, 2] - mu_pr[c[ri, si] - 1, 2])
                kernels.compute_hull_d_surf(pts2_use[a:b], c, d_surf[a:b], has_surf[a:b], True, dz_mat, h_ip, h_x, h_y, h_val, n_pr, nt)
        else:
            kernels.compute_hull_d_surf(pts2_use, cand, d_surf, has_surf, False, dz_empty, h_ip, h_x, h_y, h_val, n_pr, nt)

    if n_pr > 0:
        h_ip, h_x, h_y, h_val = _build_clipped_nuclear_hulls(pts2_use, prior_c, n_pr, nt, kernels)
        if kernels is _cpp_mod and np.any(h_val):
            boundary = kernels.Surface(coords, mu_pr, h_ip, h_x, h_y, h_val)
        _apply_hull_d_surf()
    damp = 1.0
    n_osc = 0
    prev_flip = 1.0
    _s_eff_all1 = bool(np.min(s_eff_i) > 1.0 - 1e-9)
    if not _s_eff_all1:
        _ws_bg_pre = np.ascontiguousarray(ws * s_eff_i, dtype=np.float64)
        _wt_bg_pre = float(kernels.deterministic_sum_1d(_ws_bg_pre))
        _ac_bg_pre = np.ascontiguousarray(area_capped * s_eff_i, dtype=np.float64)
    else:
        _ws_bg_pre = ws; _wt_bg_pre = w_tot; _ac_bg_pre = area_capped
    nn_m, d_m = graph.rank, graph.dist
    del graph
    tape = None
    if kernels is _cpp_mod and nn_m.dtype == np.int32 and k_cand <= 32:
        tape = kernels.RoundGraph(coords, nn_m, d_m, ws, prior_c, gs, h_kde, k_cand, n_cells, n_genes, nt, True)
        nn_m = d_m = None
    score = kernels.compute_log_affinities if tape is None else tape.logits

    def cell_gene(c, p):
        if tape is not None:
            return tape.histogram(c, p)
        return kernels.build_cell_gene_csr(c, p, gs, ws, n_cells, nt)

    for it in range(_MAX_OUTER):
        n_outer_done = it + 1

        if it >= 1 and n_cells > k_cand:
            if tape is not None:
                cand_changed = tape.refresh(cand, d_surf, has_surf, Pfg, active, None if force_projection else boundary)
            else:
                cand_new, d_surf, has_surf, Pfg = kernels.refresh_candidates_from_knn(
                    nn_m, d_m, cand, d_surf, has_surf, Pfg, prior_c, active, nt
                )
                cand_changed = not np.array_equal(cand_new, cand)
                cand = cand_new
                del cand_new
            if cand_changed and (tape is None or force_projection or boundary is None):
                _apply_hull_d_surf()
                force_projection = False

        m_nuc_c, m_cyto_c, mu_pos, prec_pos, logdet_pos = kernels.accumulate_moments_and_gaussians(
            coords, ws, prior_c, cand, Pfg, mu_init, sigma_iso, kappa_prior,
            active, it >= 1, n_pr, min_cell_mass, min_mass_pr, nt,
        )
        cell_mass = m_nuc_c + m_cyto_c
        if it >= 1 and not np.any(active):
            P0.fill(1.0)
            Pfg.fill(0.0)
            converged = True
            final_flip = 0.0
            break
        if it == 0 and n_pk > 0:
            var0_pk = max(sigma_iso * sigma_iso, 1e-4)
            mu_pos[n_pr:] = mu_init[n_pr:]
            prec_pos[n_pr:] = eye_d / var0_pk
            logdet_pos[n_pr:] = float(dim) * math.log(var0_pk)
        logdet_ref = float(dim) * math.log(max(sigma_iso * sigma_iso, 1e-4))

        if it >= 1:
            g_nuc, g_cyto, g_bg, area_bg = kernels.accumulate_gene_pools(gs, ws, prior_c, P0, area_capped, n_genes)
            _wt_bg = w_tot
            if (not _s_eff_all1) and _wt_bg_pre > 1e-6:
                _, _, g_bg, area_bg = kernels.accumulate_gene_pools(gs, _ws_bg_pre, prior_c, P0, _ac_bg_pre, n_genes)
                _wt_bg = _wt_bg_pre
            w_bg = float(kernels.deterministic_sum_1d(g_bg))
            pi_0 = 0.5 * pi_0 + 0.5 * float(np.clip((w_bg + 1.0) / (_wt_bg + 2.0), 1e-3, 0.999))
            w_reg_bg = _W_REG_BG * _wt_bg
            lam_bg_mle = (w_bg + w_reg_bg) / max(area_bg + w_reg_bg / lam_bg_0, _EPS)
            lam_bg_loc = max(0.5 * lam_bg_loc + 0.5 * lam_bg_mle, _EPS)
            lam_bg = max(math.sqrt(max(pi_0 * lam_ref, _EPS) * max(lam_bg_loc / math.e, _EPS)), _EPS)
            alpha_bg = float(n_genes)
            p_bg = (g_bg + alpha_bg * p_global) / max(w_bg + alpha_bg, _EPS)

            if has_prior and use_gene:
                w_n = float(kernels.deterministic_sum_1d(g_nuc))
                w_c = float(kernels.deterministic_sum_1d(g_cyto))
                if w_n > 10.0 and w_c > 10.0:
                    alpha_d = min(max(alpha_knn, 0.5 * float(n_genes)), 1000.0)
                    pn = (g_nuc + alpha_d * p_global) / (w_n + alpha_d)
                    pc = (g_cyto + alpha_d * p_global) / (w_c + alpha_d)
                    delta = np.clip(kappa_prior * s_gene * np.log(np.maximum(pn, _EPS) / np.maximum(pc, _EPS)), -_DELTA_CLIP, _DELTA_CLIP)
                    delta -= float(np.sum(p_global * delta))
                    m_nuc_g = np.exp(0.5 * delta)
                    m_cyto_g = np.exp(-0.5 * delta)

            if n_pr > 0 and kappa_prior > 1e-6:
                ws_sum, d1_sum = kernels.weighted_surface_sums(prior_c, ws, Pfg, d_surf, has_surf)
                if ws_sum > 10.0:
                    m1_mle = d1_sum / max(ws_sum, _EPS)
                    w_prior_sig = _W_PRIOR_SIG * max(float(np.sum(w_pr_c)), 1.0)
                    m1_reg = (ws_sum * m1_mle + w_prior_sig * sigma_surf_0) / max(ws_sum + w_prior_sig, _EPS)
                    # Exact MLE of 2D Steiner-shell exponential decay b for p(d) ~ (R_n + d) exp(-d / b),
                    # with R_n = sqrt(2) * r_nuc_2d (outer radius of a uniform disk of median radius r_nuc_2d).
                    r_outer = math.sqrt(2.0) * r_nuc_2d
                    diff_rm = m1_reg - r_outer
                    disc = math.sqrt(max(diff_rm * diff_rm + 8.0 * r_outer * m1_reg, 0.0))
                    if diff_rm >= 0.0:
                        sig_new = 0.25 * (diff_rm + disc)
                    else:
                        sig_new = (2.0 * r_outer * m1_reg) / max(disc - diff_rm, _EPS)
                    sigma_surf = max(kappa_prior * sig_new + (1.0 - kappa_prior) * sigma_surf_0, 1e-3)

        if use_gene:
            indptr, indices, data = cell_gene(cand, Pfg)
            X_cg = sp.csr_matrix((data, indices, indptr), shape=(n_cells, n_genes), copy=False)
            X_cg.has_sorted_indices = True
            if it in (0, 1, 2) or (it % 2 == 1 and final_flip >= 0.005):
                q_type, phi_type, alpha_within, k_types = _fit_cell_type_hierarchy(
                    X_cg, cell_mass, active, p_global, alpha_knn, s_gene
                )
                if it == 0 and k_types > 1 and n_pr >= 12 and _g_med_ok and len(_raw_ab) == 4 and _raw_ab[3] is not None:
                    _Wt = _repool_type_aware_reach(_raw_ab[0], _raw_ab[1], _raw_ab[2], nt, q_type[:n_pr], _raw_ab[3], kernels)
                    surf_w_c[:n_pr] = _Wt
                    annulus_W_med = float(np.median(_Wt)) * float(r0_diag)
            cell_z_n, cell_z_c = _update_cell_gene_norms(
                X_cg, m_nuc_c, m_cyto_c, q_type, phi_type, m_nuc_g, m_cyto_g, alpha_within, active
            )
        else:
            indptr = np.zeros(n_cells + 1, dtype=np.int32)
            indices = np.empty(0, dtype=np.int32)
            data = np.empty(0, dtype=np.float64)
            X_cg = sp.csr_matrix((n_cells, n_genes), dtype=np.float64)
            cell_z_n = np.ones(n_cells, dtype=np.float64)
            cell_z_c = np.ones(n_cells, dtype=np.float64)
        if it == 0:
            _raw_ab.clear()

        use_kde = it >= 1
        if use_kde and tape is None:
            kde_fg, kde_z = kernels.compute_kde_support(nn_m, d_m, ws, cand, Pfg, h_kde, nt)
        else:
            kde_fg, kde_z = empty_2d, empty_1d

        _llb = lam_bg * (np.maximum(lam_meso_i, _EPS) / max(lam_ref, _EPS)) ** r_dens
        lam_bg_i = np.ascontiguousarray(np.maximum(_llb, (1.0 - s_eff_i) * lam_meso_i), dtype=np.float64)
        if use_gene:
            pi_m = np.where(active, cell_mass, 0.0) @ q_type
            pi_m_s = float(np.sum(pi_m))
            p_avg = (
                np.ascontiguousarray((pi_m / pi_m_s) @ phi_type, dtype=np.float64)
                if pi_m_s > _EPS
                else np.ascontiguousarray(p_global, dtype=np.float64)
            )
            z_fg_n = float(np.sum(p_avg * m_nuc_g))
            z_fg_c = float(np.sum(p_avg * m_cyto_g))
            beta_g_vec = _compute_gene_reliability(X_cg, cell_mass, active, q_type, phi_type, s_gene)
        else:
            p_avg = np.ascontiguousarray(p_global, dtype=np.float64)
            z_fg_n = 1.0
            z_fg_c = 1.0
            beta_g_vec = np.zeros(n_genes, dtype=np.float64)
        _pbg_use = (1.0 - beta_g_vec) * p_bg + beta_g_vec * p_global
        _pbg_use = _pbg_use / max(float(np.sum(_pbg_use)), _EPS)
        L0, Lfg = score(
            coords, gs, ws, prior_c, lam2, cand, d_surf, Pfg,
            kde_fg, kde_z, use_kde, active,
            mu_pos, prec_pos, logdet_pos, logdet_ref,
            indptr, indices, data, m_nuc_c, m_cyto_c, cell_z_n, cell_z_c,
            q_type, phi_type, m_nuc_g, m_cyto_g, _pbg_use,
            alpha_within, use_gene, *_solve_truncated_steiner_params(r_outer_c, sigma_surf, surf_w_c, surf_tau_c),
            surf_w_c, surf_tau_c, kappa_prior, b_prior_bonus,
            log_lam_med, lam_bg_i, r_dens, bf_gate_i, (1.0 / float(k_d)) ** (1.0 - kappa_prior), p_avg, beta_g_vec, z_fg_n, z_fg_c, nt,
        )
        del kde_fg, kde_z, lam_bg_i, _llb, X_cg, indptr, indices, data

        if n_pk > 0 and it >= 2 and np.any(active):
            med_m = float(np.median(cell_mass[active]))
            b_cap[n_pr:] = 2.0 * np.maximum(cell_mass[n_pr:], med_m)

        if tape is not None:
            cur_cid, v_dual, _ = tape.balance(
                L0, Lfg, cand, b_cap, active, gamma_ot, v_dual, it >= 1, _MAX_SINK, _SINK_TOL, P0, Pfg, damp
            )
            del L0, Lfg
        else:
            P0_new, Pfg_new, v_dual, _ = kernels.solve_unbalanced_sinkhorn(
                L0, Lfg, cand, ws, b_cap, active, gamma_ot, v_dual, it >= 1, _MAX_SINK, _SINK_TOL, nt
            )
            del L0, Lfg
            # Adaptive oscillation-aware damping: stays fast during monotone descent, damps 2-cycles
            if damp < 1.0:
                P0 = (1.0 - damp) * P0 + damp * P0_new
                Pfg = (1.0 - damp) * Pfg + damp * Pfg_new
            else:
                P0, Pfg = P0_new, Pfg_new
            del Pfg_new, P0_new
            cur_cid, cur_post = kernels.argmax_assign(cand, P0, Pfg, nt)
        did_merge = False
        if it in (3, 6) and n_pk > 0:
            if use_gene:
                mi, mj, md = cell_gene(cand, Pfg)
                X_tmp = sp.csr_matrix((md, mj, mi), shape=(n_cells, n_genes), copy=False)
                X_tmp.has_sorted_indices = True
            else:
                X_tmp = sp.csr_matrix((n_cells, n_genes), dtype=np.float64)
            cm_tmp = kernels.sinkhorn_col_mass(cand, Pfg, ws, n_cells)
            nm = _merge_compatible_peak_cells(
                kernels, nn_m if tape is None else tape.adjacent(k_d + 1), log_lam_s, cur_cid, cand, Pfg, d_surf, has_surf,
                X_tmp, cm_tmp, m_nuc_c, active, p_global, alpha_knn, kappa_prior, k_d, use_gene, nt,
            )
            del X_tmp, cm_tmp
            if use_gene:
                del mi, mj, md
            if nm > 0:
                n_merges_total += nm
                force_projection = True
                did_merge = True
                cur_cid, cur_post = kernels.argmax_assign(cand, P0, Pfg, nt)

        if it >= 2 and not did_merge:
            fw = s_eff_i * ws
            fden = float(np.sum(fw))
            final_flip = (float(np.sum(fw[cur_cid != prev_cid])) / fden) if fden > 1.0 else float(np.mean(cur_cid != prev_cid))
            if it >= 3 and final_flip > prev_flip:
                n_osc += 1
                damp = 1.0 / (1.0 + float(n_osc))
            prev_flip = final_flip
            if it >= 4 and final_flip < _FLIP_TOL:
                converged = True
                prev_cid = cur_cid
                break
        prev_cid = cur_cid

    del d_surf, has_surf, nn_m, d_m, tape, score, cell_gene
    cid_s, post_s = kernels.argmax_assign(cand, P0, Pfg, nt)
    del cand, Pfg
    if kernels is _cpp_mod and max(_n_orig_s, n_cells) < np.iinfo(np.int32).max:
        out_cid, out_post, out_p0, n_final = kernels.restore(
            cid_s,
            post_s,
            P0,
            ws,
            row_order,
            orig_prior_by_canon,
            _coal_inv_s if _coal_inv_s is not None else np.empty(0, dtype=np.int64),
            n_cells,
            min_mass_pr,
            min_cell_mass,
            preserve_prior_ids,
        )
    else:
        if np.any(cid_s > 0):
            pos = cid_s > 0
            uc, inv = np.unique(cid_s[pos], return_inverse=True)
            w_uc = np.bincount(inv, weights=ws[pos], minlength=uc.shape[0])
            floors = np.where(uc <= n_pr, min_mass_pr, min_cell_mass)
            keep_uc = w_uc >= floors
            remap = np.zeros(uc.shape[0], dtype=np.int64)
            if preserve_prior_ids:
                next_new = 1
                for idx_u, c_val in enumerate(uc):
                    if not keep_uc[idx_u]:
                        continue
                    if c_val <= n_pr:
                        remap[idx_u] = int(orig_prior_by_canon[int(c_val) - 1])
                    else:
                        remap[idx_u] = -next_new
                        next_new += 1
            else:
                remap[keep_uc] = np.arange(1, int(np.sum(keep_uc)) + 1, dtype=np.int64)
            cid_clean = np.zeros(n, dtype=np.int64)
            cid_clean[pos] = remap[inv]
            dropped = pos & (cid_clean == 0)
            post_s = np.where(dropped, np.clip(P0, 0.0, 1.0), np.clip(post_s, 0.0, 1.0))
            cid_s = cid_clean
            n_final = int(np.sum(keep_uc))
        else:
            post_s = np.clip(P0, 0.0, 1.0)
            n_final = 0

        out_cid = np.empty(_n_orig_s, dtype=np.int64)
        out_post = np.empty(_n_orig_s, dtype=np.float64)
        out_p0 = np.empty(_n_orig_s, dtype=np.float64)
        if _coal_inv_s is not None:
            out_cid[row_order] = cid_s[_coal_inv_s]
            out_post[row_order] = post_s[_coal_inv_s]
            out_p0[row_order] = np.clip(P0[_coal_inv_s], 0.0, 1.0)
        else:
            out_cid[row_order] = cid_s
            out_post[row_order] = post_s
            out_p0[row_order] = np.clip(P0, 0.0, 1.0)

    nan_count = int(np.sum(~np.isfinite(out_post)))
    diag: dict[str, Any] = {
        "n_tx": int(_n_orig_s),
        "n_genes": int(n_genes),
        "n_cells": int(n_final),
        "n_prior_cells": int(n_pr),
        "n_peak_seeds": int(n_pk),
        "n_types": int(k_types),
        "dim": int(dim),
        "backend": backend_used,
        "r0": float(r0_diag),
        "k_meso_phys": int(k_meso_phys),
        "w_z": float(w_z),
        "h_mode": float(h_mode),
        "sigma_surf": float(sigma_surf),
        "z_space": float(z_space),
        "z_gene": float(z_gene),
        "s_space": float(s_space),
        "s_gene": float(s_gene),
        "s_signal": float(s_signal),
        "r_dens": float(r_dens),
        "f_cov": float(f_cov),
        "kappa_prior": float(kappa_prior),
        "sigma_surf_init": float(sigma_surf_init),
        "sigma_surf_um": float(sigma_surf) * float(r0_diag),
        "annulus_W_med": float(annulus_W_med),
        "annulus_g_med": float(annulus_g_med),
        "alpha_knn": float(min(alpha_knn, 1e6)),
        "alpha_within": float(min(alpha_within, 1e6)),
        "pi_0": float(pi_0),
        "gamma_ot": float(gamma_ot),
        "n_outer": int(n_outer_done),
        "max_outer": int(_MAX_OUTER),
        "n_merges": int(n_merges_total),
        "final_flip_frac": float(final_flip),
        "converged": bool(converged),
        "nan_count": nan_count,
        "tiled": False,
    }
    return _pack_ret(out_cid, out_post, out_p0, diag)
