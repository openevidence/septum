# SEPTUM C3 Constant-Cliff Audit (v0.12.0)

**Audited `src/` commit:** `6eed3928ec024fe57a11be962e92dfd4e28a88c3` (version `0.3.1` patch on `src/septum/solver.py` on top of `46da1ac`; deleted global paired-annulus literals `1.5`, `>= 3`, `>= 4`; reused `_K_ANC = 64` as the local prior DM neighbor count `_K_ANC_DM`, tracked below as a separate open `CLIFF/HEURISTIC` row -> **18** open rows; compiled C++20/OpenMP + reference + CUDA FP64 backends).

Every non-infrastructure constant and newly introduced literal is perturbed at `0.5x / 2.0x` (or structural endpoints) on the locked canary panel (`S4` prior F1/bg_recall, `S5` corrupted-prior ARI, `D1` breast ROI cytoplasm F1, `D2` ovary ROI stain-free cytoplasm F1, plus 3 null fields: 20k uniform Poisson, 20k `1x|4x` sharp step, and 5%-missing 2D square lattice). An internal diagnostic signature confirms whether each edit altered solver execution (`Moved`).

Classification rule: `CLIFF/HEURISTIC` if `null_fp > 0`, `max |delta acc| >= 0.02`, or `max |delta D2_sf| >= 0.02` (uniform `0.02` threshold across all accuracy and stain-free F1 metrics); otherwise `HARMLESS_FLAT` (or `INFRA/CAP` when an upper capacity ceiling is never reached on the small canary).

## 1. Constants Deleted or Replaced in v0.3.0 (vs v0.2.0 and earlier drafts)

| Constant / Literal | Former Value | Action | Replacement / Reason |
|---|---:|---|---|
| `_BETA_KDE` (`solver.py`) | `1.5` | **DELETED** | Unit-weight (`beta = 1`) background-anchored mode-normalized Dirichlet-Laplace KDE prior (`ln((k_c + k_z / k_d) / (k_mode + k_z / k_d))`). |
| `df_k` floor clamp (`_core.cpp`, `reference.py`) | `0.25` | **DELETED** | Strictly positive Pade `[0/1]` Cochran-DOF `1 / (1 + 6 * kappa_k / k_eff)`. |
| `merge_saddle` (`solver.py`) | `ln(1.8)` | **DELETED** | Gamma extreme-value saddle depth `sqrt(psi_1(k_d) * 2 * ln(max(min_ab / k_d, e)))`. |
| `r_excl` multiplier (`_core.cpp`, `reference.py`) | `0.5` | **DELETED** | Local median radius `r_excl = r_loc = exp(0.5 * y_med)`. |
| `z_gn_sd` (`solver.py`) | `0.60` | **REPLACED** | Exact `_SD_NORM_ORD2_4 = 0.6003793329` (`sd(Z_(2:4))` for i.i.d. `N(0, 1)`). |
| `z_sp` offset & divisor (v0.2.0) | `+0.15`, `0.60` | **DELETED** | Shell-averaged Welch-Satterthwaite log Fano-ratio (`z_sp_s = z_sp_m`). |
| Oscillation damping (v0.2.0) | `1.02`, `0.7`, `0.15` | **DELETED** | Robbins-Monro harmonic damping `1 / (1 + n_osc)`. |
| Unanchored mass/delay (v0.2.0) | `0.25`, `it > 6`, `0.5 * r_nuc` | **DELETED** | Expression-gated local-contrast peak threshold with uniform `m_base`. |
| `lam_bg_mix` (v0.2.0) | `0.5` arithmetic | **REPLACED** | Symmetric geometric mean `sqrt((pi_0 * lam_ref) * (lam_bg_loc / e))`. |

## 2. Empirical `0.5x / 2.0x` Constant-Cliff Sweep (`46da1ac`)

| Constant | Value | Class | `max |d_acc|` | `max |d_D2_sf|` | Null FP | Moved | Notes |
|---|---:|---|---:|---:|---:|:---:|---|
| `_K_DENS` | `10` | `CLIFF/HEURISTIC` | 0.0474 | 0.1351 | 0 | yes |  |
| `_K_GRAPH` | `20` | `CLIFF/HEURISTIC` | 0.0238 | 0.2475 | 0 | yes |  |
| `_K_MESO` | `400` | `CLIFF/HEURISTIC` | 0.0037 | 0.1083 | 0 | yes | Ovary stain-free F1 moves 0.418 -> 0.310 at 0.5x and 0.483 at 2.0x; open. |
| `_K_MESO_MAX` | `4000` | `INFRA/TILE` | 0.0000 | 0.0000 | 0 | no | Upper capacity/clip guard (not reached on the small canary). |
| `_K_REG_TX` | `20000.0` | `CLIFF/HEURISTIC` | 0.0000 | 0.1706 | 0 | yes |  |
| `_M_MAX_CAP` | `8000` | `INFRA/TILE` | 0.0000 | 0.0000 | 0 | no | Upper capacity/clip guard (not reached on the small canary). |
| `_K_CAND` | `10` | `CLIFF/HEURISTIC` | 0.1605 | 0.0042 | 0 | yes | Sparse OT / anchor capacity; halving truncates true neighbor slots. |
| `_K_ANC` | `64` | `CLIFF/HEURISTIC` | 0.1337 | 0.0000 | 0 | yes | Sparse OT / anchor capacity; halving truncates true neighbor slots. |
| `_K_PROBE` | `400` | `CLIFF/HEURISTIC` | 0.1561 | 0.1344 | 0 | yes |  |
| `_PROBE_TARGET` | `4000` | `CLIFF/HEURISTIC` | 0.0011 | 0.0382 | 0 | yes |  |
| `_G_TOP_MP` | `384` | `HARMLESS_FLAT` | 0.0001 | 0.0029 | 0 | yes |  |
| `_K_TYPES_MAX` | `24` | `INFRA/TILE` | 0.0000 | 0.0000 | 0 | no | Upper capacity/clip guard (not reached on the small canary). |
| `_AREA_PCT` | `95.0` | `CLIFF/HEURISTIC` | 0.3502 | 0.0320 | 0 | yes |  |
| `_W_PRIOR_SIG` | `0.15` | `HARMLESS_FLAT` | 0.0070 | 0.0000 | 0 | yes |  |
| `_W_REG_BG` | `0.02` | `HARMLESS_FLAT` | 0.0013 | 0.0024 | 0 | yes |  |
| `_DELTA_CLIP` | `3.0` | `HARMLESS_FLAT` | 0.0000 | 0.0000 | 0 | yes | Upper capacity/clip guard (not reached on the small canary). |
| `k_reg_gn_mult` | `1.5` | `HARMLESS_FLAT` | 0.0000 | 0.0004 | 0 | yes |  |
| `m_cell_3x` | `3.0` | `CLIFF/HEURISTIC` | 0.0001 | 0.0455 | 0 | yes |  |
| `kappa_cap` | `0.99` | `CLIFF/HEURISTIC` | 0.0501 | 0.0000 | 0 | yes | Flat on [0.95, 0.999] (max d_acc 0.0007); drops when halved to 0.495. |
| `sigma_surf_0` | `0.75` | `HARMLESS_FLAT` | 0.0028 | 0.0000 | 0 | yes |  |
| `h_mode_pr` | `1.5` | `HARMLESS_FLAT` | 0.0160 | 0.0000 | 0 | yes |  |
| `sig_pr` | `1.25` | `HARMLESS_FLAT` | 0.0182 | 0.0000 | 0 | yes |  |
| `merge_ceil` | `2.0` | `CLIFF/HEURISTIC` | 0.1509 | 0.1660 | 0 | yes |  |
| `half_cell_denom` | `2.0` | `HARMLESS_FLAT` | 0.0025 | 0.0000 | 0 | yes |  |
| `_K_ANC_DM` | `64` | `CLIFF/HEURISTIC` | 0.0000 | 0.0000 | 188 | yes | Reuses `_K_ANC` in a new role (`solver.py:1100`); sweep `16/32/64/128/256` moves `5%` dup `100k` fake nuclei `0/2/188/478/520` of `525`, two-zone `r=4` `0/0/22/92/505`, edge field `28/42/66/108/240`, and `16` shifts `204,605` pancreas rows. |
| `var_size_fl` | `0.25` | `HARMLESS_FLAT` | 0.0000 | 0.0000 | 0 | no | Not triggered on the tight synthetic canary (sig unchanged). |
| `exp_fg_frac` | `0.85` | `HARMLESS_FLAT` | 0.0060 | 0.0000 | 0 | yes |  |
| `contrast_exp` | `1.0` | `HARMLESS_FLAT` | 0.0006 | 0.0000 | 0 | yes |  |
| `merge_elig` | `1.5` | `HARMLESS_FLAT` | 0.0096 | 0.0000 | 0 | yes |  |
| `k_cap_frac` | `0.15` | `CLIFF/HEURISTIC` | 0.0000 | 0.1275 | 0 | yes |  |
| `sig_sf` | `0.85` | `CLIFF/HEURISTIC` | 0.1523 | 0.2106 | 0 | yes |  |
| `kde_pseudo` | `1/k_d` | `HARMLESS_FLAT` | 0.0056 | 0.0115 | 0 | yes | Laplace pseudo-count 1 / k_d. |
| `f_cov_radius` | `2.0` | `CLIFF/HEURISTIC` | 0.1007 | 0.0000 | 0 | yes | Nuclear diameter 2 * r_nuc_2d matching peak suppression. |
| `r_outer_mult` | `sqrt(2)` | `HARMLESS_FLAT` | 0.0068 | 0.0000 | 0 | yes | sqrt(2) * r_nuc_2d (outer radius of uniform disk with median radius r_nuc_2d). |
| `k_big_mult` | `2*k_g` | `CLIFF/HEURISTIC` | 0.0000 | 0.2597 | 0 | yes | 2 * k_g = 40 shell-averaged outer Fano window. |
| `gate_z_crit` | `|M|` | `HARMLESS_FLAT` | 0.0003 | 0.0000 | 0 | yes | Swept |M| -> N in z_crit_m. |
| `surface_offset` | `1.0` | `CLIFF/HEURISTIC` | 0.0450 | 0.0000 | 0 | yes | Additive `+1.0` in `T_surf = 1.0 - d / sigma_surf` (`_core.cpp:885`, `reference.py`, `cuda_backend.py:187`). Swept `0.0/0.5/1.0/1.5/2.0`: ovary F1 `0.574/0.698/0.743/0.756/0.757`, S4 bg_recall `0.896/0.859/0.780/0.716/0.654`. Exact 1D `Exp(b)` centering, whereas 2D Steiner mean is `-b/(R_n+b)`; open operating-point constant targeted for replacement by normalized shell density in v0.4.0. |

**Open `CLIFF/HEURISTIC` count on `6eed392`:** **18** (none closed as kept; `0` claimed provably irreducible; all open for derived replacement in follow-on versions). Total null false positives across the 46da1ac i.i.d. canary perturbation sweep: **`0`** (note: the separate `_K_ANC_DM` duplicate-null sweep above reports `0/2/188/478/520` fake nuclei kept of `525` at `5%` optical duplicates). Note: `contrast_exp` and `gate_z_crit` read flat on this canary panel (which has no packed-cell, noise-pocket, or unstained-tissue case) and remain queued for sweep on those regimes in v0.4.0.

### Note on `beta_g` and `surface_offset`
- `beta_g = max(1 - exp(-I_g), clip(1 - (C_act - 1) / T_g, 0, 1))` introduces no free scalar tuning constant, though its median/mass-weighted mean on real tissue acts as a data-dependent temperature (`0.29/0.20` breast ROI, `0.36/0.60` pancreas, `0.61/0.61` breast Rep1, `0.91/0.82` synthetic `S4`). Against `beta_g = 1` (plain likelihood): pancreas F1 `0.619` vs `0.605`, ovary F1 `0.743` vs `0.736`, ovary MECR `0.0771` vs `0.0726`, breast Rep1 hybrid `0.491` vs `0.462`, control probes rejected `31/162` vs `23/162`.
- `surface_offset = 1.0` (above) is an added operating-point constant (`CLIFF/HEURISTIC`) replacing the deleted `-0.5 * d^2 / sigma^2` Gaussian form (which had mean `-1` in 2D). The next major version targets deriving this level directly from the normalized shell density `m_c exp(-d / b) / (2 pi b (R_n + b))` against `lambda_bg`.

## 3. Derived Mathematical Constants & Static Guard-Bound Index

| File | Symbol / Literal | Class | Rationale |
|---|---|---:|---|
| `src/septum/solver.py` | `_SD_NORM_ORD2_4` (`0.6003793329`) | `DERIVED` | Exact `sd(Z_(2:4))` for i.i.d. `N(0, 1)` (Godwin 1949). |
| `src/septum/solver.py` | `_MAD_ARE` (`0.3675`) | `DERIVED` | Gaussian asymptotic relative efficiency of MAD. |
| `src/septum/solver.py` | `_MAD_TO_STD` (`1.4826022185076024`) | `DERIVED` | `1 / Phi^{-1}(0.75)`. |
| `src/septum/solver.py` | `_V_MAD_GAMMA10` (`0.102624`) | `DERIVED` | `(1.482602 * MAD(ln Gamma(10)))^2`. |
| `src/septum/solver.py` | `_MAX_OUTER` (`250`), `_MAX_SINK` (`16`) | `INFRA/TILE` | Safety iteration ceilings (self-stopping EM / Sinkhorn). |
| `src/septum/solver.py` | `_SINK_TOL` (`1e-4`), `_FLIP_TOL` (`1e-3`) | `NUMERICAL` | Inner Sinkhorn and outer damped-flip convergence tolerances. |
| `src/septum/_core.cpp`, `reference.py`, `cuda_backend.py` | `1e-4` (`0.0001`), `1e-12`, `1e-300`, `1e-10`, `1e-30` | `NUMERICAL` | Division-by-zero, `sigma_surf` floor (replacing `sigma_surf^2 >= 1e-8`), `log`, and Cholesky ridge/pivot guards. |
| `src/septum/solver.py` | `0.1`, `10.0`, `0.25`, `0.999`, `0.999999`, `1e-5`, `1e-6`, `1e-3`, `0.005`, `50.0` | `NUMERICAL` | Compartment normalizer bounds, `var_size` floor, log-odds/probability stability clamps, `sigma_surf` floor, and sigmoid/eviction overflow guards. |
| `src/septum/tiling.py` | `TARGET_CORE_TX` (`450000`), `HALO_FACTOR_R0` (`12`), `255` | `INFRA/TILE` | Tiling memory/core-size target, halo factor, and uint8 grid coordinate clamp. |

---

## Version 0.4.0 Delta Audit (self-computed `src/septum/` SHA-256 `6c40a7ea0c50adc8`)

Version 0.4.0 adds a minimal surgical patch over `0.3.1` across `src/septum/`, retaining all untouched `0.3.1` stain-free and prior-concordance literals (`_K_ANC_DM = 64`, `_K_REG_TX = 20000.0`, `k_cap_frac = 0.15`, etc.) and using exact `d == 0` lexicographic deduplication only. Every newly added or modified non-infrastructure literal, plus all five computational sparsification thresholds, was swept (`0.5x / 2x`, or `0 / 2 ln 2` for `ln 2`) across 9 accuracy/background/depth targets (`S4_f1`, `S4_bg`, `S5_ari`, `D1_f1`, `D2_f1`, `D2_sf`, `hkidney_healthy`, `hlung_cancer`, and the 24x24 = 576-cell, 20-transcript/cell duplicate-free `low_depth_cyto_af` canary matching `gate_v040.json`) and 5 null suites (`pois`, `step`, `lat`, the flat-density 200k tile-50 gene checkerboard `chk50_s32`, and the prior-mode 40k fake-nucleus null `prior_pois_40k`; `35` total probes, `0` null false positives on all `35`).

*Inert-probe note:* Excluding `base`, 30 of 34 perturbed probes move the output signature and 28 of 34 move at least one reported target (`refresh_evict_p__lo/hi` and `refresh_prot__lo/hi` are genuinely inert here even when the C++ extension is rebuilt per probe; `kde_min_p__lo/hi` also produce `0.0000` shift on the 9 targets).

### Open `CLIFF/HEURISTIC` Count Reconciliation (`0.3.1 -> 0.4.0`)

- **0.3.1 open count:** `18`
- **Deleted (1):** `surface_offset = 1.0` (replaced by derived 2D Steiner-shell centering `1 + b / (R_{n,c} + b)` paired with the explicit `log2_offset` confinement normalization below).
- **Added / promoted (2):**
  1. `log2_offset = ln 2` (`0.693147`, `_core.cpp` / `reference.py` / `cuda_backend.py`) — `CLIFF/HEURISTIC` (`max |delta| = 0.0801`, `hi.s4_bg:-0.0801`, `null_fp = 0/0`). Although `ln 2 = softplus(0)` is the exact identity normalizing the logistic confinement term to `0` at `d = W_c`, it acts as an active `+0.693` nat interior operating-point offset selected among candidate confinement forms and is tracked openly here.
  2. `sigma_surf_0 = 0.75` (`solver.py`, inherited from `0.3.1`) — promoted from `HARMLESS_FLAT` to `CLIFF/HEURISTIC` (`max |delta| = 0.0287`, `hi.hkh_f1:+0.0287`, `null_fp = 0/0`).
- **Net open `CLIFF/HEURISTIC` count on `0.4.0`:** **`19`** (none closed as kept; `0` claimed provably irreducible). Note: the two derived, zero-constant data-driven quantities `W_c` and `h_c` also exceed `0.02` when artificially scaled by `0.5x / 2x` (reported separately below; counting those two derived multipliers as well would yield `21`).

### 0.4.0 Perturbation Sweep Table (17 Swept Entries, 35 Probes, Uniform `0.02` Threshold)

| Entry | Value | Max |d_orig| | Max |d_all| | Worst shift | Null FP (lo/hi, 5 nulls) | Low-depth cyto AF (lo/hi) | Classification |
|---|---|---:|---:|---|---:|---|---|
| `W_c_mult` | 1.0 (derived `W_c`) | 0.0920 | 0.0920 | `lo.d2_f1:-0.0920` | 0/0 | 0.947/0.977 | `DERIVED* (see note)` |
| `_K_CAND` | 10 (existing) | 0.2461 | 0.2461 | `lo.s5_ari:-0.2461` | 0/0 | 0.960/0.960 | `CLIFF/HEURISTIC` |
| `_K_REG_MAX` | 1024 | 0.0003 | 0.0004 | `lo.hkh_f1:-0.0004` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `_W_PRIOR_SIG` | 0.15 | 0.0063 | 0.0063 | `hi.d2_f1:+0.0063` | 0/0 | 0.960/0.965 | `HARMLESS_FLAT` |
| `a_np_cap_mult` | 1.0 (`A_nuc`) | 0.0062 | 0.0062 | `lo.s5_ari:+0.0062` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `csr_pfg_min` | 1e-4 | 0.0036 | 0.0036 | `lo.d2_sf:-0.0036` | 0/0 | 0.961/0.960 | `HARMLESS_FLAT` |
| `h_c_mult` | 1.0 (derived `h_c`) | 0.0418 | 0.0418 | `lo.s5_ari:-0.0418` | 0/0 | 0.956/0.961 | `DERIVED* (see note)` |
| `kde_min_p` | 1e-4 | 0.0000 | 0.0000 | `lo.s5_ari:+0.0000` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `lepski_k_min` | 12 | 0.0065 | 0.0065 | `hi.s5_ari:+0.0065` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `log2_offset` | ln 2 (0.6931) | 0.0801 | 0.0801 | `hi.s4_bg:-0.0801` | 0/0 | 0.943/0.983 | `CLIFF/HEURISTIC` |
| `p2_min_mass` | 5.0 | 0.0130 | 0.0130 | `hi.s5_ari:-0.0130` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `r2_floor` | 0.25 | 0.0000 | 0.0069 | `hi.low_depth_cyto_af:-0.0069` | 0/0 | 0.960/0.953 | `HARMLESS_FLAT` |
| `r_env_mult` | 1.5 | 0.0001 | 0.0003 | `lo.low_depth_cyto_af:-0.0003` | 0/0 | 0.960/0.961 | `HARMLESS_FLAT` |
| `refresh_dom_p` | 0.25 | 0.0152 | 0.0152 | `lo.s5_ari:+0.0152` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `refresh_evict_p` | 0.05 | 0.0000 | 0.0000 | `lo.s5_ari:+0.0000` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `refresh_prot` | 0.2 | 0.0000 | 0.0000 | `lo.s5_ari:+0.0000` | 0/0 | 0.960/0.960 | `HARMLESS_FLAT` |
| `sigma_surf_0` | 0.75 | 0.0243 | 0.0287 | `hi.hkh_f1:+0.0287` | 0/0 | 0.956/0.967 | `CLIFF/HEURISTIC` |

### Other Added Literals (Not Algorithmic Knobs)

- `1.5` (`2 * k_lim >= 3 * scales[-1]`, `solver.py`): final-scale inclusion factor for the dyadic Lepski sequence (`k_lim = min(n_pr, 1024)`).
- `50.0`, `1e-4`, `1e-6`, `1e-9`, `1e-12`, `1e-18`: FP64 numerical overflow/underflow/collinearity guards.
- `128`, `4096`: OpenMP parallel-loop dispatch thresholds (`INFRA/TILE`).
---

## Version 0.5.0 Delta Audit (self-computed `src/septum/` SHA-256 `0afdeb667714fe59`)

Version `0.5.0` ships directly over `0.3.1` (`0.4.0` was held off PyPI). It deletes `0.4.0`'s `log2_offset = ln 2` and `+b/(R+b)` shift, restores `_SURFACE_OFFSET = 1.0`, adds exact truncated 2D Steiner-shell MLE normalization (`ln(Z_0(b_0) / Z_1(eta))`) using 3-segment 32-point Gauss-Legendre quadrature, propagates per-nucleus local spacing `g_loc` through the existing Lepski window, and partitions non-nuclear transcripts away from unanchored density peaks (`d_ac <= d_u`). All 23 added/touched/sparsification entries (47 total probes including `base`) were swept (`0.5x / 2x`) across 11 targets (`S4_f1`, `S4_bg`, `S5_ari`, `D1_f1`, `D2_f1`, `D2_sf`, `hkidney_healthy`, `hlung_cancer`, `low_depth_cyto_af`, `drop50_l12_f1`, and `drop50_l12_rawM`) and 5 null suites (`pois`, `step`, `lat`, `chk50_s32`, and `prior_pois_40k`). **Total null false positives: `0` across all `47` probes.**

*Inert-probe note:* Excluding `base`, `35` of `46` perturbed probes move the diagnostic signature and `28` of `46` move at least one of the 11 targets. All five quadrature/bisection constants (`gl_order`, `steiner_left_h`, `steiner_right_h`, `steiner_exp_cut`, `steiner_bisect_steps`) plus `fden_min`, `kde_min_p`, `refresh_evict_p`, and `refresh_prot` produce `0.0000` shift on all 11 targets.

### Open `CLIFF/HEURISTIC` Count Reconciliation (`0.3.1 -> 0.5.0`)

- **0.3.1 open count:** `18` (includes `surface_offset = 1.0` and `_K_CAND = 10`).
- **Deleted from held `0.4.0` (1):** `log2_offset = ln 2`.
- **Retained from `0.3.1`:** `surface_offset = 1.0` (`max |delta| = 0.1467`, `hi.s4_bg:-0.1467`, `null_fp = 0/0`).
- **Added / promoted vs. `0.3.1` (2):**
  1. `sigma_surf_0 = 0.75` (`solver.py`, inherited from `0.3.1`) — promoted to `CLIFF/HEURISTIC` (`max |delta| = 0.0244`, `hi.hkh_f1:+0.0244`, `null_fp = 0/0`).
  2. `a_np_cap_mult = 1.0` (`A_nuc` site-level non-nuclear area cap, `solver.py`) — promoted from `HARMLESS_FLAT` (`0.0062` in `0.4.0`) to `CLIFF/HEURISTIC` (`max |delta| = 0.0431`, `lo.s5_ari:-0.0431`, `null_fp = 0/0`).
- **Net open `CLIFF/HEURISTIC` count on `0.5.0`:** **`20`** (up from `18` in `0.3.1` and `19` in held `0.4.0`; none closed as kept; `0` claimed provably irreducible). Artificially scaling the two zero-constant derived data-driven quantities `W_c` (`0.0506`) and `h_c` (`0.0628`) also exceeds `0.02`; counting those two derived multipliers yields `22`.

### 0.5.0 Perturbation Sweep Table (23 Swept Entries, 47 Probes, Uniform `0.02` Threshold)

| Entry | Value | Max |d_orig| | Max |d_all| | Worst shift | Null FP (lo/hi, 5 nulls) | Low-depth cyto AF (lo/hi) | Classification |
|---|---|---:|---:|---|---:|---|---|
| `W_c_mult` | 1.0 (derived `W_c`) | 0.0506 | 0.0506 | `lo.s5_ari:-0.0506` | 0/0 | 0.946/0.945 | `DERIVED* (see note)` |
| `_K_CAND` | 10 (existing) | 0.3561 | 0.3561 | `lo.s5_ari:-0.3561` | 0/0 | 0.946/0.946 | `CLIFF/HEURISTIC` |
| `_K_REG_MAX` | 1024 | 0.0002 | 0.0003 | `lo.hkh_f1:+0.0003` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `_W_PRIOR_SIG` | 0.15 | 0.0020 | 0.0037 | `hi.drop50_l12_rawM:-0.0037` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `a_np_cap_mult` | 1.0 (`A_nuc`) | 0.0431 | 0.0431 | `lo.s5_ari:-0.0431` | 0/0 | 0.946/0.946 | `CLIFF/HEURISTIC` |
| `csr_pfg_min` | 1e-4 | 0.0036 | 0.0036 | `lo.d2_sf:-0.0036` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `fden_min` | 1.0 | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `gl_order` | 32 (16/64) | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `h_c_mult` | 1.0 (derived `h_c`) | 0.0628 | 0.0628 | `lo.s5_ari:-0.0628` | 0/0 | 0.947/0.945 | `DERIVED* (see note)` |
| `kde_min_p` | 1e-4 | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `lepski_k_min` | 12 | 0.0119 | 0.0119 | `lo.s5_ari:-0.0119` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `p2_min_mass` | 5.0 | 0.0004 | 0.0066 | `hi.drop50_l12_rawM:-0.0066` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `r2_floor` | 0.25 | 0.0001 | 0.0010 | `lo.low_depth_cyto_af:-0.0010` | 0/0 | 0.945/0.946 | `HARMLESS_FLAT` |
| `r_env_mult` | 1.5 | 0.0001 | 0.0001 | `lo.d2_f1:-0.0001` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `refresh_dom_p` | 0.25 | 0.0065 | 0.0065 | `hi.s5_ari:-0.0065` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `refresh_evict_p` | 0.05 | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `refresh_prot` | 0.2 | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `sigma_surf_0` | 0.75 | 0.0113 | 0.0244 | `hi.hkh_f1:+0.0244` | 0/0 | 0.944/0.948 | `CLIFF/HEURISTIC` |
| `steiner_bisect_steps` | 32 (16/64) | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `steiner_exp_cut` | 40.0 | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `steiner_left_h` | 24.0 | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `steiner_right_h` | 36.0 | 0.0000 | 0.0000 | `lo.s4_f1:+0.0000` | 0/0 | 0.946/0.946 | `HARMLESS_FLAT` |
| `surface_offset` | 1.0 (restored) | 0.1467 | 0.1467 | `hi.s4_bg:-0.1467` | 0/0 | 0.943/0.987 | `CLIFF/HEURISTIC` |

### Quadrature & Infrastructure Literals

- `_GL_ORDER = 32` (exact Legendre-Gauss nodes/weights from `numpy.polynomial.legendre.leggauss`; 16/32/64-pt give `0.0000` shift on all 11 targets), `_STEINER_LEFT_H = 24.0`, `_STEINER_RIGHT_H = 36.0`, `_STEINER_EXP_CUT = 40.0`, `_STEINER_BISECT_STEPS = 32` (all `0.0000` shift).
- `_STEINER_CHUNK = 8192` (`INFRA/TILE`: row-wise memory chunk capping temporary quadrature arrays to `~6 MB`; bit-exact vs. unchunked).
- **Implicit structural comparators & reused roles (not counted as tunable scalar constants, tracked for follow-on sweep):** `d_ac <= d_u` is the exact equidistant `1:1` midpoint comparison between a nucleus centroid and the nearest unanchored peak (artificially introducing a scalar `d_ac <= k * d_u` at `0.5x / 2x` moves synthetic `M2` `W_med` from `1.555` to `0.000` / `2.22`). `_K_DENS` is reused as the neighbor count in overlap-weighted axial scaling `w_z` (already counted once above as an open cliff), and the Dirichlet-Multinomial concentration in `_compute_gene_reliability` is queued for full multi-fixture sweep in `v0.6.0`.

## v0.6.0 Perturbation Audit (55 probes, 27 entries, `src_sha256 = cb92c9ff`)

- **Scope:** `55` isolated subprocess probes (`27` entries × `0.5× / 2×` + `base`) over `11` accuracy/calibration targets (`d1_f1`, `d2_f1`, `d2_sf`, `drop50_l12_f1`, `drop50_l12_rawM`, `hkh_f1`, `hlc_f1`, `low_depth_cyto_af`, `s4_bg`, `s4_f1`, `s5_ari`) and `5` adversarial nulls (incl. `N3_checker50_r8_s32` & `prior_pois_40k`).
- **Summary:** `0` null false positives across all `55/55` probes (`moved_sig = 44/54`, `moved_tgt = 36/54`). Inert probes (`moved_sig = False` on both sides): `fden_min`, `refresh_evict_p`, `refresh_prot`, `steiner_exp_cut`, `steiner_left_h` (all `0.0000`).
- **Net open `CLIFF/HEURISTIC` count: `22`** (`20` in `0.5.0` − `1` `a_np_cap_mult` [flattened `0.0431 -> 0.0071` via data-driven `max(A_nuc, median(A_nuc))` floor] + `3` [`rcell_mid_frac = 0.5` (`0.0396`), `cent_far_mass_mult = 1.0` (`0.0279`), `lepski_k_min = 12` (`0.0211`, promoted when perturbed across both spatial and type-aware Lepski)]). `sigma_surf_0 = 0.75` fell to `0.0187` (`< 0.02`) but stays `OPEN` until replaced by a derived rule. Counting the two derived multipliers exceeding `0.02` (`h_c_mult = 0.0702`, `d_ac_vs_du_mult = 0.0549`; `W_c_mult` fell to `0.0138`), the total is `24`.

| Constant | Max |Δ| | Driver | Null FP | Sig moved (lo, hi) | Classification |
|---|---:|---|---:|---|---|
| `W_c_mult` | 0.0138 | `lo.s5_ari:-0.0138` | 0 | [True, True] | DERIVED (`< 0.02`) |
| `_K_CAND` | 0.3727 | `lo.s5_ari:-0.3727` | 0 | [True, True] | CLIFF/HEURISTIC (open, prior) |
| `_K_REG_MAX` | 0.0012 | `lo.hkh_f1:-0.0012` | 0 | [True, True] | HARMLESS_FLAT |
| `_W_PRIOR_SIG` | 0.0068 | `lo.s4_bg:-0.0068` | 0 | [True, True] | HARMLESS_FLAT |
| `a_np_cap_mult` | 0.0071 | `hi.s5_ari:-0.0071` | 0 | [True, True] | HARMLESS_FLAT |
| `cent_far_mass_mult` | 0.0279 | `hi.s4_bg:-0.0279` | 0 | [True, True] | CLIFF/HEURISTIC (open, new) |
| `csr_pfg_min` | 0.0055 | `lo.s5_ari:-0.0055` | 0 | [True, True] | HARMLESS_FLAT |
| `d_ac_vs_du_mult` | 0.0549 | `lo.s4_bg:+0.0549` | 0 | [True, True] | DERIVED bisector (counted in 24) |
| `fden_min` | 0.0000 | `—` | 0 | [False, False] | HARMLESS_FLAT |
| `gl_order` | 0.0000 | `—` | 0 | [True, True] | HARMLESS_FLAT |
| `h_c_mult` | 0.0702 | `lo.s5_ari:-0.0702` | 0 | [True, True] | DERIVED (counted in 24) |
| `kde_min_p` | 0.0000 | `—` | 0 | [True, True] | HARMLESS_FLAT |
| `lepski_k_min` | 0.0211 | `lo.s5_ari:-0.0211` | 0 | [True, True] | CLIFF/HEURISTIC (open, promoted) |
| `p2_min_mass` | 0.0059 | `hi.s4_bg:-0.0059` | 0 | [True, True] | HARMLESS_FLAT |
| `q_lep_min_neff` | 0.0043 | `hi.hkh_f1:-0.0043` | 0 | [True, True] | HARMLESS_FLAT |
| `r2_floor` | 0.0056 | `lo.s5_ari:-0.0056` | 0 | [True, True] | HARMLESS_FLAT |
| `r_env_mult` | 0.0014 | `lo.low_depth_cyto_af:+0.0014` | 0 | [True, True] | HARMLESS_FLAT |
| `rcell_mid_frac` | 0.0396 | `hi.s4_bg:-0.0396` | 0 | [True, True] | CLIFF/HEURISTIC (open, new) |
| `refresh_dom_p` | 0.0101 | `hi.s5_ari:-0.0101` | 0 | [True, True] | HARMLESS_FLAT |
| `refresh_evict_p` | 0.0000 | `—` | 0 | [False, False] | HARMLESS_FLAT |
| `refresh_prot` | 0.0000 | `—` | 0 | [False, False] | HARMLESS_FLAT |
| `sigma_surf_0` | 0.0187 | `hi.hkh_f1:+0.0187` | 0 | [True, True] | CLIFF/HEURISTIC (stays open; `0.0187` on `0.6.0`) |
| `steiner_bisect_steps` | 0.0000 | `—` | 0 | [True, True] | HARMLESS_FLAT |
| `steiner_exp_cut` | 0.0000 | `—` | 0 | [False, False] | HARMLESS_FLAT |
| `steiner_left_h` | 0.0000 | `—` | 0 | [False, False] | HARMLESS_FLAT |
| `steiner_right_h` | 0.0000 | `—` | 0 | [True, True] | HARMLESS_FLAT |
| `surface_offset` | 0.1391 | `hi.s4_bg:-0.1391` | 0 | [True, True] | CLIFF/HEURISTIC (open, prior) |

## 7. v0.7.0 Re-Sweep (`57` Probes: `28` Entries × `0.5× / 2.0×` + `base`, `base_src_sha256 = be94aec32308e7ef...`)

- **Zero new heuristic constants added in `v0.7.0`:** Signal-weighted `O(n)` quickselect `_wquant_1d` (base-case cutoff `64` is `INFRA/TILE`; `1e-12`, `1e-9`, `1e-6` positive-sum/scale checks are `INFRA/GUARD` numerical guards), `s_eff_i`-weighted background pools, cell-vs-cell KDE (`kdefg_max = 0.0`, deleting `kde0`), and regional background scaling `(lam_meso_i / lam_ref) ** r_dens` introduce zero empirical tuning literals.
- **Full 57-probe sweep (`0` null FPs, `moved_sig = 45/56`, `moved_tgt > 1e-4 = 40/56`, `>= 0.002 = 27/56`, `base_src_sha256` stamped in every probe JSON):**
  - **22 open `CLIFF/HEURISTIC` constants (unchanged from `v0.6.0`):** `_K_CAND` (`0.1878`, `lo.s5_ari`), `_SURFACE_OFFSET` (`0.1355`, `hi.s4_bg`), `rcell_mid_frac = 0.5` (`0.0374`, `hi.s4_bg`), `sigma_surf_0 = 0.75` (`0.0347`, `hi.s4_bg`), `cent_far_mass_mult = 1.0` (`0.0239`, `hi.s4_bg`), `lepski_k_min = 12` (`0.0179`, `lo.s5_ari` — fell below `0.02` in `v0.7.0`, kept `OPEN` per standing rule because its rule was unchanged), plus the 16 inherited open cliffs from `v0.3.0`.
  - **3 derived multipliers (`>= 0.02` when perturbed `0.5×/2×`, no empirical literal):** `d_ac_vs_du_mult` (`0.0549`, equidistant Voronoi midpoint), `h_c_mult` (`0.0453`, Steiner half-width), and newly probed `lbg_meso_rdens_exp` (`0.0378`, `hi.s4_bg`, regional background shrinkage exponent matching `log_lam_hat`'s `r_dens`). Total open cliffs: **22** (**25** counting the three derived multipliers).
  - **Flat/unchanged (`< 0.02`):** `refresh_dom_p` (`0.0182`), `a_np_cap_mult` (`0.0127`, stays delisted), `W_c_mult` (`0.0113`), `_W_PRIOR_SIG` (`0.0059`), `p2_min_mass` (`0.0059`), `q_lep_min_neff` (`0.0040`), `r2_floor` (`0.0012`), `_K_REG_MAX` (`0.0010`), `csr_pfg_min` (`0.0007`), `kde_min_p` (`0.0005`), all 5 quadrature/bisection constants (`<= 0.0005`), `r_env_mult` (`0.0002`), `fden_min`/`refresh_evict_p`/`refresh_prot` (`0.0000`).


## v0.10.0 R2 Full 59-Probe All-11-Key Verification Sweep (`src_sha256 = 23d238f9653625db199b7ff0919019e53ea1b082e3baa49564e76be42397fa83`)

- **Zero new empirical constants added in `v0.10.0`:** Smooth `(1 / k_d) ** (1 - kappa_prior)` KDE interpolation, unique-site Poisson-debiased NCV bilateral NMS (reusing `nn_m`), `(1 - beta_g) * p_bg + beta_g * p_global` blending, and signal-weighted `rho_raw` introduce zero new tunable literals.
- **Full 59-probe sweep across ALL 11 recorded probe metrics (`0` null false positives):** Re-swept all 28 base constants + PR #9's `SEAM_UNCLAIMED_FRAC = 0.5` (`0.25 / 1.0`, `tiling.py`) directly on `v0.10.0` (`src_sha256 = 23d238f9653625db199b7ff0919019e53ea1b082e3baa49564e76be42397fa83`), computing `max |delta|` over all 11 recorded metrics (`d1_f1`, `d2_f1`, `d2_sf`, `drop50_l12_f1`, `drop50_l12_rawM`, `hkh_f1`, `hlc_f1`, `low_depth_cyto_af`, `s4_bg`, `s4_f1`, `s5_ari`). Nine constants exceed `0.02`:
  - `_K_CAND = 10` (`src/septum/solver.py:60`): max delta `0.1733` (`s5_ari`) — open empirical cliff
  - `surface_offset = 1.0`: max delta `0.1274` (`s4_bg`) — open empirical cliff
  - `h_c_mult = 1.0` *(derived `sqrt(pi/2)` multiplier)*: max delta `0.0769` (`hkh_f1`) — derived multiplier
  - `d_ac_vs_du_mult = 1.0` *(exact Voronoi bisector `d_ac <= d_u`)*: max delta `0.0540` (`s4_bg`) — derived multiplier
  - `rcell_mid_frac = 0.5`: max delta `0.0414` (`s4_bg`) — open empirical cliff
  - `lbg_meso_rdens_exp = 1.0` *(exact `r_dens` exponent)*: max delta `0.0401` (`s4_bg`) — derived multiplier
  - `sigma_surf_0 = 0.75`: max delta `0.0401` (`s4_bg`) — open empirical cliff
  - `cent_far_mass_mult = 1.0` *(far-centroid `1.0 * mass` threshold)*: max delta `0.0279` (`s4_bg`) — open empirical cliff
  - `refresh_dom_p = 0.25` *(candidate-refresh dominance floor in `src/septum/_core.cpp:583` & `src/septum/reference.py:169`)*: max delta `0.0212` (`s5_ari`) — **newly promoted to open empirical cliff #23** (in `v0.7.0`'s 11-key sweep, `refresh_dom_p = 0.25` measured `0.0182` on `s5_ari`; in `v0.10.0` it moved slightly to `0.0212`, crossing `0.02`).
- **PR #9 constant (`tiling.py`):** `SEAM_UNCLAIMED_FRAC = 0.5` (`0.25 / 1.0`) is **`NOT_ASSESSED_ON_UNTILED_C3`** (both probes return `0.0000` because tiling only activates above `N > 1,500,000` and does not run on this untiled panel; at `1.0` seam recovery is disabled and 5 of PR #9's tiled unit tests fail, while at `0.25` all pass; relative to PyPI `0.7.0` `3d8684e3`, PR #9 introduces this constant).
- **Open empirical cliff count:** **23** (16 inherited from earlier C3 sweeps and not re-swept in `v0.10.0`, 5 re-swept here at `>= 0.02` [plus 1 previously open re-swept constant `lepski_k_min` at `0.0174` kept open], plus pre-existing `refresh_dom_p = 0.25` crossing `0.02` from `0.0182` to `0.0212` on `s5_ari`; `0` new constants relative to `main` `3c9e2a7f`; **26** counting the three derived multipliers `h_c_mult`, `d_ac_vs_du_mult`, `lbg_meso_rdens_exp`; `SEAM_UNCLAIMED_FRAC = 0.5` marked `NOT_ASSESSED_ON_UNTILED_C3`).


## Re-Verification in v0.11.0 (73-Probe All-14-Key Sweep Over `285976d7`)

- **Provenance:** 73 isolated probes (`base` + 36 perturbation pairs) stamped with exact `v0.11.0` `src_sha256` (`ca32c42af93ae7d4fc3ad07c4dacc5cc292aa867176d34f191f507bf271a6bb7`), `0 / 73` null false positives across uniform 2D/3D and on-transcript nulls, evaluated across all **14** recorded probe metrics (`d1_f1`, `d2_f1`, `d2_sf`, `drop50_l12_f1`, `drop50_l12_rawM`, `g2000_hw_f1`, `hkh_f1`, `hlc_f1`, `low_depth_cyto_af`, `s4_bg`, `s4_f1`, `s5_ari`, `syn_600_f1`, `syn_2000_f1`).
- **Retired constants:** `_PROBE_TARGET = 4000` (previously open cliff #9) and `_K_MESO_MAX` are completely removed from `src/septum/solver.py`.
- **Newly swept / promoted literals in v0.11.0:**
  - `_M_MAX_CAP = 8000` (`4000 / 16000`): `max |Δ| = 0.1026` on `syn_2000_f1` (promoted to open empirical `CLIFF/HEURISTIC` on `syn_2000_f1`).
  - `oct_ratio = 4` (`2 / 8`, 2D radius-doubling area thinning $2^d = 4$): `max |Δ| = 0.1049` on `syn_2000_f1` — tracked honestly as a derived geometric multiplier (`>= 0.02` on `syn_2000_f1`).
  - `hw_n_eff_floor = 2.0` (`1.0 / 4.0`, floor inside `z_crit_hw = sqrt(2 ln max(2.0, n_pr / _K_ANC))` active for `n_pr <= 128`): `max |Δ| = 0.0000` on the locked large-tissue 14-key C3 panel, **`0.21` F1 cliff on 100-cell 12-tx/cell planted tissue (`0.292 / 0.239 / 0.025`) and `192 / 56 / 0` false cells on 32-fake-nucleus 1.5 tx/µm² duplicate nulls** — tracked openly as **open empirical cliff #24** (`CLIFF/HEURISTIC`).
  - `sig_w_rel_floor = 1e-3` (`5e-4 / 2e-3`, relative signal-weight query filter `sig_w > 1e-3 * max(sig_w)`): `max |Δ| = 0.0025` on `d2_sf` (`HARMLESS_FLAT`).
  - `oct_stitch_fac = 1.05` (`1.00 / 1.10`, monotone deduplication factor in multi-octave `h_pre` stitching): `max |Δ| = 0.0000` (`HARMLESS_FLAT`).
  - `_K_ANC = 64` (`32 / 128`, already open cliff #6, also used in `z_crit_hw`): `max |Δ| = 0.1335` on `s5_ari`.
  - `refresh_dom_p = 0.25` (`_core.cpp`/`reference.py`): `max |Δ| = 0.0128` on `s5_ari` (below 0.02 in 0.11.0; retained conservatively on the historical open cliff list).
  - `SEAM_UNCLAIMED_FRAC = 0.5` (`tiling.py`, PR #9): `NOT_ASSESSED` on untiled C3 (`1.0` fails 5 PR #9 tiled tests; `0.25` passes all).
  - `hw_gene_cap = 1024` (`solver.py`, active only when both `nc > 1024` and `ng > 1024`): `NOT_ASSESSED` (`g2000_hw_f1 = 0.0` across all 3 probes because the synthetic 20-tx/cell fixture was below nuclear prior detection; cap branch was not exercised).
- **Verified `>= 0.02` constants in this 73-probe 14-key sweep (7 empirical + 4 derived = 11):**
  - **Re-swept empirical cliffs (`7`):** `_K_CAND = 10` (0.1685 on `s5_ari`), `K_ANC = 64` (0.1335 on `s5_ari`), `surface_offset = 1.0` (0.1274 on `s4_bg`), `m_max_cap = 8000` (0.1026 on `syn_2000_f1`), `rcell_mid_frac = 0.5` (0.0414 on `s4_bg`), `sigma_surf_0 = 0.75` (0.0401 on `s4_bg`), `cent_far_mass_mult = 1.0` (0.0279 on `s4_bg`).
  - **Derived multipliers (`4`):** `oct_ratio = 4` (0.1049 on `syn_2000_f1`), `h_c_mult = 1.0` (0.0806 on `hkh_f1`), `d_ac_vs_du_mult = 1.0` (0.0540 on `s4_bg`), `lbg_meso_rdens_exp = 1.0` (0.0401 on `s4_bg`).
- **Updated open cliff tally (v0.11.0):** **24 open empirical cliffs** (`28` counting the 4 derived multipliers `h_c_mult = 1.0`, `d_ac_vs_du_mult = 1.0`, `lbg_meso_rdens_exp = 1.0`, `oct_ratio = 4` that exceed 0.02; `_PROBE_TARGET` retired `-1`, `_K_MESO_MAX` removed, `_M_MAX_CAP` promoted `+1`, `hw_n_eff_floor = 2.0` added `+1`, `sig_w_rel_floor = 1e-3` & `oct_stitch_fac = 1.05` `HARMLESS_FLAT`; `SEAM_UNCLAIMED_FRAC = 0.5` and `hw_gene_cap = 1024` `NOT_ASSESSED`).

## 8. Version 0.12.0 Update: Blind 2D Stain Registration (`src/septum/stainmap.py`, `src/septum/_core.cpp`)

Core solver constants in `solver.py`, `tiling.py`, `reference.py`, `cuda_backend.py`, and pre-existing `_core.cpp` kernels are 100% unchanged from `v0.11.0`. All 31 dimensionless architectural constants, derived unit-normal bounds, and discrete boundary rules of `stainmap.py` (all lengths measured in fractions of data-derived `nuclear_radius`, all MDL prices logarithms of choice counts) were audited at `0.5x / 2.0x` across three weak windows (`D2_ovary_tiny_mm`, `D4_pancreas_roi`, `xenium_hkidney_cancer_roi` — `0.0%` false moves, `>= 96.6%` halves, `>= 98.6%` turned across all 58 perturbations) AND stress-swept on fresh weak pancreas (`D4__freshB`):

| Constant (`stainmap.py` / `_core.cpp`) | Value | Class | Sound / Null False Moves | Stress Effect (`D4__freshB` / weak tissue) |
|---|---:|---|---:|---|
| `stain_SIDE` (`SIDE = 4 * FINE`) | `16` (`4 r`) | `CLIFF/HEURISTIC` (#25) | `0.0%` | Halving/doubling drops weak-pancreas halves recall (`99.1% -> 48% / 0%`, verdict `"cannot tell"`); zero false moves. |
| `stain_REACH` (`REACH = 16 * FINE`) | `64` (`16 r`) | `CLIFF/HEURISTIC` (#26) | `0.0%` | Halving (`8 r`) drops weak-pancreas halves/turned recall (`0% / 11%`, verdict `"cannot tell"`); zero false moves. |
| `stain_tail_percentiles` (`_stands_out`) | `(0.90, 0.99)` | `CLIFF/HEURISTIC` (#27) | `0.0%` | Moving to `(0.95, 0.995)` can cause a turned weak pancreas (`D4__freshB`) to return `"sound"` with only ~10% right (`0%` false moves on nulls; live halves stayed `0.9818` vs `0.9768`). |
| `stain_local_mean_width` (`_even` blur) | `16` (`1 sq`) | `CLIFF/HEURISTIC` (#28) | `0.0%` | Doubling (`2 sq`) can drop weak-pancreas turned recall (`0%` false moves; live halves on `D4__freshB` stayed `0.9867` vs `0.9768`). |
| `_MAX_FIRST_SCAN` (`_first_places`) | `16` | `CLIFF/HEURISTIC` (#29) | `0.0%` | Halving to `8` fails on `64x` real-radius random-nuclei noise (seeds 31 & 35); removing the cap causes `5–10x` slowdown on hopeless whole slides (`221 s` on `10.6M` lung vs `47 s` at `16`). |
| `_MAX_FIRST_PARTS` (`_first_places`) | `4` | `HARMLESS_FLAT` (full-depth) | `0.0%` | Flat at `1 / 2 / 4 / 8` across full-depth weak windows; halving can lose a planted shift on `15%`-thinned ovary (`0.0%` false moves). |
| Unit-normal 90th-to-99th quantile gap floor (`_STD_Q99_Q90 = ndtri(0.99) - ndtri(0.90)` in `_stands_out`, replacing `1e-12`) | `1.044792` | `DERIVED` (standard normal) | `0.0%` | Exact `N(0, 1)` 90th-to-99th quantile gap for the unit-variance score map; prevents discrete sparse-tile `b - a -> 0` blowups (drops 1–3% thinned false `"sound"` `16/264 -> 0/192`, `0` shift-recall loss). |
| Discrete search-box rim exclusion (`max(abs(dx), abs(dy)) >= REACH - 1` in `_stands_out` & `_settle`) | `1 px` (`0.25 r` rim) | `DERIVED` (boundary) | `0.0%` | Excludes maxima pinned to the outer 1-pixel rim of the discrete `[-REACH, +REACH]` FFT box (`>= 15.75 r` on either axis), curing edge-pinned moves at 16–24 r. |
| Remaining 23 dimensionless constants (`FINE=4`, `EVERY=2`, `GROUP=8`, `SMALL=128`, `STEP=ln(2.638)`, `BINS=128`, `H_BINS=2048`, `covered=0.02`, `rcond=0.05`, `20000` radius subsample, `6.0` radius spacing multiple, `0.5 r` merge tolerance, MDL `ln(S)`/`ln(m)` prices, zero-guard tolerances) | — | `HARMLESS_FLAT` / `DERIVED` | `0.0%` | Flat across full-depth `0.5x / 2.0x` sweeps (`>= 96.6%` halves, `>= 98.6%` turned, `0.0%` false moves); halving the `6.0` spacing multiple or doubling the `0.5 r` tolerance can lose a planted shift on `15%`-thinned ovary (`0.0%` false moves). |

- **Updated open cliff tally (v0.12.0):** **29 open empirical cliffs** (**33** counting the 4 derived multipliers `h_c_mult = 1.0`, `d_ac_vs_du_mult = 1.0`, `lbg_meso_rdens_exp = 1.0`, `oct_ratio = 4`): 24 unchanged core-solver cliffs from `v0.11.0` plus 5 recall/scan cliffs in `stainmap.py` (`stain_SIDE`, `stain_REACH`, `stain_tail_percentiles`, `stain_local_mean_width`, `_MAX_FIRST_SCAN = 16`; `0.0%` false moves across every perturbation).
