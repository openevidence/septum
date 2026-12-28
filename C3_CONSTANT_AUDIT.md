# C3 Adversarial Constant-Cliff Audit — SEPTUM 0.23.0

Version 0.15.0 replaced the legacy multi-stage iterative solver (`24` core open empirical cliffs + `5` stain-registration cliffs = `29` total in `0.13.0`) with the unified C++20 spatial-field core (`src/septum/_core.cpp`, `src/septum/solver.py`, pure-NumPy twin `src/septum/reference.py`), cutting open empirical cliffs from **29 to 9** (**4** core solver + **5** preserved `stainmap.py` cliffs). Version 0.22.0 adds **1** new sensitive guided-reach constant (`DOUBT = 4.0`, classified openly below as **OPEN CLIFF #5** via live `0.5x / 2.0x` perturbation sweep), bringing the audited total to **10 open empirical cliffs** (**5** core solver + **5** preserved `stainmap.py` cliffs).

Every active numeric literal in `src/septum/solver.py` and `src/septum/_core.cpp` is classified below with programmatically verified line citations and live `0.5x / 2.0x` perturbation sweeps (`0` false calls across all null controls).

## 1. Live `0.5x / 2.0x` Perturbation Sweep — Core Spatial-Field Constants (`src/septum/solver.py`)

Base `0.15.0` stain-free scores: CosMx L12 FOV 1 SF `fg_ARI` = 0.6012, Xenium healthy kidney SF `fg_ARI` = 0.5415, deep 1,500-tx/cell ARI = 0.9992, 40k Poisson null = 0, 15 µm smoothed kidney null = 0.

| Constant (`solver.py`) | Value | Perturbations | CosMx SF `fg_ARI` | Xenium SF `fg_ARI` | Deep 1500-tx ARI | 40k / Smooth15 Null | Classification |
|---|---:|---|---:|---:|---:|---:|---|
| `MU` (line 39) | `2.63815853` | `0.5x / 2.0x` | 0.0222 / 0.6015 | 0.0369 / 0.5415 | 0.9992 / 0.9992 | 0 / 0 | `DERIVED` (square-lattice SAW connective constant; halving drops `log(MU)` 3.5x to `0.277`) |
| `SHARED` (line 40) | `4.0 / 3.0` | `0.5x / 2.0x` | 0.6010 / 0.6014 | 0.5399 / 0.5403 | 0.9991 / 0.9991 | 0 / 0 | `DERIVED / HARMLESS_FLAT` |
| `2.0 * log(M)` (lines 468, 555, 1171, 1320, 1364) | `2.0` | `1.0 / 4.0` | 0.6012 / 0.6007 | 0.5404 / 0.5403 | 0.9992 / 0.9991 | 0 / 0 | `DERIVED / HARMLESS_FLAT` (union bound over `M^2` component shapes) |
| `RING` (line 37) | `3` | `2 / 6` (`0.67x / 2x`) | 0.5874 / 0.4645 | 0.5071 / 0.4871 | 0.9993 / 0.9989 | 0 / 0 | **OPEN CLIFF #4** (`-13.67 pp` CosMx / `-5.44 pp` Xenium at `2x` when ±6s spans neighboring cells) |
| `2.01 * first` (lines 763, 767) | `2.01` | octave boundary | — | — | rescues 1500–3000 tx/cell via `_apart` | 0 / 0 | **OPEN CLIFF #1** (first-octave vs. standing-apart hill-pass boundary) |
| `POPULATION` (line 45) | `16` | `8 / 32` | 0.6012 / 0.6012 | 0.5415 / 0.5415 | 0.9992 / 0.9992 | 0 / 0 | **OPEN CLIFF #2** (hard floor of 16 equal-mass cells for small tissues) |
| `0.5` pass height (`_core.cpp`) | `0.5` | saddle ratio | — | — | standing-apart hill threshold | 0 / 0 | **OPEN CLIFF #3** (inter-hill saddle height `< 0.5` of lower peak) |
| `DOUBT` (line 44) | `4.0` | `1.0 / 2.0 / 4.0 / 8.0` | guided (see 1b) | guided (see 1b) | guided (see 1b) | 0 / 0 | **OPEN CLIFF #5** (`CLIFF/HEURISTIC`: minimax log-scale reach uncertainty factor; target for canonicalization) |
| `COARSE` (line 33) | `2` | `1 / 4` | 0.5909 / 0.6010 | 0.5432 / 0.5408 | 0.9991 / 0.9992 | 0 / 0 | `INFRA / GRID` |
| `FINE` (line 34) | `4` | `2 / 8` | 0.6018 / 0.6014 | 0.5359 / 0.5421 | 0.9991 / 0.9991 | 0 / 0 | `HARMLESS_FLAT` |
| `GRID` (line 36) | `2` | `1 / 4` | 0.5729 / 0.6002 | 0.5395 / 0.5386 | 0.9993 / 0.9991 | 0 / 0 | `INFRA / GRID` |
| `BLOCK` (line 38) | `2` | `1 / 4` | 0.6025 / 0.6007 | 0.5415 / 0.5412 | 0.9992 / 0.9992 | 0 / 0 | `HARMLESS_FLAT` |
| `STEP` (line 35) | `2 ** 0.25` | `0.5 / 0.125` oct | 0.6013 / 0.6008 | 0.5397 / 0.5384 | 0.9991 / 0.9991 | 0 / 0 | `INFRA / GRID` |
| `RATES` (line 41) | 9 rates (`0.55..0.95`) | 4 / 18 rates | 0.6001 / 0.6014 | 0.5394 / 0.5428 | 0.9991 / 0.9992 | 0 / 0 | `INFRA / GRID` |
| `TIGHT` (line 47) | `1e-3` | `0.5x / 2.0x` | EM tol | EM tol | EM tol | 0 / 0 | `INFRA / NUMERICAL` (fixed-point EM stopping tolerance in `two_phases.hpp`) |
| `2^(1/6)` / `2^(1/7)` (line 633) | `6.0` / `7.0` | exact dim | derived | derived | derived | 0 / 0 | `DERIVED` (dimensional-analysis exponent compensating 50% moat-stripe thinning: `s^4 * s^d`) |
| `1048576.0` (line 952) | `2^20` | exact quant | fixed-point | fixed-point | fixed-point | 0 / 0 | `INFRA / NUMERICAL` (order-invariant fixed-point quantization of `_own_share`) |

### 1b. Live `0.5x / 2.0x` Perturbation Sweep for `DOUBT = 4.0` (`solver.py` line 44)

| Guided Cohort (`cyto_F1_1to1 / fg_ARI`, reach µm) | `D = 1.0` (off) | `D = 2.0` (`0.5x`) | **`D = 4.0` (`1x`)** | `D = 8.0` (`2x`) |
|---|---:|---:|---:|---:|
| CosMx 3-slide Mean | 0.6453 / 0.0169 (1.37) | 0.6681 / 0.0252 (1.57) | **0.6696 / 0.0825** (2.34) | 0.6168 / 0.3483 (4.54) |
| MERSCOPE 7M | 0.9006 / 0.4663 (6.20) | 0.9097 / 0.6997 (7.08) | **0.9094 / 0.9341** (12.39) | 0.8956 / 0.9367 (24.78) |
| MERSCOPE 7C | 0.8886 / 0.0936 (5.82) | 0.8886 / 0.0936 (5.82) | **0.9041 / 0.8980** (10.39) | 0.8838 / 0.9260 (20.37) |
| Mouse Brain 3 dev tiles | 0.7407 / 0.2099 (2.85) | 0.7444 / 0.2272 (2.99) | **0.7438 / 0.3364** (3.51) | 0.6801 / 0.8338 (6.50) |
| Ovary Shallow-10 dev tiles | 0.7754 / 0.1116 (2.68) | 0.7811 / 0.1493 (2.91) | **0.7700 / 0.6083** (4.52) | 0.7013 / 0.9287 (8.85) |
| MERFISH Mouse Ileum | 0.2699 / 0.0248 (1.82) | 0.2726 / 0.0363 (2.18) | **0.2763 / 0.1321** (3.63) | 0.2721 / 0.5217 (7.09) |

Halving `DOUBT` to `2.0` drops MERSCOPE 7C fg ARI by `-80.4 pp` and Ovary Shallow-10 fg ARI by `-45.9 pp`; doubling `DOUBT` to `8.0` drops CosMx F1 by `-5.3 pp`, Mouse Brain by `-6.4 pp`, and Ovary Shallow-10 by `-6.9 pp`. `DOUBT = 4.0` is therefore tracked honestly as **OPEN CLIFF #5** (`CLIFF/HEURISTIC`) rather than `HARMLESS_FLAT`.

## 2. Infrastructure, Numerical Guard, and Export Constants (`INFRA / NUMERICAL`)

- `NAT = 1000` (line 42), `PART = 64` (`_core.cpp`), `_WEIGHT_SCALE = 256.0`, `1048576.0` (`2^20`, line 952): fixed-point integer quantization for exact max-flow, subpixel deposition, optional weights, and order-invariant `_own_share`.
- `FAR = 4096` (line 43), tile sizes `32` / `64` / `256`, and `64 MiB` concurrent 3D `climb_forest` scratch budget (`field_accel.hpp`): cache-tiled streaming and memory-bound infrastructure constants (100% output-invariant).
- `5.0 * sig` Gaussian kernel truncation (`solver.py`), `16` iterations & `0.95..1.05` convergence band in `_spacing_and_dense_mask`, `5 / 95` robust inter-percentile span initialization, `1e-9` / `1e-30` zero-division guards.

## 3. Preserved Open Empirical Cliffs in `stainmap.py` (Unchanged from `0.12.0` / `0.13.0`)

Five open empirical cliffs remain in `src/septum/stainmap.py` (`locate_stain` / `relabel_stain`, byte-identical to `0.12.0` and `0.13.0`; audited across 58 `0.5x / 2.0x` perturbations with `0.0%` false moves on sound/null slides):

| Constant (`src/septum/stainmap.py`) | Value | Classification | Role & Stress Sensitivity |
|---|---:|---|---|
| `SIDE` (`4 * FINE`, line 37) | `16` (`4 r`) | **OPEN CLIFF #6** | Smallest voting square side (`4` nuclear radii); halving/doubling drops weak-pancreas halves recall (`99.1% -> 48% / 0%`, verdict `"cannot tell"`), `0.0%` false moves. |
| `REACH` (`16 * FINE`, line 38) | `64` (`16 r`) | **OPEN CLIFF #7** | FFT displacement search radius (`16` nuclear radii); halving (`8 r`) drops weak-pancreas halves/turned recall (`0% / 11%`), `0.0%` false moves. |
| `_stands_out` tail quantiles (line 314) | `(0.90, 0.99)` | **OPEN CLIFF #8** | Upper-tail quantiles of the score map; shifting to `(0.95, 0.995)` can cause a turned weak pancreas to return `"sound"` with ~10% right (`0.0%` false moves on nulls). |
| `_even` local-mean blur width (`SIDE`, lines 228–229) | `16` (`1 sq`) | **OPEN CLIFF #9** | Local mean/variance smoothing width (`1` voting square); doubling (`2 sq`) can drop weak-pancreas turned recall (`0.0%` false moves). |
| `_MAX_FIRST_SCAN` (`_first_places`, lines 59, 505) | `16` | **OPEN CLIFF #10** | Candidate tiles scanned per scale in descending `says` order; halving to `8` misses `64x` random-nuclei noise seeds, while removing it slows hopeless whole slides `5–10x`. |

**Total open empirical cliffs in SEPTUM 0.23.0: 10** (5 core solver + 5 stain-registration; down from 29 in 0.13.0; v0.22.0 adds 1 sensitive guided-reach constant `DOUBT = 4.0` [reusing literal `4.0`, tracked above as **OPEN CLIFF #5**] plus `1048576.0` [`2^20` exact fixed-point rounding, `INFRA/NUMERICAL`] and the `64 MiB` concurrent 3D `climb_forest` scratch cap [`INFRA/TILE`]).

### 1c. Version `0.23.0` Complete Literal & Perturbation Audit

- **`src/septum/solver.py` distinct AST numeric literals (`v0.22.0 -> v0.23.0`):** `38 -> 38` (**0 added distinct literals `[]`**). Reused existing dimensionless literals in `v0.23.0` are strictly derived or numerical (`0.5` inner-core radius / `2.0 * p_self - 1.0` majority self-label excess in `_spatial_disk_nuclear_votes`, `2.0` uniform 2D disk radius factor `R^2 = 2 * mean(d^2)` and `5.0 / 3.0` uniform 3D ball radius factor `R^2 = (5/3) * mean(d^2)`, `256.0` coarse grid divisor, `64` site cap), verified flat under `0.5x / 2x` perturbations (core radius `0.25/0.5/1.0` and floor `0.25/0.5/0.75` yield identical `0.7905` / `772` cells on 1/10-depth Xenium kidney cancer and `0` leaks on 7 µm blurred Xenium lung/kidney cancer).
- **`src/septum/field_accel.hpp` & `src/septum/reference.py` (`missed_fit` & `nuclear_tops`):** Add 13 numerical/quadrature literals (`1e-300, 1e-12, 1e-9, 1e-6, 1e-3, 5.0, 6.0, 20.0, 21, 30.0, 50, 100, 1e9`), all classified `INFRA / NUMERICAL` or `INFRA / GRID` (ridge `1e-3`, logit clip `5.0`/`30.0`, Newton iteration/line-search limits `50`/`100`, 20-point occupancy quadrature grid `q = 1/20..1` with exact Bayesian 50/50 point-null prior `-log(19)` on `q < 1`). Live `0.5x / 2x` sweeps confirm ridge (`5e-4/1e-3/2e-3`), logit clip (`2.5/5.0/10.0`), and iteration budgets (`25/50`, `50/100`, `100/200`) are 100% identical to 4 decimals, and `qgrid` (`10/20/40`) converges smoothly (`half 0.3993 / 0.3941 / 0.3904`, `full 0.6446` identical).
- **Total open empirical cliffs in SEPTUM 0.23.0:** **10** (unchanged from 0.22.0: 5 core solver `#1 2.01`, `#2 POPULATION = 16`, `#3 0.5` pass height, `#4 RING = 3`, `#5 DOUBT = 4.0`, plus 5 preserved `stainmap.py` cliffs `#6–#10`).
