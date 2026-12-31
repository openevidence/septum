# C3 Adversarial Constant-Cliff Audit — SEPTUM 0.28.1

Version 0.15.0 replaced the legacy multi-stage iterative solver (`24` core open empirical cliffs + `5` stain-registration cliffs = `29` total in `0.13.0`) with the unified C++20 spatial-field core (`src/septum/_core.cpp`, `src/septum/solver.py`, pure-NumPy twin `src/septum/reference.py`), cutting open empirical cliffs from **29 to 9** (**4** core solver + **5** `stainmap.py` cliffs). Version 0.22.0 added **1** sensitive guided-reach constant (`DOUBT = 4.0`, **OPEN CLIFF #5** -> **10** total), preserved unchanged in 0.23.0. Version 0.24.0 transparently tracks **2** additional non-flat guided reach/posterior design choices (`1 * log(n)` density-fall certainty and `1/2` midway posterior interpolation -> **12 open empirical constants total**: **7** core solver + **5** `stainmap.py`), while verifying `(0.1, 0.9)` (`solver.py`) and `1.5` (`stainmap.py`) as `HARMLESS_FLAT` under `0.5x / 2.0x` perturbation.

Every active numeric literal in `src/septum/solver.py`, `src/septum/stainmap.py`, and `src/septum/_core.cpp` is classified below with line numbers of the version each section is about (those of `0.28.1` stand at the end of section 1j) and live `0.5x / 2.0x` perturbation sweeps (`0` false calls across all null controls).

## 1. Live `0.5x / 2.0x` Perturbation Sweep — Core Spatial-Field Constants (`src/septum/solver.py`)

Base `0.15.0` stain-free scores: CosMx L12 FOV 1 SF `fg_ARI` = 0.6012, Xenium healthy kidney SF `fg_ARI` = 0.5415, deep 1,500-tx/cell ARI = 0.9992, 40k Poisson null = 0, 15 µm smoothed kidney null = 0.

| Constant (`solver.py`) | Value | Perturbations | CosMx SF `fg_ARI` | Xenium SF `fg_ARI` | Deep 1500-tx ARI | 40k / Smooth15 Null | Classification |
|---|---:|---|---:|---:|---:|---:|---|
| `MU` (line 40) | `2.63815853` | `0.5x / 2.0x` | 0.0222 / 0.6015 | 0.0369 / 0.5415 | 0.9992 / 0.9992 | 0 / 0 | `DERIVED` (square-lattice SAW connective constant; halving drops `log(MU)` 3.5x to `0.277`) |
| `SHARED` (line 41) | `4.0 / 3.0` | `0.5x / 2.0x` | 0.6010 / 0.6014 | 0.5399 / 0.5403 | 0.9991 / 0.9991 | 0 / 0 | `DERIVED / HARMLESS_FLAT` |
| `2.0 * log(M)` (lines 500, 587, 792, 1382, 1586, 1630) | `2.0` | `1.0 / 4.0` | 0.6012 / 0.6007 | 0.5404 / 0.5403 | 0.9992 / 0.9991 | 0 / 0 | `DERIVED / HARMLESS_FLAT` (union bound over `M^2` component shapes) |
| `RING` (line 38) | `3` | `2 / 6` (`0.67x / 2x`) | 0.5874 / 0.4645 | 0.5071 / 0.4871 | 0.9993 / 0.9989 | 0 / 0 | **OPEN CLIFF #4** (`-13.67 pp` CosMx / `-5.44 pp` Xenium at `2x` when ±6s spans neighboring cells) |
| `k <= 4` 1-octave boundary (lines 963, 965) | `4` rungs (`2.0x`) | octave boundary | — | — | rescues 1500–3000 tx/cell via `_apart` | 0 / 0 | **OPEN CLIFF #1** (first-octave vs. standing-apart hill-pass boundary) |
| `POPULATION` (line 46) | `16` | `8 / 32` | 0.6012 / 0.6012 | 0.5415 / 0.5415 | 0.9992 / 0.9992 | 0 / 0 | **OPEN CLIFF #2** (hard floor of 16 equal-mass cells for small tissues) |
| `0.5` pass height (`_core.cpp`) | `0.5` | saddle ratio | — | — | standing-apart hill threshold | 0 / 0 | **OPEN CLIFF #3** (inter-hill saddle height `< 0.5` of lower peak) |
| `DOUBT` (line 45) | `4.0` | `1.0 / 2.0 / 4.0 / 8.0` | guided (see 1b) | guided (see 1b) | guided (see 1b) | 0 / 0 | **OPEN CLIFF #5** (`CLIFF/HEURISTIC`: minimax log-scale reach uncertainty factor; target for canonicalization) |
| `COARSE` (line 34) | `2` | `1 / 4` | 0.5909 / 0.6010 | 0.5432 / 0.5408 | 0.9991 / 0.9992 | 0 / 0 | `INFRA / GRID` |
| `FINE` (line 35) | `4` | `2 / 8` | 0.6018 / 0.6014 | 0.5359 / 0.5421 | 0.9991 / 0.9991 | 0 / 0 | `HARMLESS_FLAT` |
| `GRID` (line 37) | `2` | `1 / 4` | 0.5729 / 0.6002 | 0.5395 / 0.5386 | 0.9993 / 0.9991 | 0 / 0 | `INFRA / GRID` |
| `BLOCK` (line 39) | `2` | `1 / 4` | 0.6025 / 0.6007 | 0.5415 / 0.5412 | 0.9992 / 0.9992 | 0 / 0 | `HARMLESS_FLAT` |
| `STEP` (line 36) | `2 ** 0.25` | `0.5 / 0.125` oct | 0.6013 / 0.6008 | 0.5397 / 0.5384 | 0.9991 / 0.9991 | 0 / 0 | `INFRA / GRID` |
| `RATES` (line 42) | 9 rates (`0.55..0.95`) | 4 / 18 rates | 0.6001 / 0.6014 | 0.5394 / 0.5428 | 0.9991 / 0.9992 | 0 / 0 | `INFRA / GRID` |
| `TIGHT` (line 49) | `1e-3` | `0.5x / 2.0x` | EM tol | EM tol | EM tol | 0 / 0 | `INFRA / NUMERICAL` (fixed-point EM stopping tolerance in `two_phases.hpp`) |
| `2^(1/6)` / `2^(1/7)` (line 667) | `6.0` / `7.0` | exact dim | derived | derived | derived | 0 / 0 | `DERIVED` (dimensional-analysis exponent compensating 50% moat-stripe thinning: `s^4 * s^d`) |
| `1048576.0` (line 1219) | `2^20` | exact quant | fixed-point | fixed-point | fixed-point | 0 / 0 | `INFRA / NUMERICAL` (order-invariant fixed-point quantization of `_own_share`) |
| `1e-6` SF floor (line 2335) | `1e-6` | SF clip floor | SF posterior | SF posterior | SF posterior | 0 / 0 | `INFRA / FLOOR` (`HARMLESS_FLAT`: strictly positive floor on rare outermost stain-free valley pixels where both split-half agreement and hill own-share vanish; `0` effect on `cell_id`) |

### 1b. Live `0.5x / 2.0x` Perturbation Sweep for `DOUBT = 4.0` (`solver.py` line 45)

| Guided Cohort (`cyto_F1_1to1 / fg_ARI`, reach µm) | `D = 1.0` (off) | `D = 2.0` (`0.5x`) | **`D = 4.0` (`1x`)** | `D = 8.0` (`2x`) |
|---|---:|---:|---:|---:|
| CosMx 3-slide Mean | 0.6453 / 0.0169 (1.37) | 0.6681 / 0.0252 (1.57) | **0.6696 / 0.0825** (2.34) | 0.6168 / 0.3483 (4.54) |
| MERSCOPE 7M | 0.9006 / 0.4663 (6.20) | 0.9097 / 0.6997 (7.08) | **0.9094 / 0.9341** (12.39) | 0.8956 / 0.9367 (24.78) |
| MERSCOPE 7C | 0.8886 / 0.0936 (5.82) | 0.8886 / 0.0936 (5.82) | **0.9041 / 0.8980** (10.39) | 0.8838 / 0.9260 (20.37) |
| Mouse Brain 3 dev tiles | 0.7407 / 0.2099 (2.85) | 0.7444 / 0.2272 (2.99) | **0.7438 / 0.3364** (3.51) | 0.6801 / 0.8338 (6.50) |
| Ovary Shallow-10 dev tiles | 0.7754 / 0.1116 (2.68) | 0.7811 / 0.1493 (2.91) | **0.7700 / 0.6083** (4.52) | 0.7013 / 0.9287 (8.85) |
| MERFISH Mouse Ileum | 0.2699 / 0.0248 (1.82) | 0.2726 / 0.0363 (2.18) | **0.2763 / 0.1321** (3.63) | 0.2721 / 0.5217 (7.09) |

Halving `DOUBT` to `2.0` drops MERSCOPE 7C fg ARI by `-80.4 pp` and Ovary Shallow-10 fg ARI by `-45.9 pp`; doubling `DOUBT` to `8.0` drops CosMx F1 by `-5.3 pp`, Mouse Brain by `-6.4 pp`, and Ovary Shallow-10 by `-6.9 pp`. `DOUBT = 4.0` is therefore tracked honestly as **OPEN CLIFF #5** (`CLIFF/HEURISTIC`) rather than `HARMLESS_FLAT`.

### 1c. Historical Version `0.23.0` Complete Literal & Perturbation Audit

- **`src/septum/solver.py` distinct AST numeric literals (`v0.22.0 -> v0.23.0`):** `38 -> 38` (**0 added distinct literals `[]`**). Reused existing dimensionless literals in `v0.23.0` were strictly derived or numerical (`0.5` inner-core radius / `2.0 * p_self - 1.0` majority self-label excess in `_spatial_disk_nuclear_votes`, `2.0` uniform 2D disk radius factor `R^2 = 2 * mean(d^2)` and `5.0 / 3.0` uniform 3D ball radius factor `R^2 = (5/3) * mean(d^2)`, `256.0` coarse grid divisor, `64` site cap), verified flat under `0.5x / 2x` perturbations.
- **`src/septum/field_accel.hpp` & `src/septum/reference.py` (`missed_fit` & `nuclear_tops`):** Added 13 numerical/quadrature literals (`1e-300, 1e-12, 1e-9, 1e-6, 1e-3, 5.0, 6.0, 20.0, 21, 30.0, 50, 100, 1e9`), all classified `INFRA / NUMERICAL` or `INFRA / GRID` (verified flat under `0.5x / 2x` sweeps).
- **Historical open empirical cliffs in SEPTUM 0.23.0:** **10** (5 core solver `#1–#5` + 5 `stainmap.py` cliffs `#6–#10`).

### 1d. Version `0.24.0` AST Additions & Empirical Constant Audit (Total Open Empirical Constants: **12**)

Historical `0.24.0` `src/septum/solver.py` line citations (see Section 1e for `0.25.0` verified citations): `COARSE` (line 34), `FINE` (line 35), `STEP` (line 36), `GRID` (line 37), `RING` (line 38), `BLOCK` (line 39), `MU` (line 40), `SHARED` (line 41), `RATES` (line 42), `NAT` (line 43), `FAR` (line 44), `DOUBT` (line 45), `POPULATION` (line 46), `_WEIGHT_SCALE` (line 47), `TILE` (line 48), `HOOD` (line 49), `TIGHT` (line 50), `2.0 * math.log(M)` (lines 500, 587, 792, 1382, 1586, 1630), `2.0 * math.log(STEP)` (line 1473), `2^(1/6)`/`2^(1/7)` (line 655), `2.01 * first` (lines 806, 810), `1048576.0` (line 1000), `(0.1, 0.9)` (line 1464), `_places` (line 1714), `_faded` certainty threshold `gain[k] <= math.log(...)` (line 1789), `_claimed` (line 1795), `0.5 * (least + most)` (line 1888), and stain-free `1e-6` floor `np.clip(..., 1e-6, 1.0)` (line 1962).

- **Added Python AST literals (`v0.23.0 -> v0.24.0`):**
  - `src/septum/solver.py`: `38 -> 41`, adding `[1e-300, 0.1, 0.9]` (`1e-300` IEEE-754 underflow/zero-division guard -> `INFRA / NUMERICAL`; `(0.1, 0.9)` inter-decile heterogeneity quantile at line 1464 -> **`HARMLESS_FLAT`**, proven live across `(0.05, 0.95)`, `(0.1, 0.9)`, `(0.2, 0.8)` with 0.0000 delta on heteroscedastic Part A [0.9920], global-rate erasure [0.9869], Open-6 [0.4655/0.6854], MERSCOPE 7M [0.6585/0.9097], all nulls [0/0/0], and <= 0.0009 spread on 144 U-2 OS [0.6729/0.6729/0.6720]). Reused literal `1e-6` at line 1962 provides a strictly positive numerical floor on rare outermost stain-free valley pixels (`138 / 10.61M` Open-6, `2,187` across `144` U-2 OS fields, `40` on Ileum, `21` on MERSCOPE `7M/7C`; `INFRA / FLOOR`, zero effect on `cell_id`).
  - `src/septum/stainmap.py`: `33 -> 34`, adding `[1.5]` (line 916, coarse-to-fine nuclear-radius pyramid step -> **`HARMLESS_FLAT`**, verified live at `0.75 / 1.5 / 3.0`: all three give `0/5` false `"sound"` and `-35.87` µm median shift on heteroscedastic registration stress).
  - `src/septum/reference.py`: `25 -> 27`, adding `[0.25, 7]` (matching C++ `ground.hpp` / `passage.hpp` parity -> `INFRA / TILE`).

- **0.5x / 2x Sensitivity Audit of Guided Reach & Posterior Choices (1,630 Runs):**

| Choice | Location | Runs with another reach (0.5x, 2x) | Largest mean fg ARI loss in a tissue kind | Classification |
|---|---|---:|---:|---|
| Places half a width apart (`4 * step`) | `solver.py` line 1733 | 0, 0 | 0.000, 0.000 | `HARMLESS_FLAT` |
| One place per molecule (`Lx*Ly / f.n`) | `solver.py` line 1733 | 5, 12 | -0.002, -0.003 | `HARMLESS_FLAT` |
| First dyadic ring (`16 * pitch`) | `solver.py` line 1733 | 0, 0 | 0.000, 0.000 | `HARMLESS_FLAT` |
| **Open constant #11:** density fall certainty `1 * log(n)` | `solver.py` line 1789 | 4, 13 | 0.000, -0.098 | **OPEN EMPIRICAL CONSTANT** |
| **Open constant #12:** midway `1/2` between `least` and `most` (tested at `1/4` and `1`) | `solver.py` line 1888 | 0, 151 | 0.000, -0.240 | **OPEN EMPIRICAL CONSTANT** |

## 2. Infrastructure, Numerical Guard, and Export Constants (`INFRA / NUMERICAL`)

- `NAT = 1000` (line 43), `PART = 64` (`_core.cpp`), `_WEIGHT_SCALE = 256.0` (line 47), `1048576.0` (`2^20`, line 1163): fixed-point integer quantization for exact max-flow, subpixel deposition, optional weights, and order-invariant `_own_share`.
- `FAR = 4096` (line 44), `TILE = 32` (line 48), tile sizes `32` / `64` / `256`, and `64 MiB` concurrent 3D `climb_forest` scratch budget (`field_accel.hpp`): cache-tiled streaming and memory-bound infrastructure constants (100% output-invariant).
- `5.0 * sig` Gaussian kernel truncation (`solver.py`), `16` iterations & `0.95..1.05` convergence band in `_spacing_and_dense_mask`, `5 / 95` robust inter-percentile span initialization, `1e-9` / `1e-30` / `1e-300` zero-division guards.

## 3. Open Empirical Cliffs in `stainmap.py` (5 Preserved Cliffs + `0.24.0` Flat Pyramid Step `1.5`)

Five open empirical cliffs remain in `src/septum/stainmap.py` (`locate_stain` / `relabel_stain`; audited across 58 `0.5x / 2.0x` perturbations with `0.0%` false moves on sound/null slides; updated in `0.24.0` with a coarse-to-fine nuclear-radius pyramid step `1.5` at line 916, verified `HARMLESS_FLAT`):

| Constant (`src/septum/stainmap.py`) | Value | Classification | Role & Stress Sensitivity |
|---|---:|---|---|
| `SIDE` (`4 * FINE`, line 37) | `16` (`4 r`) | **OPEN CLIFF #6** | Smallest voting square side (`4` nuclear radii); halving/doubling drops weak-pancreas halves recall (`99.1% -> 48% / 0%`, verdict `"cannot tell"`), `0.0%` false moves. |
| `REACH` (`16 * FINE`, line 38) | `64` (`16 r`) | **OPEN CLIFF #7** | FFT displacement search radius (`16` nuclear radii); halving (`8 r`) drops weak-pancreas halves/turned recall (`0% / 11%`), `0.0%` false moves. |
| `_stands_out` tail quantiles (lines 44, 338; line 200 for `0.90` `r_hi`) | `(0.90, 0.99)` | **OPEN CLIFF #8** | Upper-tail quantiles of the score map; shifting to `(0.95, 0.995)` can cause a turned weak pancreas to return `"sound"` with ~10% right (`0.0%` false moves on nulls). |
| `_even` local-mean blur width (`SIDE`, line 249) | `16` (`1 sq`) | **OPEN CLIFF #9** | Local mean/variance smoothing width (`1` voting square); doubling (`2 sq`) can drop weak-pancreas turned recall (`0.0%` false moves). |
| `_MAX_FIRST_SCAN` (`_first_places`, lines 59, 528, 529) | `16` | **OPEN CLIFF #10** | Candidate tiles scanned per scale in descending `says` order; halving to `8` misses `64x` random-nuclei noise seeds, while removing it slows hopeless whole slides `5–10x`. |

**Total open empirical constants in SEPTUM 0.25.0: 10** (`5` core solver: `#1 k <= 4` 1-octave boundary, `#2 POPULATION = 16`, `#3 0.5` pass height, `#4 RING = 3`, `#5 DOUBT = 4.0`; plus `5` `stainmap.py` cliffs `#6–#10`; down from `29` in `0.13.0` and `12` in `0.24.0` after retiring `#11` and `#12` below).
### 1e. Version `0.25.0` Canonicalization Update (Total Open Empirical Constants: **10**, Down From **12**)

- **Open constant `#12` (`0.5` midway posterior interpolation) ELIMINATED:** Replaced `0.5 * (least + most)` with the zero-constant data-driven nuclear-hill visibility mixture `vis * least + (1.0 - vis) * most` (`vis = clip(base, 0, 1)` where `base` is the empirical fraction of nuclear molecule mass rising above hill rims). Across 9 real-tissue cohorts (CosMx 3, Xenium 3, MERSCOPE 6, Brain 3D, Ovary 10, Prostate 10, and 144 held-out U-2 OS Full/Half/10%-depth), this reduces guided calibration error (ECE) in **9 / 9 cohorts** (`-0.13` to `-1.81` pp) and lifts AUROC in **7 / 9 cohorts** with `0.0000` F1/`fg_ARI` drift, `0` zero-posterior calls, `11/11` Tier-1 pass, and `0/16` null false calls.
- **Open constant `#11` (`_faded` certainty threshold `1 * log(n)`) ELIMINATED:** `_faded` is gone. The density around the nuclei is now a third reading of how likely a molecule is the cell's, `1 - density(end) / density(d)`, and the reach with the greatest expected F1 holds (`METHOD.md`). No number of its own.
- **Open constant `#1` cleanup (`2.01 * first` -> exact integer 1-octave rung `k <= 4`):** Eliminated the floating-point rounding fudge `2.01` (`STEP ** 4 == 2.0` is exactly 4 rungs), keeping the 1-octave fast-path boundary itself honestly tracked as Open Constant `#1` (`ALWAYS_APART` without the 1-octave path drops CosMx/U-2 OS SF to `0.0`).
- **Updated open empirical constants in SEPTUM 0.25.0: 10** (`5` core solver `#1–#5` + `5` `stainmap.py` `#6–#10`; down from `29` in `0.13.0` and `12` in `0.24.0`). `HOOD` and the rule `2 * log(STEP)` of the removed split `_kinds` are gone, too.

### 1f. The Judge of Cells Without a Given Nucleus (`0.25.0`): Every Number Halved and Doubled

Change of mean F1 over all cells for half / twice each number (44 sets of 12 kinds of tissue; for `STEP`, a quarter octave, an eighth and half an octave). No number moves the mean of a condition by more than 0.007. The kernels `nuclear_tops` and `missed_fit` of 1c, with their 13 numbers, are gone.

| Number | All nuclei | Half missing | Three quarters missing | All, a tenth of the depth | Half | Three quarters | Worst single set | Classification |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Half a nuclear radius: width of the hills in the first pass | 0.000 / -0.002 | -0.002 / +0.001 | -0.004 / -0.006 | 0.000 / 0.000 | -0.001 / 0.000 | -0.005 / -0.006 | -0.09 / -0.10 | `DERIVED` bound (two touching discs keep a peak each up to 0.8 radii); half a radius is a choice |
| `+ 1` in the log odds of a gene | -0.001 / 0.000 | 0.000 / -0.003 | +0.001 / -0.003 | -0.007 / +0.003 | -0.001 / -0.002 | +0.001 / -0.005 | -0.05 / -0.06 | `DERIVED` (Laplace's rule) |
| `+ 1` in the trust in a gene | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | +0.001 / -0.001 | 0.000 / -0.001 | -0.001 / +0.001 | -0.01 / -0.02 | `DERIVED` (Laplace's rule) |
| `16` nearest given cells (`POPULATION`) | 0.000 / 0.000 | -0.001 / +0.002 | -0.001 / +0.002 | 0.000 / -0.001 | +0.001 / +0.001 | 0.000 / 0.000 | -0.02 / -0.05 | second use of open constant `#2` |
| Price of one more background law | 0.000 / 0.000 | 0.000 / 0.000 | -0.001 / +0.001 | 0.000 / 0.000 | -0.002 / +0.001 | -0.002 / 0.000 | -0.04 / 0.00 | `DERIVED` (Schwarz) |
| Step of the ladder on which the pixels stay (`STEP`) | 0.000 / 0.000 | +0.001 / +0.001 | 0.000 / +0.001 | 0.000 / +0.001 | 0.000 / 0.000 | -0.001 / -0.001 | -0.01 / -0.02 | `INFRA / GRID` |
| `+ 0.5` in a rank | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.01 / -0.03 | `DERIVED` (middle of a rank) |
| First step of the search for the number of witnesses (`STEP`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `INFRA / NUMERICAL` |
| `0.01` nat: when the mixture is good enough | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `INFRA / NUMERICAL` |
| `1e-9` ridge in Newton's method | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `INFRA / NUMERICAL` |
| `2^24` steps of a doubt (exact sums) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `INFRA / NUMERICAL` |

`700` keeps `exp` finite, `1e-300`, `1e-12` and `1e-9` guard divisions, and `1e-6` ends a bisection. No open constant is added: the count stands at **10**. The one number here that is a choice within a derived bound is half a nuclear radius.

### Version 0.25.0 Verified Line Citations & Constant Retirement Summary (`12 -> 10` Open Empirical Constants)
- **Verified `0.25.0` `src/septum/solver.py` citations:** `COARSE` (line 34), `FINE` (line 35), `STEP` (line 36), `GRID` (line 37), `RING` (line 38), `BLOCK` (line 39), `MU` (line 40), `SHARED` (line 41), `RATES` (line 42), `NAT` (line 43), `FAR` (line 44), `DOUBT` (line 45), `POPULATION` (line 46), `_WEIGHT_SCALE` (line 47), `TILE` (line 48), `TIGHT` (line 49), `2.0 * math.log(...)` (lines 500, 587, 792, 1382, 1586, 1630), `2^(1/6)`/`2^(1/7)` (line 667), `k <= 4` (lines 963, 965), `1048576.0` (line 1163), `_places` (line 1733), `_claimed` (line 1753), `above(end)` (line 2001), `vis * least + (1.0 - vis) * most` (line 2014), and stain-free `1e-6` floor (line 2087).
- **Retired `#12` (`0.5` midway posterior weight):** Replaced by zero-constant empirical nuclear visibility mix `vis * least + (1 - vis) * most` (`vis = clip(base, 0, 1)`).
- **Retired `#11` (`1.0 * log(n)` `_faded` BIC density-step cutoff):** Deleted `_faded()` entirely and replaced it with the zero-constant density-excess F1 reach `above(doubtful) = max(1 - density(doubtful) / density(d), 0)` evaluated through `_reach(..., doubt=1.0)`.
- **Retired magic float `2.01`:** Replaced `2.01 * first` with exact first-octave integer rung `k <= 4` (`STEP ** 4 == 2.0`), preserving the 1-octave boundary itself as Open Cliff `#1`.
- **Active open empirical constants in `0.25.0`: `10` total** (`5` core solver + `5` `stainmap.py`), zero new cliffs added.

### 1f. Version `0.26.0` AST Audit & Perturbation Sweep (Total Open Empirical Constants: **10**, Unchanged; Retired `0.01`/`0.005` Stopping Literals)

- **AST numeric literal delta (`src/septum/solver.py`, `v0.25.1 -> v0.26.0`):**
  - **Retired (`2` numerical literals):** `0.01` and `0.005` (`_mixed` iterative stopping tolerances replaced by exact Wang-2007 Newton convergence to 64-bit machine optimality).
  - **Added (`5` constants/literals, `0` new cliffs):**
    - `SCORE = 1024` (`solver.py` line 50): `INFRA / NUMERICAL` fixed-point steps per nat for order-invariant `__int128` gene-score summation (analogous to `NAT = 1000` and `1048576.0`).
    - `1e-10` (`solver.py` line 1995), `0.1` (Armijo backtracking line-search factor in `_mixed`), and `20` (max Newton iterations in `_at_least_none`): `INFRA / NUMERICAL` optimization safeguards.
    - `MOST = 3.0` (`solver.py` line 51) and `WIDER = 4.0` (`solver.py` line 52): Big Bet 8 nuclear-gene map scaling and outline-orientation window, verified **`HARMLESS_FLAT`** below!
- **Live `0.5× / 2.0×` Perturbation Sweep (`MOST = 3.0` & `WIDER = 4.0`, Google Spot 8 threads):**

| Constant (`solver.py`) | Value | Perturbation | CosMx-3 SF `cyto_F1` | Xenium-3 SF `cyto_F1` | 40k Poisson Null | Classification |
|---|---:|---|---:|---:|---:|---|
| Default (`MOST`, `WIDER`) | `3.0`, `4.0` | `1.0×` | `0.5959` | `0.6128` | `0` | Baseline |
| `MOST` (line 51) | `3.0` | `0.5×` (`1.5`) / `2.0×` (`6.0`) | `0.5958` / `0.5915` (`<= 0.0044`) | `0.6086` / `0.6164` (`<= 0.0042`) | `0` / `0` | `HARMLESS_FLAT` |
| `WIDER` (line 52) | `4.0` | `0.5×` (`2.0`) / `2.0×` (`8.0`) | `0.5959` / `0.5959` (`0.0000`) | `0.6128` / `0.6128` (`0.0000`) | `0` / `0` | `HARMLESS_FLAT` |

- **Mechanically verified `0.26.0` `src/septum/solver.py` line citations:** `COARSE` (line 34), `FINE` (line 35), `STEP` (line 36), `GRID` (line 37), `RING` (line 38), `BLOCK` (line 39), `MU` (line 40), `SHARED` (line 41), `RATES` (line 42), `NAT` (line 43), `FAR` (line 44), `DOUBT` (line 45), `POPULATION` (line 46), `_WEIGHT_SCALE` (line 47), `TILE` (line 48), `TIGHT` (line 49), `SCORE` (line 50), `MOST` (line 51), `WIDER` (line 52), `look_for_nuclei` (line 490), `2.0 * math.log(...)` (lines 569, 656, 868, 1481, 1696, 1740), `k <= 4` (line 1037), `1048576.0` (line 1251), `_places` (line 1831), `_claimed` (line 1851), `_mixed` (line 1937), `_at_least_none` (line 1992), `vis * least + (1.0 - vis) * most` (line 2121), and stain-free `1e-6` floor (line 2272).
- **Other `0.26.0` files:** `_pbx.py` adds the exact RFC-1951 standard upper bound `1032` (`DERIVED`: theoretical maximum deflate compression ratio, 1032:1); `stream.py` and `stream_*.hpp` reuse the exact same constants as `solver.py` (`0` new empirical cliffs).
- **Active open empirical constants in `0.26.0`: `10` total** (`5` core solver `#1–#5` + `5` `stainmap.py` `#6–#10`), zero new cliffs added.

### 1g. Version `0.27.0` AST Audit & Line Citations (Total Open Empirical Constants: **10**, Unchanged; `0` New Cliffs)

- **AST numeric literal delta (`src/septum/solver.py`, `v0.26.0 -> v0.27.0`, commit `7f861b02`):**
  - **Net code reduction:** `-625` LOC from replacing legacy nuclear-vote branches with spatial-square cross-validation (`12e69611`).
  - **Added (`5` constants/literals, `0` new empirical cliffs):**
    - `AROUND = 6` (`solver.py` line 57): `DERIVED` — Euler's mean planar neighbor degree (`6` adjacent cells in 2D).
    - `GRAIN = 4096` (`solver.py` line 58): `INFRA / NUMERICAL` — order-invariant fixed-point discretization steps for foreign-RNA suspicion in `_between()`.
    - `1 << 21` (`solver.py` line 1342): `INFRA / TILE` — streaming/in-memory molecule span batch size.
    - `(3.0, 6.0, 12.0)` (`solver.py` line 1587): `INFRA / GRID` — 3-octave spatial cross-validation square sizes (`3×`, `6×`, `12×` nuclear spacing).
    - `2048.0` (`solver.py` line 1477): `INFRA / GRID` — spatial hash-grid cell-size cap.
- **Mechanically verified `0.27.0` (`7f861b02`) `src/septum/solver.py` line citations:** `COARSE` (line 38), `FINE` (line 39), `STEP` (line 40), `GRID` (line 41), `RING` (line 42), `BLOCK` (line 43), `MU` (line 44), `SHARED` (line 45), `RATES` (line 46), `NAT` (line 47), `FAR` (line 48), `DOUBT` (line 49), `POPULATION` (line 50), `_WEIGHT_SCALE` (line 51), `TILE` (line 52), `TIGHT` (line 53), `SCORE` (line 54), `MOST` (line 55), `WIDER` (line 56), `AROUND` (line 57), `GRAIN` (line 58), `look_for_nuclei` (line 505), `2.0 * math.log(...)` (lines 584, 671, 883), `k <= 4` (line 1052), `1048576.0` (line 1266), `_suspected` (line 1276), `_confirmed` (line 1300), `_least` (line 1316), `_between` (line 1331), `_places` (line 1822), `_claimed` (line 1842), `_mixed` (line 1928), `_at_least_none` (line 1983), `vis * least + (1.0 - vis) * most` (line 2112), and stain-free `1e-6` floor (line 2278).
- **Other `0.27.0` files:** `io.py` adds default Xenium `min_qv = 20.0` (10x Genomics standard QV20 quality threshold, user-overridable via `min_qv=None`) and rejects embedding-only `.pbx` `cell/xy` files lacking `cell/spatial`; `_core.cpp` adds zero-GIL parallel convex-hull polygonization (`0` algorithmic thresholds).
- **Active open empirical constants in `0.27.0`: `10` total** (`5` core solver `#1–#5` + `5` `stainmap.py` `#6–#10`), zero new cliffs added.

### 1h. Version `0.28.0`: Thin Tissue, the Width, and Missing Nuclei: Every New Number Halved and Doubled
Change of F1 when a number is halved / doubled, on 24 development sets of eight tissues at full depth, a tenth and a thirtieth of it: without nuclei, with half of them, and with those of one side only (outside of the given nuclei). "Worst" is the largest loss of a single set in any of the nine columns. "Noise" counts the fields with any cell among 4,610 without cells and without nuclei (116 as it is; the last four rows need nuclei).

| Number | None, 1/1 | None, 1/10 | None, 1/30 | Half, 1/1 | Half, 1/10 | Half, 1/30 | One side, 1/1 | One side, 1/10 | One side, 1/30 | Worst | Noise | What it is |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Neighbours that a molecule is held against (`KIN = 200`) | 0.000 / 0.000 | 0.000 / 0.000 | -0.058 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.031 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.037 / -0.007 | -0.71 / -0.18 | 116 / 117 | `OPEN` (`#11`): fewer than 200 lose thin fields |
| Least width of a crowd: the disc that holds one molecule | 0.000 / 0.000 | 0.000 / -0.024 | +0.028 / -0.103 | 0.000 / 0.000 | 0.000 / -0.009 | +0.009 / -0.045 | 0.000 / 0.000 | 0.000 / -0.013 | +0.011 / -0.058 | -0.00 / -0.71 | 116 / 116 | `OPEN` (`#12`): the length is derived, that it is a limit is a choice |
| Farthest distance looked at, `16` spacings | 0.000 / 0.000 | 0.000 / 0.000 | -0.016 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.018 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.017 / 0.000 | -0.42 / -0.00 | 116 / 116 | `FLAT` above, too short below (12 instead of 8 was tried) |
| Weakest crowd, `1/16` | 0.000 / 0.000 | 0.000 / 0.000 | -0.016 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.019 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.017 / 0.000 | -0.42 / 0.00 | 116 / 116 | `FLAT` below, too strong above |
| Steps of distance (`STEPS = 1024`) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | 116 / 116 | `INFRA / GRID` |
| Chances of a new label, `4^-k` | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.00 / 0.00 | 116 / 116 | `HARMLESS_FLAT` |
| Bar of a square, `0.5` (here 0.75 / 0.25 of noise) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / -0.00 | 116 / 116 | `DERIVED` (the likelier side) |
| Middle between two numbers of cells, `1/2` (here 1/4 / 3/4) | -0.006 / 0.000 | +0.006 / -0.018 | +0.014 / -0.036 | -0.001 / -0.001 | 0.000 / -0.001 | +0.001 / -0.002 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / -0.001 | -0.03 / -0.18 | 115 / 116 | `DERIVED` (neither ruler is known to be better) |
| Finest width, a window that holds one molecule | 0.000 / 0.000 | -0.006 / +0.004 | -0.002 / -0.010 | 0.000 / 0.000 | -0.001 / -0.002 | +0.003 / -0.004 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / -0.005 | -0.13 / -0.08 | 116 / 116 | `DERIVED` |
| Ring around the nuclei, one nuclear radius | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.004 / -0.002 | -0.003 / 0.000 | -0.001 / +0.001 | -0.001 / +0.001 | -0.002 / +0.003 | 0.000 / +0.002 | -0.06 / -0.03 | - / - | `HARMLESS_FLAT` |
| Width of missing cells, half of the way to the nuclei's (here 1/4 / 3/4) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | -0.001 / -0.001 | -0.004 / 0.000 | -0.001 / 0.000 | 0.000 / 0.000 | -0.001 / +0.001 | -0.003 / 0.000 | -0.05 / -0.03 | - / - | `DERIVED` (as above) |
| Narrowest width at which votes around the nuclei are counted, one spacing | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / -0.011 | -0.01 / -0.27 | - / - | `HARMLESS_FLAT` below; above, one thin set of 24 no longer finds its side without nuclei |
| Hills without a nucleus that chance puts together, once in a field | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / -0.001 | -0.006 / -0.001 | -0.010 / +0.001 | -0.002 / +0.001 | -0.004 / +0.001 | -0.004 / -0.011 | -0.09 / -0.28 | - / - | `DERIVED` (one by chance) |

- **Two open constants are added** (`#11` and `#12`). Both matter only where cells hold fewer than about five molecules. There the evidence of a whole field is little more than its bar, `log(squares)`, so a change of the witness decides whether a set has cells at all. This is what the losses of 0.4 to 0.7 in single sets are. Half of the disc would find more thin tissue (+0.028 at a thirtieth), but it puts cells on bare glass in 6 of 24 rectangles instead of 1.
- **None of the changes brings cells into noise:** 115 to 117 of 4,610 fields.
- **Other new numbers.** Where the weights of the genes turn back they go `1/2` of the way. Three other ways to slow them down (to cut the step for good, or to give it back at once or slowly) take other numbers of rounds and end where this one does, on 1,201 small random cases. The count of missing cells is repeated until it moves by less than its own error, `q / sqrt(cells)` (`DERIVED`). A search for places without nuclei is left out if it would need more than `64` squares for every molecule (`INFRA`, memory). `1e-300`, `1e-12`, `1e-9` and `1e-6` guard divisions and logarithms.
- **The two F1 that decide about new cells have the same weight (`_additional`), which is a choice.** It was tried at both ends, further than a half and the double: molecules alone, and cells alone. Change of F1 on 156 sets, molecules alone / cells alone:

  | Nuclei given | Full depth | A tenth |
  |---|---:|---:|
  | All nuclei | -0.001 / +0.001 | -0.001 / +0.002 |
  | Four of five | +0.000 / -0.003 | -0.000 / -0.002 |
  | Half of them | +0.002 / -0.003 | +0.000 / -0.001 |
  | A tenth | +0.003 / -0.002 | +0.001 / -0.001 |
  | One side only | -0.001 / +0.000 | -0.001 / +0.001 |
  | Every other patch | -0.001 / +0.001 | -0.001 / +0.001 |
  | One kind of cells without | -0.001 / -0.002 | -0.001 / -0.001 |

  On six fields of kidney and lung with all nuclei, molecules alone give 0.844, both 0.846, cells alone 0.848. So the weight is `HARMLESS_FLAT`: no mean moves by more than 0.004, and the field that moves most, a lung carcinoma, by 0.010.
- **When this was measured.** The columns "Half" and "One side" of the table above were measured with molecules alone, before the F1 of cells was added.
- **Open empirical constants after these: 12** (`#1` to `#10` as before); section 1i adds one.

### 1i. Version `0.28.0`: Layers or One Bent Sheet: Every Number Halved and Doubled
Change of F1 when a number is halved / doubled. Tissue: eight real fields with a depth (Xenium kidney and lung, CosMx lung, Xenium brain), at full depth and at a tenth, without nuclei. Sheet: a bent sheet of 49 cells with loose molecules around it (6 fields). Stacks: three layers of 49 cells, 6 or 9 um apart (6 fields each). With nuclei given, tissue does not move by more than 0.001 for any of them. "Worst" is the largest loss of a single field in any setting.

| Number | Tissue, 1/1 | Tissue, 1/10 | Sheet | Stack, 6 um | Stack, 6 um, half of the nuclei | Stack, 9 um | Stack, 9 um, half of the nuclei | Worst | What it is |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Shortest stretch without nuclei holds a quarter of a hill's molecules, `1/(COARSE * GRID)` (here a half / an eighth) | 0.000 / 0.000 | 0.000 / -0.006 | -0.151 / +0.001 | -0.039 / +0.066 | 0.000 / 0.000 | -0.026 / 0.000 | 0.000 / 0.000 | -0.27 / -0.05 | `OPEN` (`#13`): with a half, loose molecules move the middle; an eighth is as good or better |
| Spread without nuclei, `COARSE = 2` times the median stretch | 0.000 / 0.000 | 0.000 / 0.000 | +0.001 / -0.009 | +0.068 / -0.039 | 0.000 / 0.000 | 0.000 / -0.012 | 0.000 / 0.000 | 0.00 / -0.09 | `HARMLESS_FLAT` in tissue; stacks that are not seen as layers gain with half of it |
| Spread with nuclei, `2` times the median distance from the middle | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `HARMLESS_FLAT` |
| Bins for one spread, `COARSE = 2` | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | +0.002 / 0.000 | 0.000 / 0.000 | -0.001 / 0.000 | 0.000 / 0.000 | -0.01 / 0.00 | `INFRA / GRID` |
| Fewest layers without nuclei, `COARSE * BLOCK = 4` | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `HARMLESS_FLAT` (only the lower limit moves) |
| Widest width looked at for layers, `FINE = 4` spacings | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `HARMLESS_FLAT` |
| Field with nuclei but no width is deep above `2` nuclear radii | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | `HARMLESS_FLAT` (these sets never ask) |
| Nuclei are as tall as they are wide, `core / (2 * tall)` | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | +0.002 / -0.111 | 0.000 / 0.000 | +0.108 / -0.101 | -0.08 / -0.30 | `DERIVED` (spheres), in the program since before `0.28.0`; wrong by a factor of two it costs accuracy in stacks |

- **One more open constant (`#13`).** It is made of two others, but no reason makes it a quarter. In real tissue it hardly matters: the mean moves by 0.006 at most, a single thin field by 0.05.
- **No noise turns into cells:** two fields of noise with a depth (20,000 and 100,000 molecules) have none in any of the 17 settings.
- **No step limit.** The bins of the profile climb until all have arrived (`_climb_1d` inside `_sheet_z_keep_rz`). An earlier draft stopped after 44 steps.
- **Open empirical constants in `0.28.0`: 13** (`#1` to `#10` as before, `#11` `KIN`, `#12` the least width of a crowd, `#13` the shortest stretch).

### 1j. Version `0.28.1`: Do Genes Go Together in the Crowds, and Plane or Layers: Every New Number Halved and Doubled
Change of F1 without nuclei when a number is halved / doubled: all 156 development sets (150 at a hundredth of the depth), mean over the sets. "Worst" and "best" are the largest loss and gain of a single set at any depth. "Bursts" counts the fields with any cell among 126 fields of noise with molecules that are read several times (0 as it is).

| Number | 1/1 | 1/10 | 1/30 | 1/100 | Worst | Best | Bursts | What it is |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| Side of a block that is tried with what the others teach, `8` squares (here 4 / 16) | 0.000 / 0.000 | 0.000 / 0.000 | -0.004 / -0.004 | -0.013 / 0.000 | -0.67 / -0.62 | +0.60 / +0.55 | 0 / 0 | `OPEN` (`#14`): it is as wide as the disc of `KIN` neighbors, but no reason makes it just that |
| Width at which genes count as near, that of the widest crowd asked for, `KIN / 8` (here `KIN / 4` / `KIN / 16`) | 0.000 / 0.000 | 0.000 / +0.002 | -0.004 / -0.001 | -0.013 / +0.028 | -0.67 / -0.59 | +0.64 / +0.64 | 0 / 0 | `OPEN` (`#15`): the same end of the same ladder as in `_crowd_laws`, but where the ladder ends is a choice |
| Genes in the table, `NAMES = 4096` (here 2048 / 8192) | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.000 / 0.000 | 0.00 / 0.00 | +0.00 / +0.00 | 0 / 0 | `HARMLESS_FLAT`; it bounds the memory (at most 128 MB) |

- **Two more open constants (`#14`, `#15`).** Both matter only where cells hold fewer than about five molecules. There the evidence of the genes lies close to its bar, so a change decides whether a set has cells at all; this is what the losses and gains of 0.6 in single sets are. At a hundredth of the depth a wider reach (`KIN / 16`) finds more thin tissue (+0.028) and still no cell in these bursts. It was not taken: the width was fixed before this was measured, and in an earlier trial on 370 other fields of noise it let one through, while `KIN / 8` let none through.
- **The bar is not new.** The genes have to say as much as the crowds, `log(squares)`.
- **The error of the genes' evidence is a little too small in noise.** On those 370 fields its square root, which should have a spread of 1, has one of 1.5, and in panels of 5,000 genes its mean is 1.5 and not 0. None of them passed the bar, but fields like these come closer to it than the theory says.
- **Plane or layers.** If cells show in both, the one with more evidence is taken (`_scale`, line 1247). There is no number in this rule. An empty layer now lies above and below the field when depth votes are taken; that is no number either.
- **Open empirical constants in `0.28.1`: 15** (`#1` to `#13` as before, `#14` and `#15` above).

### Where the numbers of `0.28.1` stand (`src/septum/`)
- **`solver.py`, constants:** `COARSE` (line 38), `FINE` (line 39), `STEP` (line 40), `GRID` (line 41), `RING` (line 42), `BLOCK` (line 43), `MU` (line 44), `SHARED` (line 45), `RATES` (line 46), `NAT` (line 47), `FAR` (line 48), `DOUBT` (line 49), `POPULATION` (line 50), `_WEIGHT_SCALE` (line 51), `TILE` (line 52), `TIGHT` (line 53), `SCORE` (line 54), `MOST` (line 55), `WIDER` (line 56), `AROUND` (line 57), `GRAIN` (line 58), `KIN` (line 59), `STEPS` (line 60), `NAMES` (line 61), `CROWDS` (line 62).
- **`solver.py`, functions:** `_most` (line 737), `_layers` (line 741), `_depth_at` (line 767), `_depth` (line 782), `_spatial_ok` (line 809), `_scan_envelope` (line 962), `_finest` (line 975), `_between_rulers` (line 980), `_scan` (line 989), `_apart` (line 1194), `_scale` (line 1204), `_nuclear_width` (line 1318), `_suspected` (line 1382), `_confirmed` (line 1406), `_least` (line 1422), `_between` (line 1437), `_crowd_laws` (line 1460), `_kinship` (line 1508), `_strips` (line 1491), `_crowd` (line 1556), `_tally` (line 1614), `_reach` (line 1623), `_lessons` (line 1673), `_foretold` (line 1688), `_where_true` (line 1755), `_belong` (line 1814), `_vouched` (line 1860), `_support` (line 1969), `_lean` (line 2061), `_places` (line 2083), `_falling` (line 2097), `_claimed` (line 2103), `_taught` (line 2132), `_unlit` (line 2146), `_sites` (line 2173), `_beyond` (line 2201), `_unexplained` (line 2238), `_mixed` (line 2327), `_at_least_none` (line 2385), `_missing_probability` (line 2410), `_seen` (line 2482), `_radial` (line 2536), `_around` (line 2581), `_learned` (line 2601), `_additional` (line 2653), `_sym_median` (line 2695), `_sheet_z_keep_rz` (line 2703), `_middles` (line 2742), `_on_sheet` (line 2771), `_sheet_sf_mask` (line 2793), `_sheet_guided_mask` (line 2803), `_deal` (line 2820), `_told` (line 3033), `_populations` (line 3043).
- **`solver.py`, numbers in the text:** `k <= 4` (line 1122), `2.0 * math.log(...)` (lines 622, 709, 939), `1048576.0` (line 1362), boards of `(3.0, 6.0, 12.0)` (line 1847), `2048.0` (line 1737), `1 << 21` (line 1448), farthest distance `16.0 * f.gap` (line 1493), at most `64` squares for every molecule (lines 1566, 2183), chances of a new label `4.0 ** -k` (line 1581), table of `exp(-k / 1024)` (line 1582), at most `1 << 16` ranks (line 2428), fewest layers `COARSE * BLOCK` (line 743), `f.core / (2.0 * tall)` (line 786), `2.0 * f.core` (line 788), `FINE * f.gap` (line 797), shortest stretch `COARSE * GRID` (line 2797), spread `COARSE` (line 2800), spread `2.0` (line 2815), bins `1.0 / COARSE` (line 2776), width at which genes count as near `KIN / 8.0` (line 1519), blocks of `8` squares (line 1546; `crowd.hpp::pairs`), evidence of the genes `4.0 * error` (line 1553), `1e-6` (lines 503, 2377, 2493, 2906).
- **Other files:** `field_assign.hpp::owner_depths` (line 294); `stream_sheet_z.hpp`: `Spec` (line 17), `shorth_midpoint` (line 33), `sym_median` (line 55), `sf_stats` (line 63), whose stretches of `16 << 20` records are `INFRA / TILE`; `stream_claim.hpp::guided_sheet_stats` (line 255); `stream_guided.hpp::pick_stats` (line 174), parts of `1 << 18` molecules (line 199), `INFRA / TILE`, the same as in memory.
