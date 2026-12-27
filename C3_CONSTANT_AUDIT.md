# C3 Adversarial Constant-Cliff Audit — SEPTUM 0.21.0

Version 0.15.0 replaces the legacy multi-stage iterative solver (`24` core open empirical cliffs + `5` stain-registration cliffs = `29` total in `0.13.0`) with the unified C++20 spatial-field core (`src/septum/_core.cpp`, `src/septum/solver.py`, pure-NumPy twin `src/septum/reference.py`), cutting open empirical cliffs from **29 to 9** (**4** core solver cliffs + **5** preserved `stainmap.py` cliffs).

Every active numeric literal in `src/septum/solver.py` and `src/septum/_core.cpp` is classified below by live `0.5x / 2.0x` perturbation sweep on real CosMx lung 12 FOV 1 (1.15M tx, stain-free foreground ARI), real Xenium healthy kidney ROI (stain-free foreground ARI), deep 1,500-tx/cell synthetic cells (ARI), 40,000-transcript homogeneous Poisson null, and 15 µm Gaussian-smoothed Xenium kidney null (`0` false calls across all 23 live configurations).

## 1. Live `0.5x / 2.0x` Perturbation Sweep — Core Spatial-Field Constants (`src/septum/solver.py`)

Base `0.15.0` scores: CosMx L12 FOV 1 SF `fg_ARI` = 0.6012, Xenium healthy kidney SF `fg_ARI` = 0.5415, deep 1,500-tx/cell ARI = 0.9992, 40k Poisson null = 0, 15 µm smoothed kidney null = 0.

| Constant (`solver.py`) | Value | Perturbations | CosMx SF `fg_ARI` | Xenium SF `fg_ARI` | Deep 1500-tx ARI | 40k / Smooth15 Null | Classification |
|---|---:|---|---:|---:|---:|---:|---|
| `MU` (line 37) | `2.63815853` | `0.5x / 2.0x` | 0.0222 / 0.6015 | 0.0369 / 0.5415 | 0.9992 / 0.9992 | 0 / 0 | `DERIVED` (square-lattice SAW connective constant; halving drops `log(MU)` 3.5x to `0.277`) |
| `SHARED` (line 38) | `4.0 / 3.0` | `0.5x / 2.0x` | 0.6010 / 0.6014 | 0.5399 / 0.5403 | 0.9991 / 0.9991 | 0 / 0 | `DERIVED / HARMLESS_FLAT` |
| `2.0 * log(M)` (lines 465, 552, 968, 1012) | `2.0` | `1.0 / 4.0` | 0.6012 / 0.6007 | 0.5404 / 0.5403 | 0.9992 / 0.9991 | 0 / 0 | `DERIVED / HARMLESS_FLAT` (union bound over `M^2` component shapes) |
| `RING` (line 35) | `3` | `2 / 6` (`0.67x / 2x`) | 0.5874 / 0.4645 | 0.5071 / 0.4871 | 0.9993 / 0.9989 | 0 / 0 | **OPEN CLIFF #4** (`-13.67 pp` CosMx / `-5.44 pp` Xenium at `2x` when ±6s spans neighboring cells) |
| `2.01 * first` (lines 760, 764) | `2.01` | octave boundary | — | — | rescues 1500–3000 tx/cell via `_apart` | 0 / 0 | **OPEN CLIFF #1** (first-octave vs. standing-apart hill-pass boundary) |
| `POPULATION` (line 42) | `16` | `8 / 32` | 0.6012 / 0.6012 | 0.5415 / 0.5415 | 0.9992 / 0.9992 | 0 / 0 | **OPEN CLIFF #2** (hard floor of 16 equal-mass cells for small tissues) |
| `0.5` pass height (`_core.cpp`) | `0.5` | saddle ratio | — | — | standing-apart hill threshold | 0 / 0 | **OPEN CLIFF #3** (inter-hill saddle height `< 0.5` of lower peak) |
| `COARSE` (line 31) | `2` | `1 / 4` | 0.5909 / 0.6010 | 0.5432 / 0.5408 | 0.9991 / 0.9992 | 0 / 0 | `INFRA / GRID` |
| `FINE` (line 32) | `4` | `2 / 8` | 0.6018 / 0.6014 | 0.5359 / 0.5421 | 0.9991 / 0.9991 | 0 / 0 | `HARMLESS_FLAT` |
| `GRID` (line 34) | `2` | `1 / 4` | 0.5729 / 0.6002 | 0.5395 / 0.5386 | 0.9993 / 0.9991 | 0 / 0 | `INFRA / GRID` |
| `BLOCK` (line 36) | `2` | `1 / 4` | 0.6025 / 0.6007 | 0.5415 / 0.5412 | 0.9992 / 0.9992 | 0 / 0 | `HARMLESS_FLAT` |
| `STEP` (line 33) | `2 ** 0.25` | `0.5 / 0.125` oct | 0.6013 / 0.6008 | 0.5397 / 0.5384 | 0.9991 / 0.9991 | 0 / 0 | `INFRA / GRID` |
| `RATES` (line 39) | 9 rates (`0.55..0.95`) | 4 / 18 rates | 0.6001 / 0.6014 | 0.5394 / 0.5428 | 0.9991 / 0.9992 | 0 / 0 | `INFRA / GRID` |
| `TIGHT` (line 44) | `1e-3` | `0.5x / 2.0x` | EM tol | EM tol | EM tol | 0 / 0 | `INFRA / NUMERICAL` (fixed-point EM stopping tolerance in `two_phases.hpp`) |
| `2^(1/6)` / `2^(1/7)` (line 630) | `6.0` / `7.0` | exact dim | derived | derived | derived | 0 / 0 | `DERIVED` (dimensional-analysis exponent compensating 50% moat-stripe thinning: `s^4 * s^d`) |

## 2. Infrastructure, Numerical Guard, and Export Constants (`INFRA / NUMERICAL`)

- `NAT = 1000`, `PART = 64` (`_core.cpp`), `_WEIGHT_SCALE = 256.0`: fixed-point integer quantization for exact max-flow, subpixel deposition, and optional weights.
- `FAR = 4096`, tile sizes `32` / `64` / `256` (`solver.py`, `frontier_3d.hpp`, `vote_packets.hpp`, `passage.hpp`): cache-tiled streaming infrastructure constants (retired `MAX_LAYERS = 256` in `0.17.0` via active-plane `O(mz)` ring-buffer streaming).
- `5.0 * sig` Gaussian kernel truncation (`solver.py`), `16` iterations & `0.95..1.05` convergence band in `_spacing_and_dense_mask`, `5 / 95` robust inter-percentile span initialization, `32` minimum-molecule early return, dimensionless `std_perp <= std_para / n` collinearity guard (zero magic constants), `0.6 * f.gap` downward scan floor, `256.0` sparse-halo empty-space closing threshold, and `0.35` Shapely concave-hull ratio (`result.py`, visualization export only).

## 3. Preserved Open Empirical Cliffs in `stainmap.py` (Unchanged from `0.12.0` / `0.13.0`)

Five open empirical cliffs remain in `src/septum/stainmap.py` (`locate_stain` / `relabel_stain`, byte-identical to `0.12.0` and `0.13.0`; audited across 58 `0.5x / 2.0x` perturbations with `0.0%` false moves on sound/null slides):

| Constant (`src/septum/stainmap.py`) | Value | Classification | Role & Stress Sensitivity |
|---|---:|---|---|
| `SIDE` (`4 * FINE`, line 37) | `16` (`4 r`) | **OPEN CLIFF #5** | Smallest voting square side (`4` nuclear radii); halving/doubling drops weak-pancreas halves recall (`99.1% -> 48% / 0%`, verdict `"cannot tell"`), `0.0%` false moves. |
| `REACH` (`16 * FINE`, line 38) | `64` (`16 r`) | **OPEN CLIFF #6** | FFT displacement search radius (`16` nuclear radii); halving (`8 r`) drops weak-pancreas halves/turned recall (`0% / 11%`), `0.0%` false moves. |
| `_stands_out` tail quantiles (line 314) | `(0.90, 0.99)` | **OPEN CLIFF #7** | Upper-tail quantiles of the score map; shifting to `(0.95, 0.995)` can cause a turned weak pancreas to return `"sound"` with ~10% right (`0.0%` false moves on nulls). |
| `_even` local-mean blur width (`SIDE`, lines 228–229) | `16` (`1 sq`) | **OPEN CLIFF #8** | Local mean/variance smoothing width (`1` voting square); doubling (`2 sq`) can drop weak-pancreas turned recall (`0.0%` false moves). |
| `_MAX_FIRST_SCAN` (`_first_places`, lines 59, 505) | `16` | **OPEN CLIFF #9** | Candidate tiles scanned per scale in descending `says` order; halving to `8` misses `64x` random-nuclei noise seeds, while removing it slows hopeless whole slides `5–10x`. |

**Total open empirical cliffs in SEPTUM 0.21.0: 9** (4 core solver + 5 stain-registration; down from 29 in 0.13.0; 0 new constants added by v0.18.0 spatial moat, v0.19.0 valley-margin scale compensation, v0.20.0 rolling-frontier 3D engine, or v0.21.0 two-phase weighting and guided rescues — added solver.py AST literals strictly `[0.001, 6.0, 7.0]`, all `INFRA/NUMERICAL` or `DERIVED`).
