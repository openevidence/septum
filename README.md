# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, 2 µm binned Visium HD, and Panbiota `.pbx` spatial files).

Version 0.25.0 introduces **discovery of unstained cell types and missing nuclei** (replacing the former single-scale unseeded-cell heuristic with continuous hill-scale search on given-nucleus ladders), **zero-constant density-excess F1 reach and empirical visibility posterior mixing** (retiring both `_faded()` / open constant `#11` and the `0.5` midway posterior weight / open constant `#12` — reducing open empirical constants from **12 to 10** while curing the `100 µm` empty-margin isolated-cell reach overshoot from `0.9813` to **`0.4747`** background FP), **faster 2D/3D C++20 kernels** (exact-integer lazy 3D depth predicates, C++20 `K.places_rings`, fast scan with 2D stain-free early pruning after removing `_kinds`, and `1.24×–1.39×` faster stain-free runtime on Open-6 (`19.6%–27.9%` wall-time reduction) and `1.14×–1.35×` on MERSCOPE-6), and **zero-dependency `.pbx` ingestion** (local files and HTTP Range URLs, zero SciPy import) alongside deterministic Merkle provenance and unused-gene invariance.

On an untouched **pre-registered blind confirmation** (**10x Xenium Prime 5K FFPE Human Skin**, 29 tiles >= 100 cells, 63.1M used / 74.01M raw transcripts), when one cell type is unstained, overall cell F1 rises from 0.5551 to **0.5928** (+3.78 pp, 27 / 29 tiles improve; unstained cell type alone rises from 0.1487 to **0.3725**, 29 / 29 tiles improve); with half of nuclei missing, F1 rises from 0.4702 to **0.5343** (+6.41 pp, 26 / 29 tiles); with a quarter of nuclei, F1 rises from 0.3774 to **0.5082** (+13.08 pp, 24 / 29 tiles); with missing nuclei at random, F1 rises from 0.5829 to **0.5989** (+1.60 pp, 25 / 29 tiles); stain-free F1 holds at **0.484**; and `float32` agrees identically on **29 / 29** tiles. Across **144 held-out U-2 OS fields**, stain-free F1 rises from 0.6729 to **0.6761** (fg ARI 0.6495 to **0.6596**) and prior-guided F1 rises from 0.8054 to **0.8089**; on **Mouse Brain 3D**, prior-guided F1 rises from 0.7358 to **0.7440**; on **MERFISH Mouse Ileum**, `float32` vs. `float64` agreement rises from 0.8933 to **0.9980**; and across all pure-noise, depth-gradient, shuffle, seed, and 3D null families, false calls remain **0**.

## What's new in 0.25.1

- **Counted / binned nuclear-seed fix (`solver.py::_nearest_two`, zero new constants, `0` single-molecule drift):** On counted or binned inputs (`weights != None`, e.g., 2 µm Visium HD, 0.5 µm Stereo-seq, and weighted `.pbx` count matrices) with nuclei given, `0.24.0–0.25.0` discarded every nuclear molecule that did not sit on its nucleus's own density hill (~11% of nuclear molecules in packed tissue), costing ~3 points of F1 and dropping below a 5 µm Voronoi circle. Version 0.25.1 retains every nuclear molecule except off-home sub-record bleeds below one median record weight (`at = np.nonzero(nuc >= 0)[0]`), preserving `test_p2_1_weighted_homes_and_off_home_bleed_immune` and leaving all unweighted single-molecule inputs (`weights=None`) bit-identical to `0.25.0`:

| Counted / Binned Input (127 dev sets, all nuclei given) | v0.25.0 F1 | v0.25.1 F1 | Delta | 5 µm Circle | Sets Won / Lost |
|---|---:|---:|---:|---:|---:|
| 2 µm bins (Visium HD) | 0.584 | **0.613** | +0.029 | 0.620 | 124 / 3 |
| 0.5 µm bins, 1 µm blur (Stereo-seq) | 0.583 | **0.615** | +0.032 | 0.606 | 125 / 2 |
| 2 µm bins, 2 µm blur | 0.519 | **0.532** | +0.013 | 0.525 | 123 / 4 |
| Single molecules (no counts) | 0.673 | **0.673** | 0.000 | 0.662 | bit-identical |

- **`.pbx` pre-allocation counts-table validation (`src/septum/_pbx.py`):** Validates `t_cells` before allocating `np.empty(total_nnz)` so malformed negative chunk totals raise `PbxError` cleanly instead of `ValueError`.

## What's new in 0.25.0

- **Unstained cell types and missing nuclei (`solver.py`, `field_accel.hpp`, `reference.py`):** Evaluates unseeded density hills against the given-nucleus background mixture using continuous hill-scale search on the given-nucleus width ladder (retiring the legacy `nuclear_tops` and `missed_fit` kernels). Across 7 development tissues (up to 246 sets), F1 rises from 0.528 to **0.609** when one cell type is unstained (0.524 to **0.575** at 1/10 depth), 0.12 to **0.49** when only that type is evaluated, and 0.587 to **0.615** with random missing nuclei (0.549 to **0.582** at 1/10 depth), confirmed blind on untouched FFPE Human Skin (table below).
- **Zero-constant density-excess F1 reach & empirical visibility posterior (`solver.py`):**
  - Replaces `_faded()` (retiring open constant `#11`, `1 * log(n)`) with `above(doubtful) = max(1 - density(doubtful) / density(d), 0)` evaluated through `_reach(..., doubt=1.0)`. Caps isolated-cell reach both with `0 µm` margin (`8.06 µm`, `0.4983` bg FP) and with a **`100 µm` empty glass margin** (`7.80 µm`, **`0.4747`** bg FP vs. `0.9813` in 0.24.0), improving precision and F1 on thin tissue without re-opening empty-margin overshoot.
  - Replaces the `0.5 * (least + most)` posterior mix (retiring open constant `#12`) with empirical nuclear-hill visibility `vis * least + (1 - vis) * most` (`vis = clip(base, 0, 1)`), reducing guided expected calibration error (ECE) across **9 / 9** real-tissue cohorts while keeping `0` zero-posterior assigned calls.
  - Removes `_kinds()` pre-splitting and its dead survey supply (`HOOD`, `f.survey`, `_told`, `_surveyed`, `_sizes`) while keeping `w = sqrt(s * ruler)` and outer residual peeling (`_without`), unlocking certified branch-and-bound early pruning in **2D stain-free** scans (`1.24×–1.39×` faster stain-free runtime on Open-6 and `1.14×–1.35×` on MERSCOPE-6) and lifting 144 held-out U-2 OS stain-free fg ARI (`0.6495 -> 0.6596`).
- **Exact-integer 3D depth predicates, C++20 `K.places_rings`, `.pbx` ingestion, & provenance (`frontier_3d.hpp`, `field_accel.hpp`, `_pbx.py`, `io.py`, `result.py`):**
  - Exact integer-arithmetic lazy 3D depth sorting prevents repeated-z tie corruption (`36 -> 144` repeated-z stress test passes with exact parity).
  - Moves dyadic radial ring exposure (`_places`) into C++20 (`K.places_rings`), cuts unused-gene drift (`+2,000` unused gene IDs -> `0` cell diffs), and verifies whole-slide `+1e12` float64 translation invariance (`0` cell flips).
  - Adds zero-dependency Panbiota `.pbx` spatial ingestion (`load_pbx`, auto-detected inside `load_transcripts` and `septum <path_or_url.pbx> -o <out_dir>`, supporting local files and HTTP Range URLs with CRC-32 checks and zero SciPy import) and deterministic Merkle provenance hashes on `SegmentationResult`.
- **Honest limitations, caveats, & audited constants (`12 -> 10` open empirical constants):**
  1. **Thin-tissue and shifted-outline false added cells (all nuclei given):** When all nuclei are already provided, low-depth tissue and shifted outlines can still trigger false added cells. On blind FFPE Human Skin (all nuclei), overall F1 moves from 0.7118 to **0.7049** (-0.0069; within the registered `[-0.012, +0.008]` band), with all loss concentrated on 3 thin edge tiles (44–162 tx/cell, 591 added cells, 11% on unsegmented DAPI vs. 3.6% chance); on 1/10-depth Prostate, 5,281 added cells (6% on unsegmented DAPI) shift F1 0.624 to 0.608; and on Open-6 CosMx lung 9 (where vendor outlines sit 9–14 µm off DAPI on parts of the slide; 58% of added cells sit on DNA beside the outlines vs. 36% by chance), prior F1 shifts 0.6528 to **0.5389** (bringing Open-6 prior mean from 0.6877 to **0.6679**, while clean CosMx lung 12 rises 0.6567 to 0.6594 and all three Xenium ROIs rise +0.0024 to +0.0073: kidney cancer 0.8504 to 0.8577, kidney healthy 0.6321 to 0.6346, lung cancer 0.6406 to 0.6430). On 1/10-depth Open-6, prior mean shifts 0.6193 to **0.6000** (Xenium 3: 0.6426 to **0.6323**).
  2. **Oracle-radius circle comparator on Skin:** On blind FFPE Human Skin, the best of three fixed Voronoi radii chosen using reference truth reaches 0.591 (one cell type unstained) and 0.724 (all nuclei), comparable to SEPTUM's 0.5928 and 0.7049 without tuning.
  3. **Guided runtime & mixed tissue/noise boundary:** Continuous unseeded-cell search adds +0.06 to +1.06 s on 2D Open-6 prior runs (+4.8 s on tall 416-layer 3D guided; +4% on FFPE Skin) while 2D stain-free runs **1.24×–1.39× faster** on Open-6 (**19.6%–27.9%** wall-time reduction) and **1.14×–1.35× faster** on MERSCOPE-6 (**12.0%–25.7%** wall-time reduction). On an artificial half-tissue / half-uniform-Poisson knife-cut slide (`xenium_hlung_cancer_roi` left half + uniform Poisson right half), 3 de novo border-strip cells sit in the right Poisson half just past the vertical cut (`n_left = 0`, centroids at `+7.86, +9.36, and +10.60 µm`, furthest molecule at `+16.012 µm`, **`0` cells past `xmid + 17 µm` / `[xmid + 17..249 µm]`**, and **`0` right-half cells** when a `20 µm` empty gap separates tissue from noise), while all pure-noise, depth-gradient, shuffle, seed, and 3D null families remain strictly **0**. On `repro_p03` Part B (15% missing nuclei), the unsegmented cells are now recovered as new cells (`0.9998` assigned to de novo cells rather than left unassigned).
  4. **Historical Lymph Node denominator & audited constants:** The multi-tissue 49-tile Xenium Prime 5K FFPE Human Lymph Node benchmark uses 232.65M raw tx -> 202.17M QC-kept across 62 tiles -> 201.98M in the 49 scored >= 100-cell tiles (after excluding 30.39M qv < 20 and 85,327 unassigned codewords). Open empirical constants drop from 12 in 0.24.0 to **10** in 0.25.0 (`5` core solver + `5` `stainmap.py`; down from 29 in 0.13.0); see [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md) and [CLAIM.md](CLAIM.md).

## Pre-Registered Blind Confirmation — 10x Xenium Prime 5K FFPE Human Skin (29 tiles, 63.1M used / 74.01M raw tx)

| Condition (29 tiles >= 100 cells) | v0.24.0 F1 | v0.25.0 F1 | Delta | Tiles Won |
|---|---:|---:|---:|---:|
| One cell type unstained (full depth) | 0.5551 | **0.5928** | +0.0378 | 27 / 29 |
| Unstained cell type alone | 0.1487 | **0.3725** | +0.2238 | 29 / 29 |
| Missing at random (same count) | 0.5829 | **0.5989** | +0.0160 | 25 / 29 |
| Half of nuclei given | 0.4702 | **0.5343** | +0.0641 | 26 / 29 |
| Quarter of nuclei given | 0.3774 | **0.5082** | +0.1308 | 24 / 29 |
| All nuclei given (full depth) | 0.7118 | 0.7049 | -0.0069 | 11 / 29 |

## Extended Real-Tissue Cohorts (0.24.0 vs. 0.25.0, paired 8-thread CPU)

| Cohort | Evaluation | v0.24.0 SF F1 | v0.25.0 SF F1 | v0.24.0 Prior F1 | v0.25.0 Prior F1 |
|---|---|---:|---:|---:|---:|
| MERFISH U-2 OS (144 held-out fields) | Held-out (paired Spot) | 0.6729 | **0.6761** (fg 0.6495 to 0.6596) | 0.8054 | **0.8089** |
| MERFISH U-2 OS (20 dev fields) | Dev (paired Spot) | 0.7254 | 0.7254 | 0.8207 | **0.8250** |
| Xenium Prime 5K Ovarian Cancer (10 shallow dev tiles) | Dev (paired Spot) | — | — | 0.7710 | 0.7707 (fg 0.5888 to 0.6042) |
| Xenium Prime 5K Mouse Brain (3 dev tiles, 3D z) | Dev (paired Spot) | 0.4098 | 0.4098 | 0.7358 | **0.7440** |
| MERFISH Mouse Ileum (820k tx, full depth) | Dev (paired Spot) | 0.2826 | 0.2826 | 0.2761 | **0.2764** (f32 ARI 0.8933 to 0.9980) |
| Open-6 1/10-depth (6 slides; Xenium 3 ROIs) | Dev (paired Spot) | — | — | 0.6193 (0.6426) | 0.6000 (0.6323) |

## 3D Volumetric & 2D Sparse Speed/RAM Benchmarks (0.24.0 vs. 0.25.0, 8 threads, n = 3 AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.24.0 Wall (s) | v0.25.0 Wall (s) | Delta | v0.24.0 RSS (MiB) | v0.25.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| Tall 3D 5x5x64 SF (640k tx, 411 layers) | 3.94 | 4.06 | +0.12 s | 224.8 | 228.5 | +3.7 MiB |
| Deep 3D 5x5x64 Guided (640k tx, 416 layers) | 6.90 | 11.71 | +4.81 s | 234.1 | 293.9 | +59.9 MiB |
| 3D Vertical Occlusion 40 µm SF (160k tx, 255 layers) | 1.17 | 1.13 | -0.04 s | 144.8 | 147.6 | +2.8 MiB |
| Sparse Empty-Glass 2D Diagonal (30k tx) | 0.36 | 0.31 | -0.06 s | 72.6 | 77.3 | +4.7 MiB |

## Separated-Cell MERSCOPE Benchmarks (`S-BIAD3825`, 0.24.0 vs. 0.25.0, strict free-cytoplasm `cyto_F1_1to1`)

| Region (CC BY 4.0 `S-BIAD3825`, 24.3M tx) | v0.24.0 SF F1 | v0.25.0 SF F1 | v0.24.0 Prior F1 | v0.25.0 Prior F1 | v0.24.0 Prior fg ARI | v0.25.0 Prior fg ARI |
|---|---:|---:|---:|---:|---:|---:|
| MERSCOPE 7M (dev) | 0.6585 | 0.6585 | 0.9097 | 0.9095 | 0.9338 | 0.9344 |
| MERSCOPE 14M (dev) | 0.6763 | 0.6763 | 0.8900 | 0.8901 | 0.9451 | 0.9450 |
| MERSCOPE 7C (held-out) | 0.6321 | 0.6321 | 0.9050 | 0.9051 | 0.8850 | 0.8885 |
| MERSCOPE 7H (held-out) | 0.6299 | 0.6299 | 0.8977 | 0.8976 | 0.9307 | 0.9307 |
| MERSCOPE 14C (held-out) | 0.6167 | 0.6167 | 0.8966 | 0.8964 | 0.9164 | 0.9167 |
| MERSCOPE 14H (held-out) | 0.7034 | 0.7034 | 0.9093 | 0.9091 | 0.9491 | 0.9487 |
| **6-Region Mean** | **0.6528** | **0.6528** | **0.9014** | **0.9013** | **0.9267** | **0.9273** |

## Open-6 Paired Benchmarks (0.24.0 vs. 0.25.0, 10.61M transcripts, live 8-thread CPU)

Note: `fg ARI` and `ba ARI` are computed over all foreground transcripts (`ref > 0`).

### Stain-free accuracy (0.24.0 vs. 0.25.0)

| Dataset | v0.24.0 SF F1 | v0.25.0 SF F1 | v0.24.0 SF fg ARI | v0.25.0 SF fg ARI | v0.25.0 SF ba ARI | v0.25.0 SF IoU | v0.25.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4434 | 0.4434 | 0.6565 | 0.6565 | 0.6565 | 0.5417 | 0.1358 |
| CosMx lung 6 (4.03M) | 0.3876 | 0.3876 | 0.5604 | 0.5604 | 0.5606 | 0.4614 | 0.0547 |
| CosMx lung 9 (2.99M) | 0.4000 | 0.4000 | 0.5051 | 0.5051 | 0.5051 | 0.4039 | 0.0769 |
| Xenium kidney cancer | 0.6107 | 0.6107 | 0.6456 | 0.6456 | 0.6458 | 0.5082 | 0.1013 |
| Xenium kidney healthy | 0.5181 | 0.5181 | 0.5380 | 0.5380 | 0.5380 | 0.3735 | 0.0690 |
| Xenium lung cancer | 0.4032 | 0.4032 | 0.5174 | 0.5174 | 0.5174 | 0.2642 | 0.1272 |
| **Mean / Median** | **0.4605** | **0.4605** | **0.5705** | **0.5705** | **0.5706** | **0.4255** | **0.0941** |

### Prior-guided accuracy (0.24.0 vs. 0.25.0)

| Dataset | v0.24.0 Prior F1 | v0.25.0 Prior F1 | v0.24.0 Prior fg ARI | v0.25.0 Prior fg ARI | v0.25.0 Prior ba ARI | v0.25.0 Prior IoU | v0.25.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6567 | 0.6594 | 0.0184 | 0.0180 | 0.9293 | 0.8538 | 0.1209 |
| CosMx lung 6 (4.03M) | 0.6934 | 0.6739 | 0.2066 | 0.3288 | 0.9242 | 0.8301 | 0.0657 |
| CosMx lung 9 (2.99M) | 0.6528 | 0.5389 | 0.0188 | 0.2263 | 0.8057 | 0.7826 | 0.0785 |
| Xenium kidney cancer | 0.8504 | 0.8577 | 0.2027 | 0.1925 | 0.9769 | 0.9054 | 0.0662 |
| Xenium kidney healthy | 0.6321 | 0.6346 | 0.0103 | 0.0124 | 0.9233 | 0.7586 | 0.0346 |
| Xenium lung cancer | 0.6406 | 0.6430 | 0.4619 | 0.4749 | 0.8157 | 0.7317 | 0.0768 |
| **Mean / Median** | **0.6877** | **0.6679** | **0.1531** | **0.2088** | **0.8959** | **0.8104** | **0.0738** |

### CPU speed and host RAM benchmarks (0.24.0 vs. 0.25.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.24.0 Wall (s) | v0.25.0 Wall (s) | Delta | v0.24.0 RSS (MiB) | v0.25.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 4.53 | 3.57 | -0.95 s | 475.1 | 479.3 | +4.2 MiB |
| CosMx lung 12 (3.27M) Prior | 6.83 | 6.90 | +0.07 s | 637.9 | 624.5 | -13.4 MiB |
| CosMx lung 6 (4.03M) SF | 4.98 | 3.87 | -1.11 s | 558.8 | 557.3 | -1.5 MiB |
| CosMx lung 6 (4.03M) Prior | 6.20 | 7.14 | +0.94 s | 704.6 | 716.3 | +11.7 MiB |
| CosMx lung 9 (2.99M) SF | 3.23 | 2.33 | -0.90 s | 436.6 | 433.0 | -3.6 MiB |
| CosMx lung 9 (2.99M) Prior | 4.06 | 5.12 | +1.06 s | 610.5 | 594.7 | -15.8 MiB |
| CosMx lung 12 FOV 1 (1.15M) Prior | 2.17 | 2.37 | +0.20 s | 245.2 | 255.2 | +10.0 MiB |
| Xenium lung cancer SF | 0.38 | 0.30 | -0.08 s | 92.8 | 90.3 | -2.4 MiB |
| Xenium lung cancer Prior | 0.39 | 0.46 | +0.07 s | 102.8 | 94.9 | -7.9 MiB |
| Xenium healthy kidney SF | 0.26 | 0.21 | -0.05 s | 70.1 | 69.5 | -0.6 MiB |
| Xenium healthy kidney Prior | 0.24 | 0.29 | +0.06 s | 68.3 | 70.5 | +2.2 MiB |
| Xenium kidney cancer SF | 0.28 | 0.21 | -0.07 s | 67.9 | 72.1 | +4.1 MiB |
| Xenium kidney cancer Prior | 0.23 | 0.33 | +0.10 s | 66.6 | 67.9 | +1.3 MiB |
| Stain registration CosMx lung 12 FOV 1 | 7.60 | 7.62 | +0.02 s | 401.7 | 401.8 | +0.0 MiB |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0–v0.25.0 build on the same C++20 spatial-field core, adding CPU/RAM speedups, uncapped 3D volumetric segmentation, sub-micron optical-burst rejection, rolling-frontier memory scaling, two-phase stain-free weighting, nuclear-width rim-height guided segmentation, continuous unstained cell-type discovery, zero-constant density-excess F1 reach and visibility posterior mixing, and zero-dependency `.pbx` ingestion tabulated above):*

![SEPTUM v0.15.0 benchmark overview](figures/plate_v0150_benchmark_overview.png)

<details>
<summary>Historical v0.3.0 benchmark plates (superseded by v0.15.0 above)</summary>

*Historical version 0.3.0 figures from the legacy solver architecture; see the version 0.25.0 tables and plate above for current accuracy, recall, symmetry, and runtime measurements.*

![Historical SEPTUM v0.3.0 benchmark overview](figures/plate1_benchmark_overview.png)

![Historical SEPTUM v0.3.0 holdout, megascale, and downstream biology](figures/plate2_scale_blind_and_biology.png)

</details>

## Installation

```bash
pip install septum
```

Optional extras for file I/O (`pandas`, `pyarrow`, `anndata`, `shapely`):

```bash
pip install "septum[io]"
```

From source (requires a C++20 compiler; zero OpenMP dependency on Linux and macOS):

```bash
pip install .
```

## Quick Start

### Python API

```python
import septum

# Load transcripts from Xenium, CosMx, MERFISH, CSV/Parquet, or Panbiota .pbx (local or HTTP Range URL)
tx = septum.load_transcripts("transcripts.parquet")

# Stain-free segmentation (zero tuning knobs)
res = septum.segment(tx["x"], tx["y"], tx["gene_id"], z=tx["z"], n_threads=8)

# Or prior-guided segmentation with nuclear labels
res_prior = septum.segment(
    tx["x"], tx["y"], tx["gene_id"], z=tx["z"],
    prior_cell_id=tx["prior_cell_id"],
    n_threads=8,
    gene_names=tx["gene_names"],
    compute_polygons=True,
)

# Export cell-by-gene AnnData and GeoJSON cell polygons
res_prior.save_anndata(
    "cells.h5ad", tx["x"], tx["y"], tx["gene_id"],
    z=tx["z"], gene_names=tx["gene_names"],
)
res_prior.save_geojson("cells.geojson")
```

### Blind 2D Nuclear-Stain Registration (`locate_stain` / `relabel_stain`)

```python
import septum

u, facts = septum.locate_stain(
    tx["x"], tx["y"], tx["gene_id"], tx["prior_cell_id"], n_threads=8
)
if facts["verdict"] == "moved":
    fixed_prior = septum.relabel_stain(
        tx["x"], tx["y"], tx["prior_cell_id"], u, facts["radius"], n_threads=8
    )
    res = septum.segment(
        tx["x"], tx["y"], tx["gene_id"], prior_cell_id=fixed_prior, n_threads=8
    )
```

### Command Line

```bash
septum transcripts.parquet -o out_dir -t 8 --polygons
septum sample.pbx -o out_dir -t 8 --no-prior
```

<details>
<summary>Historical benchmark record (v0.10.0 independent 15-dataset unseen evaluation &amp; v0.12.0 stain registration)</summary>

- **v0.12.0 blind 2D nuclear-stain registration (`locate_stain`, preserved intact in 0.25.0):** Rescues 19/19 displaced public CosMx lung fields (median 1:1 cytoplasm F1 rises 0.3195 to 0.6264, +30.7 pp; 0.6276 even with MALAT1 and NEAT1 deleted), moves 0 of 56.9M transcripts across 5 whole sound Xenium slides, and returns `"cannot tell"` on 287/287 adversarial null windows.
- **v0.10.0 independent 15-dataset unseen evaluation (8 Xenium, 4 MERSCOPE, 3 CosMx):** Prior 1:1 cytoplasm F1 reached 0.7368 (undefeated vs. ProSeg 3.2.0 +0.2447 and Baysor 0.9.0 +0.2941, +0.0098 over 5 µm expansion at cleaner MECR -0.0025).

</details>

## Documentation & Citation

- Mathematical derivation & architecture: [METHOD.md](METHOD.md)
- Constant sensitivity audit (29 to 10 open empirical constants): [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- Formal safety & numerical contracts: [CLAIM.md](CLAIM.md)
- Full release history: [CHANGELOG.md](CHANGELOG.md)
- License: Apache-2.0 (`LICENSE`). Citation metadata: [CITATION.cff](CITATION.cff).
