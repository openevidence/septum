# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.23.0 adds **unseeded-cell recovery in prior-guided mode** (inferring the fraction of stained nuclei via a 50/50 point-null Bayesian occupancy model in C++20 `missed_fit` and `nuclear_tops` with zero SciPy calls), **zero-SciPy 2D/3D spatial-disk split-gene nuclear vouching** for low-depth fields (`+13.03 pp` on 1/10-depth Open-6, `+26.30 pp` on 1/10-depth Xenium, `+2.34 pp` on 144 held-out U-2 OS fields), and **continuous minimax reach interpolation**, while keeping **100% bit-exact stain-free accuracy**, **zero new empirical cliff constants** (`0` added Python AST literals vs. 0.22.0; open empirical constants unchanged at 10 in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)), and **0 false calls** across all 5 null classes and 12 extended adversarial null families.

Confirmed blind in a single pre-registered evaluation on the untouched 232.65M-molecule **10x Xenium Prime 5K FFPE Human Lymph Node Reactive Hyperplasia** section (49 tiles with >= 100 cells, 707,346 unique cells / 718,155 tile cell pieces; raw per-tile receipts in [benchmarks/lymph_node_once.json](benchmarks/lymph_node_once.json), alongside [benchmarks/prostate_once.json](benchmarks/prostate_once.json)), frozen 0.23.0 passes **9 of 9 pre-registered predictions** over 0.22.0: half of nuclei missing rises 0.3359 to **0.5217** (+18.58 pp, 48/49 tiles won, vs. 0.3477 for the best fixed circle), a quarter of nuclei present rises 0.1894 to **0.4557** (+26.63 pp, 45/49 tiles won), half of nuclei at 1/3 depth rises 0.3207 to **0.4960** (48W/0L/1T) and at 1/10 depth rises 0.2952 to **0.4214** (41W/5L/3T), inner-45% cores with half missing rises 0.4022 to **0.5474** (+14.52 pp, 49/49 clean sweep), all nuclei at 1/10 depth rises 0.6051 to **0.6174** (+1.23 pp), and stain-free is **49/49 bit-identical** (0.3545). Across **144 held-out U-2 OS fields**, guided F1 jumps 0.7824 to **0.8058** (+2.34 pp) and fg ARI jumps 0.7479 to **0.7721** (+2.42 pp); across **S-BIAD3825 MERSCOPE** (24.3M tx, 6 regions), guided F1 rises or ties on **6/6 regions** (0.9010 to **0.9014**) with 6/6 bit-exact stain-free; and on simulated partial-nuclei fields (50 tx/cell, 80% stained), wrong-cell spillover drops 191x on gapped tissue (0.1721 to **0.0009**, F1 0.8264 to **0.9991**) and 2.7x on packed tissue (0.1610 to **0.0599**, F1 0.8166 to **0.9364**).

## What's new in 0.23.0

- **Unseeded-cell recovery with 50/50 point-null occupancy model (`field_accel.hpp`, `_core.cpp`, `solver.py`, `reference.py`):** Compares nuclear-gene enrichment (`K.nuclear_tops`) across seeded and unseeded density hills and fits a 20-grid occupancy model (`K.missed_fit`, parallelized across threads in C++20 with bit-exact `CPU == reference.py` parity) placing a 0.5 point-null prior on complete staining (`q = 1`). When substantial unstained cells exist, missing hills are claimed as de novo cells and reach is calibrated strictly from given nuclei, preventing stained cells from spilling over into unstained neighbors while keeping `0` added cells on complete synthetic tissues and `0` false calls across all noise and blurred controls.
- **Zero-SciPy 2D/3D spatial-disk split-gene nuclear vouching (`solver.py`):** When coarse stain-free density is silent on low-depth or sparse tissues, partitions transcripts strictly by nearest nuclear centroid inside each uniform 2D disk (`R^2 = 2 * mean(d^2)`) or 3D ball (`R^2 = (5/3) * mean(d^2)`) using C++20 `K.nearest` (zero SciPy imports), excludes the full coarse block for leave-one-out gene tables, requires symmetric `2 * min(E_0, E_1)` agreement across both gene halves, and enforces majority inner-core self-label occupancy (`p_self > 0.5`), rescuing 1/10-depth Open-6 (+13.03 pp, Xenium +26.30 pp) and sparse U-2 OS fields (+2.34 pp) with **0/12** leaks on 7–10 µm blurred Open-6 tissue, **0** on 10 µm blurred Ileum, **0/18** on 15–40 µm blurred tissues with priors, and **0/18** on compact 4 µm painted fake disks over smoothed tissue.
- **Continuous minimax reach interpolation & warning polish (`solver.py`, `reference.py`):** Replaces discrete `s/8` reach bin snapping with continuous linear interpolation (raising float32-vs-float64 ARI on Ileum from 0.8486 to 0.8933 with exact `reference.nearest` squared-distance parity) and clarifies the 3D-to-2D `UserWarning` message (`"Axial (z) layers did not separate; using 2D segmentation."`).
- **Honest tradeoffs, DAPI microscopy verification, & blind Lymph Node caveats vs. 0.22.0:**
  1. **Blind Lymph Node all-nuclei caveats (49 tiles, 707,346 unique cells / 718,155 tile cell pieces):** (a) All-nuclei F1 is level with plain 5 µm circles (0.7149 vs. 0.7209; molecule-weighted 0.709 vs. 0.707); (b) all-nuclei fg ARI is 0.3063 vs. 0.8182 for 5 µm circles (10% unassigned vs. 6%, 0.0160 below 0.22.0's 0.3223); (c) the -0.0055 all-nuclei F1 dip vs. 0.22.0 (0.7204 to 0.7149) comes from 3 small tiles (681, 1,464, and 1,018 cells, accounting for 338 of 345 added cells; 46 of 49 tiles lose nothing); (d) at 1/10 depth, 3 small tiles return 0 cells (vs. 4 in 0.22.0).
  2. **Direct DAPI microscopy verification of extra all-nuclei cells:** With all nuclei given, the few added de novo cells sit on an unsegmented DAPI nucleus 4x–6x as often as chance in prostate (32.8% vs. 5.4%, 1,384 cells) and ovary (20.4% vs. 5.0%, 626 cells), though most remain errors; in the blind lymph node confirmation (344 added cells across 3 small tiles out of 707,346 cells), DAPI does not support them (15.7% vs. 12.1% chance) and they are counted as errors.
  3. **Guided runtime & minor complete-nuclei tradeoffs:** Unseeded-cell checking adds +10% to +25% guided wall time on typical tissues (MERSCOPE-6 +7% to +9%; blind lymph node 1.16x all nuclei [4.4 to 5.1 s/tile] and 1.45x half nuclei; CosMx lung 6 +14%, lung 9 +17%, lung 12 +43% where second-pass width refinement triggers on 253 added cells) and +10 to +107 MiB peak host RSS on 3M–4M CosMx prior runs while leaving stain-free wall time and outputs unchanged (6/6 Open-6 and 6/6 MERSCOPE stain-free bit-exact). Complete-nuclei F1 shifts slightly on Open-6 mean (0.6898 to 0.6877, -0.21 pp; median 1:many F1 rises 0.6583 to 0.6591 and median IoU rises 0.8114 to 0.8137, while mean IoU rises 0.8102 to 0.8106) and Brain 3-tile mean (0.7438 to 0.7359, -0.79 pp).

## Extended Real-Tissue & Blind Confirmation Summary (0.22.0 vs. 0.23.0)

| Cohort | Evaluation | v0.22.0 SF F1 | v0.23.0 SF F1 | v0.22.0 Prior F1 | v0.23.0 Prior F1 |
|---|---|---:|---:|---:|---:|
| Xenium Prime 5K FFPE Human Lymph Node (232.65M tx, 49 tiles, all nuclei) | Blind confirmation | 0.3545 | **0.3545** (exact) | 0.7204 | 0.7149 |
| Xenium Prime 5K Human Lymph Node (half nuclei, full / 1/3 / 1/10 depth) | Blind confirmation | — | — | 0.3359 / 0.3207 / 0.2952 | **0.5217 / 0.4960 / 0.4214** |
| Xenium Prime 5K Human Lymph Node (quarter nuclei, full / 1/3 / 1/10 depth) | Blind confirmation | — | — | 0.1894 / 0.1833 / 0.1750 | **0.4557 / 0.4045 / 0.2867** |
| Xenium Prime 5K Human Lymph Node (half of inner 45% cores, 49 tiles) | Blind confirmation | — | — | 0.4022 | **0.5474** (49W/0L) |
| Xenium Prime 5K Human Lymph Node (all nuclei, 1/10 depth, 49 tiles) | Blind confirmation | — | — | 0.6051 | **0.6174** |
| Open-6 1/10-depth (6 slides; Xenium 3 ROIs) | Dev (paired Spot) | — | — | 0.5034 (0.4085) | **0.6337 (0.6715)** |
| MERFISH U-2 OS (144 held-out fields) | Held-out (paired Spot) | 0.6329 | **0.6329** (exact) | 0.7824 | **0.8058** (fg 0.7479 to 0.7721) |
| MERFISH U-2 OS (20 dev fields) | Dev (paired Spot) | 0.6856 | **0.6856** (exact) | 0.8249 | 0.8207 (fg 0.7928 to 0.7889) |
| Xenium Prime 5K Ovarian Cancer (10 shallow dev tiles) | Dev (paired Spot) | — | — | 0.7700 | **0.7710** (fg 0.6083 to 0.5891) |
| Xenium Prime 5K Mouse Brain (3 dev tiles, 3D z) | Dev (paired Spot) | 0.4031 | **0.4031** (exact) | 0.7438 | 0.7359 |
| MERFISH Mouse Ileum (820k tx, full depth) | Dev (paired Spot) | 0.2771 | **0.2771** (exact) | 0.2763 | 0.2761 |

## 3D Volumetric & 2D Sparse Speed/RAM Benchmarks (0.22.0 vs. 0.23.0, 8 threads, n = 3 AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.22.0 Wall (s) | v0.23.0 Wall (s) | Delta | v0.22.0 RSS (MiB) | v0.23.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| Tall 3D 5x5x64 SF (640k tx, 608 layers) | 3.38 | 3.39 | +0.01 s | 196.0 | 198.6 | +2.7 MiB |
| Deep 3D 5x5x64 Guided (640k tx, 416 layers) | 4.99 | 5.04 | +0.05 s | 231.3 | 232.7 | +1.4 MiB |
| 3D Vertical Occlusion 40 µm SF (160k tx, 294 layers) | 0.83 | 0.83 | +0.00 s | 135.1 | 138.2 | +3.1 MiB |
| Sparse Empty-Glass 2D Diagonal (30k tx) | 0.25 | 0.26 | +0.00 s | 71.1 | 71.8 | +0.7 MiB |

## Separated-Cell MERSCOPE Benchmarks (`S-BIAD3825`, 0.22.0 vs. 0.23.0, strict free-cytoplasm `cyto_F1_1to1`)

| Region (CC BY 4.0 `S-BIAD3825`, 24.3M tx) | v0.22.0 SF F1 | v0.23.0 SF F1 | v0.22.0 Prior F1 | v0.23.0 Prior F1 | v0.22.0 Prior fg ARI | v0.23.0 Prior fg ARI |
|---|---:|---:|---:|---:|---:|---:|
| MERSCOPE 7M (dev) | 0.6116 | 0.6116 | 0.9094 | 0.9097 | 0.9341 | 0.9338 |
| MERSCOPE 14M (dev) | 0.6908 | 0.6908 | 0.8900 | 0.8900 | 0.9451 | 0.9451 |
| MERSCOPE 7C (held-out) | 0.5910 | 0.5910 | 0.9041 | 0.9050 | 0.8980 | 0.8850 |
| MERSCOPE 7H (held-out) | 0.6169 | 0.6169 | 0.8973 | 0.8977 | 0.9310 | 0.9307 |
| MERSCOPE 14C (held-out) | 0.6347 | 0.6347 | 0.8961 | 0.8966 | 0.9177 | 0.9164 |
| MERSCOPE 14H (held-out) | 0.7186 | 0.7186 | 0.9088 | 0.9093 | 0.9494 | 0.9491 |
| **6-Region Mean** | **0.6439** | **0.6439** | **0.9010** | **0.9014** | **0.9292** | **0.9267** |

## Open-6 Paired Benchmarks (0.22.0 vs. 0.23.0, 10.61M transcripts, live 8-thread CPU)

Note: `fg ARI` and `ba ARI` are computed over all foreground transcripts (`ref > 0`).

### Stain-free accuracy (0.22.0 vs. 0.23.0, 6/6 bit-exact)

| Dataset | v0.22.0 SF F1 | v0.23.0 SF F1 | v0.22.0 SF fg ARI | v0.23.0 SF fg ARI | v0.23.0 SF ba ARI | v0.23.0 SF IoU | v0.23.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4466 | 0.4466 | 0.6567 | 0.6567 | 0.6567 | 0.5324 | 0.1415 |
| CosMx lung 6 (4.03M) | 0.4122 | 0.4122 | 0.5887 | 0.5887 | 0.5896 | 0.4592 | 0.0674 |
| CosMx lung 9 (2.99M) | 0.3990 | 0.3990 | 0.5048 | 0.5048 | 0.5048 | 0.4066 | 0.0759 |
| Xenium kidney cancer | 0.6173 | 0.6173 | 0.5891 | 0.5891 | 0.5894 | 0.5540 | 0.0964 |
| Xenium kidney healthy | 0.5157 | 0.5157 | 0.5412 | 0.5412 | 0.5412 | 0.3747 | 0.0682 |
| Xenium lung cancer | 0.4089 | 0.4089 | 0.4889 | 0.4889 | 0.4889 | 0.2795 | 0.1224 |
| **Mean / Median** | **0.4666** | **0.4666** | **0.5616** | **0.5616** | **0.5618** | **0.4344** | **0.0953** |

### Prior-guided accuracy (0.22.0 vs. 0.23.0, 3/4 membrane/multimodal slides positive)

| Dataset | v0.22.0 Prior F1 | v0.23.0 Prior F1 | v0.22.0 Prior fg ARI | v0.23.0 Prior fg ARI | v0.23.0 Prior ba ARI | v0.23.0 Prior IoU | v0.23.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6649 | 0.6568 | 0.0179 | 0.0187 | 0.9269 | 0.8530 | 0.1203 |
| CosMx lung 6 (4.03M) | 0.6928 | 0.6934 | 0.2088 | 0.2066 | 0.9287 | 0.8291 | 0.0643 |
| CosMx lung 9 (2.99M) | 0.6512 | 0.6528 | 0.0209 | 0.0188 | 0.8878 | 0.7984 | 0.0862 |
| Xenium kidney cancer | 0.8530 | 0.8503 | 0.2231 | 0.2027 | 0.9763 | 0.9023 | 0.0663 |
| Xenium kidney healthy | 0.6369 | 0.6321 | 0.0104 | 0.0103 | 0.9581 | 0.7500 | 0.0343 |
| Xenium lung cancer | 0.6401 | 0.6406 | 0.4796 | 0.4619 | 0.8157 | 0.7308 | 0.0771 |
| **Mean / Median** | **0.6898** | **0.6877** | **0.1601** | **0.1532** | **0.9156** | **0.8106** | **0.0747** |

### CPU speed and host RAM benchmarks (0.22.0 vs. 0.23.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.22.0 Wall (s) | v0.23.0 Wall (s) | Delta | v0.22.0 RSS (MiB) | v0.23.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 3.64 | 3.64 | +0.00 s | 438.5 | 450.6 | +12.2 MiB |
| CosMx lung 12 (3.27M) Prior | 3.56 | 5.09 | +1.53 s | 439.5 | 535.9 | +96.4 MiB |
| CosMx lung 6 (4.03M) SF | 4.10 | 4.10 | -0.00 s | 509.9 | 530.2 | +20.3 MiB |
| CosMx lung 6 (4.03M) Prior | 4.24 | 4.83 | +0.59 s | 494.2 | 594.8 | +100.6 MiB |
| CosMx lung 9 (2.99M) SF | 2.87 | 2.88 | +0.01 s | 400.7 | 413.7 | +12.9 MiB |
| CosMx lung 9 (2.99M) Prior | 2.87 | 3.36 | +0.49 s | 376.1 | 483.1 | +107.0 MiB |
| CosMx lung 12 FOV 1 (1.15M) Prior | 1.22 | 1.48 | +0.26 s | 178.7 | 221.1 | +42.4 MiB |
| Xenium lung cancer SF | 0.34 | 0.34 | +0.00 s | 86.0 | 86.7 | +0.7 MiB |
| Xenium lung cancer Prior | 0.26 | 0.31 | +0.05 s | 82.7 | 92.4 | +9.6 MiB |
| Xenium healthy kidney SF | 0.24 | 0.24 | +0.00 s | 64.8 | 65.7 | +0.9 MiB |
| Xenium healthy kidney Prior | 0.15 | 0.19 | +0.04 s | 67.3 | 67.8 | +0.4 MiB |
| Xenium kidney cancer SF | 0.23 | 0.23 | -0.00 s | 62.4 | 64.1 | +1.7 MiB |
| Xenium kidney cancer Prior | 0.18 | 0.19 | +0.02 s | 66.1 | 64.9 | -1.1 MiB |
| Stain registration CosMx lung 12 FOV 1 | 6.42 | 6.39 | -0.03 s | 374.4 | 373.8 | -0.5 MiB |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0–v0.18.0 match v0.15.0 bit-for-bit on Open-6 while adding CPU speedups, RAM reductions, the uncapped 3D volumetric engine, and sub-micron optical-burst rejection; v0.19.0–v0.23.0 add separated-cell MERSCOPE valley-margin scale compensation, the bit-exact 2D/3D rolling-frontier memory engine, two-phase stain-free nuclear-gene weighting, nuclear-width rim-height guided segmentation, and unseeded-cell recovery + zero-SciPy spatial-disk nuclear vouching tabulated above):*

![SEPTUM v0.15.0 benchmark overview](figures/plate_v0150_benchmark_overview.png)

<details>
<summary>Historical v0.3.0 benchmark plates (superseded by v0.15.0 above)</summary>

*Historical version 0.3.0 figures from the legacy solver architecture; see the version 0.15.0 tables and plate above for current accuracy, recall, symmetry, and runtime measurements.*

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

# Load transcripts from Xenium, CosMx, MERFISH, or CSV/Parquet (returns a dict)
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
```

<details>
<summary>Historical benchmark record (v0.10.0 independent 15-dataset unseen evaluation &amp; v0.12.0 stain registration)</summary>

- **v0.12.0 blind 2D nuclear-stain registration (`locate_stain`, preserved intact in 0.15.0):** Rescues 19/19 displaced public CosMx lung fields (median 1:1 cytoplasm F1 rises 0.3195 to 0.6264, +30.7 pp; 0.6276 even with MALAT1 and NEAT1 deleted), moves 0 of 56.9M transcripts across 5 whole sound Xenium slides, and returns `"cannot tell"` on 287/287 adversarial null windows.
- **v0.10.0 independent 15-dataset unseen evaluation (8 Xenium, 4 MERSCOPE, 3 CosMx; carried forward — 0.15.0 awaits fresh independent blind evaluation):** Prior 1:1 cytoplasm F1 reached 0.7368 (undefeated vs. ProSeg 3.2.0 +0.2447 and Baysor 0.9.0 +0.2941, +0.0098 over 5 µm expansion at cleaner MECR -0.0025).

</details>

## Documentation & Citation

- Mathematical derivation & architecture: [METHOD.md](METHOD.md)
- Constant sensitivity audit (`29 -> 10` open cliffs): [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- Formal safety & numerical contracts: [CLAIM.md](CLAIM.md)
- Full release history: [CHANGELOG.md](CHANGELOG.md)
- License: Apache-2.0 (`LICENSE`). Citation metadata: [CITATION.cff](CITATION.cff).
