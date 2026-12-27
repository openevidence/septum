# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.22.0 replaces stain-free border inheritance in prior-guided mode with **nuclear-width rim-height guided segmentation** (`climb_rims`, `next_nearest`, missing-nucleus false-positive correction, and `DOUBT = 4.0` minimax-robust reach) while preserving 100% bit-exact stain-free accuracy, adding phase-boundary `malloc_trim(0)` heap trimming (-12.2 to -50.1 MiB on 3M–4M CosMx stain-free slides), a 64 MiB bounded 3D tile climb worker pool with buffer reuse, and an explicit `UserWarning` when 3D input falls back to 2D. Open empirical constants update honestly from **9 to 10** (5 core solver including `DOUBT = 4.0` plus 5 preserved stain-registration constants; full perturbation sweep in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)).

Confirmed blind in a single pre-registered evaluation on the untouched 53.3M-molecule **10x Xenium Prime 5K FFPE Human Prostate** section (48 tiles with >= 100 cells), frozen 0.22.0 wins **7 of 7 guided settings** over 0.21.0: all nuclei full depth 0.6602 to **0.6743** (+1.41 pp, beating the 5 µm circle 0.6604 in 43/48 tiles), 1/3 depth 0.6350 to **0.6604** (47W/0L), 1/10 depth 0.5895 to **0.6249** (48W/0L), half nuclei 0.4831 to **0.5497** (full), 0.4368 to **0.5362** (1/3), and 0.3775 to **0.4916** (1/10), and inner 45% cores 0.7072 to **0.7329** (48W/0L, +2.65 pp over 5 µm circle), with stain-free 100% identical across all tiles (0.4006). Across **S-BIAD3825 MERSCOPE** (24.3M tx, 6 regions), guided fg ARI jumps +20.05 pp (0.7287 to **0.9292**, held-out 4 regions +29.89 pp to **0.9240**, 7C +83.25 pp) with faster runtime on 6/6 regions; across **144 held-out U-2 OS fields**, guided F1 rises 0.7691 to **0.7824** and fg ARI 0.6616 to **0.7479** (+8.63 pp); and across membrane-stained **Open-6** slides, guided F1 rises on **3/3 CosMx slides** (0.6643 to **0.6696**) and Xenium lung cancer (0.6302 to **0.6401**), with **0 false calls** across all 5 null classes, 54 smoothed tissues, 18 fake-prior smoothed tissues, 6 smoothed 40 µm MERSCOPE/Ileum controls, and 40 µm fake-nuclei noise boxes.

## What's new in 0.22.0

- **Nuclear-width rim-height guided segmentation (`field_accel.hpp`, `solver.py`, `reference.py`):** Selects the guided hill smoothing width directly by pairwise nuclear-hill F1 agreement (`_nuclear_width`, depth-invariant and gene-independent), measures each hill's own-density rise above its molecule-weighted inter-hill rim (`K.climb_rims`, `_own_share`), discounts false claims from missing nuclei via the second-nearest nucleus (`K.next_nearest`), and chooses the minimax-robust reach under `DOUBT = 4.0` while retaining the `B2_bridge_rms` nuclear-surface midpoint floor and `P2_patch_logK` 2D patch-vote rescue.
- **Bit-exact 2D/3D RAM hardening & explicit 3D-to-2D warning (`field_accel.hpp`, `solver.py`):** Reuses the tile count buffer directly as `ClimbChart::memo`, bounds concurrent 3D (`L > 1`) climb workers to 64 MiB active scratch, calls `#ifdef __GLIBC__ malloc_trim(0)` at phase boundaries (cutting 3M–4M CosMx stain-free peak RAM by **-12.2 to -50.1 MiB** at ~1% wall overhead and preserving 100% bit-exact stain-free outputs), and emits a `UserWarning` whenever `z` is provided but falls back to 2D (zero warnings on separated 3D stacks).
- **Honest tradeoffs & open limitations vs. 0.21.0:** (1) On blind Xenium Prime 5K Human Prostate, guided fg ARI drops (0.3676 to 0.1647 primary; 0.7741 to 0.5603 inner-45%) because tighter rim-height reach (3.23 vs. 4.76 µm) assigns 75.0% vs. 83.0% of molecules, whereas fg ARI rises strongly on MERSCOPE (+20.05 pp to 0.9292) and 144 U-2 OS (+8.63 pp to 0.7479); a hand-picked 3 µm circle still matches full-depth prostate (0.6762 vs. 0.6743) and beats half-nuclei (0.5830 vs. 0.5497), though no single fixed circle works across depths. (2) On Open-6's two unstained 15 µm DAPI-expansion Xenium kidney ROIs, tighter true-cell reach lowers F1 vs. the 15 µm expansion reference (kidney cancer 0.9326 to 0.8530, still above Voronoi 5 µm; healthy kidney 0.7349 to 0.6369; Open-6 mean 0.7151 to 0.6898), while all 4 membrane/multimodal-stained Open-6 slides (3/3 CosMx + Xenium lung cancer) rise. (3) Guided wall time rises +16.7% to +30.3% on Open-6 (while speeding up -4% to -12% on all 6 MERSCOPE regions) and deep 3D guided (`L = 416`, 640k tx) rises 2.29 to 4.99 s / 162.1 to 232.3 MiB (cut -103 MiB from unoptimized `climb_rims`). (4) `DOUBT = 4.0` is an open sensitive constant (#10 in [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)) targeted for future canonicalization, and on the 0 µm touching fake-nuclei stress box, 0/200 fake nuclei are rescued (196 total cells; 248 border molecules are absorbed by 10 real seam cells vs. 23 molecules / 6 cells in 0.21.0 as narrower nuclear width shifts hill basins across the touching seam, while the 40 µm separated noise box stays 0/200 cells, 0 transcripts).

## Extended Real-Tissue & Blind Confirmation Summary (0.21.0 vs. 0.22.0)

| Cohort | Evaluation | v0.21.0 SF F1 | v0.22.0 SF F1 | v0.21.0 Prior F1 | v0.22.0 Prior F1 |
|---|---|---:|---:|---:|---:|
| Xenium Prime 5K FFPE Human Prostate (53.3M tx, 48 tiles, all nuclei) | Blind confirmation | 0.4006 | **0.4006** (exact) | 0.6602 | **0.6743** (38W/4L) |
| Xenium Prime 5K Human Prostate (half nuclei, full / 1/3 / 1/10 depth) | Blind confirmation | — | — | 0.4831 / 0.4368 / 0.3775 | **0.5497 / 0.5362 / 0.4916** |
| Xenium Prime 5K Human Prostate (inner 45% cores, 48 tiles) | Blind confirmation | — | — | 0.7072 | **0.7329** (48W/0L) |
| MERFISH U-2 OS (144 held-out fields) | Held-out (paired Spot) | 0.6329 | **0.6329** (exact) | 0.7691 | **0.7824** (fg 0.6616 to 0.7479) |
| MERFISH U-2 OS (20 dev fields) | Dev (paired Spot) | 0.6856 | **0.6856** (exact) | 0.7956 | **0.8249** (fg 0.6438 to 0.7928) |
| Xenium Prime 5K Ovarian Cancer (10 shallow dev tiles) | Dev (paired Spot) | — | — | 0.7304 | **0.7700** (+3.96 pp; fg 0.8684 to 0.6083) |
| Xenium Prime 5K Mouse Brain (3 dev tiles, 3D z) | Dev (paired Spot) | 0.4031 | **0.4031** (exact) | 0.7470 | 0.7438 |
| MERFISH Mouse Ileum (820k tx, full depth) | Dev (paired Spot) | 0.2771 | **0.2771** (exact) | 0.2730 | **0.2763** |

## 3D Volumetric & 2D Sparse Speed/RAM Benchmarks (0.21.0 vs. 0.22.0, 8 threads, n = 3 AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.21.0 Wall (s) | v0.22.0 Wall (s) | Delta | v0.21.0 RSS (MiB) | v0.22.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| Tall 3D 5x5x64 SF (640k tx, 608 layers) | 3.37 | 3.39 | +0.02 s | 197.7 | 199.3 | +1.6 MiB |
| Deep 3D 5x5x64 Guided (640k tx, 416 layers) | 2.29 | 4.99 | +2.70 s | 162.1 | 232.3 | +70.2 MiB |
| 3D Vertical Occlusion 40 µm SF (160k tx, 294 layers) | 0.82 | 0.82 | +0.01 s | 134.5 | 137.1 | +2.6 MiB |
| Sparse Empty-Glass 2D Diagonal (30k tx) | 0.25 | 0.25 | -0.00 s | 73.8 | 70.6 | -3.2 MiB |

## Separated-Cell MERSCOPE Benchmarks (`S-BIAD3825`, 0.21.0 vs. 0.22.0, strict free-cytoplasm `cyto_F1_1to1`)

| Region (CC BY 4.0 `S-BIAD3825`, 24.3M tx) | v0.21.0 SF F1 | v0.22.0 SF F1 | v0.21.0 Prior F1 | v0.22.0 Prior F1 | v0.21.0 Prior fg ARI | v0.22.0 Prior fg ARI |
|---|---:|---:|---:|---:|---:|---:|
| MERSCOPE 7M (dev) | 0.6116 | 0.6116 | 0.9073 | 0.9094 | 0.9357 | 0.9341 |
| MERSCOPE 14M (dev) | 0.6908 | 0.6908 | 0.8980 | 0.8900 | 0.9361 | 0.9451 |
| MERSCOPE 7C (held-out) | 0.5910 | 0.5910 | 0.8806 | 0.9041 | 0.0655 | 0.8980 |
| MERSCOPE 7H (held-out) | 0.6169 | 0.6169 | 0.9053 | 0.8973 | 0.5698 | 0.9310 |
| MERSCOPE 14C (held-out) | 0.6347 | 0.6347 | 0.8967 | 0.8961 | 0.9160 | 0.9177 |
| MERSCOPE 14H (held-out) | 0.7186 | 0.7186 | 0.9097 | 0.9088 | 0.9491 | 0.9494 |
| **6-Region Mean** | **0.6439** | **0.6439** | **0.8996** | **0.9010** | **0.7287** | **0.9292** |

## Open-6 Paired Benchmarks (0.21.0 vs. 0.22.0, 10.61M transcripts, live 8-thread CPU)

Note: `fg ARI` and `ba ARI` are computed over all foreground transcripts (`ref > 0`).

### Stain-free accuracy (0.21.0 vs. 0.22.0, 6/6 bit-exact)

| Dataset | v0.21.0 SF F1 | v0.22.0 SF F1 | v0.21.0 SF fg ARI | v0.22.0 SF fg ARI | v0.22.0 SF ba ARI | v0.22.0 SF IoU | v0.22.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4466 | 0.4466 | 0.6567 | 0.6567 | 0.6567 | 0.5324 | 0.1415 |
| CosMx lung 6 (4.03M) | 0.4122 | 0.4122 | 0.5887 | 0.5887 | 0.5896 | 0.4592 | 0.0674 |
| CosMx lung 9 (2.99M) | 0.3990 | 0.3990 | 0.5048 | 0.5048 | 0.5048 | 0.4066 | 0.0759 |
| Xenium kidney cancer | 0.6173 | 0.6173 | 0.5891 | 0.5891 | 0.5894 | 0.5540 | 0.0964 |
| Xenium kidney healthy | 0.5157 | 0.5157 | 0.5412 | 0.5412 | 0.5412 | 0.3747 | 0.0682 |
| Xenium lung cancer | 0.4089 | 0.4089 | 0.4889 | 0.4889 | 0.4889 | 0.2795 | 0.1224 |
| **Mean / Median** | **0.4666** | **0.4666** | **0.5616** | **0.5616** | **0.5618** | **0.4344** | **0.0953** |

### Prior-guided accuracy (0.21.0 vs. 0.22.0, 4/4 membrane/multimodal slides positive)

| Dataset | v0.21.0 Prior F1 | v0.22.0 Prior F1 | v0.21.0 Prior fg ARI | v0.22.0 Prior fg ARI | v0.22.0 Prior ba ARI | v0.22.0 Prior IoU | v0.22.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6548 | 0.6649 | 0.0566 | 0.0179 | 0.9303 | 0.8502 | 0.1223 |
| CosMx lung 6 (4.03M) | 0.6874 | 0.6928 | 0.1690 | 0.2088 | 0.9286 | 0.8286 | 0.0644 |
| CosMx lung 9 (2.99M) | 0.6506 | 0.6512 | 0.0183 | 0.0209 | 0.8847 | 0.7941 | 0.0869 |
| Xenium kidney cancer | 0.9326 | 0.8530 | 0.8604 | 0.2231 | 0.9760 | 0.9043 | 0.0663 |
| Xenium kidney healthy | 0.7349 | 0.6369 | 0.0280 | 0.0104 | 0.9686 | 0.7542 | 0.0345 |
| Xenium lung cancer | 0.6302 | 0.6401 | 0.7717 | 0.4796 | 0.8148 | 0.7297 | 0.0773 |
| **Mean / Median** | **0.7151** | **0.6898** | **0.3173** | **0.1601** | **0.9172** | **0.8102** | **0.0753** |

### CPU speed and host RAM benchmarks (0.21.0 vs. 0.22.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.21.0 Wall (s) | v0.22.0 Wall (s) | Delta | v0.21.0 RSS (MiB) | v0.22.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 3.65 | 3.68 | +0.03 s | 472.0 | 438.3 | -33.7 MiB |
| CosMx lung 12 (3.27M) Prior | 3.07 | 3.61 | +0.53 s | 445.6 | 443.6 | -2.0 MiB |
| CosMx lung 6 (4.03M) SF | 4.06 | 4.11 | +0.05 s | 559.0 | 508.8 | -50.1 MiB |
| CosMx lung 6 (4.03M) Prior | 3.60 | 4.25 | +0.66 s | 502.8 | 494.2 | -8.5 MiB |
| CosMx lung 9 (2.99M) SF | 2.84 | 2.87 | +0.03 s | 413.5 | 401.3 | -12.2 MiB |
| CosMx lung 9 (2.99M) Prior | 2.29 | 2.87 | +0.58 s | 374.2 | 376.3 | +2.1 MiB |
| CosMx lung 12 FOV 1 (1.15M) Prior | 1.00 | 1.23 | +0.23 s | 182.5 | 178.8 | -3.6 MiB |
| Xenium lung cancer SF | 0.34 | 0.34 | +0.00 s | 84.4 | 85.0 | +0.6 MiB |
| Xenium lung cancer Prior | 0.21 | 0.26 | +0.05 s | 81.2 | 82.7 | +1.5 MiB |
| Xenium healthy kidney SF | 0.24 | 0.24 | -0.00 s | 69.1 | 64.4 | -4.8 MiB |
| Xenium healthy kidney Prior | 0.12 | 0.15 | +0.04 s | 69.1 | 67.3 | -1.8 MiB |
| Xenium kidney cancer SF | 0.23 | 0.23 | -0.00 s | 67.7 | 62.7 | -5.0 MiB |
| Xenium kidney cancer Prior | 0.15 | 0.18 | +0.03 s | 60.9 | 65.6 | +4.8 MiB |
| Stain registration CosMx lung 12 FOV 1 | 6.44 | 6.42 | -0.01 s | 374.0 | 374.2 | +0.3 MiB |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0–v0.18.0 match v0.15.0 bit-for-bit on Open-6 while adding CPU speedups, RAM reductions, the uncapped 3D volumetric engine, and sub-micron optical-burst rejection; v0.19.0–v0.22.0 add separated-cell MERSCOPE valley-margin scale compensation, the bit-exact 2D/3D rolling-frontier memory engine, two-phase stain-free nuclear-gene weighting, and nuclear-width rim-height guided segmentation tabulated above):*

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
