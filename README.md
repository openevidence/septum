# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.24.0 introduces **multi-compartment local-ground decomposition** (`ground.hpp` and `_kinds`, preventing large or dimmer cell populations from being erased alongside dense small cells), **dual-agreement guided reach and competing-claim posterior calibration** (eliminating all zero-posterior calls on assigned molecules — strictly zero-clip in prior-guided mode via `_claimed(p, q)` and carrying a 1e-6 numerical floor in stain-free mode on rare outermost valley pixels — while lifting guided cytoplasmic AUROC across real tissues), **five structural robustness fixes** (Shannon effective cell-count support for heavy-tailed transcript depth, orthogonal cross-fitting for spatial-domain marker genes, 2–6 plane and mixed monolayer+3D guided segmentation, coarse-to-fine heteroscedastic stain-shift registration, and exact mass-weighted nuclear homing), and **bit-exact weighted row-aggregation invariance**, while keeping **0 false calls** across all 5 null classes and 16 extended adversarial null families.

Across **144 held-out U-2 OS fields**, stain-free F1 rises from 0.6329 to **0.6729** (+4.00 pp, fg ARI 0.6197 to **0.6495**); across **S-BIAD3825 MERSCOPE** (24.3M tx, 6 regions), stain-free F1 mean rises from 0.6439 to **0.6528** (+0.89 pp: 7M +4.69 pp, 7C +4.11 pp, 7H +1.30 pp) with 6/6 faster stain-free runtime and 6/6 exact guided parity (0.9014); across **49 Xenium Prime 5K FFPE Human Lymph Node tiles** (232.65M tx), stain-free F1 rises from 0.3538 to **0.3673** (+1.35 pp, fg ARI 0.4382 to **0.4694**) and guided AUROC rises from 0.6379 to **0.6758** (+3.79 pp); and across 243 multi-tissue tiles (95 Ovary, 43 Brain, 56 Prostate, 49 Lymph Node), zero-posterior assigned calls drop from 4,524,903 to **0**.

## What's new in 0.24.0

- **Multi-compartment local-ground decomposition (`ground.hpp`, `volume_cut.hpp`, `vote_packets.hpp`, `solver.py`, `reference.py`):** Estimates local background across spatial tiles and iteratively peels distinct cell-size or transcript-rate compartments (`_kinds`), curing global-rate and heteroscedastic erasure (synthetic mixed-slide ARI 0.0000 to **0.9920** and 0.0023 to **0.9869**, nuclear retention 0.000 to **1.000** and 0.030 to **0.998**) while lifting stain-free accuracy on U-2 OS (+4.00 pp on 144 held-out fields), MERSCOPE 7M/7C/7H (+4.69 / +4.11 / +1.30 pp), Human Lymph Node (+1.35 pp F1 / +3.12 pp fg ARI), Brain (+0.67 pp), and Ileum (+0.55 pp).
- **Dual-agreement guided reach & zero-clip prior-guided competing-claim posterior (`solver.py`):** Ends guided cell reach where both density hills (`least` and `most`) and dyadic-grid radial molecule density (`_places` and `_faded`) stop falling, and computes molecule posteriors midway between `least` and `most` (or density above the reach if higher) discounted by the second-nearest nucleus via `_claimed(p, q) = p (1 - q) / (1 - p q)`. Zero assigned molecules receive `posterior == 0.0` anywhere (strictly zero-clip in prior-guided mode; stain-free mode averages split-half agreement with hill own-share and applies a 1e-6 floor on the rare outermost valley pixels — 138 of 10.61M Open-6 molecules and 2,187 across 144 U-2 OS fields — where both vanish); over 345 development sets and 15 conditions, calibration error falls from 0.167 to **0.146** (AUROC 0.729 to **0.731**); on heteroscedastic posterior stress tests, guided AUROC jumps from 0.0115 in 0.23.0 (0.004 in 0.22.0) to **0.7834** (Part A) and 0.1272 to **0.9850** (Part B, min 0.9581; stain-free 0.2310 to **0.9153**); and on isolated full-field cells (12 scenes, true radius 6), mean reach falls from 14.7 to **10.1** (14.8 to **8.06** on the stress fixture), background taken falls from 97% to **63%** (98% to **50%**), and unsegmented-cell spillover falls from 21% to **4%**.
- **Five structural robustness fixes & weighted row-aggregation invariance (`passage.hpp`, `_core.cpp`, `stainmap.py`, `solver.py`, `reference.py`):**
  1. **Heavy-tailed transcript depth (`passage.hpp`, `solver.py`):** Replaces quadratic effective count with Shannon effective count `exp(H)` plus occupied-support checking (3-bright-cell stress ARI 0.000 to **0.9852**, 63.4/64 cells recovered).
  2. **Spatial-domain marker genes (`_core.cpp`, `reference.py`):** Cross-fits genes absent from one x-half along the orthogonal y-median instead of sending them to `by_place` (domain ARI 0.0201 to **0.9819**, 100% assigned).
  3. **Mixed monolayer+3D & thin 2–6 plane guided 3D stacks (`solver.py`):** Uses positive-spread median for axial separation in `_depth()` and lowers `_layers()` guided minimum layer floor from `2 * RING + 1` (7) to 2 (mixed ARI 0.5228 to **1.0000**, 6-plane ARI 0.5271 to **0.9737**).
  4. **Heteroscedastic stain-shift registration (`stainmap.py`):** Adds a coarse upper-quantile nuclear-radius registration pass (`radius_hi > 1.5 * radius`) over unheard transcripts so displaced large-nuclei subpopulations are registered instead of returning `"sound"` (false `"sound"` 5/5 to **0/5**, shift error -35.87 µm recovered).
  5. **Mass-weighted inputs & row-aggregation invariance (`solver.py`):** Weights `_homes`, `_lean`, and Voronoi seeds consistently by molecule weight (cytoplasm accuracy 0.6631 to **1.0000**, nuclear own-share 0.1002 to **1.0000**) and aggregates identical `(x, y, [z], gene, [prior])` weighted rows with signed-zero canonicalization and overflow-safe prescaling (**0** diffs under row splitting).
- **Honest limitations, caveats, & audited constants vs. 0.23.0:**
  1. **Guided reach with wide empty margins (known limit):** When an empty glass margin (e.g. 100 µm) surrounds isolated cells, the tissue edge counts as the last density fall so the dual-agreement cap does not shorten reach (97% background taken before and after, no worse than 0.23.0).
  2. **Development calibration & narrow regressions:** Across 345 development sets (40 candidate forms compared on dev sets before selecting this form; blind evaluation pending), full-depth guided segmentation changes reach in only 1 of 1,379 runs; at 1/10 and 1/30 thinned depth, 16 of 4,137 runs lose more than 0.1 foreground ARI (at most 0.59, while mean F1 is unchanged; on 1/10-depth Open-6, Xenium healthy kidney dips 0.6791 to 0.5925 while the other 5 slides hold parity). Guided posterior AUROC dips -0.026 on full-depth Brain, and calibration error rises 0.13 to 0.18 on isolated cells over thin background.
  3. **Stain-free width shifts & guided runtime:** Local-ground subtraction shifts single-population stain-free width by 1 rung on CosMx lung 6 (0.4122 to 0.3876, -2.46 pp) and MERSCOPE 14M/14C/14H (-1.45 to -1.80 pp), while lifting 144 held-out U-2 OS (+4.00 pp), MERSCOPE 7M/7C/7H (+4.69 / +4.11 / +1.30 pp; 6-region mean +0.89 pp), Lymph Node (+1.35 pp), Brain (+0.67 pp), and Ileum (+0.55 pp). Two-phase EM cell-type swallowing on shared-gene flat disks remains unchanged (every tested global or per-hill weight attenuation cost -3.2 to -11.3 pp on real U-2 OS). Dyadic-grid density evaluation (`_places`) adds +12% to +25% guided wall time on large slides (MERSCOPE-6 +18% to +30%, CosMx prior +16% to +18%, +98 to +129 MiB host RSS on 3M–4M CosMx prior runs (+28.7 MiB on 1.15M FOV 1)) while MERSCOPE-6 stain-free runs 2% to 5% faster.
  4. **Audited empirical constants (`C3_CONSTANT_AUDIT.md`):** Open empirical constants are transparently updated from 10 to **12**: inter-decile heterogeneity quantiles `(0.1, 0.9)` were verified `HARMLESS_FLAT` under 0.5x/2x perturbation, while the density-fall certainty factor (`1 * log(n)`) and midway posterior interpolation (`1/2`) are non-flat design choices documented in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md).

## Extended Real-Tissue & Preemption Stress Summary (0.23.0 vs. 0.24.0)

| Cohort | Evaluation | v0.23.0 SF F1 | v0.24.0 SF F1 | v0.23.0 Prior F1 | v0.24.0 Prior F1 |
|---|---|---:|---:|---:|---:|
| MERFISH U-2 OS (144 held-out fields) | Held-out (paired Spot) | 0.6329 | **0.6729** (fg 0.6197 to 0.6495) | 0.8058 | 0.8054 |
| MERFISH U-2 OS (20 dev fields) | Dev (paired Spot) | 0.6856 | **0.7254** (fg 0.6460 to 0.6839) | 0.8207 | 0.8207 |
| Xenium Prime 5K FFPE Human Lymph Node (49 tiles, 232.65M tx) | Multi-tissue (paired Spot) | 0.3538 | **0.3673** (fg 0.4382 to 0.4694) | 0.7148 | **0.7159** (AUC 0.6379 to 0.6758) |
| Xenium Prime 5K Ovarian Cancer (10 shallow dev tiles) | Dev (paired Spot) | — | — | 0.7710 | 0.7710 (fg 0.5891 to 0.5888) |
| Xenium Prime 5K Mouse Brain (3 dev tiles, 3D z) | Dev (paired Spot) | 0.4031 | **0.4098** | 0.7359 | 0.7358 |
| MERFISH Mouse Ileum (820k tx, full depth) | Dev (paired Spot) | 0.2771 | **0.2826** | 0.2761 | 0.2761 |
| Open-6 1/10-depth (6 slides; Xenium 3 ROIs) | Dev (paired Spot) | — | — | 0.6337 (0.6715) | 0.6193 (0.6426) |

## 3D Volumetric & 2D Sparse Speed/RAM Benchmarks (0.23.0 vs. 0.24.0, 8 threads, n = 3 AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.23.0 Wall (s) | v0.24.0 Wall (s) | Delta | v0.23.0 RSS (MiB) | v0.24.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| Tall 3D 5x5x64 SF (640k tx, 411 layers) | 3.39 | 3.35 | -0.04 s | 200.6 | 231.1 | +30.4 MiB |
| Deep 3D 5x5x64 Guided (640k tx, 416 layers) | 5.09 | 5.90 | +0.81 s | 233.9 | 234.8 | +0.9 MiB |
| 3D Vertical Occlusion 40 µm SF (160k tx, 255 layers) | 0.82 | 1.07 | +0.25 s | 134.5 | 143.1 | +8.6 MiB |
| Sparse Empty-Glass 2D Diagonal (30k tx) | 0.26 | 0.34 | +0.08 s | 72.5 | 72.5 | -0.0 MiB |

## Separated-Cell MERSCOPE Benchmarks (`S-BIAD3825`, 0.23.0 vs. 0.24.0, strict free-cytoplasm `cyto_F1_1to1`)

| Region (CC BY 4.0 `S-BIAD3825`, 24.3M tx) | v0.23.0 SF F1 | v0.24.0 SF F1 | v0.23.0 Prior F1 | v0.24.0 Prior F1 | v0.23.0 Prior fg ARI | v0.24.0 Prior fg ARI |
|---|---:|---:|---:|---:|---:|---:|
| MERSCOPE 7M (dev) | 0.6116 | 0.6585 | 0.9097 | 0.9097 | 0.9338 | 0.9338 |
| MERSCOPE 14M (dev) | 0.6908 | 0.6763 | 0.8900 | 0.8900 | 0.9451 | 0.9451 |
| MERSCOPE 7C (held-out) | 0.5910 | 0.6321 | 0.9050 | 0.9050 | 0.8850 | 0.8850 |
| MERSCOPE 7H (held-out) | 0.6169 | 0.6299 | 0.8977 | 0.8977 | 0.9307 | 0.9307 |
| MERSCOPE 14C (held-out) | 0.6347 | 0.6167 | 0.8966 | 0.8966 | 0.9164 | 0.9164 |
| MERSCOPE 14H (held-out) | 0.7186 | 0.7034 | 0.9093 | 0.9093 | 0.9491 | 0.9491 |
| **6-Region Mean** | **0.6439** | **0.6528** | **0.9014** | **0.9014** | **0.9267** | **0.9267** |

## Open-6 Paired Benchmarks (0.23.0 vs. 0.24.0, 10.61M transcripts, live 8-thread CPU)

Note: `fg ARI` and `ba ARI` are computed over all foreground transcripts (`ref > 0`).

### Stain-free accuracy (0.23.0 vs. 0.24.0)

| Dataset | v0.23.0 SF F1 | v0.24.0 SF F1 | v0.23.0 SF fg ARI | v0.24.0 SF fg ARI | v0.24.0 SF ba ARI | v0.24.0 SF IoU | v0.24.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4466 | 0.4434 | 0.6567 | 0.6565 | 0.6565 | 0.5417 | 0.1358 |
| CosMx lung 6 (4.03M) | 0.4122 | 0.3876 | 0.5887 | 0.5604 | 0.5606 | 0.4614 | 0.0547 |
| CosMx lung 9 (2.99M) | 0.3990 | 0.4000 | 0.5048 | 0.5051 | 0.5051 | 0.4039 | 0.0769 |
| Xenium kidney cancer | 0.6173 | 0.6107 | 0.5891 | 0.6456 | 0.6458 | 0.5082 | 0.1013 |
| Xenium kidney healthy | 0.5157 | 0.5181 | 0.5412 | 0.5380 | 0.5380 | 0.3735 | 0.0690 |
| Xenium lung cancer | 0.4089 | 0.4032 | 0.4889 | 0.5174 | 0.5174 | 0.2642 | 0.1272 |
| **Mean / Median** | **0.4666** | **0.4605** | **0.5616** | **0.5705** | **0.5706** | **0.4255** | **0.0941** |

### Prior-guided accuracy (0.23.0 vs. 0.24.0)

| Dataset | v0.23.0 Prior F1 | v0.24.0 Prior F1 | v0.23.0 Prior fg ARI | v0.24.0 Prior fg ARI | v0.24.0 Prior ba ARI | v0.24.0 Prior IoU | v0.24.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6568 | 0.6567 | 0.0187 | 0.0184 | 0.9274 | 0.8532 | 0.1204 |
| CosMx lung 6 (4.03M) | 0.6934 | 0.6934 | 0.2066 | 0.2066 | 0.9287 | 0.8291 | 0.0643 |
| CosMx lung 9 (2.99M) | 0.6528 | 0.6528 | 0.0188 | 0.0188 | 0.8878 | 0.7984 | 0.0862 |
| Xenium kidney cancer | 0.8503 | 0.8504 | 0.2027 | 0.2027 | 0.9763 | 0.9023 | 0.0663 |
| Xenium kidney healthy | 0.6321 | 0.6321 | 0.0103 | 0.0103 | 0.9581 | 0.7500 | 0.0343 |
| Xenium lung cancer | 0.6406 | 0.6406 | 0.4619 | 0.4619 | 0.8157 | 0.7308 | 0.0771 |
| **Mean / Median** | **0.6877** | **0.6877** | **0.1532** | **0.1531** | **0.9157** | **0.8106** | **0.0748** |

### CPU speed and host RAM benchmarks (0.23.0 vs. 0.24.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.23.0 Wall (s) | v0.24.0 Wall (s) | Delta | v0.23.0 RSS (MiB) | v0.24.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 3.66 | 3.84 | +0.18 s | 450.6 | 475.2 | +24.6 MiB |
| CosMx lung 12 (3.27M) Prior | 5.09 | 5.99 | +0.90 s | 540.8 | 639.2 | +98.4 MiB |
| CosMx lung 6 (4.03M) SF | 4.12 | 4.34 | +0.22 s | 530.3 | 558.8 | +28.5 MiB |
| CosMx lung 6 (4.03M) Prior | 4.84 | 5.62 | +0.78 s | 601.3 | 706.6 | +105.3 MiB |
| CosMx lung 9 (2.99M) SF | 2.86 | 3.04 | +0.17 s | 413.2 | 433.8 | +20.6 MiB |
| CosMx lung 9 (2.99M) Prior | 3.35 | 3.89 | +0.53 s | 483.4 | 612.1 | +128.6 MiB |
| CosMx lung 12 FOV 1 (1.15M) Prior | 1.48 | 1.80 | +0.32 s | 220.8 | 249.4 | +28.7 MiB |
| Xenium lung cancer SF | 0.34 | 0.37 | +0.03 s | 86.7 | 92.3 | +5.6 MiB |
| Xenium lung cancer Prior | 0.31 | 0.39 | +0.08 s | 92.4 | 102.5 | +10.1 MiB |
| Xenium healthy kidney SF | 0.24 | 0.26 | +0.02 s | 65.6 | 70.1 | +4.5 MiB |
| Xenium healthy kidney Prior | 0.19 | 0.24 | +0.04 s | 67.7 | 68.2 | +0.6 MiB |
| Xenium kidney cancer SF | 0.23 | 0.28 | +0.05 s | 64.0 | 69.1 | +5.1 MiB |
| Xenium kidney cancer Prior | 0.19 | 0.24 | +0.04 s | 65.9 | 65.9 | +0.0 MiB |
| Stain registration CosMx lung 12 FOV 1 | 6.43 | 6.92 | +0.49 s | 374.2 | 402.0 | +27.8 MiB |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0–v0.18.0 match v0.15.0 bit-for-bit on Open-6 while adding CPU speedups, RAM reductions, the uncapped 3D volumetric engine, and sub-micron optical-burst rejection; v0.19.0–v0.24.0 add separated-cell MERSCOPE valley-margin scale compensation, the bit-exact 2D/3D rolling-frontier memory engine, two-phase stain-free nuclear-gene weighting, nuclear-width rim-height guided segmentation, unseeded-cell recovery with zero-SciPy spatial-disk nuclear vouching, and multi-compartment local-ground decomposition with dual-agreement guided reach and zero-clip competing-claim posteriors tabulated above):*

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
- Constant sensitivity audit (29 to 12 open empirical constants): [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- Formal safety & numerical contracts: [CLAIM.md](CLAIM.md)
- Full release history: [CHANGELOG.md](CHANGELOG.md)
- License: Apache-2.0 (`LICENSE`). Citation metadata: [CITATION.cff](CITATION.cff).
