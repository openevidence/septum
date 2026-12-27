# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.21.0 adds **two-phase stain-free nuclear-gene weighting with linear contrast-times-evidence scale selection (`E(w) * C(w)`)**, a bit-exact `O(mz)` z-brick streaming 3D EM kernel (`two_phases.hpp`, tile-size and thread-count invariant with overflow-free 128-bit accumulation for weighted data), multi-width standing-apart rescue for deep hollow cells, and two zero-constant guided rescues (`P2_patch_logK` 2D pooled patch-vote rescue and `B2_bridge_rms` nuclear-surface bridge reach) with **0 new empirical cliff constants** (open empirical constants remain **9**: 4 core solver plus 5 preserved stain-registration constants; full audit in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)).

Across **Open-6** (10.61M transcripts), stain-free 1:1 cytoplasm F1 rises on **6 of 6 tissues** (+3.18 pp mean, 0.4348 to **0.4666**; fg ARI +5.72 pp, 0.5044 to **0.5616**; median IoU 0.3799 to **0.4329**), while prior-guided accuracy stays 6/6 bit-exact (**0.7151**). On **S-BIAD3825 MERSCOPE** (24.3M transcripts, 6 regions), stain-free F1 rises +1.71 pp (0.6268 to **0.6439**, **4 of 4 held-out regions positive**, +3.62 pp held-out mean) and guided F1 improves on 7C (0.8722 to **0.8806**). On development cohorts, stain-free F1 climbs +24.63 pp on 20 U-2 OS fields (0.4393 to **0.6856**), +15.94 pp on 3 Xenium Prime 5K Mouse Brain tiles (0.2437 to **0.4031**; 0.247 to 0.399 across all 33 dev tiles), and +3.09 pp on MERFISH Mouse Ileum (0.2462 to **0.2771**). Confirmed blind on the untouched 120.5M-molecule Xenium Prime 5K FFPE human ovarian cancer section (89 tiles, 407,124 cells), frozen 0.21.0 lifts stain-free F1 from 0.439 to **0.456** (**85 of 89 tiles won**, fg ARI 0.537 to **0.571**) while holding all-nuclei guided accuracy steady (0.728 to **0.728**, fg ARI 0.654 to **0.656**), with **0 false calls** across all 5 null classes, 40 µm smoothed tissues, and fake-nuclei noise boxes.

## What's new in 0.21.0

- **Two-phase stain-free nuclear-gene weighting & linear `E(w) * C(w)` scale selection (`two_phases.hpp`, `solver.py`):** Estimates per-gene inner-versus-outer cell enrichment via a deterministic bit-exact EM pass over discovered hills (streamed across bounded `O(mz)` 3D z-bricks matching `reference.py` bit-for-bit across all tile sizes and thread counts) and walks stain-free scale uphill by `E(w) * C(w)` from the evidence peak.
- **Multi-width standing-apart rescue (`solver.py`):** Evaluates `_apart()` across candidate widths between the evidence peak and the chosen scale, recovering very deep hollow cells (10,000+ transcripts/cell) from 0 to complete segmentation while preserving 0 false calls on all 54 smoothed tissues, all 6 smoothed 40 µm MERSCOPE/Ileum controls, and all optical-burst nulls.
- **Zero-constant guided nuclear rescues (`field_accel.hpp`, `solver.py`):** Rescues unconfirmed lower-density 2D nuclear patches via connected-component `BLOCK = 2` (2x2-pooled) split-gene votes (`gain > 2 log(max(K, 2))`, zero SciPy, identical across dense and sparse 2D `volume_sample`) while admitting 0/200 fake nuclei on 40 µm and touching uniform noise boxes, and floors guided reach at the nuclear-surface midpoint `0.5 * median(max(0, d_nn - r_rms_i - r_rms_j))` inside live tissue `T*` (lifting MERSCOPE 7C guided F1 from 0.8722 to 0.8806 and packed multi-foci tissues by +7.9 to +27.1 pp).
- **Honest tradeoffs & open limitations vs. 0.20.0:** (1) On half-depth MERFISH Mouse Ileum, stain-free F1 dips from 0.2219 to 0.1584 (full-depth rises 0.2462 to 0.2771), and on MERSCOPE 7M stain-free dips from 0.6593 to 0.6116 while the other 5 regions rise (+0.56 to +9.80 pp). (2) On 2 of 33 half-lost-nuclei Mouse Brain dev tiles, the nuclear bridge widens reach slightly (-0.043, -0.032). (3) The second stain-free EM pass adds +24% to +78% Open-6 stain-free wall time (+26% on tall 3D stain-free; still ~100x faster than ProSeg/Baysor) and +20% to +27% stain-free 2D CosMx RAM / +53.4 MiB on tall 3D stain-free (144.6 to 198.0 MiB, still -47% below 0.19.0's 370.7 MiB), while guided mode stays within +2% to +5% wall on Open-6 and -0.06 s faster on deep 3D guided (2.35 to 2.29 s). (4) Open limitation targeted next: in guided mode on shallow ovarian tiles (37 of 89) and Mouse Brain, coarse hills widen across adjacent cells at low transcript density (`r = 0.89`), so fixed circles (5 µm on ovarian 0.750 vs. 0.728; 3 µm on Mouse Brain 0.743 vs. 0.725) still edge out SEPTUM there.

## Extended Real-Tissue & Blind Confirmation Summary (0.20.0 vs. 0.21.0)

| Cohort | Evaluation | v0.20.0 SF F1 | v0.21.0 SF F1 | v0.20.0 Prior F1 | v0.21.0 Prior F1 |
|---|---|---:|---:|---:|---:|
| Xenium Prime 5K FFPE Human Ovarian Cancer (120.5M tx, 89 tiles) | Blind confirmation | 0.439 | **0.456** (85/89 won) | 0.728 | **0.728** |
| Xenium Prime 5K Mouse Brain (3 dev tiles, 3D z) | Dev (paired Spot) | 0.2437 | **0.4031** (+15.94 pp) | 0.7470 | **0.7470** |
| MERFISH U-2 OS (20 dev fields) | Dev (paired Spot) | 0.4393 | **0.6856** (+24.63 pp) | 0.7950 | **0.7956** |
| MERFISH Mouse Ileum (820k tx, full depth) | Dev (paired Spot) | 0.2462 | **0.2771** (+3.09 pp) | 0.2730 | **0.2730** |

## 3D Volumetric & 2D Sparse Speed/RAM Benchmarks (0.20.0 vs. 0.21.0, 8 threads, n = 3 AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.20.0 Wall (s) | v0.21.0 Wall (s) | Delta | v0.20.0 RSS (MiB) | v0.21.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| Tall 3D 5x5x64 SF (640k tx, 608 layers) | 2.69 | 3.38 | +0.69 s | 144.6 | 198.0 | +53.4 MiB |
| Deep 3D 5x5x64 Guided (640k tx, 623 layers) | 2.35 | 2.29 | -0.06 s | 153.5 | 161.7 | +8.2 MiB |
| 3D Vertical Occlusion 40 µm SF (160k tx, 294 layers) | 0.52 | 0.82 | +0.30 s | 72.1 | 134.5 | +62.5 MiB |
| Sparse Empty-Glass 2D Diagonal (30k tx) | 0.21 | 0.26 | +0.05 s | 60.4 | 72.4 | +12.0 MiB |

## Separated-Cell MERSCOPE Benchmarks (`S-BIAD3825`, 0.20.0 vs. 0.21.0, strict free-cytoplasm `cyto_F1_1to1`)

| Region (CC BY 4.0 `S-BIAD3825`, 24.3M tx) | v0.20.0 SF F1 | v0.21.0 SF F1 | v0.20.0 Prior F1 | v0.21.0 Prior F1 | v0.20.0 Prior fg ARI | v0.21.0 Prior fg ARI |
|---|---:|---:|---:|---:|---:|---:|
| MERSCOPE 7M (dev) | 0.6593 | 0.6116 | 0.9073 | 0.9073 | 0.9357 | 0.9357 |
| MERSCOPE 14M (dev) | 0.6852 | 0.6908 | 0.8980 | 0.8980 | 0.9361 | 0.9361 |
| MERSCOPE 7C (held-out) | 0.4930 | 0.5910 | 0.8722 | 0.8806 | 0.0487 | 0.0655 |
| MERSCOPE 7H (held-out) | 0.5875 | 0.6169 | 0.9053 | 0.9053 | 0.5698 | 0.5698 |
| MERSCOPE 14C (held-out) | 0.6291 | 0.6347 | 0.8967 | 0.8967 | 0.9160 | 0.9160 |
| MERSCOPE 14H (held-out) | 0.7067 | 0.7186 | 0.9097 | 0.9097 | 0.9491 | 0.9491 |
| **6-Region Mean** | **0.6268** | **0.6439** | **0.8982** | **0.8996** | **0.7259** | **0.7287** |

## Open-6 Paired Benchmarks (0.20.0 vs. 0.21.0, 10.61M transcripts, live 8-thread CPU)

Note: `fg ARI` and `ba ARI` are computed over all foreground transcripts (`ref > 0`).

### Stain-free accuracy (0.20.0 vs. 0.21.0, 6/6 positive)

| Dataset | v0.20.0 SF F1 | v0.21.0 SF F1 | v0.20.0 SF fg ARI | v0.21.0 SF fg ARI | v0.21.0 SF ba ARI | v0.21.0 SF IoU | v0.21.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4171 | 0.4466 | 0.6229 | 0.6567 | 0.6567 | 0.5324 | 0.1415 |
| CosMx lung 6 (4.03M) | 0.3235 | 0.4122 | 0.3966 | 0.5887 | 0.5896 | 0.4592 | 0.0674 |
| CosMx lung 9 (2.99M) | 0.3945 | 0.3990 | 0.4688 | 0.5048 | 0.5048 | 0.4066 | 0.0759 |
| Xenium kidney cancer | 0.5720 | 0.6173 | 0.5357 | 0.5891 | 0.5894 | 0.5540 | 0.0964 |
| Xenium kidney healthy | 0.5067 | 0.5157 | 0.5403 | 0.5412 | 0.5412 | 0.3747 | 0.0682 |
| Xenium lung cancer | 0.3951 | 0.4089 | 0.4618 | 0.4889 | 0.4889 | 0.2795 | 0.1224 |
| **Mean / Median** | **0.4348** | **0.4666** | **0.5044** | **0.5616** | **0.5618** | **0.4329** | **0.0953** |

### Prior-guided accuracy (0.20.0 vs. 0.21.0, 6/6 bit-exact)

| Dataset | v0.20.0 Prior F1 | v0.21.0 Prior F1 | v0.20.0 Prior fg ARI | v0.21.0 Prior fg ARI | v0.21.0 Prior ba ARI | v0.21.0 Prior IoU | v0.21.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6548 | 0.6548 | 0.0566 | 0.0566 | 0.9003 | 0.8000 | 0.1364 |
| CosMx lung 6 (4.03M) | 0.6874 | 0.6874 | 0.1690 | 0.1690 | 0.9274 | 0.8243 | 0.0649 |
| CosMx lung 9 (2.99M) | 0.6506 | 0.6506 | 0.0183 | 0.0183 | 0.8859 | 0.7961 | 0.0862 |
| Xenium kidney cancer | 0.9326 | 0.9326 | 0.8604 | 0.8604 | 0.9701 | 0.9532 | 0.0723 |
| Xenium kidney healthy | 0.7349 | 0.7349 | 0.0280 | 0.0280 | 0.9593 | 0.8235 | 0.0372 |
| Xenium lung cancer | 0.6302 | 0.6302 | 0.7717 | 0.7717 | 0.8005 | 0.7123 | 0.0809 |
| **Mean / Median** | **0.7151** | **0.7151** | **0.3173** | **0.3173** | **0.9073** | **0.8117** | **0.0766** |

### CPU speed and host RAM benchmarks (0.20.0 vs. 0.21.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.20.0 Wall (s) | v0.21.0 Wall (s) | Delta | v0.20.0 RSS (MiB) | v0.21.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 2.84 | 3.63 | +0.79 s | 392.1 | 472.1 | +80.0 MiB |
| CosMx lung 12 (3.27M) Prior | 2.98 | 3.06 | +0.08 s | 411.7 | 445.6 | +33.8 MiB |
| CosMx lung 6 (4.03M) SF | 3.29 | 4.08 | +0.78 s | 440.0 | 558.6 | +118.7 MiB |
| CosMx lung 6 (4.03M) Prior | 3.52 | 3.61 | +0.09 s | 486.3 | 502.6 | +16.3 MiB |
| CosMx lung 9 (2.99M) SF | 2.04 | 2.82 | +0.79 s | 335.9 | 413.4 | +77.5 MiB |
| CosMx lung 9 (2.99M) Prior | 2.19 | 2.28 | +0.09 s | 353.4 | 368.2 | +14.8 MiB |
| CosMx lung 12 FOV 1 (1.15M) Prior | 0.97 | 1.00 | +0.03 s | 172.1 | 184.5 | +12.5 MiB |
| Xenium lung cancer SF | 0.21 | 0.34 | +0.13 s | 81.8 | 84.6 | +2.8 MiB |
| Xenium lung cancer Prior | 0.20 | 0.21 | +0.01 s | 78.5 | 81.1 | +2.7 MiB |
| Xenium healthy kidney SF | 0.13 | 0.24 | +0.10 s | 66.6 | 69.4 | +2.8 MiB |
| Xenium healthy kidney Prior | 0.12 | 0.12 | +0.00 s | 67.5 | 68.9 | +1.5 MiB |
| Xenium kidney cancer SF | 0.16 | 0.23 | +0.07 s | 60.4 | 67.9 | +7.5 MiB |
| Xenium kidney cancer Prior | 0.15 | 0.15 | +0.00 s | 59.8 | 60.9 | +1.1 MiB |
| Stain registration CosMx lung 12 FOV 1 | 6.39 | 6.38 | -0.01 s | 373.9 | 374.1 | +0.1 MiB |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0–v0.18.0 match v0.15.0 bit-for-bit on Open-6 while adding CPU speedups, RAM reductions, the uncapped 3D volumetric engine, and sub-micron optical-burst rejection; v0.19.0–v0.21.0 add separated-cell MERSCOPE valley-margin scale compensation, the bit-exact 2D/3D rolling-frontier memory engine, and two-phase stain-free nuclear-gene weighting plus guided satellite/bridge reach tabulated above):*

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
- Constant sensitivity audit (`29 -> 9` open cliffs): [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- Formal safety & numerical contracts: [CLAIM.md](CLAIM.md)
- Full release history: [CHANGELOG.md](CHANGELOG.md)
- License: Apache-2.0 (`LICENSE`). Citation metadata: [CITATION.cff](CITATION.cff).
