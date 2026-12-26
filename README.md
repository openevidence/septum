# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.20.0 adds a **100% bit-exact rolling-frontier and sparse axial C++20 engine** plus last-use NumPy array lifetimes (`0` new constants; open empirical constants remain **9**: 4 core solver plus 5 preserved stain-registration constants; full audit in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)). Across 160k–640k-molecule 3D volumes (`L = 302–623` layers), 0.20.0 cuts peak `VmHWM` memory by **-51.7% to -60.9%** (`370.7` to **145.0 MiB** on tall 3D stain-free, `375.1` to **154.8 MiB** on deep 3D guided, `148.5` to **71.7 MiB** on 3D vertical occlusion — lower than 0.18.0!) and speeds up 3D wall time by **1.67x to 1.76x** (`4.75` to **2.70 s** and `4.13` to **2.38 s**). On 3M–4M-transcript 2D CosMx slides, peak `VmHWM` drops by **-114.7 to -232.4 MiB (-23.8% to -32.3%)** at equal or faster wall time, while preserving **100% bit-exact** outputs across all 12 Open-6 arms, all 6 cleared CC BY 4.0 `S-BIAD3825` MERSCOPE regions, all 3D stacks, and **0 false calls** across every null class and optical-burst control.

## What's new in 0.20.0

- **Rolling-frontier 3D hill-pass contraction (`passage.hpp`):** Contracts strictly ascending `z`-paths plane by plane across bounded depth bands whenever volume depth exceeds the derived working-set crossover (`rolling_depth`), keeping 2D and short stacks on the original dense planar extractor (`769x783` uniform lattice `120.45` to `120.33 MiB`, `0.118` to `0.117 s`).
- **Sparse axial `Columns` sampler and z-slab `depth_votes_stream` (`frontier_3d.hpp`, `volume_cut.hpp`):** Convolves only occupied raw axial sites in exact original tap order (`center`, then `z - j` and `z + j`) across complete axial vote groups and parallelizes narrow 3D `depth_votes` across `z`-slabs with a shared `O(N)` `ZIndex`, speeding up 3D stacks **1.67x–1.76x** with bit-identical IEEE-754 results.
- **Last-use NumPy array lifetimes (`solver.py`):** Drops intermediate normalized coordinate and index buffers immediately after last use and writes output arrays directly when no outlier trim occurs, cutting peak `VmHWM` by **-114.7 to -232.4 MiB** across 3M–4M CosMx runs and **-2.1 to -10.9 MiB** across Xenium ROIs.
- **Honest tradeoffs vs. 0.19.0:** Zero accuracy, null, or `segment()` wall/RAM regressions across all 13 Open-6 `segment()` arms, all 4 3D/sparse arms, and all 6 MERSCOPE regions (`100%` bit-exact). Minor measurement-noise ticks appear only on untouched `locate_stain` (`cosmx_lung6` FOV 1 wall `3.45` to `3.49 s` [`+1.1%`]; `cosmx_lung12` FOV 1 RSS `373.6` to `373.9 MiB` [`+0.08%`]) and the 16.8M-voxel `deep3d_16m` kernel microbenchmark (`0.1075` to `0.1080 s`, `104.04` to `104.26 MiB`, exact output match).

## 3D Volumetric & 2D Sparse Speed/RAM Benchmarks (0.19.0 vs. 0.20.0, 8 threads, n = 3 AB/BA)

| Workload (8 threads, n = 3 AB/BA, 100% bit-exact) | v0.19.0 Wall (s) | v0.20.0 Wall (s) | Speedup | v0.19.0 RSS (MiB) | v0.20.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| Tall 3D 5x5x64 SF (640k tx, 604 layers) | 4.75 | 2.70 | 1.76x | 370.7 | 145.0 | -225.7 MiB |
| Deep 3D 5x5x64 Guided (640k tx, 623 layers) | 4.13 | 2.38 | 1.74x | 375.1 | 154.8 | -220.3 MiB |
| 3D Vertical Occlusion 40 µm SF (160k tx, 302 layers) | 0.87 | 0.52 | 1.67x | 148.5 | 71.7 | -76.8 MiB |
| Sparse Empty-Glass 2D Diagonal (30k tx) | 0.22 | 0.21 | 1.04x | 61.1 | 59.8 | -1.3 MiB |

## Separated-Cell MERSCOPE Benchmarks (`S-BIAD3825`, `0.19.0` vs. `0.20.0`, 100% bit-exact, strict free-cytoplasm `cyto_F1_1to1`)

| Region (CC BY 4.0 `S-BIAD3825`, 24.3M tx) | v0.19.0 SF F1 | v0.20.0 SF F1 | v0.19.0 Prior F1 | v0.20.0 Prior F1 | v0.19.0 Prior fg ARI | v0.20.0 Prior fg ARI |
|---|---:|---:|---:|---:|---:|---:|
| MERSCOPE 7M (dev) | 0.6593 | 0.6593 | 0.9073 | 0.9073 | 0.9357 | 0.9357 |
| MERSCOPE 14M (dev) | 0.6852 | 0.6852 | 0.8980 | 0.8980 | 0.9361 | 0.9361 |
| MERSCOPE 7C (held-out) | 0.4930 | 0.4930 | 0.8722 | 0.8722 | 0.0487 | 0.0487 |
| MERSCOPE 7H (held-out) | 0.5875 | 0.5875 | 0.9053 | 0.9053 | 0.5698 | 0.5698 |
| MERSCOPE 14C (held-out) | 0.6291 | 0.6291 | 0.8967 | 0.8967 | 0.9160 | 0.9160 |
| MERSCOPE 14H (held-out) | 0.7067 | 0.7067 | 0.9097 | 0.9097 | 0.9491 | 0.9491 |
| **6-Region Mean** | **0.6268** | **0.6268** | **0.8982** | **0.8982** | **0.7259** | **0.7259** |

## Open-6 Paired Benchmarks (0.19.0 vs. 0.20.0, 10.61M transcripts, live 8-thread CPU, 12/12 bit-exact)

Note: `fg ARI` and `ba ARI` are computed over all foreground transcripts (`ref > 0`).

### Stain-free accuracy (0.19.0 vs. 0.20.0, 6/6 bit-exact)

| Dataset | v0.19.0 SF F1 | v0.20.0 SF F1 | v0.19.0 SF fg ARI | v0.20.0 SF fg ARI | v0.20.0 SF ba ARI | v0.20.0 SF IoU | v0.20.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4171 | 0.4171 | 0.6229 | 0.6229 | 0.6229 | 0.5187 | 0.1282 |
| CosMx lung 6 (4.03M) | 0.3235 | 0.3235 | 0.3966 | 0.3966 | 0.4454 | 0.3620 | 0.0566 |
| CosMx lung 9 (2.99M) | 0.3945 | 0.3945 | 0.4688 | 0.4688 | 0.5009 | 0.3978 | 0.0779 |
| Xenium kidney cancer | 0.5720 | 0.5720 | 0.5357 | 0.5357 | 0.5357 | 0.3614 | 0.1320 |
| Xenium kidney healthy | 0.5067 | 0.5067 | 0.5403 | 0.5403 | 0.5403 | 0.4545 | 0.0508 |
| Xenium lung cancer | 0.3951 | 0.3951 | 0.4618 | 0.4618 | 0.4618 | 0.2556 | 0.1315 |
| **Mean / Median** | **0.4348** | **0.4348** | **0.5044** | **0.5044** | **0.5178** | **0.3799** | **0.0962** |

### Prior-guided accuracy (0.19.0 vs. 0.20.0, 6/6 bit-exact)

| Dataset | v0.19.0 Prior F1 | v0.20.0 Prior F1 | v0.19.0 Prior fg ARI | v0.20.0 Prior fg ARI | v0.20.0 Prior ba ARI | v0.20.0 Prior IoU | v0.20.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6548 | 0.6548 | 0.0566 | 0.0566 | 0.9003 | 0.8000 | 0.1364 |
| CosMx lung 6 (4.03M) | 0.6874 | 0.6874 | 0.1690 | 0.1690 | 0.9274 | 0.8243 | 0.0649 |
| CosMx lung 9 (2.99M) | 0.6506 | 0.6506 | 0.0183 | 0.0183 | 0.8859 | 0.7961 | 0.0862 |
| Xenium kidney cancer | 0.9326 | 0.9326 | 0.8604 | 0.8604 | 0.9701 | 0.9532 | 0.0723 |
| Xenium kidney healthy | 0.7349 | 0.7349 | 0.0280 | 0.0280 | 0.9593 | 0.8235 | 0.0372 |
| Xenium lung cancer | 0.6302 | 0.6302 | 0.7717 | 0.7717 | 0.8005 | 0.7123 | 0.0809 |
| **Mean / Median** | **0.7151** | **0.7151** | **0.3173** | **0.3173** | **0.9073** | **0.8117** | **0.0766** |

### CPU speed and host RAM benchmarks (0.19.0 vs. 0.20.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.19.0 Wall (s) | v0.20.0 Wall (s) | Delta | v0.19.0 RSS (MiB) | v0.20.0 RSS (MiB) | RSS Delta |
|---|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 2.82 | 2.81 | -0.00 s | 523.9 | 399.3 | -124.6 MiB |
| CosMx lung 12 (3.27M) Prior | 2.96 | 2.95 | -0.01 s | 584.4 | 411.3 | -173.2 MiB |
| CosMx lung 6 (4.03M) SF | 3.32 | 3.28 | -0.04 s | 622.8 | 438.7 | -184.1 MiB |
| CosMx lung 6 (4.03M) Prior | 3.58 | 3.54 | -0.04 s | 718.6 | 486.2 | -232.4 MiB |
| CosMx lung 9 (2.99M) SF | 2.06 | 2.05 | -0.01 s | 456.7 | 342.0 | -114.7 MiB |
| CosMx lung 9 (2.99M) Prior | 2.22 | 2.20 | -0.02 s | 511.0 | 353.1 | -157.8 MiB |
| CosMx lung 12 FOV 1 (1.15M) Prior | 0.97 | 0.96 | -0.01 s | 233.8 | 172.2 | -61.6 MiB |
| Xenium lung cancer SF | 0.21 | 0.21 | +0.00 s | 91.9 | 81.8 | -10.1 MiB |
| Xenium lung cancer Prior | 0.20 | 0.20 | -0.01 s | 89.5 | 78.5 | -10.9 MiB |
| Xenium healthy kidney SF | 0.13 | 0.13 | -0.00 s | 70.8 | 67.0 | -3.8 MiB |
| Xenium healthy kidney Prior | 0.12 | 0.12 | -0.00 s | 71.6 | 68.0 | -3.6 MiB |
| Xenium kidney cancer SF | 0.16 | 0.17 | +0.00 s | 61.8 | 59.7 | -2.1 MiB |
| Xenium kidney cancer Prior | 0.15 | 0.15 | +0.00 s | 63.4 | 60.0 | -3.3 MiB |
| Stain registration CosMx lung 12 FOV 1 | 6.40 | 6.45 | +0.05 s | 373.6 | 373.9 | +0.3 MiB |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0–v0.18.0 match v0.15.0 bit-for-bit on Open-6 while adding CPU speedups, RAM reductions, the uncapped 3D volumetric engine, and sub-micron optical-burst rejection; v0.19.0–v0.20.0 keep 5/6 Open-6 tissues bit-exact while adding the separated-cell MERSCOPE valley-margin scale compensation and the bit-exact 2D/3D speed and memory engine tabulated above):*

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
