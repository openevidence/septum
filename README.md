# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.19.0 adds a zero-constant **valley-margin scale compensation law** (`J(w) = E(w) * (w / w_Emax)^max(0, 2*low/pairs - 1)` for standing-apart scales `w >= w_Emax` with `pieces >= POPULATION`) that cures sub-cellular RNA-foci over-splitting on separated large-cell tissues — lifting strict free-cytoplasm `cyto_F1_1to1` across all 6 cleared CC BY 4.0 `S-BIAD3825` MERSCOPE regions (24.3M transcripts) by **+12.09 pp stain-free** (`0.5059` to **0.6268**, `6/6` positive; **+9.39 pp** across 4 pre-registered held-out regions `7C/7H/14C/14H`), **+4.07 pp prior-guided** (`0.8575` to **0.8982**), and **+45.75 pp prior foreground ARI** (`0.2684` to **0.7259**) — while keeping 5/6 Open-6 tissues and 144 held-out U-2 OS fields (164 total including 20 development fields; 144 held-out SF 0.4408 / Prior 0.7561) **100% bit-exact**, **0 false calls** across all 5 null classes and every 2D/3D optical-burst control, and **0 new constants** (open empirical constants remain **9**: 4 core solver plus 5 preserved stain-registration constants; full audit in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)).

## What's new in 0.19.0

- **Zero-constant valley-margin scale compensation (`solver.py::_scan`):** Raw total evidence `E(w)` sums over `O(A / w^2)` coarse blocks, biasing scale selection toward fine sub-cellular RNA foci on separated large cells. Weighting standing-apart scales (`2 * low > pairs`, `pieces >= POPULATION`, passing `_spatial_ok`) by `(w / w_Emax)^max(0, 2*low/pairs - 1)` coalesces sub-cellular foci to whole cells (`MERSCOPE 7M` SF `0.3773` to `0.6593` [`+28.20 pp`], Prior `0.7887` to `0.9073` [`+11.86 pp`]; `14M` SF `0.6171` to `0.6852` [`+6.81 pp`]; 4 pre-registered held-out regions `7C/7H/14C/14H` SF `+9.39 pp` `4/4` positive, Prior `+3.37 pp`, Prior `fg_ARI` `+34.19 pp`), while exiting after a single coarse `passes()` call on continuous packed tissues.
- **Zero false calls across every 2D, 3D, blurred, and optical-burst null:** `0` on all 5 official null classes, `0 / 54` full-density blurred real tissues, `0 / 18` fake-prior blurred tissues, `0 / 6` blurred tissue + 10% triplets, `0 / 3` 2D 400k 10% triplets, `0` 3D 400k 10% triplets, `0 / 8,000,000` 5-seed 1.6M Poisson, `0` 3D uniform/depth nulls, and `0` pure-noise cells on 40 µm 3D vertical occlusion (`F1 0.9964`).
- **Honest tradeoffs vs. 0.18.0:** Five of six Open-6 tissues and all 144 held-out U-2 OS fields (164 total including 20 development fields) are 100% bit-exact (`+0.00` to `+0.05` s on 3M–4M CosMx, `-0.3` to `+1.1` MB RAM; `+0.03` s [`+16.0%`] on sparse 2D diagonal). On `xenium_hkidney_cancer_roi` (the sole standing-apart Open-6 tissue), the wider valley-margin scale shifts SF F1 `0.5747 -> 0.5720` (`-0.05` pp Open-6 mean), SF `fg_ARI` `0.5517 -> 0.5357` (`-0.27` pp Open-6 mean), SF `MECR` `0.1296 -> 0.1320`, and Prior F1 `0.9353 -> 0.9326` (`-0.04` pp Open-6 mean) while cutting SF RSS `-3.1%` (`+0.02` s wall); on `S-BIAD3825` MERSCOPE, 3 of 6 prior regions dip slightly (`14M -0.91` pp, `14C -0.17` pp, `14H -0.93` pp; `14H` SF `fg_ARI -2.40` pp) while raising 6-region mean SF F1 `+12.09` pp (`6/6` positive), Prior F1 `+4.07` pp, and Prior `fg_ARI` `+45.75` pp (`6/6` positive). On 160k–640k-molecule 3D volumes, evaluating coarse 3D `passes()` across standing-apart scales (`L = 290–633` layers) adds `+0.12` to `+1.90` s (`tall_5x5x64_sf`: `2.77 -> 4.68` s, F1 `0.9957 -> 0.9926`; `deep_5x5x64_guided`: `3.21 -> 4.18` s, F1 `0.9987 -> 0.9987`; `vertical_occlusion_40um_sf`: `0.75 -> 0.87` s, F1 `0.9943 -> 0.9964` with `0` pure-noise cells) and `+71.7` to `+193.8` MB peak RAM (`177.7 -> 371.0` MB, `184.2 -> 378.0` MB, `77.7 -> 149.4` MB).

## Separated-Cell MERSCOPE Benchmarks (`S-BIAD3825`, `0.18.0` vs. `0.19.0`, strict free-cytoplasm `cyto_F1_1to1`)

| Region (CC BY 4.0 `S-BIAD3825`, 24.3M tx) | v0.18.0 SF F1 | v0.19.0 SF F1 | Delta SF | v0.18.0 Prior F1 | v0.19.0 Prior F1 | v0.18.0 Prior fg ARI | v0.19.0 Prior fg ARI |
|---|---:|---:|---:|---:|---:|---:|---:|
| MERSCOPE 7M (dev) | 0.3773 | 0.6593 | +28.20 pp | 0.7887 | 0.9073 | 0.0437 | 0.9357 |
| MERSCOPE 14M (dev) | 0.6171 | 0.6852 | +6.81 pp | 0.9071 | 0.8980 | 0.4503 | 0.9361 |
| MERSCOPE 7C (held-out) | 0.4077 | 0.4930 | +8.53 pp | 0.8192 | 0.8722 | 0.0156 | 0.0487 |
| MERSCOPE 7H (held-out) | 0.3689 | 0.5875 | +21.86 pp | 0.8125 | 0.9053 | 0.0177 | 0.5698 |
| MERSCOPE 14C (held-out) | 0.5612 | 0.6291 | +6.79 pp | 0.8984 | 0.8967 | 0.1879 | 0.9160 |
| MERSCOPE 14H (held-out) | 0.7030 | 0.7067 | +0.37 pp | 0.9190 | 0.9097 | 0.8949 | 0.9491 |
| **6-Region Mean** | **0.5059** | **0.6268** | **+12.09 pp** | **0.8575** | **0.8982** | **0.2684** | **0.7259** |

## Open-6 Paired Benchmarks (0.18.0 vs. 0.19.0, 10.61M transcripts, live 8-thread CPU)

Note: `fg ARI` and `ba ARI` are computed over all foreground transcripts (`ref > 0`).

### Stain-free accuracy (0.18.0 vs. 0.19.0, 5/6 bit-exact)

| Dataset | v0.18.0 SF F1 | v0.19.0 SF F1 | v0.18.0 SF fg ARI | v0.19.0 SF fg ARI | v0.19.0 SF ba ARI | v0.19.0 SF IoU | v0.19.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4171 | 0.4171 | 0.6229 | 0.6229 | 0.6229 | 0.5187 | 0.1282 |
| CosMx lung 6 (4.03M) | 0.3235 | 0.3235 | 0.3966 | 0.3966 | 0.4454 | 0.3620 | 0.0566 |
| CosMx lung 9 (2.99M) | 0.3945 | 0.3945 | 0.4688 | 0.4688 | 0.5009 | 0.3978 | 0.0779 |
| Xenium kidney cancer | 0.5747 | 0.5720 | 0.5517 | 0.5357 | 0.5357 | 0.3614 | 0.1320 |
| Xenium kidney healthy | 0.5067 | 0.5067 | 0.5403 | 0.5403 | 0.5403 | 0.4545 | 0.0508 |
| Xenium lung cancer | 0.3951 | 0.3951 | 0.4618 | 0.4618 | 0.4618 | 0.2556 | 0.1315 |
| **Mean / Median** | **0.4353** | **0.4348** | **0.5070** | **0.5044** | **0.5178** | **0.3799** | **0.0962** |

### Prior-guided accuracy (0.18.0 vs. 0.19.0, 5/6 bit-exact)

| Dataset | v0.18.0 Prior F1 | v0.19.0 Prior F1 | v0.18.0 Prior fg ARI | v0.19.0 Prior fg ARI | v0.19.0 Prior ba ARI | v0.19.0 Prior IoU | v0.19.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6548 | 0.6548 | 0.0566 | 0.0566 | 0.9003 | 0.8000 | 0.1364 |
| CosMx lung 6 (4.03M) | 0.6874 | 0.6874 | 0.1690 | 0.1690 | 0.9274 | 0.8243 | 0.0649 |
| CosMx lung 9 (2.99M) | 0.6506 | 0.6506 | 0.0183 | 0.0183 | 0.8859 | 0.7961 | 0.0862 |
| Xenium kidney cancer | 0.9353 | 0.9326 | 0.8264 | 0.8604 | 0.9701 | 0.9532 | 0.0723 |
| Xenium kidney healthy | 0.7349 | 0.7349 | 0.0280 | 0.0280 | 0.9593 | 0.8235 | 0.0372 |
| Xenium lung cancer | 0.6302 | 0.6302 | 0.7717 | 0.7717 | 0.8005 | 0.7123 | 0.0809 |
| **Mean / Median** | **0.7155** | **0.7151** | **0.3117** | **0.3173** | **0.9073** | **0.8117** | **0.0766** |

### CPU speed and host RAM benchmarks (0.18.0 vs. 0.19.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.18.0 Wall (s) | v0.19.0 Wall (s) | Delta | v0.18.0 RSS (MB) | v0.19.0 RSS (MB) |
|---|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 2.80 | 2.83 | +0.03 s | 523.5 | 524.1 |
| CosMx lung 12 (3.27M) Prior | 2.94 | 2.98 | +0.04 s | 584.5 | 584.5 |
| CosMx lung 6 (4.03M) SF | 3.25 | 3.29 | +0.04 s | 623.1 | 623.4 |
| CosMx lung 6 (4.03M) Prior | 3.51 | 3.55 | +0.05 s | 718.8 | 718.8 |
| CosMx lung 9 (2.99M) SF | 1.99 | 2.04 | +0.05 s | 457.4 | 457.1 |
| CosMx lung 9 (2.99M) Prior | 2.16 | 2.20 | +0.05 s | 509.2 | 510.2 |
| CosMx lung 12 FOV 1 (1.15M) Prior | 0.96 | 0.97 | +0.01 s | 233.1 | 233.8 |
| Xenium lung cancer SF | 0.22 | 0.21 | -0.00 s | 91.2 | 91.7 |
| Xenium lung cancer Prior | 0.20 | 0.20 | +0.00 s | 88.5 | 89.3 |
| Xenium healthy kidney SF | 0.13 | 0.13 | +0.00 s | 70.2 | 71.0 |
| Xenium healthy kidney Prior | 0.12 | 0.12 | +0.01 s | 71.2 | 71.5 |
| Xenium kidney cancer SF | 0.14 | 0.16 | +0.02 s | 63.7 | 61.7 |
| Xenium kidney cancer Prior | 0.13 | 0.15 | +0.02 s | 63.8 | 63.4 |
| Stain registration CosMx lung 12 FOV 1 | 6.41 | 6.43 | +0.02 s | 373.8 | 373.7 |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0–v0.18.0 match v0.15.0 bit-for-bit on Open-6 while adding CPU speedups, RAM reductions, the uncapped 3D volumetric engine, and sub-micron optical-burst rejection; v0.19.0 keeps 5/6 Open-6 tissues bit-exact while adding the separated-cell MERSCOPE valley-margin scale compensation tabulated above):*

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
