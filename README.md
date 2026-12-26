# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.18.0 adds a zero-constant **1D axis-aligned moat-stripe spatial-extension dual witness** (`a = s / COARSE = s / 2`, 50% active molecules per phase, exact Bonferroni offset `log(P)` across `P = 4` phases in 2D and `P = 6` in 3D) that completely eliminates cross-gene sub-resolution optical-burst false calls — cutting 2D 400k 10% random-label `0.1–0.4 µm` triplets from **66,880 false cells down to 0** across all seeds and 3D 400k random-label triplets from **53,138 down to 0** — while remaining **100% bit-exact** against 0.17.0, 0.16.0, and 0.15.0 across all six 2D Open-6 benchmarks (10.61M transcripts) and all 3D Monster benchmarks (`tall 5x5x64` F1 0.9957, `deep 5x5x64` F1 0.9987, `40 µm` vertical occlusion 0 pure-noise cells) and blurred real tissue plus 10% triplets from **15,345 down to 0** across all 6 SF and fake-prior runs, with `-0.01` to `+0.13` s lazy spatial-check overhead on Open-6 (`+0.02` s on sparse 2D diagonal, `+0.43` s median on 640k deep 3D guided; `-0.6` to `+1.8` MB RAM) and **0 new constants** (open empirical constants remain **9**: 4 core solver plus 5 preserved stain-registration constants; full audit in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)).

## What's new in 0.18.0

- **1D axis-aligned moat-stripe spatial-extension dual witness (`solver.py::_spatial_ok`):** Splits each spatial axis at the existing coarse pixel pitch `a = s / COARSE` (`s / 2`, zero new constants) into disjoint stripes separated by a width-`a` empty moat (`50%` active per phase, strict Euclidean separation `>= s / 2` between opposite halves). Any sub-resolution cross-gene burst (triplets, 5-plets, 25% bursts, any gene labels, 2D or 3D) cannot bridge the moat and produces 0 false calls (`66,880` -> `0` in 2D; `53,138` -> `0` in 3D), while real cells clear the exact union-bound threshold `log(P)` on phase 0 in at most two lazy coarse checks (the winning peak plus first-octave `body` validation when the peak sits above `2.01 * first`).
- **100% bit-exact 2D & 3D biological preservation:** Identical `cell_id`, `posterior`, and non-timing diagnostics vs. 0.17.0 on all 12 Open-6 arms with zero SciPy loaded on `segment()`, exact `ARI = 1.0000` on `90°` rotations, axis reflections, and half-cell shifts, and identical F1 on tall 3D (`0.9957`), deep 3D guided (`0.9987`), and 40 µm vertical occlusion (`0.9943`, `0` pure-noise cells).
- **Zero false calls across every 2D and 3D null:** `0` on all 5 official null classes, `0 / 54` full-density blurred real tissues, `0 / 18` fake-prior blurred tissues, `0 / 8,000,000` on 5-seed 1.6M Poisson, `0` on 3D uniform (`40k` & `400k`) and 3D 3x depth ramps, and `0` across all 2D and 3D random-label sub-micron triplet stress tests.
- **Honest tradeoff vs. 0.17.0:** Lazy phase-0 spatial validation of the winning scale plus first-octave `body` validation adds `-0.01` to `+0.13` s on 2D Open-6 (`+2.7%` to `+4.3%` on 3M–4M CosMx; `+7.4%` on Xenium kidney cancer prior), `+0.02` s (`+10.6%`) on sparse 2D diagonal (`0.18` to `0.20` s), and `+0.43` s median / `+0.45` s mean (`+14.5%` / `+15.4%`) on 640k-molecule deep 3D guided (`2.93` to `3.36` s), with `-0.6` to `+0.4` MB RAM delta on Open-6 and `+1.5` to `+1.8` MB (`+0.8%` to `+1.0%`) on 640k 3D volumes.

## Adversarial Optical-Burst & Null Control Summary (0.17.0 vs. 0.18.0)

| Adversarial Optical-Burst & 3D Stress Suite | v0.17.0 False Cells | v0.18.0 False Cells |
|---|---:|---:|
| 2D 400k + 10% random-label 0.1–0.4 µm triplets (max of 3 seeds) | 66,880 | 0 |
| 3D 400k + 10% random-label 0.1–0.4 µm triplets | 53,138 | 0 |
| Blurred real tissue (15/30/60 µm SF & fake-prior) + 10% triplets (6 runs) | 15,345 | 0 |
| Full-density blurred real tissues (54 SF + 18 fake-prior runs) | 0 | 0 |
| 5x 1.6M homogeneous Poisson (8,000,000 transcripts) | 0 | 0 |
| 40 µm 3D vertical occlusion overlay (pure-noise cells) | 0 | 0 |

## Open-6 Paired Benchmarks (0.17.0 vs. 0.18.0, 10.61M transcripts, live 8-thread CPU)

*Note: Foreground ARI (`fg ARI`) and both-assigned ARI (`ba ARI`) are evaluated identically on both versions over all reference foreground transcripts (`ref > 0`). All 12 stain-free and prior-guided runs match 0.17.0, 0.16.0, and 0.15.0 bit-for-bit.*

### Stain-free accuracy (0.17.0 vs. 0.18.0, 100% bit-exact)

| Dataset | v0.17.0 SF F1 | v0.18.0 SF F1 | v0.17.0 SF fg ARI | v0.18.0 SF fg ARI | v0.18.0 SF ba ARI | v0.18.0 SF IoU | v0.18.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4171 | 0.4171 | 0.6229 | 0.6229 | 0.6229 | 0.5187 | 0.1282 |
| CosMx lung 6 (4.03M) | 0.3235 | 0.3235 | 0.3966 | 0.3966 | 0.4454 | 0.3620 | 0.0566 |
| CosMx lung 9 (2.99M) | 0.3945 | 0.3945 | 0.4688 | 0.4688 | 0.5009 | 0.3978 | 0.0779 |
| Xenium kidney cancer | 0.5747 | 0.5747 | 0.5517 | 0.5517 | 0.5517 | 0.3636 | 0.1296 |
| Xenium kidney healthy | 0.5067 | 0.5067 | 0.5403 | 0.5403 | 0.5403 | 0.4545 | 0.0508 |
| Xenium lung cancer | 0.3951 | 0.3951 | 0.4618 | 0.4618 | 0.4618 | 0.2556 | 0.1315 |
| **Mean / Median** | **0.4353** | **0.4353** | **0.5070** | **0.5070** | **0.5205** | **0.3807** | **0.0958** |

### Prior-guided accuracy (0.17.0 vs. 0.18.0, 100% bit-exact)

| Dataset | v0.17.0 Prior F1 | v0.18.0 Prior F1 | v0.17.0 Prior fg ARI | v0.18.0 Prior fg ARI | v0.18.0 Prior ba ARI | v0.18.0 Prior IoU | v0.18.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6548 | 0.6548 | 0.0566 | 0.0566 | 0.9003 | 0.8000 | 0.1364 |
| CosMx lung 6 (4.03M) | 0.6874 | 0.6874 | 0.1690 | 0.1690 | 0.9274 | 0.8243 | 0.0649 |
| CosMx lung 9 (2.99M) | 0.6506 | 0.6506 | 0.0183 | 0.0183 | 0.8859 | 0.7961 | 0.0862 |
| Xenium kidney cancer | 0.9353 | 0.9353 | 0.8264 | 0.8264 | 0.9704 | 0.9545 | 0.0727 |
| Xenium kidney healthy | 0.7349 | 0.7349 | 0.0280 | 0.0280 | 0.9593 | 0.8235 | 0.0372 |
| Xenium lung cancer | 0.6302 | 0.6302 | 0.7717 | 0.7717 | 0.8005 | 0.7123 | 0.0809 |
| **Mean / Median** | **0.7155** | **0.7155** | **0.3117** | **0.3117** | **0.9073** | **0.8117** | **0.0768** |

### CPU speed and host RAM benchmarks (0.17.0 vs. 0.18.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.17.0 Wall (s) | v0.18.0 Wall (s) | Delta | v0.17.0 RSS (MB) | v0.18.0 RSS (MB) |
|---|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 2.73 | 2.82 | +0.10 s | 524.0 | 524.0 |
| CosMx lung 12 (3.27M) Prior | 2.89 | 2.97 | +0.08 s | 584.3 | 584.2 |
| CosMx lung 6 (4.03M) SF | 3.13 | 3.26 | +0.13 s | 623.4 | 622.8 |
| CosMx lung 6 (4.03M) Prior | 3.39 | 3.52 | +0.13 s | 718.7 | 718.8 |
| CosMx lung 9 (2.99M) SF | 1.95 | 2.02 | +0.06 s | 457.2 | 457.0 |
| CosMx lung 9 (2.99M) Prior | 2.11 | 2.18 | +0.07 s | 508.5 | 508.7 |
| CosMx lung 12 FOV 1 (1.15M) Prior | 0.94 | 0.97 | +0.03 s | 233.2 | 233.2 |
| Xenium lung cancer SF | 0.20 | 0.21 | +0.01 s | 90.8 | 91.2 |
| Xenium lung cancer Prior | 0.20 | 0.20 | +0.00 s | 88.6 | 88.1 |
| Xenium healthy kidney SF | 0.13 | 0.13 | -0.00 s | 69.8 | 70.1 |
| Xenium healthy kidney Prior | 0.11 | 0.12 | +0.00 s | 71.2 | 71.2 |
| Xenium kidney cancer SF | 0.14 | 0.13 | -0.01 s | 63.2 | 63.6 |
| Xenium kidney cancer Prior | 0.12 | 0.13 | +0.01 s | 63.9 | 63.8 |
| Stain registration CosMx lung 12 FOV 1 | 6.38 | 6.45 | +0.06 s | 373.7 | 373.6 |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0, v0.17.0, and v0.18.0 match v0.15.0 100% bit-for-bit on every Open-6 accuracy and null metric while adding the CPU speedups, RAM reductions, 3D volumetric engine, and sub-micron cross-gene optical-burst rejection tabulated above):*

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
