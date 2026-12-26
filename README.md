# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.16.0 accelerates the C++20 spatial-field engine with 100% bit-exact output parity against 0.15.0 across all six public open benchmarks (10.61M transcripts, identical cell IDs, posteriors, and non-timing diagnostics). On 8 CPU cores, segmentation runs **2.8x to 3.3x faster on 3M–4M CosMx tissues** (2.99M lung 9 in 1.96 s vs. 6.41 s; 3.27M lung 12 in 2.78 s vs. 7.97 s; 4.03M lung 6 in 3.19 s vs. 9.39 s; 1.15M single-FOV prior in 0.92 s), cuts Xenium peak RAM by 24%–45% (114.6 to 63.3 MB) by eliminating SciPy imports on `segment()`, and replaces dense 3D `passes()` allocation with an exact ordered-tile maximum spanning forest (**24.2x faster and 6.0x lower RAM** on a 16.8M-voxel 3D volume). Open empirical constants remain unchanged at **9** (4 core solver plus 5 preserved stain-registration constants; full audit in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)).

## What's new in 0.16.0

- **Dual feasible-circulation rate tournament & compact signed-imbalance push-relabel (`dual_cut.hpp`):** Certifies uncompetitive flow rates with an exact integer circulation upper bound before invoking max-flow, runs push-relabel on an exposed-only sparse graph with a single live-prefix BFS queue, and keeps 100% bit-identical cuts.
- **Fused block voting, parallel radix sort, hash occupancy, and single-cover hill climb (`vote_packets.hpp`, `field_accel.hpp`):** Fuses two-rail contour deposition with coarse `2x2` pooling, replaces dense `np.unique` / `np.sort` scratch with parallel 64-bit radix sort and open-addressed hash occupancy, prunes leave-one-out nearest-nucleus search with bounding boxes, and climbs both rails in a single tile cover.
- **Zero SciPy loaded on `segment()`:** Replaces `scipy.ndimage` box morphology with pure-NumPy separable prefix sums and defers `scipy` imports to `locate_stain()` and `to_count_matrix()`, cutting peak RSS by 24%–45% on Xenium ROIs and 1.4%–9.1% on multi-million-transcript CosMx tissues.
- **Exact ordered-tile 3D `passes()` (`passage.hpp`):** Streams 3D standing-apart hill-pass validation tile by tile via an exact ordered prefix-spanning forest instead of materializing an `L x H x W` dense volume, running 24.2x faster (2.43 to 0.10 s) with 6.0x lower peak RAM (627.8 to 104.2 MB) on 16.8M voxels and 2.30x faster (193.1 to 120.3 MB, -37.7% RAM) on a degenerate 769x783 uniform occupied lattice.
- **100% bit-exact parity & zero false calls across all five null classes:** Every cell ID, posterior, and non-timing diagnostic matches 0.15.0 identically on all 12 Open-6 stain-free and prior-guided runs, with 0 false cells across all 5 official nulls, 0/8,000,000 across five 1.6M uniform Poisson runs, 0/54 full-density blurred real tissues, 0/18 fake-prior blurred tissues, 0 on 3x/6x depth ramps, 1.0 shuffle ARI, and 0.0 5-seed flip rate.
- **Honest tradeoff vs. 0.15.0:** Because `scipy` is now imported lazily on the first `locate_stain()` call rather than at module import time, the first in-process `locate_stain()` call pays a one-time ~0.20 s Python import cost (CosMx lung 12 FOV 1: 6.17 to 6.40 s; subsequent calls and peak RAM are unchanged).

## Open-6 Paired Benchmarks (0.15.0 vs. 0.16.0, 10.61M transcripts, live 8-thread CPU)

*Note: Foreground ARI (`fg ARI`) and both-assigned ARI (`ba ARI`) are evaluated identically on both versions over all reference foreground transcripts (`ref > 0`). All 12 stain-free and prior-guided runs match 0.15.0 bit-for-bit.*

### Stain-free accuracy (0.15.0 vs. 0.16.0, 100% bit-exact)

| Dataset | v0.15.0 SF F1 | v0.16.0 SF F1 | v0.15.0 SF fg ARI | v0.16.0 SF fg ARI | v0.16.0 SF ba ARI | v0.16.0 SF IoU | v0.16.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4171 | 0.4171 | 0.6229 | 0.6229 | 0.6229 | 0.5187 | 0.1282 |
| CosMx lung 6 (4.03M) | 0.3235 | 0.3235 | 0.3966 | 0.3966 | 0.4454 | 0.3620 | 0.0566 |
| CosMx lung 9 (2.99M) | 0.3945 | 0.3945 | 0.4688 | 0.4688 | 0.5009 | 0.3978 | 0.0779 |
| Xenium kidney cancer | 0.5747 | 0.5747 | 0.5517 | 0.5517 | 0.5517 | 0.3636 | 0.1296 |
| Xenium kidney healthy | 0.5067 | 0.5067 | 0.5403 | 0.5403 | 0.5403 | 0.4545 | 0.0508 |
| Xenium lung cancer | 0.3951 | 0.3951 | 0.4618 | 0.4618 | 0.4618 | 0.2556 | 0.1315 |
| **Mean / Median** | **0.4353** | **0.4353** | **0.5070** | **0.5070** | **0.5205** | **0.3807** | **0.0958** |

### Prior-guided accuracy (0.15.0 vs. 0.16.0, 100% bit-exact)

| Dataset | v0.15.0 Prior F1 | v0.16.0 Prior F1 | v0.15.0 Prior fg ARI | v0.16.0 Prior fg ARI | v0.16.0 Prior ba ARI | v0.16.0 Prior IoU | v0.16.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6548 | 0.6548 | 0.0566 | 0.0566 | 0.9003 | 0.8000 | 0.1364 |
| CosMx lung 6 (4.03M) | 0.6874 | 0.6874 | 0.1690 | 0.1690 | 0.9274 | 0.8243 | 0.0649 |
| CosMx lung 9 (2.99M) | 0.6506 | 0.6506 | 0.0183 | 0.0183 | 0.8859 | 0.7961 | 0.0862 |
| Xenium kidney cancer | 0.9353 | 0.9353 | 0.8264 | 0.8264 | 0.9704 | 0.9545 | 0.0727 |
| Xenium kidney healthy | 0.7349 | 0.7349 | 0.0280 | 0.0280 | 0.9593 | 0.8235 | 0.0372 |
| Xenium lung cancer | 0.6302 | 0.6302 | 0.7717 | 0.7717 | 0.8005 | 0.7123 | 0.0809 |
| **Mean / Median** | **0.7155** | **0.7155** | **0.3117** | **0.3117** | **0.9073** | **0.8117** | **0.0768** |

### CPU speed and host RAM benchmarks (0.15.0 vs. 0.16.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.15.0 Wall (s) | v0.16.0 Wall (s) | Speedup | v0.15.0 RSS (MB) | v0.16.0 RSS (MB) |
|---|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 7.97 | 2.78 | 2.87x | 531.0 | 523.7 |
| CosMx lung 12 (3.27M) Prior | 7.87 | 2.83 | 2.79x | 604.4 | 584.2 |
| CosMx lung 6 (4.03M) SF | 9.39 | 3.19 | 2.94x | 641.6 | 622.9 |
| CosMx lung 6 (4.03M) Prior | 9.33 | 3.34 | 2.80x | 730.1 | 718.2 |
| CosMx lung 9 (2.99M) SF | 6.41 | 1.96 | 3.27x | 481.5 | 457.1 |
| CosMx lung 9 (2.99M) Prior | 6.32 | 2.08 | 3.04x | 559.3 | 508.4 |
| CosMx lung 12 FOV 1 (1.15M) Prior | 2.63 | 0.92 | 2.86x | 256.2 | 233.4 |
| Xenium lung cancer SF | 0.48 | 0.24 | 2.04x | 142.9 | 108.0 |
| Xenium lung cancer Prior | 0.42 | 0.18 | 2.26x | 127.6 | 88.2 |
| Xenium healthy kidney SF | 0.24 | 0.14 | 1.69x | 114.6 | 75.2 |
| Xenium healthy kidney Prior | 0.20 | 0.11 | 1.82x | 118.5 | 70.8 |
| Xenium kidney cancer SF | 0.26 | 0.18 | 1.46x | 137.9 | 101.0 |
| Xenium kidney cancer Prior | 0.19 | 0.12 | 1.63x | 114.6 | 63.3 |
| Stain registration CosMx lung 12 FOV 1 | 6.17 | 6.40 | 0.97x | 375.0 | 373.1 |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0 matches v0.15.0 100% bit-for-bit on every accuracy and null metric while adding the 2.8x–3.3x CPU speedups and RAM reductions tabulated above):*

![SEPTUM v0.15.0 accuracy and null benchmark overview (bit-exact with v0.16.0)](figures/plate_v0150_benchmark_overview.png)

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
