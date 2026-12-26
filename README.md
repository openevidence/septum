# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.17.0 upgrades SEPTUM's 3D engine with **native 3D `(z, r, c)` volumetric 6-face tissue detection**, **constant-memory active-plane ring-buffer streaming** (removing the `MAX_LAYERS = 256` ceiling completely), and **exact hierarchical bounding-box quadtree 3D nearest-nucleus search**, while remaining **100% bit-exact** against 0.16.0 across all six 2D public open benchmarks (10.61M transcripts) and cutting Xenium stain-free peak RAM by up to 37% (`101.1` to `63.5` MB). On tall 3D stacks (`5x5x64`, 640k transcripts), removing the 256-layer cap lifts stain-free 1:1 F1 from 0.0005 to **0.9957** (430 active layers at 175.0 MB RAM); on 40 µm-separated vertical noise overlays, the native 3D tissue cut eliminates **2,969 pure-noise cells down to 0** while cutting peak RAM **5.1x** (394.4 to 77.7 MB); and on sparse empty-glass 2D plates, exact memory-ratio sparse layout runs **2.09x faster** with **2.34x lower RAM**. Open empirical constants remain unchanged at **9** (4 core solver plus 5 preserved stain-registration constants; full audit in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)).

## What's new in 0.17.0

- **Native 3D `(z, r, c)` volumetric 6-face tissue mask (`volume_cut.hpp`):** Lifts tissue detection from a 2D projected mask to a sparse ordered 3D lattice with 6-face max-flow, `2x2x2` coarse pooling, and `3x3x3` fine refinement (`L = 1` reduces identically to 2D), curing vertical-occlusion false calls (`2,969` -> `0` pure-noise cells, `80,000` -> `0` assigned noise transcripts, `394.4` -> `77.7` MB RAM).
- **Active-plane `O(mz)` ring-buffer streaming & removal of `MAX_LAYERS = 256` (`frontier_3d.hpp`):** Streams 3D `depth_votes`, 3D `climb`/`climb_pair`, and 3D sampling across a rolling window of only `min(L, 2*mz + 1)` planes instead of allocating `L x H x W` slabs, unlocking uncapped tall 3D volumes (`L = 430–633` at `175–183` MB RAM, lifting 5x5x64 tall 3D stain-free F1 from 0.0005 to 0.9957).
- **Exact bottom-up bounding-box quadtree 3D nearest-nucleus search (`field_accel.hpp`):** Builds an exact coordinate-bounded hierarchy with exterior column/row strip certificates for 3D nearest-nucleus queries (keeping parallel flat cell-box indexing for zero-overhead 2D prior runs).
- **Derived memory-ratio sparse 2D layout (`n_sites > 4 * n`):** Automatically uses the bit-exact sparse `VolumeTape` layout when empty glass exceeds `4x` molecule count, speeding sparse diagonal bands up 2.09x (142.6 -> 61.0 MB) and cutting Xenium stain-free peak RAM by 6%–37% while keeping dense 3M–4M CosMx tissues 1.01x–1.02x faster at 0.0% RAM delta.
- **100% bit-exact 2D parity & zero false calls across all 2D and 3D nulls:** Identical `cell_id`, `posterior`, and non-timing diagnostics vs. 0.16.0 on all 12 Open-6 arms with zero SciPy loaded on `segment()`, 0 false calls across all 5 official null classes, 0/54 full-density blurred real tissues, 0/18 fake-prior blurred tissues, 0 on 3D uniform (40k & 400k) and 3D 3x depth ramps, and exact 1.0000 3D row-shuffle ARI.
- **Honest tradeoffs vs. 0.16.0:** Uncapping tall 3D stacks (`L = 430` SF / `L = 633` guided vs. capped `L = 1` / `L = 224` in 0.16.0) performs true 3D work (`2.58` s vs. `0.72` s collapsed-2D; `2.87` s vs. `1.30` s capped-224) while using 26%–27% less RAM; dense 3M–4M CosMx prior runs show tiny `+0.01–0.05` s code-layout variance (`0.98x–0.99x`, 0.0% RAM delta).

## 3D & Sparse Benchmarks (0.16.0 vs. 0.17.0, 8 threads, 3x paired AB/BA)

| 3D / Sparse Benchmark (8 threads, n = 3 AB/BA) | v0.16.0 Key Metric | v0.17.0 Key Metric | v0.16.0 RSS (MB) | v0.17.0 RSS (MB) |
|---|---:|---:|---:|---:|
| Tall 3D stack (5x5x64, 640k tx, SF) | F1 0.0005 (L=1) | F1 0.9957 (L=430) | 239.6 | 175.0 |
| 40 um vertical occlusion (5x5x16 + noise, SF) | 2969 pure-noise cells | 0 pure-noise cells | 394.4 | 77.7 |
| Deep 3D guided (5x5x64, 640k tx, Prior) | F1 0.9987 (L=224) | F1 0.9987 (L=633) | 250.3 | 183.4 |
| Sparse empty-glass 2D diagonal (30k tx) | 0.37 s | 0.18 s (2.09x) | 142.6 | 61.0 |

## Open-6 Paired Benchmarks (0.16.0 vs. 0.17.0, 10.61M transcripts, live 8-thread CPU)

*Note: Foreground ARI (`fg ARI`) and both-assigned ARI (`ba ARI`) are evaluated identically on both versions over all reference foreground transcripts (`ref > 0`). All 12 stain-free and prior-guided runs match 0.16.0 and 0.15.0 bit-for-bit.*

### Stain-free accuracy (0.16.0 vs. 0.17.0, 100% bit-exact)

| Dataset | v0.16.0 SF F1 | v0.17.0 SF F1 | v0.16.0 SF fg ARI | v0.17.0 SF fg ARI | v0.17.0 SF ba ARI | v0.17.0 SF IoU | v0.17.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.4171 | 0.4171 | 0.6229 | 0.6229 | 0.6229 | 0.5187 | 0.1282 |
| CosMx lung 6 (4.03M) | 0.3235 | 0.3235 | 0.3966 | 0.3966 | 0.4454 | 0.3620 | 0.0566 |
| CosMx lung 9 (2.99M) | 0.3945 | 0.3945 | 0.4688 | 0.4688 | 0.5009 | 0.3978 | 0.0779 |
| Xenium kidney cancer | 0.5747 | 0.5747 | 0.5517 | 0.5517 | 0.5517 | 0.3636 | 0.1296 |
| Xenium kidney healthy | 0.5067 | 0.5067 | 0.5403 | 0.5403 | 0.5403 | 0.4545 | 0.0508 |
| Xenium lung cancer | 0.3951 | 0.3951 | 0.4618 | 0.4618 | 0.4618 | 0.2556 | 0.1315 |
| **Mean / Median** | **0.4353** | **0.4353** | **0.5070** | **0.5070** | **0.5205** | **0.3807** | **0.0958** |

### Prior-guided accuracy (0.16.0 vs. 0.17.0, 100% bit-exact)

| Dataset | v0.16.0 Prior F1 | v0.17.0 Prior F1 | v0.16.0 Prior fg ARI | v0.17.0 Prior fg ARI | v0.17.0 Prior ba ARI | v0.17.0 Prior IoU | v0.17.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6548 | 0.6548 | 0.0566 | 0.0566 | 0.9003 | 0.8000 | 0.1364 |
| CosMx lung 6 (4.03M) | 0.6874 | 0.6874 | 0.1690 | 0.1690 | 0.9274 | 0.8243 | 0.0649 |
| CosMx lung 9 (2.99M) | 0.6506 | 0.6506 | 0.0183 | 0.0183 | 0.8859 | 0.7961 | 0.0862 |
| Xenium kidney cancer | 0.9353 | 0.9353 | 0.8264 | 0.8264 | 0.9704 | 0.9545 | 0.0727 |
| Xenium kidney healthy | 0.7349 | 0.7349 | 0.0280 | 0.0280 | 0.9593 | 0.8235 | 0.0372 |
| Xenium lung cancer | 0.6302 | 0.6302 | 0.7717 | 0.7717 | 0.8005 | 0.7123 | 0.0809 |
| **Mean / Median** | **0.7155** | **0.7155** | **0.3117** | **0.3117** | **0.9073** | **0.8117** | **0.0768** |

### CPU speed and host RAM benchmarks (0.16.0 vs. 0.17.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.16.0 Wall (s) | v0.17.0 Wall (s) | Speedup | v0.16.0 RSS (MB) | v0.17.0 RSS (MB) |
|---|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 2.76 | 2.70 | 1.02x | 523.9 | 523.9 |
| CosMx lung 12 (3.27M) Prior | 2.81 | 2.85 | 0.99x | 583.8 | 584.0 |
| CosMx lung 6 (4.03M) SF | 3.20 | 3.15 | 1.02x | 623.2 | 623.2 |
| CosMx lung 6 (4.03M) Prior | 3.35 | 3.40 | 0.98x | 718.5 | 718.6 |
| CosMx lung 9 (2.99M) SF | 1.96 | 1.94 | 1.01x | 456.8 | 456.9 |
| CosMx lung 9 (2.99M) Prior | 2.08 | 2.11 | 0.99x | 508.4 | 508.5 |
| CosMx lung 12 FOV 1 (1.15M) Prior | 0.92 | 0.93 | 0.99x | 232.5 | 233.7 |
| Xenium lung cancer SF | 0.24 | 0.21 | 1.16x | 107.8 | 90.7 |
| Xenium lung cancer Prior | 0.19 | 0.19 | 1.00x | 88.3 | 88.6 |
| Xenium healthy kidney SF | 0.15 | 0.13 | 1.14x | 74.3 | 69.8 |
| Xenium healthy kidney Prior | 0.11 | 0.11 | 0.99x | 70.7 | 71.1 |
| Xenium kidney cancer SF | 0.18 | 0.14 | 1.33x | 101.1 | 63.5 |
| Xenium kidney cancer Prior | 0.12 | 0.12 | 1.00x | 63.6 | 63.8 |
| Stain registration CosMx lung 12 FOV 1 | 6.40 | 6.39 | 1.00x | 373.7 | 373.8 |

*Visual accuracy and null overview below compares v0.13.0 against v0.15.0 (v0.16.0 and v0.17.0 match v0.15.0 100% bit-for-bit on every Open-6 accuracy and null metric while adding the CPU speedups, RAM reductions, and 3D volumetric upgrades tabulated above):*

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
