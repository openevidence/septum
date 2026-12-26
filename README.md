# SEPTUM

**SEPTUM** is a zero-tuning-knob spatial transcript-to-cell segmentation engine for 2D and 3D subcellular spatial transcriptomics (Xenium, CosMx SMI, MERFISH/MERSCOPE, Stereo-seq, and 2 µm binned Visium HD).

Version 0.15.0 replaces the legacy multi-stage solver with a deterministic, tile-streamed C++20 spatial-field engine that runs identically on Linux and macOS with zero OpenMP dependency (-5,818 net lines in `src/`). Across the six full public open benchmarks (10.61M transcripts), stain-free 1:1 cytoplasm F1 jumps by +9.75 points (0.3378 to 0.4353, passing blind Baysor 0.9.0 at 0.3796 / 0.3943), prior-guided mean F1 rises by +2.94 points (0.6862 to 0.7155), segmentation speeds up 4.8x to 12.2x on 8 CPU cores (3.27M CosMx transcripts in 8.05 s vs. 93.60 s), peak host RAM drops up to 74.2% (1,739.3 to 448.8 MB on 1.15M single-FOV CosMx), and open empirical cliff constants drop from 29 to **9** (4 core solver plus 5 preserved stain-registration constants; full audit in [METHOD.md](METHOD.md) and [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)).

## What's new in 0.15.0

- **Unified split-gene contour-vote & exact max-flow engine:** Segments 2D and 3D tissues from transcript clouds alone or with nuclear priors using co-occurrence-balanced gene splitting, contour-tangential voting, exact push-relabel maximum flow (with the 2D square-lattice self-avoiding-walk perimeter prior), standing-apart hill-pass validation, and steepest-ascent hill climbing.
- **Large stain-free and prior-guided accuracy gains:** Lifts stain-free 6-dataset mean 1:1 cytoplasm F1 from 0.3378 to 0.4353 (+9.75 pp; CosMx lung 6 jumps 4.35x from 0.0743 to 0.3235, lung 12 jumps 2.12x from 0.1964 to 0.4171) and mean stain-free foreground ARI 11.2x (0.0454 to 0.5070), while lifting prior-guided mean F1 from 0.6862 to 0.7155 (+2.94 pp; Xenium kidney cancer 0.7910 to 0.9353, healthy kidney 0.6773 to 0.7349).
- **4.8x–12.2x faster CPU engine & lower peak RAM:** Segments 3.27M CosMx transcripts in 7.96 s (prior) and 8.05 s (stain-free) on 8 CPU threads with 932–935 MB peak RSS (1.15M single-FOV prior in 2.63 s and 448.8 MB, -74.2% RAM; Xenium ROIs in 0.20–0.47 s, 6.6x–9.9x faster), running multi-threaded natively on macOS and Linux with zero `libomp` dependency.
- **Deep/large cells, small exclusive panels, and Visium HD weights:** Handles deep (1,500–3,000 tx/cell) and large (R = 25 µm) cells in 2D and 3D, exclusive low-plex panels down to 1 gene (including spatially segregated single-marker compartments with ambient noise), UMI `weights`, extreme coordinate scales (1e-40 to 1e+37), stray 2D/3D outliers up to 1e16, shifted/jittered collinear nulls, and strictly monotone guided nuclear posteriors (`posterior = 1.0` inside live nuclei).
- **All five null classes at zero false calls:** Zero false cells on all 5 official Open-6 nulls, 0/8,000,000 across five 1.6M uniform Poisson runs, 0/54 full-density blurred real tissues (15/30/60 µm, zero subsampling; down from 1/54 in 0.13.0) and 0/18 full-density blurred real tissues with fake nuclear priors, 0 on 3x depth ramps, exact 1.0 shuffle ARI, and 0.0 5-seed flip rate.
- **Runtime note on BLAS concurrency:** While `segment()` or `locate_stain()` runs, SEPTUM's process-wide C-ABI BLAS guard temporarily limits other NumPy/BLAS work in the same process to 1 thread to prevent OpenBLAS 0.3.29 worker corruption, restoring prior local and global thread counts cleanly on exit.
- **Honest tradeoffs vs. 0.13.0:** Because stain-free mode assigns nearly all transcripts inside accepted tissue (99.3%–100.0% vs. 12.2%–92.7% in 0.13.0), control-probe unassigned fraction drops (0.6388 to 0.0034 stain-free, 0.3416 to 0.1849 prior) and raw mean MECR rises (0.0583 to 0.0958 stain-free; prior median 0.0655 to 0.0768; filter control probes upstream if unwanted). Individual dips occur on Xenium kidney cancer stain-free F1 (-0.67 pp), CosMx lung 6 prior F1 (-2.13 pp), Xenium lung cancer prior F1 (-1.23 pp), and prior 1:m median F1 (0.6775 to 0.6714, -0.61 pp). Cell-sized isolated noise islands (80 µm) and sharp high-contrast (20:1) density checkerboards are called as cells by the standing-apart hill rule, and `backend="cuda"` is removed in favor of the fast portable CPU core.

## Open-6 Paired Benchmarks (0.13.0 vs. 0.15.0, 10.61M transcripts, live 8-thread CPU)

*Note: Foreground ARI (`fg ARI`) and both-assigned ARI (`ba ARI`) in the paired tables below are evaluated identically on both versions over all reference foreground transcripts (`ref > 0`).*

### Stain-free accuracy (0.13.0 vs. 0.15.0)

| Dataset | v0.13.0 SF F1 | v0.15.0 SF F1 | v0.13.0 SF fg ARI | v0.15.0 SF fg ARI | v0.15.0 SF ba ARI | v0.15.0 SF IoU | v0.15.0 SF MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.1964 | 0.4171 | 0.0013 | 0.6229 | 0.6229 | 0.5187 | 0.1282 |
| CosMx lung 6 (4.03M) | 0.0743 | 0.3235 | 0.0001 | 0.3966 | 0.4454 | 0.3620 | 0.0566 |
| CosMx lung 9 (2.99M) | 0.3020 | 0.3945 | 0.0009 | 0.4688 | 0.5009 | 0.3978 | 0.0779 |
| Xenium kidney cancer | 0.5814 | 0.5747 | 0.1813 | 0.5517 | 0.5517 | 0.3636 | 0.1296 |
| Xenium kidney healthy | 0.4841 | 0.5067 | 0.0655 | 0.5403 | 0.5403 | 0.4545 | 0.0508 |
| Xenium lung cancer | 0.3886 | 0.3951 | 0.0236 | 0.4618 | 0.4618 | 0.2556 | 0.1315 |
| **Mean / Median** | **0.3378** | **0.4353** | **0.0454** | **0.5070** | **0.5205** | **0.3807** | **0.0958** |

### Prior-guided accuracy (0.13.0 vs. 0.15.0)

| Dataset | v0.13.0 Prior F1 | v0.15.0 Prior F1 | v0.13.0 Prior fg ARI | v0.15.0 Prior fg ARI | v0.15.0 Prior ba ARI | v0.15.0 Prior IoU | v0.15.0 Prior MECR |
|---|---:|---:|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) | 0.6527 | 0.6548 | 0.0434 | 0.0566 | 0.9003 | 0.8000 | 0.1364 |
| CosMx lung 6 (4.03M) | 0.7087 | 0.6874 | 0.1225 | 0.1690 | 0.9274 | 0.8243 | 0.0649 |
| CosMx lung 9 (2.99M) | 0.6448 | 0.6506 | 0.0166 | 0.0183 | 0.8859 | 0.7961 | 0.0862 |
| Xenium kidney cancer | 0.7910 | 0.9353 | 0.1324 | 0.8264 | 0.9704 | 0.9545 | 0.0727 |
| Xenium kidney healthy | 0.6773 | 0.7349 | 0.0195 | 0.0280 | 0.9593 | 0.8235 | 0.0372 |
| Xenium lung cancer | 0.6425 | 0.6302 | 0.2948 | 0.7717 | 0.8005 | 0.7123 | 0.0809 |
| **Mean / Median** | **0.6862** | **0.7155** | **0.1049** | **0.3117** | **0.9073** | **0.8117** | **0.0768** |

### CPU speed and host RAM benchmarks (0.13.0 vs. 0.15.0, 8 threads, 3x paired AB/BA)

| Workload (8 threads, n = 3 AB/BA) | v0.13.0 Wall (s) | v0.15.0 Wall (s) | Speedup | v0.13.0 RSS (MB) | v0.15.0 RSS (MB) |
|---|---:|---:|---:|---:|---:|
| CosMx lung 12 (3.27M) SF | 93.60 | 8.05 | 11.63x | 1048.1 | 935.2 |
| CosMx lung 12 (3.27M) Prior | 38.14 | 7.96 | 4.79x | 1131.4 | 932.2 |
| CosMx lung 6 (4.03M) SF | 64.96 | 9.45 | 6.87x | 1378.0 | 1118.1 |
| CosMx lung 9 (2.99M) SF | 78.38 | 6.44 | 12.17x | 1178.4 | 870.3 |
| CosMx lung 12 FOV 1 (1.15M) Prior | 12.87 | 2.63 | 4.89x | 1739.3 | 448.8 |
| Xenium lung cancer SF | 4.70 | 0.47 | 9.91x | 2333.8 | 2165.3 |
| Xenium lung cancer Prior | 2.67 | 0.41 | 6.55x | 2414.4 | 2165.4 |
| Xenium healthy kidney SF | 1.70 | 0.24 | 7.22x | 1537.2 | 1463.5 |
| Xenium healthy kidney Prior | 1.45 | 0.20 | 7.33x | 1617.4 | 1479.6 |
| Stain registration CosMx lung 12 FOV 1 | 6.42 | 6.32 | 1.02x | 534.7 | 533.4 |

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
