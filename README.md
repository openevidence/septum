# SEPTUM

**SEPTUM** assigns single-molecule spatial transcripts to cells in 2D and 3D with zero tuning knobs. It works across Xenium, CosMx, MERFISH and MERSCOPE, Stereo-seq, 2 µm binned Visium HD, and Panbiota `.pbx` spatial files, either with nuclear stains or completely stain-free.

![SEPTUM benchmark overview](figures/septum_overview.png)

## Why SEPTUM

- **Strong accuracy across platforms without parameter tuning:** Across 16 unseen human and mouse tissues, prior-guided SEPTUM matches fixed-radius expansion on cytoplasm F1 (0.70 versus 0.70–0.71 for 3–5 µm Voronoi) while beating it on cell-boundary membrane F1 (0.76 versus 0.63–0.64). It outperforms ProSeg on both cytoplasm (0.70 versus 0.51) and membranes (0.76 versus 0.36), beats Baysor on cytoplasm with nuclei (0.70 versus 0.34) while tying it on membranes (0.76 versus 0.76), and beats stain-free Baysor on membranes (0.73 versus 0.65) while tying on cytoplasm (0.38 versus 0.39).
- **Fast on standard CPUs:** SEPTUM runs in a native C++20 core using standard threads (no OpenMP library required on Linux or macOS). On matched 16-thread CPU runs, the solver finishes 26× faster than Baysor and 47× faster than ProSeg (10.5× and 18× faster end to end including file I/O), and it segments 4-million-transcript slides in a few seconds using under 750 MB of RAM.
- **Recovers unstained cell types and missing nuclei:** When nuclear stains miss an entire cell population or part of a slide, SEPTUM evaluates unseeded RNA hills against the surrounding cells and recovers the missing cells automatically.
- **Clean negative controls and invariance:** On uniform noise and depth gradients (up to 1.6 million 2D transcripts and 400,000 3D transcripts), SEPTUM returns zero false cells, and shuffling input row order produces the exact same cells.
- **Built-in stain-shift check and `.pbx` support:** `locate_stain` detects and corrects displaced 2D nuclear masks before segmentation, and `load_transcripts` reads local files or remote HTTP Range `.pbx` atlases with no SciPy dependency.

## Summary of Latest Results

| Benchmark | Mode | Cell F1 | Notes |
|---|---|---:|---|
| 16 unseen multi-platform tissues | Prior-guided | 0.70 | 0.76 membrane F1; 0.9 s solver / 2.6 s total |
| MERSCOPE (6 regions, 24.3M transcripts) | Prior / Stain-free | 0.90 / 0.65 | Strict free-cytoplasm F1 |
| MERFISH U-2 OS (144 held-out fields) | Prior / Stain-free | 0.81 / 0.68 | Cultured single cells |
| Xenium 3D Mouse Brain | Prior / Stain-free | 0.74 / 0.41 | Native 3D axial segmentation |
| Blind FFPE Human Skin (29 tiles, 63.1M tx) | One type unstained | 0.59 | 0.70 all nuclei; 0.53 half; 0.37 unstained type |
| Re-binned spatial arrays (127 datasets) | 2 µm / 0.5 µm bins | 0.61 / 0.62 | Re-binned as Visium HD and Stereo-seq |

## Installation

```bash
pip install septum
```

Install optional file-format extras (`pandas`, `pyarrow`, `anndata`, and `shapely`) with:

```bash
pip install "septum[io]"
```

To build from source, you need a C++20 compiler (no OpenMP library is required):

```bash
pip install .
```

## Quick Start

### Python API

```python
import septum

# Read Xenium, CosMx, MERFISH, CSV/Parquet, or a local/remote .pbx file
tx = septum.load_transcripts("transcripts.parquet")

# Stain-free segmentation (2D or 3D when z is provided)
res = septum.segment(tx["x"], tx["y"], tx["gene_id"], z=tx["z"], n_threads=8)

# Prior-guided segmentation with nuclear labels and cell polygons
res_guided = septum.segment(
    tx["x"], tx["y"], tx["gene_id"], z=tx["z"],
    prior_cell_id=tx["prior_cell_id"],
    gene_names=tx["gene_names"],
    n_threads=8,
    compute_polygons=True,
)

# Save an AnnData cell-by-gene matrix and GeoJSON boundaries
res_guided.save_anndata(
    "cells.h5ad", tx["x"], tx["y"], tx["gene_id"],
    z=tx["z"], gene_names=tx["gene_names"],
)
res_guided.save_geojson("cells.geojson")
```

### Correcting Displaced Nuclear Masks

```python
import septum

shift, facts = septum.locate_stain(
    tx["x"], tx["y"], tx["gene_id"], tx["prior_cell_id"], n_threads=8
)
if facts["verdict"] == "moved":
    fixed = septum.relabel_stain(
        tx["x"], tx["y"], tx["prior_cell_id"], shift, facts["radius"], n_threads=8
    )
    res = septum.segment(
        tx["x"], tx["y"], tx["gene_id"], prior_cell_id=fixed, n_threads=8
    )
```

### Command Line

```bash
septum transcripts.parquet -o out_dir -t 8 --polygons
septum sample.pbx -o out_dir -t 8 --no-prior
```

## How It Works and Known Limits

SEPTUM splits transcripts into two independent gene halves and finds the spatial scale where the two halves agree best over local background. It then separates touching cells along density ridges and gene-expression boundaries, estimates each cell's reach from the density falloff around its nucleus, and tests unseeded regions for missing or unstained cells. On Visium HD data, pass 2 µm bins rather than coarse 8 µm bins so sub-cell spatial structure stays intact. Known edge cases include a small number of extra unseeded calls on very sparse edge tiles when all nuclei are already present, 3 border-strip calls when half of a real slide is replaced by uniform noise, and fallback to 2D on synthetic noise slabs stacked above a thin 3D cell layer.

## Documentation and Citation

- Method derivation and algorithm details: [METHOD.md](METHOD.md)
- Release history and detailed per-version benchmarks: [CHANGELOG.md](CHANGELOG.md)
- Formal numerical and safety contracts: [CLAIM.md](CLAIM.md)
- Empirical constant audit: [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- License: Apache-2.0 ([LICENSE](LICENSE)) · Citation: [CITATION.cff](CITATION.cff)
