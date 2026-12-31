# SEPTUM

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

**SEPTUM** assigns single-molecule spatial transcripts to cells in 2D and 3D with zero tuning knobs. It works across Xenium, CosMx, MERFISH and MERSCOPE, Stereo-seq (`.gem`/`.gem.gz`), 2 µm binned Visium HD directories, and Panbiota spatial `.pbx` files (with physical `cell/spatial` coordinates), either with nuclear stains or completely stain-free, in memory or streamed directly from disk.

![SEPTUM benchmark overview](https://raw.githubusercontent.com/openevidence/septum/main/figures/septum_overview.png)

## Why SEPTUM

- **No tuning for a new platform or tissue.** Cell width, cytoplasmic reach, and background thresholds are inferred from the transcripts themselves with one unified recipe.
- **Strong recovery when stains miss nuclei.** Given nuclei teach SEPTUM which genes are nuclear-enriched so it finds cells whose nuclei the stain missed. In an unseen human colon cancer section with nuclei on one side only, cytoplasm F1 reached 0.53 (against 0.68 with all nuclei and 0.36 for 5 µm expansion).
- **Works without any stain.** SEPTUM locates nuclei from nuclear-enriched genes, leaves extracellular transcripts unassigned, and recovers cells in sparse tissue. On four unseen membrane-stained tissues without a stain, membrane F1 is 0.74 for SEPTUM versus 0.65 for Baysor, while cytoplasm F1 is level (0.39 each) and segmentation runs about 31 times faster (10 times including file I/O).
- **Streams whole sections in half a gigabyte.** `segment_stream` reads directly from disk and matches in-memory `segment` bit-for-bit. A 53-million-transcript human prostate section finishes in roughly a minute stain-free or two minutes with nuclei on 8 threads in about 0.5 GiB of memory. Some sections need more (see limits).
- **Fits standard spatial workflows.** Reads Xenium, CosMx, MERFISH/MERSCOPE, Stereo-seq, Visium HD, and spatial `.pbx`, drops low-quality calls (`qv < 20`) and control probes by default, and exports AnnData, RFC-7946 GeoJSON polygons, Xenium Ranger bundles, and uniform Zarr v3 SpatialData.
- **Calibrated on structureless noise.** Uniform 2D/3D noise, density gradients, Gaussian clouds, painted nuclei on plain noise, and molecules read several times under other names (optical bursts) return 0 cells in memory and from disk (see the limits below for patchy noise).

## Summary of Latest Results

F1 measures 1-to-1 agreement with reference cells (1 is perfect); "Cytoplasm" scores transcripts outside given nuclei. Public cohorts below include data used during development.

| Data | Cytoplasm F1 | All transcripts F1 |
|---|---:|---:|
| MERSCOPE, with nuclei | 0.901 | 0.945 |
| MERSCOPE, no stain | 0.674 | 0.756 |
| Xenium mouse brain in 3D, with nuclei | 0.743 | 0.875 |
| Xenium mouse brain in 3D, no stain | 0.491 | 0.609 |
| Kidney and lung (Xenium, CosMx), with nuclei | 0.659 | 0.839 |
| Kidney and lung (Xenium, CosMx), no stain | 0.467 | 0.591 |

## Installation

```bash
pip install septum
```

Built packages exist for Linux and macOS and Python 3.10 to 3.13. Plain `.csv`, `.tsv`, `.gem` (and `.gz`) tables and `.pbx` files need nothing else. For Parquet, AnnData, polygons and SpatialData, install the file-format extras (`pandas`, `pyarrow`, `anndata`, `shapely`, `zarr`):

```bash
pip install "septum[io]"
```

Building from source requires a C++20 compiler (no OpenMP library required):

```bash
pip install .
```

## Quick Start

### Python API

```python
import septum

tx = septum.load_transcripts("transcripts.parquet")
res = septum.segment(
    tx["x"], tx["y"], tx["gene_id"], z=tx["z"],
    prior_cell_id=tx["prior_cell_id"],
    gene_names=tx["gene_names"],
)
res.save_anndata("cells.h5ad", x=tx["x"], y=tx["y"], gene_id=tx["gene_id"], z=tx["z"])
res.save_spatialdata("sample.zarr", x=tx["x"], y=tx["y"], gene_id=tx["gene_id"], z=tx["z"])
```

### Command Line

```bash
septum transcripts.parquet -o out_dir --anndata --polygons --xenium-ranger --spatialdata
septum sample.pbx -o out_dir --stream
```

Run offline verification (nulls, invariances, partial-nuclei benchmark, and adversarial stress probes) with [`benchmarks/reproduce_public.py`](https://github.com/openevidence/septum/blob/main/benchmarks/reproduce_public.py) (`python3 benchmarks/reproduce_public.py --quick`), or reproduce public CC BY 4.0 Xenium runs with [`benchmarks/reproduce.py`](https://github.com/openevidence/septum/blob/main/benchmarks/reproduce.py).

## Limitations and Trade-offs

- **Where ProSeg and Baysor lead:** Across 16 unseen tissues on matched 16-thread CPUs (ProSeg 3.2 compiled from crates.io with default settings and `--transcript-id-column` alignment; Baysor 0.9 with `-s 6.0`), ProSeg achieves lower mutually exclusive co-expression (MECR 0.042 vs SEPTUM 0.062) and rejects more negative-control probes (63% vs 23%) by aggressively pruning peripheral RNA, while trading lower cytoplasm F1 (0.51 vs 0.70) and roughly 41× longer segmentation runtime. Baysor achieves lower MECR (0.034 prior, 0.037 stain-free) and higher pooled foreground ARI with nuclei (0.65 vs 0.53) while splitting cells about 3.3× relative to nuclei (0.34 prior cytoplasm F1, 0.76 membrane F1 vs SEPTUM 0.77) at roughly 23–31× longer runtime.
- **When all nuclei are stained:** Simple 5 µm nuclear expansion can match or slightly beat SEPTUM on cytoplasm F1, especially in sparse tissue (0.69 vs 0.68 in the unseen colon section). SEPTUM's largest accuracy gain is where nuclear stains are partial or missing.
- **Harder noise:** Patchy noise in which every patch has genes of its own, bare glass outside tissue, and painted nuclei beside thin tissue can still produce false cells. Crop empty glass when possible.
- **Very thin fields with one cell type:** Where cells hold about ten molecules or fewer, SEPTUM tells them from random clumps by the genes that go together. A small field in which all cells are of one type gives it nothing to go by and may come back empty. Several cell types, or a larger field, make this rare.
- **Memory without nuclei:** Of four whole slides that were streamed, three stay below 0.6 GiB. A colon slide with 18 million transcripts takes 2.3 GiB, in the search for thin cells between those already found.
- **3D without nuclei:** Very dense brain sections can be cut into far too many layers when a `z` coordinate is given without nuclei. Leave `z` out for sections that are one cell thick. Bent sheets of cells with loose molecules above them are sometimes cut into layers as well.
- **Runtime, cell merging, and small fields:** Guided disk streaming runs up to twice as long as stain-free streaming; stain-free mode leaves extracellular RNA unassigned (improving precision and MECR while lowering pooled foreground ARI) and can merge touching cells (~0.73× reference count on dense colon). Fields with fewer than about 20 nuclei may return empty. For Visium HD, pass 2 µm bins rather than 8 µm bins.

## Citation

If you use SEPTUM, please cite [CITATION.cff](https://github.com/openevidence/septum/blob/main/CITATION.cff):

```bibtex
@software{tarashansky2026septum,
  author = {Tarashansky, Alexander and {OpenEvidence}},
  title = {SEPTUM: Zero-Tuning Spatial Transcriptomics Cell Segmentation},
  year = {2026},
  url = {https://github.com/openevidence/septum},
  note = {Corresponding author: OpenEvidence}
}
```

## Documentation and License

- Method derivation and algorithm details: [METHOD.md](https://github.com/openevidence/septum/blob/main/METHOD.md)
- Release history and detailed per-version benchmarks: [CHANGELOG.md](https://github.com/openevidence/septum/blob/main/CHANGELOG.md)
- Formal numerical and safety contracts: [CLAIM.md](https://github.com/openevidence/septum/blob/main/CLAIM.md)
- Empirical constant audit: [C3_CONSTANT_AUDIT.md](https://github.com/openevidence/septum/blob/main/C3_CONSTANT_AUDIT.md)
- License: Apache-2.0 ([LICENSE](https://github.com/openevidence/septum/blob/main/LICENSE))
