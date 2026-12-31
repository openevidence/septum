# SEPTUM

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

**SEPTUM** assigns single-molecule spatial transcripts to cells in 2D and 3D with zero tuning knobs. It works across Xenium, CosMx, MERFISH and MERSCOPE, Stereo-seq (`.gem`/`.gem.gz`), 2 µm binned Visium HD directories, and Panbiota spatial `.pbx` files (with physical `cell/spatial` coordinates), either with nuclear stains or completely stain-free, in memory or streamed directly from disk.

![SEPTUM benchmark overview](figures/septum_overview.png)

## Why SEPTUM

- **No tuning for a new platform or tissue.** The width of a cell, how far it reaches and what counts as noise are read from the transcripts themselves. The same settings gave every result below.
- **A stain that covers only part of a slide still helps.** The nuclei you give teach SEPTUM what a nucleus looks like in RNA, and it then finds the cells whose nuclei the stain missed. In a blind test on human colon cancer with nuclei on one side only, cytoplasm F1 was 0.53, against 0.68 with all nuclei; growing the given nuclei by 5 µm reached 0.36.
- **Works without any stain.** SEPTUM finds nuclei from the genes enriched in them, and leaves RNA that lies between cells unassigned. It also finds cells in tissue so thin that each holds only a handful of transcripts.
- **Fast, and strong at the membrane.** Without a stain, on four unseen tissues with stained membranes, membrane F1 is 0.75 for SEPTUM and 0.65 for Baysor. On cytoplasm the two are level. SEPTUM segments about 32 times as fast, or ten times as fast with file reading included (measured with v0.26).
- **Handles whole sections on an ordinary machine.** `segment_stream` reads from disk and returns the same cells as the in-memory version. A human prostate section with 53 million transcripts takes about a minute without nuclei and two with them, on 8 threads and in half a gigabyte of memory.
- **Fits into existing workflows.** It reads the usual file formats, drops low-quality calls and control probes by default, and writes AnnData, GeoJSON outlines, Xenium Ranger bundles and SpatialData.
- **Does not invent cells in plain noise.** Uniform noise, density gradients and painted-on nuclei without RNA to support them give no cells, in memory or from disk.

## Summary of Latest Results

F1 measures agreement with reference cells; 1 is perfect. "Cytoplasm" counts only the transcripts outside of the nuclei. Part of this data was used in development.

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

# Read Xenium Parquet, CosMx CSV, Stereo-seq .gem.gz, Visium HD dir, or spatial .pbx
tx = septum.load_transcripts("transcripts.parquet")

# Stain-free or prior-guided segmentation (auto-detects CPU affinity threads)
res = septum.segment(
    tx["x"], tx["y"], tx["gene_id"], z=tx["z"],
    prior_cell_id=tx["prior_cell_id"],
    gene_names=tx["gene_names"],
)

# Export to AnnData, Xenium Ranger, or SpatialData OME-Zarr
res.save_anndata("cells.h5ad", x=tx["x"], y=tx["y"], gene_id=tx["gene_id"], z=tx["z"])
res.save_xenium_ranger("xenium_ranger_out", x=tx["x"], y=tx["y"], gene_id=tx["gene_id"], z=tx["z"])
res.save_spatialdata("sample.zarr", x=tx["x"], y=tx["y"], gene_id=tx["gene_id"], z=tx["z"])
```

### Command Line

```bash
septum transcripts.parquet -o out_dir --anndata --polygons --xenium-ranger --spatialdata
septum sample.pbx -o out_dir --stream
```

Reproduce the null-calibration suite and public benchmarks with `python3 benchmarks/reproduce.py --quick` (offline) or `python3 benchmarks/reproduce.py --all --data-dir ./data` (CC BY 4.0 Xenium).

## How It Works and Known Limits

SEPTUM splits the genes into two halves and looks for the width at which both halves agree best on where cells are. It learns which genes are enriched in nuclei, to find the middle of a cell even where nuclei are darker than the cytoplasm. Touching cells are separated where density and expression change, and the reach of a cell follows from how fast its RNA thins out. Where cells hold too few transcripts for that, SEPTUM looks for places where different genes lie closer together than chance would have it.

Known limits:
- **With all nuclei given, simply growing each nucleus by 5 µm can be more accurate,** most of all where cells hold few transcripts. In the blind colon test it was slightly ahead at full depth too (0.69 against 0.68). SEPTUM pays off where nuclei are missing.
- **More time when nuclei are given:** finding missed nuclei takes extra passes, so a large section read from disk takes up to twice as long as without nuclei.
- **Background without a stain:** loose transcripts on bare glass, or beside very sparse tissue, are sometimes cut into cells. Crop empty glass where you can.
- **Merged cells without a stain:** in the blind colon test SEPTUM called about three cells for every four in the reference, so some hold more than one.
- **Transcripts at the rim of cells:** without nuclei, RNA between cells is left out. This makes calls more precise but loses some transcripts at the outer edge.
- **Very small fields** with fewer than about 20 nuclei can come back empty. Supply a larger field.
- **Visium HD:** pass the 2 µm bins, not the 8 µm bins.

## Citation

If you use SEPTUM, please cite [CITATION.cff](CITATION.cff):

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

- Method derivation and algorithm details: [METHOD.md](METHOD.md)
- Release history and detailed per-version benchmarks: [CHANGELOG.md](CHANGELOG.md)
- Formal numerical and safety contracts: [CLAIM.md](CLAIM.md)
- Empirical constant audit: [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- License: Apache-2.0 ([LICENSE](LICENSE))
