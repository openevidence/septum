# SEPTUM

**SEPTUM** assigns single-molecule spatial transcripts to cells in 2D and 3D with zero tuning knobs. It works across Xenium, CosMx, MERFISH and MERSCOPE, Stereo-seq (`.gem`/`.gem.gz`), 2 µm binned Visium HD directories, and Panbiota spatial `.pbx` files (with physical `cell/spatial` coordinates), either with nuclear stains or completely stain-free, in memory or streamed directly from disk.

![SEPTUM benchmark overview](figures/septum_overview.png)

## Why SEPTUM

- **Strong accuracy across platforms without parameter tuning:** Across unseen human and mouse tissues, prior-guided SEPTUM achieves 0.9013 mean free-cytoplasm F1 on MERSCOPE (6 regions, 24.3M transcripts), 0.7435 on 3D Xenium mouse brain, 0.6554 on the Open-6 Xenium and CosMx benchmark, and rescues ultra-sparse 1/30-depth human kidney tissue (`653` cells, 0.7048 all-transcript F1) via spatial-square cross-validation.
- **Stain-free nuclear-gene mapping and ambient RNA filtering:** Without nuclei, SEPTUM learns nuclear-enriched genes to locate dark nuclei on rich panels and leaves out gene-confirmed intercellular ambient RNA—lifting stain-free 3D mouse brain cytoplasm F1 to 0.4835 (0.5954 all-transcript F1), MERSCOPE stain-free F1 to 0.6707, and assigned-molecule ARI across every tested tissue.
- **Bounded-memory streaming and multi-core CPU speed:** `segment_stream` runs the exact same C++20 model directly from memory-mapped columns on Linux and macOS (53.3M-transcript human prostate in 82–107 s using 331–413 MiB peak RAM with identical labels, posteriors, and provenance hashes). Thread counts default automatically to your active CPU affinity (`sched_getaffinity`), and parallel C++20 hull construction builds 100,000 valid single-`Polygon` GeoJSON cells in 0.066 s.
- **Production spatial-biology workflows out of the box:** `load_transcripts` applies column-projected pure-PyArrow Parquet reads (2.8× lower peak RAM, no pandas required for Parquet), filters low-quality Xenium calls (`qv >= 20`) and non-biological control/blank codewords by default, and flags CosMx pixel-versus-Z unit mismatches. Results export directly to `int32` CSR `AnnData` (`.h5ad` with morphology columns), RFC-7946 single-`Polygon` GeoJSON, Xenium Ranger bundles (`save_xenium_ranger`), and `SpatialData` OME-Zarr (`save_spatialdata`).
- **Clean negative controls and input safety:** Uniform noise, 3×–6× depth gradients, log-normalized float32 inputs, binary inputs, and sub-micron triplet painted-nuclei controls return zero false cells both in memory and streamed. `.pbx` ingestion enforces streaming deflate limits, rejects duplicate gene IDs, and rejects dissociated embedding-only `cell/xy` files lacking physical `cell/spatial` coordinates.

## Summary of Latest Results

| Benchmark | Mode | Cell F1 | Notes |
|---|---|---:|---|
| MERSCOPE (6 regions, 24.3M tx, prior) | Prior-guided | 0.9013 | Free-cytoplasm F1 (`0.9454` all-tx) |
| MERSCOPE (6 regions, 24.3M tx, stain-free) | Stain-free | 0.6707 | `0.7528` all-tx, `0.6652` precision |
| Xenium Mouse Brain (3D, prior) | Prior-guided | 0.7435 | `0.8756` all-tx F1 |
| Xenium Mouse Brain (3D, stain-free) | Stain-free | 0.4835 | `0.5954` all-tx F1 (ambient RNA filtered) |
| Open-6 Xenium & CosMx (prior) | Prior-guided | 0.6554 | `0.8362` all-tx F1 |
| Open-6 Xenium & CosMx (stain-free) | Stain-free | 0.4673 | `0.5913` all-tx, `0.5394` assigned ARI |
| FFPE Human Lymph Node (62 tiles, prior) | Prior-guided | 0.6545 | 5,000-gene panel |
| FFPE Human Lymph Node (62 tiles, stain-free) | Stain-free | 0.3907 | `0.5087` all-tx, `0.4525` assigned ARI |
| Sparse Human Kidney (1/30 depth, prior) | Prior-guided | 0.6163 | `0.7048` all-tx (`653` cells recovered) |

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

SEPTUM splits transcripts into two balanced gene halves, finds the spatial scale where both halves agree best over local background, learns nuclear-enriched genes to center cells when nuclei are dark, and leaves out gene-confirmed intercellular RNA when no stain is given. With nuclear priors, it separates touching cells along density and expression boundaries, estimates each cell's reach from its radial density falloff, and tests unseeded regions via spatial-square cross-validation.

Known limits:
- Without nuclei, leaving out intercellular ambient RNA raises precision, assigned-molecule ARI, and brain/MERSCOPE F1, while trading a few points of outer-skirt recall where reference polygons include sparse peripheral transcripts (and lowering pooled ARI metrics that lump all unassigned transcripts into one cluster).
- On ultra-small monolayer fields with fewer than ~20 nuclei, spatial-square cross-validation can abstain rather than risk false calls; supply larger fields or denser tissue.
- On Visium HD data, pass 2 µm bins rather than coarse 8 µm bins so sub-cell spatial structure stays intact.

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
