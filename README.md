# SEPTUM

**SEPTUM** assigns single-molecule spatial transcripts to cells in 2D and 3D with zero tuning knobs. It works across Xenium, CosMx, MERFISH and MERSCOPE, Stereo-seq, 2 µm binned Visium HD, and Panbiota `.pbx` spatial files, either with nuclear stains or completely stain-free, in memory or streamed directly from disk.

![SEPTUM benchmark overview](figures/septum_overview.png)

## Why SEPTUM

- **Strong accuracy across platforms without parameter tuning:** Across 16 unseen human and mouse tissues, prior-guided SEPTUM matches fixed-radius expansion on cytoplasm F1 (0.70 versus 0.70–0.71 for 3–5 µm Voronoi) while beating it on cell-boundary membrane F1 (0.76 versus 0.63–0.64). It outperforms ProSeg on both cytoplasm (0.70 versus 0.51) and membranes (0.76 versus 0.36), beats Baysor on cytoplasm with nuclei (0.70 versus 0.34) while tying it on membranes (0.76 versus 0.76), and beats stain-free Baysor on membranes (0.73 versus 0.65).
- **Nuclear-gene stain-free segmentation:** On rich ~5,000-gene Prime and CosMx panels where nuclei hold less RNA than cytoplasm, SEPTUM learns nuclear-enriched genes and climbs the nuclear-gene map instead of cutting through dark nuclei—lifting stain-free cell F1 on held-out FFPE human lymph node (0.415) and CosMx lung (0.451 on CosMx lung 6) as well as MERSCOPE (0.662 mean).
- **Bounded-memory streaming on whole-organ atlases:** `segment_stream` executes the exact same unified model directly from memory-mapped columns on Linux and macOS, segmenting a full 53.3-million-transcript human prostate section (XY and XYZ, auto-selected 2D) in 82–107 s using 331–413 MiB peak RAM (13×–26× less memory and 1.2×–1.3× faster than in-memory `segment`) with identical cell labels, posteriors, and Merkle provenance hashes.
- **Fast on standard CPUs:** SEPTUM runs in native C++20 using standard threads (no OpenMP library required on Linux or macOS). On matched 16-thread CPU runs, the solver finishes 26× faster than Baysor and 47× faster than ProSeg, and an exact Wang-2007 Newton mixture fit accelerates whole-slide prior-guided runs.
- **Clean negative controls and `.pbx` safety:** On uniform noise and depth gradients (up to 1.6 million 2D and 400,000 3D transcripts in memory, and up to 500,000 2D and 40,000 3D transcripts streamed), SEPTUM returns zero false cells, suppresses adjacent-noise false calls beside tissue (269 vs. 47,416 on blind colon cancer), preserves input row-order invariance, and enforces streaming deflate and wire-layout bounds when reading `.pbx` files with no SciPy dependency.

## Summary of Latest Results

| Benchmark | Mode | Cell F1 | Notes |
|---|---|---:|---|
| MERSCOPE (6 regions, 24.3M tx, prior) | Prior-guided | 0.9013 | Strict free-cytoplasm F1 |
| MERSCOPE (6 regions, 24.3M tx, stain-free) | Stain-free | 0.6615 | +0.9 pp via nuclear-gene map |
| FFPE Human Lymph Node (55 Prime tiles, prior) | Prior-guided | 0.7228 | 5,000-gene panel |
| FFPE Human Lymph Node (55 Prime tiles, stain-free) | Stain-free | 0.4148 | +4.7 pp via nuclear-gene map |
| Blind FFPE Human Colon (48 mm², all nuclei) | Prior-guided | 0.637 | Beats 5 µm circle (0.629); 269 vs. 47,416 noise cells |
| Blind FFPE Human Colon (48 mm², one type unstained) | Partial nuclei | 0.515 | Beats 5 µm circle (0.493) |
| Re-binned Visium HD 2 µm (127 datasets) | Prior-guided | 0.613 | Counted 2 µm bins |
| Re-binned Stereo-seq 0.5 µm (127 datasets) | Prior-guided | 0.615 | Counted 0.5 µm bins, 1 µm blur |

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

# Bounded-memory disk streaming (identical labels, posteriors, and provenance)
res_stream = septum.segment_stream(
    septum.Column("x.bin", "float64"),
    septum.Column("y.bin", "float64"),
    septum.Column("g.bin", "int32"),
    prior_cell_id=septum.Column("prior.bin", "int64"),
    output="out_stream",
    scratch="scratch_stream",
    n_threads=8,
)
```

### Command Line

```bash
septum transcripts.parquet -o out_dir -t 8 --polygons
septum sample.pbx -o out_dir -t 8 --stream
```

## How It Works and Known Limits

SEPTUM splits transcripts into two independent gene halves, finds the spatial scale where the two halves agree best over local background, and learns nuclear-enriched genes to locate cell centers even when nuclei are darker than cytoplasm. It then separates touching cells along density and expression boundaries, estimates each cell's reach from the density falloff around its nucleus, and tests unseeded regions for missing or unstained cells only where local RNA itself shows cell structure.

Known limits:
- Without nuclei, the nuclear-gene map helps on ~5,000-gene Prime and CosMx panels, is roughly neutral on ~400-gene panels (33 of 48 colon squares slightly lower in the median while mean rose from 0.349 to 0.354), and lowers stain-free F1 slightly on sparse cultured U-2 OS monolayers (0.664 vs. 0.676).
- Without nuclei, dense tumour tissue can outline gland-sized blobs instead of individual cells (6 of 48 colon squares), and noise beside such tissue can still be cut into cells in rare squares; supply nuclei there.
- Requiring local RNA evidence before calling unseeded cells removes nearly all false cells in adjacent noise, at a small recall cost in very thin tissue with many missing nuclei (half nuclei at one-third depth: 0.424 vs. 0.434).
- On Visium HD data, pass 2 µm bins rather than coarse 8 µm bins so sub-cell spatial structure stays intact.

## Documentation and Citation

- Method derivation and algorithm details: [METHOD.md](METHOD.md)
- Release history and detailed per-version benchmarks: [CHANGELOG.md](CHANGELOG.md)
- Formal numerical and safety contracts: [CLAIM.md](CLAIM.md)
- Empirical constant audit: [C3_CONSTANT_AUDIT.md](C3_CONSTANT_AUDIT.md)
- License: Apache-2.0 ([LICENSE](LICENSE)) · Citation: [CITATION.cff](CITATION.cff)

## Citation

```bibtex
@software{tarashansky2026septum,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {SEPTUM: Zero-tuning spatial transcript-to-cell segmentation},
  year    = {2026},
  url     = {https://github.com/openevidence/septum},
  note    = {Corresponding author: OpenEvidence}
}
```
