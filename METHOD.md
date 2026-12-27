# SEPTUM 0.20.0 — Mathematical Method & Architecture

**SEPTUM** assigns 2D or 3D subcellular spatial transcriptomics molecules (Xenium, CosMx, MERFISH/MERSCOPE, Stereo-seq, Visium HD) to cells with **zero tuning knobs**, running identically in both **stain-free** mode (from transcript coordinates and gene identities alone) and **prior-guided** mode (when nuclear or membrane masks are provided).

Version 0.15.0 replaces the legacy multi-stage iterative solver with a unified, deterministic, tile-streamed C++20 spatial-field architecture (`src/septum/_core.cpp`, `src/septum/solver.py`, pure-NumPy executable twin `src/septum/reference.py`) alongside the preserved zero-tuning image-registration module (`locate_stain` / `relabel_stain` in `src/septum/stainmap.py` and `src/septum/_stain.cpp`).

---

## 1. Exact Coordinate Framing & Occupied-Area Scale Estimation

Given $N$ finite transcripts $(x_i, y_i)$ with non-negative gene IDs $g_i$, optional axial coordinates $z_i$, optional nuclear labels $p_i$, and optional positive weights $w_i$ (e.g. Visium HD UMI counts):

1. **Float64 pre-scaling & canonical orientation:** Coordinates are shifted to the median and divided by their finite span in `float64` before any `float32` grid deposition, preventing overflow or underflow across arbitrary physical units ($10^{-40}$ to $10^{+37}$). Axes are oriented canonically (long axis horizontal, asymmetric tail positive) so all flips and $90^\circ$ quarter-turns yield bit-identical assignments.
2. **Convergent occupied-area spacing ($\Delta_0$):** Rather than dividing total bounding-box area by $N$ (which inflates on sparse halos or stray coordinates), SEPTUM iteratively hashes molecules onto a 2D cell grid, counts occupied cells, discards isolated single-molecule outliers outside occupied 2D neighborhoods, and converges to the local nearest-neighbor spacing $\Delta_0 = \sqrt{A_{\text{occ}} / N_{\text{occ}}}$.
3. **3D depth framing:** When $z_i$ varies, empty gaps along $z$ are closed via the same 1D morphological closing used on $x$ and $y$, and axial layers are streamed across an active `O(mz)` ring buffer with no fixed layer cap (`MAX_LAYERS` retired in `0.17.0`), scaling cleanly to deep 3D volumes (`400–600+` layers) while preventing memory blowups from stray axial outliers.
4. **Fixed-point 64-bit tile deposition:** Every Gaussian smoothing pass deposits molecules tile-by-tile onto exact 64-bit integer pixel accumulators (`int64_t`) using bilinear sub-pixel weights ($64 \times 64$ fixed-point sub-grid, multiplied by quantized `w_i` when `weights` is supplied), with fixed axial-vertical-horizontal summation order and `-ffp-contract=off` (`/fp:strict`). Results are bit-identical across molecule order, gene relabeling, thread counts, and SIMD widths.

---

## 2. Split-Gene Contour-Vote Field & Exact Max-Flow Tissue Detection

To separate genuine cellular structure from spatially smooth tissue gradients, background ramps, or optical redetection duplicates without any gene-panel or cell-size parameters:

1. **Two halves that both see every kind of cell:** Genes are dealt from the most to the least frequent, each to the half in which fewer of its neighbors are (the molecules in the same occupied squares of about sixteen), so genes found together are parted and no kind of cell is seen by one half alone; without structure this is simply the lighter half. The deal learned on one side of the field is used on the other, so it knows nothing about the noise it is used on, and gene labels never matter. A duplicate carries the gene of its original and stays in its half. A gene that makes up most of its own surroundings (one gene marking one kind of cell, or a single gene) has no partner: its molecules are shared out by place on the squares of a chequerboard, and a molecule whose nearest neighbor has the same gene goes with that neighbor, so a duplicate still stays with its original. The two halves give two smoothed density fields $f_A(\mathbf{x}; s)$ and $f_B(\mathbf{x}; s)$ at smoothing width $s$.
2. **Contour-perpendicular local-extremum votes:** At each coarse grid site $\mathbf{x}$ with total smoothed density $f = f_A + f_B$, let $\hat{\mathbf{g}}$ be the local gradient direction of $f$ and $\hat{\mathbf{t}} \perp \hat{\mathbf{g}}$ the tangent (contour) direction. Along $\mathbf{x} \pm r \hat{\mathbf{t}}$, each half $h \in \{A, B\}$ casts a discrete vote $v_h \in \{-1, 0, +1\}$ for whether $f_h(\mathbf{x})$ is a strict local maximum ($+1$), strict local minimum ($-1$), or monotone ($0$).
   - Under any smooth non-cellular spatial field or optical redetection of the same transcript, independent Poisson fluctuations across the two gene halves agree ($v_A v_B = +1$, counted in `up`/`dn`) or disagree ($v_A v_B = -1$, counted in `no`) with equal probability $1/2$ (fair-coin null).
   - Genuine cells produce correlated co-localized peaks ($v_A = v_B = +1$) and intercellular valleys ($v_A = v_B = -1$) in both gene halves simultaneously, pushing the agreement rate $r > 1/2$.
3. **Exact inclusion-minimal s–t max-flow (self-avoiding-walk perimeter prior):** For candidate agreement rates $r \in \{0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.95\}$, each vote site receives log-likelihood evidence $\log(2r) / \text{SHARED}$ for agreement and $\log(2(1-r)) / \text{SHARED}$ for disagreement (where $\text{SHARED} = 4/3$ accounts for neighboring-vote variance inflation in noise), penalized by boundary perimeter cost $\log \mu$ per exposed grid edge, where $\mu = 2.63815853$ is the 2D square-lattice self-avoiding-walk connective constant. An exact push-relabel maximum-flow solver finds the unique smallest-area tissue mask $T^*$ minimizing total negative evidence plus perimeter penalty; components survive only when balanced peak-and-valley evidence $\text{gain} > 2 \log M$ (union bound over $M$ total vote sites).

---

## 3. Multi-Scale Octave Scan & Standing-Apart Cellular Scale Selection

SEPTUM scans smoothing widths geometrically in quarter-octave steps $s_k = \Delta_0 \cdot 2^{k/4}$ until a single smoothing disc covers $1/16$ of total molecule weight (or exceeds the narrow dimension of the tissue):

- **Peak scale selection:** Within each width, the max-flow log-evidence $E(s)$ is computed; the optimal cellular scale $s^*$ is refined by three-point parabolic interpolation around the peak of $E(s)$ (with an explicit zero-curvature guard for flat plateaus).
- **Cellular-scale validation:** Cells show evidence within the first octave above molecular spacing ($s \le 2.01 \Delta_0$, discs of up to fifty molecules). Cells that hold thousands of molecules or are very large are smooth at that scale; there, the hills of the density at $s^*$ must stand apart: more than half of the highest passes between neighboring hills lie below half of the lower of their two peaks, and the field cut at half height falls into as many pieces as sixteen equal ones. A landscape that rises and falls alike around a mean level cannot do this: density is never negative, so no peak is higher than twice the mean, and the field hangs together at that level. Tissues smoothed over 10–60 µm fail both criteria.
- **What no rule can tell apart:** islands of structureless molecules with emptiness between them, boards of dense and thin squares, and waves, all of the size of cells, are called cells.
- **Automatic 3D activation:** When axial coordinates $z_i$ are present, SEPTUM evaluates axial contour-vote evidence (de-biased by the global $z$-profile) at $s^*$ and activates 3D segmentation automatically when cells stack vertically across multiple focal planes.

---

## 4. Mode-Climbing Cell Assignment & Monotone Calibrated Posterior

Inside the accepted tissue mask $T^*$:

1. **Watershed hill climbing:** Every molecule climbs steepest ascent on the smoothed field $f(\mathbf{x}; s^*)$ (8-connected in 2D, plus $\pm 1$ axial step in 3D) to its local density peak.
2. **Stain-free mode (`prior_cell_id=None`):** Each distinct peak defines a cell. Posterior confidence is estimated non-parametrically via split-half hill-agreement isotonically decreasing with dimensionless distance from the peak (in exact integer pixel units `8 / FINE`, ensuring bit-exact scale invariance).
3. **Prior-guided mode (`prior_cell_id` provided):** Nuclear masks outside $T^*$ are discarded before nearest-nucleus Voronoi lookup so dead/background nuclei cannot shadow live tissue. Each live nucleus is mapped to its dominant density hill; cytoplasmic molecules inside $T^*$ join their nearest live nucleus when they climb the same density hill or fall within the empirical reach where split-hill nuclear agreement remains above chance. Assigned nuclear transcripts receive posterior `1.0`, strictly bounding cytoplasmic posteriors from above (`min(post_nuclear) == 1.0 >= max(post_cytoplasmic)`).

---

## 5. Stain-to-Transcript Registration (`locate_stain` / `relabel_stain`)

The zero-tuning morphological stain registration module (`src/septum/stainmap.py`, `src/septum/_stain.cpp`) is preserved intact from v0.13.0 and shares the same call-scoped joinable C++20 thread pool (`src/septum/team.hpp`) and thread-safe single-thread BLAS guard (`src/septum/_blas_guard.py`) with zero OpenMP runtime dependency.

### Spatial-Extension Dual Witness (1D Axis-Aligned Moat Stripes, `0.18.0`)
Splitting transcripts by gene identity (`deal` + `by_place`) guarantees independence against single-gene bursts and same-gene optical duplicates, but cross-gene sub-resolution optical bursts (such as random-label `0.1–0.4 µm` triplets) can still land in both gene halves at the same sub-pixel site. To certify that candidate cells at smoothing width `s` have genuine spatial extent rather than point coincidence, `_spatial_ok` partitions each spatial axis at the coarse pixel pitch `a = s / COARSE` (`s / 2`, zero new constants) into disjoint width-`a` stripes separated by an empty width-`a` moat (`50%` active molecules per phase; strict Euclidean separation `>= s / 2` between opposite halves). Any sub-resolution burst of diameter `< s / 2` cannot bridge the moat, rendering the two spatial halves statistically independent (`0` false cells), while the `2s` lattice period is attenuated by `exp(-pi^2 / 2) = 0.0072` under the `sigma = s` Gaussian kernel so real biological cells clear the exact Bonferroni union bound `log(P)` (`P = 4` axis-phases in 2D, `P = 6` in 3D). Evaluated lazily from the highest-evidence candidate scale downward — plus lazy validation of first-octave (`w <= 2.01 * first`) `body` scales whenever the winning peak sits above `2.01 * first` so sub-micron bursts on smooth blurred tissue cannot bypass `_apart()` — clean tissues pass on phase 0 in at most two coarse checks.

**Physical boundaries of the 1D moat-stripe spatial-extension witness (`0.18.0`):** On real tissues, 50%, 33% (3x), and 20% (5x) transcript thinning remain bit-exact against `0.17.0`, while extreme 10%–5% (10x–20x) thinning on sparse ROIs can reach the shot-noise floor earlier under 50%-active moat stripes. Sub-resolution bursts up to `0.5–1.5 µm` radius return `0` false calls, whereas cell-sized clusters (`2–5 µm` diameter) naturally span the `s / 2` moat.

### Valley-margin scale compensation (`0.19.0`, zero new constants)

Because raw total scale evidence `E(w)` sums across `O(A / w^2)` coarse voting sites, separated cells containing bright sub-cellular RNA foci can peak in raw `E(w)` at a fine intra-cellular width `w_Emax` even though whole-cell inter-cellular valleys become deeper at coarser widths. Starting from `w_Emax = argmax E(w)`, SEPTUM weights each standing-apart scale (`2 * low > pairs` and `pieces >= POPULATION`, passing the 1D moat-stripe witness) by `J(w) = E(w) * (w / w_Emax)^m(w)`, where `m(w) = max(0, 2 * low(w) / pairs(w) - 1) in [0, 1]` is the dimensionless excess deep-valley margin. On tightly packed continuous tissues (`2 * low <= pairs` at `w_Emax`) and smooth nulls, the loop exits after a single coarse `passes()` check and reduces identically to `E(w)` with zero new constants.


### Bit-Exact Rolling-Frontier & Sparse Axial Acceleration (`0.20.0`)
Version `0.20.0` adds zero new statistical constants and preserves 100% bit-exact outputs across all 2D and 3D regimes while accelerating volumetric execution and cutting peak memory on both 2D and 3D datasets:
- **Rolling-frontier `passage.hpp`:** Contracts active upward `z`-ascents plane by plane across bounded depth bands when `L` exceeds the derived working-set crossover (`rolling_depth`), keeping short/2D stacks on the original dense planar extractor with zero overhead.
- **Sparse axial `Columns` sampler (`frontier_3d.hpp`, `volume_cut.hpp`):** Convolves only occupied raw axial sites in exact original tap order (`center`, then `z - j` and `z + j` for `j = 1..mz`) while partitioning narrow volumes across complete axial vote bands.
- **Shared-`ZIndex` axial `depth_votes_stream` (`frontier_3d.hpp`):** Parallelizes narrow 3D stacks across `z`-slabs with per-column reduction before `2 * min(up, dn)`.
- **Last-use NumPy array lifetimes (`solver.py`):** Releases intermediate normalized coordinate and index buffers immediately after last use and writes output arrays directly when no outlier trim occurs.

### Two-Phase Stain-Free Nuclear-Gene Weighting & Zero-Constant Guided Rescues (`0.21.0`)
Version `0.21.0` adds zero new empirical cliff constants (`9` open cliffs unchanged) and introduces four unified, bit-exact (`CPU == reference.py`) mathematical refinements:
- **Two-phase nuclear-gene enrichment (`two_phases.hpp`, `solver.py`):** After initial stain-free hill discovery, an `O(mz)` z-brick streaming EM loop separates inner-versus-outer transcript distributions per gene across hills (converging at `TIGHT = 1e-3`, exact fixed-point accumulation for bit-identical multi-threading and `CPU == reference.py` parity) and reweights the field by learned nuclear-gene enrichment, lifting stain-free whole-cell recovery across large-cell and neuropil-rich tissues.
- **Linear contrast-times-evidence scale selection & multi-width `_apart()` (`solver.py`):** Walks stain-free smoothing width uphill from the evidence peak by `E(w) * C(w)` (retaining `L5b` valley-margin compensation for guided borders) and verifies standing-apart separation across widths between the evidence peak and the chosen scale so very deep hollow cells recover cleanly while all smooth/blurred nulls remain at `0`.
- **Zero-SciPy pooled patch-vote rescue (`P2_patch_logK`, `field_accel.hpp::label_2d`):** Evaluates unconfirmed 2D (`L == 1`) nuclear-bearing `BLOCK = 2` (2x2-pooled, 4 sites per block) connected components identically across dense and sparse `volume_sample` paths directly by their split-gene votes at the confirmed tissue rate `r*` without paying the outline perimeter penalty, admitting a component only when `gain > 2 log(max(K, 2))` (Bonferroni union bound over `K` tested components; `0` fake nuclei rescued on `40 µm` and `0 µm` touching noise boxes).
- **Nuclear-surface bridge reach (`B2_bridge_rms`, `field_accel.hpp::nuclear_bridge_half`):** Inside accepted tissue `T*`, floors guided cytoplasmic reach at the free inter-nuclear midpoint `0.5 * median(max(0, d_nn - r_rms_i - r_rms_j))` in 2D and scaled 3D, preventing sub-cellular density hills from truncating packed large cells while preserving `0` false calls on every null.
