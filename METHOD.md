# SEPTUM 0.28.0 — Mathematical Method & Architecture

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
2. **Stain-free mode (`prior_cell_id=None`):** Each distinct peak defines a cell. Posterior confidence is estimated non-parametrically via split-half hill-agreement isotonically decreasing with dimensionless distance from the peak (in exact integer pixel units `8 / FINE`, ensuring bit-exact scale invariance). Since `0.27.0` RNA that the genes show to lie between the cells is left out, and the confidence is multiplied by the chance that a molecule is its cell's own (see "RNA between the cells, without a stain").
3. **Prior-guided mode (`prior_cell_id` provided):** Nuclear masks outside $T^*$ are discarded before nearest-nucleus Voronoi lookup so dead/background nuclei cannot shadow live tissue. Each live nucleus is mapped to its dominant density hill; cytoplasmic molecules inside $T^*$ join their nearest live nucleus when they climb the same density hill or fall within the empirical reach where split-hill nuclear agreement remains above chance. Assigned nuclear transcripts receive posterior `1.0`, strictly bounding cytoplasmic posteriors from above (`min(post_nuclear) == 1.0 >= max(post_cytoplasmic)`).

---

## 5. Stain-to-Transcript Registration (`locate_stain` / `relabel_stain`)

The zero-tuning morphological stain registration module (`src/septum/stainmap.py`, `src/septum/_stain.cpp`; updated in 0.24.0 with a coarse upper-quantile nuclear-radius registration pass over unheard transcripts when `radius_hi > 1.5 * radius`) shares the same call-scoped joinable C++20 thread pool (`src/septum/team.hpp`) and thread-safe single-thread BLAS guard (`src/septum/_blas_guard.py`) with zero OpenMP runtime dependency.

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
- **Two-phase nuclear-gene enrichment (`two_phases.hpp`, `solver.py`):** After initial stain-free hill discovery, an `O(mz)` z-brick streaming EM loop separates inner-versus-outer transcript distributions per gene across hills (converging at `TIGHT = 1e-3`, exact fixed-point accumulation for bit-identical multi-threading and `CPU == reference.py` parity) and reweights the field by learned nuclear-gene enrichment, lifting stain-free whole-cell recovery across large-cell and neuropil-rich tissues. Each gene half learns from the other, so nothing keeps the weights from turning back at every round: with thousands of genes and few molecules they swung between two states until the limit of 1,000 rounds. Since `0.28.0` they go half the way where they turn back. Of 624 runs on development sets 21 met the limit before and one does now, where the genes tell nothing and no weight is used in the end; half of the runs settle within 17 rounds, all others within 123.
- **Linear contrast-times-evidence scale selection & multi-width `_apart()` (`solver.py`):** Walks stain-free smoothing width uphill from the evidence peak by `E(w) * C(w)` (retaining `L5b` valley-margin compensation for guided borders) and verifies standing-apart separation across widths between the evidence peak and the chosen scale so very deep hollow cells recover cleanly while all smooth/blurred nulls remain at `0`.
- **Pooled patch-vote rescue.** Removed in `0.27.0`, see "Do the given nuclei and the RNA belong together?"
- **Nuclear-surface bridge reach (`B2_bridge_rms`, `field_accel.hpp::nuclear_bridge_half`):** Inside accepted tissue `T*`, floors guided cytoplasmic reach at the free inter-nuclear midpoint `0.5 * median(max(0, d_nn - r_rms_i - r_rms_j))` in 2D and scaled 3D, preventing sub-cellular density hills from truncating packed large cells while preserving `0` false calls on every null.

### Without a stain, molecules climb the map of the nuclei (`0.26.0`)
In many tissues (ovary, prostate, lung) a nucleus holds less RNA than the cytoplasm around it. The densest spots then lie where cells meet, and hills of the density cut through the nuclei. The genes of nuclei, which the two phases of `0.21.0` learn from the tissue itself, show where the nuclei are whether they are dark or bright. So once these genes are known, molecules climb this map instead of the density:

`height = full * (t + sqrt(t^2 + 1))`, with `full = b / (b + usual)` and `t = 3 + sure * mean score / spread`

- `b` is the smoothed density, `usual` the density of the area that holds RNA (molecules over the area they cover).
- The mean score of the molecules at a place is drawn to nothing where few molecules lie: by as many as it takes for the noise of their mean to equal `spread`, how far places truly differ in it.
- **Which phase is the nucleus?** Nuclei are round and lie apart; what is around them hangs together. So the outline of the nuclear phase bulges more often than it caves in. Both kinds of corners are counted where the map crosses its surroundings (`corners`), wherever at least one molecule lies in the window. This replaces the votes on tops and passes, which took the cytoplasm for the nucleus in the ileum.
- `sure` is the chance that the outline bulges for more than chance, `erf(z / sqrt(2))` for the difference of both counts in standard errors. Without genes of nuclei, or without an outline that tells, `t` is constant and the molecules climb the density as before.

The numbers 3 and 4 (the surroundings are four widths wide) are not tuned to any data set. Over 132 development sets, half or twice the 4 moves the mean F1 by 0.001, half the 3 by nothing, and twice the 3 lowers it by 0.005. All sums are exact, and the compiled kernels equal `reference.py` bit for bit.

### Nuclear-Width Rim-Height Guided Segmentation & Bounded-RAM Acceleration (`0.22.0`)
Version `0.22.0` leaves stain-free segmentation 100% bit-exact while replacing stain-free border inheritance in prior-guided mode with four unified geometric operations (`CPU == reference.py` bit-exact across 2D and 3D):
- **Pairwise nuclear-hill width (`_nuclear_width`, `solver.py`):** Climbs the quarter-octave ladder via `_walk()` to the smoothing width `w` maximizing pairwise F1 agreement between supplied nuclear labels and steepest-ascent density hills, decoupling guided border resolution from transcript depth and gene panel composition.
- **Molecule-weighted rim-height own-density share (`K.climb_rims`, `_own_share`):** During the single tiled hill climb, records the smoothed density under every molecule and the molecule-weighted mean density along every inter-hill boundary face (`CPU == reference.py` bit-exact across multi-tile seams), computing each molecule's hill-excess fraction `max(1 - rim / level, 0)` quantized in steps of `2^-20` (`1048576.0`) for order-invariant summation (and `0.0` whenever `level <= 0.0`).
- **Second-nearest missing-nucleus correction & minimax reach (`K.next_nearest`, `_reach`):** Estimates missing-nucleus abundance `missing = sum(held[alive & ~given]^2) / sum(held[given]^2)` and discounts molecules that climb their second-nearest nucleus's hill (`fooled`), then selects the distance bin maximizing `min(F(k / DOUBT), F(k * DOUBT))` (`DOUBT = 4.0`, openly tracked as open empirical constant #5 (core) / #10 (total) in `C3_CONSTANT_AUDIT.md`) floored by `B2_bridge_rms` inside `T*`.
- **Bounded 3D climb scratch, `malloc_trim(0)`, & explicit 3D-to-2D warning (`field_accel.hpp`, `solver.py`):** Reuses the tile count buffer directly as `ClimbChart::memo`, caps concurrent 3D (`L > 1`) climb workers to 64 MiB active scratch, releases freed glibc arenas at phase boundaries (`#ifdef __GLIBC__ malloc_trim(0)`), and emits a `UserWarning` when 3D `z` coordinates fall back to 2D.

### Unseeded-Cell Recovery & Zero-SciPy Spatial-Disk Nuclear Vouching (`0.23.0`)
Version `0.23.0` keeps stain-free segmentation 100% bit-exact, adds zero new Python AST numeric literals (`10` open empirical constants unchanged: 5 core solver including `DOUBT = 4.0` plus 5 stain-registration constants), and introduces three unified C++20-accelerated guided mechanisms (`CPU == reference.py` bit-exact across 2D and 3D, zero SciPy imports):
- **Recovery of cells without a given nucleus.** Replaced in `0.25.0`, see below.
- **Nuclei that vouch for tissue.** Replaced in `0.27.0`, see "Do the given nuclei and the RNA belong together?"
- **Continuous minimax reach interpolation (`solver.py::_reach`, `reference.py::nearest`):** Linearly interpolates the minimax `min(F(k / DOUBT), F(k * DOUBT))` reach across adjacent `s/8` bins and matches `reference.nearest` squared-distance precision bit-for-bit to `field_accel.hpp`.

### Multi-Compartment Local-Ground Decomposition, Dual-Agreement Guided Reach & Posterior Calibration (`0.24.0`)
Version `0.24.0` preserves all `0.23.0` contracts (`CPU == reference.py` bit-exact across 2D and 3D, zero SciPy imports, `0` false calls across all 5 null classes and 16 extended adversarial null families), adds three Python AST literals in `solver.py` (`1e-300` zero-division guard and `(0.1, 0.9)` inter-decile heterogeneity quantiles verified `HARMLESS_FLAT`), one Python AST literal in `stainmap.py` (`1.5` pyramid step verified `HARMLESS_FLAT`), and two in `reference.py` (`0.25, 7`), and transparently tracks two new non-flat reach/posterior design choices (`1 * log(n)` density-fall certainty and `1/2` midway interpolation -> `12` open empirical constants total in `C3_CONSTANT_AUDIT.md`):
- **Multi-compartment local-ground decomposition (`ground.hpp`, `volume_cut.hpp`, `vote_packets.hpp`, `_core.cpp`, `reference.py`; the first split `solver.py::_kinds` was removed in `0.25.0`, see below):** Estimates local tile background density (`Ground`, 32x32 tiles smoothed over 8-tile neighborhoods) and iteratively peels distinct cell-size or transcript-rate populations when inter-decile log-density/size spread `(0.1, 0.9)` indicates heterogeneity, preventing large or dimmer cell populations from being erased alongside dense small cells.
- **Dual-agreement guided reach & posterior calibration (`solver.py::_places`, `_falling`, `_claimed`, `_around`; `_faded` and the fixed midway were replaced in `0.25.0`, see below):** The reach is doubtful within a factor of four (`DOUBT = 4.0`). It is cut to the longest of three distances, if that is shorter: the best reach by what rises above the rims of a cell's own hill (`least`); the best reach if everything were the cell's that does not rise above the rims of other hills (`most`); and the distance from which on molecules around the nuclei get no sparser (`_places` dyadic distance-volume pyramid and `_faded` Poisson likelihood-ratio test with certainty factor `1 * log(n)`, open empirical constant #11). New cells without a nucleus are still decided under the whole doubt. In **prior-guided** mode, the chance told is midway (`1/2`, open empirical constant #12) between those two readings of the hills, or what stands above the density at the reach if that is more, less the claim of the next nucleus (`_claimed(p, q) = p (1 - q) / (1 - p q)`), guaranteeing strictly positive posteriors on every prior-guided assigned molecule without clipping. In **stain-free** mode, posteriors average split-half hill agreement with hill own-share (`0.5 * (chance + own_share)`) with a `1e-6` numerical floor (`solver.py` line 1962) on the rare outermost valley pixels (`138 / 10.61M` Open-6, `2,187` across `144` U-2 OS fields) where both vanish.
- **Structural robustness & weighted row-aggregation invariance (`passage.hpp`, `_core.cpp`, `stainmap.py`, `solver.py`, `reference.py`):** Replaces quadratic effective count with Shannon effective count `exp(H)` plus occupied-support checking for heavy-tailed transcript depth; cross-fits genes absent from one x-half along the orthogonal y-median inside `deal()` for spatial-domain marker genes; uses positive-spread axial median in `_depth()` (`solver.py:617`) and lowers `_layers()` guided minimum layer floor from `2 * RING + 1` (7) to 2 (`lo = 2 if f.nuc is not None else 2 * RING + 1`, `solver.py:609`) for mixed monolayer+3D and thin 2–6 plane guided 3D stacks; adds a coarse upper-quantile nuclear-radius registration pass (`radius_hi > 1.5 * radius`) over unheard transcripts in `stainmap.locate_stain` so displaced large-nuclei subpopulations are registered instead of returning `"sound"`; weights `_homes`, `_lean`, and off-home Voronoi seeds by molecule mass; and aggregates duplicate weighted `(x, y, [z], gene, [prior])` rows with signed-zero canonicalization (`+ 0.0`) and overflow/underflow-safe prescaling (`w_lim = float64_max / n`) paired with scale-invariant `_quant_weights()`.

### Cells Whose Nuclei Are Not Given (`0.25.0`)
A stain misses nuclei: some at random, and sometimes those of a whole cell type. `0.23.0` learned from the given cells which hills of density hold a nucleus (`nuclear_tops`, `missed_fit`). Marker genes of a type that was never stained then counted as evidence against a nucleus, because given cells show them only at their rims, and most of its cells were lost. `0.25.0` removes both kernels. `solver.py::_unstained` asks of every hill without a given nucleus whether it is a cell, a piece of one, or background (`K.near_mean` and `K.hill_genes` equal `reference.py` bit for bit; no SciPy):
- **Only what no other nucleus explains counts (`_unexplained`).** The law of distance of the given cells tells how likely a molecule is of the nearest nucleus of another hill. Each molecule counts as far as that is in doubt, for the mass of its hill and for its genes. So a dense spot inside a given cell is not a cell of its own.
- **Genes speak within given cells (`_by_genes`, `_witnesses`).** Every given cell is compared with itself without its nucleus, so differences between kinds of cells do not matter. Two things are learned: the log odds of every gene, without the cell that is judged; and how many molecules of one cell are as good as independent witnesses, because every cell has a composition of its own and its thousandth molecule says little that is new. Genes that given cells do not show say nothing: a hill made of them is judged by its mass alone.
- **Cells are like the given cells around them (`K.near_mean`).** What is left of each hill's mass, and its height, are divided by the mean of the `16` nearest given cells (`POPULATION`), so that uneven depth does not matter. A cell takes each rank among the given ones alike. Pieces of cells take low ranks: a mixture of laws that fall evenly over the ranks, and none stands above all given cells. Background has the genes of whole cells, but it is both light and low.
- **The likeliest mixture, found exactly (`_mixed`).** All laws that raise the likelihood most among their neighbours join the mixture at once, Newton's method without negative parts finds the shares, and it ends when no law can add anything in 64 bits. This is done without background, with one law for it, with two, and so on, as long as one more pays for itself; the answers are averaged by their evidence (Schwarz).
- **Two passes** (three since `0.28.0`, see "Where nuclei are missing"). A wide hill hides a missing cell behind a given one. A narrow hill breaks a cell up, but the mixture sees that. So the cells without a given nucleus are first counted on hills as narrow as half a nuclear radius. That count gives the share of all nuclei that is known, the share sets the width of the hills (`_nuclear_width`), and the second pass reads them.
- **Decision (`_additional`).** As many new cells are called as make the F1 to expect over all cells greatest. A new cell takes its hill from the nearest given ones, and what they would have been right about counts against it. Since `0.28.0` it is the sum of two F1, one that counts molecules and one that counts cells. In molecules alone, what lies within the reach of a given nucleus is called anyway, so a given cell could be split for nothing; in cells alone, a cell with three molecules would count as much as one with three hundred. Neither count is known to matter more, so both have the same weight. On three fields of a lung carcinoma (CosMx), where the genes hardly tell a nucleus from its surroundings, this leaves out 650 of 4,616 new cells, and F1 rises from 0.766 to 0.775.
- **Rounding.** With nuclei given, the pixels stay on the ladder of widths and only the smoothing follows the exact width. Otherwise a width that differs by a trifle would redraw the borders of all hills. The number of witnesses is searched continuously, not in steps.

### Do the given nuclei and the RNA belong together? (`0.27.0`)
Where data are thin or blurred, the RNA by itself shows no cells. The given nuclei then have to vouch for the tissue, but only if they have anything to do with the RNA: a stain may be shifted, and nuclei may lie on noise. `solver.py::_belong` answers this with one test, in place of the votes of `0.23.0` and the patch rescue of `0.21.0`:

- **Genes are the only witness.** In a nucleus other genes prevail than around it. How dense the RNA is does not count: nuclei drawn where noise happens to be dense would pass.
- **Learned here, tried there (`_foretold`).** The field is a board of squares. Every square is compared with itself only, so tissue density and cell types do not matter. It is tried with what squares farther away teach, never with what the eight next to it do, because tissue reaches across a border. The halves are places, not genes, so molecules that were read twice under two names do not vouch for anything.
- **Nuclei are cut where squares end.** Then, for any tissue whatever, genes foretell nothing on the average of nuclei that lie anywhere. If nuclei counted whole, in the square of their middle, false ones would lean in one direction wherever the tissue is uneven.
- **What a gene teaches (`_lessons`).** Its log odds of lying in a nucleus, as far as they are known: `lead / (know + 1 / t)`. Here `lead` counts how many more of its molecules lie inside than their squares let expect, `know` is the variance of that, and `t` is how far genes truly differ. `t` comes from pairs of molecules of one gene in different places (do they agree more often than any two?), so chance does not add to it, even where most genes have one molecule.
- **Three boards.** A square of three nuclear radii holds a nucleus with its surroundings. Many small squares say more where data are deep, larger ones where they are thin or blurred. So boards of 3, 6 and 12 radii are tried, and the one with the most evidence decides.
- **Where they belong together (`_where_true`).** Every square gets a likelihood ratio: the lesson holds there as strongly as in the whole region, or not at all. The error is measured from the squares, each taken with those next to it. So neighbours that say the same, because one cell lies in both, count once. It is never less than if every molecule spoke for itself. The likeliest region is found by the same exact cut and at the same price per edge as tissue (`region_cut`). Squares without a nucleus say nothing, but they connect.
- **The price.** Every connected piece, taken in or left out, must be worth `log(3 n)` nats beyond its border: chance brings that on any of the three boards once in `n` fields, the number of molecules. The evidence of single pieces is as rare in noise as it should be, or rarer. In 15,000 fields of even, sloped, patchy or doubled noise, 6 nats came up in 0.1 % of the fields; three boards allow 0.7 %.
- **Nuclei are places.** Most of what lies in the middle of the nuclei of a piece must be their own. Labels that were carried apart with blurred molecules fail here.
- **What follows.** All given nuclei whose middle lies in that region are kept, and the others are not. No cell without a nucleus is called there, because the RNA shows none. (Since `0.28.0` crowds of molecules may show the tissue instead, see "Where nuclei are missing".)
- **In memory and from disk.** Both hand out their molecules a quarter of a million at a time to the same lines of `solver.py`, so there is one test and not two. All sums are of whole parts and do not depend on the order of the molecules.

On 132 development sets none of 1,320 false grids of nuclei passes, and 2 of 5,275 other false nuclei do (mirrored, moved or painted at random, at eight depths and blurs), both on one tissue and by less than one nat. Of the true nuclei, those of 131 sets pass at full and at a tenth of the depth, 128 at a thirtieth, and 105 at a hundredth. Where noise consists of patches as large as cells, each with its own genes and its own density, nuclei drawn on the densest spots do pass in some fields (131 of 912, before 110): there the genes tell where the nuclei lie.

If the RNA shows tissue in one part of a field only, the rest is a field of its own and the test is made there. The size of nuclei (`core`) is taken from those seen in two places or more, so nuclei of single molecules do not make it zero.

### How well is the width known without a stain? (measured for `0.27.0`)
Without nuclei the size of a cell has to come out of the RNA itself. The program knows no unit: if all coordinates are multiplied by 1000, the cells stay the same. This has a price, and we measured it on 146 sets of seven tissues at five depths. The numbers are F1 over all molecules when every molecule climbs a hill of the given width, as means over the tissues, in the sets where the program finds cells.

| Width | Full depth | A third | A tenth | A thirtieth | A hundredth | Mean |
|---|---:|---:|---:|---:|---:|---:|
| the program's own choice in `0.27.0` | 0.524 | 0.494 | 0.445 | 0.408 | 0.404 | 0.455 |
| the program's own choice in `0.28.0` | 0.523 | 0.501 | 0.463 | 0.437 | 0.430 | 0.471 |
| one constant for all sets, 2.1 um | 0.529 | 0.522 | 0.506 | 0.523 | 0.579 | 0.532 |
| 0.28 times the true distance between neighbouring cells | 0.538 | 0.527 | 0.516 | 0.538 | 0.596 | 0.543 |
| the best width of every set | 0.552 | 0.534 | 0.521 | 0.548 | 0.601 | 0.551 |

- **A constant does better in ordinary tissue.** It was chosen on the other tissues each time and came out as 2.1 um every time. In human and mouse tissue the distance between neighbouring cells differs by only 20 % from set to set, while the program's own width errs by 27 % at full depth, 39 % at a tenth of it and 65 % at a hundredth.
- **It fails where cells have another size.** In cultured cells that lie 18 um apart the constant gives 0.56 at full depth and the program 0.76. The same would hold for pixels, for bins and for tissue of other organisms. So no size of a cell is built in.
- **Why the data do not tell the size better.** The density of the RNA has no scale of its own. The excess of pairs of molecules falls with the logarithm of their distance from 0.3 to 30 um, and the number of hills times the square of the width stays the same within 5 to 10 % at every width. Some 200 rulers made from the density and from contrasts between genes err by 25 to 40 % at full depth. Those that seemed to do better had a micrometre hidden in them: a smallest distance, the size of a tile, the limit of a spectrum.
- **One ruler works, but it needs a teacher.** The genes of true nuclei alternate with those of the cytoplasm at the distance of the cells. With them the width errs by 18 % at full depth, 21 % at a third and 24 % at a tenth. Without a stain the program finds these genes only in part.
- **What to do.** `diagnostics["width"]` tells the width that was used. In tissue whose cells lie 5 to 10 um apart, a value above 3 um means that hills hold several cells; with nuclei, even with some of them, the size is known.

### The width of the cells: the middle between two numbers of cells (`0.28.0`)
Without nuclei the cells of a field are cut at one width $w$. The scan of section 3 gives two rulers for it.

- **$A$, the width at which the votes hold most evidence.** It depends on the depth. It is never much less than the spacing of the molecules, whatever the cells are like: in the median it is 0.26 times the distance between neighbouring cells at full depth, and 0.99 times at a thirtieth of it.
- **$B$, the width at which the power is greatest once it is divided by the root of the width.** (The power tells how far the two gene halves agree on where the RNA is denser than in the ring around.) It hardly depends on the depth (0.24 and 0.35), but it errs by about 40 % from tissue to tissue.

Until now the cells were cut at $\sqrt{AB}$. In thin tissue that is too wide. It also made the cells depend on the size of the field: in a small thin field the votes are silent and $B$ alone decides, in a large one they speak, and bring their $A$ with them.

The number of hills falls with the square of their width, in every tissue and at every width. So each ruler foretells a number of cells, and neither of them is known to be the better one. The cells are now cut so that their number lies in the middle of the two:

$$\frac{1}{w^2}=\frac12\left(\frac{1}{A^2}+\frac{1}{B^2}\right).$$

No number is fitted, and $w$ is never more than $\sqrt2$ times the smaller ruler. $B$ is now looked for down to 0.28 spacings, where a smoothing window ($4\pi w^2$) holds one molecule on the average, and no longer only to half the spacing. What evidence there is at widths that only $B$ has looked at does not count for whether there are cells. Where the votes are silent, $w=B$.

| F1 without nuclei, `0.27.0` → `0.28.0` | Full depth | A third | A tenth | A thirtieth | A hundredth |
|---|---:|---:|---:|---:|---:|
| Four whole slides | 0.556 | 0.531 → 0.532 | 0.463 → 0.491 | 0.432 → 0.485 | 0.340 → 0.477 |
| The same slides, every square alone | 0.540 → 0.543 | 0.489 → 0.505 | 0.446 → 0.482 | 0.345 → 0.442 | 0.189 → 0.339 |
| 156 sets of eight tissues | 0.552 | 0.517 → 0.528 | 0.435 → 0.490 | 0.323 → 0.434 | 0.189 → 0.331 |
| The same sets, one half replaced by even noise | 0.523 → 0.525 | 0.437 → 0.470 | 0.316 → 0.399 | 0.200 → 0.310 | 0.082 → 0.213 |
| Sets that lose, gain more than 0.03 | 3, 2 | 3, 14 | 4, 56 | 0, 79 | 0, 63 |

  These numbers hold what this section and the next bring together. By itself, with the question of the next section asked in both, the law of the width raises the mean over the sets by 0.006 at a third of the depth, by 0.014 at a tenth and by 0.032 at a thirtieth. The slides are those squares of 1 mm of a colon cancer (24), an ovary (24), a brain (12) and a prostate (20) that were open for development, as one field each with up to 51 million molecules; F1 is the mean over the squares.

- **A whole slide is now as good as its squares or better, at every depth.** Before, thin slides were worse than their squares alone.
- **Noise.** Of 4,610 fields without cells (962 and 3,648, as in the next section) the same 116 return cells as before, and no other.
- **What remains.** (1) One brain square with few molecules loses 0.095 at full depth, as the votes there see structures inside of cells; within the whole slide it does not. (2) Lung (CosMx) loses 0.004 to 0.006 from full depth to a tenth of it. (3) The width stays the largest error in thin tissue, as the table above shows.

### RNA between the cells, without a stain (`0.27.0`)
Without nuclei, every molecule in tissue went to the cell whose hill it climbs. But not all RNA lies in cells: in our brain data 43 % of it lies outside of the outlined cells. `solver.py::_between` leaves out what the genes show not to be the cell's.

- **What is suspected (`_suspected`).** Let $D$ be the density around a molecule, $T$ the density at the top of its hill, and $B$ the density at which the hill meets its neighbors. Through the smoothing, a cell fills at most the share $D/T$ of the surroundings of a place. RNA between the cells fills the rest, but is no denser than $B$. So the foreign share is taken to be at most

$$f=\left(1-\frac{D}{T}\right)\min\left(\frac{B}{D},\,1\right).$$

  Nothing is suspected at the top of a hill, and nothing in a cell that stands alone ($B=0$).
- **What the genes confirm (`K.foreign_rna`).** The density alone cannot tell RNA between the cells from two cells that touch: there the RNA low on the hill is their own. Genes can. A molecule is alike a cell as far as its gene is met more often in the core of that cell (above half of its height) than in the cores of the six cells around it. Rare genes count more, by the inverse root of how frequent they are. Each molecule is held against the core on the opposite side of the top only, because RNA in clumps would vouch for itself. With $\ell_i$ for the likeness of a molecule and $\ell_h$ for the mean likeness of the molecules in the core of hill $h$, the confirmed part of the suspicion is

$$\hat\lambda=\frac{\sum_h\sum_{i\in h} f_i\,(\ell_h-\ell_i)}{\sum_h \ell_h\sum_{i\in h} f_i^2}.$$

  It is 0 if RNA low on the hills is as much the cells' own as RNA in the cores, and 1 if every suspicion is right.
- **How sure that is (`_confirmed`).** The error of $\hat\lambda$ comes from how much the hills differ. Before the genes are asked, every value from 0 to 1 is as likely as any other; the mean over what remains is used (Student's law). If all cells have the same genes, this is one half.
- **What is called (`_least`).** A molecule is the cell's own with the chance $o_i=1-\lambda f_i$. It is called as long as that raises the F1 to be expected, $2\sum_{\text{called}}o_i\,/\,(n_{\text{called}}+\sum_{\text{all}}o_i)$. The bar for this is half of that F1, so it is never above one half. With $\lambda=1/2$ no chance is below one half: **without evidence nothing is left out**, and no switch is needed for that. The reported chance is multiplied by $o_i$.
- **The same from disk.** All counts are integers, and the few divisions run gene by gene in a fixed order. So the result depends neither on the order of the molecules nor on the number of threads, and `segment_stream` calls the same function for one stretch of the file after another.

| Without nuclei, before → after | F1, full depth | Precision | Recall | F1, a third | F1, a tenth | F1, a thirtieth |
|---|---:|---:|---:|---:|---:|---:|
| Brain (11) | 0.555 → 0.613 | 0.437 → 0.515 | 0.763 → 0.762 | 0.536 → 0.592 | 0.512 → 0.560 | 0.452 → 0.481 |
| Prostate (20) | 0.541 → 0.559 | 0.466 → 0.500 | 0.647 → 0.635 | 0.502 → 0.516 | 0.485 → 0.492 | 0.434 → 0.436 |
| Colon cancer (24) | 0.361 → 0.375 | 0.309 → 0.333 | 0.447 → 0.442 | 0.279 → 0.289 | 0.244 → 0.250 | 0.116 → 0.117 |
| Ovary (24) | 0.605 → 0.613 | 0.554 → 0.580 | 0.667 → 0.652 | 0.558 → 0.562 | 0.481 → 0.482 | 0.343 → 0.343 |
| Lung (CosMx) (19) | 0.589 → 0.591 | 0.528 → 0.565 | 0.668 → 0.623 | 0.573 → 0.576 | 0.508 → 0.514 | 0.416 → 0.417 |
| Ileum (MERFISH) (8) | 0.370 → 0.373 | 0.276 → 0.283 | 0.562 → 0.549 | 0.325 → 0.331 | 0.210 → 0.212 | 0.149 → 0.150 |
| Xenium v1, outlines are grown nuclei (41) | 0.553 → 0.549 | 0.534 → 0.556 | 0.575 → 0.544 | 0.536 → 0.535 | 0.257 → 0.256 | 0.009 → 0.009 |
| Cultured cells (8) | 0.744 → 0.742 | 0.728 → 0.752 | 0.761 → 0.733 | 0.744 → 0.739 | 0.714 → 0.714 | 0.628 → 0.631 |
| **Mean of the eight** | **0.540 → 0.552** | **0.479 → 0.510** | **0.636 → 0.617** | **0.507 → 0.518** | **0.426 → 0.435** | **0.318 → 0.323** |

  The outlines are drawn from stained membranes in the first six rows and around grown nuclei in Xenium v1; the number of sets stands in brackets. Means over the sets of a tissue.

- **Why it stops at one.** In real tissue the genes say that even more is foreign than suspected ($\hat\lambda$ is 1.0 to 1.4 at full depth, as the median of each tissue). To follow them further, up to all RNA at the height where hills meet, gains more in brain and colon, but it takes own RNA from cultured cells and from cells with thin cytoplasm.
- **With nuclei given nothing changes.** There the reach of the cells does this work. The same cut on top of it gained in brain only and lost in most other tissues.
- **Fixed numbers.** The core is what lies above half of the height; anything from 0.35 to 0.7 gives the same F1 within 0.0002. Six cells around a cell are the average in a plane (Euler); twelve give the same within 0.0001.

### Thin tissue: molecules of different genes that crowd (`0.28.0`)
Without nuclei, the votes of two gene halves tell whether there are cells (section 2). They need many molecules. In a field of 1,600 cells with ten molecules each, where the eye sees every cell, the votes are silent and no cell was found. When they are silent, `solver.py::_crowd` asks another question: do molecules of different genes lie closer together than those farther away foretell? It is asked for the whole field, and again for what is left of it once the tissue that the votes show has been taken out.

- **A bet that no even density can win (`K.neighbors`).** Every molecule is held against its 200 nearest, which lie within eight spacings on the average. Let $r_j$ be the distance to the $j$-th, and $r_K$ that to the last. Where the density is even, however high it is, they are spread evenly over the disc that they fill, so $u=(r/r_K)^2$ is spread evenly from 0 to 1. For any $h$ with $\int_0^1 h\,du=0$ the mean of $1+v\,h(u)$ is then one, and who bets on it gains nothing on the average. A molecule gains

$$\tfrac12\sum_{j\,:\,\text{another gene}}\ln\bigl(1+v\,h(u_j)\bigr).$$

  It is one half because both molecules of a pair count it. Pairs of one gene do not count: they may be one molecule that was read twice. A place with several molecules counts once. At its edges the field goes on as in a mirror.
- **What $h$ sees.** It is a bump as wide as the spacing, $e^{-r^2}$, without its parts along $1$ and $r$ on the disc (the sharp law), and without its part along $r^2$ as well (the strict law). So a density that falls evenly with distance gains nothing, as beside any border of a dense patch; by the strict law, a blurred image gains nothing either.
- **All divisions of the field at once (`K.regions`).** Squares of two spacings add up the gains of their molecules, at most $\ln 2$ each, so that no clump speaks alone. A square is noise, or tissue in which cells are denser than their surroundings by $v=1/16,1/8,\dots,1$. Four squares have a parent, four parents have one, and so on; a child has the label of its parent, or a new one with a small chance. One pass up this tree sums over all labels of all squares exactly, one pass down gives the chance of every square to be noise. The mean is taken over five such chances ($1/4$ to $1/1024$) and three positions of the tree, so that every place lies well inside a square of one of them. No border needs a price: all borders are weighed together.
- **Whether, and where.** In noise the mean of $e^E$ is about one or less, so $E\ge\ln M$, with $M$ squares, is wrong about once in $M$ fields. The strict law decides whether there is tissue. The sharp law, which sees weaker tissue, tells where: in the squares that are tissue with a chance above one half.
- **A crowd has to be as wide as a disc that holds one molecule (`_crowd_laws`).** Molecules that were read several times under other names crowd as well, but closer, and so do clumps of stray RNA on bare glass. Crowds of eight widths, from a quarter of that disc to 2.8 times of it, are held against all distances in the field. If one that is narrower than the disc explains them best, there are no cells. In 24 rectangles of real glass from four slides this leaves cells in one, as in `0.27.0`; if crowds of half that width counted, it would be six. The price is paid where cells hold two or three molecules: at a thirtieth of the depth 10 more of 156 sets stay without cells.
- **The width of the cells.** Only one ruler is left, that of the greatest power (see the section before). It is looked for between 0.28 spacings and one, as the votes were silent from the spacing on. Fields as thin as this cannot tell the genes of nuclei from others, so molecules climb the plain density.
- **The same from disk.** `segment_stream` calls the same function. The gains are whole numbers and the field is read in strips; how it is cut changes nothing. In 21 million molecules of noise, where the question is asked for the whole field, it takes 14 s more on 8 threads (23 s in place of 9 s) and no more memory; from disk 46 s in place of 29 s, at 317 MB.

| F1 without nuclei, `0.27.0` → `0.28.0` | Full depth | A third | A tenth | A thirtieth | A hundredth |
|---|---:|---:|---:|---:|---:|
| Brain (12) | 0.612 → 0.611 | 0.590 → 0.597 | 0.558 → 0.565 | 0.482 → 0.527 | 0.413 → 0.490 |
| Prostate (20) | 0.559 | 0.516 → 0.520 | 0.492 → 0.504 | 0.436 → 0.490 | 0.224 → 0.364 |
| Colon cancer (24) | 0.375 → 0.387 | 0.289 → 0.339 | 0.250 → 0.341 | 0.117 → 0.287 | 0.040 → 0.170 |
| Ovary (24) | 0.613 → 0.614 | 0.562 → 0.563 | 0.482 → 0.516 | 0.343 → 0.463 | 0.079 → 0.332 |
| Lung (CosMx) (19) | 0.591 → 0.587 | 0.576 → 0.570 | 0.514 → 0.509 | 0.417 → 0.473 | 0.128 → 0.391 |
| Ileum (MERFISH) (8) | 0.373 → 0.364 | 0.331 → 0.357 | 0.212 → 0.259 | 0.150 → 0.215 | 0.055 → 0.193 |
| Xenium v1 (41) | 0.549 → 0.548 | 0.535 → 0.541 | 0.256 → 0.522 | 0.009 → 0.332 | 0.000 → 0.065 |
| Cultured cells (8) | 0.742 → 0.740 | 0.739 → 0.740 | 0.714 → 0.707 | 0.631 → 0.682 | 0.572 → 0.639 |
| **Mean of the eight** | **0.552** | **0.517 → 0.528** | **0.435 → 0.490** | **0.323 → 0.434** | **0.189 → 0.331** |
| Sets without any cell | 0 | 4 → 2 | 25 → 3 | 55 → 21 | 89 → 53 |
| One half replaced by even noise | 0.523 → 0.525 | 0.437 → 0.470 | 0.316 → 0.399 | 0.200 → 0.310 | 0.082 → 0.213 |

  F1 over all molecules, thinned to the given share, in fields of mostly less than one square millimetre; the number of sets stands in brackets (at a hundredth, six sets with fewer than 500 molecules are left out). The law of the width (the section above) has its part in these numbers. By itself the question about crowds changes nothing at full depth, and no set loses by it.

- **Thin beside dense.** The question is asked for the whole field, and again for what is left of it once the tissue that the votes show has been taken out. In fields in which one half is ten times thinner than the other, F1 in the thin half goes from 0.442 to 0.487 if the dense half has its full depth, from 0.356 to 0.465 if that has a third of it, and from 0.253 to 0.451 at a tenth. The dense half does not lose.
- **Noise.** In 962 fields without cells the count of fields with cells stays at 19 (all of them real tissue blurred by 6 um), in 3,648 fields of dense and thin patches, doubled molecules and patches of genes at 97. No new one is among them.
- **Fixed numbers.** Bumps of 0.7 to 1.4 spacings give nearly the same evidence. Weaker strengths, down to $1/64$, find one set more in 150. The bar for a square may lie at 0.5 or 0.7. `C3_CONSTANT_AUDIT.md` has every new number halved and doubled.
- **What remains.** (1) Cells with two or three molecules are not found. (2) Noise beside thin tissue is often taken along: at a tenth of the depth cells lie deep in the noise half of 54 of 156 sets (18 before). (3) Pieces of glass that are cut out along the border of the tissue and run as a field of their own get cells more often than before (27 of 49, 5 before); rectangles of glass do not. In whole slides at full depth 2.3 % of the cells lie on glass (2.1 % before), at a third of the depth 2.4 % (1.6 % before).

### Do the genes in the crowds go together? (`0.28.1`)
A molecule that is read three times under other names, a tenth of a micrometer apart, makes a crowd of three. A cell that holds three molecules makes one, too. Held against all distances in the field the two look alike as soon as the copies lie about as far apart as the molecules do, and `0.28.0` filled whole fields of such noise with cells. What tells them apart is which genes crowd. A cell of one kind holds genes that go with each other, and there are more such cells elsewhere. Copies under random names hold what was dealt.

- **What is asked (`_kinship`, `K.pairs`).** Which genes lie near each other in one part of the field has to come true in the others. The field is cut into blocks of 8 by 8 squares, as wide as the disc in which a molecule has its 200 neighbors. Every block is tried with what all the others teach, never with what it taught itself.
- **What is learned.** Let $N_{ab}$ be how often genes $a\neq b$ are near, each pair counted by $e^{-\pi r^2/8}$ with $r$ in spacings (as wide as the widest crowd that is asked for), and $D_a=\sum_b N_{ab}$. As in an analysis of correspondence, take $S=D^{-1/2}ND^{-1/2}$. Two directions say nothing about kinds of cells and are taken out of it: $\sqrt{D}$, what chance gives, and how much every gene crowds with all others alike, as false names do. What is left, $s_{ab}=S'_{ab}/\sqrt{D_aD_b}$, is above zero for genes that go together.
- **How sure that is.** In block $k$ the pairs add up to $T_k=\sum (w-\bar w)\,s^{(-k)}_{ab}$, where $s^{(-k)}$ was learned without block $k$ and $\bar w$ is the mean weight around the same molecule. Where names are dealt at random every term is as likely to be for as against, so the squares $V$ of the terms tell the error; as two blocks teach each other the same, it is counted twice. The evidence is $(\sum T_k)^2/(4V)$ nats, and none if the sum is below zero.
- **The bar is the same as that of the crowds**, $\ln M$ for $M$ squares. If the genes do not pass it, there are no cells. Given nuclei change nothing in this question.
- **The same three times.** The counts are whole numbers, the sums are made block by block, and the field is read in strips, so that memory, disk and the plain reference give the same bits.

| F1 without nuclei, `0.28.0` → `0.28.1` | Full depth | A third | A tenth | A thirtieth | A hundredth |
|---|---:|---:|---:|---:|---:|
| Brain (12) | 0.611 → 0.612 | 0.597 | 0.565 | 0.527 → 0.488 | 0.490 → 0.422 |
| Prostate (20) | 0.559 | 0.520 | 0.504 | 0.490 | 0.364 → 0.302 |
| Colon cancer (24) | 0.387 | 0.339 | 0.341 → 0.331 | 0.287 | 0.170 |
| Ovary (24) | 0.614 | 0.563 | 0.516 → 0.490 | 0.463 → 0.438 | 0.332 → 0.204 |
| Lung (CosMx) (19) | 0.588 | 0.570 | 0.509 | 0.473 → 0.453 | 0.392 → 0.215 |
| Ileum (MERFISH) (8) | 0.364 | 0.357 | 0.259 | 0.215 | 0.193 → 0.150 |
| Xenium v1 (41) | 0.548 | 0.541 | 0.522 | 0.332 → 0.314 | 0.065 → 0.055 |
| Cultured cells (8) | 0.740 | 0.740 | 0.707 | 0.682 → 0.681 | 0.639 → 0.592 |
| **Mean of the eight** | 0.551 → 0.552 | 0.528 | 0.490 → 0.486 | 0.434 → 0.421 | 0.331 → 0.264 |
| Sets without any cell | 0 | 2 | 3 → 5 | 21 → 25 | 53 → 72 |
| Sets that lose more than 0.03 / gain as much | 0 / 0 | 0 / 0 | 2 / 0 | 4 / 0 | 19 / 0 |

  The same 156 development sets as in the table above. All that changes is that some thin sets have no cells again.

- **Noise.** Of 126 fields of even noise and blurred tissue with doubled, threefold and fivefold molecules, all of which had cells in `0.28.0` and none in `0.26.0`, none has any. Six real slides blurred by 30 um, a tenth of their molecules read three times: no cell without nuclei, with painted ones, and with their own nuclei blurred along (`0.28.0`: up to 1.3 million in one slide). A box of 200,000 molecules in 3D with triplets: 0 (70,000 to 76,000).
- **What it costs.** Small thin fields with cells of one kind only have no cells now: nothing in them tells which genes go together. In simulated tissue with one kind of cells, 256 cells with 12 molecules each are lost, 1,024 are found; with 8 molecules 1,024 cells are found in two fields of five and 4,096 in all; with 5, one field of fifteen has any. With two kinds or more, 1,024 cells are found down to 5 molecules each; of 256 cells, fields are lost at 8 molecules each with two kinds, and at 5 with any number of kinds.
- **With nuclei given** the same question is asked for the places without any. At full depth nothing changes on 156 sets, whichever nuclei are given. With a tenth of the nuclei F1 goes from 0.516 to 0.511 at a tenth of the depth, from 0.473 to 0.460 at a thirtieth and from 0.369 to 0.302 at a hundredth.
- **What remains.** Noise that keeps something of the tissue can still pass. Healthy kidney, thinned to a tenth, blurred by 10 um only and with triplets added, passed in 2 of 40 fields.
- **Time and memory.** Sixty runs on whole slides take 1,231 s, with 0.28.0 in turn on the same machines 1,232 s; small fields in which the question is asked take up to 0.3 s longer. While it is asked the table of genes takes up to 128 MB: with panels of 5,000 genes a small field that took 71 MB from disk takes 175 MB. A section with 53 million molecules and its nuclei takes 437 MB from disk on 8 threads, as before.

### Cells in a field with a depth: layers, or one bent sheet (`0.28.0`)
Molecules often come with a third coordinate. Two things have to be known: whether cells lie above each other, and, if they do not, which molecules lie so far above or below a cell that they are not its own.

**Are there layers? (`_depth`, `_layers`)**
- **With nuclei:** the third axis is stretched until the nuclei are as tall as they are wide. The field is deep if more nuclear molecules then have a molecule of their own nucleus as nearest neighbour than without a depth. If no width of cells was found in the plane at all, it is deep as well when nothing is lost that way and the field is taller than two nuclear radii.
- **Without nuclei:** the votes of the two gene halves are taken from layer to layer, at the width of the cells if one is known, and else at every width looked at up to four spacings of the molecules. More than half of the votes have to come in pairs. If several widths are tried, each pays `log(n)` for its `n` votes (Schwarz), so that trying many finds nothing in noise.
- A field of fewer than 4 layers without nuclei, or 2 with them, is segmented in the plane. A warning tells so.

**At the ends of the field, and plane or layers (`0.28.1`)**
- **A body may lie at the very top or bottom.** A layer votes by being fuller or emptier than those three layers above and below it, so the outermost layers were never asked. In a field with cells at the bottom and a slab of loose molecules at the top both bodies were overlooked. An empty layer now lies outside of the field on both sides: a body may end there, a gap may not.
- **The depth is measured at the width of the cells.** If no width was known in the plane, the depth came from the width at which most votes agreed, which need not be that of the cells. Once cells have been seen in the layers, it is measured again at their width.
- **Plane or layers.** Before, layers always won when they were found. Now, if cells show in both and no nuclei are given, the one with more evidence is taken: the greatest of the plane, or the greatest of the layers times their number.

| F1 without nuclei, ten fields each | `0.28.0` | `0.28.1` |
|---|---:|---:|
| 200 cells below a slab of 20,000 loose molecules | 0.984 | 0.994 |
| the same, 40,000 | 0.885 | 0.998 |
| the same, 80,000 | 0.000 | 0.994 |
| Three layers of 49 cells, 6 um apart | 0.581 | 0.613 |
| the same, 9 um apart | 0.813 | 0.931 |
| Eight layers of 64 cells | 0.035 | 0.916 |
| Four layers of 64 cells, a third of all molecules loose | 0.754 | 0.703 |
| A flat sheet of 49 cells, loose molecules above | 0.933 | 0.933 |
| the same, bent by 5 um | 0.932 | 0.905 |
| the same, bent by 7.5 um | 0.932 | 0.879 |
| 105 real tiles (lymph node 62, brain 43) | 0.478 | 0.478 |

  Bent sheets are the price: one of ten at 5 um and two of ten at 7.5 um are now cut into layers. **In dense brain sections the layers win wrongly.** Five of the 105 tiles, with 5 to 7 million molecules each, are cut into 133 to 265 layers, and F1 is 0.05 to 0.10; without the third coordinate the same tiles give 0.61 to 0.66. This was so in `0.28.0`. Without nuclei, leave the third coordinate out for dense sections that are one cell thick.

**One sheet, flat or bent (`_middles`, `_on_sheet`, `_sheet_z_keep_rz`).** In the plane a molecule far above a cell looks like one of its own. So every cell gets a middle along the depth, and what lies too far from it is left out. As every cell has its own middle, the sheet may be bent or tilted.

1. **The middle.** Without nuclei it is the middle of the shortest stretch that holds a quarter of the molecules of a hill. Loose molecules above or below hardly move it. With nuclei it is the median of the molecules in the nucleus; a cell without one takes the median of all.
2. **The spread.** Without nuclei, twice the median length of these stretches; with nuclei, twice the median distance of nuclear molecules from their middle. It is never less than one step of the depth coordinate. All distances from the middle are counted in spreads, in bins of half a spread, for all cells together.
3. **How far a cell goes.** Both gene halves are smoothed by one spread, and every bin climbs to the top of its half. The share of molecules that reach the top at the middle, in both halves, falls with the distance and is made to fall evenly. A cell goes as far as the F1 to expect rises (`_least`, as in the plane). Molecules farther away belong to no cell. Those in a given nucleus always stay.

There is no limit to the number of steps a bin climbs: every step goes up, so none is taken twice. If a field has several layers, cells are cut in all three directions and this step is not needed.

**Where it goes wrong.** A strongly bent sheet can look like layers. In 6 of 20 simulated sheets that rise and fall by 7.5 um, with cells about 10 um wide, the program found layers without nuclei. In five of them the number of cells stayed right (49 to 53 for 49); in one the 49 cells were cut into 418 pieces. With nuclei given this did not happen.

`stream_sheet_z.hpp` and `stream_claim.hpp::guided_sheet_stats` do the same from disk. The compiled `owner_depths` reads cell by cell what `reference.py` sorts as a whole. `C3_CONSTANT_AUDIT.md` shows what happens if the numbers are halved and doubled.

### Where nuclei are missing (`0.28.0`)
A stain may cover one part of a slide only, and where it does it misses some nuclei. Until now both did more harm than the given nuclei could make good. With a tenth of the nuclei F1 over all molecules was 0.508, without any 0.552. There were three reasons. Molecules climbed the plain density, although the given nuclei know best where nuclei lie. One share of missing nuclei was taken for the whole field, even if they were complete on one side and absent on the other. And in thin tissue no cell without a given nucleus was called at all. `solver.py::_deal` now goes over the field three times:

1. **Narrow hills tell how many cells have no given nucleus.** A wide hill hides a missing cell behind a given one; a narrow one breaks cells up, and that is seen (`0.25.0`).
2. **Hills of the right width tell how far a cell goes.** These are hills of density, and the law of distance is learned from them alone.
3. **Hills of nuclear genes show which of them are cells.** The given nuclei teach the genes (`_taught`), and the molecules climb the map of these genes that the program without a stain has used since `0.26.0`. A hill of this map ends where the nuclear genes do, so it is not asked how far a cell goes: in flat cultured cells the reach would come out as short as the nucleus.

**What the nuclei teach (`_taught`).** Every gene is counted inside of the given nuclei and in a ring around them that is one nuclear radius wide. The log ratio of both is drawn to the mean of all genes as far as it may be chance (DerSimonian and Laird, 1986). A gene counts less if it is rarer in and around the given nuclei than in the whole field: then it belongs to other cells, and the given ones know nothing about it.

**How many cells are missing (`_missing_probability`).** What the hills of missing cells look like is learned from the hills with one given nucleus, but for two reasons these are heavier. If $k$ cells share a hill, it has a given nucleus about $k$ times as often. And in thin data no molecule may lie in the nucleus of a small cell; such a nucleus is as good as missing. So the count came out two to four times too low when few nuclei were given. Now every hill with a given nucleus counts as

$$\frac{1}{\bigl(1+\lambda\,(1-q)\bigr)\,s},$$

where $q$ is the share of all cells whose nuclei are given, $\lambda$ how many further cells to expect on the hill, and $s$ the chance that at least one molecule of the cell lies in its nucleus. $\lambda$ grows with the square of what the hill holds, and its size follows from how often two given nuclei share a hill. $q$ follows from the count and the count from $q$; two to five rounds are enough. Of five laws for $\lambda$ the square found the share best: with a tenth of the nuclei given it is off by more than 1.5 times in 38 of 154 sets, without any law in 108. Without both corrections F1 falls by 0.02 at full depth and by 0.06 at a thirtieth of it when a tenth of the nuclei is given.

**How wide the hills are.** The nuclei tell which width suits the cells they belong to, the share $q$. For the others, neither the nuclei nor the RNA are known to tell it better. So, as without nuclei, the number of cells lies in the middle of what both foretell: $1/w^2=a/w_n^2+(1-a)/w_r^2$ with $a=(1+q)/2$.

**Places without any nucleus (`_unlit`, `_sites`).** Let hills have a given nucleus with the chance $q$, the same wherever nuclei are given. Then $m$ hills that lie together have none, somewhere in a field of $N$ hills, about once by chance if $(1-q)^m=1/N$. Where $m$ hills lie nearer than the nearest one with a given nucleus, no nuclei were given. Such places tell nothing about the share, the width or the reach. Their hills are judged by themselves, against the given cells.

**Is there tissue in such a place (`_beyond`)?** It may as well be glass or noise. The votes of section 2 are counted there, at the width at which the votes around the given nuclei say most, from the spacing of the molecules on. If they agree about as often as those, rather than half of the time as in noise, all of its hills may be cells. If not, only those may be cells that lie where the votes tell of tissue, or where the RNA shows it by itself as in a field without nuclei.

**Thin tissue.** Where the votes are silent, crowds of molecules (the section above) are now asked with nuclei given, too. Before, only the nuclei could vouch for tissue, and no cell without one was called there. The borders of crowds are coarse. So nuclei that do not belong together with the RNA are left out with what surrounds them, if others do belong.

| Nuclei given, F1 `0.27.0` → `0.28.0` | Full depth | A third | A tenth | A thirtieth |
|---|---:|---:|---:|---:|
| All nuclei | 0.667 → 0.668 | 0.653 → 0.655 | 0.619 → 0.621 | 0.550 → 0.554 |
| Four of five | 0.602 → 0.623 | 0.589 → 0.606 | 0.563 → 0.576 | 0.509 → 0.524 |
| Half of them | 0.536 → 0.583 | 0.528 → 0.560 | 0.506 → 0.541 | 0.442 → 0.493 |
| A tenth | 0.489 → 0.561 | 0.483 → 0.532 | 0.433 → 0.516 | 0.358 → 0.473 |
| One side only | 0.490 → 0.620 | 0.481 → 0.597 | 0.470 → 0.572 | 0.430 → 0.517 |
| Every other patch | 0.497 → 0.618 | 0.490 → 0.593 | 0.479 → 0.570 | 0.442 → 0.514 |
| One kind of cells without | 0.538 → 0.584 | 0.547 → 0.574 | 0.538 → 0.555 | 0.527 → 0.547 |
| None (all molecules) | 0.552 → 0.551 | 0.517 → 0.528 | 0.435 → 0.490 | 0.323 → 0.434 |

  F1 of the molecules outside of the given nuclei, over all cells, also those whose nucleus was withheld; means of eight tissues (156 sets, `CLAIM.md`). "One side": the nuclei left of the middle. "Every other patch": a chequerboard of six by six. "One kind": the most frequent kind of cells has no nucleus (116 sets at a tenth of the depth and 74 at a thirtieth, where kinds can still be told).

- **Few nuclei are now better than none.** Over all molecules, a tenth of them gives 0.577 at full depth and none 0.551; at a thirtieth of the depth 0.486 against 0.434.
- **Noise.** In 7,882 fields of noise with painted nuclei the same 344 have cells as before and no other: patches with genes of their own (325), and real tissue blurred by 6 um (19). Noise beside the tissue gets fewer cells: 1,820 to 925 in 156 sets at full depth, 9,977 to 1,337 at a tenth.
- **What did not help.** The width chosen on the map of nuclear genes. One mixture for places with and without nuclei. A share of missing nuclei of its own for every place, not only for those without any (complete tissue lost up to 0.2). The reach learned on the map of genes (cultured cells lost 0.09). The middles of nuclei, or squares, in place of the ring. Cells in places without nuclei only if as many of their hills look like cells as elsewhere, or none there at all (F1 with one side given falls from 0.62 to 0.34).
- **What remains.** (1) With all nuclei given nothing is gained, and thin data are a trade (`CLAIM.md`). (2) The reach in thin tissue: in brain at a tenth of the depth half of it would be better (F1 0.68 to 0.73 in one square), but in healthy kidney a longer one. (3) Two nuclei on one hill are still told apart by distance alone.

### How Far a Cell Reaches, and One Width for a Field (`0.25.0`)
**Reach.** The reach around the nuclei is known within a factor of four (`DOUBT`). It is cut where nothing more is to be gained by any of three readings of how likely a molecule at every distance is the cell's; the longest of the three holds:
- **The least (`least`):** what rises above the rims of the cell's own hill.
- **The most (`most`):** all that does not rise above the rims of other hills.
- **The density (`above`, new):** what stands above the density just inside the end of the doubt is the cell's, the rest is ground: `1 - density(end) / density(d)`. The density around the nuclei is a falling fit over even places (`_places`, `_falling`).

For each reading, the reach with the greatest expected F1 is found (`_reach`). `0.24.0` asked instead up to where the density falls with certainty (`_faded`, with a price of `1 * log(n)` for every fall). In thin data no fall is certain, so cells could be cut at their nuclei. `_faded` and its constant are gone. In thin data the new rule places fewer molecules and is right about more of them (`CLAIM.md`).

**One width for a field.** `0.24.0` first split a field into parts whose cells differ in size (`_kinds`, `HOOD`). `0.25.0` does not: a field gets one width, and what its cells leave over is searched again as a field of its own (`_without`), so that large or dim cells beside small ones are still found. Without nuclei the scan of widths can now stop early, as it does with nuclei. At full depth, the new reach and the missing split together change a cell in only 5 of 1,354 runs with nuclei.

## Exact Mixture Fit and Bounded-Memory Streaming

In version 0.26.0, the missing-nucleus mixture (`_mixed`) adds all locally improving laws simultaneously and updates all shares via an exact Newton step (`_at_least_none`) to 64-bit optimality in 8–16 rounds, removing the `0.01`-nat stopping tolerance. On Linux and macOS, `segment_stream()` executes the exact same solver protocol directly over memory-mapped columns with bounded external reductions inside caller-supplied scratch, producing identical `cell_id`, `posterior`, and `merkle_sha256` results in under 415 MiB peak RAM on 53.3-million-transcript whole-organ sections.
