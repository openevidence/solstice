# Changelog

## v0.8.0 (2026-12-21)

### Spatial Domains (`domains.py`)
- Replaced empirical-Bayes shrunken `1/sqrt(lib_eb)` with exact unshrunken `1/sqrt(lib_raw)` in `_PoissonPearsonMatrix`, lifting all-15 fixed-K median ARI (0.5386 -> 0.5765), 5-DLPFC mean ARI (0.5264 -> 0.5497), and Slide-seqV2 `fit_anndata` ARI (0.1232 -> 0.1407), while keeping all 7 clusters intact on Stereo-seq MOB (`fixed_K = 7`) and exact label sharing across torn tissues and tissue microarrays.
- Added exact `_BinaryCloglogMatrix` with zero-drift 1-cell `transform()` and a linear cross-fitted spatial null gate for count/binary matrices, keeping 160k × 20-gene skewed 10× depth gradients at K = 1 on 5/5 seeds (was K = 5–24) and 55k Gaussian nulls at K = 1 on 3/3 seeds.

### Binary 0/1 Counts, Compositional SVGs & `transform_anndata` (`canonical.py`, `svg.py`, `anndata_io.py`)
- Added exact alternating 1D Newton cloglog modeling (`P(B_ij = 1) = 1 - exp(-lambda_i p_j)`, `depth_model = "binary"`) cutting clipped 0/1 DLPFC Poisson-redraw nulls from 491/500 (K = 3) to 0/500 (K = 1) and thin-block SVGs from 498/500 to 0–1/500.
- Added 2-start NB-IVW Cauchy-SNR Empirical-Bayes compositional exposure (`exposure_mode = "eb_ivw"` / `"eb_ivw_stream"` above 64M elements), cutting unbalanced mixed-region constant-gene false calls from 71–119/180 to 0–1/180 at typical depths (<= 5 counts/gene), lifting 6-tissue open SVG mean AUROC 0.8540 -> 0.8610 (5/6 higher; 13-slide mean 0.8192 -> 0.8218, 5/12 dip), and adding ~24–28% wall time on wide/large SVG workloads.
- Generalized non-singleton gene filtering to be shift- and scale-invariant (33.5k-gene DLPFC 3-shuffle [4, 0, 0] -> [1, 0, 0], K = 1) and added `transform_anndata()` validation (silent on raw/recovered/binary inputs, `ValueError` on negative/non-finite inputs, `UserWarning` on unrecoverable continuous inputs).

### Scale-Calibrated Causal CCC & Matrix-Free Precision (`ccc.py`, `coloc_m1.py`)
- Added full-N density-normalized Parseval excess PSD variance guard (`V_spec`), B = 3 disjoint composite Harville REML on canonical `lexsort` blocks, dimensionless Laplace-smoothed receiver-off `U_lo = 1 + h / mean(h)` conditioning, `R_bar_pos * dom_diff` border control, deterministic Gram SVD, and matrix-free leave-two-out whole-transcriptome precision (`coloc_m1.py`, appending `spec_coloc_score`, `spec_coloc_p_val`, `spec_coloc_q_val` at `[-3:]`).
- Smooth Matérn-3/2 GRF false calls drop from 39/100 q (45/100 p) to 0/100 q (1/100 p) at 65k (5 direct seeds, K = 16–23) and from 12/300 q (28/300 p) to 0/300 q (1/300 p) at 16k; Xenium 167.8k across 3 seeds recovers `CXCL12->CXCR4` (p = 0.0046–0.0091, q = 0.0137–0.0272 within-canonical on 3/3 seeds vs. 1/3 in v0.7.3) while cutting 80-pair unrelated calls from 39/240 (16.2%) to 10/240 (4.2%) at p < 0.05 (9/240 -> 1/240 at q < 0.05) and border controls from 4/4 to 2–3/4, at +26% Xenium peak memory and 1.2–3.9× CPU CCC wall time. T3 hits 15/15 varR, 14/15 constR, 0/30 hypox across 5 seeds. Three open empirically swept constants remain tracked (`w_het` and `w_lo` Laplace weight 1.0 in `ccc.py`, and `0.15 * base_jump` in `domains.py`).

## v0.7.3 — 2026-12-20

### Fixed
- **Automatic raw-count resolution & exact recovery:** `fit_anndata()` and `transform_anndata()` check `adata.X`, `adata.layers["counts"]`, and `adata.raw.X` (exact shape and gene match), and otherwise attempt whole-matrix integer count recovery from `log1p(scale_i * C_ij)` or linear `scale_i * C_ij` using a rounding bound and row-multiplier ceiling derived from `X.dtype` machine epsilon (20/20 real integer datasets verified, 17/20 bit-equal; DLPFC 151508 CP10k+log1p thin-block and Poisson-redraw nulls drop from 500/500 and 493/500 to 0/500, K = 1). Binary 0/1 and unrecoverable continuous inputs stay on `depth_model = "off"` and emit a one-time warning.
- **Exact Multinomial conditioning & 64-bin hurdle-Poisson depth null:** Switched count-model residuals to exact unshrunken Multinomial sufficiency conditioning `(X - L p) / sqrt(L_eb)`, 64-bin equal-count depth-quantile hurdle-Poisson Bernoulli profile-MLE `Q0_depth`, and linear-residual count Whittle, eliminating zero-inflated depth false calls (194–200/200 to 0/200; 8k uniform 70% ZI 200/200 to 0/200; 40k/102.4k 5× blocks 0/300; 40k 10× grad 0–3/300 & 102.4k 1/300; S1 STARmap 0/1,000; sharp minority 165/400 to 0/400), 50-gene 9× depth-gradient domain splitting (13/15 to 0/15, K = 1), 100k-spot depth domain splitting (>= 50 genes, K = 8 to 1), and weak focal-disk power collapse (3/120 to 47/120 TP, FDP 20.6% to 1.97%).
- **Exact shuffle, duplicate-coordinate, and seed stability:** Deterministic Sobol QMC RFFs, exact Gram (`G_sp <= 2,000`) / float64 dual-Gram (`N < 5,000`) SVD, converged HMT SVD (`tol = 1e-6`, warning on `max_iter = 16`), exact 2-hop trace (`N <= 100k`), BFS depth-parity CV, Ward-initialized tied GMM, symmetric duplicate-coordinate 2D Delaunay expansion, and analytic zero-RNG NB-Pearson residuals eliminate gene-order, row-order, and duplicate-coordinate drift (0/500 flips, max Δp <= 6.4×10⁻¹⁴ [<= 2.5×10⁻¹⁴ eval pack]; duplicate-coord Δp 4.6×10⁻¹⁵). Locked `n_probes = 192` across both `find_svgs()` and `SOLSTICE.find_svgs()` with exact `+2 tr2 / n` probe-mean variance correction; 5-seed SVG flips drop to 0.4–2.2% (DLPFC 151508), 2.75% (DLPFC 151673 top-2k), and 2.44% GPU / 3.05% CPU (STARmap BZ14).
- **Mixed-region noise-half stability & solver hygiene:** Soft unit-ball contraction `U / sqrt(||U||² + RMS²)` (with side-effect-free `transform()`) restores S4 balanced noise-half retention (K = 8, 18.9% to K = 3, 96.1%). Scale-invariant non-zero RHS column normalization eliminates spurious AMG-PCG warnings. `LinAlgError` in cross-fit null folds is explicitly re-raised, and `find_svgs(..., state_basis=...)` residualization is verified by regression test.

### Tradeoffs & Open Items
- Exact dual-Gram SVD increases GPU peak memory on medium slides (0.80 GB on DLPFC 151673, max 1.43 GB on 151507; 151507 wall level at 6.35–6.67 s vs. 6.17–6.57 s); full 33.5k-gene DLPFC CPU runs faster (277.2 to 253.6 s at 16t; 231.8 to 220.8 s at 1t) at +3.4% VmHWM (3.93 to 4.07 GB).
- Fixed 192 probes increase large-N CPU SVG runtime (55k Gaussian CPU SVG 48.4 to 98.9 s; eval pack 195.8 to 259.9 s, VmHWM 4.46 to 4.89 GB; Xenium 167.8k GPU is level at 89.7 vs. 93.1 s).
- All-15 open fixed-K median ARI is 0.5386 vs. 0.5413 (mean rises 0.5744 to 0.5849; DLPFC-7 median rises 0.4970 to 0.5138; SDMBench-8 rises 0.6480 to 0.6812), while auto-K over-splits STARmap BZ5/BZ9/BZ14 (K = 9–13 vs. 7–8; auto-K mean ARI 0.5500 vs. 0.5643). Slide-seqV2 `fit_anndata` recovers counts and gives ARI 0.1232 (vs. 0.1503, 13.83 vs. 8.42 s GPU) with 0.9988 3-seed pair ARI.
- SVG marker AUROC dips on 9 of 13 real slides (largest DLPFC 151676: 0.9169 to 0.8846; independent 6-SVG mean 0.8670 to 0.8540), and independent `fc = 2.0` focal-disk recall shifts 19/20 (3 FP) to 11/20 (0 FP).
- Unbalanced compositional SVG exposure (S4 unbalanced: 71/180 owner, 119/180 independent vs. 13/180 in 0.7.2), 20-gene skewed-share 100k–160k domain splitting (K = 5–24 vs. K = 3–8 in 0.7.2), real-tissue Kuppe MI CCC recall (0/34), and 65k smooth-GRF CCC calibration (11/100 q across 5 seeds vs. 22/100 in 0.7.2; independent 22/100 vs. 33/100) remain queued for v0.8.0; 1 open constant cliff (`w_het` in `ccc.py`) remains.

## v0.7.2 — 2026-12-19

- **Depth-invariant count model for SVGs and domains (`svg.py`, `domains.py`, `canonical.py`, `anndata_io.py`):** Replaced `CP10k + log1p` pre-normalization on raw integer counts with an exact zero-constant count model using pure exact Poisson–Gamma Empirical-Bayes library sizes (`eb_library_size`), matrix-free sparse+rank-1 depth-scaled Poisson scores `y = (X - L p) / sqrt(L)` for domains (with persisted `(p_g, L_bar, w_L)` for exact zero-drift `transform()` across any query size and multi-sample cohorts), and NB/Poisson Dunn–Smyth quantile residuals (with Blom RIN) plus 16-step Newton-matched NB/Poisson depth-conditioned detection probabilities in LSO-Bennett for SVGs. Eliminates depth-confounded false calls across the DLPFC 151673 depth-preserving null (`3,988/4,000` -> `1/4,000` top-4k, `4/21,842` full transcriptome; `K = 4 -> 1`), the 12×12 `75 -> 3,000` UMI gradient (`168/179/168` -> `0/0/0`; `K = 3 -> 1`), and minority depth blocks/ramps/edges (`10%–49%` blocks -> `0/300`, `K = 1`), while improving mean DLPFC ARI across all 5 real sections (`0.4783 -> 0.5177`). `fit_anndata(..., normalize=False)` explicitly disables the count model.
- **Row-order permutation invariance (`canonical.py`, `geometry.py`, `svg.py`, `domains.py`):** Ordered Delaunay triangulations, Monte Carlo probes, CV splits, and sketch subsamples canonically by `(sample, coordinates, tie_key)` with gene-indexed `svd_flip`, reducing row-permutation drift to `< 6e-14` (`0` flipped SVG calls, domain `ARI = 1.0000`) across jittered, regular-grid, and distinct-cell multi-sample inputs.
- **Permanent null & invariance tests (`tests/test_solstice.py`):** Added 5 permanent tests covering depth-preserving compositional nulls, `75 -> 3,000` UMI gradients (Poisson + NB), minority depth blocks/ramps/outliers, regular-grid & distinct-cell row-order invariance, multi-sample & single-cell zero-drift count `transform()`, depth-1000 1- and 2-cell 1,000× outlier nulls, and `normalize=False` (`42/42` CPU+CUDA passing; updated the `1 UMI/bin` stripe test to a 3-seed mean ARI > 0.40 check and normalized input for the LSO-Bennett outlier test).
- **Community credit:** Thank you to [@birnayt](https://github.com/birnayt) for reporting all three issues and contributing PR #10 (superseded by this unified core fix).

## v0.7.1 — 2026-12-17

- Cross-fit exact-permutation spatial null gate with smooth soft-sphere row bounding, per-sample `var_A`, and zero-variance guard in `domains.py` (#7, @birnayt): `0/642` false `K > 1` on adversarial nulls (shuffled 250/500-spot DLPFC `9/16, 11/16 -> 0/16, 0/16`), `10/10` real tissues exact `1.000` label match, `1M × 5k` sparse auto-`K` `ARI = 0.9996` (`16.80 GB` peak RSS).

## v0.7.0 — 2026-12-17

- **Full-nuisance Harville REML & matrix-free all-gene CCC:** Exact α = 0 OLS FWL orthogonalization, full-nuisance Harville profile-REML on unprojected targets with 95% CI variance maximization, Nyquist-hybrid SPDE–DEC / 2× FFT quadrature, shift-invariant `w_het`, direct `G0` contact fields, and a matrix-free all-gene ACAT score test cutting 1M × 5k sparse default CCC peak RSS from 58.18 GB to 19.91 GB and cutting 1,600–2,500-cell smooth-GRF false positives to 1.5–2.2% (0.3% at FDR).
- **Sparse focal SVGs & streaming Welch Whittle:** Outlier-resistant leave-self-out binary-indicator Bennett focal scoring on the pole-free resolvent (19/50 vs 1/50 fused power on weak 1% → 5% sparse hotspots; 313/313 Xenium SVGs), exact sparse O(nnz log nnz) Blom RIN, per-connected-component `ker(K)` coarsest-band centering, and streaming all-tile 2D Welch Whittle with Gamma–Satterthwaite probe-variance calibration.
- **Community fixes integrated:** Per-sample centering in `DomainModel.transform()` (#6, @kvnloo), per-sample SVG standardization, Blom RIN, trace-weighting, and absent-donor Whittle skipping (#8, @birnayt), and two-pass full-tile Welch quadrant counting (#9, @birnayt), plus dimensional `h0^2 / dz` serial-section prism conductance floor.

## v0.6.0 — 2026-12-17

- **Sparse million-cell fit and matrix-free CCC:** column-chunked sparse `fit()` handles 1M × 5,000 cells in 15.6–18.5 GB, with exact 2D Delaunay up to 2M cells. CPU CCC is 9.0× faster (11.2 s per pair, from 100.4 s).
- **CCC calibration:** shared Harville profile-REML, 2× zero-padded FFT variance and continuous REML-buffered out-of-fold discovery cut smooth-field false calls with discovery on from 59–89% to 12–33%.
- **Multi-sample and serial sections:** first-class `sample_key` and anisotropic serial-section 3D DEC; MERFISH 73.7k agreement rises from 0.642 to 0.691.
- **N-invariant gene weighting:** SeqFISH Mouse Embryo rises from 0.401 to 0.434, putting SOLSTICE ahead on all 7 of 7 real tissues.
- Also: AMG-PCG preconditioner, uncapped dyadic CV ladder, automatic K up to 48, 2D Welch Nyquist grid, and Bernstein count-aware focal SVGs.
- Known tradeoff: real Xenium non-ligand–receptor decoys rise from 0/20 to 4/20 at q < 0.05 (see README Limitations).

## v0.5.1 — 2026-12-17

- Fixes collider bias and target-PC attenuation leakage in causal CCC (Issue #1 tonsil smooth-null false positives cut from 99.8% to 2.8%, 0.0% shuffled-nearest).
- Adds multiscale PSD Conley and Clifford–Richardson–Hémon spatial VIF (Xenium 167k real non-ligand–receptor decoys 3/20 → 0/20 at q; 0/20 across all 4 Visium decoy sets; 0/30 Issue #1 synthetic nulls).
- Exposes sender–receiver co-localization separately as `coloc_p_val` / `coloc_q_val`, never mixed into causal `p_val`.
- No regressions across all 7 real-tissue domain benchmarks and T1–T9.

## v0.5.0 — 2026-12-16

- Exact Wiener amplitude EB shrinkage with no losses across all 7 real-tissue benchmarks (DLPFC 151675 0.582, 151507 0.564, 151669 0.375, Slide-seqV2 0.234, SeqFISH Embryo 0.401, MERFISH cross-slice `transform()` 0.642).
- Exact spatial-null K = 1 (224/224 synthetic and real-tissue shuffles) and N-invariant automatic K from 1 to 12 (DLPFC 151673 K = 7/7, Lymph Node K = 6).
- `transform()` supports N_new ≥ 1.
- Disjoint spatial checkerboard out-of-fold CCC with a Kish/Welch Student-t sandwich, fixing Issue #1 (sd(z) 1.45 → 1.005 across 100,800 half-tests; Lymph Node decoys 0/20 at q; 168k Xenium 0/20 shuffled and 1/20 real decoys; `CXCL12→CXCR4` q = 3.5e-3).
- Upper-tail split-probe GKF SVGs; 10M cells in 480 s (ARI 0.9998).

## v0.4.0 — 2026-12-16

- Persisted fit→transform AnnData normalization.
- A single smooth dual-channel CCC instrument, smooth Wiener EB gene shrinkage and a kurtosis-regularized tied GMM (Slide-seqV2 0.187 → 0.235; DLPFC 151674 +7.9 points; 168k Xenium shuffled decoys 0/20 and real non-ligand–receptor decoys 9/20 → 3/20, with `CXCL12→CXCR4` q = 2.6e-8; 10M cells ARI 0.9998).
- 4:33 explainer video added to the README.

## v0.3.0 — 2026-12-15

- Native 2D and 3D Gabriel–Delaunay / finite-volume DEC operator, exact-null James–Stein gene shrinkage and out-of-fold spatial CV scale selection (ahead on 6/7 real tissues, including DLPFC 151669 0.330, DLPFC 151507 0.559, SeqFISH embryo 0.407).
- Calibrated single-cell Xenium CCC (1/20 shuffled decoys; recovers the `CD86→CTLA4` 12.1 µm synapse) and Visium out-of-fold program CCC (recovers `Bdnf→Ntrk2` at 0/20 decoys).
- Matrix-free randomized SVD and 10M-cell GPU scaling.

## v0.2.0 — 2026-12-15

- First release: unified spatial operator framework for domains, calibrated SVGs and causal cell–cell signaling.
