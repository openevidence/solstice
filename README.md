# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **What's new in v0.12.0:**
>
> - **Exact tile-null periodic SVGs (`tilenull.py`) & unclipped binary residuals:** Exact tile eigenvalues with saddlepoint tail cut uneven-packing periodic FPs **167 / 298 → 0 / 0** (8.2× / 25×) and 1M × 60 SVG RAM **57.2 → 38.2 GB**. Unclipped binary residuals cut binary depth SVGs **11/90 → 0/90 (0/45,000)**; equal-depth nulls hold **0/10**.
> - **Twin-calibrated automatic domain count (`resolution.py`):** Retires Gini/Kneedle via same-cell split-gain calibration against spatial twins (`CLEAR` splits flat vs. graded; 14/15 slides graded). Cuts DLPFC-7 |dK| **3.57 → 1.71** (median ARI 0.4773 → 0.5399), Open-15 |dK| **2.27 → 1.60** (PAS **0.0136 → 0.0092**), 3× thinned `151672` |dK| **6 → 0**, and 2× copy drift **2.20 → 0.20**.
> - **Matched-place multi-section efficiency (`sections.py`) & all-site scales (`canonical.py`):** Separates section chemistry from tissue anatomy (strong unequal shares + batch ARI **0.228 → 0.941**; all 8 regimes >= **0.940**; supports sparse & dense arrays), and computes spacing across every distinct site with zero random subsampling.

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.12.0) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific user tuning). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale spatial domains:** Multinomial Poisson residuals with matched-place multi-section efficiency (`sections.py`) or binary `DepthCurves`, Smooth-First Block-Krylov SVD with Bonferroni Moran's-I PC filtering, anisotropic BV smoothing, deterministic 5-start Potts-MRF EM, twin-calibrated auto-K (`resolution.py`) with per-component gating, and exact `transform()`.
- **Calibrated SVGs:** Undivided linear residuals (counts) and unclipped `DepthCurves` residuals (binary 0/1), zero-diagonal band-matched LSO 3-moment Liu-Tang-Zhang quadratic tests, 2-band focal LSO-Bennett with Rice 1-hop NNLS variance and Laplacian-residual Bernstein scaling, exact tile-null Welch spectra (`tilenull.py`), and singleton guards.
- **Automatic count resolution & validation:** Reads raw counts from `X`, `layers["counts"]`, `raw.X`, binary `{0, 1}` matrices, or dtype-verified recovery of `log1p`/linear normalized counts. `transform_anndata()` accepts raw, recovered, and binary inputs silently, rejects negative/non-finite inputs, and warns on unrecoverable continuous inputs.
- **Causal & specific CCC:** Full-N Parseval excess PSD variance guard, B = 3 disjoint composite Harville REML, dimensionless Laplace-smoothed receiver-off `U_lo`, `R_bar_pos * dom_diff` border control, canonical Gram SVD, and Cholesky/Block-CG leave-two-out precision (`spec_coloc_score`, `spec_coloc_p_val`, `spec_coloc_q_val`).

## Visual Overview

*(Plates below show v0.5.1 renders; Section B2 reports paired 5-seed v0.11.0 vs. v0.12.0 benchmarks while Sections A, B, C, and D carry v0.10.0 references.)*

### 1. Multi-Scale Spatial Domains, Non-Convex 2D/3D Geometry & 167,780-Cell Single-Cell Cancer TME

![SOLSTICE Domains, Non-Convex Geometry, and Xenium Breast Cancer TME](figures/fig1_domains_and_tme.png)

### 2. Confounder-Controlled Causal Signaling, Physical Length-Scale Recovery & Calibrated SVGs

![SOLSTICE Causal CCC, Length-Scale Recovery, and Calibrated SVGs](figures/fig2_causal_ccc_and_svgs.png)

### 3. Linear Multi-Million-Cell Scaling & Generalization Across All 7 Real Tissues

![SOLSTICE Multi-Million-Cell Scaling and Generalization](figures/fig3_scaling_and_invariance.png)

---

## Quickstart (`AnnData` & NumPy)

```bash
pip install solstice-spatial                    # pure CPU (no PyTorch required)
pip install "solstice-spatial[anndata,cuda]"    # with AnnData/Scanpy + CUDA GPU acceleration
```

```python
import scanpy as sc
from solstice import SOLSTICE

model = SOLSTICE(device="auto")      # auto-selects CUDA GPU or pure CPU; 2D, 3D, or multi-sample
model.fit_anndata(
    adata,
    sample_key="donor_id",           # optional: block-diagonal multi-sample complex + donor centering
    n_domains=None,                  # twin-calibrated auto-K up to 32 (~N/25; K=1 on spatial shuffles)
    run_svgs=True,                   # broad + focal (RIN + LSO-Bennett) + streaming Welch Whittle SVGs
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # include downstream-program matrix (untargeted pairs always run all-gene ACAT + spec_coloc)
)

# Zero-retrain projection onto an unseen slide (use a distinct section ID for unseen batches; reusing a fitted ID applies its fitted chemistry)
model.transform_anndata(adata_new_slide, sample_key="donor_id")
```

Outputs written into `adata`:

- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains.
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score.
- `adata.obsm["X_solstice"]`, `adata.obsm["X_solstice_h1"]` — sharp BV and continuous H¹ embeddings.
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`).
- `adata.uns["solstice_ccc"]` — causal signaling table (`length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, `coloc_p_val` / `coloc_q_val`, Born diagnostics, and appended `spec_coloc_score` / `spec_coloc_p_val` / `spec_coloc_q_val`).

---

## Benchmarks (v0.12.0)

Scanpy (CP10k → log1p → HVG 2,000 → PCA 50 → Leiden), Squidpy Moran's I, and LIANA CellPhoneDB run from installed packages; Banksy, SPARK-X, CellChat, and COMMOT follow published methods. Section B carries v0.10.0 GPU references; Section B2 reports freshly paired v0.11.0 vs. v0.12.0 open benchmarks.

### A. Multi-Physics Synthetic Ground-Truth Suite (T1–T9)

| Benchmark | What It Tests | Comparator Baseline | SOLSTICE v0.10.0 |
| :--- | :--- | :--- | :--- |
| **T1: Salt-and-Pepper Cortex** (4,800 cells) | 6 layers of 5 intermingled cell types, sharp borders | Banksy-style (0.5 / 0.8): ARI 0.143 / 0.136 | **ARI 0.9679** (K = 6, exact tied-GMM parity) |
| **T2: 24 Confounder Null Traps** | Layer-2 step, broader-gradient mimic, smooth AP, ReLU density | CellChat-style 18/24 (75%) · COMMOT-style OT 24/24 (100%) | **2/24 (8.3%)** at p < 0.05 · **0/24 (0.0%)** at FDR q < 0.05 |
| **T3: Curved Tumor-Stroma PDE** | Contact/short/long paracrine, variable & constitutive R, hypoxia null | Cluster methods fail hypoxia & range recovery | **varR 15/15, constR 14/15, Hypoxia 0/30 q** across 5 seeds (seed 103: 3/3 varR, 3/3 constR, 0/6 hypoxia) |
| **T4: Folded Gut Crypt Lumen** (1,347 cells) | Paracrine diffusion across 2.6 h₀ empty lumen void | Straight-line kernel: 23.6% cross-lumen spillover | **0.017% spillover**, Geodesic r = 0.9968 *(v0.7.2 ref)* |
| **T5: Zonation + Capillary + Junction** | Continuous zonation, 1-cell capillary, 3-way triple junction | Isotropic smoothing trades borders vs zonation | **Triple-Junction ARI 1.0000** (K = 3) |
| **T6a: 0.1% Focal TLS** (50,000 cells) | 50-cell hotspot in 50,000 non-uniform cells (6 true, 54 null) | SPARK-X-style 0/6 · Squidpy Moran's I 6/6 | **6/6 (100%) recall, 0/54 false calls** |
| **T6b: Nonlinear Hill (n=4) & Bistable** | Saturating Hill switch & symmetric bifurcation (3% niche) | Linear interaction misses zero-mean bistability | **Hill p = 4.3×10⁻¹², Bistable p = 5.4×10⁻¹⁷, Null FPR 0/6 q** (0/6 p CPU; 2/6 p GPU s106) |
| **T7: Invariance & `transform()`** | 1000× rescaling + 37° rotation + unseen 3×-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI 0.9990** (GT 0.9616), **Unseen 3×-density ARI 0.9334** |
| **T8a: Periodic / Striated SVGs** | 6 oriented periodic genes + 54 null genes | SPARK-X-style 0/6 · Squidpy Moran's I 4/6 | **6/6 (100%) recall, 0/54** at q < 0.05 |
| **T9: Native 3D Hollow-Cleft Organoid** (5,111 cells) | 3D tetrahedral DEC, cavity no-flux, z-layers, 3D focal SVGs | 2D tools cannot separate z-layers or block cavities | **3D z-Layer ARI 0.999, Spillover 0.0005%, Focal 3/3, Sparse Null 1/30** (N = 1,483: 0/30) |

### B. Real Public Benchmarks (Development & 5 External Held-Out Datasets)

SOLSTICE v0.10.0 leads tested comparators on **6 of 7** real-tissue domain datasets (matching v0.8.0 fixed-K ARI across all 5 DLPFC slides and SeqFISH while curing Visium lymph-node auto-K over-splitting; Visium brain labels remain identical at K = 9).

On Xenium Breast Cancer across 3 seeds, `CXCL12->CXCR4` hits **p = 0.0039–0.0084** (q = 0.0118–0.0252 within-canonical on 3/3 seeds), unrelated pairs drop **39/240 (16.2%) → 10/240 (4.2%)** at p < 0.05 (**9/240 → 1/240** at q < 0.05), and adjacent border controls drop **4/4 → 2–3/4**.

| Dataset (Split) | Cells / Spots | Scanpy + Leiden (u / s) | Banksy-style | SOLSTICE v0.10.0 | Runtime (GPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Human DLPFC 151673 (Dev, K=7) | 3,611 | 0.220 / 0.229 | 0.304 | **ARI 0.5562** (v0.8.0: 0.5562) | 6.09 s |
| Human DLPFC 151674 (Dev, K=7) | 3,635 | 0.245 / 0.205 | 0.282 | **ARI 0.6387** (v0.8.0: 0.6387) | 6.38 s |
| Human DLPFC 151675 (Dev, K=7) | 3,566 | 0.205 / 0.215 | 0.332 | **ARI 0.6180** (v0.8.0: 0.6180) | 5.77 s |
| DLPFC Cross-Slide `transform()` (151673 → 74 / 75) | 3,635 / 3,566 | — | — | **ARI 0.5620 / 0.5821** (v0.8.0: 0.5620 / 0.5821) | 0.84 / 0.65 s (CPU) |
| MERFISH Hypothalamus (Dev, 12 serial slices) | 73,655 | — | — | `serial_section_dec_3d`; slice 5→6 ARI 0.6908 / NMI 0.7643 *(v0.7.2 ref)* | 6.97 s *(ref)* |
| Slide-seqV2 Hippocampus (Dev, `fit_anndata`) | 41,786 | 0.197 | 0.213 (λ=0.5) | **ARI 0.1407** (v0.7.3: 0.1232; 3-seed pair ARI 0.9928) | 15.36 s |
| Visium Mouse Brain (Dev, 32,285 genes; 1,500 HVGs) | 2,695 | — | — | **Decoys 0/20**; paired 8-pair CCC AUROC **0.5813** (v0.8.0: 0.5188; K = 9, PAS 0.0367) | 15.8 s |
| **Held-Out 1:** Human DLPFC 151507 (Donor 1, K=7) | 4,221 | 0.176 / 0.204 | 0.337 | **ARI 0.5770** (v0.8.0: 0.5770) | 7.34 s |
| **Held-Out 2:** Human DLPFC 151669 (Donor 2, K=5) | 3,636 | 0.204 / 0.205 | 0.281 | **ARI 0.3560** (v0.8.0: 0.3560) | 6.05 s |
| **Held-Out 3:** SeqFISH Mouse Embryo (351 genes, K=15) | 19,416 | 0.399 | 0.339 (λ=0.5) | **ARI 0.4332** (v0.7.3: 0.4330; 351/351 SVGs) | 1.88 s |
| **Held-Out 4:** Visium Human Lymph Node (36,601 genes) | 4,035 | — | — | **K = 9 (PAS 0.1926 vs. 0.3006)**; **Decoys 0/20** (5/5, 0/27 q-flips; no pair reaches q < 0.05 in 27-pair family); raw-fit `CCL21` p **0.0051–0.0286** (v0.8.0: 0.0255–0.1463); CPU shuf 1.82×10⁻¹¹ | 24.4 s |
| **Held-Out 5:** 10x Xenium Breast Cancer Rep1 (313 genes, K=10) | 167,780 | — | — | **313/313 SVGs** (128.2 s vs. 131.8 s in v0.8.0); **CCC (3 seeds): `CXCL12->CXCR4` p 0.0039–0.0084 (3/3); unrelated 10/240 (4.2%) p < 0.05, 1/240 q < 0.05; adj 2–3/4** | 128.17 s (SVGs) |

### B2. 15-Dataset Open Benchmark (v0.12.0 vs. v0.11.0, v0.10.0 and Incumbents)

Across 15 annotated open datasets (7 human DLPFC Visium + 8 SDMBench imaging platforms, paired 5-seed L4 GPU runs), SOLSTICE v0.12.0 holds fixed-K mean ARI at **0.6360** (14/15 slides bit-identical to v0.11.0's 0.6365; `osmFISH` shifts -0.0075 under all-site spacing) with 30/30 exact CPU == GPU parity and 0.0% domain seed flips.

Replacing Gini/Kneedle with `resolution.py` lifts Open-15 auto-K mean ARI 0.6023 → **0.6066**, lifts DLPFC-7 median 0.4773 → 0.5399 (+6.3 pp), cuts DLPFC-7 |dK| **3.57 → 1.71** and Open-15 |dK| **2.27 → 1.60** (context: constant K = 6 scores 1.27 and K = 5 or 7 scores 1.47; v0.12.0 returns K in 4–6 and uses the graded `CLEAR` path on 14/15 slides).

| Method | All-15 Median ARI (Mean) | DLPFC-7 Median ARI (Mean) | SDMBench-8 Median ARI (Mean) |
| :--- | :---: | :---: | :---: |
| **SOLSTICE 0.12.0 (fixed-K, 5-seed)** | **0.5817** (**0.6360**) | **0.5321** (**0.5649**) | 0.6617 (**0.6982**) |
| **SOLSTICE 0.12.0 (auto-K, 5-seed)** | 0.5922 (**0.6066**) | 0.5399 (0.5123) | 0.6546 (0.6891) |
| SOLSTICE 0.11.0 (fixed-K, 5-seed) | 0.5817 (0.6365) | 0.5321 (0.5649) | 0.6617 (0.6991) |
| SOLSTICE 0.11.0 (auto-K, 5-seed) | **0.6101** (0.6023) | 0.4773 (0.4962) | **0.6640** (**0.6952**) |
| SOLSTICE 0.10.0 (fixed-K, 5-seed) | 0.5765 (0.5853) | 0.5084 (0.4830) | **0.6864** (0.6748) |
| SOLSTICE 0.10.0 (auto-K, 5-seed) | 0.5751 (0.5744) | 0.5390 (**0.5522**) | 0.6077 (0.5937) |
| SOLSTICE 0.8.0 (fixed-K) | 0.5765 (0.5846) | 0.5084 | 0.6812 |
| SOLSTICE 0.8.0 (auto-K) | 0.5598 (0.5663) | **0.5598** | 0.5994 |
| STAGATE_pyG (1000 ep) | 0.4882 (0.4837) | 0.5170 | 0.3976 |
| Banksy_py 0.0.7 | 0.4774 (0.4680) | 0.4128 | 0.5816 |
| GraphST 1.1.1 | 0.4390 (0.4326) | 0.4675 | 0.3849 |
| BayesSpace 1.20.2 (Visium) | 0.4031 (0.4264) | 0.4031 | — |
| SpaGCN 1.2.7 (14/15) | 0.2684 (0.2424) | 0.2852 | 0.2516 |
| Scanpy + Leiden (unscaled) | 0.1767 (0.1728) | 0.1805 | 0.1707 |
| Scanpy + Leiden (scaled) | 0.1374 (0.1284) | 0.1221 | 0.1454 |

- **Uneven packing & depth nulls (`tilenull.py` + unclipped `DepthCurves`):** Uneven-packing periodic FPs drop **167 / 14 / 298 → 0 / 1 / 0** (8.2× / 4× / 25×), Slide-seqV2 39k `p < 0.05` drops **134 → 44** (0 `q < 0.05`), synthetic equal-depth nulls hold **0/10** counts & **0/10** binary (shallow-filtered shuffled `151508`: 20 genes, same as v0.11.0), and binary depth SVGs drop **11/90 → 0/90**.
- **Multi-section uneven anatomy (`sections.py`):** Across all 8 unequal-layer multi-section regimes (batch sd = 0.0 and 0.5), fixed-K and auto-K reach **0.940–1.000 ARI** (strong imbalance + sd 0.5 batch jumps **0.228 → 0.941** fK and **0.480 → 0.941** aK); dense NumPy inputs match sparse CSR bit-for-bit.
- **Large-N scaling & stability:** 1M × 60 SVG host RAM drops **57.2 → 38.2 GB** (303.3 → 293.8 s); 300k 20×-dense K = 20 ARI rises **0.8765 → 0.8916** (117.5 → 113.6 s); 1M × 100g wall drops 252.7 → **247.0 s**; 3× half-thinned `151672` |dK| drops **6 → 0** (ARI **0.6245 → 0.7408**); 2× copy drift drops **2.20 → 0.20**.
- **Honest v0.12.0 auto-K trades:** All-15 auto-K median shifts 0.6101 → 0.5922 (`baristaseq_s3` 0.707 → 0.534 [under-split K = 7 → 4 vs. true 6], `dlpfc_151508` 0.425 → 0.325, `starmap_by3_1k` 0.621 → 0.558, `dlpfc_151676` 0.569 → 0.540, `osmFISH` 0.607 → 0.592 [K = 9 → 6 vs. true 11]).
- **Honest v0.12.0 runtime & SVG trades:** Open-15 fixed-K GPU wall shifts 119.1 → 132.9 s (+3.2% excluding one fast 80.6 s v0.11.0 seed); DLPFC-4 SVG mean wall shifts 49.7 → 54.4 s (+9.5%); count depth SVGs shift 0/90 → 1/90; `bz14` SVG CPU/GPU differs on 1 tie (`Cdh13`, q = 0.050005 vs. 0.049996).

### C. Smooth-GRF CCC Null Calibration (v0.10.0 / v0.9.0 vs. v0.8.0 & v0.7.3)

Across smooth Matérn-3/2 random fields (`G = 50`, auto-K), SOLSTICE's full-N excess PSD variance guard, B = 3 composite Harville REML, and Laplace-smoothed `U_lo` eliminate large-N false calls:

| Null Regime | SOLSTICE v0.7.3 (live paired) | SOLSTICE v0.8.0 (live paired) | SOLSTICE v0.10.0 (v0.9.0) |
| :--- | :---: | :---: | :---: |
| Matérn-3/2 GRF (ℓ = 30–120, 2,500 spots, 60 pairs) | 0–4/60 p · 0–1/60 q *(v0.7.2)* | 0/60 p · 0/60 q | **0/60 p · 0/60 q** |
| Matérn-3/2 GRF (ℓ = 60 grid, 16,129 spots, 5 seeds × 3 reps = 300 pairs) | 28/300 p · 12/300 q | 1/300 p · 0/300 q *(0/300 spec)* | **11/300 p · 0/300 q** *(0/300 spec)* |
| Matérn-3/2 GRF (ℓ = 60 grid, 65,536 spots, 5 direct seeds = 100 pairs) | 45/100 p · 39/100 q | 1/100 p · 0/100 q *(K = 16–23)* | **0/100 p · 0/100 q** *(0/100 spec; K = 11–18)* |

### D. Null Calibration, Invariance & Scaling Summary (v0.10.0)

| Verification Class | SOLSTICE v0.9.0 | SOLSTICE v0.10.0 |
| :--- | :--- | :--- |
| **Depth & zero-inflated nulls** (eval pack ZI 10/30/60%, 8k uniform 70% ZI, 40k & 102.4k grad/block, 55k grad, S1, sharp minority) | ZI 0/0/0; 8k ZI 0/200; 40k grad 0–3, blk 0; 102.4k grad 1, blk 0; 55k 0/250; S1 0; sharp 0 | **ZI 0/0/0; 8k ZI 0/200 (K = 1, 3/3); 40k grad 0–3, blk 0/300; 102.4k grad 1, blk 0; 55k 0/250 (K = 1); S1 0/1,000; sharp 0/400** |
| **Compositional & dense-marker SVGs** (S4 unbalanced at <= 5 counts/gene, S4 balanced, 60%-marker 4-quad) | S4 unbal 0–1/180 (20/20 true); S4 bal 0/180 (98.6%); 60% 5/400 (1.25%) | **S4 unbal 0–1/180 (20/20 true); S4 bal 0/180 (98.6%); 60% 5/400 (1.25%)** |
| **Binary 0/1 & recovered inputs** (DLPFC 151508 Poisson-redraw & thin-block as 0/1 or CP10k+log1p) | 0/1 cloglog: 0/500 (K = 1) redraw, 0–1/500 thin-block (12-draw med K = 5, max 7); CP10k+log1p: 0/500 | **0/1 cloglog: 0/500 (K = 1) redraw, 0–1/500 thin-block (12-draw med K = 5, max 7; see Limitations); CP10k+log1p: 0/500** |
| **Shuffle, duplicate-coord & role-swap** (eval pack col/row; dup-coord; CCC row-shuffle & role-swap) | exact dup 18/18 (1/162 FP); LN CPU shuf 1.82×10⁻¹¹; 3×-thin X_solstice AUC 0.9839 | **exact dup 18/18 (1/162 FP); 300×12 islets & organoids exact; LN CPU shuf 1.82×10⁻¹¹; 3×-thin X_solstice AUC 0.5057** |
| **5-seed & CCC stability** (DLPFC 151508, 151673, BZ14, Kuppe, Slide-seqV2; Visium LN 5-seed & Xenium 80p 3-seed CCC) | SVGs 1.0–3.2% (dom ARI 1.0); Slide-seq 0.9928; LN CCC 0/27 GPU flips; Xenium 80p 1/80 (1.25%) q-flips | **SVGs 1.0–3.2% (dom ARI 1.0); Slide-seq 0.9928; LN CCC 0/27 GPU flips (1/7 CPU, 0/20 dec); Xenium 80p 1/80 (1.25%) q-flips** |
| **Structureless, skewed-panel & fragments** (160k × 20g 10× grad; 1k–120k struct; 120k × 30g 10s; 5k Gauss; 25×40 & 100×10 frags) | 160k × 20g 5/5 K = 1; 120k max K = 10 (GPU ref; 10/10 K = 1 CPU); 25×40, 2×400, 100×10 K = 1; 20×35 2/20 (3/3 CPU) | **160k × 20g K = 1; 120k max K = 10 (GPU ref; 10/10 K = 1 CPU); 5k Gauss 5/250; 25×40, 2×400, 100×10 K = 1; 20×35 2/20 (3/3 CPU)** |
| **Weak focal power & full-transcriptome CPU** (r = 5 disk 120 UMI 12 reps; 24-seed 0.6-rate; 55k Gauss; DLPFC 33.5k 8t & 3-shuf) | Weak disk 47/120 (24-seed 26/240); 55k 3-seed 71.0 s (K = 1); 33.5k 8t 385.6 s (1,886 SVGs); 3-shuf [3, 0, 0] | **Weak disk 47/120 (24-seed 26/240); 55k 3-seed 72.9 s (level, K = 1); 33.5k 8t 382.7 s (level, 1,886 SVGs); 3-shuf [3, 0, 0] (K = 1)** |

---

## Limitations & Tradeoffs

- **Thin synthetic layers & small niches:** Pre-smoothing (`lam_aniso = 2.5 * lam_star`) blurs thin synthetic layers (2-cell: 0.097 fK / 0.081 aK; 20-cell niche: 0.186 / 0.049; 40-cell: 0.400 fK / 0.155 aK). Under `resolution.py`, 80-cell niche aK rises 0.714 → 0.969 and 3-cell layer in 40k cells rises 0.029 → 0.719.
- **Per-region scores on Open-15:** Per-slide mean region F1 rises 0.715 → 0.741 (91-region mean 0.711 → 0.726), while individual regions can still drop (e.g., `osmFISH` internal capsule 0.731 → 0.279).
- **Many small same-layer sections & skewed panels:** Comparing sections on one shared origin rather than per-section means trades a small dip on many same-layer sections (100×400: 0.948 → 0.931 sd 0.3, 0.949 → 0.939 no batch; 300×225: 0.914 → 0.882) for the +71.3 pp unequal-anatomy gain. If 5 genes hold ~30% of one section's counts, auto-K ARI can drop 1.000 → 0.927.
- **Section names in `transform(samples=...)`:** Reusing a fitted section name applies that section's fitted chemistry without re-centering; pass a distinct name for unseen batches.
- **Depth nulls & shallow-spot filtering:** Across 9 mixed-size depth laws (90 runs), counts hold **3/90 domains** & **1/90 SVGs**; binary 0/1 holds **6/90 domains** & **0/90 SVGs (0/45,000)** (0/1 ramps: 1–3/10 domains). Synthetic equal-depth holds **0/10** counts & **0/10** binary, but shallow-filtered shuffled `151508` gives **20** false SVGs (same as v0.11.0).
- **SVG false-call limits & compositional shifts:** Shuffled `dlpfc_151672` (15 draws at 100/50/20% counts) still yields **251 false focal SVGs across 14/15 runs** (up to 400 on other seeds, same as v0.11.0); marginal `p_global` is not calibrated alone on rare/outlier genes. Mild compositional shifts (10/60 genes doubling in half of 1M cells) call **37/50** null genes (vs. 36/50 in v0.11.0).
- **SVG seed flips & broad power:** 5-seed SVG call flips are **20.9% (`bz9`), 18.8% (`bz14`), 12.3% (`bz5`), and 6.3% (`dlpfc_151508`)** (higher than v0.10.0's 1.0–3.2%), and broad power remains below v0.10.0 (`disk80` 67, binary 36).
- **Multi-slide SVGs, near-duplicate coordinates & CCC:** Multi-slide SVGs share one pooled spacing (`dec.h0`). Coordinates offset by 1e-9 sit **above** the 1e-12 floor (vs. v0.11.0's 1e-8 floor), so 1e-9 becomes the spacing and can over-split auto-K. In `ccc.py`, collinear receptors and tiny expression scales remain edge limits.
- **Torn fragments & disconnected regions:** Without `sample_key`, 20×49 fragments collapse per component (same as v0.11.0; `12×60` rises 0.274 → 0.793); with `sample_key`, `20×49` dips 0.822 → 0.789 (200g) / 0.780 → 0.734 (300g). Shuffled `dlpfc_151672` beside real tissue holds 1 noise label (total domains 10–11 vs. 6 alone); shuffled `osmFISH` holds 4 noise labels (down from 5).
- **Auto-K paths & open constants (21 tracked):** `resolution.py` splits into flat vs. graded paths via `CLEAR` (`count_info_["exact"]`; 14/15 open slides take graded) using a fixed internal stream (0 user-seed flips across 75 refits). Retiring Gini/Kneedle while adding `READ_RANGE` and `FOREST` yields **21** code-verified open constant groups tracked below.

<details>
<summary><b>Code-Verified Open Constants & Scaling Reference (v0.12.0, 21 Open Targets)</b></summary>

- **Carried CCC (`ccc.py`, 2 open; Gini/Kneedle auto-K cliff retired in v0.12.0):** `w_het` (`ccc.py:1916`, gate 0.01, exponents 2 & 4); `w_lo` (`ccc.py:1945`, Laplace weight 1.0).
- **Domains (`domains.py`, 13 open; exact `v0.12.0` line numbers; `lam_aniso` and `tensor_weight` re-measured on `v0.12.0`, other 11 carried from `v0.11.0`):**
  - `lam_aniso = 2.5 * lam_star` (`domains.py:2630, 2999`): Cliff (-0.052 / -0.033 fK, -0.046 / -0.034 aK, 4 and 1 of 15 K shifts).
  - `tensor_weight = 1.5` (`domains.py:2657`): Cliff (+0.034 / -0.081 fK, +0.006 / -0.056 aK, 0 and 0 of 15 K shifts).
  - `lam_tensor = max(2.5 h0, 1.5 lam_star)` (`domains.py:2626, 2995`): Cliff.
  - `smooth_first_length = lam_star` (`domains.py:2596`): Cliff.
  - Sensitive K (9): `tensor_dirs = 4` (`:1162`), `energy_cut = 0.90` (`:2462`), `r_sf_cap = 18` (`:2462`), `edge_thresh = 4.0` (`:2497`), `w_aniso_floor = 0.04` (`:1135`), `kappa_clip = 100.0` (`:1123`), `cov_shrink = 0.20` (`:2674`), `overdisp_cap = 2.0` (`:733`), `moran_z_crit_mult = 1.0` (`:2472`, Bonferroni-derived `z_crit`).
- **Auto-K resolution (`resolution.py`, 2 open + 2 flat):**
  - `READ_RANGE = 16.0` (`resolution.py:26`): Open cliff (`8 / 32` moves K on 10 and 10 of 15 slides, +0.003 / +0.016 aK, |dK| 2.27 / 1.60).
  - `FOREST` leaf range `32–64` (`resolution.py:29`): Open sensitive K (`16–32 / 64–128` moves K on 7 and 3 of 15 slides, +0.012 / +0.004 aK).
  - *(Swept flat: `CLEAR = 3.0` [`resolution.py:27`, 1 and 0 of 15 K shifts]; `MAX_TWINS = 64` [`resolution.py:28`, 0 and 0 of 15 K shifts].)*
- **SVGs (`svg.py`, 4 open):** `focal_bands = 2` (`:807`), `bernstein_scale = 1.0` (`:890`), `broad_bands = 4` (`:527`), `variance_form = 0.5 * (U2 * v_lso + v_lso^2)` (`:958, 1015`).
- **Multi-section (`sections.py`, 6 constants):** `WIDTH = 1.6` (`:27`), `CUT = 3.5` (`:28`), `DIRECTIONS = 24` (`:29`), `RANK = 64` (`:30`), `MAX_WINDOWS = 2048` (`:31`), `MAX_TOTAL = 16384` (`:32`). Halving `WIDTH`/`CUT`/`DIRECTIONS` moved 21-tissue mean ARI -0.009 / -0.011 / -0.012 (one tissue 0.96 → 0.71; fresh 30-tissue +0.001 / +0.001 / -0.003; others <= 0.002).
- **Other fixed constants & solvers:** Swept flat: Potts `beta` clamp `[1.5, 8.0]`. Unswept fixed: 32-cell per-component gate floor; `tilenull.py` 3-node Gauss rule above 32 tiles & 24 leading frequencies. Exact all-site spacing (`_site_scales`); exact float64 LU for N <= 10,000 (2D) or 3,000 (3D).

</details>

---

## Changelog & Citation

See [CHANGELOG.md](CHANGELOG.md) for the full release history. If you use SOLSTICE, please cite `CITATION.cff`:

```bibtex
@software{tarashansky2026solstice,
  author = {Tarashansky, Alexander},
  title = {SOLSTICE: Spatial Operator Learning for Signaling, Tissue Interfaces, and Cellular Ecosystems},
  year = {2026},
  publisher = {OpenEvidence},
  url = {https://github.com/openevidence/solstice}
}
```

## License

MIT License — see [LICENSE](LICENSE).
