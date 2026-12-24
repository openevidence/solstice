# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **What's new in v0.11.0:**
>
> - **Smooth-First domains & deterministic Potts-MRF EM:** Smooth-First Block-Krylov SVD, Moran's-I PC filtering, anisotropic BV smoothing, and 5-start deterministic Potts EM lift Open-15 fixed-K mean ARI 0.5853 → **0.6365** (+5.1 pp; DLPFC-7 0.4830 → **0.5649**; PAS 2.8× lower) with 30/30 CPU == GPU parity and 0.0% seed flips.
> - **Depth-invariant SVGs & binary depth curves (`depth.py`):** Undivided residuals with 3-moment LTZ tests, 2-band focal LSO-Bennett, Welch Whittle spectra, and binary depth curves cut mixed-size count false SVGs 35/90 → **0/90 (0/45,000)** and binary 81/90 → **11/90**, while lifting 12-cell islet recall 152 → **174/200**.
> - **Per-component spatial null gating:** Disconnected unlabelled spatial components (>= 32 cells) under auto-K are tested individually against the cross-fit spatial null gate, preventing a pure-noise copy beside real tissue from splitting while preserving `transform()` parity.

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.11.0) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific user tuning). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale spatial domains:** Multinomial Poisson residuals (or between-place `DepthCurves` on binary 0/1), Smooth-First Block-Krylov SVD with Bonferroni Moran's-I noise-PC filtering, anisotropic structure-tensor BV smoothing, deterministic 5-start Potts-MRF EM, Gini-concavity auto-K with per-component gating, and exact zero-drift `transform()`.
- **Calibrated SVGs:** Undivided linear residuals (counts) and `DepthCurves` residuals (binary 0/1), zero-diagonal band-matched LSO 3-moment Liu-Tang-Zhang quadratic tests, 2-band focal LSO-Bennett with Rice 1-hop NNLS variance and Laplacian-residual Bernstein scaling, heteroscedastic Welch-Satterthwaite Whittle spectra, and singleton guards.
- **Automatic count resolution & validation:** Reads raw counts from `X`, `layers["counts"]`, `raw.X`, binary `{0, 1}` matrices, or dtype-verified recovery of `log1p`/linear normalized counts. `transform_anndata()` accepts raw, recovered, and binary inputs silently, rejects negative/non-finite inputs, and warns on unrecoverable continuous inputs.
- **Causal & specific CCC:** Full-N Parseval excess PSD variance guard, B = 3 disjoint composite Harville REML, dimensionless Laplace-smoothed receiver-off `U_lo`, `R_bar_pos * dom_diff` border control, canonical Gram SVD, and Cholesky/Block-CG leave-two-out precision (`spec_coloc_score`, `spec_coloc_p_val`, `spec_coloc_q_val`).

## Visual Overview

*(Plates below show v0.5.1 renders; Section B2 reports paired 5-seed v0.10.0 vs. v0.11.0 benchmarks while Sections A, B, C, and D carry v0.10.0 references.)*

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
    n_domains=None,                  # self-extending auto-K up to 48 (returns K=1 on spatial shuffles)
    run_svgs=True,                   # broad + focal (RIN + LSO-Bennett) + streaming Welch Whittle SVGs
    lr_pairs=[("CXCL12", "CXCR4"), ("CD86", "CTLA4")],
    prior_free=True,                 # include downstream-program matrix (untargeted pairs always run all-gene ACAT + spec_coloc)
)

# Zero-retrain, zero-drift projection onto an unseen slide (supports N_new >= 1)
model.transform_anndata(adata_new_slide, sample_key="donor_id")
```

Outputs written into `adata`:

- `adata.obs["solstice_domain"]` — sharp multi-scale spatial domains.
- `adata.obs["solstice_niche_score"]` — focal micro-niche / thin-filament disharmony score.
- `adata.obsm["X_solstice"]`, `adata.obsm["X_solstice_h1"]` — sharp BV and continuous H¹ embeddings.
- `adata.var["solstice_svg_qval"]`, `adata.var["solstice_svg_category"]` — FDR and dominant geometric pillar (`domain_gradient`, `focal_hotspot`, `periodic_striated`).
- `adata.uns["solstice_ccc"]` — causal signaling table (`length_scale`, `length_scale_h0`, `signaling_mode`, `w_het`, causal `p_val` / `q_val`, `coloc_p_val` / `coloc_q_val`, Born diagnostics, and appended `spec_coloc_score` / `spec_coloc_p_val` / `spec_coloc_q_val`).

---

## Benchmarks (v0.11.0)

Scanpy (CP10k → log1p → HVG 2,000 → PCA 50 → Leiden), Squidpy Moran's I, and LIANA CellPhoneDB run from installed packages; Banksy, SPARK-X, CellChat, and COMMOT follow published methods. Section B carries v0.10.0 GPU references; Section B2 reports freshly paired v0.10.0 vs. v0.11.0 open benchmarks.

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

### B2. 15-Dataset Open Benchmark (v0.11.0 vs. v0.10.0 and Incumbents)

Across 15 annotated open datasets (7 human DLPFC Visium + 8 SDMBench imaging platforms, paired 5-seed L4 GPU runs), SOLSTICE v0.11.0 lifts fixed-K mean ARI from 0.5853 to **0.6365** (+5.1 pp; median 0.5765 → **0.5817**) and cuts PAS spatial disorder 2.8× from 0.0343 to **0.0121** (BANKSY 0.0229, STAGATE 0.1267).

Auto-K mean ARI rises from 0.5744 to **0.6023** (median 0.5751 → **0.6101**), with **0.0% domain label flips** across 5 seeds and **30/30 exact CPU == GPU agreement**. Across the 15 open slides, per-slide mean region F1 rises 0.715 → **0.741** (mean across all 91 regions rises 0.711 → **0.726**; regions under 250 cells rise 0.662 → **0.694**).

| Method | All-15 Median ARI (Mean) | DLPFC-7 Median ARI (Mean) | SDMBench-8 Median ARI (Mean) |
| :--- | :---: | :---: | :---: |
| **SOLSTICE 0.11.0 (fixed-K, 5-seed)** | **0.5817** (**0.6365**) | **0.5321** (**0.5649**) | 0.6617 (**0.6991**) |
| **SOLSTICE 0.11.0 (auto-K, 5-seed)** | **0.6101** (**0.6023**) | 0.4773 (0.4962) | **0.6640** (**0.6952**) |
| SOLSTICE 0.10.0 (fixed-K, 5-seed) | 0.5765 (0.5853) | 0.5084 (0.4830) | **0.6864** (0.6748) |
| SOLSTICE 0.10.0 (auto-K, 5-seed) | 0.5751 (0.5744) | 0.5390 (0.5522) | 0.6077 (0.5937) |
| SOLSTICE 0.8.0 (fixed-K) | 0.5765 (0.5846) | 0.5084 | 0.6812 |
| SOLSTICE 0.8.0 (auto-K) | 0.5598 (0.5663) | **0.5598** | 0.5994 |
| SOLSTICE 0.7.3 (fixed-K) | 0.5386 (0.5849) | 0.5138 | 0.6812 |
| SOLSTICE 0.7.3 (auto-K) | 0.5581 (0.5500) | 0.5581 | 0.6042 |
| SOLSTICE 0.7.2 (fixed-K) | 0.5413 (0.5744) | 0.4970 | 0.6480 |
| SOLSTICE 0.7.2 (auto-K) | 0.5450 (0.5643) | 0.5372 | 0.6421 |
| STAGATE_pyG (1000 ep) | 0.4882 (0.4837) | **0.5170** | 0.3976 |
| Banksy_py 0.0.7 | 0.4774 (0.4680) | 0.4128 | 0.5816 |
| GraphST 1.1.1 | 0.4390 (0.4326) | 0.4675 | 0.3849 |
| BayesSpace 1.20.2 (Visium) | 0.4031 (0.4264) | 0.4031 | — |
| SpaGCN 1.2.7 (14/15) | 0.2684 (0.2424) | 0.2852 | 0.2516 |
| Scanpy + Leiden (unscaled) | 0.1767 (0.1728) | 0.1805 | 0.1707 |
| Scanpy + Leiden (scaled) | 0.1374 (0.1284) | 0.1221 | 0.1454 |

- **SVG focal gains & 39k speed:** On 20-rep focal suites, 12-cell 60× islet recall rises 152 → **174/200** (1/5,000 FP; fresh draws 159 → 175/200), stripes rise 94 → **102/200**, and 39k Slide-seqV2 runtime drops 4.2× (298.0 → **71.8 s**, 0/2,000 nulls).
- **Broad SVG power tradeoff:** In trade for depth-null calibration, stronger 120× islets dip 196 → 183, 5 islets dip 180 → 156, and broad patterns dip: 80-cell disc 88 → 67 (binary 68 → 36), 150-cell 100 → 78, 300-cell 84 → 64, gradient 110 → 91, and half-slide 65 → 54.
- **DLPFC SVGs & specific CCC:** Across 4 DLPFC slides (`151508`, `151509`, `151672`, `151676`), `focal_hotspot` calls shift 15/136/70/35 → 28/179/114/32, total called genes drop 13–22%, mean AUROC shifts 0.9363 → 0.9278, and top-decile recall shifts 0.7470 → 0.6939 (-1 to -7 pp). Carried v0.10.0 `spec_coloc` holds 0.9930 AUROC on DLPFC and 0.8975 on STARmap (0/400 nulls).
- **Per-slide fixed-K & auto-K trades:** 10 of 15 open fixed-K slides gain up to +30.3 pp (`dlpfc_151671` 0.5372 → 0.8401, `151670` 0.3155 → 0.5321, `starmap_bz9` 0.4446 → 0.6326), while 5 dip (`osmfish` 0.6818 → 0.5460, `baristaseq_s1` 0.7099 → 0.6260, `s3` 0.6513 → 0.5817, `151509` 0.4439 → 0.4023, `151508` 0.5084 → 0.5070).
- **Auto-K, thinning & large-N scaling:** Imaging-8 auto-K mean ARI rises +10.2 pp (0.5937 → 0.6952), while DLPFC-7 auto-K mean dips 0.5522 → 0.4962 (median 0.5390 → 0.4773; |dK| 1.29 → 3.57) and 3× half-thinned `151672` shifts |dK| by 6 (ARI 0.6245 vs. 0.9146; batch AUROC 0.5133). Open-15 fixed-K GPU wall rises 97.9 → 128.2 s (+31%) and peak RSS 5,051 → 5,360 MB (+6.1%).
- **1M-cell & 300k-dense GPU scaling:** At 1M cells (K = 4), ARI holds 0.9989 (v0.10.0: 0.9992); 40-gene VRAM drops 5.71 → 5.33 GB (wall 122.4 → 208.3 s), while 100-gene VRAM rises 6.16 → 6.94 GB (host RSS 14.8 → 16.4 GB, wall 140.9 → 229.5 s). On 300k 20×-dense K = 20, ARI jumps **0.3037 → 0.8765** (+57.3 pp; VRAM 2.03 → 2.24 GB, wall 41.3 → 111.0 s).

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

- **Thin synthetic layers & small niches (fixed-K & auto-K):** Pre-smoothing (`lam_aniso = 2.5 * lam_star`) blurs thin synthetic structures. At 2,025 cells (6 draws), F1 drops on 2-cell layers (0.976 → 0.097 fK / 0.081 aK), 3-cell layers (0.965 → 0.627), 20-cell niches (0.996 → 0.186 fK / 0.049 aK), and 40-cell niches (0.990 → 0.400 fK / 0.092 aK; 80-cell auto-K 0.986 → 0.714).
- **Larger-tissue small structures:** The same smoothing loss holds at larger N: an 80-cell niche in 8,100 cells drops 0.985 → 0.182 fK (0.053 aK); a 150-cell niche in 40,000 cells drops 0.996 → 0.589 fK (0.021 aK); and a 3-cell layer in 40,000 cells shifts 0.995 → 0.917 fK (0.044 aK).
- **Real Open-15 regions:** Per-slide mean region F1 rises 0.715 → 0.741 (91-region mean 0.711 → 0.726; < 250-cell regions 0.662 → 0.694). Individual small and larger regions can still drop sharply: osmFISH internal capsule (106 cells: 0.731 → 0.279), L2-3 lateral (254 cells: 0.837 → 0.444), and 151509 L5 (363 cells: 0.709 → 0.392); 16/91 fall and 16/91 rise by > 0.1.
- **Mixed-size depth nulls (counts):** Across 9 synthetic mixed-size depth laws (90 runs / 45,000 genes), count false domains drop 14/90 → **3/90** and count false SVGs drop 35/90 (1,372 genes) → **0/90 (0/45,000)**.
- **Mixed-size depth nulls (binary 0/1):** Binary false domains drop 49/90 → **6/90** and false SVGs drop 81/90 (3,005 genes) → **11/90 (20/45,000)**. Smooth ramps on 0/1 matrices still trigger false domain calls (1/10 plain 10×, 2/10 2× mild ramp, 3/10 10× mixed-size); pass raw counts whenever available.
- **Awkward nulls & shuffled `dlpfc_151672`:** Across 15 awkward null designs, false calls drop 640 → **8** (counts) and 511 → **4** (binary). On 15 paired shuffled+thinned draws of skewed `dlpfc_151672`, false SVGs rise 200 → 251 (max 43 vs. 31/run), while 4 other real tissues stay at 0–1/9 runs (0/45 false domains overall).
- **SVG seed-flip variance:** Five-seed SVG call flips increase on STARmap `bz9` (4/60 → 14/67), `bz14` (2/55 → 12/64), and `dlpfc_151508` (5.0% → 6.6%; `bz5` unchanged at 12.3%), while row/column shuffle and CPU/GPU SVG changes remain 0.
- **Compositional exposure & multi-slide spacing (SVGs):** Strong one-sided compositional shifts (45% of genes rising 4×) still induce partial offset in global SVG tests. Multi-slide SVGs share one pooled spacing (`dec.h0`), so rescale slides to a common spot spacing before pooling.
- **Uneven cell packing (SVGs):** An 8.2× squeezed half-slide density step yields 167/1,500 false Welch periodic calls (down 22% from 213/1,500 in v0.10.0; 14/1,500 at 4.0× density).
- **Torn fragments (with `sample_key`):** Both versions recover K = 2 on 20/20 runs, while v0.11.0 scores lower ARI on all 4 settings: 20×49 (0.906 → 0.852), 12×60 (0.953 → 0.865), 12×200 (0.974 → 0.891), and 20×100 (0.972 → 0.920).
- **Torn fragments (without `sample_key`, default):** 20×49 low-UMI falls 0.632 → 0.295 with 45/100 fragments collapsing to one label (v0.10.0: 2/100); the other 3 settings shift 0.947 → 0.841, 0.968 → 0.884, and 0.978 → 0.914.
- **Disconnected real + noise regions:** Shuffled `dlpfc_151672` beside real tissue stays at 1 noise label (4/4); shuffled `osmFISH` keeps > 99.7% of cells in 1 label with stray islands up to 7 cells (4–5 labels total, vs. 8–11 in v0.10.0).
- **Multi-section `samples=` centering:** Centering assumes comparable tissue composition across sections: unequal layer shares drop fixed-K ARI on mild (0.971 → 0.944 / 0.941) and moderate imbalance (0.970 → 0.941; 0.967 → 0.937), and drop 0.776 → 0.228 under strong imbalance + log-sd 0.5 batch (rising 0.859 → 0.938 only at strong imbalance with zero batch).
- **3D gap = 1.0 tissue:** Auto-K ARI rises 0.443 → 0.926 (24/24 exact K = 2), while fixed-K ARI shifts slightly 0.958 → 0.926.
- **Auto-K sensitivity, CCC & duplicates:** 13 of 19 swept domain constants move auto-K on >= 3 of 15 slides. Carried CCC limits: collinear receptors (r >= 0.7) can share marginal signal, and scaling expression to ~10⁻⁴ attenuates p-values. Merge near-duplicate coordinates (1e-9–1e-3 of spacing) before fitting.
- **Open constant cliffs (20 tracked):** 20 code-verified sensitive/cliff constant groups remain open canonicalization targets (3 carried from v0.10.0 + 13 in `domains.py` + 4 in `svg.py`, all listed below and in the release metrics file).

<details>
<summary><b>Code-Verified Open Constants & Scaling Reference (v0.11.0, 20 Open Targets)</b></summary>

- **Carried from v0.10.0 (3):** `ccc.py` `w_het` (gate 0.01, exponents 2 & 4); `ccc.py` `w_lo` Laplace weight 1.0; `domains.py` auto-K self-doubling Kneedle (`k_init = 6`, `0.5 * k_win`, Gini area 1/12).
- **Domains (`domains.py`, 13 open; half / double Open-15 ARI & auto-K shifts):**
  - `lam_aniso = 2.5 * lam_star` (`:2935`): Cliff (-0.051 / -0.034 fK, -0.054 / -0.077 aK, 10 / 13 K shifts).
  - `tensor_weight = 1.5` (`:2962`): Cliff (+0.036 / -0.081 fK, -0.027 / -0.084 aK, 12 / 10 K shifts).
  - `lam_tensor = max(2.5 h0, 1.5 lam_star)` (`:2931`): Cliff (-0.018 / -0.006 fK, -0.042 / +0.001 aK, 11 / 10 K shifts).
  - `smooth_first_length = lam_star` (`:2905`): Cliff (-0.017 / +0.025 fK, -0.037 / -0.009 aK, 12 / 11 K shifts).
  - `tensor_dirs = 4` (`:1341`): Sensitive (-0.006 / -0.019 fK, +0.003 / -0.016 aK, 14 / 10 K shifts).
  - `energy_cut = 0.90` (`:2782`, 0.80 / 0.95): Sensitive (+0.005 / -0.026 fK, +0.014 / +0.008 aK, 8 / 6 K shifts).
  - `r_sf_cap = 18` (`:2782`, 9 / 24): Sensitive K (-0.003 / +0.009 fK, 9 / 0 K shifts).
  - `edge_thresh = 4.0` (`:2817`): Sensitive K (+0.007 / -0.005 fK, +0.021 / -0.010 aK, 7 / 7 K shifts).
  - `w_aniso_floor = 0.04` (`:1314`): Sensitive K (-0.001 / +0.010 fK, +0.004 / +0.024 aK, 10 / 7 K shifts).
  - `kappa_clip = 100.0` (`:1302`): Sensitive K (+0.002 / -0.005 fK, +0.026 / -0.005 aK, 7 / 2 K shifts).
  - `cov_shrink = 0.20` (`:2979`): Sensitive K (+0.001 / -0.009 fK, -0.012 / +0.023 aK, 4 / 5 K shifts).
  - `overdisp_cap = 2.0` (`:731`): Sensitive K (-0.000 / -0.012 aK, 4 / 3 K shifts).
  - `moran_z_crit_mult = 1.0` (`:2796`, Bonferroni-derived `z_crit`): Sensitive K (0.000 / -0.053 aK, 0 / 4 K shifts).
  - *(Swept flat: Potts `beta` clamp `[1.5, 8.0]` at `:1698` gave +0.002 / +0.001 ARI and 0/0 K shifts. Unswept fixed constant: 32-cell floor on the per-component spatial gate.)*
- **SVGs (`svg.py`, 4 open):**
  - `focal_bands = 2` (`:832`): Cliff (half drops islet12 128 → 61/150; double raises rare-type null 1 → 131 false genes).
  - `bernstein_scale = 1.0` (`:916`): Cliff (half raises overdispersed null 0 → 24 false genes; double drops islet12 128 → 40/150).
  - `broad_bands = 4` (`:536`, 3 / 5): Cliff (moves half-slide power 21 / 59 of 150).
  - `variance_form = 0.5 * (U2 * v_lso + v_lso^2)` (`:983`): Form-sensitive (`U2 * v_lso` alone triggers 669 false genes on rare-type null; shipped form holds 8 vs. 640 counts and 4 vs. 511 binary across 15 awkward nulls).
  - *(Swept flat: focal variance floor 0.25 and diagonal smoothing floor 0.30.)*
- **Graph & solvers (`geometry.py`):** Exact float64 direct LU solve for N <= 10,000 (2D) or 3,000 (3D) giving bit-exact CPU == GPU domain parity; CUDA AMG-PCG / Jacobi-PCG (`tol = 1e-4`, 5e-4 above 500k) at larger N.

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
