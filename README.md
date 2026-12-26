# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **What's new in v0.15.0:**
>
> - **Per-node dimension-ratio conductance scaling (`domains.py`):** Replaces `_select_along_ratio` with per-node symmetric normalization and dimensionless dimension-ratio scaling d/(d - 1) (2.0x in 2D / 1.5x in 3D on flat interiors; ~3.95x along 2D borders). Flips Allen-18 non-cortex MERFISH vs. BANKSY **7W/11L -> 11W/7L** (**0.3146 -> 0.3548**, +4.0 pp).
> - **Held-out cortex & non-cortex smoothness:** Lifts held-out DLPFC-5 fixed-K (**0.5256 -> 0.5479**) and auto-K (**0.4852 -> 0.5318**, |dK| **1.20 -> 0.60**), cuts non-cortex Visium PAS **2.4x** (0.0788 -> **0.0332**; prostate 0.1084 -> **0.0204**), cuts `mob19k` PAS **0.0528 -> 0.0337**, and cuts Open-15 PAS **0.0172 -> 0.0146** fK / **0.0156 -> 0.0142** aK.
> - **Batched CCC & tiled nuisance projections (`ccc.py`, `coloc_m1.py`):** Speeds up `compute_specific_coloc` **6.79x** at 30 pairs and **5.65x** at 200 pairs (**1.20x** full workflow, 0 q-flips across 7 full Visium slides), cuts 3D 128^3 x 128 RAM **7,926 -> 678 MiB** CPU / **7,294 -> 60 MiB** CUDA, and eliminates uncoalesced CSR q error (**0.02663 -> 0**).
> - **Binary 0/1 & megascale speed/RAM (`domains.py`):** Parallel Numba CSR binary kernels, row-sliced folds, duplicate-CSC removal (>5k cells), and parallel CSR spatial moments speed up binary 6k fK **2.96x** (**106.2 -> 35.9 s**, -313 MiB), cut 300k x 5k **149.6 -> 129.2 s** & **3,588 -> 3,211 MiB** (ARI 1.000), and cut L4 full-15 wall **1.62x** (**933 -> 577 s**).
> - **Honest tradeoffs vs. v0.14.0:** Open-15 fK mean ARI shifts **0.6519 -> 0.6397** (median rises **0.6456 -> 0.6459**; SDMBench-8 **0.6864 -> 0.6932**), aK shifts **0.6027 -> 0.5974** (|dK| holds **1.20**), binary 6k aK steps K 7 -> 9 (PAS 0.018 -> 0.026), isolated `coloc_m1` shell FFT is up to 1.41x slower, and `coloc_m1` RSS rises up to +74 MiB (+234 MiB LU).

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.15.0) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific user tuning). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale spatial domains:** Multinomial residuals (`sections.py`) or binary `DepthCurves`, held-out Smooth-First SVD (`n_folds = 8`), held-out anisotropic BV smoothing, deterministic 5-start Potts EM, forest auto-K (`resolution.py`), 2-hop hidden-niche scanning (`scan.py`), mixture-aware refinement (`fine.py`), and null gating.
- **Calibrated SVGs (deterministic seeded Haar-sign pyramid, 0.0% seed flips):** Broad patterns score multi-scale random walks by exact first three cumulants with deterministic seeded Haar signs (`seed + 303`). Hot spots use exact depth-matched saddlepoint laws; periodic patterns use tiled periodograms with exact tile covariance.
- **Automatic count resolution & validation:** Reads raw counts from `X`, `layers["counts"]`, `raw.X`, binary {0, 1} matrices, or dtype-verified recovery of `log1p`/linear normalized counts. `transform_anndata()` accepts raw, recovered, and binary inputs silently, rejects negative/non-finite inputs, and warns on unrecoverable continuous inputs.
- **Causal & specific CCC:** Unit-RMS triplet normalization with exact ANOVA `w_het`, full-N Parseval excess PSD variance guard, B = 3 disjoint composite Harville REML, dimensionless Laplace-smoothed receiver-off `U_lo`, `R_bar_pos * dom_diff` border control, canonical Gram SVD, and Cholesky/Block-CG leave-two-out precision (`spec_coloc_score`, `spec_coloc_p_val`, `spec_coloc_q_val`).

## Visual Overview

*(Plates below show v0.5.1 renders; Section B2 reports paired 5-seed v0.13.0 vs. v0.14.0 benchmarks while Sections A, B, C, and D carry v0.10.0 references.)*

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
    run_svgs=True,                   # solve-free pyramid broad + saddlepoint focal + tile-covariance periodic SVGs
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

## Benchmarks (v0.15.0)

Scanpy (CP10k → log1p → HVG 2,000 → PCA 50 → Leiden), Squidpy Moran's I, and LIANA CellPhoneDB run from installed packages; Banksy, SPARK-X, CellChat, and COMMOT follow published methods.

Sections A, B, C, and D carry v0.10.0 references (signaling rows in A/B/C were not re-measured under v0.15.0; v0.15.0 keeps v0.14.0's exact CCC channel calibration with 0 q-flips on 7 full Visium slides). Section B2 reports paired v0.14.0 vs. v0.15.0 open and non-cortex benchmarks.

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
| **T7: Invariance & `transform()`** | 1000× rescaling + 37° synthetic rotation + unseen 3×-density slide | Transductive GNNs cannot `transform()` | **Scale+Rot ARI 0.9990** (GT 0.9616), **Unseen 3×-density ARI 0.9334** |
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

### B2. 15-Dataset Open & Non-Cortex Benchmarks (v0.15.0 vs. v0.14.0 and Incumbents)

Across 18 Allen non-cortex MERFISH windows, v0.15.0 lifts fixed-K ARI **0.3146 → 0.3548** (+4.02 pp; flipping **7W/11L → 11W/7L** vs. BANKSY 0.3284; Allen-16 0.3389 → **0.3574**). On 5 held-out DLPFC slides, v0.15.0 lifts fK **0.5256 → 0.5479** and aK **0.4852 → 0.5318** (|dK| **1.20 → 0.60**), cutting non-cortex Visium PAS **2.4×** (**0.0788 → 0.0332**; prostate **0.0204**).

On Open-15 (L4 GPU / 5-seed CPU, 0/15 seed flips, 0/15 `transform()` diffs), v0.15.0 lifts fixed-K median ARI **0.6456 → 0.6459** (SDMBench-8 median **0.6864 → 0.6932**) and cuts PAS **0.0172 → 0.0146** fK / **0.0156 → 0.0142** aK (|dK| holds **1.20**), while mean ARI shifts 0.6519 → 0.6397 fK (0.6027 → 0.5974 aK).

| Method | All-15 Median ARI (Mean) | DLPFC-7 Median ARI (Mean) | SDMBench-8 Median ARI (Mean) |
| :--- | :---: | :---: | :---: |
| **SOLSTICE 0.15.0 (fixed-K, 5-seed)** | **0.6459** (0.6397) | 0.4969 (0.5413) | **0.6932** (0.7255) |
| **SOLSTICE 0.15.0 (auto-K, 5-seed)** | 0.5703 (0.5974) | 0.4888 (0.4904) | 0.6777 (0.6910) |
| SOLSTICE 0.14.0 (fixed-K) | 0.6456 (0.6519) | 0.5306 (0.5468) | 0.6864 (0.7438) |
| SOLSTICE 0.14.0 (auto-K) | 0.5935 (0.6027) | 0.4815 (0.4948) | 0.6349 (0.6971) |
| SOLSTICE 0.13.0 (fixed-K, 5-seed) | **0.6472** (0.6500) | 0.5021 (0.5421) | 0.7308 (**0.7443**) |
| SOLSTICE 0.13.0 (auto-K, 5-seed) | 0.5942 (**0.6075**) | 0.5433 (0.5475) | 0.6515 (0.6600) |
| SOLSTICE 0.12.0 (fixed-K, 5-seed) | 0.5817 (0.6360) | **0.5321** (**0.5649**) | 0.6617 (0.6982) |
| SOLSTICE 0.12.0 (auto-K, 5-seed) | 0.5922 (0.6066) | 0.5399 (0.5123) | 0.6547 (0.6891) |
| SOLSTICE 0.11.0 (fixed-K, 5-seed) | 0.5817 (0.6365) | 0.5321 (0.5649) | 0.6617 (0.6991) |
| SOLSTICE 0.11.0 (auto-K, 5-seed) | **0.6101** (0.6023) | 0.4773 (0.4962) | 0.6640 (0.6952) |
| SOLSTICE 0.10.0 (fixed-K, 5-seed) | 0.5765 (0.5853) | 0.5084 (0.4830) | 0.6864 (0.6748) |
| SOLSTICE 0.10.0 (auto-K, 5-seed) | 0.5751 (0.5744) | 0.5390 (**0.5522**) | 0.6077 (0.5937) |
| SOLSTICE 0.8.0 (auto-K) | 0.5598 (0.5663) | **0.5598** | 0.5994 |
| STAGATE_pyG (1000 ep) | 0.4882 (0.4837) | 0.5170 | 0.3976 |
| Banksy_py 0.0.7 | 0.4774 (0.4680) | 0.4128 | 0.5816 |
| GraphST 1.1.1 | 0.4390 (0.4326) | 0.4675 | 0.3849 |
| BayesSpace 1.20.2 (Visium) | 0.4031 (0.4264) | 0.4031 | — |
| SpaGCN 1.2.7 (14/15) | 0.2684 (0.2424) | 0.2852 | 0.2516 |
| Scanpy + Leiden (unscaled) | 0.1767 (0.1728) | 0.1805 | 0.1707 |
| Scanpy + Leiden (scaled) | 0.1374 (0.1284) | 0.1221 | 0.1454 |

- **Hidden niches, mixed-type domains & thin layers (`scan.py`, `fine.py`):** 20-cell hidden niches in 8,100 cells jump **0.019 → 0.987** F1; mixed-cell-type domains jump **0.295 → 0.943** (K = 4), **0.391 → 0.946** (K = 5, 5/5 niche F1 1.000), **0.797 → 0.948** (auto-K), and **0.422 → 0.944** (3× UMI); all 12 small-structure configs hit **0.996–1.000** (20-cell in 8.1k aK **0.342 → 1.000**).
- **Cohorts, thinning & torn tissue:** Open-15 91-region F1 rises **0.743 → 0.750** (<250-cell **0.706 → 0.723**); multi-section 16/16 hits **0.991–1.000** (strong sd 0.5: **0.901 → 0.991**); joint cohorts rise **0.644 → 0.653** unthinned / **0.629 → 0.640** 3×-thinned; Open-15 3× agreement rises **0.771/0.783 → 0.792/0.792**; fixed-K torn tissue rises on 4/6 (1 equal, 1 down; **0.956–0.997**).
- **Scale, 3D invariance & SVG parity:** 300k 20×-dense K = 20 rises **0.939 → 0.972** (2.0 GiB VRAM); Visium HD holds **1.000** ARI (**0.49/1.88 GiB**); 3D 1e-3 scale jumps **0.011 → 1.000** (50× non-aligned z-anisotropy **1.000**, 0 null FPs); sparse 1M × 5k (12 nnz/cell) CPU holds **1.000** ARI (**8.9 GiB**); SVG markers (0.897–0.996), 1D 0-NaN, and 30/30 CPU==GPU parity hold.
- **Honest v0.14.0 trades:** Auto-K DLPFC-7 drops **0.548 → 0.495** (flat real layers 7/30 vs. 18/30), duplicated-slide |dK| rises **0.133 → 0.467**, 5 two-sample detached slides exceed 1% stray cells (vs. 3/90 half-slide splits in v0.13.0), small-piece K = 4 has 1/180 `transform` drift, `mob19k` & non-cortex Visium PAS rise, and scale walls rise ~15–30%.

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

- **Auto-K cortex & flat layers:** Forest Ward gains cut Open-15 |dK| (1.60 → **1.20**) and lift SDMBench-8 auto-K (0.660 → **0.697**), but shift DLPFC-7 0.548 → 0.495 (overall 0.608 → 0.603), merge flat real layers more often (7/30 vs. 18/30; DLPFC 2/14 vs. 12/14), and raise duplicated-slide |dK| 0.133 → 0.467.
- **Non-cortex smoothing & PAS:** Per-node dimension-ratio conductance scaling cuts non-cortex Visium fK PAS **0.0788 → 0.0332** (prostate 0.1084 → **0.0204**, ovarian 0.0535 → **0.0449**, posterior brain 0.0745 → **0.0343**), `mob19k` PAS **0.0528 → 0.0337**, and Allen-18 fK PAS **0.0454 → 0.0399** (non-cortex Visium aK K averages 10.0 vs. 4.7 in v0.13.0).
- **Detached copies & small-piece `transform()`:** Single-sample detached copies stay **0/40** auto-K (19/45 runs have 1–8 stray cells vs. 22/45). On `samples=`, 5 slides exceed 1% stray (baristaseq_s3 18/1,690, DLPFC 151670 47/3,498, DLPFC 151671 51/4,110, by3_1k 15/1,207, bz9 19/1,053; v0.13.0 split half a slide in 3/90 runs). Small-piece K = 4 has 1/180 `transform` drift.
- **Orientation, thinned cohorts & composition-only tissues:** Rotating 151508 shifts 254–303/1,995 SVGs (rank corr 0.90 → 0.97). Under 3× thinning, Open-15 agreement rises 0.771/0.783 → **0.792/0.792** and DLPFC-7 `looks7` rises 0.498 → **0.512** (imaging 0.699 → 0.684; single-draw 151672 0.946 → 0.849). Composition-only auto-K shifts 0.793 → 0.753 (fK holds 0.790).
- **Depth nulls & binary SVGs:** Across 9 depth laws (90 runs), counts hold 3/90 dom & 3/90 SVGs (4g); binary holds 6/90 dom & 0/90 SVGs; equal-depth stays **0/10**. Binarized real-depth Poisson SVGs drop **21 → 0 / 15,000**; binarized gamma-Poisson drops **78 → 21 / 15,000** (7/15 runs).
- **RAM density, speed & `coloc_m1`:** Duplicate-CSC removal and CSR moments cut 300k × 5k **149.6 → 129.2 s** & **3,588 → 3,211 MiB** (ARI 1.000); Numba binary CSR cuts 6k fK **106.2 → 35.9 s** (-313 MiB); `compute_specific_coloc` runs **6.79×/5.65×** faster (30p/200p; **1.20×** workflow; shell FFT up to 1.41× slower, RSS up to +74 MiB / +234 MiB LU).
- **Multi-section, `transform()` & CCC:** Multi-section hits **0.991–1.000** across all 16 regimes (strong + sd 0.5: 0.901 → **0.991**). Reusing a section name in `transform(samples=...)` applies fitted chemistry; pass a new name for unseen batches. Direct `find_svgs` on log data does not warn (`fit_anndata` does); collinear receptors & tiny scales remain CCC limits.
- **Open constants (18 tracked, down from 21):** Retiring `lam_aniso`, `tensor_weight`, `READ_RANGE`, and `CLEAR` (4 retired) while tracking `SLOPE = 8.0` open and retaining `ccc.py` `w_het` reduces open targets from **21 → 18** (`n_folds = 8` is flat across 4..16; `scan.py` & `fine.py` constants are documented openly below).

<details>
<summary><b>Code-Verified Open Constants & Scaling Reference (v0.15.0, 18 Open Targets)</b></summary>

- **Zero new cliffs in v0.15.0 (`domains.py`, `coloc_m1.py`, `ccc.py`):** Per-node symmetric conductance normalization with dimensionless dimension-ratio factor d/(d - 1) (2.0x in 2D / 1.5x in 3D on flat interiors; smooth plateau across 2.0–4.0 on Allen-18/DLPFC-5) deletes `_select_along_ratio`; batched `ccc.py`/`coloc_m1.py` adds 0 open cliffs.
- **Carried CCC (`ccc.py`, 2 open):** `w_het` (`ccc.py:1908, 2028`, gate 0.01, exponents 2 & 4, kept on top of unit-RMS triplet normalization & exact ANOVA variance share); `w_lo` (`ccc.py:1940`, Laplace weight 1.0).
- **Domains (`domains.py`, 13 open; exact v0.15.0 line numbers):**
  - `n_folds = 8` (`domains.py:2770`): Flat across 4..16 (fixed-K 0.6413–0.6520, mean **0.6458**, std **0.0038**; auto-K 0.595–0.606).
  - `lam_tensor = max(2.5 h0, 1.5 lam_star)` (`domains.py:2857, 2872, 2895`): Open cliff.
  - `smooth_first_length = lam_star` (`domains.py:3060`): Open cliff.
  - `min_comp_cells = 32` (`domains.py:3416, 3457`): Open cliff (auto-K torn tissue 0.600 at 31 cells vs. 0.030 at 32 cells).
  - Sensitive K (9, carried from v0.11.0): `tensor_dirs = 4` (`:1409`), `energy_cut = 0.90` (`:2735`), `r_sf_cap = 18` (`:2735`), `edge_thresh = 4.0` (`:2910`), `w_aniso_floor = 0.04` (`:1382`), `kappa_clip = 100.0` (`:1370`), `cov_shrink = 0.20` (`:3103`), `overdisp_cap = 2.0` (`:957`), `moran_z_crit_mult = 1.0` (`:2745`, Bonferroni-derived `z_crit`).
- **Fine structures (`fine.py`, 1 open):**
  - `NEIGHBOURS = 6.0` (`fine.py:29`): Open sensitive constant.
- **Auto-K resolution (`resolution.py`, 2 open + 1 flat):**
  - `SLOPE = 8.0` (`resolution.py:29`): Open sensitive K (flat on unmodified Open-15, sensitive on permuted-layer real tissues: 14/7/4 of 30 at 4/8/16).
  - `FOREST` leaf range 32–64 (`resolution.py:31`): Open sensitive K.
  - *(Swept flat: `MAX_TWINS = 64` [`resolution.py:30`].)*
- **Scan & fine constants:** Hidden-niche scan (`scan.py`): `BLOCK = 1024` (`:25`), `CUT = 4.0` (`:26`), `MOST = 16` (`:27`), self-weight cut-off 0.5 (`:76`), place cap 512 (`:163`). Fine (`fine.py`): `SHUFFLES = 8`, `WITNESSES = 5_000` (`:31`), 0.05 basis share, 0.05 shrinkage (`:218`).
- **Gene test constants (`svg.py`, `focal.py`, `tilenull.py`):** 4 walk steps, 2 & 8 focal steps, 64 top groups, 4th-largest cap, 2-SE unit, n^(1/4) depth classes, 0.5 self-weight, 24 freqs.
- **Multi-section (`sections.py`, 6 constants) & solvers:** `WIDTH = 1.6` (`:27`), `CUT = 3.5` (`:28`), `DIRECTIONS = 24` (`:29`), `RANK = 64` (`:30`), `MAX_WINDOWS = 2048` (`:31`), `MAX_TOTAL = 16384` (`:32`). Flat: Potts `beta` [1.5, 8.0]. Exact LU for N <= 10k (2D) / 3k (3D); canonical XOR AMG for large grids; ref-counted BLAS locking (`solver.py`, identical labels across concurrent fits).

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
