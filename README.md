# SOLSTICE

[![Paper PDF](https://img.shields.io/badge/Paper-PDF-b31b1b.svg)](https://github.com/openevidence/solstice/blob/main/paper/SOLSTICE.pdf) *(preprint describes v0.2.0)*

**Spatial Operator Learning for Signaling, Tissue Interfaces & Cellular Ecosystems**

> **What's new in v0.13.0:**
>
> - **Solve-free pyramid SVGs (`svg.py`, `focal.py`, `arrays.py`):** Retires all 4 `svg.py` cliffs via walk cumulants, saddlepoint focal tests, and tile periodograms. Runs 150k × 5k SVGs in **180 s / 4.6 GiB** on 16 CPUs (150k × 300: **787 → 35 s**), cuts 1M × 60 FPs **42 → 2/50**, shuffled `151672` **251 → 0**, shallow `151508` **303 → 0**, and SVG seed flips **0.0%**.
> - **Held-out projections & fine structures (`domains.py`, `fine.py`, `solver.py`):** Held-out `n_folds = 8` projections lift Open-15 fixed-K ARI **0.6360 → 0.6500** (`n_folds` 4..16 range 0.622–0.650; other 8 avg 0.6333) and DLPFC-7 auto-K **0.5123 → 0.5475** (|dK| **1.71 → 1.29**). `fine.py` restores 2-cell layers & 20–150-cell niches (**0.978–1.000** F1).
> - **Megascale, Visium HD & 3D invariance:** Canonical XOR AMG coarsening cures Visium HD square-grid GPU OOMs (**98.9k in 0.42 GiB / 16 s**, **393.5k in 1.54 GiB / 57 s**, ARI 1.000); bounded-RAM domain moments cut sparse 1M × 5,000 (12 nnz/cell) CPU RSS **27.5 → 6.9 GiB** (2.3× faster); 3D 110k-cube shuffle hits **0 diffs**; >100k domains are **5-seed exact**.

https://github.com/user-attachments/assets/cd3b07a4-be65-427e-be07-d0072885326e

*SOLSTICE — The distance between two cells (4:33 explainer; [full 1080p60 master MP4](https://github.com/openevidence/solstice/releases/download/v0.4.0/SOLSTICE_explainer_1080p60.mp4)).*

SOLSTICE (v0.13.0) is a unified spatial transcriptomics framework with **zero tuning knobs** (no dataset-specific user tuning). It runs natively on 2D, 3D, anisotropic serial-section 3D, and multi-sample cohorts using Discrete Exterior Calculus (DEC) operators on CPU or CUDA GPU.

- **Multi-scale spatial domains:** Multinomial residuals with matched-place multi-section efficiency (`sections.py`) or binary `DepthCurves`, bounded-RAM held-out Smooth-First SVD (`n_folds = 8`), anisotropic BV smoothing, deterministic 5-start Potts EM, twin-calibrated auto-K (`resolution.py`), unsmoothed fine recovery (`fine.py`), and post-refinement null gating.
- **Calibrated SVGs (zero RNG, solve-free):** Broad patterns measure the energy left after random walks of growing length over progressively coarser cell groups, judged by exact first three cumulants. Hot spots test the strongest short-walk peak by the exact saddlepoint law of depth-matched cell permutations; periodic patterns use tiled periodograms with exact tile covariance.
- **Automatic count resolution & validation:** Reads raw counts from `X`, `layers["counts"]`, `raw.X`, binary `{0, 1}` matrices, or dtype-verified recovery of `log1p`/linear normalized counts. `transform_anndata()` accepts raw, recovered, and binary inputs silently, rejects negative/non-finite inputs, and warns on unrecoverable continuous inputs.
- **Causal & specific CCC:** Full-N Parseval excess PSD variance guard, B = 3 disjoint composite Harville REML, dimensionless Laplace-smoothed receiver-off `U_lo`, `R_bar_pos * dom_diff` border control, canonical Gram SVD, and Cholesky/Block-CG leave-two-out precision (`spec_coloc_score`, `spec_coloc_p_val`, `spec_coloc_q_val`).

## Visual Overview

*(Plates below show v0.5.1 renders; Section B2 reports paired 5-seed v0.12.0 vs. v0.13.0 benchmarks while Sections A, B, C, and D carry v0.10.0 references.)*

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

## Benchmarks (v0.13.0)

Scanpy (CP10k → log1p → HVG 2,000 → PCA 50 → Leiden), Squidpy Moran's I, and LIANA CellPhoneDB run from installed packages; Banksy, SPARK-X, CellChat, and COMMOT follow published methods. Section B carries v0.10.0 GPU references; Section B2 reports freshly paired v0.12.0 vs. v0.13.0 open benchmarks.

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

### B2. 15-Dataset Open Benchmark (v0.13.0 vs. v0.12.0, v0.11.0 and Incumbents)

Across 15 annotated open datasets (7 DLPFC Visium + 8 SDMBench imaging platforms, paired 5-seed L4 runs), SOLSTICE v0.13.0 lifts fixed-K mean ARI 0.6360 → **0.6500** (driven by held-out `n_folds = 8` projections; across `n_folds = 4..16` fixed-K ranges 0.6224–0.6500, other 8 values avg 0.6333; without `fine.py`, fixed-K is 0.6440 and auto-K is 0.6120).

On default auto-K, v0.13.0 lifts Open-15 mean ARI 0.6066 → **0.6075** (median 0.5922 → **0.5942**), lifts DLPFC-7 mean ARI 0.5123 → **0.5475** (+3.5 pp; median 0.5399 → **0.5433**) while cutting DLPFC-7 |dK| **1.71 → 1.29** (all 15/15 open slides take the graded `CLEAR` path; Open-15 |dK| holds at **1.60**; context: constant K = 6 scores 1.27).

| Method | All-15 Median ARI (Mean) | DLPFC-7 Median ARI (Mean) | SDMBench-8 Median ARI (Mean) |
| :--- | :---: | :---: | :---: |
| **SOLSTICE 0.13.0 (fixed-K, 5-seed)** | **0.6472** (**0.6500**) | 0.5021 (0.5421) | **0.7309** (**0.7443**) |
| **SOLSTICE 0.13.0 (auto-K, 5-seed)** | 0.5942 (**0.6075**) | 0.5433 (0.5475) | 0.6515 (0.6600) |
| SOLSTICE 0.12.0 (fixed-K, 5-seed) | 0.5817 (0.6360) | **0.5321** (**0.5649**) | 0.6617 (0.6982) |
| SOLSTICE 0.12.0 (auto-K, 5-seed) | 0.5922 (0.6066) | 0.5399 (0.5123) | 0.6547 (0.6891) |
| SOLSTICE 0.11.0 (fixed-K, 5-seed) | 0.5817 (0.6365) | 0.5321 (0.5649) | 0.6617 (0.6991) |
| SOLSTICE 0.11.0 (auto-K, 5-seed) | **0.6101** (0.6023) | 0.4773 (0.4962) | **0.6640** (**0.6952**) |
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

- **SVG power, calibration & speed (`svg.py`, `focal.py`):** All 4 DLPFC slides rise in AUROC (0.897–0.997) & recall (+1.4–6.7 pp), **2.7× faster** (55.9 → 20.5 s). Power jumps (`disk80` 67 → **184**, 0/1 36 → **159**, `islet12` **200/200**); shuffled `151672` **251 → 0**, shallow `151508` **303 → 0**, uneven **0/0/0**, 1D **51 → 0 / 0 NaN**, 1M × 60 **42 → 2/50**, seed flips **0.0%**.
- **Fine structures, detached nulls & torn tissue:** 2-cell layers & 20–150-cell niches hit **0.978–1.000 F1** (91-region **0.743**, `osmFISH` IC **0.662**). Repeated-place shuffles hold **0/320** diffs; auto-K shuffled copies stay **0/40** (1s/2s); fixed-K torn tissue rises **0.793–0.876 → 0.952–0.998** (**0/180** `transform()` drift); Open-15 3× rises **0.727 → 0.791**.
- **Scale, Visium HD & 3D:** 150k × 300/2k/5k SVGs run in **35/91/180 s** on 16 CPUs (**3.6–4.6 GiB**, 0 FPs); 39.5k Slide-seqV2 drops **71.3 → 14.7 s**; sparse 1M × 5k (12 nnz/cell) CPU drops **27.5 → 6.9 GiB** (100 nnz: ~10 GiB; 371 nnz: ~23 GiB); Visium HD **98.9k/393.5k** run in **0.42/1.54 GiB** (ARI 1.000); 3D 110k-cube **0 diffs**; 150k **5-seed exact**.
- **Honest v0.13.0 trades:** DLPFC-7 fK shifts 0.5649 → 0.5421, Img-8 aK 0.6891 → 0.6600, PAS 0.0121 → 0.0197 fK / 0.0091 → 0.0123 aK (thin/niche recovery), 7-look cortex 0.544 → 0.513, 3× joint 0.665 → 0.629 fK / 0.638 → 0.578 aK, GPU wall 131.7 → 170.0 s, and binary 0/1 fits run ~2× slower (`151508` 6k genes: 64 → 130 s fK, 87 → 211 s aK).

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

- **Fine-structure & mixed-type domains:** `fine.py` cures 2-cell layers & 20–150-cell niches in 2k/40k tissues (0.978–1.000 F1; 20-cell in 8.1k: 0.565 / 0.342) while raising PAS (0.0121 → 0.0197 fK). Because it judges cells individually, a synthetic domain of purely mixed neighbor cell types drops F1 (0.928 → 0.295 at K = 4, 0.911 → 0.391 at K = 5, 0.928 → 0.797 aK).
- **Auto-K niche rule & thinned cohorts:** Auto-K (`domains.py:2798`) adds a small structure only if the rest tests flat, else replaces a domain (never adds on the 15 open slides: synthetic-only). Under 3× thinning, 7-look cortex fK shifts 0.544 → 0.513 (`151672` all-thinned 0.610 → 0.570; one half-thinned draw 0.741 → 0.946) & 4 joint cohorts shift 0.665 → 0.629 fK / 0.638 → 0.578 aK.
- **Orientation, torn tissue & detached nulls:** Rotating `151508` shifts 254–303/1,995 SVGs (rank corr 0.90 → 0.97) & fK ARI 0.765–0.881. Torn `20×49`@60 aK tracks UMI (0.105 vs **0.938** with `sample_key`; fK **0.956**). Auto-K shuffled copies stay 0/40, while fK splits 12/32 on `151676`/`bz9` draw 1 (1–3% pre-`refine` expands to 64–74% on `151676`, 1.0–1.6% on `bz9`).
- **Depth nulls, compositional shifts & RAM density:** Across 9 depth laws (90 runs), counts hold 3/90 dom & 3/90 SVGs (4g); binary holds 6/90 dom & 0/90 SVGs. Equal-depth: 0/10 count, 1/10 binary; 1M × 60 compositional (10/60 doubled): 2/50 (>5% of calls); direct `find_svgs` on log data does not warn (`fit_anndata` does). 1M × 5k CPU RSS: 6.9 GiB at 12 nnz/cell (~10 at 100, ~23 at 371).
- **Multi-section, `transform()` & CCC:** Many-section cohorts hit 1.000 ARI and 7/8 unequal-layer cohorts hit 0.993–1.000 (`strong` + sd 0.5: 0.941 → 0.932 fK). Reusing a section name in `transform(samples=...)` applies fitted chemistry; pass a new name for unseen batches. Multi-slide SVGs pool `dec.h0`; 1e-9 offsets exceed 1e-12 floor; collinear receptors & tiny scales remain CCC limits.
- **API removals & open constants (21 tracked):** Probe-free SVGs remove `SVGResult.n_half`, `SVGResult.achieved_rel_se`, and their two `uns["solstice_meta"]` keys (`n_probes` accepted as a no-op). Retiring all 4 old `svg.py` cliffs while listing `n_folds = 8`, `NEIGHBOURS = 6.0`, `CLEAR = 3.0`, and the `32`-cell gate cliff keeps **21** open constant targets below.

<details>
<summary><b>Code-Verified Open Constants & Scaling Reference (v0.13.0, 21 Open Targets)</b></summary>

- **Retired in v0.13.0 (`svg.py`, 4 cliffs CLOSED):** `focal_bands`, `bernstein_scale`, `broad_bands`, and `variance_form` were deleted with the old probe/resolvent SVG engine.
- **Carried CCC (`ccc.py`, 2 open):** `w_het` (`ccc.py:1916`, gate 0.01, exponents 2 & 4); `w_lo` (`ccc.py:1945`, Laplace weight 1.0).
- **Domains (`domains.py`, 15 open; exact `v0.13.0` line numbers):**
  - `n_folds = 8` (`domains.py:2464`): Sensitive (fixed-K 0.6224–0.6500 across 4..16; other 8 avg 0.6333; auto-K 0.5925–0.6227).
  - `lam_aniso = 2.5 * lam_star` (`domains.py:2510, 2747`): Cliff (-0.052 / -0.033 fK, -0.046 / -0.034 aK on v0.12.0).
  - `tensor_weight = 1.5` (`domains.py:2520`): Cliff (+0.034 / -0.081 fK, +0.006 / -0.056 aK on v0.12.0).
  - `lam_tensor = max(2.5 h0, 1.5 lam_star)` (`domains.py:2508, 2516, 2539`): Cliff.
  - `smooth_first_length = lam_star` (`domains.py:2657`): Cliff.
  - `min_comp_cells = 32` (`domains.py:2982, 3023`): Open cliff (auto-K torn tissue 0.600 at 31 cells vs. 0.030 at 32 cells).
  - Sensitive K (9, carried from v0.11.0): `tensor_dirs = 4` (`:1186`), `energy_cut = 0.90` (`:2429`), `r_sf_cap = 18` (`:2429`), `edge_thresh = 4.0` (`:2554`), `w_aniso_floor = 0.04` (`:1159`), `kappa_clip = 100.0` (`:1147`), `cov_shrink = 0.20` (`:2699`), `overdisp_cap = 2.0` (`:743`), `moran_z_crit_mult = 1.0` (`:2439`, Bonferroni-derived `z_crit`).
- **Fine structures (`fine.py`, 1 open):**
  - `NEIGHBOURS = 6.0` (`fine.py:27`): Sensitive (fixed-K 0.6352 at 3, 0.6456 at 12; 42/44 exact counts at 12).
- **Auto-K resolution (`resolution.py`, 3 open + 2 flat):**
  - `READ_RANGE = 16.0` (`resolution.py:27`): Open cliff (`8 / 32` moves K on 10 and 10 of 15 slides).
  - `CLEAR = 3.0` (`resolution.py:28`): Open one-sided cliff (`6` flat; `1.5` loses exact count on 5/18 thin layers & 6/44 flat counts).
  - `FOREST` leaf range `32–64` (`resolution.py:31`): Open sensitive K (`16–32 / 64–128` moves K on 7 and 3 of 15 slides).
  - *(Swept flat: `SLOPE = 8.0` [`resolution.py:29`]; `MAX_TWINS = 64` [`resolution.py:30`].)*
- **Other `v0.13.0` constants:** Fine (`fine.py`): `SHUFFLES = 8`, 0.05 basis share, 8 Krylov waves swept flat; 3 candidates flat upward; 0.05 shrinkage moves `bz9` -0.113 at 0.10. Gene test (`svg.py`, `focal.py`, `tilenull.py`): 4 walk steps, 2 & 8 focal steps, 64 top groups, 4th-largest cap, 2-SE unit, `n^(1/4)` depth classes, 0.5 self-weight, 24 freqs (pre-delivery combined sweep).
- **Multi-section (`sections.py`, 6 constants) & solvers:** `WIDTH = 1.6` (`:27`), `CUT = 3.5` (`:28`), `DIRECTIONS = 24` (`:29`), `RANK = 64` (`:30`), `MAX_WINDOWS = 2048` (`:31`), `MAX_TOTAL = 16384` (`:32`). Flat: Potts `beta` `[1.5, 8.0]`. Unswept: `tilenull.py` 3-node Gauss. Exact LU for N <= 10k (2D) / 3k (3D); canonical XOR AMG for large grids.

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
