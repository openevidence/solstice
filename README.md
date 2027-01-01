# SOLSTICE

Part of [Panbiota](https://github.com/openevidence/panbiota) — OpenEvidence's open-source computational biology stack.

**Zero-tuning spatial transcriptomics for tissue domains, spatial genes, and cell-cell signaling.**

SOLSTICE finds spatial tissue regions, spatially variable genes, and cell-cell signaling interactions across 2D, 3D, serial-section 3D, and multi-sample cohorts on CPU or CUDA GPU, with no dataset-specific tuning knobs.

## Benchmarks

![SOLSTICE benchmarks across 15 real slides, scaling, and controls](https://raw.githubusercontent.com/openevidence/solstice/main/figures/fig_benchmarks.png)

- **Accurate domains without being told how many:** On 15 public slides of human and mouse cortex, SOLSTICE infers the number of domains itself and reaches a median adjusted Rand index (ARI, 1 = identical to the expert annotation) of **0.61**. That is 0.12 to 0.43 above STAGATE, BANKSY, GraphST, BayesSpace, SpaGCN, and Scanpy + Leiden. Given the number, it reaches **0.67**. In other tissues, where every method is given the number, accuracy is about level with BANKSY and Scanpy + Leiden.
- **Fast on CPU and scales to millions of cells:** Real slides finish in a geometric mean of **8.3 seconds** and **0.60 GiB** of memory on 8 CPU threads. A simulated tissue of 2 million cells and 5,000 genes, 1% of the values nonzero, takes **6.1 minutes** and **12.5 GiB** on 8 threads of an AMD EPYC processor; denser data takes longer.
- **Few false discoveries:** No failure in 580 control runs (tissue without structure, correlated random noise, uneven sequencing depth, mixed cell sizes, shuffled, rotated and mirrored tissue), alongside **0.941** cortical layer marker AUROC across human DLPFC slides.

## Cell-Cell Signaling

![SOLSTICE signaling across public tools, null tissues, planted responses, melanoma interferon, range, and runtime](https://raw.githubusercontent.com/openevidence/solstice/main/figures/fig2_signaling.png)

- **Calibrated across multi-type tissues:** Comparing cells matched by kind, state, depth, surroundings, and place cuts multi-type null calls from **22–30% to 1–6%** while outperforming LIANA+ and SpatialDM on real MERFISH and Visium co-localization (**3%** unrelated calls vs **93–100%** planted detection).
- **Finds both rising and falling responses:** Detects inhibitory targets (**93%** MERFISH, **64%** Visium) and target-free responses across all genes, and tells how far a ligand reaches to within about 15% beyond direct contact. On 640,000 cells, 16 pairs take **7 to 12 minutes** on 8 CPU threads, depending on the machine; 256 pairs in a 16-section cohort of 175,000 cells take about **8 minutes** on 30 threads.

## Tissue Geometry

SOLSTICE models transport directly on the cellular tissue mesh rather than straight-line Euclidean disks, keeping molecular diffusion from leaking across empty lumens, cavities, or anatomical fissures. The mesh is built the same way for any number of cells in two or three dimensions, and regions are counted without a preset maximum. Fitted domains transfer to unseen slides without retraining. Raw counts and log-normalized or gene-scaled values of the same tissue are read as the same counts.

## Install

```bash
pip install solstice-spatial              # CPU; prebuilt C++17 kernels for Linux and macOS, x86-64 and ARM (Python 3.10–3.14)
pip install "solstice-spatial[anndata]"   # optional AnnData / Scanpy integration
pip install "solstice-spatial[cuda]"      # optional PyTorch CUDA acceleration
```

On other platforms the same command installs a pure Python version, which gives the same results more slowly.

## Quickstart

```python
import solstice

# Fit domains, infer K automatically, and score spatial genes directly from AnnData
model = solstice.SOLSTICE(device="auto")
adata = model.fit_anndata(
    adata,
    spatial_key="spatial",
    run_svgs=True,
)
domains = adata.obs["solstice_domain"]

# Transfer the fitted model to an unseen slide (writes unseen_adata.obs["solstice_domain"])
res = model.transform_anndata(unseen_adata, spatial_key="spatial")

# Or pass a .pbx spatial file or HTTPS URL directly (zero extra dependencies)
domains = model.fit("tissue.pbx").domains
svgs = solstice.find_svgs("tissue.pbx")
sig = solstice.find_signaling("tissue.pbx", lr_pairs=[("LigandA", "ReceptorB")])
```

For raw NumPy arrays and SciPy sparse matrices, pass `(X, coords)` directly to `model.fit(X, coords)`, `model.transform(X_new, coords_new)`, `model.find_svgs(X, coords)`, and `model.find_signaling(X, lr_pairs)`.

## How It Works

SOLSTICE builds an intrinsic coordinate frame and cellular neighborhood graph from the tissue geometry, so rotating, mirroring, rescaling, or reordering cells does not change the result, on rectangular arrays of evenly spaced square or hexagonal spots as well. It separates local cell-state variation from sequencing depth and spatial scale using Discrete Exterior Calculus diffusion operators, merges multi-scale neighborhood partitions into coherent tissue domains while automatically choosing the number of regions, and calibrates spatial gene and signaling p-values against matched null distributions directly on the tissue mesh.

## Limitations & Tradeoffs

- **Very faint domains:** Where it is doubtful whether there are domains at all, two of three random ways to halve the cells have to agree. None of 1,280 simulated tissues of 65,000 cells without structure and none of 100 runs on correlated random noise is split. The price is that domains at the limit of what can be told are missed: where the genes of two halves of such a tissue differ by about 2%, they are told apart in 1 of 40 tissues, and at 3% in 36 of 40.
- **Rotation:** Results are identical after rotation when coordinates are kept in double precision. Rotated in 32-bit floats they are rounded on the way, and some cells can change their domain. The same can happen where the outline of the tissue is a regular hexagon.
- **Pass counts where you have them:** Exact counts are recovered from log-normalized and gene-scaled values. Where that is impossible, as in noisy or denoised values, cells are brought to one total and compared with cells of which as much was seen. Where depth rises five-fold across a tissue of 65,000 cells, about 1 in 10 genes without a pattern is still called at 2% noise, and about 7 in 10 at 10%.
- **Narrow gaps in 3D:** Two sheets of cells that face each other across an empty gap of less than about two cell spacings are still linked.
- **Many domains take longer:** Where 12 or more domains are found, further gene programs are looked for. If they tell enough, the tissue is looked at again in finer detail, up to three times over. A simulated tissue of 300,000 cells, 13 domains and 100 strong programs takes 4 to 5 minutes and 7 GiB on 8 threads.
- **Signaling memory, contact range & flipping slopes:** Large signaling runs use more memory (8 to 12 GB at 640,000 cells), and a ligand that acts by contact only is read as reaching about a third farther than it does. Where a receptor works in opposite ways in different places, 0–5% of null pairs are called at p < 0.05, but 15–18% if the ligand is a smooth field over the tissue.

## Citation & License

Check an installation in a minute, on simulated tissue and without any download, with [`benchmarks/reproduce_public.py`](https://github.com/openevidence/solstice/blob/main/benchmarks/reproduce_public.py). [`benchmarks/reproduce.py --all --data-dir ./data`](https://github.com/openevidence/solstice/blob/main/benchmarks/reproduce.py) scores your own annotated `.h5ad` or `.pbx` slides next to Scanpy + Leiden with the same number of domains. Release notes and earlier benchmarks are in the [changelog](https://github.com/openevidence/solstice/blob/main/CHANGELOG.md). Released under the [MIT License](https://github.com/openevidence/solstice/blob/main/LICENSE).

```bibtex
@software{tarashansky2026solstice,
  author  = {Tarashansky, Alexander and {OpenEvidence}},
  title   = {SOLSTICE: Unified Zero-Tuning Spatial Operator Learning for Tissue Domains, Spatially Variable Genes, and Causal Cell-Cell Signaling},
  year    = {2026},
  url     = {https://github.com/openevidence/solstice},
  note    = {Corresponding author: OpenEvidence}
}
```
