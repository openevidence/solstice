"""Depth-conditioned spatial tests for raw AnnData count libraries."""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.special import gammaln
from scipy.stats import hypergeom

from .canonical import bh_fdr
from .geometry import SpatialComplex, torch
from .svg import SVGResult


_CATEGORY_NAMES = np.array(["domain_gradient", "periodic_striated", "focal_hotspot"])


def _focal_windows(coords: np.ndarray, spacing: float, tree: cKDTree) -> list[sp.csr_matrix]:
    ndim = coords.shape[1]
    radius = spacing
    diameter_bound = np.linalg.norm(np.ptp(coords, axis=0))
    scales = []
    while radius <= diameter_bound:
        width = radius / np.sqrt(ndim)
        voxels = np.unique(np.floor(coords / width), axis=0)
        centers = (voxels + 0.5) * width
        neighbors = tree.query_ball_point(centers, radius, return_sorted=True)
        regions = list(dict.fromkeys(tuple(row) for row in neighbors if 0 < len(row) < len(coords)))
        if regions:
            offsets = np.r_[0, np.cumsum([len(row) for row in regions])]
            cells = np.concatenate(regions)
            scales.append(sp.csr_matrix((np.ones(len(cells), dtype=np.float32), cells, offsets),
                                        shape=(len(regions), len(coords))))
        # Double the nominal window volume at each scale.
        radius *= 2 ** (1 / ndim)
    return scales


def _projection_directions(coords: np.ndarray, tree: cKDTree) -> np.ndarray:
    """Derive projections from the capture geometry independently of registration."""
    coordinate_axes = np.eye(coords.shape[1])
    distance, neighbors = tree.query(coords, k=2)
    valid = distance[:, 1] > 0
    if not valid.any():
        return coordinate_axes
    edges = (coords[neighbors[valid, 1]] - coords[valid]) / distance[valid, 1, None]
    if coords.shape[1] == 2:
        # Fourfold and sixfold bond orientation describe square and hexagonal
        # capture lattices even when registered at an oblique angle.
        z = edges[:, 0] + 1j * edges[:, 1]
        harmonics = (4, 6)
        order = np.array([np.mean(z**power) for power in harmonics])
        best = int(np.argmax(np.abs(order)))
        if abs(order[best]) <= np.finfo(float).eps:
            return coordinate_axes
        symmetry = harmonics[best]
        angles = np.angle(order[best]) / symmetry + (2 * np.pi / symmetry) * np.arange(symmetry // 2)
        return np.column_stack((np.cos(angles), np.sin(angles)))
    _, physical = np.linalg.eigh(edges.T @ edges)
    return physical.T


def _spatial_windows(coords: np.ndarray, spacing: float):
    coords = coords - coords.min(axis=0)
    broad, periodic = [], []
    tree = cKDTree(coords)
    for direction in _projection_directions(coords, tree):
        axis = coords @ direction
        axis -= axis.min()
        span = float(axis.max())
        if span <= spacing:
            continue
        extent = span + spacing
        broad.append(axis < np.median(axis))
        order = np.argsort(axis, kind="stable")
        normalized = axis[order] / extent
        boundaries = []
        for mode in range(1, int(extent / (2 * spacing)) + 1):
            phase = (2 * np.pi * mode) * normalized
            for quadrature in (np.cos(phase) >= 0, np.sin(phase) >= 0):
                ends = np.flatnonzero(np.diff(quadrature, prepend=False, append=False))
                boundaries.append(ends)
        offsets = np.r_[0, np.cumsum([len(ends) for ends in boundaries])]
        if offsets[-1] > 0:
            # A half-wave is a union of intervals in sorted coordinate order.
            # Prefix differences avoid a dense mask for every spatial mode.
            signs = np.tile([-1.0, 1.0], offsets[-1] // 2)
            masks = sp.csr_matrix((signs, np.concatenate(boundaries), offsets),
                                  shape=(len(boundaries), len(coords) + 1))
            periodic.append((order, masks))
    axes = sp.csr_matrix(np.stack(broad), dtype=np.float32) if broad else None
    return axes, periodic, _focal_windows(coords, spacing, tree)


def _rarefy(counts: sp.csr_matrix, depths: np.ndarray, rng: np.random.Generator) -> sp.csc_matrix:
    """Draw a common number of molecules without replacement from each spot."""
    common_depth = int(depths.min())
    for i in np.flatnonzero(depths > common_depth):
        a, b = counts.indptr[i : i + 2]
        counts.data[a:b] = rng.multivariate_hypergeometric(counts.data[a:b], common_depth)
    counts.eliminate_zeros()
    return counts.tocsc()


def _two_sided_logtail(observed: np.ndarray, total: np.ndarray, area: np.ndarray, n: int) -> np.ndarray:
    """Log probability of 2x2 tables no more likely than the observed table."""
    mode = np.clip((area + 1) * (total + 1) // (n + 2), 0, np.minimum(area, total))
    log_pmf = hypergeom.logpmf(observed, n, total, area)
    reflect = observed < mode
    # Reflect low observations so the opposite tail is always on the left.
    observed = np.where(reflect, area - observed, observed)
    total = np.where(reflect, n - total, total)
    mode = np.where(reflect, area - mode, mode)
    lo = np.maximum(0, total + area - n) - 1
    hi = mode.copy()
    tolerance = 8 * np.spacing(float(n))
    while np.any(hi - lo > 1):
        mid = (lo + hi) // 2
        included = hypergeom.logpmf(mid, n, total, area) <= log_pmf + tolerance
        search = hi - lo > 1
        lo = np.where(search & included, mid, lo)
        hi = np.where(search & ~included, mid, hi)
    upper = hypergeom.sf(observed - 1, n, total, area)
    lower = hypergeom.cdf(lo, n, total, area)
    at_mode = hypergeom.logpmf(mode, n, total, area) <= log_pmf + tolerance
    p = np.minimum(1, np.maximum(upper, np.exp(log_pmf)) + lower)
    tiny = np.finfo(float).tiny
    log_p = np.log(np.maximum(p, tiny))
    underflow = (p <= tiny) & ~at_mode
    if underflow.any():
        obs = observed[underflow]
        genes = total[underflow]
        sites = area[underflow]
        # The observed table remains part of the tail even when a survival
        # probability cannot be represented in linear floating point.
        log_upper = np.maximum(hypergeom.logsf(obs - 1, n, genes, sites), log_pmf[underflow])
        log_lower = hypergeom.logcdf(lo[underflow], n, genes, sites)
        log_p[underflow] = np.minimum(0, np.logaddexp(log_upper, log_lower))
    return np.where(at_mode, 0, log_p)


def _log_choose(table, n, k):
    return table[n] - table[k] - table[n - k]


def _minimum_logtails(window, area, values, total, log_factorial, limit, cuda):
    """Evaluate exact tails only where the observed mass could improve the minimum."""
    n = len(log_factorial) - 1
    result = np.zeros(len(total))
    if cuda:
        observed = (window @ values).round().to(torch.int64)
    else:
        observed = (window @ values).astype(np.int64)
    log_pmf = _log_choose(log_factorial, total, observed)
    log_pmf += _log_choose(log_factorial, n - total, area - observed)
    log_pmf -= _log_choose(log_factorial, n, area)
    # Include uncertain values near the screen boundary. The exact test below
    # determines the resulting p-value, independently of this shortcut.
    tolerance = 64 * np.spacing(float(n * np.log(max(n, 2))))
    select = (log_pmf <= limit + tolerance) & (total > 0) & (total < n)
    if cuda:
        rows, cols = select.nonzero(as_tuple=True)
        if len(rows) == 0:
            return result
        args = torch.stack((observed[rows, cols], total[cols], area[rows, 0]), dim=1).cpu().numpy()
        cols = cols.cpu().numpy()
    else:
        rows, cols = np.nonzero(select)
        if len(rows) == 0:
            return result
        args = np.column_stack((observed[rows, cols], total[cols], area[rows, 0]))
    tables, inverse = np.unique(args, axis=0, return_inverse=True)
    values = _two_sided_logtail(*tables.T, n)
    np.minimum.at(result, cols, values[inverse.ravel()])
    return result


def _prepare_block(masks, area, factor, batch, device):
    count = len(area)
    for start in range(0, count, batch):
        block = masks[start:start + batch]
        block_area = area[start:start + batch, None]
        if device == "cuda":
            block = torch.sparse_csr_tensor(
                torch.as_tensor(block.indptr, dtype=torch.int64, device=device),
                torch.as_tensor(block.indices, dtype=torch.int64, device=device),
                torch.as_tensor(block.data, device=device), size=block.shape,
            )
            block_area = torch.as_tensor(block_area, device=device)
        yield block, block_area, factor


def _test_pool(counts, windows, spot_indices, adjustment, batch_genes, log_pvalues, device):
    n, genes = counts.shape
    cuda = device == "cuda"
    log_factorial = gammaln(np.arange(n + 1, dtype=np.float64) + 1)
    if cuda:
        log_factorial = torch.as_tensor(log_factorial, device=device)
    broad, periodic, focal = windows
    groups = []
    for family, scales in ((0, [broad] if broad is not None else []), (2, focal)):
        for masks in scales:
            cohort = masks[:, spot_indices]
            area = np.asarray(cohort.sum(axis=1)).ravel().astype(np.int64)
            valid = (area > 0) & (area < n)
            factor = adjustment * len(scales) * masks.shape[0]
            groups.append((family, None, list(_prepare_block(cohort[valid], area[valid], factor, batch_genes, device))))
    if periodic:
        frequency_tests = sum(masks.shape[0] for _, masks in periodic)
        rank = np.full(periodic[0][0].size, -1, dtype=np.int64)
        rank[spot_indices] = np.arange(n)
        for order, masks in periodic:
            mapped = rank[order]
            kept = mapped >= 0
            prefix_map = np.r_[0, kept.cumsum()]
            cohort = sp.csr_matrix((masks.data.copy(), prefix_map[masks.indices], masks.indptr.copy()),
                                   shape=(masks.shape[0], n + 1))
            cohort.sum_duplicates()
            cohort.eliminate_zeros()
            area = (cohort @ np.arange(n + 1, dtype=np.float64)).astype(np.int64)
            valid = (area > 0) & (area < n)
            blocks = list(_prepare_block(cohort[valid], area[valid], adjustment * frequency_tests, batch_genes, device))
            groups.append((1, mapped[kept], blocks))
    for start in range(0, genes, batch_genes):
        stop = min(genes, start + batch_genes)
        block = counts[:, start:stop].toarray()
        median = np.partition(block, n // 2, axis=0)[n // 2]
        # When the median is zero, use detection. The marginal histogram
        # determines the threshold, so this choice precedes the spatial test.
        hits = (block >= np.maximum(median, 1)).astype(np.float32)
        if cuda:
            hits = torch.as_tensor(hits, device=device)
            total = hits.sum(dim=0).to(torch.int64)
        else:
            total = hits.sum(axis=0, dtype=np.int64)
        for family, order, windows_g in groups:
            if not windows_g:
                continue
            values = hits
            if order is not None:
                if cuda:
                    indices = torch.as_tensor(order, device=device)
                    values = torch.zeros((n + 1, stop-start), dtype=torch.float64, device=device)
                    torch.cumsum(hits[indices], 0, dtype=torch.float64, out=values[1:])
                else:
                    values = np.zeros((n + 1, stop-start), dtype=np.float64)
                    np.cumsum(hits[order], axis=0, dtype=np.float64, out=values[1:])
            current = log_pvalues[family, start:stop]
            for masks, area, factor in windows_g:
                log_factor = np.log(factor)
                limit = current - log_factor
                if cuda:
                    limit = torch.as_tensor(limit, device=device)
                tested = _minimum_logtails(masks, area, values, total, log_factorial, limit, cuda)
                np.minimum(current, tested + log_factor, out=current)


def find_count_svgs(
    dec: SpatialComplex,
    counts: np.ndarray | sp.spmatrix,
    gene_names: np.ndarray,
    seed: int,
    batch_genes: int | None,
) -> SVGResult:
    """Test spatial association after conditioning on observed library depth."""
    rng = np.random.default_rng(seed)
    log_pvalues = np.zeros((len(_CATEGORY_NAMES), counts.shape[1]))
    batch = (max(16, min(256, 160_000_000 // dec.N)) if batch_genes is None
             else max(1, int(batch_genes)))
    counts = sp.csr_matrix(counts, dtype=np.int64, copy=True)
    counts.sum_duplicates()
    counts.sort_indices()
    depth = np.asarray(counts.sum(axis=1)).ravel()
    for sample, indices in enumerate(dec.sample_indices):
        indices = indices[depth[indices] > 0]
        if len(indices) < 2:
            continue
        windows = _spatial_windows(dec.coords[indices], dec.h0_per_sample[sample])
        broad, periodic, focal = windows
        family_count = int(broad is not None) + bool(periodic) + bool(focal)
        levels = np.frexp(depth[indices].astype(float))[1]
        # Each nested pool retains every spot that could supply a library at
        # its minimum depth. Cutoffs follow integer powers of two in UMIs.
        pools = [np.flatnonzero(levels >= level) for level in np.unique(levels)]
        pools = [pool for pool in pools if len(pool) >= 2]
        correction = len(pools) * family_count * dec.n_samples
        local_counts = counts[indices]
        for pool in pools:
            rarefied = _rarefy(local_counts[pool], depth[indices[pool]], rng)
            _test_pool(rarefied, windows, pool, correction, batch, log_pvalues, dec.device)
    # Convert for the public p/q output after ranking the spatial families.
    pvalues = np.exp(np.maximum(log_pvalues, np.log(np.finfo(float).tiny)))
    p = pvalues.min(axis=0)
    q = bh_fdr(p)
    category = np.where(q < 0.05, _CATEGORY_NAMES[log_pvalues.argmin(axis=0)], "non_svg")
    scores = -np.log10(np.clip(p, 1e-300, 1))
    table = pd.DataFrame({"gene": gene_names, "score": scores, "p_val": p, "q_val": q,
                          "p_global": pvalues[0], "p_focal": pvalues[2],
                          "p_periodic": pvalues[1], "category": category})
    return SVGResult(table=table, pvals=p, qvals=q, scores=scores, categories=category)
