"""
Native 2D & 3D Discrete Exterior Calculus (DEC) spatial operator with transparent
CPU / PyTorch CUDA multilevel AMG-PCG acceleration scaling from 10^3 to 10^7 cells.

Universal Production Architecture:
  - 2D (N <= 2,000,000): Exact 2D Gabriel-pruned Delaunay complex with barycentric
    cell areas star0 and non-negative clamped cotangent weights star1 >= 0,
    enforcing Neumann no-flux boundaries across tissue tears and empty lumina.
  - 3D of any size (and 2D N > 2,000,000): the same Gabriel-pruned Delaunay complex, found tile by
    tile in linear memory (_delaunay_in_tiles), with 3D FEM dihedral-cotangent stiffness and
    barycentric volumes; bit for bit the same however the tissue is divided into tiles.
  - Anisotropic 3D Serial Sections (discrete z-planes with gap > 2.2 * h0_xy):
    Exact 2D DEC per section coupled across adjacent sections via finite-volume
    prism conductance (star0_2d / dz) and exact slab volumes (star0_2d * dz_local).
  - Multi-Sample / Multi-Donor Cohorts (samples=...): Exact block-diagonal complex
    with per-sample spacing h0_s (zero cross-sample edge leakage even on shared frames).
  - Scattered cells without any tissue between them, or operator="knn_fv": void-pruned
    finite-volume complex of nearest neighbours (k=8 in 2D, k=14 in 3D).
  - Scale-Robust Multilevel Aggregation AMG-PCG (CPU & CUDA): O(1) iterations from
    1 to 128+ cell spacings with explicit convergence verification on exit.
"""
from __future__ import annotations
import copy
from itertools import combinations
import numpy as np
import scipy.sparse as sp
from scipy.fft import fftfreq, rfftfreq, rfftn
from scipy.spatial import Delaunay, cKDTree
from .canonical import canonical_cell_order, _site_scales
from .solver import Smoother, blocks_of, cores, share_out, to_card, torch, use_threads

_QUERIES = 262_144                                                                          # places looked up at once: memory only
_TILE = 16_384                                                                              # sites triangulated at once: memory and time only
_ROUND = 2.0**-10                                                                           # what places are rounded to in the frame of the tissue, in units of the spacing of its cells
_GRAIN = 2.0**-20                                                                           # by a few of these sites are shifted to say which simplices there are where several lie on one sphere


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        if torch is not None and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device == "cuda" and (torch is None or not torch.cuda.is_available()):
        return "cpu"
    return device


def _nearest_site(tree: cKDTree, places, n: int, rank: int = 1) -> np.ndarray:
    """Distance from each of n places to the site that is nearest to it (rank 2: to the next one, for the sites themselves); places(b): those of a block."""
    out = np.empty(n, dtype=np.float64)
    for b in blocks_of(n, _QUERIES) if n else ():
        out[b] = tree.query(places(b), k=(rank,), workers=cores())[0].ravel()
    return out


def _over_copies(site: np.ndarray, n_sites: int, edges: np.ndarray, elen: np.ndarray, weight: np.ndarray, d_floor: float, tie: float):
    """
    A complex over distinct sites, given to all cells that share them. site: of every cell. The weight of an edge is divided among the pairs of cells at its ends, and the cells of one
    site are tied to each other by `tie`, divided among those that each of them has beside it.
    """
    o, many = np.argsort(site, kind="stable"), np.bincount(site, minlength=n_sites)
    first = np.cumsum(many) - many

    def pairs(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        size = many[a] * many[b]
        of = np.repeat(np.arange(len(a)), size)
        at = np.arange(len(of)) - np.repeat(np.cumsum(size) - size, size)
        return of, o[first[a[of]] + at // many[b[of]]], o[first[b[of]] + at % many[b[of]]]

    of, i, j = pairs(edges[:, 0], edges[:, 1])
    shared = np.flatnonzero(many > 1)
    at_one, p, q = pairs(shared, shared)
    once = p < q
    at_one, p, q = at_one[once], p[once], q[once]
    ends = np.column_stack([np.concatenate([np.minimum(i, j), p]), np.concatenate([np.maximum(i, j), q])]).astype(np.int64)
    return (
        ends, np.concatenate([elen[of], np.full(len(p), d_floor)]),
        np.concatenate([weight[of] / (many[edges[of, 0]] * many[edges[of, 1]]), tie / (many[shared[at_one]] - 1.0)]),
    )


def _with_other_diagonals(S: np.ndarray, beside: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Triangles, and of what share each is there. Where four sites lie on one circle, as on a square grid, either diagonal between them would do, and which one is found hangs on how the grid
    lies: so both are taken, each half. beside: the triangle across the side that faces each corner, or -1. Also every such diagonal, once.
    """
    far = np.empty(S.shape)
    for k in range(3):
        u, v = x[S[:, k - 2]] - x[S[:, k]], x[S[:, k - 1]] - x[S[:, k]]
        far[:, k] = np.sum(u * v, axis=1) / np.maximum(np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]), 1e-300)
    t, k = np.nonzero(beside >= 0)
    other = beside[t, k]
    k_ = np.argmax(beside[other] == t[:, None], axis=1)
    on_circle = np.abs(far[t, k] + far[other, k_]) < 1e-9                                   # the angles that face the side make half a turn
    t, k, other, k_ = t[on_circle], k[on_circle], other[on_circle], k_[on_circle]
    alone = (np.bincount(t, minlength=len(S)) == 1)
    once = (t < other) & alone[t] & alone[other]
    t, k, other, k_ = t[once], k[once], other[once], k_[once]
    a, b, p, q = S[t, k - 2], S[t, k - 1], S[t, k], S[other, k_]                            # sides ab before, pq as well
    share = np.ones(len(S) + 2 * len(t))
    share[np.concatenate([t, other, np.arange(len(S), len(share))])] = 0.5
    return np.vstack([S, np.column_stack([p, q, a]), np.column_stack([p, q, b])]), share, np.sort(np.vstack([np.column_stack([a, b]), np.column_stack([p, q])]), axis=1)


def _exact_delaunay_2d(coords2d: np.ndarray, h0: float, r_char: float):
    """Exact 2D Gabriel-pruned Delaunay complex with non-negative finite-volume weights."""
    N = coords2d.shape[0]
    ord_c = canonical_cell_order(coords2d)
    c_ord = coords2d[ord_c]
    # Exact symmetric handling of duplicate coordinates: triangulate unique coordinates once
    # and expand edges/weights symmetrically across coincident cells so row order never affects topology.
    uniq_c, inv_ord, cnt_u = np.unique(c_ord, axis=0, return_inverse=True, return_counts=True)
    if len(uniq_c) < N and len(uniq_c) >= 4:
        edges_u, elen_u, star0_u, star1_u, area_u, perim_u = _exact_delaunay_2d(uniq_c, h0, r_char)
        inv_orig = np.empty(N, dtype=np.int64)
        inv_orig[ord_c] = inv_ord
        edges_exp, elen_exp, star1_exp = _over_copies(inv_orig, len(uniq_c), edges_u, elen_u, star1_u, max(1e-3 * h0, 1e-300), 1.0)
        star0_exp = star0_u[inv_orig] / cnt_u[inv_orig].astype(np.float64)
        return edges_exp, elen_exp, star0_exp, star1_exp, area_u, perim_u

    try:
        c_unit = (c_ord - c_ord.mean(axis=0, keepdims=True)) / max(h0, 1e-300); tri = Delaunay(c_unit)
    except Exception as exc:
        rng_j = np.random.default_rng(0)
        coords_j = c_ord + rng_j.normal(0.0, max(h0 * 1e-5, 1e-300), size=c_ord.shape)
        try:
            tri = Delaunay((coords_j - coords_j.mean(axis=0, keepdims=True)) / max(h0, 1e-300))
        except Exception:
            raise ValueError(f"2D spatial coordinates could not be triangulated: {exc}") from exc

    simplices, share, diagonals = _with_other_diagonals(tri.simplices, tri.neighbors, c_ord)
    simplices, diagonals = ord_c[simplices], np.sort(ord_c[diagonals], axis=1)
    del tri
    e01, e12, e20 = simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [2, 0]]
    all_e = np.sort(np.vstack([e01, e12, e20]), axis=1)
    del e01, e12, e20
    pack = all_e[:, 0].astype(np.int64) * N + all_e[:, 1].astype(np.int64)
    _, uniq_i, inv_pack = np.unique(pack, return_index=True, return_inverse=True)
    inv_pack = inv_pack.ravel()
    edges = all_e[uniq_i]
    n_uniq_e = len(edges)
    either = np.ones(n_uniq_e)
    either[np.searchsorted(pack[uniq_i], diagonals[:, 0].astype(np.int64) * N + diagonals[:, 1])] = 0.5
    del pack, all_e, uniq_i

    elen = np.linalg.norm(coords2d[edges[:, 1]] - coords2d[edges[:, 0]], axis=1)
    tree = cKDTree(coords2d)
    dm = _nearest_site(tree, lambda b: 0.5 * (coords2d[edges[b, 0]] + coords2d[edges[b, 1]]), len(edges))

    # Local adaptive endpoint scale: preserves global void/lumen pruning across dense walls (min endpoint scale)
    # while keeping diffuse subpopulations (<5% of cells) fully connected at their own local spacing.
    h_loc = _nearest_site(tree, lambda b: coords2d[b], N, 2)
    del tree
    void_cut_glob = max(1.5 * r_char, 2.2 * h0)
    h_min_e = np.minimum(h_loc[edges[:, 0]], h_loc[edges[:, 1]])
    void_cut_e = np.maximum(void_cut_glob, 2.2 * h_min_e)
    h_short_e = np.maximum(h0, h_min_e)
    is_gabriel = dm >= 0.48 * elen
    keep = (elen <= void_cut_e) & (is_gabriel | (elen <= 1.5 * h_short_e))
    del dm, h_min_e, void_cut_e, h_short_e, is_gabriel
    edges = edges[keep]
    elen = np.maximum(elen[keep], max(1e-3 * h0, 1e-300))

    # Exact 0-ULP cotangent accumulation via inv_pack bincount (every planar Delaunay edge has <= 2 triangles,
    # and IEEE-754 float64 addition of two terms is strictly commutative -> zero W_cot CSR allocation!):
    p0, p1, p2 = coords2d[simplices[:, 0]], coords2d[simplices[:, 1]], coords2d[simplices[:, 2]]
    n_tri = len(simplices)
    cot_sum = np.zeros(n_uniq_e, dtype=np.float64)
    c_fl = max(1e-12 * h0 * h0, 1e-300)
    for idx_k, (pa, pb, po) in enumerate(((p0, p1, p2), (p1, p2, p0), (p2, p0, p1))):
        du = pa - po
        dv = pb - po
        dot_uv = du[:, 0] * dv[:, 0] + du[:, 1] * dv[:, 1]
        cross_uv = np.abs(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])
        cot_k = 0.5 * np.clip(dot_uv / np.maximum(cross_uv, c_fl), 0.0, 20.0)
        cot_sum += np.bincount(inv_pack[idx_k * n_tri : (idx_k + 1) * n_tri], weights=share * cot_k, minlength=n_uniq_e)
        del du, dv, dot_uv, cross_uv, cot_k
    del inv_pack
    star1 = np.maximum(cot_sum[keep], 0.05 * either[keep]) if len(edges) > 0 else np.empty(0, dtype=np.float64)
    del cot_sum, keep

    tri_area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    e_max_tri = np.maximum.reduce([
        np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1), np.linalg.norm(p0 - p2, axis=1)
    ])
    t_hmin = np.minimum.reduce([h_loc[simplices[:, 0]], h_loc[simplices[:, 1]], h_loc[simplices[:, 2]]])
    good_tri = e_max_tri <= np.maximum(void_cut_glob, 2.2 * t_hmin)
    star0 = np.zeros(N, dtype=np.float64)
    if np.any(good_tri):
        ta = share[good_tri] * tri_area[good_tri] / 3.0
        st = simplices[good_tri]
        np.add.at(star0, st[:, 0], ta)
        np.add.at(star0, st[:, 1], ta)
        np.add.at(star0, st[:, 2], ta)
    med_area = float(np.median(star0[star0 > 0])) if np.any(star0 > 0) else (h0 ** 2)
    star0 = np.clip(np.where(star0 > 0.05 * med_area, star0, med_area), 0.05 * med_area, 4.0 * med_area)

    area = float(np.sum(star0))
    if np.any(good_tri):
        gt = simplices[good_tri]
        ge = np.sort(np.vstack([gt[:, [0, 1]], gt[:, [1, 2]], gt[:, [2, 0]]]), axis=1)
        gpack = ge[:, 0].astype(np.int64) * N + ge[:, 1].astype(np.int64)
        gkey, uidx, of_ge = np.unique(gpack, return_index=True, return_inverse=True)
        sides_ge = np.bincount(of_ge.ravel(), np.tile(share[good_tri], 3))
        sides_ge[np.isin(gkey, diagonals[:, 0].astype(np.int64) * N + diagonals[:, 1])] = 2.0
        bnd = ge[uidx[sides_ge < 1.25]]
        perim = float(np.sum(np.linalg.norm(coords2d[bnd[:, 1]] - coords2d[bnd[:, 0]], axis=1)))
    else:
        perim = 4.0 * np.sqrt(area)
    return edges, elen, star0, star1, area, perim



def _along_stack(c: np.ndarray) -> np.ndarray | None:
    """
    A stack of serial sections (centred, 3D), however it lies in space, turned so that its sections lie across the third axis; None if it is no stack. Neighbours lie in the same section:
    the direction in which the steps between them have least extent, each counting for less the longer it is, is the one that the sections are stacked along.
    """
    if len(c) < 8:                                                                          # a stack has two sections or more, of four cells or more
        return None
    d, near = cKDTree(c).query(c, k=min(7, len(c)), workers=cores())
    if not np.any(d[:, 1] > 0.0):
        return None
    step = (c[near[:, 1:]] - c[:, None]).reshape(-1, 3)
    w = np.exp(-np.einsum("ij,ij->i", step, step) / float(np.median(d[d[:, 1] > 0.0, 1])) ** 2)
    V = np.linalg.eigh((w[:, None] * step).T @ step)[1][:, ::-1]
    turned = c @ (V * [1.0, np.sign(np.linalg.det(V)), 1.0])
    return turned if _detect_serial_sections_3d(turned, _site_scales(turned)[0]) is not None else None


def _detect_serial_sections_3d(coords3d: np.ndarray, h0_xy: float):
    """Detect stacked discrete z-sections whose inter-slice gap exceeds isotropic 2.2 * h0_xy."""
    z = coords3d[:, 2]
    z_step = max(1e-4 * h0_xy, 1e-300); z_round = np.round(z / z_step) * z_step
    uniq_z, inv = np.unique(z_round, return_inverse=True)
    if len(uniq_z) < 2:
        return None
    # Verify each plane has >= 4 cells and inter-plane spacing >> h0_xy
    counts = np.bincount(inv)
    if int(np.min(counts)) < 4:
        return None
    dzs = np.diff(uniq_z)
    if float(np.median(dzs)) <= 2.2 * h0_xy:
        return None
    return uniq_z, inv, dzs


def _serial_section_dec_3d(coords3d: np.ndarray, uniq_z: np.ndarray, z_inv: np.ndarray, dzs: np.ndarray, h0_xy: float, r_char_xy: float):
    """2D DEC per serial section coupled across adjacent sections via finite-volume prism edges."""
    N = coords3d.shape[0]
    n_slices = len(uniq_z)
    # Local slab thickness dz_local per slice (half-gap to left + half-gap to right)
    dz_local = np.empty(n_slices, dtype=np.float64)
    dz_local[0] = dzs[0]
    dz_local[-1] = dzs[-1]
    if n_slices > 2:
        dz_local[1:-1] = 0.5 * (dzs[:-1] + dzs[1:])

    all_u, all_v, all_elen, all_s1 = [], [], [], []
    star0_3d = np.zeros(N, dtype=np.float64)
    star0_2d_all = np.zeros(N, dtype=np.float64)
    slice_indices = []
    slice_xy = []
    total_perim_lat = 0.0
    total_area_caps = 0.0

    slice_h0: list[float] = []
    slice_rchar: list[float] = []
    for s_i in range(n_slices):
        idx_s = np.where(z_inv == s_i)[0]
        c2 = coords3d[idx_s, :2]
        slice_indices.append(idx_s)
        slice_xy.append(c2)
        h0_s, _, _, r_char_s = _site_scales(c2)
        slice_h0.append(h0_s)
        slice_rchar.append(r_char_s)
        e_s, el_s, s0_s, s1_s, area_s, perim_s = _exact_delaunay_2d(c2, h0_s, r_char_s)
        dz_s = float(dz_local[s_i])
        star0_2d_all[idx_s] = s0_s
        star0_3d[idx_s] = s0_s * dz_s
        # In-plane 3D prism stiffness integrates along thickness dz_s -> star1_xy = star1_2d * dz_s
        all_u.append(idx_s[e_s[:, 0]])
        all_v.append(idx_s[e_s[:, 1]])
        all_elen.append(el_s)
        all_s1.append(s1_s * dz_s)
        total_perim_lat += perim_s * dz_s
        if s_i == 0 or s_i == n_slices - 1:
            total_area_caps += area_s

    # Inter-slice prism edges between adjacent planes (s_i <-> s_i + 1) using per-slice local scales
    for s_i in range(n_slices - 1):
        xy_cut = max(1.5 * max(slice_rchar[s_i], slice_rchar[s_i + 1]), 2.2 * max(slice_h0[s_i], slice_h0[s_i + 1]))
        idx_a, idx_b = slice_indices[s_i], slice_indices[s_i + 1]
        xy_a, xy_b = slice_xy[s_i], slice_xy[s_i + 1]
        dz_gap = float(dzs[s_i])
        tree_b = cKDTree(xy_b)
        d_ab, nn_b = tree_b.query(xy_a, k=1, workers=cores())
        tree_a = cKDTree(xy_a)
        d_ba, nn_a = tree_a.query(xy_b, k=1, workers=cores())

        ok_ab = d_ab <= xy_cut
        ok_ba = d_ba <= xy_cut
        ua = idx_a[ok_ab]; vb = idx_b[nn_b[ok_ab]]
        ub = idx_b[ok_ba]; va = idx_a[nn_a[ok_ba]]
        eu = np.minimum(np.concatenate([ua, va]), np.concatenate([vb, ub]))
        ev = np.maximum(np.concatenate([ua, va]), np.concatenate([vb, ub]))
        if len(eu) == 0:
            continue
        pack = eu.astype(np.int64) * N + ev.astype(np.int64)
        _, ui = np.unique(pack, return_index=True)
        eu, ev = eu[ui], ev[ui]
        d3 = np.linalg.norm(coords3d[ev] - coords3d[eu], axis=1)
        # Exact 3D finite-volume prism conductance across face area A_face = 0.5*(star0_2d[u]+star0_2d[v]):
        # w_z = A_face / dz_gap
        a_face = 0.5 * (star0_2d_all[eu] + star0_2d_all[ev])
        w_z = np.maximum(a_face / max(dz_gap, 1e-300), 0.05 * (h0_xy ** 2) / max(dz_gap, 1e-300))
        all_u.append(eu)
        all_v.append(ev)
        all_elen.append(np.maximum(d3, max(1e-3 * h0_xy, 1e-300)))
        all_s1.append(w_z)

    edges = np.column_stack([np.concatenate(all_u), np.concatenate(all_v)]).astype(np.int64)
    elen = np.concatenate(all_elen)
    star1 = np.concatenate(all_s1)
    vol = float(np.sum(star0_3d))
    surf = float(total_perim_lat + total_area_caps)
    return edges, elen, star0_3d, star1, vol, surf


def _tiles(x: np.ndarray, reach: float) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """
    The sites in parts of at most _TILE that lie together: a part is halved across its longest side until it is small enough. For each of them its sites, all sites in the box around them
    that is wider by `reach` on every side (both in ascending order), and the lowest and the highest corner of this box.
    """
    out, todo = [], [(np.arange(len(x)), np.arange(len(x)))]
    while todo:
        own, near = todo.pop()
        low, high = x[own].min(axis=0), x[own].max(axis=0)
        near = near[np.all((x[near] >= low - reach) & (x[near] <= high + reach), axis=1)]
        if len(own) <= _TILE:
            out.append((own, near, low - reach, high + reach))
            continue
        o = own[np.argsort(x[own, int(np.argmax(high - low))], kind="stable")]
        todo += [(np.sort(o[len(o) // 2 :]), near), (np.sort(o[: len(o) // 2]), near)]
    return out


def _flat_or_ball(q: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Of simplices with the corners q: d! times the volume, and centre (from the first corner) and radius of the ball through all corners."""
    D = np.stack([p - q[0] for p in q[1:]], axis=1)
    square = np.einsum("nij,nij->ni", D, D)
    if D.shape[2] == 3:
        turned = np.stack([np.cross(D[:, 1], D[:, 2]), np.cross(D[:, 2], D[:, 0]), np.cross(D[:, 0], D[:, 1])], axis=1)
    else:
        turned = np.stack([np.column_stack([D[:, 1, 1], -D[:, 1, 0]]), np.column_stack([-D[:, 0, 1], D[:, 0, 0]])], axis=1)
    size = np.einsum("ni,ni->n", D[:, 0], turned[:, 0])
    centre = 0.5 * np.einsum("ni,nij->nj", square, turned) / np.where(size == 0.0, 1.0, size)[:, None]
    return np.abs(size), centre, np.sqrt(np.einsum("ni,ni->n", centre, centre))


def _stiffness_of_edge(q: list[np.ndarray], a: int, b: int, h0: float) -> np.ndarray:
    """What simplices with the corners q give to the edge between the corners a and b: half the cotangent of the angle that faces it, in 3D times a third of the edge that it is at."""
    c, *rest = [k for k in range(len(q)) if k not in (a, b)]
    if not rest:
        n1, n2 = q[a] - q[c], q[b] - q[c]
        return 0.5 * np.clip(np.sum(n1 * n2, axis=1) / np.maximum(np.abs(n1[:, 0] * n2[:, 1] - n1[:, 1] * n2[:, 0]), max(1e-12 * h0**2, 1e-300)), 0.0, 20.0)
    along = q[rest[0]] - q[c]
    n1, n2 = np.cross(q[a] - q[c], along), np.cross(q[b] - q[c], along)
    return np.linalg.norm(along, axis=1) * np.clip(np.sum(n1 * n2, axis=1) / np.maximum(np.linalg.norm(np.cross(n1, n2), axis=1), max(1e-12 * h0**4, 1e-300)), 0.0, 20.0) / 6.0


def _delaunay_in_tiles(x: np.ndarray, h0: float, r_char: float):
    """
    Gabriel-pruned Delaunay complex of distinct sites x (2D or 3D, in canonical order) of any number, in time and memory that grow with it.

    Tissue is what the simplices cover whose edges are all short, no longer than `cut` at their corners; empty space is what is left. Every one of them that has a corner in a tile is found
    from the sites of the tile and those around it that are within reach: the ball through its corners is empty of all sites, so it is empty of these. The other way round, a simplex found
    there is one of the whole tissue if no other site lies in its ball. The ball is inside the box of the tile, or the tree of all sites is asked. So the complex does not depend on how the
    sites are divided, and as every sum runs over simplices sorted by their corners, not a bit of it does. Where sites lie on a common sphere, as on a grid, shifts by a
    hundred-thousandth of the spacing say which simplices there are, the same in every tile; those that are flat (their height is less than places are rounded to) have neither volume nor stiffness.

    An edge is kept if it is no longer than `cut` and either belongs to the tissue and is short or has no site in the ball around its middle, or joins two sites across empty space with no
    other site in that ball. Returns the edges with their lengths, stiffness and whether a simplex has given it, the volume of the cells, and what every cell has of the surface.
    """
    N, d = x.shape
    tree, wide = cKDTree(x), max(1.5 * r_char, 2.2 * h0)
    h = _nearest_site(tree, lambda b: x[b], N, 2)
    cut, corners = np.maximum(wide, 2.2 * h), range(d + 1)
    y = x + np.random.default_rng(0).uniform(-8.0, 8.0, (N, d)) * h0 * _GRAIN
    tree = cKDTree(y)
    sides = [(a, b) for a in corners for b in corners if a < b]

    def triangulated(y: np.ndarray) -> np.ndarray:
        try:
            return Delaunay(y).simplices
        except Exception:                                                                  # all on a line, or nearly
            try:
                return Delaunay(y + np.random.default_rng(0).normal(0.0, 1e-5, y.shape)).simplices
            except Exception as exc:
                raise ValueError(f"{d}D spatial coordinates could not be {'tetrahedralized' if d == 3 else 'triangulated'}: {exc}") from exc

    def of_tile(tile: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]):
        own, near, low, high = tile
        if len(near) < N and len(lonely := own[cut[own] > wide]):
            near = np.unique(np.concatenate([near, *(np.asarray(q, dtype=np.int64) for q in tree.query_ball_point(x[lonely], cut[lonely]))]))
        p, n = x[near], len(near)
        mine = np.zeros(n, dtype=bool)
        mine[np.searchsorted(near, own)] = True
        S = np.sort(triangulated((y[near] - 0.5 * (low + high)) / h0), axis=1).astype(np.int64)
        S = S[mine[S].any(axis=1)]
        pairs = np.unique(np.concatenate([(S[:, a] * n + S[:, b])[mine[S[:, a]]] for a, b in sides]))
        S = S[np.max([np.linalg.norm(p[S[:, b]] - p[S[:, a]], axis=1) for a, b in sides], axis=0) <= cut[near[S]].min(axis=1)]
        S = S[np.lexsort(S.T[::-1])]
        size = _flat_or_ball([p[S[:, k]] for k in corners])[0]
        solid = size > _ROUND * h0**d
        if n < N:
            _, centre, radius = _flat_or_ball([y[c] for c in near[S].T])
            centre += y[near[S[:, 0]]]
            doubt = np.flatnonzero(solid & np.any((centre - radius[:, None] < low + 8.0 * _GRAIN * h0) | (centre + radius[:, None] > high - 8.0 * _GRAIN * h0), axis=1))
            there = np.ones(len(S), dtype=bool)
            there[doubt] = tree.query(centre[doubt], k=1)[0] >= radius[doubt] * (1.0 - 1e-9) if len(doubt) else True
            S, size, solid = S[there], size[there], solid[there]

        skin = np.zeros(n)                                                                  # sides that belong to one simplex only
        faces = [np.delete(S, k, axis=1) for k in corners]
        faces = np.concatenate([f[mine[f[:, 0]]] for f in faces])
        key = faces @ np.array([n**k for k in range(d)][::-1], dtype=np.int64)
        _, at, times = np.unique(key, return_index=True, return_counts=True)
        q = [p[c] for c in faces[at[times == 1]].T]
        area = np.linalg.norm(q[1] - q[0], axis=1) if d == 2 else 0.5 * np.linalg.norm(np.cross(q[1] - q[0], q[2] - q[0]), axis=1)
        skin += np.bincount(faces[at[times == 1], 0], area, n)

        S, size = S[solid], size[solid] / (2.0 * (d + 1) if d == 2 else 6.0 * (d + 1))
        q, volume, stiff, inside = [p[S[:, k]] for k in corners], np.zeros(n), np.zeros(len(pairs)), np.zeros(len(pairs), dtype=bool)
        for k in corners:
            volume += np.bincount(S[:, k], size, n)
        for a, b in sides:
            here = mine[S[:, a]]
            at = np.searchsorted(pairs, S[here, a] * n + S[here, b])
            stiff += np.bincount(at, _stiffness_of_edge([c[here] for c in q], a, b, h0), len(pairs))
            inside[at] = True

        i, j = np.divmod(pairs, n)
        length = np.linalg.norm(p[j] - p[i], axis=1)
        keep = length <= np.minimum(cut[near[i]], cut[near[j]])
        ask = np.flatnonzero(keep & ~(inside & (length <= 1.5 * np.maximum(h0, np.minimum(h[near[i]], h[near[j]])))))
        if len(ask):
            keep[ask] = tree.query(0.5 * (p[i[ask]] + p[j[ask]]), k=1)[0] >= np.where(inside[ask], 0.48, 0.5 - 16.0 * _GRAIN) * length[ask]
        i, j = i[keep], j[keep]
        return near[i], near[j], length[keep], stiff[keep], inside[keep], own, volume[mine], skin[mine]

    parts = share_out(of_tile, _tiles(x, 2.0 * wide))
    i, j, length, stiff, inside = (np.concatenate([q[k] for q in parts]) for k in range(5))
    volume, skin = np.empty(N), np.empty(N)
    for q in parts:
        volume[q[5]], skin[q[5]] = q[6], q[7]
    o = np.lexsort((j, i))
    return np.column_stack([i[o], j[o]]), length[o], stiff[o], inside[o], volume, skin


def _tissue_complex(coords: np.ndarray, h0: float, r_char: float):
    """
    The complex of _delaunay_in_tiles() for cells in any order, some of which may share a place, with volumes and weights as the smoothing takes them: no cell has less than 1/20 or more
    than 4 times the volume of the median cell, no edge less than 1/20 of its spacing as weight; in 3D the weights are scaled so that a straight slope has the energy that it has in space.
    Last value: whether there is no tissue, only scattered cells, and neighbours have taken its place.
    """
    n, d = coords.shape
    order = canonical_cell_order(coords)
    site, of, many = np.unique(coords[order], axis=0, return_inverse=True, return_counts=True)
    where = np.empty(n, dtype=np.int64)
    where[order] = of.ravel()
    if len(site) < d + 2:                                                                  # too few places for simplices: every cell counts as a site of its own
        site, where, many = coords[order], np.argsort(order), np.ones(n, dtype=np.int64)
    edges, elen, stiff, inside, volume, skin = _delaunay_in_tiles(site, h0, r_char)
    if not inside.any():
        return (*_void_pruned_knn_nd(coords, h0, r_char), True)
    elen = np.maximum(elen, max(1e-3 * h0, 1e-300))
    usual = float(np.median(volume[volume > 0.0]))
    volume = np.clip(np.where(volume > 0.05 * usual, volume, usual), 0.05 * usual, 4.0 * usual)
    weight, measure = np.maximum(stiff, 0.05 * h0 ** (d - 2)), float(np.sum(volume))
    if d == 3:
        slope = float(np.sum(weight * elen**2)) / 3.0
        weight = weight * (measure / slope) if slope > 0.0 else weight
    if len(site) < n:
        edges, elen, weight = _over_copies(where, len(site), edges, elen, weight, max(1e-3 * h0, 1e-300), h0 ** (d - 2))
    else:
        edges = np.sort(np.argsort(where)[edges], axis=1)
    o = np.lexsort((edges[:, 1], edges[:, 0]))
    return edges[o], elen[o], volume[where] / many[where], weight[o], measure, float(np.sum(skin)), False


def _finalize_large_n_fv_weights(N: int, edges: np.ndarray, elen: np.ndarray, h0: float, ndim: int = 2):
    """Unified CPU/GPU finite-volume cell measure & continuum-Laplacian scale-matched weights in 2D or 3D."""
    sum_ld = np.zeros(N, dtype=np.float64)
    cnt_n = np.zeros(N, dtype=np.float64)
    ed = elen ** ndim
    np.add.at(sum_ld, edges[:, 0], ed)
    np.add.at(sum_ld, edges[:, 1], ed)
    np.add.at(cnt_n, edges[:, 0], 1.0)
    np.add.at(cnt_n, edges[:, 1], 1.0)
    mean_ld = np.where(cnt_n > 0, sum_ld / np.maximum(cnt_n, 1.0), h0 ** ndim)
    geom_factor = 0.47 if ndim == 2 else 0.35
    star0 = np.clip(geom_factor * mean_ld, 0.05 * (h0 ** ndim), 4.0 * (h0 ** ndim))

    w_raw = np.maximum((h0 / elen) * np.exp(-0.25 * (elen / h0) ** 2), 0.05)
    measure = float(np.sum(star0))
    dirichlet_lin = float(np.sum(w_raw * (elen ** 2))) / float(ndim)
    star1 = w_raw * (measure / max(dirichlet_lin, 1e-300))
    boundary = (4.0 * np.sqrt(measure)) if ndim == 2 else (6.0 * (measure ** (2.0 / 3.0)))
    return star0, star1, measure, boundary


def _void_pruned_knn_nd(coords: np.ndarray, h0: float, r_char: float, device: str = "cpu"):
    """Symmetric, row-order-invariant, float64-centered continuum-scale-matched void-pruned kNN FV complex."""
    # Build in canonical spatial order so equidistant neighbor ties (e.g. cubic 3D lattices)
    # and all edge sums are strictly invariant to caller row permutations.
    order = canonical_cell_order(coords)
    edges, elen, volume, weight, measure, boundary = _knn_in_order(coords[order], h0, r_char, device)
    edges = order[edges]
    edges.sort(axis=1)
    mass = np.empty_like(volume)
    mass[order] = volume
    return edges, elen, mass, weight, measure, boundary


def _knn_in_order(coords: np.ndarray, h0: float, r_char: float, device: str):
    N, ndim = coords.shape
    k_nbr = 8 if ndim == 2 else 14
    void_cut = max(1.5 * r_char, 2.2 * h0)
    d_floor = max(1e-3 * h0, 1e-300)

    if ndim == 2 and device == "cuda" and torch is not None and torch.cuda.is_available():
        # Center in float64 BEFORE float32 cast so large mosaic offsets (1e6-1e7) preserve sub-micron precision!
        mins64 = coords.min(axis=0, keepdims=True)
        c_centered = (coords - mins64).astype(np.float32)
        c_t = torch.from_numpy(np.ascontiguousarray(c_centered)).cuda()
        cell_size = float(void_cut)
        gx = torch.floor(c_t[:, 0] / cell_size).to(torch.int64)
        gy = torch.floor(c_t[:, 1] / cell_size).to(torch.int64)
        ny = int(gy.max().item()) + 3
        key = gx * ny + gy
        order = torch.argsort(key)
        key_s = key[order]
        c_s = c_t[order]

        uniq_k, counts = torch.unique_consecutive(key_s, return_counts=True)
        starts = torch.zeros_like(uniq_k)
        starts[1:] = torch.cumsum(counts[:-1], dim=0)
        max_b = int(counts.max().item())
        if max_b <= 64 and N <= 12_000_000:
            u_list, v_list, d_list = [], [], []
            chunk = 500_000
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                cx = c_s[s0:s1]
                kx = gx[order[s0:s1]]
                ky = gy[order[s0:s1]]
                idx_self = torch.arange(s0, s1, device="cuda", dtype=torch.int64)
                best_d = torch.full((s1 - s0, k_nbr), float(void_cut * 1.01), device="cuda", dtype=torch.float32)
                best_j = torch.full((s1 - s0, k_nbr), -1, device="cuda", dtype=torch.int64)
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        nk = (kx + ox) * ny + (ky + oy)
                        pos = torch.searchsorted(uniq_k, nk)
                        valid_b = pos < uniq_k.shape[0]
                        pos_c = pos.clamp_max(uniq_k.shape[0] - 1)
                        valid_b = valid_b & (uniq_k[pos_c] == nk)
                        st = torch.where(valid_b, starts[pos_c], torch.zeros_like(pos_c))
                        cnt = torch.where(valid_b, counts[pos_c], torch.zeros_like(pos_c))
                        max_c = int(cnt.max().item()) if valid_b.any() else 0
                        if max_c == 0:
                            continue
                        for slot in range(max_c):
                            has_s = slot < cnt
                            if not has_s.any():
                                break
                            cand_j = (st + slot).clamp_max(N - 1)
                            diff = c_s[cand_j] - cx
                            dist = torch.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + 1e-12)
                            ok = has_s & (cand_j != idx_self) & (dist <= void_cut)
                            worst_val, worst_pos = best_d.max(dim=1)
                            better = ok & (dist < worst_val)
                            if better.any():
                                rows_b = torch.nonzero(better, as_tuple=False).squeeze(1)
                                best_d[rows_b, worst_pos[rows_b]] = dist[rows_b]
                                best_j[rows_b, worst_pos[rows_b]] = cand_j[rows_b]
                valid_e = best_j >= 0
                r_idx = idx_self[:, None].expand_as(best_j)[valid_e]
                c_idx = best_j[valid_e]
                dd = best_d[valid_e]
                orig_u = order[r_idx]
                orig_v = order[c_idx]
                u_list.append(torch.minimum(orig_u, orig_v))
                v_list.append(torch.maximum(orig_u, orig_v))
                d_list.append(dd)

            u_t = torch.cat(u_list)
            v_t = torch.cat(v_list)
            d_t = torch.cat(d_list).clamp_min(float(d_floor))
            pack_t = u_t * N + v_t
            p_order = torch.argsort(pack_t)
            pack_s = pack_t[p_order]
            is_new = torch.ones_like(pack_s, dtype=torch.bool)
            is_new[1:] = pack_s[1:] != pack_s[:-1]
            keep_idx = p_order[is_new]
            edges = np.column_stack([u_t[keep_idx].cpu().numpy(), v_t[keep_idx].cpu().numpy()])
            elen = d_t[keep_idx].cpu().numpy().astype(np.float64)
            star0, star1, area, perim = _finalize_large_n_fv_weights(N, edges, elen, h0, ndim=2)
            return edges, elen, star0, star1, area, perim

    tree = cKDTree(coords)
    u_parts, v_parts, d_parts = [], [], []
    for b in blocks_of(N, _QUERIES):
        dists, idxs = tree.query(coords[b], k=min(k_nbr + 1, N), workers=cores())
        src = np.repeat(np.arange(b.start, b.stop, dtype=np.int64), dists.shape[1] - 1)
        dst, d = idxs[:, 1:].ravel().astype(np.int64), dists[:, 1:].ravel()
        keep = (d <= void_cut) & (src != dst)
        u_parts.append(np.minimum(src[keep], dst[keep]))
        v_parts.append(np.maximum(src[keep], dst[keep]))
        d_parts.append(np.maximum(d[keep], d_floor))
    u, v, d = np.concatenate(u_parts), np.concatenate(v_parts), np.concatenate(d_parts)
    del u_parts, v_parts, d_parts
    pack = u * N + v
    _, uniq_idx = np.unique(pack, return_index=True)
    edges = np.column_stack([u[uniq_idx], v[uniq_idx]])
    elen = d[uniq_idx]
    star0, star1, measure, boundary = _finalize_large_n_fv_weights(N, edges, elen, h0, ndim=ndim)
    return edges, elen, star0, star1, measure, boundary


def _build_single_sample_geometry(raw_c: np.ndarray, device: str, operator: str, seed: int):
    """Build single-sample 2D, 3D, or anisotropic serial-section 3D DEC geometry."""
    N, ndim = raw_c.shape
    h0, L_omega, lams, r_char = _site_scales(raw_c)

    # Check for anisotropic serial-section 3D stacks (z-gap > 2.2 * h0):
    # Use the exact 3D 1-NN spacing h0 (for any true serial stack with dz > 2.2 * h0_xy,
    # every cell's 3D 1-NN lies strictly within its own z-plane so h0_3d == h0_xy exactly,
    # while isotropic 3D lattices retain h0 == dz and are never misclassified!).
    if ndim == 3 and operator != "knn_fv":
        ser = _detect_serial_sections_3d(raw_c, h0)
        if ser is not None:
            uniq_z, z_inv, dzs = ser
            # Per-slice xy r_char on first slice
            s0_xy = raw_c[z_inv == 0, :2]
            tree0 = cKDTree(s0_xy)
            dk0, _ = tree0.query(s0_xy, k=min(5, len(s0_xy)), workers=cores())
            r_char_xy = float(np.percentile(dk0[:, -1], 95))
            edges, elen, star0, star1, vol, surf = _serial_section_dec_3d(
                raw_c, uniq_z, z_inv, dzs, h0, r_char_xy
            )
            return edges, elen, star0, star1, vol, surf, h0, L_omega, lams, "serial_section_dec_3d"

    if operator != "knn_fv" and ndim == 2 and N <= 2_000_000:
        edges, elen, star0, star1, measure, boundary = _exact_delaunay_2d(raw_c, h0, r_char)
        op_mode = "delaunay_dec_2d"
    elif operator != "knn_fv":
        edges, elen, star0, star1, measure, boundary, scattered = _tissue_complex(raw_c, h0, r_char)
        op_mode = f"scale_matched_knn_fv_{ndim}d" if scattered else f"delaunay_dec_{ndim}d"
    else:
        edges, elen, star0, star1, measure, boundary = _void_pruned_knn_nd(raw_c, h0, r_char, device=device)
        op_mode = f"scale_matched_knn_fv_{ndim}d"
    return edges, elen, star0, star1, measure, boundary, h0, L_omega, lams, op_mode


def _tied_intrinsic_frame(pts: np.ndarray) -> list[np.ndarray]:
    """Canonical orthogonal frames for a centered point cloud with tied second moments via input-frame-free pivoted extremal Gram-Schmidt: all in which it looks the same."""
    n, d = pts.shape
    r = float(np.max(np.linalg.norm(pts, axis=1))) if n > 0 else 0.0
    if r <= 0.0 or d < 2:
        return [pts]
    X = pts / r
    I = np.eye(d, dtype=np.float64)
    eps = float(np.finfo(np.float64).eps)
    tol_r = float(np.sqrt(eps))
    q_key = 1e-9
    candidates: list[np.ndarray] = []
    aborted = False

    def _unique_unit_dirs(rows: np.ndarray, rad_scale: float) -> list[np.ndarray]:
        # Deduplicate extremal points by rotation-invariant Euclidean distance and use each cluster's
        # unrounded centroid so basis vectors never inherit input-frame rounding or input-order bias.
        nrms = np.linalg.norm(rows, axis=1)
        valid = rows[nrms > 0.0]
        if len(valid) == 0:
            return []
        thr2 = (2.0 * tol_r * max(rad_scale, 1e-12)) ** 2
        used = np.zeros(len(valid), dtype=bool)
        dirs: list[np.ndarray] = []
        for i in range(len(valid)):
            if used[i]:
                continue
            d2 = np.sum((valid - valid[i]) ** 2, axis=1)
            near = (~used) & (d2 <= thr2)
            used[near] = True
            mean_v = valid[near].mean(axis=0)
            mn = float(np.linalg.norm(mean_v))
            if mn > 0.0:
                dirs.append(mean_v / mn)
                if len(dirs) > 24:
                    return []
        return dirs

    def visit(B: list[np.ndarray]) -> None:
        nonlocal aborted
        if aborted:
            return
        if len(B) == d:
            candidates.append(X @ np.stack(B, axis=1))
            return
        M = I - np.stack(B).T @ np.stack(B) if B else I
        V = X @ M
        w = np.einsum("ij,ij->i", V, V)
        rad = float(w.max())
        if np.sqrt(rad) <= d * eps:
            Q = X @ np.stack(B, axis=1) if B else np.empty((n, 0), dtype=np.float64)
            candidates.append(np.pad(Q, ((0, 0), (0, d - len(B)))))
            return
        if len(B) == d - 1:
            basis = np.array([-B[0][1], B[0][0]], dtype=np.float64) if d == 2 else np.cross(B[0], B[1])
            nrm = float(np.linalg.norm(basis))
            if nrm <= 0.0:
                return
            basis /= nrm
            visit(B + [basis])
            visit(B + [-basis])
            return
        equal = w >= rad - tol_r * np.sqrt(rad)
        dirs = _unique_unit_dirs(V[equal], float(np.sqrt(rad)))
        if not dirs:
            aborted = True
            return
        for u in dirs:
            v = M @ u
            nrm2 = float(np.linalg.norm(v))
            if nrm2 <= 0.0:
                continue
            visit(B + [v / nrm2])

    visit([])
    if aborted or not candidates:
        return [pts]
    best_key, best_ys = None, []
    for Y in candidates:
        Q = np.rint(Y / q_key) * q_key
        Q[Q == 0.0] = 0.0
        key = Q[np.lexsort(Q.T[::-1])].astype(">f8").tobytes()
        if best_key is None or key > best_key:
            best_key, best_ys = key, [Y]
        elif key == best_key:
            if not any(float(np.max(np.abs(Y - prev))) <= 1e-7 for prev in best_ys):
                best_ys.append(Y)
    if len(best_ys) > 1 and d > 2:                                                          # as a cube of a grid: it stays as it lies
        return [pts]
    half = np.pi / max(len(best_ys) // 2, 1) if len(best_ys) > 1 else 0.0                   # a square has its axes across its sides, not towards its corners
    return [Y @ np.array([[np.cos(half), -np.sin(half)], [np.sin(half), np.cos(half)]]) * r if half else Y * r for Y in best_ys]


def _own_frame(x: np.ndarray, section: np.ndarray) -> tuple[np.ndarray, float, list[list[np.ndarray]]]:
    """
    The cells in a frame of the tissue's own, and its unit of length. However a section lay under the microscope, turned, as its mirror image or measured in other units, the same
    numbers come out: its longest direction is the first axis (or pivoted extremal directions when second moments tie), every axis points to the side on which cells lie farther out,
    the unit is about the distance between cells, and places are rounded to a thousandth of that: far more than what turning adds, so that hardly any coordinate lies where the two
    round differently. In a stack of serial sections z stays z. A section that is its own mirror image, as a full grid of spots, has several such frames, in which other cells come to lie
    in the same places: also the matrices that lead from one to the others, for every section (see SpatialComplex.facing).
    """
    own, units, frames, at = np.empty_like(x), [], [], []
    for s in range(int(section.max()) + 1):
        here = np.flatnonzero(section == s)
        here = here[canonical_cell_order(x[here])]                                          # sums run over the cells as they are sorted: whatever order they come in, not a bit changes
        c = x[here] - x[here].mean(axis=0)
        stack = _along_stack(c) if x.shape[1] == 3 else None
        c, d = (c, x.shape[1]) if stack is None else (stack, 2)
        size, V = np.linalg.eigh(c[:, :d].T @ c[:, :d])
        if np.all(np.diff(size) > 1e-7 * max(float(size[-1]), 1e-300)):
            turned = [c[:, :d] @ (V * np.sign(V[np.abs(V).argmax(axis=0), np.arange(d)]))[:, ::-1]]
        else:
            turned = _tied_intrinsic_frame(c[:, :d])
        may = []
        for y in turned:
            y, either = np.hstack([y, c[:, d:]]), []
            r2 = np.sum(y[:, :d] ** 2, axis=1)
            for k in range(y.shape[1]):
                col = y[:, k]
                scale3 = np.sum(np.abs(col) ** 3)
                for mom, ref in (
                    (np.sum(col ** 3), scale3),
                    (np.sum(col * r2), np.sum(np.abs(col) * r2)),
                    (np.sum(col ** 5), np.sum(np.abs(col) ** 5)),
                ):
                    if abs(mom) > 1e-7 * ref:
                        if mom < 0.0:
                            y[:, k] = -col
                        break
                else:
                    if scale3 > 0.0:
                        either.append(k)
            may += [(y, np.array([-1.0 if k in some else 1.0 for k in range(y.shape[1])])) for q in range(len(either) + 1) for some in combinations(either, q)]
        at.append(here)
        frames.append(may)
        units.append(_site_scales(may[0][0][:, :d])[0])
    unit, ways = max(float(np.median(units)), 1e-300), []
    for here, may in zip(at, frames):
        best, same = None, []
        for y, sign in may:
            place = np.rint(y / (unit * _ROUND)) * _ROUND * sign + 0.0
            key = place[np.lexsort(place.T[::-1])].astype(">f8").tobytes() if len(may) > 1 else b""
            if best is None or key > best:
                best, same = key, []
            if key == best:
                same.append((place, y * sign))
        own[here], first = same[0]
        ways.append([np.linalg.lstsq(first, y, rcond=None)[0] for _, y in same[1:]])
        ways[-1] = list({np.round(way, 6).tobytes(): np.where(np.abs(way - np.rint(way)) < 1e-6, np.rint(way), way) for way in (w + 0.0 for w in ways[-1])}.values())
    return own, unit, ways


class SpatialComplex:
    """Unified native 2D, 3D, serial-section 3D, and multi-sample DEC spatial operator with AMG-PCG."""

    def __init__(
        self,
        coords: np.ndarray,
        device: str = "auto",
        operator: str = "auto",
        samples: np.ndarray | None = None,
        seed: int = 0,
        n_threads: int | None = None,
    ):
        self.n_threads = n_threads
        with use_threads(n_threads):
            self._init_impl(coords, device=device, operator=operator, samples=samples, seed=seed)

    def _init_impl(
        self,
        coords: np.ndarray,
        device: str = "auto",
        operator: str = "auto",
        samples: np.ndarray | None = None,
        seed: int = 0,
    ):
        raw_c = np.asarray(coords, dtype=np.float64)
        if raw_c.ndim != 2 or raw_c.shape[1] not in (2, 3):
            raise ValueError(f"coords must have shape (N, 2) or (N, 3), got {raw_c.shape}")
        if raw_c.shape[0] < (5 if raw_c.shape[1] == 3 else 4):
            raise ValueError(f"SOLSTICE requires at least {5 if raw_c.shape[1] == 3 else 4} spatial cells, got {raw_c.shape[0]}")
        if not np.all(np.isfinite(raw_c)):
            raise ValueError("coords contains NaN or Inf values.")
        if operator not in ("auto", "delaunay", "knn_fv"):
            raise ValueError(f"operator must be 'auto', 'delaunay', or 'knn_fv', got {operator!r}.")

        # Rotation-invariant flat-3D guard via 3x3 Gram eigh (zero N x 3 U allocation!)
        if raw_c.shape[1] == 3:
            xy_scale = max(float(np.std(raw_c[:, 0])), float(np.std(raw_c[:, 1])), 1e-300)
            if float(np.std(raw_c[:, 2])) <= 1e-6 * xy_scale:
                raw_c = raw_c[:, :2]
            else:
                c0 = raw_c - raw_c.mean(axis=0, keepdims=True)
                gram3 = c0.T @ c0
                ev3, evec3 = np.linalg.eigh(gram3)
                s_val = np.sqrt(np.maximum(ev3[::-1], 0.0))
                if s_val[0] > 0.0 and s_val[2] <= 1e-6 * s_val[0]:
                    # Project isometrically onto top-2 principal plane
                    raw_c = c0 @ evec3[:, [2, 1]]

        self.coords = raw_c
        self.N, self.ndim = self.coords.shape
        self.device = resolve_device(device)
        self.seed = seed

        # First-class multi-sample / multi-slide block-diagonal support
        if samples is not None:
            s_arr = np.asarray(samples)
            if s_arr.ndim != 1 or len(s_arr) != self.N:
                raise ValueError(f"samples must be 1D with length {self.N}, got shape {s_arr.shape}.")
            uniq_s, s_codes = np.unique(
                s_arr.astype(str) if s_arr.dtype.kind in ("O", "U", "S") else s_arr,
                return_inverse=True,
            )
            self.n_samples = int(len(uniq_s))
            self.sample_names = uniq_s
            self.sample_codes = s_codes.astype(np.int64)
        else:
            self.n_samples = 1
            self.sample_names = np.array(["sample_0"])
            self.sample_codes = np.zeros(self.N, dtype=np.int64)

        self.sample_indices: list[np.ndarray] = [np.where(self.sample_codes == s)[0] for s in range(self.n_samples)]
        self.place, self.unit, self.ways = _own_frame(self.coords, self.sample_codes)                  # all that follows is built there; lengths are told in the units of coords

        if self.n_samples == 1:
            edges, elen, star0, star1, measure, boundary, h0, L_omega, _, op_mode = _build_single_sample_geometry(
                self.place, self.device, operator, seed
            )
            self.operator_mode = op_mode
            self.h0_per_sample = np.array([h0], dtype=np.float64)
            self.L_omega_per_sample = np.array([L_omega], dtype=np.float64)
        else:
            # Block-diagonal multi-sample complex: each slide keeps its own exact spacing & boundaries!
            all_u, all_v, all_el, all_s1 = [], [], [], []
            star0 = np.zeros(self.N, dtype=np.float64)
            measure, boundary = 0.0, 0.0
            h0_list, L_list, modes = [], [], []
            for s_i, idx_s in enumerate(self.sample_indices):
                min_pts = 5 if self.ndim == 3 else 4
                if len(idx_s) < min_pts:
                    raise ValueError(f"Sample {self.sample_names[s_i]!r} has {len(idx_s)} cells (< {min_pts}).")
                e_s, el_s, s0_s, s1_s, m_s, b_s, h0_s, L_s, _, op_s = _build_single_sample_geometry(
                    self.place[idx_s], self.device, operator, seed + s_i
                )
                all_u.append(idx_s[e_s[:, 0]])
                all_v.append(idx_s[e_s[:, 1]])
                all_el.append(el_s)
                all_s1.append(s1_s)
                star0[idx_s] = s0_s
                measure += m_s
                boundary += b_s
                h0_list.append(h0_s)
                L_list.append(L_s)
                modes.append(op_s)
            edges = np.column_stack([np.concatenate(all_u), np.concatenate(all_v)]).astype(np.int64) if all_u else np.zeros((0, 2), dtype=np.int64)
            elen = np.concatenate(all_el) if all_el else np.zeros(0, dtype=np.float64)
            star1 = np.concatenate(all_s1) if all_s1 else np.zeros(0, dtype=np.float64)
            self.h0_per_sample = np.array(h0_list, dtype=np.float64)
            self.L_omega_per_sample = np.array(L_list, dtype=np.float64)
            self.operator_mode = modes[0] if len(set(modes)) == 1 else f"multi_sample_{self.ndim}d"

        self.own_h0, self.own_extent, unit, d = self.h0_per_sample, self.L_omega_per_sample, self.unit, self.ndim      # in units of the tissue's own frame, like place
        # In the units of the input
        self.h0_per_sample = np.array([_site_scales(self.coords[idx_s])[0] for idx_s in self.sample_indices], dtype=np.float64)
        self.L_omega_per_sample = self.own_extent * unit
        self.h0, self.L_omega = float(np.median(self.h0_per_sample)), float(np.max(self.L_omega_per_sample))
        scales = max(2, int(np.floor(np.log2(max(float(np.max(self.own_extent)) / (4.0 * float(np.median(self.own_h0))), 2.0))))) + 1
        self.lams = self.h0 * np.exp2(np.arange(scales, dtype=np.float64))
        self.edges = edges
        self.elen = elen * unit
        self.E = len(edges)
        self.star0 = star0 * unit**d
        self.star1 = star1 * unit ** (d - 2)
        self.M_diag = self.star0
        self.area = measure * unit**d
        self.perim = boundary * unit ** (d - 1)

        self._K_cache: sp.csr_matrix | None = None
        self._smoother_cache: Smoother | None = None
        self._smoother_order: np.ndarray | None = None
        rs = self._stiffness_diagonal(self.star1)
        rs_pos = rs[rs > 0.0]; rs_floor = max(float(np.median(rs_pos)) * 1e-12, 1e-300) if len(rs_pos) else 1e-300
        inv_rs = np.where(rs > rs_floor, 1.0 / np.maximum(rs, rs_floor), 0.0)
        u, v = self.edges[:, 0], self.edges[:, 1]
        idx_dt = np.int32 if (self.N < 2**31 and 2 * len(u) < 2**31) else np.int64
        rows_g = np.concatenate([u.astype(idx_dt, copy=False), v.astype(idx_dt, copy=False)])
        cols_g = np.concatenate([v.astype(idx_dt, copy=False), u.astype(idx_dt, copy=False)])
        vals_g = np.concatenate([self.star1 * inv_rs[u], self.star1 * inv_rs[v]])
        self.G0 = sp.csr_matrix((vals_g, (rows_g, cols_g)), shape=(self.N, self.N))
        del rows_g, cols_g, vals_g

        self._direct_small = self.N <= (10_000 if self.ndim == 2 else 3_000)
        self.weight = star0

    def _stiffness_diagonal(self, w_e: np.ndarray) -> np.ndarray:
        if len(w_e) == 0:
            return np.zeros(self.N, dtype=np.float64)
        u, v = self.edges[:, 0], self.edges[:, 1]
        degree = np.bincount(self.edges.ravel(), weights=np.repeat(w_e, 2), minlength=self.N)
        keep = (w_e > 0.0) & ((degree[u] + w_e) > degree[u]) & ((degree[v] + w_e) > degree[v])
        if not np.all(keep):
            u, v, w_e = u[keep], v[keep], w_e[keep]
            degree = np.bincount(np.concatenate([u, v]), weights=np.concatenate([w_e, w_e]), minlength=self.N)
        return degree

    @property
    def K(self) -> sp.csr_matrix:
        if self._K_cache is None:
            K_mat = self.build_stiffness(self.star1)
            K_mat.sort_indices()
            self._K_cache = K_mat
        return self._K_cache

    @K.setter
    def K(self, val: sp.csr_matrix | None) -> None:
        self._K_cache = val

    @property
    def smoother(self) -> Smoother:
        if self._smoother_cache is None:
            ord_s = canonical_cell_order(self.place, self.sample_codes) if self._smoother_order is None else self._smoother_order
            self._smoother_cache = self._smoother(ord_s)
        return self._smoother_cache

    @smoother.setter
    def smoother(self, val: Smoother | None) -> None:
        self._smoother_cache = val

    def _smoother(self, order: np.ndarray) -> Smoother:
        K = self.K if self.ndim == 2 else self.K / self.unit ** (self.ndim - 2)
        return Smoother(self.weight, K, order, float(np.median(self.own_h0)), gpu=self.device == "cuda", direct=self._direct_small)

    def taken_in(self, order: np.ndarray) -> "SpatialComplex":
        """The same tissue with its cells in another order."""
        new, rank = copy.copy(self), np.empty(self.N, dtype=np.int64)
        new._K_cache = None
        new._smoother_cache = None
        new._smoother_order = np.arange(self.N)
        rank[order] = np.arange(self.N)
        for name in ("coords", "place", "sample_codes", "star0", "M_diag", "weight"):
            setattr(new, name, getattr(self, name)[order])
        new.sample_indices = [np.flatnonzero(new.sample_codes == s) for s in range(self.n_samples)]
        ends = np.sort(rank[self.edges], axis=1)
        o = np.lexsort((ends[:, 1], ends[:, 0]))
        new.edges, new.elen, new.star1 = ends[o], self.elen[o], self.star1[o]
        rs = new._stiffness_diagonal(new.star1)
        rs_pos = rs[rs > 0.0]
        rs_floor = max(float(np.median(rs_pos)) * 1e-12, 1e-300) if len(rs_pos) else 1e-300
        inv_rs = np.where(rs > rs_floor, 1.0 / np.maximum(rs, rs_floor), 0.0)
        u, v = new.edges[:, 0], new.edges[:, 1]
        idx_dt = np.int32 if (self.N < 2**31 and 2 * len(u) < 2**31) else np.int64
        rows_g = np.concatenate([u.astype(idx_dt, copy=False), v.astype(idx_dt, copy=False)])
        cols_g = np.concatenate([v.astype(idx_dt, copy=False), u.astype(idx_dt, copy=False)])
        vals_g = np.concatenate([new.star1 * inv_rs[u], new.star1 * inv_rs[v]])
        new.G0 = sp.csr_matrix((vals_g, (rows_g, cols_g)), shape=(self.N, self.N))
        new.G0.sort_indices()
        del rows_g, cols_g, vals_g
        return new

    def facing(self, X: np.ndarray | sp.spmatrix) -> "SpatialComplex":
        """
        The same tissue in that one of its frames in which cells that hold much (sum of the squares of a row of X) lie on the upper side of the first axis, then of the second. Only a
        section that is its own mirror image has more than one: its shape does not tell which side is which, but what is in its cells does.
        """
        if not any(self.ways):
            return self
        much = np.asarray((X.multiply(X) if sp.issparse(X) else np.square(X, dtype=np.float64)).sum(axis=1), dtype=np.float64).ravel()
        new = copy.copy(self)
        new.place, new._smoother_cache = self.place.copy(), None
        for here, ways in zip(self.sample_indices, self.ways):
            lean = (much[here] - much[here].mean()) @ self.place[here]
            size = float(np.linalg.norm(lean))
            if ways and size > 0.0:
                ways = [np.eye(self.ndim), *ways]
                way = max(ways, key=lambda way: tuple(np.round(lean @ way / size, 9)))
                new.place[here] = np.rint(self.place[here] @ way / _ROUND) * _ROUND + 0.0
        return new

    def build_stiffness(self, w_e: np.ndarray) -> sp.csr_matrix:
        if len(w_e) == 0:
            return sp.csr_matrix((self.N, self.N), dtype=np.float64)
        u, v = self.edges[:, 0], self.edges[:, 1]
        d = np.arange(self.N)
        degree = np.bincount(self.edges.ravel(), weights=np.repeat(w_e, 2), minlength=self.N)
        keep = (w_e > 0.0) & ((degree[u] + w_e) > degree[u]) & ((degree[v] + w_e) > degree[v])
        if not np.all(keep):
            u, v, w_e = u[keep], v[keep], w_e[keep]
            degree = np.bincount(np.concatenate([u, v]), weights=np.concatenate([w_e, w_e]), minlength=self.N)
        rows = np.concatenate([u, v, d])
        cols = np.concatenate([v, u, d])
        vals = np.concatenate([-w_e, -w_e, degree])
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))

    def solve_resolvent(self, F: np.ndarray, lam: float, w_override: np.ndarray | None = None, tol: float = 1e-4) -> np.ndarray:
        """(M + lam^2 K)^-1 M F for the columns of F; w_override: other weights of the edges."""
        return self.smoother(F, float(lam) / self.unit, None if w_override is None else self.build_stiffness(w_override) / self.unit ** (self.ndim - 2), tol)

    def solve_resolvent_cuda(self, F_t, lam: float, tol: float = 1e-4):
        """The same for a tensor on the graphics card, without a way through the host."""
        return self.smoother.on_card(F_t, float(lam) / self.unit, tol=tol)


def _rfftn_unique_and_real_masks(shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Exact Hermitian deduplication mask and self-conjugate real-mode mask for rfftn (all axes even)."""
    ndim = len(shape)
    if ndim == 2:
        n0, n1 = shape
        n1_r = n1 // 2 + 1
        i0 = np.arange(n0)[:, None]
        i1 = np.arange(n1_r)[None, :]
        # Last axis j=0 or j=n1//2 has conjugate partner (-i0 mod n0, j); keep unique half (i0 <= n0//2)!
        on_seam = (i1 == 0) | (i1 == n1 // 2)
        unique_mask = (~on_seam) | (i0 <= n0 // 2)
        real_mask = on_seam & ((i0 == 0) | (i0 == n0 // 2))
        return unique_mask, real_mask
    n0, n1, n2 = shape
    n2_r = n2 // 2 + 1
    i0 = np.arange(n0)[:, None, None]
    i1 = np.arange(n1)[None, :, None]
    i2 = np.arange(n2_r)[None, None, :]
    on_seam = (i2 == 0) | (i2 == n2 // 2)
    h0, h1 = n0 // 2, n1 // 2
    seam_keep = (
        (i0 < h0) & (i0 > 0)
        | ((i0 == 0) | (i0 == h0)) & (i1 <= h1)
    )
    unique_mask = (~on_seam) | seam_keep
    real_mask = on_seam & ((i0 == 0) | (i0 == h0)) & ((i1 == 0) | (i1 == h1))
    return unique_mask, real_mask


class NyquistGrid:
    """Full-resolution O(N) Particle-Mesh Nyquist grid (2D or 3D) with Welch tiling for flagship N=1M-5M+."""

    def __init__(self, coords: np.ndarray, h0: float, L_omega: float, max_dim: int | None = None):
        self.coords = np.asarray(coords, dtype=np.float64)
        self.N, self.ndim = self.coords.shape
        self._ready: dict[bool, list] = {}
        self.h0 = float(h0)
        self.L_omega = float(L_omega)
        if max_dim is None:
            max_dim = 512 if self.ndim == 2 else 96
        self.dx = max(0.5 * self.h0, 1e-300)
        mins = self.coords.min(axis=0)
        maxs = self.coords.max(axis=0)
        pad = 4.0 * self.h0
        self.origin = mins - pad
        span = (maxs - mins) + 2.0 * pad
        dims = np.ceil(span / self.dx).astype(int) + 4

        # Welch tiling preserves full dx = 0.5 * h0 Nyquist resolution at ANY N (1M-5M+) in O(N) memory!
        self.use_welch = bool(int(np.max(dims)) > max_dim)
        if self.use_welch:
            tile_d = 256 if self.ndim == 2 else 64
            self.shape = tuple(tile_d for _ in range(self.ndim))
            self._tile_stride = tile_d // 2
            # Assign each cell to up to 2^d overlapping tiles in O(N)
            u_global = (self.coords - mins[None, :]) / self.dx
            self._welch_tiles = []
            # Find occupied tile origins (stride = tile_d // 2)
            t_coord = np.floor(u_global / self._tile_stride).astype(np.int64)
            # Keep occupied tiles containing >= 64 cells
            n_t = np.maximum(np.max(t_coord, axis=0), 1)
            # Hash occupied tile base coords
            if self.ndim == 2:
                m1 = int(n_t[1]) + 2
                # Include each cell in tile t_c and t_c - 1 along each axis (4 disjoint quadrants per 50%-overlapping tile)
                # Pass 1: count total cells per tile across all 4 quadrants before applying >= 64 filter (O(#tiles), zero per-tile Python dict blowup)
                pass_keys: list[tuple[np.ndarray, np.ndarray]] = []
                uk_parts: list[np.ndarray] = []
                cnt_parts: list[np.ndarray] = []
                for ox in (0, -1):
                    tx = t_coord[:, 0] + ox
                    for oy in (0, -1):
                        ty = t_coord[:, 1] + oy
                        in_b = (tx >= 0) & (ty >= 0)
                        lx = u_global[:, 0] - tx * self._tile_stride
                        ly = u_global[:, 1] - ty * self._tile_stride
                        ok = in_b & (lx >= 0.0) & (lx < tile_d - 1.0) & (ly >= 0.0) & (ly < tile_d - 1.0)
                        if not np.any(ok):
                            continue
                        idx_ok = np.where(ok)[0]
                        keys = tx[idx_ok] * m1 + ty[idx_ok]
                        pass_keys.append((idx_ok, keys))
                        uk, cnt = np.unique(keys, return_counts=True)
                        uk_parts.append(uk)
                        cnt_parts.append(cnt)

                chosen_keys = np.empty(0, dtype=np.int64)
                if uk_parts:
                    all_uk = np.concatenate(uk_parts)
                    all_cnt = np.concatenate(cnt_parts)
                    uniq_tiles, inv_t = np.unique(all_uk, return_inverse=True)
                    tot_cnt = np.bincount(inv_t, weights=all_cnt).astype(np.int64)
                    keep_t = tot_cnt >= 64
                    if np.any(keep_t):
                        cand_keys = uniq_tiles[keep_t]
                        cand_cnt = tot_cnt[keep_t]
                        top_ord = np.argsort(-cand_cnt, kind="mergesort")
                        chosen_keys = cand_keys[top_ord]
                    # Rescue diffuse-region cells not covered by any >=64-cell tile so 0% of cells are dropped
                    covered = np.zeros(self.N, dtype=bool)
                    if len(chosen_keys) > 0:
                        cs_sort = np.sort(chosen_keys)
                        for idx_ok, keys in pass_keys:
                            pos = np.searchsorted(cs_sort, keys)
                            hit = (pos < len(cs_sort)) & (cs_sort[np.minimum(pos, len(cs_sort) - 1)] == keys)
                            covered[idx_ok[hit]] = True
                    if not np.all(covered):
                        extra_keys = []
                        for idx_ok, keys in pass_keys:
                            miss = ~covered[idx_ok]
                            if np.any(miss):
                                extra_keys.append(keys[miss])
                        if extra_keys:
                            uk_ex = np.unique(np.concatenate(extra_keys))
                            if len(chosen_keys) > 0:
                                uk_ex = uk_ex[~np.isin(uk_ex, chosen_keys)]
                            if len(uk_ex) > 0:
                                chosen_keys = np.concatenate([chosen_keys, uk_ex])

                # Pass 2: gather cell indices for ALL chosen tiles in O(N log N) via sort-split (streamed in power_spectrum_1d)
                tile_cells: dict[int, list[np.ndarray]] = {int(k): [] for k in chosen_keys}
                if len(chosen_keys) > 0:
                    chosen_sorted = np.sort(chosen_keys)
                    for idx_ok, keys in pass_keys:
                        pos = np.searchsorted(chosen_sorted, keys)
                        in_chosen = (pos < len(chosen_sorted)) & (chosen_sorted[np.minimum(pos, len(chosen_sorted) - 1)] == keys)
                        if not np.any(in_chosen):
                            continue
                        sub_idx = idx_ok[in_chosen]
                        sub_keys = keys[in_chosen]
                        ord_s = np.argsort(sub_keys)
                        sk = sub_keys[ord_s]
                        si = sub_idx[ord_s]
                        uk_s, st_s, cnt_s = np.unique(sk, return_index=True, return_counts=True)
                        for k_val, s_v, c_v in zip(uk_s, st_s, cnt_s):
                            tile_cells[int(k_val)].append(si[s_v : s_v + c_v])

                # Build Hann-windowed bilinear index tables for ALL populated tiles (streamed in power_spectrum_1d)
                hann1 = np.hanning(tile_d + 2)[1:-1]
                for k_val in chosen_keys:
                    tx_i, ty_i = int(k_val // m1), int(k_val % m1)
                    parts = tile_cells[int(k_val)]
                    c_ids = np.unique(np.concatenate(parts))
                    lx = u_global[c_ids, 0] - tx_i * self._tile_stride
                    ly = u_global[c_ids, 1] - ty_i * self._tile_stride
                    ix0 = np.clip(np.floor(lx).astype(np.int64), 0, tile_d - 2)
                    iy0 = np.clip(np.floor(ly).astype(np.int64), 0, tile_d - 2)
                    fx0 = np.clip(lx - ix0, 0.0, 1.0)
                    fy0 = np.clip(ly - iy0, 0.0, 1.0)
                    hw = hann1[ix0] * hann1[iy0]
                    c_idx = [(ix0 + ox) * tile_d + (iy0 + oy) for ox in (0, 1) for oy in (0, 1)]
                    c_w = [
                        ((fx0 if ox else 1.0 - fx0) * (fy0 if oy else 1.0 - fy0) * hw)
                        for ox in (0, 1) for oy in (0, 1)
                    ]
                    self._welch_tiles.append((c_ids, c_idx, c_w))
            else:
                # 3D Welch fallback: scale dx smoothly if 3D volume is huge (warn explicitly!)
                import warnings as _w_3d
                self.use_welch = False
                scale = max_dim / float(np.max(dims))
                old_dx = self.dx
                self.dx /= scale
                _w_3d.warn(
                    f"NyquistGrid 3D volume exceeded max_dim={max_dim}; coarsening voxel spacing "
                    f"dx from {old_dx:.4g} to {self.dx:.4g} ({1.0/scale:.2f}x).",
                    UserWarning,
                    stacklevel=2,
                )
                dims = np.ceil(span / self.dx).astype(int) + 4
                self.shape = tuple(int(((d + 7) // 8) * 8) for d in dims)

        if not self.use_welch:
            self.shape = tuple(int(((d + 7) // 8) * 8) for d in dims)
            u = (self.coords - self.origin[None, :]) / self.dx
            ix = [np.clip(np.floor(u[:, d]).astype(np.int64), 0, self.shape[d] - 2) for d in range(self.ndim)]
            fx = [np.clip(u[:, d] - ix[d], 0.0, 1.0) for d in range(self.ndim)]
            self._corner_idx = []
            self._corner_w = []
            if self.ndim == 2:
                ny = self.shape[1]
                for ox in (0, 1):
                    wx = fx[0] if ox else (1.0 - fx[0])
                    for oy in (0, 1):
                        wy = fx[1] if oy else (1.0 - fx[1])
                        self._corner_idx.append((ix[0] + ox) * ny + (ix[1] + oy))
                        self._corner_w.append(wx * wy)
            else:
                ny, nz = self.shape[1], self.shape[2]
                for ox in (0, 1):
                    wx = fx[0] if ox else (1.0 - fx[0])
                    for oy in (0, 1):
                        wy = fx[1] if oy else (1.0 - fx[1])
                        for oz in (0, 1):
                            wz = fx[2] if oz else (1.0 - fx[2])
                            self._corner_idx.append(((ix[0] + ox) * ny + (ix[1] + oy)) * nz + (ix[2] + oz))
                            self._corner_w.append(wx * wy * wz)

        if self.ndim == 2:
            kx = fftfreq(self.shape[0], d=self.dx)
            ky = rfftfreq(self.shape[1], d=self.dx)
            self.k2 = kx[:, None] ** 2 + ky[None, :] ** 2
        else:
            kx = fftfreq(self.shape[0], d=self.dx)
            ky = fftfreq(self.shape[1], d=self.dx)
            kz = rfftfreq(self.shape[2], d=self.dx)
            self.k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2
        self.unique_mask, self.real_mask = _rfftn_unique_and_real_masks(self.shape)

    def _spreads(self, gpu: bool) -> list:
        """What puts the cells on the grid of every tile, in single precision (grid points x cells); one tile if the tissue is small."""
        if gpu not in self._ready:
            n, size = len(self.coords), int(np.prod(self.shape))
            tiles = self._welch_tiles if self.use_welch else [(np.arange(n), self._corner_idx, self._corner_w)]
            put = to_card if gpu else lambda S: S.astype(np.float32)
            self._ready[gpu] = [
                put(sp.csr_matrix((np.concatenate(w), (np.concatenate(at), np.tile(cells, len(at)))), shape=(size, n))) for cells, at, w in tiles
            ]
        return self._ready[gpu]

    def power_spectrum_batch(self, F: np.ndarray, device: str = "cpu", mean: np.ndarray | None = None) -> np.ndarray:
        """
        Power at every frequency, the mean over the tiles: (columns of F, *k2.shape). mean: how the mean of the marks varies over the cells, up to a
        factor. As much of it as there is in a tile is taken out, so that uneven packing of the cells is not seen in marks that are high on one side.
        """
        gpu = bool(device == "cuda" and torch is not None and torch.cuda.is_available())
        spreads, size = self._spreads(gpu), int(np.prod(self.shape))
        out = np.zeros((F.shape[1],) + self.k2.shape)
        width = max(1, 2 ** 24 // size if gpu else min(2 ** 22 // size, 32))
        put = to_card if gpu else lambda a: np.asarray(a, dtype=np.float32)
        m = None if mean is None else put(np.asarray(mean, dtype=np.float32)[:, None])
        for j in range(0, F.shape[1], width):
            f, total = put(F[:, j : j + width]), 0.0
            for S in spreads:
                Y = S @ f
                if m is not None:
                    of_mean = S @ m
                    Y = Y - of_mean * (Y.sum(0) / of_mean.sum(0).clip(1e-30))
                if gpu:
                    H = torch.fft.rfftn(Y.T.reshape((-1,) + self.shape), dim=tuple(range(1, self.ndim + 1)))
                else:
                    H = rfftn(Y.reshape(self.shape + (-1,)), axes=tuple(range(self.ndim)))
                total = total + H.real ** 2 + H.imag ** 2
            if spreads:
                out[j : j + width] = (total.cpu().numpy() if gpu else np.moveaxis(total, -1, 0)) / len(spreads)
        return out

    def power_spectrum_1d(self, f: np.ndarray) -> np.ndarray:
        return self.power_spectrum_batch(np.asarray(f)[:, None])[0]
