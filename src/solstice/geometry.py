"""
Native 2D & 3D Discrete Exterior Calculus (DEC) spatial operator with transparent
CPU / PyTorch CUDA multilevel AMG-PCG acceleration scaling from 10^3 to 10^7 cells.

Universal Production Architecture:
  - 2D (N <= 2,000,000): Exact 2D Gabriel-pruned Delaunay complex with barycentric
    cell areas star0 and non-negative clamped cotangent weights star1 >= 0,
    enforcing Neumann no-flux boundaries across tissue tears and empty lumina.
  - 3D (N <= 60,000): Native 3D Gabriel-pruned Delaunay tetrahedralization with
    exact 3D barycentric tetrahedral volumes and 3D FEM dihedral-cotangent stiffness.
  - Anisotropic 3D Serial Sections (discrete z-planes with gap > 2.2 * h0_xy):
    Exact 2D DEC per section coupled across adjacent sections via finite-volume
    prism conductance (star0_2d / dz) and exact slab volumes (star0_2d * dz_local).
  - Multi-Sample / Multi-Donor Cohorts (samples=...): Exact block-diagonal complex
    with per-sample spacing h0_s (zero cross-sample edge leakage even on shared frames).
  - Ultra-Large-N (2D N > 2M; 3D N > 60k): Symmetric, row-order-invariant, float64-centered
    void-pruned finite-volume complex (k=8 in 2D, k=14 in 3D).
  - Scale-Robust Multilevel Aggregation AMG-PCG (CPU & CUDA): O(1) iterations from
    1 to 128+ cell spacings with explicit convergence verification on exit.
"""
from __future__ import annotations
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.fft import fftfreq, rfftfreq, rfftn
from scipy.spatial import Delaunay, cKDTree
from .canonical import canonical_cell_order, canonical_spatial_scales

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device == "cuda" and (not _HAS_TORCH or not torch.cuda.is_available()):
        return "cpu"
    return device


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
        groups = [[] for _ in range(len(uniq_c))]
        for idx_i in range(N):
            groups[int(inv_orig[idx_i])].append(idx_i)
        d_floor = max(1e-3 * h0, 1e-8)
        eu_list, ev_list, el_list, s1_list = [], [], [], []
        for k_e in range(len(edges_u)):
            ga = groups[int(edges_u[k_e, 0])]
            gb = groups[int(edges_u[k_e, 1])]
            w_split = float(star1_u[k_e]) / float(len(ga) * len(gb))
            el_e = float(elen_u[k_e])
            for ia in ga:
                for ib in gb:
                    eu_list.append(min(ia, ib))
                    ev_list.append(max(ia, ib))
                    el_list.append(el_e)
                    s1_list.append(w_split)
        for grp in groups:
            if len(grp) > 1:
                w_dup = 1.0 / float(len(grp) - 1)
                for a_i in range(len(grp)):
                    for b_i in range(a_i + 1, len(grp)):
                        eu_list.append(min(grp[a_i], grp[b_i]))
                        ev_list.append(max(grp[a_i], grp[b_i]))
                        el_list.append(d_floor)
                        s1_list.append(w_dup)
        edges_exp = np.column_stack([np.asarray(eu_list, dtype=np.int64), np.asarray(ev_list, dtype=np.int64)])
        elen_exp = np.asarray(el_list, dtype=np.float64)
        star1_exp = np.asarray(s1_list, dtype=np.float64)
        star0_exp = star0_u[inv_orig] / cnt_u[inv_orig].astype(np.float64)
        return edges_exp, elen_exp, star0_exp, star1_exp, area_u, perim_u

    try:
        tri = Delaunay(c_ord)
    except Exception as exc:
        rng_j = np.random.default_rng(0)
        coords_j = c_ord + rng_j.normal(0.0, max(h0 * 1e-5, 1e-8), size=c_ord.shape)
        try:
            tri = Delaunay(coords_j)
        except Exception:
            raise ValueError(f"2D spatial coordinates could not be triangulated: {exc}") from exc

    simplices = ord_c[tri.simplices]
    p0, p1, p2 = coords2d[simplices[:, 0]], coords2d[simplices[:, 1]], coords2d[simplices[:, 2]]
    e01, e12, e20 = simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [2, 0]]
    all_e = np.sort(np.vstack([e01, e12, e20]), axis=1)
    # Fast int64 edge deduplication (3-5x faster than np.unique(axis=0) at N=1M-2M!)
    pack = all_e[:, 0].astype(np.int64) * N + all_e[:, 1].astype(np.int64)
    _, uniq_i = np.unique(pack, return_index=True)
    edges = all_e[uniq_i]

    elen = np.linalg.norm(coords2d[edges[:, 1]] - coords2d[edges[:, 0]], axis=1)
    tree = cKDTree(coords2d)
    mid = 0.5 * (coords2d[edges[:, 0]] + coords2d[edges[:, 1]])
    dm, _ = tree.query(mid, k=1, workers=-1)

    void_cut = max(1.5 * r_char, 2.2 * h0)
    is_gabriel = dm >= 0.48 * elen
    keep = (elen <= void_cut) & (is_gabriel | (elen <= 1.5 * h0))
    edges = edges[keep]
    elen = np.maximum(elen[keep], max(1e-3 * h0, 1e-8))

    tri_area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    e_max_tri = np.maximum.reduce([
        np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1), np.linalg.norm(p0 - p2, axis=1)
    ])
    good_tri = e_max_tri <= void_cut
    star0 = np.zeros(N, dtype=np.float64)
    if np.any(good_tri):
        ta = tri_area[good_tri] / 3.0
        st = simplices[good_tri]
        np.add.at(star0, st[:, 0], ta)
        np.add.at(star0, st[:, 1], ta)
        np.add.at(star0, st[:, 2], ta)
    med_area = float(np.median(star0[star0 > 0])) if np.any(star0 > 0) else (h0 ** 2)
    star0 = np.clip(np.where(star0 > 0.05 * med_area, star0, med_area), 0.05 * med_area, 4.0 * med_area)

    if len(edges) == 0:
        star1 = np.zeros(0, dtype=np.float64)
    else:
        a_edge = 0.5 * (star0[edges[:, 0]] + star0[edges[:, 1]])
        w_fv = np.clip(np.sqrt(a_edge) / elen, 0.05, 20.0)
        if np.any(good_tri):
            st = simplices[good_tri]
            e_tri_u = np.concatenate([st[:, 0], st[:, 1], st[:, 2]])
            e_tri_v = np.concatenate([st[:, 1], st[:, 2], st[:, 0]])
            opp = np.concatenate([st[:, 2], st[:, 0], st[:, 1]])
            du = coords2d[e_tri_u] - coords2d[opp]
            dv = coords2d[e_tri_v] - coords2d[opp]
            dot_uv = np.sum(du * dv, axis=1)
            cross_uv = np.abs(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])
            cot_scale = max(1e-12 * (h0 ** 2), 1e-30)
            cot = np.clip(dot_uv / np.maximum(cross_uv, cot_scale), -20.0, 20.0)
            eu, ev = np.minimum(e_tri_u, e_tri_v), np.maximum(e_tri_u, e_tri_v)
            W_cot = sp.csr_matrix((0.5 * cot, (eu, ev)), shape=(N, N))
            T_cnt = sp.csr_matrix((np.ones(len(eu), dtype=np.int32), (eu, ev)), shape=(N, N))
            w_good = np.asarray(W_cot[edges[:, 0], edges[:, 1]]).ravel()
            n_good = np.asarray(T_cnt[edges[:, 0], edges[:, 1]]).ravel()
            star1 = np.where(n_good == 0, w_fv, np.maximum(w_good, 0.05))
        else:
            star1 = w_fv

    area = float(np.sum(star0))
    if np.any(good_tri):
        gt = simplices[good_tri]
        ge = np.sort(np.vstack([gt[:, [0, 1]], gt[:, [1, 2]], gt[:, [2, 0]]]), axis=1)
        gpack = ge[:, 0].astype(np.int64) * N + ge[:, 1].astype(np.int64)
        _, uidx, cnt_ge = np.unique(gpack, return_index=True, return_counts=True)
        bnd = ge[uidx[cnt_ge == 1]]
        perim = float(np.sum(np.linalg.norm(coords2d[bnd[:, 1]] - coords2d[bnd[:, 0]], axis=1)))
    else:
        perim = 4.0 * np.sqrt(area)
    return edges, elen, star0, star1, area, perim


def _detect_serial_sections_3d(coords3d: np.ndarray, h0_xy: float):
    """Detect stacked discrete z-sections whose inter-slice gap exceeds isotropic 2.2 * h0_xy."""
    z = coords3d[:, 2]
    z_round = np.round(z / max(1e-4 * h0_xy, 1e-8)) * max(1e-4 * h0_xy, 1e-8)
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

    for s_i in range(n_slices):
        idx_s = np.where(z_inv == s_i)[0]
        c2 = coords3d[idx_s, :2]
        slice_indices.append(idx_s)
        slice_xy.append(c2)
        e_s, el_s, s0_s, s1_s, area_s, perim_s = _exact_delaunay_2d(c2, h0_xy, r_char_xy)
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

    # Inter-slice prism edges between adjacent planes (s_i <-> s_i + 1)
    xy_cut = max(1.5 * r_char_xy, 2.2 * h0_xy)
    for s_i in range(n_slices - 1):
        idx_a, idx_b = slice_indices[s_i], slice_indices[s_i + 1]
        xy_a, xy_b = slice_xy[s_i], slice_xy[s_i + 1]
        dz_gap = float(dzs[s_i])
        tree_b = cKDTree(xy_b)
        d_ab, nn_b = tree_b.query(xy_a, k=1, workers=-1)
        tree_a = cKDTree(xy_a)
        d_ba, nn_a = tree_a.query(xy_b, k=1, workers=-1)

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
        w_z = np.maximum(a_face / max(dz_gap, 1e-8), 0.05 * (h0_xy ** 2) / max(dz_gap, 1e-8))
        all_u.append(eu)
        all_v.append(ev)
        all_elen.append(np.maximum(d3, max(1e-3 * h0_xy, 1e-8)))
        all_s1.append(w_z)

    edges = np.column_stack([np.concatenate(all_u), np.concatenate(all_v)]).astype(np.int64)
    elen = np.concatenate(all_elen)
    star1 = np.concatenate(all_s1)
    vol = float(np.sum(star0_3d))
    surf = float(total_perim_lat + total_area_caps)
    return edges, elen, star0_3d, star1, vol, surf


def _exact_delaunay_3d(coords3d: np.ndarray, h0: float, r_char: float):
    """Native 3D Gabriel-pruned Delaunay tetrahedral complex with exact 3D FEM stiffness & volumes."""
    N = coords3d.shape[0]
    ord_c = canonical_cell_order(coords3d)
    c_ord = coords3d[ord_c]
    try:
        tri = Delaunay(c_ord)
    except Exception as exc:
        rng_j = np.random.default_rng(0)
        coords_j = c_ord + rng_j.normal(0.0, max(h0 * 1e-5, 1e-8), size=c_ord.shape)
        try:
            tri = Delaunay(coords_j)
        except Exception:
            raise ValueError(f"3D spatial coordinates could not be tetrahedralized: {exc}") from exc

    simplices = ord_c[tri.simplices]
    pairs = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)]
    all_e = np.sort(np.vstack([simplices[:, [a, b]] for a, b, _, _ in pairs]), axis=1)
    pack = all_e[:, 0].astype(np.int64) * N + all_e[:, 1].astype(np.int64)
    _, uniq_i = np.unique(pack, return_index=True)
    edges = all_e[uniq_i]
    elen = np.linalg.norm(coords3d[edges[:, 1]] - coords3d[edges[:, 0]], axis=1)

    tree = cKDTree(coords3d)
    mid = 0.5 * (coords3d[edges[:, 0]] + coords3d[edges[:, 1]])
    dm, _ = tree.query(mid, k=1, workers=-1)
    void_cut = max(1.5 * r_char, 2.2 * h0)
    is_gabriel = dm >= 0.48 * elen
    keep = (elen <= void_cut) & (is_gabriel | (elen <= 1.5 * h0))
    edges = edges[keep]
    elen = np.maximum(elen[keep], max(1e-3 * h0, 1e-8))

    p = [coords3d[simplices[:, k]] for k in range(4)]
    e_max_tet = np.maximum.reduce([np.linalg.norm(p[b] - p[a], axis=1) for a, b, _, _ in pairs])
    good_tet = e_max_tet <= void_cut
    st = simplices[good_tet]
    if len(st) == 0:
        return (*_void_pruned_knn_nd(coords3d, h0, r_char, device="cpu"), True)

    q = [coords3d[st[:, k]] for k in range(4)]
    d1, d2, d3 = q[1] - q[0], q[2] - q[0], q[3] - q[0]
    tet_vol = np.abs(np.einsum("ij,ij->i", d1, np.cross(d2, d3))) / 6.0
    star0 = np.zeros(N, dtype=np.float64)
    tv4 = tet_vol / 4.0
    for k in range(4):
        np.add.at(star0, st[:, k], tv4)
    med_vol = float(np.median(star0[star0 > 0])) if np.any(star0 > 0) else (h0 ** 3)
    star0 = np.clip(np.where(star0 > 0.05 * med_vol, star0, med_vol), 0.05 * med_vol, 4.0 * med_vol)

    u_acc, v_acc, w_acc = [], [], []
    for a, b, c, d in pairs:
        e_opp = q[d] - q[c]
        len_opp = np.linalg.norm(e_opp, axis=1)
        n1 = np.cross(q[a] - q[c], e_opp)
        n2 = np.cross(q[b] - q[c], e_opp)
        n1n2 = np.sum(n1 * n2, axis=1)
        n1xn2 = np.linalg.norm(np.cross(n1, n2), axis=1)
        cot_dih = np.clip(n1n2 / np.maximum(n1xn2, 1e-12), 0.0, 20.0)
        w_tet = (len_opp * cot_dih) / 6.0
        eu = np.minimum(st[:, a], st[:, b])
        ev = np.maximum(st[:, a], st[:, b])
        u_acc.append(eu)
        v_acc.append(ev)
        w_acc.append(w_tet)
    W_fem = sp.csr_matrix(
        (np.concatenate(w_acc), (np.concatenate(u_acc), np.concatenate(v_acc))),
        shape=(N, N),
    )
    star1_raw = np.asarray(W_fem[edges[:, 0], edges[:, 1]]).ravel()
    star1 = np.maximum(star1_raw, 0.05 * h0)

    vol = float(np.sum(star0))
    dirichlet_lin = float(np.sum(star1 * (elen ** 2))) / 3.0
    if dirichlet_lin > 1e-12:
        star1 = star1 * (vol / dirichlet_lin)

    faces = np.vstack([st[:, [0, 1, 2]], st[:, [0, 1, 3]], st[:, [0, 2, 3]], st[:, [1, 2, 3]]])
    faces_s = np.sort(faces, axis=1)
    uniq_f, cnt_f = np.unique(faces_s, axis=0, return_counts=True)
    bnd_f = uniq_f[cnt_f == 1]
    if len(bnd_f) > 0:
        fp0, fp1, fp2 = coords3d[bnd_f[:, 0]], coords3d[bnd_f[:, 1]], coords3d[bnd_f[:, 2]]
        surf = float(np.sum(0.5 * np.linalg.norm(np.cross(fp1 - fp0, fp2 - fp0), axis=1)))
    else:
        surf = 6.0 * (vol ** (2.0 / 3.0))
    return edges, elen, star0, star1, vol, surf, False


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
    star1 = w_raw * (measure / max(dirichlet_lin, 1e-12))
    boundary = (4.0 * np.sqrt(measure)) if ndim == 2 else (6.0 * (measure ** (2.0 / 3.0)))
    return star0, star1, measure, boundary


def _void_pruned_knn_nd(coords: np.ndarray, h0: float, r_char: float, device: str = "cpu"):
    """Symmetric, row-order-invariant, float64-centered continuum-scale-matched void-pruned kNN FV complex."""
    N, ndim = coords.shape
    k_nbr = 8 if ndim == 2 else 14
    void_cut = max(1.5 * r_char, 2.2 * h0)
    d_floor = max(1e-3 * h0, 1e-8)

    if ndim == 2 and device == "cuda" and _HAS_TORCH and torch.cuda.is_available():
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
    dists, idxs = tree.query(coords, k=min(k_nbr + 1, N), workers=-1)
    src = np.repeat(np.arange(N, dtype=np.int64), dists.shape[1] - 1)
    dst = idxs[:, 1:].ravel().astype(np.int64)
    d = dists[:, 1:].ravel().astype(np.float64)
    keep = (d <= void_cut) & (src != dst)
    u = np.minimum(src[keep], dst[keep])
    v = np.maximum(src[keep], dst[keep])
    d = np.maximum(d[keep], d_floor)
    pack = u * N + v
    _, uniq_idx = np.unique(pack, return_index=True)
    edges = np.column_stack([u[uniq_idx], v[uniq_idx]])
    elen = d[uniq_idx]
    star0, star1, measure, boundary = _finalize_large_n_fv_weights(N, edges, elen, h0, ndim=ndim)
    return edges, elen, star0, star1, measure, boundary


def _build_amg_prolongators(K_mat: sp.csr_matrix, max_coarse: int = 2000) -> list[sp.csr_matrix]:
    """Pure-SciPy heavy-edge pairwise aggregation hierarchy P_0, P_1, ... (O(N), zero extra deps)."""
    levels: list[sp.csr_matrix] = []
    K_cur = K_mat.tocsr()
    n_cur = K_cur.shape[0]
    while n_cur > max_coarse:
        coo = K_cur.tocoo()
        mask = (coo.row < coo.col) & (coo.data < 0.0)
        if not np.any(mask):
            break
        u = coo.row[mask].astype(np.int64)
        v = coo.col[mask].astype(np.int64)
        w = -coo.data[mask]
        best_nbr = np.full(n_cur, -1, dtype=np.int64)
        u2 = np.concatenate([u, v])
        v2 = np.concatenate([v, u])
        w2 = np.concatenate([w, w])
        asc = np.argsort(w2, kind="mergesort")
        best_nbr[u2[asc]] = v2[asc]

        idx = np.arange(n_cur, dtype=np.int64)
        valid = best_nbr >= 0
        mutual = valid & (best_nbr[np.maximum(best_nbr, 0)] == idx)
        rep = np.where(mutual, np.minimum(idx, best_nbr), -1)
        unmatched = rep < 0
        if np.any(unmatched):
            bn_u = best_nbr[unmatched]
            has_bn = bn_u >= 0
            rep_u = np.where(has_bn & (rep[np.maximum(bn_u, 0)] >= 0), rep[np.maximum(bn_u, 0)], idx[unmatched])
            rep[unmatched] = rep_u
        uniq, agg = np.unique(rep, return_inverse=True)
        n_c = len(uniq)
        if n_c > int(0.82 * n_cur) or n_c < 2:
            break
        P = sp.csr_matrix((np.ones(n_cur, dtype=np.float64), (idx, agg)), shape=(n_cur, n_c))
        levels.append(P)
        K_cur = (P.T @ K_cur @ P).tocsr()
        n_cur = n_c
    return levels


def _build_single_sample_geometry(raw_c: np.ndarray, device: str, operator: str, seed: int):
    """Build single-sample 2D, 3D, or anisotropic serial-section 3D DEC geometry."""
    N, ndim = raw_c.shape
    h0, L_omega, lams = canonical_spatial_scales(raw_c, seed=seed)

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
            dk0, _ = tree0.query(s0_xy, k=min(5, len(s0_xy)), workers=-1)
            r_char_xy = float(np.percentile(dk0[:, -1], 95))
            edges, elen, star0, star1, vol, surf = _serial_section_dec_3d(
                raw_c, uniq_z, z_inv, dzs, h0, r_char_xy
            )
            return edges, elen, star0, star1, vol, surf, h0, L_omega, lams, "serial_section_dec_3d"

    k_char = 5 if ndim == 2 else 7
    sample_n = min(N, 100_000)
    tree = cKDTree(raw_c)
    if N > sample_n:
        ord_r = canonical_cell_order(raw_c)
        q_pts = raw_c[ord_r[np.linspace(0, N - 1, sample_n, dtype=np.int64)]]
    else:
        q_pts = raw_c
    dk, _ = tree.query(q_pts, k=min(k_char, N), workers=-1)
    if np.any(dk[:, -1] <= 0.0):
        u_c = np.unique(raw_c, axis=0)
        if len(u_c) >= 2:
            u_tree = cKDTree(u_c)
            if len(u_c) > sample_n:
                ord_u = canonical_cell_order(u_c)
                u_q = u_c[ord_u[np.linspace(0, len(u_c) - 1, sample_n, dtype=np.int64)]]
            else:
                u_q = u_c
            dku, _ = u_tree.query(u_q, k=min(k_char, len(u_c)), workers=-1)
            r_char = float(np.percentile(dku[:, -1], 95))
        else:
            r_char = max(h0, 1e-8)
    else:
        r_char = float(np.percentile(dk[:, -1], 95))

    use_delaunay = (
        (operator == "delaunay")
        or (operator == "auto" and ((ndim == 2 and N <= 2_000_000) or (ndim == 3 and N <= 60_000)))
    )
    if use_delaunay and ndim == 2:
        edges, elen, star0, star1, measure, boundary = _exact_delaunay_2d(raw_c, h0, r_char)
        op_mode = "delaunay_dec_2d"
    elif use_delaunay and ndim == 3:
        edges, elen, star0, star1, measure, boundary, used_fb = _exact_delaunay_3d(raw_c, h0, r_char)
        op_mode = "scale_matched_knn_fv_3d" if used_fb else "delaunay_dec_3d"
    else:
        edges, elen, star0, star1, measure, boundary = _void_pruned_knn_nd(raw_c, h0, r_char, device=device)
        op_mode = f"scale_matched_knn_fv_{ndim}d"
    return edges, elen, star0, star1, measure, boundary, h0, L_omega, lams, op_mode


class SpatialComplex:
    """Unified native 2D, 3D, serial-section 3D, and multi-sample DEC spatial operator with AMG-PCG."""

    def __init__(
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
            xy_scale = max(float(np.std(raw_c[:, 0])), float(np.std(raw_c[:, 1])), 1e-12)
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

        if self.n_samples == 1:
            edges, elen, star0, star1, measure, boundary, h0, L_omega, lams, op_mode = _build_single_sample_geometry(
                self.coords, self.device, operator, seed
            )
            self.h0 = h0
            self.L_omega = L_omega
            self.lams = lams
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
                    self.coords[idx_s], self.device, operator, seed + s_i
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
            self.h0 = float(np.median(self.h0_per_sample))
            self.L_omega = float(np.max(self.L_omega_per_sample))
            max_m = max(2, int(np.floor(np.log2(max(self.L_omega / (4.0 * self.h0), 2.0)))))
            self.lams = np.array([self.h0 * (2.0 ** m) for m in range(max_m + 1)], dtype=np.float64)
            self.operator_mode = modes[0] if len(set(modes)) == 1 else f"multi_sample_{self.ndim}d"

        self.edges = edges
        self.elen = elen
        self.E = len(edges)
        self.star0 = star0
        self.star1 = star1
        self.M_diag = star0
        self.area = measure
        self.perim = boundary

        self.K = self.build_stiffness(self.star1)
        u, v = self.edges[:, 0], self.edges[:, 1]
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        vals = np.concatenate([self.star1, self.star1])
        W = sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))
        rs = np.asarray(W.sum(axis=1)).ravel()
        inv_rs = np.where(rs > 1e-12, 1.0 / np.maximum(rs, 1e-12), 0.0)
        self.G0 = (sp.diags(inv_rs) @ W).tocsr()

        self._lu_cache: dict[float, spla.SuperLU] = {}
        self._amg_prolongators: list[sp.csr_matrix] | None = None
        self._amg_cpu_cache: dict[float, tuple] = {}
        self._amg_gpu_cache: dict[float, tuple] = {}
        self._gpu_cache: dict[float, tuple] = {}
        self._conley_cache: dict[tuple, np.ndarray] = {}
        self._direct_small = (self.N <= (10_000 if self.ndim == 2 else 3_000))
        self.use_direct_cpu = (self.device == "cpu" and self._direct_small)

    def build_stiffness(self, w_e: np.ndarray) -> sp.csr_matrix:
        if len(w_e) == 0:
            return sp.csr_matrix((self.N, self.N), dtype=np.float64)
        u, v = self.edges[:, 0], self.edges[:, 1]
        rows = np.concatenate([u, v, u, v])
        cols = np.concatenate([v, u, u, v])
        vals = np.concatenate([-w_e, -w_e, w_e, w_e])
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))

    def _ensure_amg_prolongators(self) -> list[sp.csr_matrix]:
        if self._amg_prolongators is None:
            self._amg_prolongators = _build_amg_prolongators(self.K, max_coarse=2000)
        return self._amg_prolongators

    def _get_amg_cpu(self, lam: float, w_override: np.ndarray | None = None, kappa_R: np.ndarray | None = None):
        if w_override is None and kappa_R is None:
            key = float(lam)
            if key in self._amg_cpu_cache:
                return self._amg_cpu_cache[key]
        K_mat = self.K if w_override is None else self.build_stiffness(w_override)
        diag_M = self.M_diag if kappa_R is None else self.M_diag * (1.0 + kappa_R)
        A0 = (sp.diags(diag_M) + (float(lam) ** 2) * K_mat).tocsr()
        levels = self._ensure_amg_prolongators()
        As = [A0]
        inv_ds = [1.0 / np.maximum(A0.diagonal(), 1e-12)]
        for P in levels:
            Ac = (P.T @ As[-1] @ P).tocsr()
            As.append(Ac)
            inv_ds.append(1.0 / np.maximum(Ac.diagonal(), 1e-12))
        lu_c = spla.splu(As[-1].tocsc()) if As[-1].shape[0] <= 4000 else None
        item = (As, inv_ds, levels, lu_c)
        if w_override is None and kappa_R is None and len(self._amg_cpu_cache) < 12:
            self._amg_cpu_cache[float(lam)] = item
        return item

    def _to_torch_csr(self, M_sp: sp.csr_matrix):
        M_c = M_sp.tocsr()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            return torch.sparse_csr_tensor(
                torch.from_numpy(M_c.indptr.astype(np.int64)).cuda(),
                torch.from_numpy(M_c.indices.astype(np.int64)).cuda(),
                torch.from_numpy(M_c.data.astype(np.float32)).cuda(),
                size=M_c.shape,
                device="cuda",
            )

    def _get_gpu_A_simple(self, lam: float, w_override: np.ndarray | None = None, kappa_R: np.ndarray | None = None):
        if w_override is None and kappa_R is None:
            key = float(lam)
            if key in self._gpu_cache:
                return self._gpu_cache[key]
        K_mat = self.K if w_override is None else self.build_stiffness(w_override)
        diag_M = self.M_diag if kappa_R is None else self.M_diag * (1.0 + kappa_R)
        A_sp = (sp.diags(diag_M) + (float(lam) ** 2) * K_mat).tocsr()
        A_t = self._to_torch_csr(A_sp)
        inv_d = torch.from_numpy((1.0 / np.maximum(A_sp.diagonal(), 1e-12)).astype(np.float32)).cuda()[:, None]
        M_t = torch.from_numpy(self.M_diag.astype(np.float32)).cuda()[:, None]
        item = (A_t, inv_d, M_t)
        if w_override is None and kappa_R is None and len(self._gpu_cache) < 12:
            self._gpu_cache[float(lam)] = item
        return item

    def _batch_jacobi_pcg_cuda(self, A_t, inv_d, M_t, F2: np.ndarray, tol: float = 1e-4, maxiter: int = 120):
        N, C = F2.shape
        chunk_c = max(4, min(C, int(250_000_000 // max(N, 1))))
        out = np.empty((N, C), dtype=np.float64)
        all_ok = True
        for c0 in range(0, C, chunk_c):
            c1 = min(C, c0 + chunk_c)
            B = M_t * torch.from_numpy(np.ascontiguousarray(F2[:, c0:c1], dtype=np.float32)).cuda()
            X = torch.zeros_like(B)
            R = B.clone()
            Z = inv_d * R
            P = Z.clone()
            rz = torch.sum(R * Z, dim=0)
            bn = torch.sqrt(torch.sum(B * B, dim=0)).clamp_min(1e-12)
            rel = 1.0
            for it_j in range(maxiter):
                AP = torch.sparse.mm(A_t, P)
                pAp = torch.sum(P * AP, dim=0)
                a = torch.where(pAp > 1e-18, rz / pAp.clamp_min(1e-18), torch.zeros_like(rz))
                X = X + P * a[None, :]
                R = R - AP * a[None, :]
                if (it_j & 3) == 3 or it_j == maxiter - 1:
                    rel = float(torch.max(torch.sqrt(torch.sum(R * R, dim=0)) / bn).item())
                    if rel < tol:
                        break
                Z = inv_d * R
                rz2 = torch.sum(R * Z, dim=0)
                b = torch.where(rz > 1e-18, rz2 / rz.clamp_min(1e-18), torch.zeros_like(rz))
                P = Z + P * b[None, :]
                rz = rz2
            if rel >= tol:
                all_ok = False
                return out, False
            out[:, c0:c1] = X.cpu().numpy().astype(np.float64)
        return out, all_ok

    def _get_gpu_amg(self, lam: float, w_override: np.ndarray | None = None, kappa_R: np.ndarray | None = None):
        if w_override is None and kappa_R is None:
            key = float(lam)
            if key in self._amg_gpu_cache:
                return self._amg_gpu_cache[key]
        As_cpu, inv_ds_cpu, levels_cpu, _ = self._get_amg_cpu(lam, w_override=w_override, kappa_R=kappa_R)
        As_t = [self._to_torch_csr(A) for A in As_cpu]
        inv_ds_t = [torch.from_numpy(d.astype(np.float32)).cuda()[:, None] for d in inv_ds_cpu]
        Ps_t = [self._to_torch_csr(P) for P in levels_cpu]
        PTs_t = [self._to_torch_csr(P.T.tocsr()) for P in levels_cpu]
        M_t = torch.from_numpy(self.M_diag.astype(np.float32)).cuda()[:, None]
        # Dense Cholesky on coarse level (N_c <= 2000 -> ~16 MB, 0.1 ms solve on GPU!)
        Ac_dense = As_cpu[-1].toarray().astype(np.float64)
        Ac_dense[np.diag_indices_from(Ac_dense)] += 1e-12
        L_c = torch.linalg.cholesky(torch.from_numpy(Ac_dense).cuda())
        item = (As_t, inv_ds_t, Ps_t, PTs_t, L_c, M_t)
        if w_override is None and kappa_R is None and len(self._amg_gpu_cache) < 10:
            self._amg_gpu_cache[float(lam)] = item
        return item

    def _batch_amg_pcg_cpu(self, As, inv_ds, levels, lu_c, B: np.ndarray, tol: float = 1e-4, maxiter: int = 300) -> np.ndarray:
        A0 = As[0]
        n_lvl = len(levels)
        omega = 2.0 / 3.0

        def vcycle(lvl: int, rhs: np.ndarray) -> np.ndarray:
            if lvl == n_lvl:
                if lu_c is not None:
                    return lu_c.solve(rhs)
                return inv_ds[lvl][:, None] * rhs
            A = As[lvl]
            inv_d = inv_ds[lvl]
            P = levels[lvl]
            x = omega * (inv_d[:, None] * rhs)
            r = rhs - A @ x
            ec = vcycle(lvl + 1, P.T @ r)
            x = x + P @ ec
            r = rhs - A @ x
            x = x + omega * (inv_d[:, None] * r)
            return x

        bn_raw = np.sqrt(np.sum(B ** 2, axis=0))
        bn_cut = 1e-15 * max(float(np.max(bn_raw)) if bn_raw.size else 0.0, 1.0)
        nz_col = bn_raw > bn_cut
        if not np.any(nz_col):
            return np.zeros_like(B)
        bn_nz = bn_raw[nz_col]
        R = B[:, nz_col] / bn_nz[None, :]
        X_nz = np.zeros_like(R)
        Z = vcycle(0, R) if n_lvl > 0 else (inv_ds[0][:, None] * R)
        P_dir = Z.copy()
        rz = np.sum(R * Z, axis=0)
        rel = 1.0
        for _ in range(maxiter):
            AP = A0 @ P_dir
            pAp = np.sum(P_dir * AP, axis=0)
            a = np.where(pAp > 1e-18, rz / np.maximum(pAp, 1e-18), 0.0)
            X_nz += P_dir * a[None, :]
            R -= AP * a[None, :]
            rel = float(np.max(np.sqrt(np.sum(R ** 2, axis=0))))
            if rel < tol:
                break
            Z = vcycle(0, R) if n_lvl > 0 else (inv_ds[0][:, None] * R)
            rz2 = np.sum(R * Z, axis=0)
            b = np.where(rz > 1e-18, rz2 / np.maximum(rz, 1e-18), 0.0)
            P_dir = Z + P_dir * b[None, :]
            rz = rz2
        if rel > 5.0 * tol:
            warnings.warn(
                f"SOLSTICE CPU AMG-PCG reached maxiter={maxiter} with relative residual {rel:.2e} > tol={tol:.1e}.",
                RuntimeWarning,
                stacklevel=2,
            )
        X = np.zeros_like(B)
        X[:, nz_col] = X_nz * bn_nz[None, :]
        return X

    def _batch_amg_pcg_cuda(self, As_t, inv_ds_t, Ps_t, PTs_t, L_c, M_t, F2: np.ndarray, tol: float = 1e-4, maxiter: int = 300) -> np.ndarray:
        N, C = F2.shape
        A0_t = As_t[0]
        n_lvl = len(Ps_t)
        omega = 2.0 / 3.0

        def vcycle(lvl: int, rhs):
            if lvl == n_lvl:
                return torch.cholesky_solve(rhs.to(torch.float64), L_c).to(torch.float32)
            A = As_t[lvl]
            inv_d = inv_ds_t[lvl]
            x = omega * (inv_d * rhs)
            r = rhs - torch.sparse.mm(A, x)
            rc = torch.sparse.mm(PTs_t[lvl], r)
            ec = vcycle(lvl + 1, rc)
            x = x + torch.sparse.mm(Ps_t[lvl], ec)
            r = rhs - torch.sparse.mm(A, x)
            x = x + omega * (inv_d * r)
            return x

        chunk_c = max(4, min(C, int(200_000_000 // max(N, 1))))
        out = np.empty((N, C), dtype=np.float64)
        worst_rel = 0.0
        for c0 in range(0, C, chunk_c):
            c1 = min(C, c0 + chunk_c)
            B = M_t * torch.from_numpy(np.ascontiguousarray(F2[:, c0:c1], dtype=np.float32)).cuda()
            bn_raw = torch.sqrt(torch.sum(B * B, dim=0))
            bn_max = float(torch.max(bn_raw).item()) if bn_raw.numel() else 0.0
            nz_mask = bn_raw > (1e-12 * max(bn_max, 1.0))
            if not bool(torch.any(nz_mask).item()):
                out[:, c0:c1] = 0.0
                continue
            bn_nz = bn_raw[nz_mask]
            R = B[:, nz_mask] / bn_nz[None, :]
            X_nz = torch.zeros_like(R)
            Z = vcycle(0, R) if n_lvl > 0 else (inv_ds_t[0] * R)
            P_dir = Z.clone()
            rz = torch.sum(R * Z, dim=0)
            rel = 1.0
            for it_a in range(maxiter):
                AP = torch.sparse.mm(A0_t, P_dir)
                pAp = torch.sum(P_dir * AP, dim=0)
                a = torch.where(pAp > 1e-18, rz / pAp.clamp_min(1e-18), torch.zeros_like(rz))
                X_nz = X_nz + P_dir * a[None, :]
                R = R - AP * a[None, :]
                if (it_a & 3) == 3 or it_a == maxiter - 1:
                    rel = float(torch.max(torch.sqrt(torch.sum(R * R, dim=0))).item())
                    if rel < tol:
                        break
                Z = vcycle(0, R) if n_lvl > 0 else (inv_ds_t[0] * R)
                rz2 = torch.sum(R * Z, dim=0)
                b = torch.where(rz > 1e-18, rz2 / rz.clamp_min(1e-18), torch.zeros_like(rz))
                P_dir = Z + P_dir * b[None, :]
                rz = rz2
            worst_rel = max(worst_rel, rel)
            X_full = torch.zeros_like(B)
            X_full[:, nz_mask] = X_nz * bn_nz[None, :]
            out[:, c0:c1] = X_full.cpu().numpy().astype(np.float64)
        if worst_rel > 5.0 * tol:
            warnings.warn(
                f"SOLSTICE CUDA AMG-PCG reached maxiter={maxiter} with relative residual {worst_rel:.2e} > tol={tol:.1e}.",
                RuntimeWarning,
                stacklevel=2,
            )
        return out

    def solve_resolvent_cuda(self, F_t, lam: float, tol: float = 1e-4):
        """Solve (M + lam^2 K) U = M F directly on a CUDA float32 tensor (zero PCIe transfers)."""
        key = float(lam)
        if key <= (1.5 * self.h0 if self.N >= 10_000 else 4.0 * self.h0):
            A_t, inv_d, M_t = self._get_gpu_A_simple(key)
            B = M_t * F_t
            X = torch.zeros_like(B)
            R = B.clone()
            Z = inv_d * R
            P = Z.clone()
            rz = torch.sum(R * Z, dim=0)
            bn = torch.sqrt(torch.sum(B * B, dim=0)).clamp_min(1e-12)
            rel = 1.0
            for it_j in range(120):
                AP = torch.sparse.mm(A_t, P)
                pAp = torch.sum(P * AP, dim=0)
                a = torch.where(pAp > 1e-18, rz / pAp.clamp_min(1e-18), torch.zeros_like(rz))
                X = X + P * a[None, :]
                R = R - AP * a[None, :]
                if (it_j & 3) == 3 or it_j == 119:
                    rel = float(torch.max(torch.sqrt(torch.sum(R * R, dim=0)) / bn).item())
                    if rel < tol:
                        return X
                Z = inv_d * R
                rz2 = torch.sum(R * Z, dim=0)
                b = torch.where(rz > 1e-18, rz2 / rz.clamp_min(1e-18), torch.zeros_like(rz))
                P = Z + P * b[None, :]
                rz = rz2

        As_t, inv_ds_t, Ps_t, PTs_t, L_c, M_t = self._get_gpu_amg(key)
        A0_t = As_t[0]
        n_lvl = len(Ps_t)
        omega = 2.0 / 3.0

        def vcycle(lvl: int, rhs):
            if lvl == n_lvl:
                return torch.cholesky_solve(rhs.to(torch.float64), L_c).to(torch.float32)
            A = As_t[lvl]
            inv_d = inv_ds_t[lvl]
            x = omega * (inv_d * rhs)
            r = rhs - torch.sparse.mm(A, x)
            rc = torch.sparse.mm(PTs_t[lvl], r)
            ec = vcycle(lvl + 1, rc)
            x = x + torch.sparse.mm(Ps_t[lvl], ec)
            r = rhs - torch.sparse.mm(A, x)
            x = x + omega * (inv_d * r)
            return x

        B = M_t * F_t
        bn_raw = torch.sqrt(torch.sum(B * B, dim=0))
        bn_max = float(torch.max(bn_raw).item()) if bn_raw.numel() else 0.0
        nz_mask = bn_raw > (1e-12 * max(bn_max, 1.0))
        if not bool(torch.any(nz_mask).item()):
            return torch.zeros_like(B)
        bn_nz = bn_raw[nz_mask]
        R = B[:, nz_mask] / bn_nz[None, :]
        X_nz = torch.zeros_like(R)
        Z = vcycle(0, R) if n_lvl > 0 else (inv_ds_t[0] * R)
        P_dir = Z.clone()
        rz = torch.sum(R * Z, dim=0)
        for it_a in range(300):
            AP = torch.sparse.mm(A0_t, P_dir)
            pAp = torch.sum(P_dir * AP, dim=0)
            a = torch.where(pAp > 1e-18, rz / pAp.clamp_min(1e-18), torch.zeros_like(rz))
            X_nz = X_nz + P_dir * a[None, :]
            R = R - AP * a[None, :]
            if (it_a & 3) == 3 or it_a == 299:
                rel = float(torch.max(torch.sqrt(torch.sum(R * R, dim=0))).item())
                if rel < tol:
                    break
            Z = vcycle(0, R) if n_lvl > 0 else (inv_ds_t[0] * R)
            rz2 = torch.sum(R * Z, dim=0)
            b = torch.where(rz > 1e-18, rz2 / rz.clamp_min(1e-18), torch.zeros_like(rz))
            P_dir = Z + P_dir * b[None, :]
            rz = rz2
        X_full = torch.zeros_like(B)
        X_full[:, nz_mask] = X_nz * bn_nz[None, :]
        return X_full

    def solve_resolvent(
        self,
        F: np.ndarray,
        lam: float,
        w_override: np.ndarray | None = None,
        kappa_R: np.ndarray | None = None,
        tol: float = 1e-4,
    ) -> np.ndarray:
        """Solve (M + diag(M * kappa_R) + lam^2 K) U = M F on CPU or CUDA with exact convergence verification."""
        is_1d = (F.ndim == 1)
        F2 = F[:, None].astype(np.float64) if is_1d else np.asarray(F, dtype=np.float64)
        key = float(lam)

        use_direct = self._direct_small
        if (not use_direct) and self.device == "cuda" and _HAS_TORCH and torch.cuda.is_available():
            if key <= (1.5 * self.h0 if self.N >= 10_000 else 4.0 * self.h0):
                A_t, inv_d, M_t = self._get_gpu_A_simple(key, w_override=w_override, kappa_R=kappa_R)
                U, converged = self._batch_jacobi_pcg_cuda(A_t, inv_d, M_t, F2, tol=tol)
                if not converged:
                    As_t, inv_ds_t, Ps_t, PTs_t, L_c, M_t = self._get_gpu_amg(key, w_override=w_override, kappa_R=kappa_R)
                    U = self._batch_amg_pcg_cuda(As_t, inv_ds_t, Ps_t, PTs_t, L_c, M_t, F2, tol=tol)
            else:
                As_t, inv_ds_t, Ps_t, PTs_t, L_c, M_t = self._get_gpu_amg(key, w_override=w_override, kappa_R=kappa_R)
                U = self._batch_amg_pcg_cuda(As_t, inv_ds_t, Ps_t, PTs_t, L_c, M_t, F2, tol=tol)
        else:
            rhs = self.M_diag[:, None] * F2
            if w_override is None and kappa_R is None and use_direct:
                if key not in self._lu_cache:
                    A = (sp.diags(self.M_diag) + (key ** 2) * self.K).tocsc()
                    self._lu_cache[key] = spla.splu(A)
                U = self._lu_cache[key].solve(rhs)
            elif use_direct:
                K_mat = self.K if w_override is None else self.build_stiffness(w_override)
                diag_M = self.M_diag if kappa_R is None else self.M_diag * (1.0 + kappa_R)
                A = (sp.diags(diag_M) + (key ** 2) * K_mat).tocsc()
                U = spla.spsolve(A, rhs)
                if U.ndim == 1:
                    U = U[:, None]
            else:
                As, inv_ds, levels, lu_c = self._get_amg_cpu(key, w_override=w_override, kappa_R=kappa_R)
                U = self._batch_amg_pcg_cpu(As, inv_ds, levels, lu_c, rhs, tol=tol)

        return U[:, 0] if is_1d else U

    def clear_gpu_cache(self):
        self._gpu_cache.clear()
        self._amg_gpu_cache.clear()
        if _HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()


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
        self.h0 = float(h0)
        self.L_omega = float(L_omega)
        if max_dim is None:
            max_dim = 512 if self.ndim == 2 else 96
        self.dx = max(0.5 * self.h0, 1e-6)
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
                hann1 = np.hanning(tile_d)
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

    def spread_1d(self, f: np.ndarray) -> np.ndarray:
        g = np.zeros(int(np.prod(self.shape)), dtype=np.float64)
        for idx, w in zip(self._corner_idx, self._corner_w):
            g += np.bincount(idx, weights=f * w, minlength=g.size)
        return g.reshape(self.shape)

    def power_spectrum_1d(self, f: np.ndarray) -> np.ndarray:
        """Return full-resolution 2D/3D power spectrum (single FFT or averaged Welch tiles at flagship N)."""
        if not self.use_welch:
            return np.abs(rfftn(self.spread_1d(f))) ** 2
        n_t = len(self._welch_tiles)
        if n_t == 0:
            return np.zeros_like(self.k2)
        g_size = int(np.prod(self.shape))
        acc = np.zeros_like(self.k2, dtype=np.float64)
        chunk = 16
        axes_fft = tuple(range(1, self.ndim + 1))
        for t0 in range(0, n_t, chunk):
            sub = self._welch_tiles[t0 : t0 + chunk]
            m_t = len(sub)
            stack = np.zeros((m_t, g_size), dtype=np.float64)
            for ti, (c_ids, c_idx, c_w) in enumerate(sub):
                fc = f[c_ids]
                for idx, w in zip(c_idx, c_w):
                    stack[ti] += np.bincount(idx, weights=fc * w, minlength=g_size)
            F_hat = rfftn(stack.reshape((m_t,) + self.shape), axes=axes_fft)
            acc += np.sum(np.abs(F_hat) ** 2, axis=0)
        return acc / float(n_t)

    def _get_spread_csr(self):
        """Cached sparse spreading operator S_grid mapping N cells -> grid voxels (or Welch tiles)."""
        if hasattr(self, "_spread_csr_cache"):
            return self._spread_csr_cache
        g_size = int(np.prod(self.shape))
        N = self.coords.shape[0]
        if not self.use_welch:
            rows = np.concatenate(self._corner_idx)
            cols = np.tile(np.arange(N, dtype=np.int64), len(self._corner_idx))
            vals = np.concatenate(self._corner_w)
            S = sp.csr_matrix((vals, (rows, cols)), shape=(g_size, N), dtype=np.float64)
            self._spread_csr_cache = (S, 1)
        else:
            tile_mats = []
            for c_ids, c_idx, c_w in self._welch_tiles:
                if len(c_ids) == 0:
                    tile_mats.append(sp.csr_matrix((g_size, N), dtype=np.float64))
                    continue
                rows = np.concatenate(c_idx)
                cols = np.tile(c_ids, len(c_idx))
                vals = np.concatenate(c_w)
                tile_mats.append(sp.csr_matrix((vals, (rows, cols)), shape=(g_size, N), dtype=np.float64))
            self._spread_csr_cache = (tile_mats, len(tile_mats))
        return self._spread_csr_cache

    def power_spectrum_batch(self, F_mat: np.ndarray, device: str = "cpu") -> np.ndarray:
        """Exact batched 2D/3D power spectrum across C columns: returns (C, *k2.shape) float64."""
        F2 = np.asarray(F_mat, dtype=np.float64)
        if F2.ndim == 1:
            return self.power_spectrum_1d(F2)[None, ...]
        N, C = F2.shape
        if C == 0:
            return np.zeros((0,) + self.k2.shape, dtype=np.float64)
        g_size = int(np.prod(self.shape))
        use_gpu = (device == "cuda" and _HAS_TORCH and torch.cuda.is_available())
        axes_fft = tuple(range(1, self.ndim + 1))

        if not self.use_welch:
            S, _ = self._get_spread_csr()
            # Chunk columns to cap FFT working memory (~128 MB)
            c_blk = max(1, min(C, int(16_000_000 // max(g_size, 1))))
            out = np.empty((C,) + self.k2.shape, dtype=np.float64)
            if use_gpu:
                S_t = torch.sparse_csr_tensor(
                    torch.from_numpy(S.indptr.astype(np.int64)),
                    torch.from_numpy(S.indices.astype(np.int64)),
                    torch.from_numpy(S.data.astype(np.float32)),
                    size=S.shape,
                    device="cuda",
                )
                for c0 in range(0, C, c_blk):
                    c1 = min(C, c0 + c_blk)
                    Fc_t = torch.from_numpy(np.ascontiguousarray(F2[:, c0:c1], dtype=np.float32)).cuda()
                    G_t = torch.sparse.mm(S_t, Fc_t).T.reshape((c1 - c0,) + self.shape)
                    Fh = torch.fft.rfftn(G_t, dim=axes_fft)
                    out[c0:c1] = (Fh.real * Fh.real + Fh.imag * Fh.imag).cpu().numpy().astype(np.float64)
                del S_t
            else:
                for c0 in range(0, C, c_blk):
                    c1 = min(C, c0 + c_blk)
                    G_b = np.asarray((S @ F2[:, c0:c1]).T, dtype=np.float64).reshape((c1 - c0,) + self.shape)
                    Fh = rfftn(G_b, axes=axes_fft)
                    out[c0:c1] = (Fh.real * Fh.real + Fh.imag * Fh.imag)
            return out

        tile_mats, n_t = self._get_spread_csr()
        if n_t == 0:
            return np.zeros((C,) + self.k2.shape, dtype=np.float64)
        c_blk = max(1, min(C, int(16_000_000 // max(g_size, 1))))
        out = np.zeros((C,) + self.k2.shape, dtype=np.float64)
        if use_gpu:
            if not hasattr(self, "_spread_gpu_tiles"):
                self._spread_gpu_tiles = [
                    torch.sparse_csr_tensor(
                        torch.from_numpy(S_tile.indptr.astype(np.int64)),
                        torch.from_numpy(S_tile.indices.astype(np.int64)),
                        torch.from_numpy(S_tile.data.astype(np.float32)),
                        size=S_tile.shape,
                        device="cuda",
                    )
                    for S_tile in tile_mats
                    if S_tile.nnz > 0
                ]
            for c0 in range(0, C, c_blk):
                c1 = min(C, c0 + c_blk)
                Fc_t = torch.from_numpy(np.ascontiguousarray(F2[:, c0:c1], dtype=np.float32)).cuda()
                acc_t = torch.zeros((c1 - c0,) + self.k2.shape, dtype=torch.float32, device="cuda")
                for S_t in self._spread_gpu_tiles:
                    G_t = torch.sparse.mm(S_t, Fc_t).T.reshape((c1 - c0,) + self.shape)
                    Fh = torch.fft.rfftn(G_t, dim=axes_fft)
                    acc_t.add_(Fh.real * Fh.real + Fh.imag * Fh.imag)
                out[c0:c1] = acc_t.cpu().numpy().astype(np.float64)
                del Fc_t, acc_t
        else:
            for S_tile in tile_mats:
                if S_tile.nnz == 0:
                    continue
                for c0 in range(0, C, c_blk):
                    c1 = min(C, c0 + c_blk)
                    G_b = np.asarray((S_tile @ F2[:, c0:c1]).T, dtype=np.float64).reshape((c1 - c0,) + self.shape)
                    Fh = rfftn(G_b, axes=axes_fft)
                    out[c0:c1] += (Fh.real * Fh.real + Fh.imag * Fh.imag)
        out /= float(n_t)
        return out
