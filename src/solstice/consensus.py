"""
Domains as what many maps of the tissue agree on.

How wide to smooth and how finely to cut a tissue cannot be read off the data: many cuts are almost equally good, and which of them is best changes with
the noise. So none is chosen. Every cell is averaged with its contacts again and again, and after 1, 2, 4, ... 128 rounds the field is cut into six numbers
of groups between K / 1.5 and 1.5 K. Two cells belong together as far as these maps put them into one group: average linkage over this agreement gives a
tree, and its K branches are the domains.

The maps of a scale have as much to say as its field tells about cells it was not made of: the squared correlation between the averages over one half of the
cells and the values of the other half. Where structure is finer than a scale, nothing is left of it; where a scale hardly averages, noise is.

Programs do not count alike. What makes a domain changes across its borders, that is, along the one direction in which the tissue around a place changes.
With J the gradient of the programs at a place and T the mean of JJ' around it, B = sum J'J is how much every program changes at all, and
A = sum J'(d T / tr T - 1)J how much more it does so in the direction of its surroundings. The programs are weighted by 1 + B^-1 A: a program counts d
times the share of its changes that go the way of the tissue (d: dimensions).

A map is a mixture of groups with one common covariance. Every cell contributes through a deterministic full-data coreset with exact full-tissue second
moments: maps are fitted over Euclidean and ridge-whitened starts, then every cell, those of the fit and later ones alike, is given to groups by one
function with the votes of its contacts. In agreement space, full-data coresets are consolidated by mass-weighted Ward into macroscopic regions before
mass-weighted average linkage cuts them into K domains, preventing tiny border slivers from displacing whole layers.
"""
from __future__ import annotations

import heapq

import numpy as np
import scipy.sparse as sp
from ._cpu import native, nearest, posterior

from .solver import again, blocks_of, share_out

ROUNDS = (1, 2, 4, 8, 16, 32, 64, 128)
FINEST, WIDE = 4, 8
FINER = tuple(1.5 ** (x / 5.0) for x in (-5, -3, -1, 1, 3, 5))
RIDGE = 0.2


def _softmax(L: np.ndarray) -> np.ndarray:
    return posterior(L)[0]


class Neighbourhood:
    """The contacts of the cells, whatever their weights."""

    def __init__(self, contacts: sp.spmatrix, coords: np.ndarray):
        self.n, self.coords = len(coords), coords
        A = abs(sp.csr_matrix(contacts, dtype=np.float64))
        A = sp.csr_matrix((A + A.T) > 0, dtype=np.float64)
        A = sp.csr_matrix(A - sp.diags(A.diagonal()))
        A.eliminate_zeros()
        A.sort_indices()
        if max(A.shape) < 2**31 and A.nnz < 2**31:
            if A.indices.dtype != np.int32:
                A.indices = A.indices.astype(np.int32)
            if A.indptr.dtype != np.int32:
                A.indptr = A.indptr.astype(np.int32)
        degree = np.diff(A.indptr)
        self.contacts = A
        inv_deg = 1.0 / np.maximum(degree, 1.0)
        v_data = np.repeat(inv_deg, degree) * A.data
        self.votes = sp.csr_matrix((v_data, A.indices, A.indptr), shape=A.shape, copy=False)
        self.votes_f32 = sp.csr_matrix((v_data.astype(np.float32), A.indices, A.indptr), shape=A.shape, copy=False)
        self.mean = (sp.diags(1.0 / (degree + 1.0)) @ (A + sp.identity(self.n, format="csr"))).tocsr()
        self.mean.sort_indices()
        if max(self.mean.shape) < 2**31 and self.mean.nnz < 2**31:
            if self.mean.indices.dtype != np.int32:
                self.mean.indices = self.mean.indices.astype(np.int32)
            if self.mean.indptr.dtype != np.int32:
                self.mean.indptr = self.mean.indptr.astype(np.int32)
        self._blocks_cache = None
        self._slopes = None
        self._adjoint = None

    @property
    def blocks(self):
        if self._blocks_cache is None:
            self._blocks_cache = [(b, self.votes[b].astype(np.float32)) for b in blocks_of(self.n)]
        return self._blocks_cache

    def smooth(self, F: np.ndarray, times: int) -> np.ndarray:
        """Means over the contacts, so many times."""
        return again(self.mean, F, times) if times and self.contacts.nnz else F

    def spread(self, F: np.ndarray, times: int) -> np.ndarray:
        """The transpose of smooth()."""
        if not times or not self.contacts.nnz:
            return F
        if self._adjoint is None:
            self._adjoint = self.mean.T.tocsr()
        return again(self._adjoint, F, times)

    def rounds(self, Z: np.ndarray, weight: np.ndarray | None, after: tuple[int, ...]):
        """Weighted means of the columns of Z over the contacts, after so many rounds of averaging (one array for each), in single precision."""
        w = np.ones((self.n, 1)) if weight is None else np.asarray(weight, dtype=np.float64)[:, None]
        X, done = np.hstack([w * Z, w]).astype(np.float32), 0
        for q in after:
            X, done = self.smooth(X, q - done), q
            if self.contacts.nnz:
                view = X[:, :-1].astype(np.float64)
                view /= np.maximum(X[:, -1:], 1e-3)
                yield view
                del view
            else:
                yield Z * (w > 0.0)

    def _slope_block(self, b: slice) -> list[sp.csr_matrix]:
        lo_p, hi_p = self.contacts.indptr[b.start], self.contacts.indptr[b.stop]
        A = sp.csr_matrix(
            (self.contacts.data[lo_p:hi_p], self.contacts.indices[lo_p:hi_p], self.contacts.indptr[b.start : b.stop + 1] - lo_p),
            shape=(b.stop - b.start, self.n),
            copy=False,
        )
        d = self.coords.shape[1]
        m, i = A.shape[0], np.repeat(np.arange(A.shape[0]), np.diff(A.indptr))
        u = self.coords[A.indices] - self.coords[b][i]
        far = np.sqrt(np.einsum("ij,ij->i", u, u))
        per = np.where(far > 0.0, 1.0 / np.where(far > 0.0, far, 1.0), 0.0)
        u = u * per[:, None]
        S = np.stack([np.bincount(i, u[:, p] * u[:, q], m) for p in range(d) for q in range(d)], axis=1).reshape(m, d, d)
        S += (1e-3 * np.trace(S, axis1=1, axis2=2) / d + 1e-9)[:, None, None] * np.eye(d)
        c = np.einsum("nab,nb->na", np.linalg.inv(S)[i], u) * per[:, None]
        own = sp.csr_matrix((np.ones(m), np.arange(b.start, b.stop), np.arange(m + 1)), shape=A.shape)
        return [sp.csr_matrix((c[:, a], A.indices, A.indptr), shape=A.shape) - sp.diags(np.bincount(i, c[:, a], m)) @ own for a in range(d)]

    def slopes(self) -> list[list[sp.csr_matrix]]:
        """Least-squares gradient of a field, every contact counting alike: for every block of cells one matrix for each dimension."""
        if self._slopes is None:
            if self.n > 50_000:
                return [self._slope_block(b) for b in blocks_of(self.n, 16384)]
            self._slopes = share_out(self._slope_block, blocks_of(self.n))
        return self._slopes


def direction_weights(t: Neighbourhood, P: np.ndarray, times: int) -> np.ndarray:
    """1 + B^-1 A of the programs P (columns), see above; the surroundings of a place are as wide as the field is smooth."""
    d, r = t.coords.shape[1], P.shape[1]
    if d < 2 or t.contacts.nnz == 0:
        return np.eye(r)
    if t.n <= 50_000:
        slopes = t.slopes()
        T = np.concatenate(share_out(lambda G: np.stack([np.einsum("nr,nr->n", p, q) for J in [[g @ P for g in G]] for p in J for q in J], axis=1), slopes))
        T = t.smooth((T / max(float(np.mean(T[:, :: d + 1])), 1e-300)).astype(np.float32), times).astype(np.float64)
        T = d * T / np.maximum(T[:, :: d + 1].sum(axis=1), 1e-12)[:, None] - np.eye(d).ravel()

        def parts(at: tuple[slice, list[sp.csr_matrix]]) -> np.ndarray:
            b, G = at
            J = [g @ P for g in G]
            return np.stack([sum(q.T @ q for q in J), sum(J[p].T @ (T[b, d * p + q, None] * J[q]) for p in range(d) for q in range(d))])

        B, A = sum(share_out(parts, list(zip(blocks_of(t.n), slopes))))
        return np.eye(r) + np.linalg.solve(B + (1e-6 * np.trace(B) / r + 1e-300) * np.eye(r), 0.5 * (A + A.T))

    # Megascale (>50k cells): stream 16,384-row blocks without caching 360 MB _slopes CSRs or 805 MB 65k-block J arrays (0-ULP identical!):
    blks = blocks_of(t.n, 16384)
    T = np.concatenate(share_out(
        lambda b: np.stack([np.einsum("nr,nr->n", p, q) for J in [[g @ P for g in t._slope_block(b)]] for p in J for q in J], axis=1),
        blks,
    ))
    T = t.smooth((T / max(float(np.mean(T[:, :: d + 1])), 1e-300)).astype(np.float32), times).astype(np.float64)
    T = d * T / np.maximum(T[:, :: d + 1].sum(axis=1), 1e-12)[:, None] - np.eye(d).ravel()

    def parts_stream(b: slice) -> np.ndarray:
        J = [g @ P for g in t._slope_block(b)]
        return np.stack([sum(q.T @ q for q in J), sum(J[p].T @ (T[b, d * p + q, None] * J[q]) for p in range(d) for q in range(d))])

    B, A = sum(share_out(parts_stream, blks))
    return np.eye(r) + np.linalg.solve(B + (1e-6 * np.trace(B) / r + 1e-300) * np.eye(r), 0.5 * (A + A.T))


class Map:
    """One mixture: what every group adds to the logarithm of a cell's likelihood (linear in the field), and the weight of the contacts' votes."""

    def __init__(self, slope: np.ndarray, level: np.ndarray, beta: float, origin: np.ndarray | None = None):
        self.slope, self.level, self.beta, self.origin = slope, level, beta, origin

    def groups(self, X: np.ndarray, t: Neighbourhood, sweeps: int = 5) -> np.ndarray:
        """Group of every cell."""
        from . import _cpu
        from .solver import team
        if self.origin is None:
            L = np.ascontiguousarray(X @ self.slope.T + self.level, dtype=np.float32)
        else:
            L = np.empty((len(X), len(self.level)), dtype=np.float32)
            for b in blocks_of(len(X)):
                L[b] = (X[b] - self.origin) @ self.slope.T + self.level
        fast = _cpu.potts_groups(L, t.votes_f32, float(self.beta), sweeps if t.contacts.nnz else 0, team())
        if fast is not None:
            return fast
        R, beta = _softmax(L), np.float32(self.beta)
        for _ in range(sweeps if t.contacts.nnz else 0):
            R = np.concatenate([_softmax(L[b] + beta * (V @ R)) for b, V in t.blocks])
        return R.argmax(axis=1).astype(np.min_scalar_type(R.shape[1] - 1))


def _wmedian(vals: np.ndarray, w: np.ndarray) -> float:
    o = np.argsort(vals, kind="stable")
    cw = np.cumsum(w[o])
    return float(vals[o[min(int(np.searchsorted(cw, 0.5 * cw[-1])), len(o) - 1)]])


def _canon_sign(v: np.ndarray) -> np.ndarray:
    return -v if v[int(np.argmax(np.abs(v)))] < 0.0 else v


def _shares(lab: np.ndarray) -> np.ndarray:
    k = int(lab.max()) + 1
    if k <= 1:
        return np.ones((len(lab), 1))
    R = np.full((len(lab), k), 0.02 / (k - 1))
    R[np.arange(len(lab)), lab] = 0.98
    return R


def _means(X: np.ndarray, lab: np.ndarray) -> np.ndarray:
    k = int(lab.max()) + 1
    at = sp.csc_matrix((np.ones(len(lab)), lab, np.arange(len(lab) + 1)), shape=(k, len(lab)))
    return np.asarray(at @ X) / np.maximum(np.bincount(lab, minlength=k), 1)[:, None]


def _nearest(X: np.ndarray, C: np.ndarray, turns: int = 30) -> np.ndarray:
    """Lloyd's algorithm from the centres C; centres without cells are left out."""
    tolerance = 1e-3
    result = nearest(X, C, turns, True, tolerance)
    if result is not None:
        return result[0]
    last = None
    for _ in range(turns):
        lab = (np.einsum("ij,ij->i", C, C)[None] - 2.0 * (X @ C.T)).argmin(axis=1)
        lab = np.unique(lab, return_inverse=True)[1].ravel()
        if last is not None and np.count_nonzero(lab != last) <= tolerance * len(lab):
            break
        last, C = lab, _means(X, lab)
    return lab


def _wmeans(P: np.ndarray, lab: np.ndarray, w: np.ndarray, k: int | None = None) -> np.ndarray:
    k = int(lab.max()) + 1 if k is None else k
    n = len(P)
    if k * n <= 65_536:
        W = np.zeros((k, n), dtype=np.float64)
        W[lab, np.arange(n)] = w
        return (W @ P) / np.maximum(W.sum(axis=1), 1e-12)[:, None]
    at = sp.csr_matrix((w, (lab, np.arange(n))), shape=(k, n))
    return np.asarray(at @ P, dtype=np.float64) / np.maximum(np.bincount(lab, weights=w, minlength=k), 1e-12)[:, None]


def _wlloyd(P: np.ndarray, w: np.ndarray, C: np.ndarray, turns: int = 30) -> np.ndarray:
    """Mass-weighted Lloyd's algorithm from centres C; empty centres are left out."""
    tot = max(float(w.sum()), 1e-300)
    mu = (w @ P) / tot
    Pc, Cc, last = P - mu, C - mu, None
    for _ in range(turns):
        lab = np.unique((np.einsum("ij,ij->i", Cc, Cc)[None] - 2.0 * (Pc @ Cc.T)).argmin(axis=1), return_inverse=True)[1].ravel()
        if last is not None and float(w[lab != last].sum()) <= 1e-3 * tot:
            break
        last, Cc = lab, _wmeans(Pc, lab, w)
    return lab


def _value_order(X: np.ndarray, c0: np.ndarray) -> np.ndarray:
    """Row-permutation- and translation-invariant total order over rows of X."""
    n, r = X.shape
    w1, w2 = np.arange(1, r + 1, dtype=np.float64), 1.0 / (np.arange(1, r + 1, dtype=np.float64) + 0.37)
    if n > 32_768:
        parts = share_out(lambda b: ((X[b] - c0) @ w1, (X[b] - c0) @ w2), blocks_of(n, 32_768))
        k1, k2 = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
    else:
        xc = X - c0
        k1, k2 = xc @ w1, xc @ w2
    idx = np.argsort(k1, kind="quicksort")
    eq = k1[idx[1:]] == k1[idx[:-1]]
    if np.any(eq):
        edges = np.flatnonzero(np.diff(np.r_[False, eq, False]))
        for a, b in zip(edges[0::2], edges[1::2]):
            sl = idx[a : b + 1]
            sl = sl[np.argsort(k2[sl], kind="stable")]
            eq2 = k2[sl[1:]] == k2[sl[:-1]]
            if np.any(eq2):
                e2 = np.flatnonzero(np.diff(np.r_[False, eq2, False]))
                for a2, b2 in zip(e2[0::2], e2[1::2]):
                    s2 = sl[a2 : b2 + 1]
                    sl[a2 : b2 + 1] = s2[np.lexsort(tuple(X[s2, j] for j in range(r - 1, -1, -1)))]
            idx[a : b + 1] = sl
    return idx


def _coreset_x(X: np.ndarray, most: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Full-data deterministic PCA-bisection coreset -> (w, C_norm, XX_norm, c0, shift_n, rms) in zero-mean unit-RMS coordinates."""
    X = np.asarray(X, dtype=np.float64)
    n, r = X.shape
    if n == 0:
        return np.zeros(0), np.zeros((0, r)), np.zeros((r, r)), np.zeros(r), np.zeros(r), 0.0
    if n > 32_768:
        mm = share_out(lambda b: (X[b].min(axis=0), X[b].max(axis=0)), blocks_of(n, 32_768))
        lo_x, hi_x = np.min([p[0] for p in mm], axis=0), np.max([p[1] for p in mm], axis=0)
    else:
        lo_x, hi_x = X.min(axis=0), X.max(axis=0)
    c0 = 0.5 * lo_x + 0.5 * hi_x
    span = float(np.max(hi_x - lo_x))
    if span <= 0.0:
        return np.array([float(n)]), np.zeros((1, r)), np.zeros((r, r)), c0, np.zeros(r), 0.0
    inv_sp = 1.0 / span
    idx = _value_order(X, c0)

    use_y = n <= 131_072
    if use_y:
        Y = np.empty((n, r), dtype=np.float64)
        if n > 32_768:
            share_out(lambda b: Y.__setitem__(b, (X[idx[b]] - c0) * inv_sp), blocks_of(n, 32_768))
            rparts = share_out(lambda b: (Y[b].sum(axis=0), Y[b].T @ Y[b]), blocks_of(n, 32_768))
            dm0_s, S0_s = sum(p[0] for p in rparts) / n, sum(p[1] for p in rparts)
        else:
            Y[:] = (X[idx] - c0) * inv_sp
            dm0_s, S0_s = Y.sum(axis=0) / n, Y.T @ Y
        del idx
    else:
        rparts = share_out(lambda b: ((xb := (X[idx[b]] - c0) * inv_sp).sum(axis=0), xb.T @ xb), blocks_of(n, 16_384))
        dm0_s, S0_s = sum(p[0] for p in rparts) / n, sum(p[1] for p in rparts)
    S0_s = S0_s - n * np.outer(dm0_s, dm0_s)
    S0_s = 0.5 * (S0_s + S0_s.T)
    sse0_s = max(float(np.trace(S0_s)), 0.0)
    rms_s = float(np.sqrt(sse0_s / n))
    rms = rms_s * span
    if rms <= 0.0:
        return np.array([float(n)]), np.zeros((1, r)), np.zeros((r, r)), c0, np.zeros(r), 0.0
    XX_n, shift_n = S0_s / (sse0_s / n), dm0_s / rms_s
    if n <= most:
        C_n = ((Y if use_y else (X[idx] - c0) * inv_sp) - dm0_s) / rms_s
        ord_l = np.lexsort(tuple([np.ones(n)] + [np.round(C_n[:, j], 10) for j in range(r - 1, -1, -1)]))
        return np.ones(n), C_n[ord_l], XX_n, c0, shift_n, rms

    sse_tol = 1e-12 * sse0_s

    def finish(cnt: int, mu_p: np.ndarray, s1: np.ndarray, s2: np.ndarray):
        dm = s1 / cnt
        mu = mu_p + dm
        if cnt < 2:
            return 0.0, mu, None
        S = s2 - cnt * np.outer(dm, dm)
        S = 0.5 * (S + S.T)
        sse = max(float(np.trace(S)), 0.0)
        return (sse, mu, S) if sse > sse_tol else (0.0, mu, None)

    heap, done, tid = [(-1.0, 0, 0, n, dm0_s, S0_s)], [], 1
    while heap and (len(heap) + len(done)) < most:
        _, _, lo, hi, mu, S_cur = heapq.heappop(heap)
        v = _canon_sign(np.linalg.eigh(S_cur)[1][:, -1])
        cnt = hi - lo
        if use_y:
            Yb = Y[lo:hi]
            if cnt > 32_768:
                def part_y(b: slice):
                    yc = Yb[b] - mu
                    lm = (yc @ v) <= 0.0
                    yl, yr = yc[lm], yc[~lm]
                    return Yb[b][lm], Yb[b][~lm], yl.sum(axis=0), yl.T @ yl, yr.sum(axis=0), yr.T @ yr

                parts = share_out(part_y, blocks_of(cnt, 32_768))
                n_left = sum(len(p[0]) for p in parts)
                if n_left == 0 or n_left == cnt:
                    done.append((lo, hi, mu))
                    continue
                pos_l, pos_r = lo, lo + n_left
                for p in parts:
                    nl, nr = len(p[0]), len(p[1])
                    if nl:
                        Y[pos_l : pos_l + nl], pos_l = p[0], pos_l + nl
                    if nr:
                        Y[pos_r : pos_r + nr], pos_r = p[1], pos_r + nr
                s1_l, s2_l = sum(p[2] for p in parts), sum(p[3] for p in parts)
                s1_r, s2_r = sum(p[4] for p in parts), sum(p[5] for p in parts)
            else:
                yc = Yb - mu
                lm = (yc @ v) <= 0.0
                n_left = int(np.count_nonzero(lm))
                if n_left == 0 or n_left == cnt:
                    done.append((lo, hi, mu))
                    continue
                yl, yr = yc[lm], yc[~lm]
                s1_l, s2_l, s1_r, s2_r = yl.sum(axis=0), yl.T @ yl, yr.sum(axis=0), yr.T @ yr
                yl_o, yr_o = Yb[lm], Yb[~lm]
                Yb[:n_left], Yb[n_left:] = yl_o, yr_o
        else:
            sub = idx[lo:hi]
            if cnt > 16_384:
                def part_i(b: slice):
                    sl = sub[b]
                    xb = (X[sl] - c0) * inv_sp - mu
                    lm = (xb @ v) <= 0.0
                    xl, xr = xb[lm], xb[~lm]
                    return sl[lm], sl[~lm], xl.sum(axis=0), xl.T @ xl, xr.sum(axis=0), xr.T @ xr

                parts = share_out(part_i, blocks_of(cnt, 16_384))
                sl_l, sl_r = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
                n_left = len(sl_l)
                if n_left == 0 or n_left == cnt:
                    done.append((lo, hi, mu))
                    continue
                idx[lo : lo + n_left], idx[lo + n_left : hi] = sl_l, sl_r
                s1_l, s2_l = sum(p[2] for p in parts), sum(p[3] for p in parts)
                s1_r, s2_r = sum(p[4] for p in parts), sum(p[5] for p in parts)
            else:
                xb = (X[sub] - c0) * inv_sp - mu
                lm = (xb @ v) <= 0.0
                n_left = int(np.count_nonzero(lm))
                if n_left == 0 or n_left == cnt:
                    done.append((lo, hi, mu))
                    continue
                xl, xr = xb[lm], xb[~lm]
                s1_l, s2_l, s1_r, s2_r = xl.sum(axis=0), xl.T @ xl, xr.sum(axis=0), xr.T @ xr
                idx[lo:hi] = np.concatenate([sub[lm], sub[~lm]])
        for a, b, sc, mc, Sc in (
            (lo, lo + n_left, *finish(n_left, mu, s1_l, s2_l)),
            (lo + n_left, hi, *finish(cnt - n_left, mu, s1_r, s2_r)),
        ):
            if Sc is not None:
                heapq.heappush(heap, (-round(sc / sse0_s, 10), tid, a, b, mc, Sc))
                tid += 1
            else:
                done.append((a, b, mc))

    leaves = done + [(lo, hi, mu) for _, _, lo, hi, mu, _ in heap]
    C_n = (np.stack([mu for _, _, mu in leaves], axis=0) - dm0_s) / rms_s
    w = np.array([hi - lo for lo, hi, _ in leaves], dtype=np.float64)
    ord_l = np.lexsort(tuple([w] + [np.round(C_n[:, j], 10) for j in range(r - 1, -1, -1)]))
    return w[ord_l], C_n[ord_l], XX_n, c0, shift_n, rms


def _coreset_h(labels: list[np.ndarray], say: np.ndarray, maps: list[list[Map]], most: int) -> tuple[np.ndarray, np.ndarray]:
    """O(N * Q) max-SSE bisection of all cells in _shown() without forming dense N x D."""
    n, q = len(labels[0]), len(labels)
    sizes = [len(m.level) for ms in maps for m in ms]
    at = np.cumsum([0] + sizes)
    D = int(at[-1])
    alpha = np.repeat(say, [len(ms) for ms in maps])
    alpha = alpha / max(float(alpha.sum()), 1e-300)
    wq = np.sqrt(alpha)
    q_of_col = np.repeat(np.arange(q, dtype=np.int64), sizes)
    w_col, a_col = wq[q_of_col], alpha[q_of_col]
    G = (np.stack(labels, axis=1) + at[:-1]).astype(np.int16 if D <= 32_767 else np.int32)
    basis = np.cos(np.outer(np.arange(1, D + 1, dtype=np.float64), np.arange(1, 5, dtype=np.float64)))

    if n <= most:
        M_h = sp.csr_matrix((np.tile(wq, n), G.ravel(), np.arange(0, n * q + 1, q)), shape=(n, D)).toarray()
        pk = np.round(M_h @ basis, 10)
        return np.ones(n), M_h[np.lexsort((pk[:, 3], pk[:, 2], pk[:, 1], pk[:, 0]))]

    idx = np.arange(n, dtype=np.int64)

    def bc(sub: np.ndarray) -> np.ndarray:
        if len(sub) <= 32_768:
            return np.bincount(G[sub].ravel(), minlength=D)
        return sum(share_out(lambda b: np.bincount(G[sub[b]].ravel(), minlength=D), blocks_of(len(sub), 32_768)))

    def stats(lo: int, hi: int):
        cnt, cnt_j = hi - lo, bc(idx[lo:hi])
        p_j = cnt_j / float(cnt)
        bh = p_j * w_col
        sse = cnt * max(0.0, 1.0 - float(bh @ bh))
        if cnt <= 1 or sse <= 1e-12:
            return 0.0, bh, None, cnt_j
        var_j = a_col * p_j * (1.0 - p_j)
        j_star = int(np.argmax(np.round(var_j, 12)))
        return (sse, bh, j_star, cnt_j) if var_j[j_star] > 1e-15 else (0.0, bh, None, cnt_j)

    sse0, bh0, js0, cj0 = stats(0, n)
    heap, done, tid = ([(-1.0, 0, 0, n, bh0, js0, cj0)], [], 1) if js0 is not None else ([], [(0, n, bh0)], 0)
    while heap and (len(heap) + len(done)) < most:
        _, _, lo, hi, bh, j_star, cnt_j = heapq.heappop(heap)
        sub, cnt = idx[lo:hi], hi - lo
        has = G[sub, q_of_col[j_star]] == j_star
        n_in = int(np.count_nonzero(has))
        if n_in == 0 or n_in == cnt:
            done.append((lo, hi, bh))
            continue
        cnt_in = bc(sub[has])
        v = (cnt_in / float(n_in) - (cnt_j - cnt_in) / float(cnt - n_in)) * w_col
        proj = v[G[sub]] @ wq if cnt <= 32_768 else np.concatenate(share_out(lambda b: v[G[sub[b]]] @ wq, blocks_of(cnt, 32_768)))
        left = proj <= float(bh @ v)
        n_left = int(np.count_nonzero(left))
        if n_left == 0 or n_left == cnt:
            left, n_left = has, n_in
        idx[lo:hi] = np.concatenate([sub[left], sub[~left]])
        for a, b in ((lo, lo + n_left), (lo + n_left, hi)):
            sc, bhc, jsc, cjc = stats(a, b)
            if jsc is not None:
                heapq.heappush(heap, (-round(sc / max(sse0, 1e-300), 10), tid, a, b, bhc, jsc, cjc))
                tid += 1
            else:
                done.append((a, b, bhc))

    leaves = done + [(lo, hi, bh) for _, _, lo, hi, bh, _, _ in heap]
    M_h = np.stack([bh for _, _, bh in leaves], axis=0)
    w_h = np.array([hi - lo for lo, hi, _ in leaves], dtype=np.float64)
    pk = np.round(M_h @ basis, 10)
    ord_l = np.lexsort((w_h, pk[:, 3], pk[:, 2], pk[:, 1], pk[:, 0]))
    return w_h[ord_l], M_h[ord_l]


def _tree(P: np.ndarray, w: np.ndarray, metric: str) -> np.ndarray:
    """Exact mass-weighted Ward or average-linkage (1 - <h_a, h_b>) tree via compact Lance-Williams O(M^2) NN-chain."""
    m = len(w)
    if m <= 1:
        return np.zeros((0, 4))
    w_tot = max(float(w.sum()), 1e-300)
    cur_W = (w / w_tot).astype(np.float64).copy()
    is_ward = metric == "ward"
    if is_ward:
        P0 = P - (0.5 * P.min(axis=0) + 0.5 * P.max(axis=0))
        cur_C = (P0 - (cur_W @ P0)).astype(np.float64, copy=True)
        sc = float(np.sqrt(max(float(cur_W @ np.einsum("ij,ij->i", cur_C, cur_C)), 0.0)))
        if sc > 0.0:
            cur_C /= sc
        G = cur_C @ cur_C.T
        sq = np.einsum("ij,ij->i", cur_C, cur_C)
        cost = (cur_W[:, None] * cur_W[None, :] / np.maximum(cur_W[:, None] + cur_W[None, :], 1e-300)) * np.maximum(sq[:, None] + sq[None, :] - (G + G.T), 0.0)
    else:
        G = P @ P.T
        cost = np.maximum(1.0 - 0.5 * (G + G.T), 0.0)
    cost = 0.5 * (cost + cost.T)
    np.fill_diagonal(cost, np.inf)

    node_id, node_h, merges, chain = list(range(m)), [0.0] * (2 * m - 1), [], []
    n_alive, next_id, inf = m, m, np.inf
    while n_alive > 1:
        if not chain:
            chain.append(0)
        u = chain[-1]
        row_u = cost[u, :n_alive]
        v = int(np.argmin(row_u))
        if len(chain) >= 2:
            prev, duv = chain[-2], float(row_u[v])
            if float(row_u[prev]) <= duv + 1e-12 * max(duv, 1e-300):
                v = prev
        if len(chain) >= 2 and v == chain[-2]:
            a, b = (u, v) if u < v else (v, u)
            ia, ib = (node_id[a], node_id[b]) if node_id[a] < node_id[b] else (node_id[b], node_id[a])
            wa, wb, d_ab = float(cur_W[a]), float(cur_W[b]), float(cost[a, b])
            wn = wa + wb
            h_new = max((d_ab ** 0.5 if d_ab > 0.0 else 0.0) if is_ward else (d_ab if d_ab > 0.0 else 0.0), node_h[ia], node_h[ib])
            node_h[next_id] = h_new
            merges.append((ia, ib, h_new, wn * w_tot))
            W_act = cur_W[:n_alive]
            ca = (
                ((wa + W_act) * cost[a, :n_alive] + (wb + W_act) * cost[b, :n_alive] - W_act * d_ab) / (wn + W_act)
                if is_ward else (wa * cost[a, :n_alive] + wb * cost[b, :n_alive]) / wn
            )
            np.maximum(ca, 0.0, out=ca)
            ca[a] = inf
            cost[a, :n_alive] = cost[:n_alive, a] = ca
            cur_W[a], node_id[a], next_id = wn, next_id, next_id + 1
            last = n_alive - 1
            if b != last:
                cost[b, :last] = cost[last, :last]
                cost[:last, b] = cost[:last, last]
                cost[b, b] = inf
                cur_W[b], node_id[b] = cur_W[last], node_id[last]
                for ci in range(len(chain) - 2):
                    if chain[ci] == last:
                        chain[ci] = b
            n_alive = last
            chain[-2:] = []
        else:
            chain.append(v)

    order_h = sorted(range(len(merges)), key=lambda i: (merges[i][2], i))
    remap = list(range(m)) + [0] * len(merges)
    for new_i, old_i in enumerate(order_h):
        remap[m + old_i] = m + new_i
    return np.array([(min(remap[ia], remap[ib]), max(remap[ia], remap[ib]), h, wn) for ia, ib, h, wn in (merges[i] for i in order_h)], dtype=np.float64)


def _whiten_ridge(C: np.ndarray, w: np.ndarray) -> np.ndarray:
    n, r = max(float(w.sum()), 1e-300), C.shape[1]
    Xc = C - (w @ C) / n
    S = ((w[:, None] * Xc).T @ Xc) / n
    S = (1.0 - RIDGE) * 0.5 * (S + S.T) + (RIDGE * float(np.trace(S)) / r + 1e-9) * np.eye(r)
    ev, V = np.linalg.eigh(S)
    return Xc @ ((V / np.sqrt(np.maximum(ev, 1e-12))) @ V.T)


def _pc1_place(P: np.ndarray, w: np.ndarray) -> np.ndarray:
    n = max(float(w.sum()), 1e-300)
    Pc = P - (w @ P) / n
    S = ((w[:, None] * Pc).T @ Pc) / n
    v = _canon_sign(np.linalg.eigh(0.5 * (S + S.T))[1][:, -1])
    o = np.argsort(Pc @ v, kind="stable")
    cw = np.cumsum(w[o])
    out = np.empty(len(P), dtype=np.float64)
    out[o] = (cw - 0.5 * w[o]) / max(float(cw[-1]), 1e-300)
    return out


def _mixture(X: np.ndarray, w: np.ndarray, R: np.ndarray, XX: np.ndarray, n: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Slopes and levels of the weighted mixture fitting shares R with exact full-N XX, and its constant free-energy part."""
    r = X.shape[1]
    wR = w[:, None] * R
    m = np.maximum(wR.sum(axis=0), 1e-6)
    C = (wR.T @ X) / m[:, None]
    S = (XX - (C * m[:, None]).T @ C) / n
    S = (1.0 - RIDGE) * 0.5 * (S + S.T) + (RIDGE * float(np.trace(S)) / r + 1e-9) * np.eye(r)
    sc = max(float(np.trace(S)) / r, 1e-300)
    Lc = np.linalg.cholesky(S / sc)
    Li = np.linalg.inv(Lc)
    P = (Li.T @ Li) / sc
    B = C @ P
    logdet = 2.0 * float(np.sum(np.log(np.diag(Lc)))) + r * float(np.log(sc))
    return B, np.log(np.maximum(m / n, 1e-3 / len(m))) - 0.5 * np.einsum("ij,ij->i", B, C), 0.5 * (logdet + float(np.sum(P * XX)) / n)


def _learn(X: np.ndarray, w: np.ndarray, R: np.ndarray, XX: np.ndarray, beta: float | None, turns: int = 60) -> tuple[float, Map]:
    """Weighted tied-GMM EM (beta == 0) or self-coupled mean-field fit (beta > 0) on coreset (X, w) with exact full-N XX."""
    n, pure = float(w.sum()), (beta == 0.0)
    for it in range(turns):
        B, c, rest = _mixture(X, w, R, XX, n)
        L = X @ B.T + c
        if beta is None:
            two = np.partition(L, -2, axis=1)[:, -2:] if L.shape[1] > 1 else None
            beta = _wmedian(two[:, 1] - two[:, 0], w) if two is not None else 0.0
        R, change = posterior(L, R, 0.0 if pure else beta)
        if change < (1e-3 if pure else 1e-2) and it >= 6:
            break
    if pure:
        B, c, rest = _mixture(X, w, R, XX, n)
        L = X @ B.T + c
        mL = L.max(axis=1)
        two = np.partition(L, -2, axis=1)[:, -2:] if L.shape[1] > 1 else None
        return rest - float(w @ (mL + np.log(np.sum(np.exp(L - mL[:, None]), axis=1)))) / n, Map(B, c, _wmedian(two[:, 1] - two[:, 0], w) if two is not None else 0.0)
    ent = np.sum(w[:, None] * (R * L + 0.5 * beta * R * R - R * np.log(np.maximum(R, 1e-300))))
    return rest - float(ent) / n, Map(B, c, float(beta))


def branches(tree: np.ndarray, k: int) -> np.ndarray:
    """The k branches of a tree over n points: branch of every point."""
    if native is not None and len(tree):
        return native.branches(tree, int(k))
    n = len(tree) + 1
    top = np.arange(2 * n - 1)
    for i in range(n - min(k, n)):
        top[int(tree[i, 0])] = top[int(tree[i, 1])] = n + i
    for i in range(2 * n - 2, -1, -1):
        top[i] = top[top[i]]
    return np.unique(top[:n], return_inverse=True)[1].ravel()


class Consensus:
    """The maps of one tissue, and the domains they agree on."""

    def fit(self, t: Neighbourhood, Z: np.ndarray, Z_free: np.ndarray, half: np.ndarray, weight: np.ndarray | None, k: int) -> tuple[np.ndarray, np.ndarray | None]:
        """
        Z: programs of the cells, unsmoothed; Z_free: the same as programs see every cell that it had no part in; half: whether a cell is in the first half of
        the cells, which are mixed everywhere; weight: how much every cell counts in a mean; k: number of domains. Returns what predict() returns.
        """
        self.k, self.scales, self.maps, self.table, self.say = min(k, t.n), [], [], None, []
        if self.k < 2:
            return self.predict(t, Z, weight)
        finer = list(dict.fromkeys(min(max(2, int(round(k * f))), t.n) for f in FINER))
        labels, weight = [], np.ones(t.n) if weight is None else weight
        if float(weight.sum()) <= 0.0:
            weight = np.ones(t.n)
        free_mu = (weight @ Z_free) / weight.sum()
        r_dim = Z.shape[1]
        # Build float32 walk states in-place without 384 MB float64 `free`, `U`, `V` allocations (-1.54 GiB at 1M cells, 0-ULP identical!):
        w_col = np.asarray(weight, dtype=np.float64)[:, None]
        Xz = np.empty((t.n, r_dim + 1), dtype=np.float32)
        Xu = np.empty((t.n, r_dim + 1), dtype=np.float32)
        Xv = np.empty((t.n, r_dim + 1), dtype=np.float32)
        for b in blocks_of(t.n):
            wb = w_col[b]
            wh = wb * half[b, None]
            wn = wb * (~half[b, None])
            fb = Z_free[b] - free_mu
            Xz[b, :r_dim] = wb * Z[b]
            Xz[b, r_dim:] = wb
            Xu[b, :r_dim] = wh * fb
            Xu[b, r_dim:] = wh
            Xv[b, :r_dim] = wn * fb
            Xv[b, r_dim:] = wn
        done = 0
        has_c = bool(t.contacts.nnz)
        for times in ROUNDS:
            step_q = times - done
            done = times
            if step_q > 0 and has_c:
                Xz = t.smooth(Xz, step_q)
            if has_c:
                F = Xz[:, :-1].astype(np.float64)
                F /= np.maximum(Xz[:, -1:], 1e-3)
            else:
                F = Z * (w_col > 0.0)
            mean = F.mean(axis=0)
            F -= mean
            size = float(np.sqrt(np.mean(np.sum(F ** 2, axis=1))))
            W = direction_weights(t, F / max(size, 1e-300), times)
            X = F @ W
            del F
            size = float(np.sqrt(np.mean(np.sum(X ** 2, axis=1))))
            if size > 0.0:
                W = W / size
                X /= size
            else:
                W = 0.0 * W
                X.fill(0.0)
            self.scales.append((mean, W))
            maps_s = self._learned(X, finer)
            self.maps.append(maps_s)
            # Run each Map across all C++ threads sequentially when native is active (-480 MB thread-pool RAM!), else share_out:
            from . import _cpu
            if _cpu.native is not None and has_c:
                labels += [m.groups(X, t) for m in maps_s]
            else:
                labels += share_out(lambda m: m.groups(X, t), maps_s)
            del X

            if step_q > 0 and has_c:
                Xu = t.smooth(Xu, step_q)
                Xv = t.smooth(Xv, step_q)
            both = size_v = all_ = 0.0
            for b in blocks_of(t.n):
                fb = Z_free[b] - free_mu
                if has_c:
                    ub = Xu[b, :-1].astype(np.float64) / np.maximum(Xu[b, -1:], 1e-3)
                    vb = Xv[b, :-1].astype(np.float64) / np.maximum(Xv[b, -1:], 1e-3)
                else:
                    ub = fb * ((w_col[b] * half[b, None]) > 0.0)
                    vb = fb * ((w_col[b] * (~half[b, None])) > 0.0)
                told_b = np.where(half[b, None], vb, ub) @ W
                cells_b = fb @ W
                wb1 = weight[b]
                both += float(wb1 @ np.einsum("ij,ij->i", told_b, cells_b))
                size_v += float(wb1 @ np.einsum("ij,ij->i", told_b, told_b))
                all_ += float(wb1 @ np.einsum("ij,ij->i", cells_b, cells_b))
            self.say.append(max(both, 0.0) ** 2 / max(size_v * all_, 1e-300))
        del Xz, Xu, Xv
        t._slopes = None
        self.say = np.array(self.say) if max(self.say) > 0.0 else np.ones(len(ROUNDS))
        self._agree(labels)
        return self._domains(t, labels)

    @staticmethod
    def _learned(X: np.ndarray, finer: list[int]) -> list[Map]:
        """For every number of groups the best mean-field map over Euclidean and ridge-whitened Ward/PC1 starts on a full-data coreset."""
        n, r = X.shape
        w, C, XX, c0, shift_n, rms = _coreset_x(X, min(n, max(512, max(finer))))
        if rms <= 0.0:
            return [Map(np.zeros((1, r)), np.zeros(1), 0.0) for _ in finer]
        C_wh = _whiten_ridge(C, w)
        trees, places = ((C, _tree(C, w, "ward")), (C_wh, _tree(C_wh, w, "ward"))), ((C, _pc1_place(C, w)), (C_wh, _pc1_place(C_wh, w)))

        def canon(lab: np.ndarray) -> bytes:
            _, first = np.unique(lab, return_index=True)
            inv = np.empty(len(first), dtype=np.int64)
            inv[np.argsort(first)] = np.arange(len(first))
            return inv[lab].tobytes()

        def best(k: int) -> Map:
            seen, inits = set(), []
            for P_m, g in [(P_m, branches(tr, k)) for P_m, tr in trees] + [(P_m, np.minimum((pl * k).astype(np.int64), k - 1)) for P_m, pl in places]:
                lab = _wlloyd(P_m, w, _wmeans(P_m, np.unique(g, return_inverse=True)[1].ravel(), w))
                key = canon(lab)
                if key not in seen:
                    seen.add(key)
                    inits.append(lab)
            em_fits = [_learn(C, w, _shares(lab), XX, 0.0) for lab in inits]
            best_em = em_fits[0]
            for cand in em_fits[1:]:
                if cand[0] < best_em[0] - 1e-9 * abs(best_em[0]):
                    best_em = cand
            beta_sym, found = best_em[1].beta, (np.inf, None)
            cands, seen_em = [_shares(lab) for lab in inits], []
            for _, m_em in em_fits:
                R_em = _softmax(C @ m_em.slope.T + m_em.level)
                sig = sorted(R_em[:, j].round(6).tobytes() for j in range(R_em.shape[1]))
                if sig not in seen_em:
                    seen_em.append(sig)
                    cands.append(R_em)
            for R0 in cands:
                free, m = _learn(C, w, R0, XX, beta_sym)
                if free < found[0] - 1e-9 * abs(free):
                    found = free, m
            m = found[1]
            slope = m.slope / rms
            if float(np.max(np.abs(c0))) <= 1e4 * rms:
                return Map(slope, m.level - m.slope @ shift_n - slope @ c0, m.beta)
            return Map(slope, m.level - m.slope @ shift_n, m.beta, origin=c0)

        return [best(k) for k in finer] if max(finer) <= 32 else share_out(best, finer)

    def _shown(self, labels: list[np.ndarray]) -> sp.csr_matrix:
        """Which group of every map each cell is in: cells x groups of all maps, the root of what the map has to say (in all 1) or zero."""
        at = np.cumsum([0] + [len(m.level) for maps in self.maps for m in maps])
        n, q, say = len(labels[0]), len(labels), np.repeat(self.say, [len(maps) for maps in self.maps])
        dtype = np.int32 if max(at[-1], n * q) < 2**31 else np.int64
        groups = np.empty((n, q), dtype=dtype)
        for j, label in enumerate(labels):
            np.add(label, at[j], out=groups[:, j], dtype=dtype, casting="unsafe")
        return sp.csr_matrix((np.tile(np.sqrt(say / say.sum()), n), groups.ravel(), np.arange(0, n * q + 1, q, dtype=dtype)), shape=(n, at[-1]))

    def _agree(self, labels: list[np.ndarray]) -> None:
        """Two-stage full-data agreement tree: mass-weighted Ward absorbs border slivers into 2K macroscopic regions, then weighted average linkage cuts to K."""
        w_h, M_h = _coreset_h(labels, self.say, self.maps, min(len(labels[0]), max(512, 2 * self.k)))
        n_uniq = len(np.unique(np.round(M_h, 10), axis=0))
        k_need = min(self.k, n_uniq)
        if k_need <= 1:
            self.table = ((w_h @ M_h) / max(float(w_h.sum()), 1e-300)).reshape(1, -1)
            return

        own = np.arange(len(M_h))

        def pick(tree: np.ndarray, g_map: np.ndarray | None, k_max: int) -> tuple[np.ndarray, int]:
            for lso in (True, False):
                for k_try in range(k_need, k_max + 1):
                    b = branches(tree, k_try)
                    br = b if g_map is None else b[g_map]
                    table = _wmeans(M_h, br, w_h, k=k_try)
                    sim = M_h @ table.T
                    if lso:
                        mass = np.bincount(br, weights=w_h, minlength=k_try)
                        sim[own, br] = np.where(mass[br] > 1.0, sim[own, br], -np.inf)
                        valid = np.any(np.isfinite(sim), axis=1)
                        size = np.bincount(sim[valid].argmax(axis=1), weights=w_h[valid], minlength=k_try) if np.any(valid) else np.zeros(k_try, dtype=np.float64)
                    else:
                        size = np.bincount(sim.argmax(axis=1), weights=w_h, minlength=k_try)
                    live = int(np.count_nonzero(size > 0))
                    if live >= k_need:
                        return table[np.sort(np.argsort(-size, kind="stable")[:k_need])], live
            return table[np.sort(np.argsort(-size, kind="stable")[:k_need])], live

        m_cap = min(len(w_h), n_uniq, max(k_need, 2 * self.k))
        tree1 = _tree(M_h, w_h, "ward")
        if m_cap <= k_need:
            self.table = pick(tree1, None, len(w_h))[0]
            return
        g1 = np.unique(branches(tree1, m_cap), return_inverse=True)[1].ravel()
        g1_l = _wlloyd(M_h, w_h, _wmeans(M_h, g1, w_h), turns=25)
        if int(g1_l.max()) + 1 >= k_need:
            g1 = g1_l
        k1 = int(g1.max()) + 1
        w1, M1 = np.bincount(g1, weights=w_h, minlength=k1).astype(np.float64), _wmeans(M_h, g1, w_h, k=k1)
        if k1 <= k_need:
            live = int(np.count_nonzero(np.bincount((M_h @ M1.T).argmax(axis=1), weights=w_h, minlength=k1) > 0))
            self.table = M1 if live >= k_need else pick(tree1, None, len(w_h))[0]
            return
        table, live = pick(_tree(M1, w1, "average"), g1, k1)
        self.table = table if live >= k_need else pick(tree1, None, len(w_h))[0]

    def predict(self, t: Neighbourhood, Z: np.ndarray, weight: np.ndarray | None) -> tuple[np.ndarray, np.ndarray | None]:
        """For every cell of a tissue the share of the maps that keep it with the cells of each domain, and its group in every map."""
        if self.k < 2:
            return np.ones((t.n, 1)), None
        if weight is not None and float(weight.sum()) <= 0.0:
            weight = np.ones(t.n)
        from . import _cpu
        has_c = bool(t.contacts.nnz)
        labels = []
        for F, (mean, W), maps in zip(t.rounds(Z, weight, ROUNDS), self.scales, self.maps):
            X = (F - mean) @ W
            if _cpu.native is not None and has_c:
                labels += [m.groups(X, t) for m in maps]
            else:
                labels += share_out(lambda m: m.groups(X, t), maps)
        return self._domains(t, labels)

    def _domains(self, t: Neighbourhood, labels: list[np.ndarray]):
        # Zero-CSR block-streaming accumulation: avoids 576 MB (1M x 48) float64 CSR + 384 MB int64 reshape at megascale!
        at = np.cumsum([0] + [len(m.level) for maps in self.maps for m in maps])
        n, q = len(labels[0]), len(labels)
        say = np.repeat(self.say, [len(maps) for maps in self.maps])
        w = np.sqrt(say / say.sum())
        out = np.zeros((n, len(self.table)), dtype=np.float64)
        for j, label in enumerate(labels):
            T_j = w[j] * self.table[:, at[j] : at[j + 1]].T
            for b in range(0, n, 65536):
                sl = slice(b, min(b + 65536, n))
                out[sl] += T_j[label[sl]]
        dt = np.uint16 if int(at[-1]) < 65535 else np.int32
        groups = np.empty((n, q), dtype=dt)
        for j, label in enumerate(labels):
            np.add(label, at[j], out=groups[:, j], dtype=dt, casting="unsafe")
        return out, groups
