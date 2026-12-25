"""
Exact null of a tiled power spectrum of independent, unequal-variance marks on arbitrarily placed cells.

At one frequency k the tiles give complex numbers F_t = sum_i f_i a_ti(k). With independent zero-mean marks f_i of variance v_i
    E[F_t conj(F_s)] = sum_i v_i a_ti conj(a_si)      (one transform of products of spreading weights at the index difference)
    E[F_t F_s]       = sum_i v_i a_ti a_si            (the same at the index sum)
The usual exponential law of a periodogram assumes that the second line is zero and that all tiles are alike. Where cells are
packed unevenly the packing itself has structure at 2k, so it is not zero, and the power is heavier-tailed than exponential.
Here sum_t |F_t|^2 is treated as what it is, a weighted sum of chi-square variables whose weights are the eigenvalues of the
2T x 2T real covariance, given by three values with the same first six moments (exact for one tile), with a saddlepoint tail. No simulated
marks and no fitted constant are involved; the result depends on positions and variances only. A gene in few cells can by chance have most of
them in a few tiles: every gene is judged given how large its marks are where. Marks that were centred before the transform have slightly
less power at the lowest frequencies than assumed here, so the p-values err on the safe side there.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.fft import rfftn
from scipy.special import log_ndtr

from .solver import share_out, torch


def log_tail_weighted_chi2(q: np.ndarray, lam: np.ndarray, nu: np.ndarray | None = None) -> np.ndarray:
    """log P(sum_j lam_j chi2_{nu_j} > q) by the Lugannani-Rice saddlepoint formula; q (m,), lam (m, J) >= 0, nu (m, J) or all ones."""
    q = np.asarray(q, dtype=np.float64)
    lam = np.maximum(np.asarray(lam, dtype=np.float64), 0.0)
    nu = np.ones_like(lam) if nu is None else np.asarray(nu, dtype=np.float64)
    top = np.maximum(lam.max(axis=1), 1e-300)
    r, x = lam / top[:, None], q / top
    mean = np.sum(nu * r, axis=1)
    up = x > mean
    lo, hi = np.where(up, 0.0, -1e6), np.where(up, 1.0 - 1e-15, 0.0)
    s = np.where(up, np.clip(1.0 - 1.0 / np.maximum(x - mean + 1.0, 1.0), 0.0, 1.0 - 1e-12), -0.5)
    for _ in range(80):  # safeguarded Newton for the root of sum nu r / (1 - s r) = x
        d = r / (1.0 - s[:, None] * r)
        g, h = np.sum(nu * d, axis=1) - x, np.sum(nu * d * d, axis=1)
        lo, hi = np.where(g < 0, s, lo), np.where(g >= 0, s, hi)
        n = s - g / np.maximum(h, 1e-300)
        t = np.where((n > lo) & (n < hi), n, 0.5 * (lo + hi))
        done = np.all(np.abs(t - s) <= 1e-12 * np.maximum(1.0 - s, 1e-12))
        s = t
        if done:
            break
    d = 1.0 - s[:, None] * r
    cgf, z = -0.5 * np.sum(nu * np.log(d), axis=1), 0.5 * s
    w = np.sign(z) * np.sqrt(np.maximum(2.0 * (z * x - cgf), 0.0))
    v = z * np.sqrt(2.0 * np.sum(nu * (r / d) ** 2, axis=1))
    near = np.abs(w) < 1e-4
    w1, v1 = np.where(near, 1.0, w), np.where(near, 1.0, v)
    return np.where(near, np.log(0.5), log_ndtr(-(w1 + np.log(np.maximum(v1 / w1, 1e-300)) / w1)))


def _gauss_rule(m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    3 nodes and weights that reproduce the spectral moments m (M, 6) = sum lam^0 .. sum lam^5 (Jacobi matrix of the measure). No eigenvalue occurs less
    than once: where the third node would weigh less, it is rounding error, and two nodes reproduce the first four moments.
    """
    sc = m[:, 1] / m[:, 0]
    mu = m / (m[:, :1] * sc[:, None] ** np.arange(6)[None, :])
    a0 = mu[:, 1]
    b1 = np.maximum(mu[:, 2] - a0**2, 0.0)
    ok1 = b1 > 1e-4 * mu[:, 2]  # below this the nodes differ by less than single precision can tell
    e = np.where(ok1, b1, 1.0)
    a1 = (mu[:, 3] - 2 * a0 * mu[:, 2] + a0**3) / e
    c1, c0 = -(a0 + a1), a0 * a1 - b1  # second orthogonal polynomial x^2 + c1 x + c0
    p22 = mu[:, 4] + 2 * c1 * mu[:, 3] + (c1**2 + 2 * c0) * mu[:, 2] + 2 * c1 * c0 * mu[:, 1] + c0**2
    third = ok1 & (p22 > 1e-5 * mu[:, 4])
    a2 = (mu[:, 5] + 2 * c1 * mu[:, 4] + (c1**2 + 2 * c0) * mu[:, 3] + 2 * c1 * c0 * mu[:, 2] + c0**2 * mu[:, 1]) / np.where(third, p22, 1.0)
    J = np.zeros((len(m), 3, 3))
    J[:, 0, 0], J[:, 1, 1] = a0, np.where(ok1, a1, a0)
    J[:, 0, 1] = J[:, 1, 0] = np.where(ok1, np.sqrt(b1), 0.0)

    def nodes(third: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        J[:, 2, 2] = np.where(third, a2, a0)
        J[:, 1, 2] = J[:, 2, 1] = np.where(third, np.sqrt(np.maximum(p22, 0.0) / e), 0.0)
        ev, V = np.linalg.eigh(J)
        return np.maximum(ev, 0.0) * sc[:, None], V[:, 0, :] ** 2 * m[:, :1]

    x, w = nodes(third)
    few = third & (w.min(axis=1) < 0.5)
    return nodes(third & ~few) if few.any() else (x, w)


def _paths(x: np.ndarray, y: np.ndarray, u: np.ndarray, T: int) -> tuple[np.ndarray, np.ndarray]:
    """All index pairs (e, f) with y[e] == u[f]; u must be sorted."""
    ptr = np.searchsorted(u, np.arange(T + 1))
    n = np.diff(ptr)[y]
    e = np.repeat(np.arange(len(y)), n)
    return e, ptr[y][e] + np.arange(len(e)) - np.repeat(np.cumsum(n) - n, n)


def _block_moments(T: int, a: np.ndarray, b: np.ndarray, G: np.ndarray, C: np.ndarray, gpu: bool) -> np.ndarray:
    """
    sum lam^0 .. sum lam^5 of the 2T x 2T real covariance at every frequency, from the blocks of overlapping tiles only.
    G = E[F F^H] and C = E[F F^T], (pairs, M), pairs a <= b. With S = [[G, C], [conj C, conj G]] the real covariance has the
    eigenvalues of S / 2, and S^2 = [[A, B], [conj B, conj A]] with A = G G + C conj(C), B = G C + C conj(G).
    """
    off = a != b
    x, y = np.concatenate([a, b[off]]), np.concatenate([b, a[off]])
    o = np.argsort(x * T + y)
    x, y, key1 = x[o], y[o], (x * T + y)[o]
    G, C = np.concatenate([G, np.conj(G[off])])[o], np.concatenate([C, C[off]])[o]
    e, f = _paths(x, y, x, T)
    key2, dest = np.unique(x[e] * T + y[f], return_inverse=True)
    dest = dest.ravel()
    p, q = key2 // T, key2 % T  # non-zero blocks of S^2
    r, s = _paths(x, y, p, T)  # w = x[r] -> y[r] = p[s] -> z = q[s]
    k = x[r] * T + q[s]
    pos = np.minimum(np.searchsorted(key2, k), len(key2) - 1)
    ok = key2[pos] == k
    r, s, t = r[ok], s[ok], pos[ok]
    in2 = np.searchsorted(key2, key1)
    diag = x == y
    if gpu:
        up = lambda v: torch.from_numpy(v).cuda()  # noqa: E731
        G, C, e, f, dest, r, s, t, in2, diag = (up(v) for v in (G, C, e, f, dest, r, s, t, in2, diag))
    else:
        by = np.argsort(dest, kind="stable")
        e, f, start = e[by], f[by], np.searchsorted(dest[by], np.arange(len(key2)))
    M = G.shape[1]
    step = max(1, int((3.0e7 if gpu else 2.0e6) // max(len(r), len(e))))

    def block(m0: int) -> np.ndarray:
        g, c = G[:, m0 : m0 + step], C[:, m0 : m0 + step]
        if gpu:
            A = torch.zeros((len(key2), g.shape[1]), dtype=g.dtype, device="cuda").index_add_(0, dest, g[e] * g[f] + c[e] * c[f].conj())
            B = torch.zeros_like(A).index_add_(0, dest, g[e] * c[f] + c[e] * g[f].conj())
        else:
            A = np.add.reduceat(g[e] * g[f] + c[e] * c[f].conj(), start, axis=0)
            B = np.add.reduceat(g[e] * c[f] + c[e] * g[f].conj(), start, axis=0)
        s1 = g[diag].real.sum(0)
        s2 = ((g * g.conj()).real.sum(0) + (c * c.conj()).real.sum(0)) / 2.0
        s3 = ((A[in2] * g.conj()).real.sum(0) + (B[in2] * c.conj()).real.sum(0)) / 4.0
        s4 = ((A * A.conj()).real.sum(0) + (B * B.conj()).real.sum(0)) / 8.0
        As, Bs, At, Bt = A[s], B[s], A[t], B[t]
        s5 = (((As * At.conj() + Bs * Bt.conj()) * g[r]).real.sum(0) + ((As * Bt + Bs * At) * c[r].conj()).real.sum(0)) / 16.0
        m = [s1, s2, s3, s4, s5]
        return np.stack([np.full(g.shape[1], 2.0 * T)] + [np.asarray(v.cpu() if gpu else v, dtype=np.float64) for v in m], axis=1)

    return np.concatenate([block(m0) for m0 in range(0, M, step)] if gpu else share_out(block, list(range(0, M, step))))


class TileNull:
    """Spectrum (nodes lam, multiplicities nu) of the exact covariance of the tiled Fourier coefficients at every tested frequency."""

    def __init__(self, grid, tested: np.ndarray, profiles: list[np.ndarray], device: str = "cpu"):
        """grid: NyquistGrid; tested: mask of tested frequencies on its half-spectrum; profiles: variance of the marks per cell, up to scale."""
        n, shape, size = grid.coords.shape[0], tuple(grid.shape), int(np.prod(grid.shape))
        tiles = grid._welch_tiles if grid.use_welch else [(np.arange(n, dtype=np.int64), grid._corner_idx, grid._corner_w)]
        self.T, self.M = len(tiles), int(np.sum(tested)) if tiles else 0
        if self.M == 0:
            return
        self._gpu = bool(device == "cuda" and torch is not None and torch.cuda.is_available())
        dims = np.array(shape, dtype=np.int64)
        stride = np.cumprod((1,) + shape[:0:-1])[::-1].astype(np.int64)
        flat = np.flatnonzero(np.ravel(tested))
        turn = 2.0 * np.pi * np.stack(np.unravel_index(flat, shape[:-1] + (shape[-1] // 2 + 1,))) / dims[:, None]  # radians per grid step
        phase = lambda d: np.exp(-1j * (np.asarray(d, dtype=np.float64) @ turn))  # noqa: E731
        place = lambda ix: np.stack(np.unravel_index(np.asarray(ix), shape), axis=1)  # noqa: E731

        # one row per (cell, tile): grid position and corner weights of the cell in that tile, sorted by cell, then tile
        cell = np.concatenate([np.asarray(t[0], dtype=np.int64) for t in tiles])
        tile = np.repeat(np.arange(self.T), [len(t[0]) for t in tiles])
        o = np.lexsort((tile, cell))
        cell, tile = cell[o], tile[o]
        base = np.concatenate([place(t[1][0]) for t in tiles])[o]
        w = np.concatenate([np.stack(t[2], axis=1) for t in tiles])[o].astype(np.float64)
        corner = np.concatenate([place(q[:1]) for q in tiles[0][1]]) - place(tiles[0][1][0][:1])
        J = len(corner)
        two = np.array([(i, j) for i in range(J) for j in range(J)])
        apart = phase(corner[two[:, 0]] - corner[two[:, 1]])
        sums, which = np.unique(corner[two[:, 0]] + corner[two[:, 1]], axis=0, return_inverse=True)

        # one entry per (cell, pair of its tiles), sorted by pair
        last = np.r_[np.flatnonzero(cell[1:] != cell[:-1]), len(cell) - 1]
        last = np.repeat(last, np.diff(np.r_[-1, last]))
        r1 = [np.flatnonzero(np.arange(len(cell)) + d <= last) for d in range(int(np.max(np.bincount(cell))))]
        r2 = np.concatenate([r + d for d, r in enumerate(r1)])
        r1 = np.concatenate(r1)
        key, pair = np.unique(tile[r1] * self.T + tile[r2], return_inverse=True)
        self.a, self.b, h = key // self.T, key % self.T, w.sum(axis=1)                    # pairs of tiles that share cells
        self.products = sp.csr_matrix((h[r1] * h[r2], (pair.ravel(), cell[r1])), shape=(len(key), n))          # of the weights of a cell in both
        o = np.argsort(pair.ravel(), kind="stable")
        r1, r2, pair = r1[o], r2[o], pair.ravel()[o]
        begin = np.r_[np.flatnonzero(np.r_[True, pair[1:] != pair[:-1]]), len(pair)]
        move, code = np.unique(base[r1[begin[:-1]]] - base[r2[begin[:-1]]], axis=0, return_inverse=True)
        move = phase(move)

        # E[F_a conj F_b]: positions differ by a constant, closed form. E[F_a F_b]: transform at the sum of the two positions.
        lib = torch if self._gpu else np
        put = (lambda v: torch.from_numpy(np.ascontiguousarray(v)).cuda()) if self._gpu else np.asarray  # noqa: E731
        get = (lambda v: v.cpu().numpy()) if self._gpu else np.asarray  # noqa: E731
        fft = (lambda v, ax: torch.fft.rfftn(v, dim=ax)) if self._gpu else (lambda v, ax: rfftn(v, axes=ax))  # noqa: E731
        a, b, pair_d, base, w, apart, stride, dims, flat_d = (put(v) for v in (r1, r2, pair, base, w, apart, stride.copy(), dims, flat))
        corners, sum_d, use = [put(two[:, i].copy()) for i in range(2)], put(sums), [put(np.flatnonzero(which.ravel() == s)) for s in range(len(sums))]
        step = max(1, (4_000_000 if self._gpu else 1_000_000) // size)
        self.lam, self.nu, self.expected = [], [], []
        for v in profiles:
            v = np.asarray(v, dtype=np.float64) / max(float(np.mean(v)), 1e-300)
            self.expected.append(self.products @ v)
            v = put(v[cell])
            G, C = np.empty((len(key), self.M), np.complex64), np.empty((len(key), self.M), np.complex64)

            def block(p0: int, G=G, C=C, v=v) -> None:
                p1 = min(len(key), p0 + step)
                sl = slice(int(begin[p0]), int(begin[p1]))
                i, j, p = a[sl], b[sl], pair_d[sl] - p0
                ww = w[i][:, corners[0]] * w[j][:, corners[1]] * v[i][:, None]
                W = lib.stack([lib.bincount(p, weights=ww[:, c], minlength=p1 - p0) for c in range(J * J)]).T
                G[p0:p1] = get((W + 0j) @ apart) * move[code.ravel()[p0:p1]]
                at = base[i] + base[j]
                grids = sum(
                    lib.bincount((((at + sum_d[s]) % dims) * stride).sum(-1) + p * size, weights=ww[:, use[s]].sum(-1), minlength=(p1 - p0) * size)
                    for s in range(len(sums))
                )
                C[p0:p1] = get(fft(grids.reshape((p1 - p0,) + shape), tuple(range(1, len(shape) + 1))).reshape(p1 - p0, -1)[:, flat_d])

            [block(p0) for p0 in range(0, len(key), step)] if self._gpu else share_out(block, list(range(0, len(key), step)))
            x, m = _gauss_rule(_block_moments(self.T, self.a, self.b, G, C, self._gpu))
            self.lam.append(x[:, ::-1])
            self.nu.append(m[:, ::-1])
        self.lam, self.nu, self.expected = np.stack(self.lam), np.stack(self.nu), np.stack(self.expected)  # (profiles, M, nodes) and (profiles, pairs)

    def min_pvalues(self, power: np.ndarray, share: np.ndarray, own: np.ndarray, n_top: int = 24) -> np.ndarray:
        """
        Smallest p-value over the M tested frequencies, corrected for having looked at all of them.
        power (genes, M): mean power of the tiles. share (genes, profiles): how a gene's variance divides over the profiles. Adding sorted spectra
        bounds the spectrum of the sum from above, so mixing profiles can only be conservative. own (genes, pairs of tiles): the products of weights
        times the squares of the marks of this very gene, summed over the cells (self.products @ squares). They are the covariance of the tiles for
        marks of these sizes, but for phases, which cancel in its spectral moments: these change by the same factors at every frequency.
        The tail is evaluated at the n_top frequencies that lead under each of two cheap orderings.
        """
        if self.M == 0:
            return np.ones(power.shape[0])
        step = max(1, int(4_000_000 // self.M))
        return np.concatenate([self._min_pvalues(power[i : i + step], share[i : i + step], own[i : i + step], n_top) for i in range(0, power.shape[0], step)])

    def _min_pvalues(self, power: np.ndarray, share: np.ndarray, own: np.ndarray, n_top: int) -> np.ndarray:
        G, expected, diagonal = power.shape[0], share @ self.expected, self.a == self.b
        unit = np.maximum(own[:, diagonal].sum(axis=1) / np.maximum(expected[:, diagonal].sum(axis=1), 1e-300), 1e-300)[:, None]
        moments = lambda S: _block_moments(self.T, self.a, self.b, S.T.astype(np.complex128), np.zeros(S.T.shape, np.complex128), self._gpu)  # noqa: E731
        Q, change = power * self.T / unit, moments(own / unit) / moments(expected)
        nl = self.nu * self.lam
        mean, half_var, top = share @ nl.sum(axis=2), share @ (nl * self.lam).sum(axis=2), share @ self.lam[:, :, 0]
        z = np.maximum(Q / np.maximum(mean, 1e-300), 1e-300)
        s1 = mean**2 / np.maximum(2.0 * half_var, 1e-300) * (z - 1.0 - np.log(z)) * (z > 1.0)
        s2 = (Q - mean) / np.maximum(top, 1e-300)
        nt = min(n_top, self.M)
        c = np.concatenate([np.argpartition(-s, nt - 1, axis=1)[:, :nt] for s in (s1, s2)], axis=1)
        g, m = np.repeat(np.arange(G), c.shape[1]), c.ravel()
        lam, nu = np.einsum("nl,lnj->nj", share[g], self.lam[:, m]), np.einsum("nl,lnj->nj", share[g], self.nu[:, m])
        lam, nu = _gauss_rule(np.einsum("nj,njk->nk", nu, lam[:, :, None] ** np.arange(6)) * change[g])
        lp = log_tail_weighted_chi2(Q[g, m], lam, nu).reshape(G, -1).min(axis=1)
        sidak = -np.expm1(self.M * np.log1p(-np.minimum(np.exp(lp), 1.0 - 1e-15)))
        return np.where(lp + np.log(self.M) < -12.0, np.exp(np.maximum(lp + np.log(self.M), -690.0)), sidak)
