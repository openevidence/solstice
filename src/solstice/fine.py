"""
Thin layers, small niches and sharp borders, judged on unsmoothed cells.

Domains are cut on a smooth field, which blurs whatever is only a few cells wide. This step goes back to the unsmoothed cells and asks:

1. Is there a small structure with a profile of its own? It is grown from the places where a cell and its contacts deviate together.
   It is added as one more domain, or replaces the least supported one if it is worth more.
2. Does a patch at a border belong to the other side?

Everything is weighed as evidence in nats. Shallow cells are noisier: depth_law() measures how signal and noise of a cell follow its depth, and
depth_scales() gives all cells noise of the same size. After whitening with the covariance of the noise a cell with the profile of domain k is
X_i ~ N(s_i m_k, I). The cells of a domain need not be alike: a stroma is a mixture of cells that elsewhere form domains of their own. So a cell of
domain k has the profile of domain j with chance P_kj, learned from the cells inside k (all contacts in k). A cell surrounded by its own domain gains
NEIGHBOURS nats (one per contact in the plane). A member of a new structure is compared with the profile of the OTHER members, and no cell counts for
more than the strangest cell would in the farthest domain, so one or two odd cells are no evidence. What chance produces is measured on the same
tissue: for structures while the cells of each domain trade places, for borders with cells from the inside of each domain, whose domain is not in doubt.

The programs in which domains differ do not contain what only a small structure expresses. local_programs() adds the directions in
which neighbours still agree after the domain means are taken out, if they agree more than when cells trade places.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2

NEIGHBOURS = 6.0
SHUFFLES = 8
WITNESSES = 5_000


def _next_max(seen: list[float]) -> float:
    """Level that one more draw of the same maximum exceeds with chance 1 % (Gumbel law; mean and spread estimated from 4 or 8 draws)."""
    return float(np.mean(seen) + {4: 7.41, 8: 4.67}[len(seen)] * np.std(seen, ddof=1))


def depth_law(Z: np.ndarray, depth: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """
    How signal and noise of a cell depend on its depth: signal ~ depth^g, variance of the noise ~ depth^b (maximum likelihood, domains z given).
    Returns b, g and the reference: mean logarithm of the depth.
    """
    pick = slice(None, None, max(1, len(z) // 50_000))
    ref = float(np.mean(np.log(np.maximum(depth, 1.0))))
    Z, z, ld = Z[pick], np.unique(z[pick], return_inverse=True)[1].ravel(), np.log(np.maximum(depth[pick], 1.0)) - ref
    n = len(z)
    H = sp.csr_matrix((np.ones(n), (z, np.arange(n))), shape=(int(z.max()) + 1, n))
    floor = 1e-6 * float(np.mean(Z * Z)) * np.eye(Z.shape[1])

    def cost(p):
        b, g = p
        U, a = Z * np.exp(-0.5 * b * ld)[:, None], np.exp((g - 0.5 * b) * ld)
        E = U - a[:, None] * (np.asarray(H @ (a[:, None] * U)) / np.asarray(H @ (a * a)).ravel()[:, None])[z]
        return 0.5 * n * np.linalg.slogdet(E.T @ E / n + floor)[1] + 0.5 * Z.shape[1] * b * float(ld.sum()) + 0.5 * (b * b + g * g)

    b, g = minimize(cost, (0.0, 0.0), method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-3, initial_simplex=[[0.0, 0.0], [-0.5, 0.0], [0.0, 0.5]])).x
    return float(b), float(g), ref


def depth_scales(law: tuple[float, float, float] | None, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Factor that gives every cell noise of the same size, and the signal it then carries."""
    if law is None:
        return np.ones(len(depth)), np.ones(len(depth))
    b, g, ref = law
    ld = np.log(np.maximum(depth, 1.0)) - ref
    return np.exp(-0.5 * b * ld), np.exp((g - 0.5 * b) * ld)


def contrasts(Z: np.ndarray, s: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Directions in which the domains z differ, given the noise inside them (columns, orthonormal): all that tells one domain from another."""
    K = int(z.max()) + 1
    c = _Cells(Z, s, z, K)
    U, d, _ = np.linalg.svd(c.T @ (c.m - c.m.mean(axis=0)).T, full_matrices=False)
    return U[:, d > 1e-6 * max(float(d[0]), 1e-300)][:, : max(K - 1, 1)]


def _trade_places(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permutation of the cells inside every group of z."""
    o = np.argsort(z, kind="stable")
    p = np.empty(len(z), dtype=np.int64)
    for g in np.split(o, np.flatnonzero(np.diff(z[o])) + 1):
        p[g] = rng.permutation(g)
    return p


def _as_inside(z: np.ndarray, inside: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For every place a cell from the inside of the same group of z; a group that is nowhere more than a border trades places."""
    o = np.argsort(z, kind="stable")
    p = np.empty(len(z), dtype=np.int64)
    for g in np.split(o, np.flatnonzero(np.diff(z[o])) + 1):
        h = g[inside[g]] if inside[g].any() else g
        p[g] = np.concatenate([rng.permutation(h) for _ in range(-(-len(g) // len(h)))])[: len(g)]
    return p


def _top_eigen(apply, Q: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Largest eigenvalues and vectors of a symmetric operator from the block Krylov space of Q."""
    Q = np.linalg.qr(Q)[0]
    basis, images = [], []
    for _ in range(steps):
        Y = apply(Q)
        basis.append(Q)
        images.append(Y)
        room = Y.shape[0] - sum(b.shape[1] for b in basis)
        if room <= 0:
            break
        for _ in range(2):
            for b in basis:
                Y = Y - b @ (b.T @ Y)
        Q, r = np.linalg.qr(Y)
        d = np.abs(np.diag(r))
        Q = Q[:, d > 1e-10 * max(float(d.max(initial=0.0)), 1e-300)][:, :room]
        if Q.shape[1] == 0:
            break
    B, AB = np.hstack(basis), np.hstack(images)
    T = B.T @ AB
    e, U = np.linalg.eigh(0.5 * (T + T.T))
    return e[::-1], B @ U[:, ::-1]


def local_programs(mm, rmm, n_genes: int, G0: sp.csr_matrix, s: np.ndarray, z: np.ndarray, strata: np.ndarray, order: np.ndarray,
                   width: int = 8, steps: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    What the domains z leave unexplained: gene directions V in which neighbouring cells still agree after the mean of every domain (in every
    section) is taken out (columns of length one), and the scores A of the cells that make them, V = rmm(A).

    mm, rmm: products of the cells x genes matrix and its transpose with a block of columns; G0: neighbour weights.
    Chance: the same operator with the cells of every domain trading places. Without agreement its spectrum is symmetric about 0, so the
    smallest eigenvalue of a shuffle is a second draw of the largest one.
    """
    n = len(z)
    group = np.unique(np.stack([strata, z]), axis=1, return_inverse=True)[1].ravel()
    H = sp.csr_matrix((np.ones(n), (np.arange(n), group)), shape=(n, int(group.max()) + 1))
    w = np.maximum(np.asarray(H.T @ (s * s)).ravel(), 1e-12)
    centre = lambda Y: Y - s[:, None] * (H @ (np.asarray(H.T @ (s[:, None] * Y)) / w[:, None]))  # noqa: E731
    S = (0.5 * (G0 + G0.T)).tocsr()
    if n_genes <= 256:
        all_genes = centre(mm(np.eye(n_genes)))
    else:
        waves = np.empty((n, width))
        waves[order] = np.cos(np.pi * (np.arange(n)[:, None] + 0.5) / n * np.arange(1, width + 1))

    def spectrum(p=None):                      # p[i]: the cell that stands at place i
        if n_genes <= 256:
            Y = all_genes if p is None else all_genes[p]
            C = Y.T @ (S @ Y) / n
            e, V = np.linalg.eigh(0.5 * (C + C.T))
            return e[::-1], V[:, ::-1]
        back = None if p is None else np.argsort(p)
        near = (lambda Y: S @ Y) if p is None else (lambda Y: (S @ Y[p])[back])
        return _top_eigen(lambda Q: rmm(centre(near(centre(mm(Q))))) / n, rmm(centre(near(waves))), steps)

    e, V = spectrum()
    rng, chance = np.random.default_rng([2, 717]), []
    for _ in range(2):
        p = np.empty(n, dtype=np.int64)
        p[order] = order[_trade_places(group[order], rng)]
        e0 = spectrum(p)[0]
        chance += [float(e0[0]), -float(e0[-1])]
    V = V[:, e > _next_max(chance)]
    if V.shape[1] == 0:
        return V, np.zeros((n, 0))
    A = centre(S @ centre(mm(V)))
    V = rmm(A)
    size = np.linalg.norm(V, axis=0)
    return V / size, A / size


class _Contacts:
    """Symmetric neighbour weights (about 1 per cell in total) and what follows from them."""

    def __init__(self, W: sp.csr_matrix):
        self.n = W.shape[0]
        self.W = (0.5 * (W + W.T)).tocsr()
        self.B = (sp.eye(self.n, format="csr") + (self.W > 0).astype(np.float64)).tocsr()
        self.total = np.asarray(self.W.sum(axis=1)).ravel()

    def inside(self, z: np.ndarray) -> np.ndarray:
        """Cells whose contacts are all of their own domain."""
        r, j, _ = self.rows(np.arange(self.n))
        return np.bincount(r, z[r] != z[j], self.n) == 0

    def rows(self, ix: np.ndarray):
        """Row number within ix, column and weight of all contacts of the cells ix."""
        a, b = self.W.indptr[ix], self.W.indptr[ix + 1]
        m = b - a
        at = np.repeat(a - np.concatenate([[0], np.cumsum(m)[:-1]]), m) + np.arange(int(m.sum()))
        return np.repeat(np.arange(len(ix)), m), self.W.indices[at], self.W.data[at]

    def around(self, ix: np.ndarray) -> np.ndarray:
        return np.unique(np.concatenate([ix, self.rows(ix)[1]]))

    def pieces(self, ix: np.ndarray, kind: np.ndarray) -> tuple[np.ndarray, int]:
        """Connected pieces of the cells ix; cells of different kind are not connected."""
        at = np.full(self.n, -1, dtype=np.int64)
        at[ix] = np.arange(len(ix))
        r, c, _ = self.rows(ix)
        ok = at[c] >= 0
        r, c = r[ok], at[c[ok]]
        ok = kind[r] == kind[c]
        n, lab = connected_components(sp.csr_matrix((np.ones(int(ok.sum())), (r[ok], c[ok])), shape=(len(ix), len(ix))), directed=False)
        return lab, n

    def gains(self, e: np.ndarray, z: np.ndarray, ix: np.ndarray, to: np.ndarray, piece: np.ndarray, n: int) -> np.ndarray:
        """Evidence e of the cells ix for moving to the domains `to`, minus the agreement with neighbours that costs, per piece."""
        z2 = z.copy()
        z2[ix] = to
        r, c, w = self.rows(ix)
        lost = w * ((z[ix[r]] == z[c]).astype(np.float64) - (to[r] == z2[c]))
        moved = np.zeros(self.n, dtype=bool)
        moved[ix] = True
        lost = np.where(moved[c], 0.5 * lost, lost)
        return np.bincount(piece, e, n) - NEIGHBOURS * np.bincount(piece[r], lost, n)


def _whitener(S: np.ndarray) -> np.ndarray:
    d, V = np.linalg.eigh(0.95 * S + 0.05 * np.trace(S) / len(S) * np.eye(len(S)))
    return (V / np.sqrt(np.maximum(d, 1e-300))) @ V.T


def _half_squares(X: np.ndarray, s: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Half the squared distance of every cell from every profile."""
    return 0.5 * np.maximum(np.einsum("ij,ij->i", X, X)[:, None] - 2.0 * s[:, None] * (X @ m.T) + (s**2)[:, None] * np.einsum("ij,ij->i", m, m)[None], 0.0)


def _mixtures(Z: np.ndarray, s: np.ndarray, z: np.ndarray, m: np.ndarray, t: _Contacts | None) -> tuple[np.ndarray, np.ndarray]:
    """
    Of which profiles the cells of every domain are made: whitening matrix T of the noise and P[k, j], the chance that a cell of domain k has the profile
    of domain j (maximum likelihood; to begin with every domain counts as one cell of its own profile). Only scattered cells make a mixture: if it costs
    less to cut the cells of one kind out of the domain than to have them in it, they are a piece of something else. Of a large domain WITNESSES cells
    are looked at.
    """
    K, size = len(m), np.bincount(z, minlength=len(m))
    place = np.empty(len(z), dtype=np.int64)
    place[np.argsort(z, kind="stable")] = np.concatenate([np.arange(q) for q in size])
    pick = np.flatnonzero(place % np.maximum(-(-size // WITNESSES), 1)[z] == 0)
    everyone, everywhere, inside = Z, s, np.zeros(len(pick)) if t is None else t.inside(z)[pick].astype(np.float64)
    Z, s, z = Z[pick], s[pick], z[pick]
    many = size / np.maximum(np.bincount(z, minlength=K), 1)
    H = sp.csr_matrix((inside, (z, np.arange(len(z)))), shape=(K, len(z)))
    seen, w = np.bincount(z, inside, K), many[z]
    E = Z - s[:, None] * m[z]
    T, P = _whitener((w[:, None] * E).T @ E / w.sum()), 0.5 * np.eye(K) + 0.5 / K
    ZZ = (w[:, None] * Z).T @ Z

    def kinds(Z, s, z):
        D = _half_squares(Z @ T, s, m @ T)
        r = P[z] * np.exp(D.min(axis=1, keepdims=True) - D)
        return r / np.maximum(r.sum(axis=1, keepdims=True), 1e-300)

    for scattered in (False, True):
        for _ in range(50):
            r = kinds(Z, s, z)
            new = (np.asarray(H @ r) + np.eye(K)) / (seen + 1.0)[:, None]
            rs = (w * s)[:, None] * r
            G = rs.T @ Z
            S = (ZZ - G.T @ m - m.T @ G + (m * (rs.T @ s)[:, None]).T @ m) / w.sum()
            T, change, P = _whitener(0.5 * (S + S.T)), float(np.abs(new - P).max()), new
            if change < 1e-3:
                break
        if scattered or not inside.any():
            break
        r = kinds(Z, s, z)
        i, j, weight = t.rows(pick[inside > 0.0])
        near, at = np.unique(j, return_inverse=True)
        there = kinds(everyone[near], everywhere[near], z[inside > 0.0][i[np.unique(at, return_index=True)[1]]])
        here, own = r[inside > 0.0], z[inside > 0.0]
        apart = np.stack([np.bincount(own[i], weight * here[i, q] * (1.0 - there[at, q]), K) for q in range(K)], axis=1)
        share = np.clip(np.asarray(H @ r) / np.maximum(seen, 1.0)[:, None], 1e-300, 1.0 - 1e-15)
        together = -seen[:, None] * (share * np.log(share) + (1.0 - share) * np.log1p(-share))
        piece = (NEIGHBOURS * apart < together) & ~np.eye(K, dtype=bool)
        if not piece.any():
            break
        P = np.where(piece, 0.0, P)
        P /= P.sum(axis=1, keepdims=True)
    return T, P


class _Cells:
    """Whitened cells, domain profiles m, and the chance P[k, j] that a cell of domain k has the profile of domain j."""

    def __init__(self, Z, s, z, K, t=None, T=None, m=None, P=None):
        if T is None:
            n = len(z)
            H = sp.csr_matrix((np.ones(n), (z, np.arange(n))), shape=(K, n))
            m = np.asarray(H @ (s[:, None] * Z)) / np.maximum(np.asarray(H @ (s * s)).ravel(), 1e-9)[:, None]
            T, P = _mixtures(Z, s, z, m, t)
            m = m @ T
        self.T, self.m, self.P, self.X, self.s, self.z = T, m, P, Z @ T, s, z
        # A cell can also be an odd one that belongs nowhere: no cost counts for more than the strangest of so many cells would have in the
        # farthest of the other domains.
        apart = np.sqrt(max(float(np.max(np.einsum("ij,ij->i", m - a, m - a))) for a in m))
        self.most = 0.5 * (s * apart + np.sqrt(chi2.isf(1.0 / max(len(z), 2), m.shape[1]))) ** 2
        D = _half_squares(self.X, s, m)
        r = P[z] * np.exp(D.min(axis=1, keepdims=True) - D)
        total = np.maximum(r.sum(axis=1), 1e-300)
        self.own = self._count_for(D.min(axis=1) - np.log(total))              # cost of every cell where it is
        rho = self.X - s[:, None] * ((r / total[:, None]) @ m)                  # and how it deviates from what it is most likely to be there
        far = 0.5 * np.einsum("ij,ij->i", rho, rho)
        self.odd = self._count_for(far)
        self.rho = rho * np.sqrt(self.odd / np.maximum(far, 1e-300))[:, None]

    def _count_for(self, cost: np.ndarray, ix=slice(None)) -> np.ndarray:
        most = self.most[ix] if cost.ndim == 1 else self.most[ix][:, None]
        return np.logaddexp(0.0, -most) - np.logaddexp(-cost, -most)

    def with_domain(self, Z: np.ndarray, t: _Contacts, cells: np.ndarray) -> "_Cells":
        """The same tissue (Z: its cells before whitening) with these cells as one more domain."""
        z = self.z.copy()
        z[cells] = len(self.m)
        return _Cells(Z, self.s, z, len(self.m) + 1, t)

    def shuffled(self, p: np.ndarray) -> "_Cells":
        o = object.__new__(_Cells)
        o.__dict__.update(self.__dict__)
        o.X, o.s, o.rho, o.own, o.odd, o.most = self.X[p], self.s[p], self.rho[p], self.own[p], self.odd[p], self.most[p]
        return o

    def cost(self, m: np.ndarray, ix=slice(None), more=1.0) -> np.ndarray:
        """Cost of the cells ix with profile m; more: factor for a profile that the cell itself helped to make."""
        d = self.X[ix] - self.s[ix][:, None] * m
        return self._count_for(0.5 * more * np.einsum("ij,ij->i", d, d), ix)

    def costs(self, ix=slice(None), without: int | None = None) -> np.ndarray:
        """Cost of the cells ix in every domain; without: as if there were no cells with the profile of this domain."""
        D, P = _half_squares(self.X[ix], self.s[ix], self.m), self.P
        if without is not None:
            P = np.where(np.arange(len(P)) == without, 0.0, P)
            P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
            D[:, without] = np.inf
        low = D.min(axis=1, keepdims=True)
        return self._count_for(low - np.log(np.maximum(np.exp(low - D) @ P.T, 1e-300)), ix)

    def least_cost(self, ix: np.ndarray) -> np.ndarray:
        """Cost of the cells ix in the domain that fits each best."""
        return self.costs(ix).min(axis=1)

    def cost_apart(self, ix: np.ndarray) -> np.ndarray:
        """Cost of the cells ix as a domain of their own, every one compared with the profile of the others."""
        s = self.s[ix]
        S = float(s @ s)
        return self.cost(s @ self.X[ix] / S, ix, (S / np.maximum(S - s**2, 1e-9 * S)) ** 2)


def _pieces_worth(c: _Cells, t: _Contacts, ix: np.ndarray, cost: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Connected pieces of the cells ix and the gain of each with a new profile, in which its cells cost this much: against where they are, with the contacts
    that this breaks, and no more than against the domain that fits every cell best.
    """
    lab, n = t.pieces(ix, np.zeros(len(ix)))
    return lab, np.minimum(t.gains(c.own[ix] - cost, c.z, ix, np.full(len(ix), -1), lab, n), np.bincount(lab, c.least_cost(ix) - cost, n))


def _seeds(c: _Cells, t: _Contacts) -> np.ndarray:
    """How strongly a cell and its contacts deviate together: products between different cells only."""
    v = t.B @ (c.s[:, None] * c.rho)
    return (np.einsum("ij,ij->i", v, v) - t.B @ (2.0 * c.s**2 * c.odd)) / np.maximum(t.B @ (c.s**2), 1e-12)


def _grow(c: _Cells, t: _Contacts, start: np.ndarray, free: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """
    One more profile, started from a few cells: mean field against the present domains. Returns gain, profile and cells of the best piece. The gain is
    no more than what the profile fits these cells better than the domains do: cells on the wrong side of a border are no structure.
    """
    q = np.zeros(t.n)
    q[start] = 1.0
    ix = start
    with_it = lambda i: c.cost(m, i, (S / np.maximum(S - q[i] * c.s[i] ** 2, 1e-9 * S)) ** 2)  # noqa: E731    every member against the profile of the others
    for _ in range(25):
        w = q[ix] * c.s[ix]
        S = float(w @ c.s[ix])
        if S <= 0.0:
            return -np.inf, np.zeros(c.X.shape[1]), ix[:0]
        m = w @ c.X[ix] / S
        near = t.around(ix[q[ix] > 0.01])
        near = near[free[near]]
        r, j, wt = t.rows(near)
        cost = with_it(near)
        pull = np.bincount(r, wt * (q[j] - (c.z[j] == c.z[near[r]]) * (1.0 - q[j])), len(near))
        new = 1.0 / (1.0 + np.exp(-np.clip(c.own[near] - cost + NEIGHBOURS * pull, -50.0, 50.0)))
        change = float(np.abs(new - q[near]).max(initial=0.0))
        q[ix] = 0.0
        q[near] = new
        ix = near
        if change < 1e-2:
            break
    on = q[ix] > 0.5
    if not on.any():
        return -np.inf, m, ix[:0]
    lab, g = _pieces_worth(c, t, ix[on], cost[on])
    ix, b = ix[on], int(np.argmax(g))
    return float(g[b]), m, ix[lab == b]


class _Candidates:
    """Structures grown from the strongest seeds, best first; a few are kept in hand because the strongest seed is not always the best start."""

    def __init__(self, c: _Cells, t: _Contacts, free: np.ndarray, hand: int = 3):
        self.c, self.t, self.free, self.n = c, t, free, hand
        self.T, self.hand = np.where(free, _seeds(c, t), -np.inf), []

    def best(self) -> tuple[float, np.ndarray, np.ndarray]:
        self.hand = [g for g in self.hand if self.free[g[2]].all()]
        while len(self.hand) < self.n:
            i = int(np.argmax(self.T))
            if not np.isfinite(self.T[i]):
                break
            start = self.t.around(np.array([i]))
            g = _grow(self.c, self.t, start[self.free[start]], self.free)
            self.T[i] = -np.inf
            if len(g[2]):
                self.T[self.t.around(g[2])] = -np.inf
                self.hand.append(g)
        return max(self.hand, key=lambda g: g[0], default=(-np.inf, None, None))

    def drop(self, cells: np.ndarray) -> None:
        near = self.t.around(cells)
        self.free[near] = False
        self.T[near] = -np.inf


def _extent(c: _Cells, t: _Contacts, m: np.ndarray):
    """All cells that belong to a structure of profile m: cells, piece of every cell, gain and size of every piece."""
    e = c.own - c.cost(m)
    ix = np.flatnonzero(e > -NEIGHBOURS)
    e = e[ix]
    q = np.zeros(t.n)
    r, j, wt = t.rows(ix)
    same = c.z[j] == c.z[ix[r]]
    for _ in range(25):
        new = 1.0 / (1.0 + np.exp(-np.clip(e + NEIGHBOURS * np.bincount(r, wt * (q[j] - same * (1.0 - q[j])), len(ix)), -50.0, 50.0)))
        change = float(np.abs(new - q[ix]).max(initial=0.0))
        q[ix] = new
        if change < 1e-2:
            break
    ix = ix[q[ix] > 0.5]
    lab, g = _pieces_worth(c, t, ix, c.cost(m, ix))
    return ix, lab, g, np.bincount(lab, minlength=len(g)).astype(np.float64)


def _witnesses(c: _Cells, t: _Contacts) -> np.ndarray:
    """
    Neighbours share deviations that have nothing to do with their domain, so the cells of a patch are not independent witnesses.
    For every pair of domains: squared sum of the residuals of a cell and its contacts, in the direction from one profile to the other, over
    what independent cells would give; measured inside the domains, where every contact is of the same domain.
    """
    inside, K = np.flatnonzero(t.inside(c.z)), len(c.m)
    if len(inside) <= c.m.shape[1]:
        return np.ones((K, K))
    v = (t.B @ (c.s[:, None] * c.rho))[inside]
    Q = v.T @ v / float((t.B @ (c.s**2))[inside].sum())
    d = c.m[None] - c.m[:, None]
    n = np.einsum("abi,abi->ab", d, d)
    return np.where(n > 0.0, np.einsum("abi,ij,abj->ab", d, Q, d) / np.where(n > 0.0, n, 1.0), 1.0)


def _moves(c: _Cells, t: _Contacts, share: np.ndarray):
    """Patches at borders that would change sides: cells, new domain and piece of every cell, gain and size of every piece."""
    z, D, K = c.z, c.costs(), len(c.m)
    D = (D - D[np.arange(t.n), z][:, None]) / share[z]
    R = np.zeros((t.n, K))
    R[np.arange(t.n), z] = 1.0
    # cells that would stay with a chance of 99 % even if all their neighbours were of the other domain need not be looked at
    may = np.partition(D, 1, axis=1)[:, 1] < NEIGHBOURS * t.total + 5.0          # the smallest is at most 0: its own
    may |= D.min(axis=1) < 0.0
    ix = np.flatnonzero(may)
    for _ in range(20):
        P = -D[ix] + NEIGHBOURS * (t.W[ix] @ R)
        P -= P.max(axis=1, keepdims=True)
        P = np.exp(P)
        P /= P.sum(axis=1, keepdims=True)
        change = np.abs(P - R[ix]).max(axis=1)
        R[ix] = P
        moving = ix[change > 1e-2]
        if len(moving) == 0:
            break
        ix = t.around(moving)
        ix = ix[may[ix]]
    to = R.argmax(axis=1)
    ix = np.flatnonzero(to != z)
    to = to[ix]
    if len(ix) == 0:
        return ix, to, ix, np.zeros(0), np.zeros(0)
    lab, n = t.pieces(ix, to)
    r, j, _ = t.rows(ix)
    touch = np.bincount(lab[r], z[j] == to[r], n) > 0
    g = t.gains(D[ix, z[ix]] - D[ix, to], z, ix, to, lab, n)
    return ix, to, lab, np.where(touch, g, -np.inf), np.bincount(lab, minlength=n).astype(np.float64)


def _just_below(gain: np.ndarray, g: float) -> float:
    """Half way to the next smaller gain, so that rounding cannot change what is accepted."""
    less = gain[(gain < g) & np.isfinite(gain)]
    return 0.5 * (g + float(less.max())) if len(less) and less.max() > 0.0 else 0.5 * g


def _worth(c: _Cells, t: _Contacts, cells: np.ndarray) -> float:
    """Evidence for these cells being a domain of their own."""
    return float(t.gains(c.own[cells] - c.cost_apart(cells), c.z, cells, np.full(len(cells), -1), np.zeros(len(cells), dtype=np.int64), 1)[0])


def _worth_apart(c: _Cells, t: _Contacts, cells: np.ndarray) -> float:
    """The same if these were a known kind of cells, which can also be a part of the domains where they are now: what telling them apart explains."""
    here, all_ = np.bincount(c.z[cells], minlength=len(c.m)), np.bincount(c.z, minlength=len(c.m))
    parts = np.concatenate([here, all_ - here]).astype(np.float64)
    split = float(np.sum(parts * np.log(np.maximum(np.concatenate([all_, all_]), 1) / np.maximum(parts, 1.0))))
    return split + float(t.gains(np.zeros(len(cells)), c.z, cells, np.full(len(cells), -1), np.zeros(len(cells), dtype=np.int64), 1)[0])


def _needs_own(c: _Cells, cells: np.ndarray, level: float) -> bool:
    """Is a profile of their own worth more than the level, when each cell may instead join the domain that fits it best?"""
    return len(cells) > 1 and float((c.least_cost(cells) - c.cost_apart(cells)).sum()) > level


def _best_level(gain: np.ndarray, size: np.ndarray, chance: list[tuple[np.ndarray, np.ndarray]]) -> float:
    """Gain above which accepting the pieces puts the most cells right: cells moved minus twice the cells that chance moves."""
    o = np.argsort(-gain, kind="stable")
    o = o[gain[o] > 0.0]
    if len(o) == 0:
        return np.inf
    g0, n0 = np.concatenate([g for g, _ in chance]), np.concatenate([n for _, n in chance])
    p = np.argsort(-g0, kind="stable")
    by_chance = np.concatenate([[0.0], np.cumsum(n0[p])])[np.searchsorted(-g0[p], -gain[o], side="right")] / len(chance)
    net = np.cumsum(size[o]) - 2.0 * by_chance
    k = int(np.argmax(net))
    return _just_below(gain, float(gain[o[k]])) if net[k] > 0.0 else np.inf


def _cut(real: tuple[np.ndarray, np.ndarray], chance) -> float:
    """_best_level against as many shuffles (chance: iterator over their pieces) as it takes to know the cells that chance moves to 5 %."""
    could = float(real[1][real[0] > 0.0].sum())
    if could == 0.0:
        return np.inf
    seen, moved = [], []
    for g, size in chance:
        seen.append((g, size))
        moved.append(float(size[g > 0.0].sum()))
        if len(seen) > 1 and 2.0 * np.std(moved, ddof=1) / np.sqrt(len(seen)) <= 0.05 * could:
            break
    return _best_level(*real, seen)


def _least_piece(real: tuple[np.ndarray, np.ndarray], chance, level: float) -> float:
    """Gain from which on a piece belongs to a structure: as _cut() has it, and as much as a structure must have at all; the best piece always does."""
    return min(max(_cut(real, chance), _just_below(real[0], level)), _just_below(real[0], float(real[0].max())))


def _dissolve(c: _Cells, t: _Contacts, k: int, small: int | None = None) -> tuple[float, np.ndarray]:
    """
    Delete domain k: its cells go one by one to the best of the others, but to the small structure `small` only where they are connected with it.
    Returns the evidence lost and the labels.
    """
    K, ix = len(c.m), np.flatnonzero(c.z == k)
    D = c.costs(ix, without=k)
    Wk, Dk, z2 = t.W[ix], D.copy(), c.z.copy()
    Dk[:, k] = np.inf
    while True:
        R = np.zeros((t.n, K))
        R[np.arange(t.n), c.z] = 1.0
        R[ix] = 0.0
        for _ in range(30):
            P = -Dk + NEIGHBOURS * (Wk @ R)
            P -= P.max(axis=1, keepdims=True)
            P = np.exp(P)
            P /= P.sum(axis=1, keepdims=True)
            change = float(np.abs(P - R[ix]).max(initial=0.0))
            R[ix] = P
            if change < 1e-2:
                break
        z2[ix] = to = R[ix].argmax(axis=1)
        if small is None:
            break
        there = np.flatnonzero(z2 == small)
        lab, n = t.pieces(there, np.zeros(len(there)))
        apart = there[np.bincount(lab, c.z[there] == small, n)[lab] == 0]
        if len(apart) == 0:
            break
        Dk[np.searchsorted(ix, apart), small] = np.inf
    return -float(t.gains(c.own[ix] - D[np.arange(len(ix)), to], c.z, ix, to, np.zeros(len(ix), dtype=np.int64), 1)[0]), z2


def _least_supported(c: _Cells, t: _Contacts, first: int) -> tuple[float, int]:
    """Which of the first domains is the one whose deletion loses the least evidence, and how much that is."""
    n, z, K = t.n, c.z, len(c.m)
    r, j, w = t.rows(np.arange(n))
    out = np.bincount(z[r], w * (z[r] != z[j]), K)
    D = c.costs()
    D[np.arange(n), z] = np.inf
    bound = np.bincount(z, D.min(axis=1) - c.own, K) - NEIGHBOURS * out        # neighbours can give back no more than this
    best = (np.inf, -1)
    for k in np.argsort(bound[:first], kind="stable"):
        if bound[k] >= best[0]:
            break
        best = min(best, (_dissolve(c, t, int(k))[0], int(k)))
    return best


class FineStep:
    """What was found on one tissue: a list of steps that gives the same domains when applied to it again, or carries them to another one."""

    def __init__(self):
        self.steps: list[tuple] = []
        self.found: list[dict] = []
        self.last = self.first = None

    def fit(self, Z, Z_free, s, W, z, K, strata, order, add: bool) -> tuple[np.ndarray, int]:
        """
        Z: cells x programs, unsmoothed; Z_free: the same as programs see every cell that it had no part in; s: signal per cell; W: neighbour weights;
        z: domains 0..K-1; strata: sample of every cell; order: cell order that does not depend on the order of the input; add: a small structure is
        one domain more unless it leaves nothing of another, otherwise it has to replace one. What there is is decided on Z_free, where it lies on Z, as
        apply() has it.
        Returns the domains and their number.
        """
        self.add = add
        n = len(z)
        if K < 2 or W.nnz == 0:
            return z, K
        Z, Z_free, s, z, strata = Z[order], Z_free[order], s[order], z[order], strata[order]
        t = _Contacts(W[order][:, order])
        c = _Cells(Z, s, z, K, t)
        self.first = c.T, c.m, c.P
        z, K = self._structures(Z, Z_free, s, t, z, K, strata, order)
        z, K = self._borders(Z, s, t, z, K, strata)
        c = _Cells(Z, s, z, K, t)
        self.last = c.T, c.m, c.P
        out = np.empty(n, dtype=np.int64)
        out[order] = z
        return out, K

    def _borders(self, Z, s, t: _Contacts, z, K, strata) -> tuple[np.ndarray, int]:
        rng = np.random.default_rng([3, 718, len(self.steps)])
        for _ in range(10):
            c = _Cells(Z, s, z, K, t)
            share, inside = _witnesses(c, t), t.inside(z)
            cut = _cut(_moves(c, t, share)[3:], (_moves(c.shuffled(_as_inside(strata * K + z, inside, rng)), t, share)[3:] for _ in range(SHUFFLES)))
            if not np.isfinite(cut):
                break
            step = ("border", (c.T, c.m, c.P), share, cut)
            z2 = _apply(step, Z, s, t, z)
            if len(np.unique(z2)) < K:
                break
            self.steps.append(step)
            z = z2
        return z, K

    def _structures(self, Z, Z_free, s, t: _Contacts, z, K, strata, order) -> tuple[np.ndarray, int]:
        rng, free = np.random.default_rng([3, 717]), np.ones(t.n, dtype=bool)
        level = c = None
        most = K if self.add else 64              # more small structures than domains: not a tissue of domains
        for _ in range(64):
            if len(self.steps) >= most:
                break
            if c is None:
                c = _Cells(Z_free, s, z, K, t)
                turns = [_trade_places(strata * K + z, rng) for _ in range(SHUFFLES)]
                cand = _Candidates(c, t, free)
            if level is None:            # what the best structure of a shuffled tissue is worth, and the price of a profile (Schwarz)
                level = _next_max([max(_Candidates(c.shuffled(p), t, free).best()[0], 0.0) for p in turns]) + 0.5 * Z.shape[1] * np.log(t.n)
            gain, m, core = cand.best()
            if not gain > level:
                break
            if not _needs_own(c, core, level):
                cand.drop(core)
                continue
            cells, worth, gone = self._judge(Z_free, s, t, c, m, level, turns)
            cand.drop(np.union1d(core, cells))
            step = None if gone is None else self._place(Z, s, t, z, K, cells, gone, level, turns)
            z2 = z if step is None else _apply(step, Z, s, t, z)
            if len(np.unique(z2)) < K + int(step is not None and gone < 0):          # it was all there is of a domain
                step = None
            if len(cells):
                self.found.append(dict(cells=np.sort(order[cells]), worth=worth, level=level, used=step is not None))
            if step is not None:
                self.steps.append(step)
                z = z2
                K, c = K + int(gone < 0), None
        return z, K

    def _judge(self, Z, s, t: _Contacts, c: _Cells, m, level: float, turns: list) -> tuple[np.ndarray, float, int | None]:
        """All cells of the structure with profile m, what it is worth, and the domain that it replaces (-1: none, it is one more; None: it is not worth it)."""
        ix, lab, g, size = _extent(c, t, m)
        K = len(c.m)
        if not g.max(initial=0.0) > 0.0:
            return ix[:0], 0.0, None
        cells = ix[(g >= _least_piece((g, size), (_extent(c.shuffled(p), t, m)[2:] for p in turns), level))[lab]]
        if not _needs_own(c, cells, level):
            return ix[:0], 0.0, None
        worth, c2 = _worth(c, t, cells), c.with_domain(Z, t, cells)
        gone = _least_supported(c2, t, K)[1]
        lost = _dissolve(c2, t, gone, K)[0]
        if self.add:                         # what is left of a domain that was made of this structure and of others is no domain
            return cells, worth, gone if lost < level else -1
        # K domains have K profiles. If domain `gone` does not need its own, because its cells are of the kinds of other domains, the structure can have
        # this profile without being a domain
        ix = np.flatnonzero(c2.z == gone)
        need = float(np.sum(c2.costs(ix, without=gone)[:, gone] - c2.own[ix]))
        return cells, worth, gone if min(worth, _worth_apart(c, t, cells) + need) > lost else None

    @staticmethod
    def _place(Z, s, t: _Contacts, z, K, cells: np.ndarray, gone: int, level: float, turns: list) -> tuple | None:
        """The step that makes these cells, and all like them, a domain (in place of domain `gone`)."""
        c = _Cells(Z, s, z, K, t)
        m = s[cells] @ c.X[cells] / float(s[cells] @ s[cells])
        ix, lab, g, size = _extent(c, t, m)
        if not g.max(initial=0.0) > 0.0:
            return None
        g_min = _least_piece((g, size), (_extent(c.shuffled(p), t, m)[2:] for p in turns), level)
        if gone < 0:
            return "small", (c.T, c.m, c.P), m, g_min, None, None
        c2 = c.with_domain(Z, t, ix[(g >= g_min)[lab]])
        return "small", (c.T, c.m, c.P), m, g_min, gone, (c2.T, c2.m, c2.P)

    def apply(self, Z, s, W, z, order) -> np.ndarray:
        """The same steps, with the profiles and levels found by fit()."""
        if not self.steps:
            return z
        Zo, so, zo = Z[order], s[order], z[order]
        t = _Contacts(W[order][:, order])
        for step in self.steps:
            zo = _apply(step, Zo, so, t, zo)
        out = np.empty(len(z), dtype=np.int64)
        out[order] = zo
        return out

    def nearest(self, Z, s, first: bool = False) -> np.ndarray:
        """Domain of single cells without a tissue around them; first: among the domains that fit() started from."""
        model = self.first if first else self.last
        return _Cells(Z, s, np.zeros(len(Z), dtype=np.int64), len(model[1]), None, *model).costs().argmin(axis=1)


def _apply(step: tuple, Z, s, t: _Contacts, z: np.ndarray) -> np.ndarray:
    kind, model = step[:2]
    K, z2 = len(model[1]), z.copy()
    c = _Cells(Z, s, z, K, None, *model)
    if kind == "border":
        share, cut = step[2:]
        ix, to, lab, g, _ = _moves(c, t, share)
        if len(ix):
            ok = (g >= cut)[lab]
            z2[ix[ok]] = to[ok]
        return z2
    profile, g_min, gone, model = step[2:]
    ix, lab, g, _ = _extent(c, t, profile)
    if len(ix) == 0:
        return z2
    z2[ix[(g >= g_min)[lab]]] = K
    if gone is None:
        return z2
    z3 = _dissolve(_Cells(Z, s, z2, K + 1, None, *model), t, gone, K)[1]
    z3[z3 == K] = gone
    return z3
