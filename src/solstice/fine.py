"""
Thin layers, small niches and sharp borders, judged on unsmoothed cells.

Domains are cut on smooth fields, which blur whatever is only a few cells wide. This step goes back to the unsmoothed cells and asks:

1. Is there a small structure with a profile of its own, and an edge? It is grown from the places where a cell and its contacts deviate together.
   It is added as one more domain, or replaces the least supported one if it is worth more.
2. On which side of a border is every cell? What the maps say is where it starts from, and its own values count as far as the tissue makes a step there.

Everything is weighed as evidence in nats. Shallow cells are noisier: depth_law() measures how signal and noise of a cell follow its depth, and
depth_scales() gives all cells noise of the same size. After whitening with the covariance of the noise a cell with the profile of domain k is
X_i ~ N(s_i m_k, I). The cells of a domain need not be alike: a stroma is a mixture of cells that elsewhere form domains of their own. So a cell of
domain k has the profile of domain j with chance P_kj, learned from the cells inside k (all contacts in k). How much a neighbourhood that is all of one
domain says for a cell being of it too is measured on the tissue (_Contacts.likely_pull). A member of a new structure is compared with the profile of the OTHER
members, and no cell counts for more than the strangest cell would in the farthest domain, so one or two odd cells are no evidence. What chance produces is
measured on the same tissue while the cells of each domain trade places.

The programs in which domains differ do not contain what only a small structure expresses. local_programs() adds the directions in
which neighbours still agree after the domain means are taken out, if they agree more than when cells trade places.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.optimize import minimize, minimize_scalar
from scipy.sparse.csgraph import connected_components
from scipy.stats import chi2

from .consensus import FINER, FINEST, ROUNDS, _softmax
from .registration import settle
from .solver import again, blocks_of, share_out

MAPS = len(ROUNDS) * len(FINER)
SHUFFLES = 8
SEEDS = 32
WITNESSES = 5_000


def next_max(seen: list[float]) -> float:
    """Level that one more draw of the same maximum exceeds with chance 1 % (Gumbel law; mean and spread estimated from 4 or 8 draws)."""
    return float(np.mean(seen) + {4: 7.41, 8: 4.67}[len(seen)] * np.std(seen, ddof=1))


def depth_law(Z: np.ndarray, depth: np.ndarray, z: np.ndarray) -> tuple[float, float, float]:
    """
    How signal and noise of a cell depend on its depth: signal ~ depth^g, variance of the noise ~ depth^b (maximum likelihood, domains z given).
    Returns b, g and the reference: mean logarithm of the depth. An empty cell has neither signal nor noise and tells nothing about them.
    """
    there = depth > 0.0
    if not there.any():
        return 0.0, 0.0, 0.0
    if not there.all():
        Z, depth, z = Z[there], depth[there], z[there]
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
    ld, there = np.log(np.maximum(depth, 1.0)) - ref, depth > 0.0
    return np.where(there, np.exp(-0.5 * b * ld), 0.0), np.where(there, np.exp((g - 0.5 * b) * ld), 0.0)


def contrasts(Z: np.ndarray, s: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Directions in which the domains z differ, given the noise inside them (columns, orthonormal): all that tells one domain from another."""
    K = int(z.max()) + 1
    c = _Cells(Z, s, z, K)
    U, d, _ = np.linalg.svd(c.T @ (c.m - c.m.mean(axis=0)).T, full_matrices=False)
    return U[:, d > 1e-6 * max(float(d[0]), 1e-300)][:, : max(K - 1, 1)]


def agreement(Y: np.ndarray, s: np.ndarray, contacts: sp.csr_matrix, piece: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """
    How much the cells of each of n pieces of tissue agree with their contacts: the sum of the products of all pairs, less what it is on average if they have
    nothing to do with each other; and the variance that it has then.

    Y: cells on directions with noise of one size, as programs see cells that they were not made of. The level of every piece, and what is proportional to the
    signal s of its cells, is taken away. The product of two cells then has mean 0 (but for what was taken away from both), and the squares of the products
    add up to the variance of their sum, whatever the noise of the single cells.
    """
    size, B = np.bincount(piece, minlength=n), np.column_stack([np.ones(len(s)), s])
    H = sp.csr_matrix((np.ones(len(s)), (piece, np.arange(len(s)))), shape=(n, len(s)))
    G = np.asarray(H @ (B[:, :, None] * B[:, None, :]).reshape(-1, 4)).reshape(n, 2, 2)
    G = np.linalg.inv(G + 1e-9 * np.maximum(np.trace(G, axis1=1, axis2=2), 1e-300)[:, None, None] * np.eye(2))
    R = Y - np.einsum("nq,nqd->nd", B, (G @ np.stack([np.asarray(H @ (B[:, [q]] * Y)) for q in (0, 1)], axis=1))[piece])
    i, j = np.repeat(np.arange(len(s)), np.diff(contacts.indptr)), contacts.indices
    once = i < j
    i, j = i[once], j[once]
    both = np.einsum("ij,ij->i", R[i], R[j])
    noise = np.asarray(H @ np.einsum("ij,ij->i", R, R)) / np.maximum(size - 2.0, 1.0)
    taken = noise * np.bincount(piece[i], np.einsum("ij,ijk,ik->i", B[i], G[piece[i]], B[j]), n)
    return np.bincount(piece[i], both, n) + taken, np.bincount(piece[i], both * both, n)


def _trade_places(z: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Permutation of the cells inside every group of z."""
    o = np.argsort(z, kind="stable")
    p = np.empty(len(z), dtype=np.int64)
    for g in np.split(o, np.flatnonzero(np.diff(z[o])) + 1):
        p[g] = rng.permutation(g)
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


def local_programs(mm, rmm, n_genes: int, G0: sp.csr_matrix, s: np.ndarray, z: np.ndarray, strata: np.ndarray,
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
        waves = np.cos(np.pi * (np.arange(n)[:, None] + 0.5) / n * np.arange(1, width + 1))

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
        e0 = spectrum(_trade_places(group, rng))[0]
        chance += [float(e0[0]), -float(e0[-1])]
    V = V[:, e > next_max(chance)]
    if V.shape[1] == 0:
        return V, np.zeros((n, 0))
    A = centre(S @ centre(mm(V)))
    V = rmm(A)
    size = np.linalg.norm(V, axis=0)
    return V / size, A / size


class _Contacts:
    """Symmetric neighbour weights (about 1 per cell in total) and what follows from them; pull: what they count for together, in nats."""

    def __init__(self, W: sp.csr_matrix, pull: float):
        self.n, self.pull = W.shape[0], pull
        self.W = (0.5 * (W + W.T)).tocsr()
        self.B = (sp.eye(self.n, format="csr") + (self.W > 0).astype(np.float64)).tocsr()
        self.total = np.asarray(self.W.sum(axis=1)).ravel()
        self.mean = (sp.diags(1.0 / np.asarray(self.B.sum(axis=1)).ravel()) @ self.B).tocsr()

    def likely_pull(self, Z: np.ndarray, s: np.ndarray, z: np.ndarray, K: int, borders: bool) -> float:
        """
        What the contacts count for is what makes the values of the cells most likely, given the domains z of their contacts (Z: as programs see cells that they
        were not made of). It is measured where it is used: a structure has to hold its ground against all contacts; on which side of a border a cell is,
        only those cells can tell whose contacts contradict each other. What is expected before any cell is seen counts as much as one cell that says so: a nat
        for every contact.
        """
        step = max(1, self.n // 20_000)
        sub = np.arange(0, self.n, step, dtype=np.int64)
        H = sp.csr_matrix((np.ones(self.n), (np.arange(self.n), z)), shape=(self.n, K))
        votes = np.asarray((self.W[sub] @ H).toarray())
        at = np.flatnonzero(votes.max(axis=1) < votes.sum(axis=1) - 1e-9) if borders else np.arange(len(sub))
        votes, cost, seen = votes[at], _Cells(Z, s, z, K, self).costs(sub[at]), self.total > 0.0
        contacts = float(np.median(self.total[seen] ** 2 / np.asarray(self.W.multiply(self.W).sum(axis=1)).ravel()[seen])) if seen.any() else 1.0
        total = lambda F: float(np.sum(np.logaddexp.reduce(F, axis=1)))  # noqa: E731
        scale = float(self.n) / max(float(len(sub)), 1.0)
        unlikely = lambda b: scale * (total(b * votes) - total(b * votes - cost)) + 0.5 * (b / contacts - 1.0) ** 2  # noqa: E731
        return float(minimize_scalar(unlikely, bounds=(0.0, 2.0 * np.log(self.n * K + 1.0)), method="bounded").x)

    def averaged(self, F: np.ndarray, rounds: int) -> np.ndarray:
        return again(self.mean, F, rounds)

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
        """The cells ix and their contacts."""
        near = np.concatenate([ix, self.rows(ix)[1]])
        if len(near) < self.n // 16:
            return np.unique(near)
        there = np.zeros(self.n, dtype=bool)
        there[near] = True
        return np.flatnonzero(there)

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
        return np.bincount(piece, e, n) - self.pull * np.bincount(piece[r], lost, n)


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
        if scattered or not inside.any() or not np.isfinite(t.pull):
            break
        r = kinds(Z, s, z)
        i, j, weight = t.rows(pick[inside > 0.0])
        near, at = np.unique(j, return_inverse=True)
        there = kinds(everyone[near], everywhere[near], z[inside > 0.0][i[np.unique(at, return_index=True)[1]]])
        here, own = r[inside > 0.0], z[inside > 0.0]
        apart = np.stack([np.bincount(own[i], weight * here[i, q] * (1.0 - there[at, q]), K) for q in range(K)], axis=1)
        share = np.clip(np.asarray(H @ r) / np.maximum(seen, 1.0)[:, None], 1e-300, 1.0 - 1e-15)
        together = -seen[:, None] * (share * np.log(share) + (1.0 - share) * np.log1p(-share))
        piece = (t.pull * apart < together) & ~np.eye(K, dtype=bool)
        if not piece.any():
            break
        P = np.where(piece, 0.0, P)
        P /= P.sum(axis=1, keepdims=True)
    return T, P


class _PermutedRows:
    """Zero-copy row-permuted view over a dense matrix X (`X[perm[ix]]` materialized only on requested subset `ix`)."""
    def __init__(self, base: np.ndarray, perm: np.ndarray):
        self.base = base
        self.perm = perm
        self.shape = base.shape
        self.dtype = base.dtype

    def __getitem__(self, ix):
        return self.base[self.perm[ix]]


class _Cells:
    """Whitened cells, domain profiles m, and the chance P[k, j] that a cell of domain k has the profile of domain j."""

    def __init__(self, Z, s, z, K, t=None, T=None, m=None, P=None, need_stats: bool = True, need_rho: bool = True):
        if T is None:
            n = len(z)
            H = sp.csr_matrix((np.ones(n), (z, np.arange(n))), shape=(K, n))
            m = np.asarray(H @ (s[:, None] * Z)) / np.maximum(np.asarray(H @ (s * s)).ravel(), 1e-9)[:, None]
            T, P = _mixtures(Z, s, z, m, t)
            m = m @ T
        self.T, self.m, self.P, self.s, self.z = T, m, P, s, z
        self._perm = None
        if not need_stats and T is not None:
            # Used only to extract (T, m, P) for self.first: skip allocating 640 MB self.X and 640 MB self.rho!
            self.X = self.most = self.own = self.odd = self.rho = None
            return
        self.X = Z @ T
        apart = np.sqrt(max(float(np.max(np.einsum("ij,ij->i", m - a, m - a))) for a in m))
        self.most = 0.5 * (s * apart + np.sqrt(chi2.isf(1.0 / max(len(z), 2), m.shape[1]))) ** 2
        if not need_stats:
            self.own = self.odd = self.rho = None
            return

        def some(b: slice):
            D = _half_squares(self.X[b], s[b], m)
            r = P[z[b]] * np.exp(D.min(axis=1, keepdims=True) - D)
            total = np.maximum(r.sum(axis=1), 1e-300)
            own_b = self._count_for(D.min(axis=1) - np.log(total), b)
            if not need_rho:
                return own_b, None, None
            rho = self.X[b] - s[b, None] * ((r / total[:, None]) @ m)
            far = 0.5 * np.einsum("ij,ij->i", rho, rho)
            odd = self._count_for(far, b)
            return own_b, odd, rho * np.sqrt(odd / np.maximum(far, 1e-300))[:, None]

        parts = share_out(some, blocks_of(len(z)))
        self.own = np.concatenate([q[0] for q in parts])
        if need_rho:
            self.odd = np.concatenate([q[1] for q in parts])
            self.rho = np.concatenate([q[2] for q in parts])
        else:
            self.odd = self.rho = None

    def _count_for(self, cost: np.ndarray, ix=slice(None)) -> np.ndarray:
        most = self.most[ix] if cost.ndim == 1 else self.most[ix][:, None]
        return np.logaddexp(0.0, -most) - np.logaddexp(-cost, -most)

    def with_domain(self, Z: np.ndarray, t: _Contacts, cells: np.ndarray) -> "_Cells":
        """The same tissue (Z: its cells before whitening) with these cells as one more domain."""
        z = self.z.copy()
        z[cells] = len(self.m)
        return _Cells(Z, self.s, z, len(self.m) + 1, t, need_rho=False)

    def shuffled(self, p: np.ndarray) -> "_Cells":
        o = object.__new__(_Cells)
        o.__dict__.update(self.__dict__)
        base_x = self.X.base if isinstance(self.X, _PermutedRows) else self.X
        p_eff = self.X.perm[p] if isinstance(self.X, _PermutedRows) else p
        o.X = _PermutedRows(base_x, p_eff)
        o._perm = p
        o.s, o.own, o.odd, o.most = self.s[p], self.own[p], self.odd[p], self.most[p]
        o.rho = _PermutedRows(self.rho.base if isinstance(self.rho, _PermutedRows) else self.rho, p_eff) if self.rho is not None else None
        return o

    def cost(self, m: np.ndarray, ix=slice(None), more=1.0) -> np.ndarray:
        """Cost of the cells ix with profile m; more: factor for a profile that the cell itself helped to make."""
        return self._count_for(more * _half_squares(self.X[ix], self.s[ix], m[None])[:, 0], ix)

    def costs(self, ix=slice(None), without: int | None = None) -> np.ndarray:
        """Cost of the cells ix in every domain; without: as if there were no cells with the profile of this domain."""
        P, ix = self.P, np.arange(len(self.s)) if isinstance(ix, slice) else ix
        if without is not None:
            P = np.where(np.arange(len(P)) == without, 0.0, P)
            P /= np.maximum(P.sum(axis=1, keepdims=True), 1e-300)

        def some(b: slice) -> np.ndarray:
            D = _half_squares(self.X[ix[b]], self.s[ix[b]], self.m)
            if without is not None:
                D[:, without] = np.inf
            low = D.min(axis=1, keepdims=True)
            return self._count_for(low - np.log(np.maximum(np.exp(low - D) @ P.T, 1e-300)), ix[b])

        return np.concatenate(share_out(some, blocks_of(len(ix))))

    def least_cost(self, ix: np.ndarray) -> np.ndarray:
        """Cost of the cells ix in the domain that fits each best."""
        return self.costs(ix).min(axis=1)

    def cost_apart(self, ix: np.ndarray) -> np.ndarray:
        """Cost of the cells ix as a domain of their own, every one compared with the profile of the others."""
        s = self.s[ix]
        S = float(s @ s)
        return self.cost(s @ self.X[ix] / S, ix, (S / np.maximum(S - s**2, 1e-9 * S)) ** 2)


def _pieces_worth(c: _Cells, t: _Contacts, ix: np.ndarray, cost: np.ndarray, who: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """
    Connected pieces of the places ix and the gain of each with a new profile, in which its cells cost this much: against where they are, with the contacts
    that this breaks, and no more than against the domain that fits every cell best. who: the cells that stand there (those that belong there).
    """
    lab, n = t.pieces(ix, np.zeros(len(ix)))
    who = ix if who is None else who
    return lab, np.minimum(t.gains(c.own[who] - cost, c.z, ix, np.full(len(ix), -1), lab, n), np.bincount(lab, c.least_cost(who) - cost, n))


def _seeds(c: _Cells, t: _Contacts) -> np.ndarray:
    """How strongly a cell and its contacts deviate together: products between different cells only (block-streamed, zero 1.28 GiB dense copy!)."""
    if t.n <= 8192 and not isinstance(c.rho, _PermutedRows):
        v = t.B @ (c.s[:, None] * c.rho)
        return (np.einsum("ij,ij->i", v, v) - t.B @ (2.0 * c.s**2 * c.odd)) / np.maximum(t.B @ (c.s**2), 1e-12)

    def _blk_seed(b: slice) -> np.ndarray:
        lo_p, hi_p = t.B.indptr[b.start], t.B.indptr[b.stop]
        cols = t.B.indices[lo_p:hi_p]
        u_cols, inv = np.unique(cols, return_inverse=True)
        inv = inv.ravel()
        B_loc = sp.csr_matrix((t.B.data[lo_p:hi_p], inv, t.B.indptr[b.start : b.stop + 1] - lo_p), shape=(b.stop - b.start, len(u_cols)))
        sr_u = c.s[u_cols, None] * c.rho[u_cols]
        vb = B_loc @ sr_u
        s2_u = c.s[u_cols] ** 2
        return (np.einsum("ij,ij->i", vb, vb) - B_loc @ (2.0 * s2_u * c.odd[u_cols])) / np.maximum(B_loc @ s2_u, 1e-12)

    return np.concatenate(share_out(_blk_seed, blocks_of(t.n, 16384)))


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
        new = 1.0 / (1.0 + np.exp(-np.clip(c.own[near] - cost + t.pull * pull, -50.0, 50.0)))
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


def _parts(c: _Cells, groups: np.ndarray, price: float, most: int = 3) -> list[np.ndarray]:
    K, M = len(c.m), int(groups.max()) + 1
    n = len(c.z)
    if n <= 16384:
        more = _half_squares(c.X, c.s, c.m).min(axis=1) - 0.5 * np.einsum("ij,ij->i", c.X, c.X)
        F = np.hstack([c.s[:, None] * c.X, (c.s * c.s)[:, None], more[:, None]])
        def of_map(g: np.ndarray) -> np.ndarray:
            return np.asarray(sp.csr_matrix((np.ones(len(g)), (c.z * M + g, np.arange(len(g)))), shape=(K * M, len(g))) @ F)
        sums = sum(share_out(of_map, list(groups.T)))
    else:
        def of_block(b: slice) -> np.ndarray:
            Xb, sb, zb, gb = c.X[b], c.s[b], c.z[b], groups[b]
            more_b = _half_squares(Xb, sb, c.m).min(axis=1) - 0.5 * np.einsum("ij,ij->i", Xb, Xb)
            Fb = np.hstack([sb[:, None] * Xb, (sb * sb)[:, None], more_b[:, None]])
            acc = np.zeros((K * M, Fb.shape[1]), dtype=np.float64)
            m_b = len(zb)
            ar_b = np.arange(m_b)
            ones_b = np.ones(m_b)
            zM = zb * M
            for col_j in range(gb.shape[1]):
                acc += np.asarray(sp.csr_matrix((ones_b, (zM + gb[:, col_j], ar_b)), shape=(K * M, m_b)) @ Fb)
            return acc
        sums = sum(share_out(of_block, blocks_of(n, 32768)))
    gain = (sums[:, -1] + 0.5 * np.einsum("ij,ij->i", sums[:, :-2], sums[:, :-2]) / np.maximum(sums[:, -2], 1e-12)).reshape(K, M)
    best = sorted(((float(gain[k, g]), k, int(g)) for k, g in enumerate(gain.argmax(axis=1)) if gain[k, g] > price), reverse=True)
    return [np.flatnonzero((c.z == k) & np.any(groups == g, axis=1)) for _, k, g in best[:most]]


class _Candidates:
    """
    Structures grown from the strongest seeds, and from other starts, best first; a few are kept in hand because the strongest seed is not always the best
    start. Where borders are sharp few seeds can hold their ground against their surroundings; the weaker they are the less, so not all are tried.
    """

    def __init__(self, c: _Cells, t: _Contacts, free: np.ndarray, starts: list[np.ndarray] = (), hand: int = 3):
        self.c, self.t, self.free, self.n = c, t, free, hand
        self.T, self.hand = np.where(free, _seeds(c, t), -np.inf), []
        self.others = [g for g in (_grow(c, t, q[free[q]], free) for q in starts if free[q].any()) if len(g[2])]

    def best(self) -> tuple[float, np.ndarray, np.ndarray]:
        self.hand, self.others = ([g for g in of if self.free[g[2]].all()] for of in (self.hand, self.others))
        for _ in range(SEEDS):
            i = int(np.argmax(self.T))
            if len(self.hand) >= self.n or not np.isfinite(self.T[i]):
                break
            start = self.t.around(np.array([i]))
            g = _grow(self.c, self.t, start[self.free[start]], self.free)
            self.T[i] = -np.inf
            if len(g[2]):
                self.T[self.t.around(g[2])] = -np.inf
                self.hand.append(g)
        return max(self.hand + self.others, key=lambda g: g[0], default=(-np.inf, None, None))

    def drop(self, cells: np.ndarray) -> None:
        near = self.t.around(cells)
        self.free[near] = False
        self.T[near] = -np.inf


def _extent(c: _Cells, t: _Contacts, cost: np.ndarray, p: np.ndarray | None = None):
    """
    All cells that belong to a structure in which each would cost this much: cells, piece of every cell, gain and size of every piece. p: the cell that stands
    at every place, if cells have traded places.
    """
    e = c.own - cost if p is None else (c.own - cost)[p]
    ix = np.flatnonzero(e > -t.pull)
    q = np.zeros(t.n)
    q[ix] = (t.mean @ e)[ix] > 0.0
    e = e[ix]
    r, j, wt = t.rows(ix)
    same = c.z[j] == c.z[ix[r]]
    for _ in range(25):
        new = 1.0 / (1.0 + np.exp(-np.clip(e + t.pull * np.bincount(r, wt * (q[j] - same * (1.0 - q[j])), len(ix)), -50.0, 50.0)))
        change = float(np.abs(new - q[ix]).max(initial=0.0))
        q[ix] = new
        if change < 1e-2:
            break
    ix = ix[q[ix] > 0.5]
    who = ix if p is None else p[ix]
    lab, g = _pieces_worth(c, t, ix, cost[who], who)
    return ix, lab, g, np.bincount(lab, minlength=len(g)).astype(np.float64)


class _Border:
    """
    On which side of a border a cell is. A cell's own values speak for the side whose profile they have, but only as far as the tissue really makes a step
    there. The steps are measured, not assumed: what remains of the cells after their surroundings are taken away (4 rounds of averaging) is
    explained by the domains of their CONTACTS. On a slope nothing remains to be explained, and the borders stay where the maps agree; at a sharp
    border it is the whole difference of the two profiles.
    """

    def __init__(self, Z: np.ndarray, s: np.ndarray, t: _Contacts, z: np.ndarray, K: int):
        n = len(z)
        H = sp.csr_matrix((np.ones(n), (np.arange(n), z)), shape=(n, K))
        ss = np.maximum(np.asarray(H.T @ (s * s)).ravel(), 1e-9)
        if n <= 16384:
            m = np.asarray(H.T @ (s[:, None] * Z)) / ss[:, None]
            rho = Z - s[:, None] * m[z]
            cov_r = rho.T @ rho / n
        else:
            m_sum = np.zeros((K, Z.shape[1]), dtype=np.float64)
            for b in blocks_of(n, 32768):
                m_sum += np.asarray(H[b].T @ (s[b, None] * Z[b]))
            m = m_sum / ss[:, None]
            cov_r = sum(share_out(lambda b: (rb := Z[b] - s[b, None] * m[z[b]]).T @ rb, blocks_of(n, 32768))) / n
        w, V = np.linalg.eigh(cov_r)
        w_least = 1e-9 * max(float(w[-1]), 1e-9 * float(np.mean(Z * Z)), 1e-300)             # where every cell is a domain, nothing is left within them
        T = V / np.sqrt(np.maximum(w, w_least))
        _, d, Vt = np.linalg.svd((m - m.mean(axis=0)) @ T, full_matrices=False)
        self.T = T @ Vt[d > 1e-6 * max(float(d[0]), 1e-300)].T             # only the directions in which the domains differ
        self.m = m @ self.T
        rho = (Z @ self.T) - s[:, None] * self.m[z]
        X = Z @ self.T
        # steps: high-passed cells against high-passed domains, with the domains of the contacts as instruments
        E = H.toarray()
        F = t.averaged(np.hstack([s[:, None] * X, (s * s)[:, None], E]), FINEST)
        r = X.shape[1]
        high = X - s[:, None] * F[:, :r] / np.maximum(F[:, [r]], 1e-9)
        own, near = E - F[:, r + 1 :], np.asarray(t.W @ E) / np.maximum(t.total, 1e-9)[:, None] - F[:, r + 1 :]
        alone = t.total <= 0.0
        near[alone] = 0.0
        C = (near * s[:, None]).T @ (own * s[:, None])
        C += (1e-3 * max(float(np.trace(C)), 0.0) / K + 1e-12) * np.eye(K)
        self.step = np.linalg.solve(C, (near * s[:, None]).T @ high)
        # evidence per unit of the projection on the way from one profile to another
        D = self.m[None] - self.m[:, None]                                    # [a, b]: from a to b
        self.d2 = np.einsum("abi,abi->ab", D, D)
        self.rise = 0.5 * np.einsum("abi,abi->ab", D, self.step[None] - self.step[:, None])
        A = np.clip(self.rise, 0.0, 0.5 * self.d2)
        size = np.bincount(z, minlength=K)
        v = np.stack([np.einsum("bi,ij,bj->b", D[a], rho[z == a].T @ rho[z == a] / max(int(size[a]), 1), D[a]) for a in range(K)])
        self.slope = 2.0 * A / np.maximum(np.maximum(v, v.T), np.maximum(self.d2, 1e-300))
        self.share = float(np.sum(2.0 * A) / max(np.sum(self.d2), 1e-300))

    def edge(self, k: int, hosts: np.ndarray) -> float:
        """How much of the difference between domain k and its surroundings is a step at its edge, and no slope; hosts: cells that each other domain would have without it."""
        return float(np.clip(np.sum(hosts * self.rise[: len(hosts), k]) / max(float(np.sum(hosts * 0.5 * self.d2[: len(hosts), k])), 1e-300), 0.0, 1.0))

    def _own(self, Z: np.ndarray, s: np.ndarray, z: np.ndarray) -> np.ndarray:
        """What the values of every cell say for its leaving its domain for every other one."""
        X = Z @ self.T
        L = s[:, None] * (X @ self.m.T) - 0.5 * (s**2)[:, None] * np.einsum("ij,ij->i", self.m, self.m)[None]
        L = L - L[np.arange(len(z)), z][:, None]
        half = 0.5 * (s**2)[:, None] * self.d2[z]
        return self.slope[z] * np.clip(L, -half, half)                        # no cell counts for more than one with exactly the profile of a domain

    @staticmethod
    def _said(A: np.ndarray) -> np.ndarray:
        """What the maps say, of which A is the share for every domain (and one more map, that knows nothing)."""
        return np.log((MAPS * A + 1.0 / A.shape[1]) / (MAPS + 1.0))

    def listen(self, Z: np.ndarray, s: np.ndarray, t: _Contacts, z: np.ndarray, A: np.ndarray) -> None:
        """
        The maps are no independent witnesses: near a border they err together. How much less their word counts than it would if they were is measured: it is
        what makes the values of the cells most likely, given their contacts (Z: as programs see cells that they were not made of).
        """
        own, said, self.pull = self._own(Z, s, z), self._said(A), t.likely_pull(Z, s, z, A.shape[1], borders=True)
        votes = self.pull * np.asarray(t.W @ sp.csr_matrix((np.ones(len(z)), (np.arange(len(z)), z)), shape=A.shape).toarray())
        at = np.flatnonzero(votes.max(axis=1) < votes.sum(axis=1) - 1e-9)      # only cells at borders can tell
        own, said, votes = own[at], said[at], votes[at]
        total = lambda F: float(np.sum(np.logaddexp.reduce(F, axis=1)))  # noqa: E731
        self.trust = float(minimize_scalar(lambda b: total(b * said + votes) - total(own + b * said + votes), bounds=(0.0, 1.0), method="bounded").x) if len(at) else 1.0

    def moved(self, Z: np.ndarray, s: np.ndarray, t: _Contacts, z: np.ndarray, A: np.ndarray, sweeps: int = 50) -> np.ndarray:
        """Domains of the cells: what their own values say, what the maps say, and what their contacts are."""
        L = self._own(Z, s, z) + self.trust * self._said(A)
        R, ix = A.copy(), np.arange(len(z))

        def some(at: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            Q = _softmax(L[at] + self.pull * (t.W[at] @ R))
            return Q, np.abs(Q - R[at]).max(axis=1) > 1e-2

        for _ in range(sweeps):
            Q, moving = (np.concatenate(q) for q in zip(*share_out(some, [ix[b] for b in blocks_of(len(ix))])))
            R[ix] = 0.5 * (R[ix] + Q)
            if not moving.any():
                break
            ix = t.around(ix[moving])
        return R.argmax(axis=1)


def _just_below(gain: np.ndarray, g: float) -> float:
    """Half way to the next smaller gain, so that rounding cannot change what is accepted."""
    less = gain[(gain < g) & np.isfinite(gain)]
    return 0.5 * (g + float(less.max())) if len(less) and less.max() > 0.0 else 0.5 * g


def _price(r: int, n: int) -> float:
    """What the evidence for a profile of r numbers has to exceed among n cells (Schwarz)."""
    return 0.5 * r * np.log(n)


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
            P = -Dk + t.pull * (Wk @ R)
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


def _least_supported(c: _Cells, t: _Contacts, first: int, than: float = np.inf) -> tuple[float, int]:
    """Which of the first domains is the one whose deletion loses the least evidence, and how much that is; (than, -1) if none loses less than that."""
    n, z, K = t.n, c.z, len(c.m)
    r, j, w = t.rows(np.arange(n))
    out = np.bincount(z[r], w * (z[r] != z[j]), K)
    D = c.costs()
    D[np.arange(n), z] = np.inf
    bound = np.bincount(z, D.min(axis=1) - c.own, K) - t.pull * out        # neighbours can give back no more than this
    best = (than, -1)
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
        self.pull: float = 0.0

    def fit(self, Z, Z_free, s, W, z, A, groups, strata, add: bool) -> "FineStep":
        """
        Looks for small structures. Z: cells x programs, unsmoothed; Z_free: the same as programs see every cell that it had no part in; s: signal per cell;
        W: neighbour weights; z: domains 0..K-1; A: chance of every domain for every cell as the maps have it; groups: group of every cell in every map;
        strata: sample of every cell; add: a small structure is one domain more unless it leaves nothing of the domain it was in, otherwise it has to replace
        one. What there is is decided on Z_free, where it lies on Z, as apply() has it.
        """
        self.add, t = add, _Contacts(W, np.inf)
        if Z.shape[1] == 0:
            self.pull = t.pull = 0.0
            self.first = self.last = None
            self._at = Z, Z_free, s, t, z, A
            return self
        self.pull = t.pull = t.likely_pull(Z_free, s, z, A.shape[1], borders=False)
        c0 = _Cells(Z, s, z, A.shape[1], t, need_stats=False, need_rho=False)
        self.first = c0.T, c0.m, c0.P
        del c0
        z, A = self._structures(Z, Z_free, s, t, z, A, groups, strata)
        z, A = self._unneeded(Z, Z_free, s, t, z, A)
        self._at = Z, Z_free, s, t, z, A
        return self

    @staticmethod
    def _posteriors(c: _Cells, W: sp.spmatrix | None, z: np.ndarray, pull: float) -> np.ndarray:
        """Post-FineStep domain posterior probabilities (N, K_final) aligned to the final settled domains."""
        K = len(c.m)
        logits = -c.costs()
        if W is not None and np.isfinite(pull) and pull > 0.0:
            H = sp.csr_matrix((np.ones(len(z), dtype=np.float64), (np.arange(len(z)), z)), shape=(len(z), K))
            logits = logits + pull * (W @ H).toarray()
        return _softmax(logits)

    def finish(self, coords) -> np.ndarray:
        """Settles the borders and returns the domains (storing post-FineStep posteriors on self.probs_)."""
        Z, Z_free, s, t, z, A = self._at
        del self._at
        if Z.shape[1] == 0:
            return z
        z = self._borders(Z, Z_free, s, t, z, A)
        c = _Cells(Z, s, z, A.shape[1], t, need_rho=False)
        self.last = c.T, c.m, c.P
        z_out = settle(coords, t.W, c)
        self.probs_ = self._posteriors(c, t.W, z_out, self.pull)
        return z_out

    def directions(self) -> np.ndarray:
        """Directions in which the domains differ (columns); the noise inside the domains is of size one in each."""
        T, m, _ = self.last
        _, d, Vt = np.linalg.svd(m - m.mean(axis=0), full_matrices=False)
        return T @ Vt[d > 1e-6 * max(float(d[0]), 1e-300)].T

    def _borders(self, Z, Z_free, s, t: _Contacts, z, A) -> np.ndarray:
        """Two turns: with the profiles of the domains as they are, and with those of the domains that this gives."""
        turns = []
        for _ in range(2):
            b = _Border(Z, s, t, z, A.shape[1])
            b.listen(Z_free, s, t, z, A)
            z2 = b.moved(Z, s, t, z, A)
            if len(np.unique(z2)) < A.shape[1]:
                break
            turns.append(b)
            z = z2
        if turns:
            self.steps.append(("border", turns))
        return z

    def _structures(self, Z, Z_free, s, t: _Contacts, z, A, groups, strata) -> tuple[np.ndarray, np.ndarray]:
        """Structures, best first."""
        rng, free, K = np.random.default_rng([3, 717]), np.ones(t.n, dtype=bool), A.shape[1]
        level, c, price = None, None, _price(Z.shape[1], t.n)
        most = K if self.add else max(64, K)                          # more small structures than domains: not a tissue of domains
        for _ in range(max(64, 2 * K)):                               # as many again may be looked at and turned down
            if len(self.steps) >= most:
                break
            if c is None:
                c = _Cells(Z_free, s, z, K, t)
                turns = [_trade_places(strata * K + z, rng) for _ in range(SHUFFLES)]
                cand = _Candidates(c, t, free, _parts(c, groups, price))
            if level is None:            # what the best structure of a shuffled tissue is worth, and the price of a profile
                level = next_max([max(_Candidates(c.shuffled(p), t, free).best()[0], 0.0) for p in turns]) + price
                c.rho = None
                c.odd = None
            gain, m, core = cand.best()
            if not gain > level:
                break
            if not _needs_own(c, core, level):
                cand.drop(core)
                continue
            cells = self._all_like(t, c, m, level, turns)
            worth, gone = self._judge(Z_free, s, t, c, cells, level, self.add) if len(cells) else (0.0, None)
            step = None if gone is None else self._place(Z, s, t, z, K, cells, gone, level, turns)
            z2, A2 = (z, A) if step is None else _apply(step, Z, s, t, z, A)
            if len(np.unique(z2)) < K + int(step is not None and gone < 0):          # it was all there is of a domain
                step = None
            if len(cells):
                self.found.append(dict(cells=np.sort(cells), worth=worth, level=level, used=step is not None))
            if step is None:
                cand.drop(np.union1d(core, cells))
            else:
                self.steps.append(step)
                z, A = z2, A2
                K, c, level = K + int(gone < 0), None, None
        return z, A

    def _unneeded(self, Z, Z_free, s, t: _Contacts, z, A) -> tuple[np.ndarray, np.ndarray]:
        """Where the number of domains is not given, one that is worth less than its profile costs is none."""
        while self.add and A.shape[1] > 1:
            k = _least_supported(_Cells(Z_free, s, z, A.shape[1], t, need_rho=False), t, A.shape[1], _price(Z.shape[1], t.n))[1]
            if k < 0:
                break
            c = _Cells(Z, s, z, A.shape[1], t, need_stats=False, need_rho=False)
            self.steps.append(("less", (c.T, c.m, c.P), k))
            z, A = _apply(self.steps[-1], Z, s, t, z, A)
        return z, A

    @staticmethod
    def _all_like(t: _Contacts, c: _Cells, m: np.ndarray, level: float, turns: list) -> np.ndarray:
        """All cells of the structure with profile m, or none if they do not need it."""
        cost = c.cost(m)
        ix, lab, g, size = _extent(c, t, cost)
        if not g.max(initial=0.0) > 0.0:
            return ix[:0]
        cells = ix[(g >= _least_piece((g, size), (_extent(c, t, cost, p)[2:] for p in turns), level))[lab]]
        return cells if _needs_own(c, cells, level) else ix[:0]

    @staticmethod
    def _judge(Z, s, t: _Contacts, c: _Cells, cells: np.ndarray, level: float, add: bool) -> tuple[float, int | None]:
        """What these cells are worth as a domain, and the domain that they replace (-1: none, they are one more; None: it is not worth it)."""
        # Neighbours that slide away together from the rest of their domain look like a structure too. One that is one has an edge
        K, c2 = len(c.m), c.with_domain(Z, t, cells)
        edge = _Border(Z, s, t, c2.z, K + 1).edge(K, np.bincount(c.z[cells], minlength=K).astype(np.float64))
        worth = edge * _worth(c, t, cells)
        if not worth > level:
            return worth, None
        if add:                              # what is left of the domain that it was in may be nothing but the rest of it
            gone = int(np.bincount(c.z[cells], minlength=K).argmax())
            return worth, gone if _dissolve(c2, t, gone, K)[0] < level else -1
        gone = _least_supported(c2, t, K, worth)[1]
        if gone < 0:
            return worth, None
        lost = _dissolve(c2, t, gone, K)[0]
        # K domains have K profiles. If domain `gone` does not need its own, because its cells are of the kinds of other domains, the structure can have
        # this profile without being a domain
        ix = np.flatnonzero(c2.z == gone)
        need = float(np.sum(c2.costs(ix, without=gone)[:, gone] - c2.own[ix]))
        return worth, gone if min(worth, edge * _worth_apart(c, t, cells) + need) > lost else None

    @staticmethod
    def _place(Z, s, t: _Contacts, z, K, cells: np.ndarray, gone: int, level: float, turns: list) -> tuple | None:
        """The step that makes these cells, and all like them, a domain (in place of domain `gone`)."""
        c = _Cells(Z, s, z, K, t)
        m = s[cells] @ c.X[cells] / float(s[cells] @ s[cells])
        cost = c.cost(m)
        ix, lab, g, size = _extent(c, t, cost)
        if not g.max(initial=0.0) > 0.0:
            return None
        g_min = _least_piece((g, size), (_extent(c, t, cost, p)[2:] for p in turns), level)
        if gone < 0:
            return "small", (c.T, c.m, c.P), m, g_min, None, None
        c2 = c.with_domain(Z, t, ix[(g >= g_min)[lab]])
        return "small", (c.T, c.m, c.P), m, g_min, gone, (c2.T, c2.m, c2.P)

    def apply(self, Z, s, W, z, A, coords, return_probs: bool = False):
        """The same steps, with the profiles and levels found by fit() (strictly pure: never mutates self)."""
        t = _Contacts(W, self.pull)
        for step in self.steps:
            z, A = _apply(step, Z, s, t, z, A)
        c = _Cells(Z, s, z, len(self.last[1]), None, *self.last)
        z_out = settle(coords, t.W, c)
        if return_probs:
            return z_out, self._posteriors(c, t.W, z_out, self.pull)
        return z_out

    def nearest(self, Z, s, first: bool = False, return_probs: bool = False):
        """Domain of single cells without a tissue around them; first: among the domains that fit() started from."""
        model = self.first if first else self.last
        c = _Cells(Z, s, np.zeros(len(Z), dtype=np.int64), len(model[1]), None, *model)
        z_out = c.costs().argmin(axis=1)
        if return_probs:
            return z_out, self._posteriors(c, None, z_out, 0.0)
        return z_out


def _apply(step: tuple, Z, s, t: _Contacts, z: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    kind, model = step[:2]
    if kind == "border":
        for b in model:
            z = b.moved(Z, s, t, z, A)
        return z, A
    K, z2 = len(model[1]), z.copy()
    c = _Cells(Z, s, z, K, None, *model)
    if kind == "less":
        k = step[2]
        z2, A = _dissolve(c, t, k)[1], A.copy()
        A[np.arange(t.n), z2] += A[:, k]
        return z2 - (z2 > k), np.delete(A, k, axis=1)
    profile, g_min, gone, model = step[2:]
    ix, lab, g, _ = _extent(c, t, c.cost(profile))
    if len(ix) > 0:
        z2[ix[(g >= g_min)[lab]]] = K
    if gone is None:
        return z2, (np.hstack([A, np.zeros((t.n, 1))]) if len(ix) == 0 else _shown_to(A, t, z2 == K))
    return _replaced(_Cells(Z, s, z2, K + 1, None, *model), t, gone, A, K)


def _shown_to(A: np.ndarray, t: _Contacts, new: np.ndarray) -> np.ndarray:
    """What the maps say, with one more domain. They do not show it: how sure its border is follows from the width of the finest of them."""
    there = t.averaged(new.astype(np.float64)[:, None], FINEST)
    return np.hstack([(1.0 - there) * A, there])


def _replaced(c: _Cells, t: _Contacts, gone: int, A: np.ndarray, small: int | None) -> tuple[np.ndarray, np.ndarray]:
    """The last domain of c in place of the domain `gone`, whose cells, and what the maps said for it, go to the others."""
    K = len(c.m) - 1
    A, z = _shown_to(A, t, c.z == K), _dissolve(c, t, gone, small)[1]
    A[np.arange(t.n), z] += A[:, gone]
    A[:, gone] = A[:, K]
    z[z == K] = gone
    return z, A[:, :K]
