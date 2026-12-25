"""
Programs that only a few cells next to each other have.

In a search over all cells at once the program of a small structure competes with the noise of the whole tissue, and loses the more often the larger the
tissue is. So this search goes from place to place. Around a cell lie about 15 cells within two steps; their mean profile, less what their domains and
the known programs explain, is compared with chance over all genes together: a gene speaks for the place with the excess of its squared z-score over CUT.
A few genes that are far off count, thousands that are a little off do not. One odd cell next to a place gives no gene more than CUT, as long as
no cell has half of the weight; places that are more than half one cell are not asked.

Chance: the cells of a domain trade places inside blocks of BLOCK neighbours. The largest value of every quarter of a block follows a Gumbel law, which
gives the level that the whole tissue exceeds with chance 1 %. The strongest place above it makes a program: its profile, every gene times the chance
that it is not noise (1 - q, Benjamini & Hochberg). Then the whole profile is taken out of all other places, and the next strongest is asked, up to MOST.
"""
from __future__ import annotations

import threading

import numpy as np
import scipy.sparse as sp
from scipy.special import ndtr

from .canonical import compact_groups
from .solver import cores, share_out

BLOCK = 1024
CUT = 4.0
MOST = 16


def _two_steps(G0: sp.csr_matrix) -> sp.csr_matrix:
    """Weights of the cells around every cell: a walk of two steps, each to a contact or nowhere, all with the same chance."""
    A = (((G0 + G0.T) > 0).astype(np.float64) + sp.identity(G0.shape[0], format="csr")).tocsr()
    A.data[:] = 1.0
    P = sp.diags(1.0 / np.asarray(A.sum(axis=1)).ravel()) @ A
    return (P @ P).tocsr()


def _level(seen: np.ndarray, parts: int) -> float:
    """What the largest of so many parts exceeds with chance 1 %: a Gumbel law with mean and spread of the values seen, which are known the worse the fewer."""
    beta = np.sqrt(6.0) / np.pi * float(np.std(seen, ddof=1)) * (1.0 + 10.4 * len(seen) ** -1.47)
    return float(np.mean(seen)) + beta * (np.log(parts) - np.log(-np.log(0.99)) - 0.5772)


def _not_noise(z2: np.ndarray) -> np.ndarray:
    """1 - q for every gene with squared z-score z2."""
    p = np.maximum(2.0 * ndtr(-np.sqrt(z2)), 1e-300)
    o = np.argsort(p, kind="stable")
    q = np.empty(len(p))
    q[o] = np.minimum.accumulate((p[o] * len(p) / np.arange(1, len(p) + 1))[::-1])[::-1]
    return 1.0 - np.minimum(q, 1.0)


def hot_programs(rows, B: np.ndarray, noise: np.ndarray, even: np.ndarray, rmm, known: np.ndarray, G0: sp.csr_matrix, coords: np.ndarray, s: np.ndarray,
                 z: np.ndarray, strata: np.ndarray, order: np.ndarray):
    """
    rows(ix): S, L of the cells ix, which are even[ix] * (S - L @ B) over the genes, all genes and all cells equally noisy; noise: variance of the genes over
    all cells, up to a factor; rmm: product of the transposed matrix of all cells with a block of columns; known: orthonormal programs (columns) that are
    explained already. Returns the scores A of the cells that make the new programs; a function that makes the programs out of rmm(A), or out of the part of
    it that is left without the cells `out`; and what was found (level, values and places).
    """
    n, n_genes = len(z), known.shape[0]
    group = np.unique(np.stack([strata, z]), axis=1, return_inverse=True)[1].ravel()
    H = sp.csr_matrix((np.ones(n), (np.arange(n), group)), shape=(n, int(group.max()) + 1))
    w = np.maximum(np.asarray(H.T @ (s * s)).ravel(), 1e-12)
    centre = lambda Y: Y - s[:, None] * (H @ (np.asarray(H.T @ (s[:, None] * Y)) / w[:, None]))  # noqa: E731
    M = (rmm(s[:, None] * H.toarray()) / w).T                                     # profile of every domain in every section
    # cells on the wrong side of a border are no structure: what tells domains apart counts as known
    by_domain = np.stack([M[np.unique(group[z == k])].mean(axis=0) for k in np.unique(z)])
    U, d, _ = np.linalg.svd(np.hstack([known, (by_domain - by_domain.mean(axis=0)).T / np.sqrt(n_genes)]), full_matrices=False)
    known = U[:, d > 1e-6 * float(d[0])]
    if known.shape[1] >= n_genes:
        return np.zeros((n, 0)), None, dict(level=0.0, best=[], places=[], hot=0)

    W = _two_steps(G0)
    spread = np.asarray(W.multiply(W).sum(axis=1)).ravel()
    asked = np.asarray(W.max(axis=1).todense()).ravel() < 0.5
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)

    def groups_of(most: int) -> list[np.ndarray]:
        o, part, _ = compact_groups(coords, strata, order, most)
        return [b[np.argsort(rank[b])] for b in np.split(o, 1 + np.flatnonzero((np.diff(part) != 0) | (np.diff(strata[o]) != 0)))]

    blocks, quarters, quarter = groups_of(BLOCK), groups_of(BLOCK // 4), np.empty(n, dtype=np.int64)
    for i, q in enumerate(quarters):
        quarter[q] = i
    crew = max(1, min(cores(), int(2e9 // (10.0 * BLOCK * n_genes))))
    tiles = [slice(a, min(a + 512, n_genes)) for a in range(0, n_genes, 512)]
    B_known, M_known, mine = B @ known, M @ known, threading.local()

    def room(name: str, m: int) -> np.ndarray:
        """Memory that a thread uses again and again."""
        a = getattr(mine, name, None)
        if a is None or len(a) < m:
            a = np.empty((m + m // 4, n_genes), dtype=np.float32)
            setattr(mine, name, a)
        return a[:m]

    def rest(ix: np.ndarray) -> np.ndarray:
        """The cells ix less what their domains and the known programs explain. The next call of the thread writes over it."""
        S, L = rows(ix)
        here, g = np.unique(group[ix], return_inverse=True)
        own = np.zeros((len(ix), len(here)))
        own[np.arange(len(ix)), g] = s[ix]
        L, D = np.hstack([even[ix, None] * L, own]), room("cells", len(ix))
        if sp.issparse(S):
            S = sp.csr_matrix(((S.data * np.repeat(even[ix], np.diff(S.indptr))).astype(np.float32), S.indices, S.indptr), shape=S.shape)
            S.toarray(out=D)
        else:
            S = even[ix, None] * S
            D[:] = S
        L = np.hstack([L, S @ known - L @ np.vstack([B_known, M_known[here]])]).astype(np.float32)
        D -= np.matmul(L, np.vstack([B, M[here], known.T]).astype(np.float32), out=room("explained", len(ix)))
        return D

    def around(b: np.ndarray) -> tuple[np.ndarray, sp.csr_matrix]:
        """The cells b and those that have a weight for them."""
        ix = np.unique(W[b].indices)
        ix = ix[np.argsort(rank[ix])]
        return ix, W[b][:, ix].astype(np.float32)

    some = np.array_split(order[np.linspace(0, n - 1, min(n, 2 * BLOCK)).astype(np.int64)], 2)
    res_energy = sum(share_out(lambda ix: float(np.sum(rest(ix) ** 2, dtype=np.float64)), some, crew))
    tot_energy = sum(map(len, some)) * float(noise.sum())
    if res_energy <= 1e-6 * max(tot_energy, 1e-300):
        return np.zeros((n, 0)), None, dict(level=0.0, best=[], places=[], hot=0)
    noise = (noise * (res_energy / max(tot_energy, 1e-300))).astype(np.float32)
    turns = -(-16 // len(quarters))

    def variance(Y: np.ndarray, Y2: np.ndarray, b: np.ndarray, genes: slice) -> np.ndarray:
        """Of the mean Y around the cells b, whose squares have the mean Y2: a gene is as noisy as it is here or in all of the tissue, whichever is more."""
        V = np.maximum(Y2 - Y * Y, noise[genes])
        V *= spread[b, None].astype(np.float32)
        return np.maximum(V, 1e-30, out=V)

    def look(i: int):
        b = blocks[i]
        ix, Wb = around(b)
        D, perms = rest(ix), [np.arange(len(ix))]
        for turn in range(turns):
            p, rng = np.empty(len(ix), dtype=np.int64), np.random.default_rng([6, 717, i, turn])
            for g in np.unique(group[ix]):
                q = np.flatnonzero(group[ix] == g)
                p[q] = rng.permutation(q)
            perms.append(p)
        T = np.zeros((len(perms), len(b)))
        for g in tiles:
            for t, p in zip(T, perms):
                E = D[p, g]
                Y = Wb @ E
                Y2 = Wb @ np.multiply(E, E, out=E)
                t += np.sum(np.maximum(Y * Y / variance(Y, Y2, b, g) - CUT, 0.0), axis=1, dtype=np.float64)
        T[:, ~asked[b]] = 0.0
        return T[0], np.concatenate([T[1:, quarter[b] == q].max(axis=1) for q in np.unique(quarter[b])])

    seen = share_out(look, list(range(len(blocks))), crew)
    T = np.empty(n)
    for b, (t, _) in zip(blocks, seen):
        T[b] = t
    level = _level(np.concatenate([c for _, c in seen]), len(quarters))
    info = dict(level=level, best=[], places=[], hot=int((T > level).sum()))
    hot = order[T[order] > level]
    hot = hot[np.argsort(-T[hot], kind="stable")][:512]
    if len(hot) == 0:
        return np.zeros((n, 0)), None, info

    Y, V = np.empty((len(hot), n_genes), dtype=np.float32), np.empty((len(hot), n_genes), dtype=np.float32)
    row = np.full(n, -1)
    row[hot] = np.arange(len(hot))
    for b in blocks:
        h = b[row[b] >= 0]
        if len(h):
            ix, Wh = around(h)
            D = rest(ix)
            Y[row[h]] = y = Wh @ D
            V[row[h]] = variance(y, Wh @ (D * D), h, slice(None))
    found, shares = [], []
    while len(found) < MOST:
        t = np.sum(np.maximum(Y * Y / V - CUT, 0.0), axis=1, dtype=np.float64)
        i = int(np.argmax(t))
        if not t[i] > level:
            break
        info["best"].append(round(float(t[i]), 1))
        info["places"].append(int(hot[i]))
        found.append(i)
        y = Y[i]
        shares.append(Y @ y / float(y @ y))                      # how much of this place there is in every other; nothing is left of it itself
        Y -= np.outer(shares[-1], y)

    A = centre(np.asarray(W[hot[found]].T.todense()))
    in_all = np.sum(A * A, axis=0)

    def programs(R: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
        R, profiles, P = R - known @ (known.T @ R), [], []
        for j, i in enumerate(found):
            y = R[:, j] - sum(share[i] * q for share, q in zip(shares, profiles))
            left = 1.0 if out is None else max(float(np.sum(A[~out, j] ** 2)) / in_all[j], 1e-12)
            weight = _not_noise(y * y / (left * V[i]))
            profiles.append(y)
            P.append(y * weight if weight.any() else y)
        return np.stack(P, axis=1)

    return A, programs, info
