"""What the gene test works with, the same on the processor and on a graphics card: arrays, and random walks over the cells at every length."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .canonical import compact_groups
from .solver import cores, share_out, to_card, torch


class Arrays:
    """Single-precision arrays, numpy or on a graphics card, and what the two name differently."""

    def __init__(self, gpu: bool):
        self.gpu = bool(gpu and torch is not None and torch.cuda.is_available())
        self.xp = torch if self.gpu else np
        self.float64 = self.xp.float64

    def put(self, a):
        if self.gpu:
            return to_card(a)
        return a.tocsr().astype(np.float32) if sp.issparse(a) else np.ascontiguousarray(a, dtype=np.float32)

    def index(self, a: np.ndarray):
        a = np.ascontiguousarray(a, dtype=np.int64)
        return torch.from_numpy(a).cuda() if self.gpu else a

    def get(self, a) -> np.ndarray:
        return a.to(torch.float64).cpu().numpy() if self.gpu else np.asarray(a, dtype=np.float64)

    def host(self, a) -> np.ndarray:
        """Row or column numbers as a numpy array."""
        return a.cpu().numpy() if self.gpu else np.asarray(a)

    def whole(self, a):
        return a.to(torch.int64) if self.gpu else a.astype(np.int64)

    def double(self, a):
        return a.to(torch.float64) if self.gpu else np.asarray(a, dtype=np.float64)

    def like(self, a, b):
        """a in the precision of b."""
        return a.to(b.dtype) if self.gpu else a.astype(b.dtype)

    def sums(self, a) -> np.ndarray:
        """Sums of the columns, in double precision."""
        return self.get(a.sum(0, dtype=self.float64))

    def from_top(self, a, k: int):
        """The k-th largest value of every column."""
        return torch.topk(a, k, dim=0).values[-1] if self.gpu else np.partition(a, len(a) - k, axis=0)[len(a) - k]

    def by_blocks(self, task, n: int, columns: int, width: int | None = None) -> list:
        """
        [task(a, b)] for blocks a..b of the columns of arrays with n rows: one after the other on a card, on all cores of the processor, and never more
        than 2^26 numbers of an array at a time.
        """
        crew = 1 if self.gpu else int(np.clip(2 ** 24 // n, 1, cores()))
        width = width or int(np.clip(2 ** 26 // (n * crew), 4, 256 if self.gpu else np.clip(-(-columns // crew), 4, 64)))
        return share_out(lambda a: task(a, min(columns, a + width)), list(range(0, columns, width)), crew)


class Level:
    """
    Random walks between groups of at most `cells` neighbours (1: the cells themselves). A step goes to the group itself or to one it touches, with
    chances in proportion to their cells, so every cell counts the same.

    means(F): the mean of a field in every group, in units of what it varies by if the cells vary by 1. squares(F): the mean of squares or variances.
    walk(Y, k): such means after k steps, times the square root of the number of cells, so that squares sum over cells; or the transpose of that.
    """

    def __init__(self, arrays: Arrays, dec, piece: np.ndarray, within: np.ndarray, cells: int):
        """piece: pieces of tissue; within: larger groups that are to be divided."""
        n = dec.N
        if cells > 1:
            o, part, _ = compact_groups(dec.coords, within, np.arange(n), cells)
            self.group = np.empty(n, dtype=np.int64)
            self.group[o] = np.cumsum(np.r_[0, (np.diff(within[o]) != 0) | (np.diff(part) != 0)])
        else:
            self.group = np.arange(n)
        self.size = np.bincount(self.group).astype(np.float64)
        self.n, first = len(self.size), np.unique(self.group, return_index=True)[1]
        P = sp.csr_matrix((np.ones(n), (self.group, np.arange(n))), shape=(self.n, n))
        self._sums = arrays.put(P) if cells > 1 else None
        self.coords, self.codes = (P @ dec.coords) / self.size[:, None], dec.sample_codes[first]
        u, v = (self.group[dec.edges[:, i]] for i in (0, 1))
        A = sp.csr_matrix((np.ones(2 * len(u)), (np.r_[u, v], np.r_[v, u])), shape=(self.n, self.n)) + sp.identity(self.n, format="csr")
        A.data[:] = 1.0
        root = sp.diags(np.sqrt(self.size))
        H, inverse = (root @ A @ root).tocsr(), sp.diags(1.0 / np.asarray(A @ self.size).ravel())
        self.step, self.touched = (inverse @ H).tocsr(), np.diff(A.tocsr().indptr)          # touched: groups in reach of one step
        self.a, self._root = arrays, arrays.put(np.sqrt(self.size)[:, None])
        self._steps = {k: (arrays.put(S), arrays.put(S.T)) for k, S in ((1, self.step), (2, self.step @ self.step))}          # and their transposes
        # the mean of every piece of tissue, as a projection
        of = piece[first]
        whole = np.bincount(of, self.size)
        self._share = arrays.put(sp.csr_matrix((np.sqrt(self.size) / whole[of], (of, np.arange(self.n))), shape=(len(whole), self.n)))
        self._piece = arrays.index(of)

    def means(self, F):
        return F if self._sums is None else (self._sums @ F) / self._root

    def squares(self, F):
        return F if self._sums is None else (self._sums @ F) / self._root ** 2

    def walk(self, Y, steps: int, transposed: bool = False):
        for k in steps // 2 * [2] + steps % 2 * [1]:
            Y = self._steps[k][transposed] @ Y
        return Y

    def spread(self, V, steps: int):
        """The mean of a value of the groups at the end of the walks."""
        return self.walk(V * self._root, steps) / self._root

    def centre(self, Y):
        """Without the mean of every piece of tissue."""
        return Y - self._root * (self._share @ Y)[self._piece]

    def ends(self, places: np.ndarray, steps: int) -> sp.csr_matrix:
        """Where walks from some places end (places x groups)."""
        W = self.step[places]
        for _ in range(steps - 1):
            W = W @ self.step
        return W.tocsr()
