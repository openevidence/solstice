"""
Depth-free residuals for binary (0/1) input.

A cell's detections depend on its size, which goes with its type, and on how well its place was captured. Under the null only
capture varies in space, so the place average of ANY function of a cell's own data is a function of local capture alone. Take the
cell's own depth a_i (the row effect that matches its number of detected genes) and the saturation curves

    b_k(i) = 1 - exp(-kappa_k a_i),   kappa_k in half octaves, from "in proportion" for the deepest cell to "saturated" for the shallowest.

The response of a gene to capture is a non-negative mixture of such curves, so the residual

    r_ig = B_ig - c_g0 - sum_k c_gk b_k(i),   all c >= 0,

averages to zero at every place, whatever the mixture of cell sizes, and follows sharp capture edges because a_i belongs to the cell
itself. The weights are learned from differences between places only (two-stage least squares; instruments = the neighbours'
curves, the cell itself left out), so neither cell size nor noise enters them, and they shrink towards the single curve that
matches the gene's detection rate by the amount of noise in the first stage. Non-negative weights cannot turn a depth curve into
an arbitrary map, so the marker genes of a domain are not absorbed.

Limit: averaged over a place, a curve of own depth is smeared over the spread of cell sizes. If types differ eightfold in RNA content
on a tenfold depth gradient, some genes respond more sharply than any mixture of these curves, and a small depth signal remains.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp


def _nnls(gram: np.ndarray, rhs: np.ndarray, start: np.ndarray, sweeps: int = 1000) -> np.ndarray:
    """min w'Gw - 2 w'y with w >= 0 for many y at once, by coordinate descent."""
    w, d = np.maximum(start, 0.0), np.maximum(np.diag(gram), 1e-300)
    for _ in range(sweeps):
        w0 = w.copy()
        for k in range(len(d)):
            w[k] = np.maximum(w[k] + (rhs[k] - gram[k] @ w) / d[k], 0.0)
        if np.max(np.abs(w - w0)) <= 1e-7 * max(np.max(np.abs(w)), 1e-300):
            break
    return w


class DepthCurves:
    """Saturation curves of every cell's own depth and, after fit(), their weights for every gene."""

    def __init__(self, depth: np.ndarray, rate: np.ndarray, train_rows: np.ndarray | None = None):
        a = np.asarray(depth, dtype=np.float64)
        tr = np.arange(len(a)) if train_rows is None else np.asarray(train_rows, dtype=np.int64)
        a_tr = a[tr] if len(tr) > 0 else a
        ok_tr = np.isfinite(a_tr) & (a_tr > 0)
        max_tr = float(a_tr[ok_tr].max()) if ok_tr.any() else 1.0
        ok = np.isfinite(a) & (a > 0)
        a = np.where(ok, a, np.where(np.isfinite(a), 0.0, max_tr))
        mean_tr = float(a[tr].mean()) if len(tr) > 0 else float(a.mean())
        a = a / max(mean_tr, 1e-300)
        pos = a[tr][a[tr] > 0] if len(tr) > 0 else a[a > 0]
        if pos.size == 0:
            lo, hi = -3, 3
        else:
            lo = int(np.floor(-3.0 - np.log2(pos.max())))                   # 1/8 at the deepest cell: still in proportion
            hi = int(np.ceil(3.0 - np.log2(np.quantile(pos, 0.01))))        # 8 at a very shallow cell: saturated
            if hi < lo + 1:
                hi = lo + 1
        step = 0.5
        self.kappa = 2.0 ** np.arange(lo, hi + 0.5 * step, step)
        self.M = np.column_stack([np.ones(len(a)), -np.expm1(-np.outer(a, self.kappa))])
        self.rate = f = np.asarray(rate, dtype=np.float64)
        a_ref = a[tr] if len(tr) > 0 else a
        M_ref_mean = self.M[tr].mean(0) if len(tr) > 0 else self.M.mean(0)
        # default: the one curve with the gene's detection rate, written as a mixture of the two curves around it
        g = np.arange(lo - 12, hi + 4, 1.0 / 8.0)
        m = np.maximum.accumulate((-np.expm1(-np.outer(a_ref, 2.0**g))).mean(0))
        t = (np.interp(f, m, g) - lo) / step
        i = np.clip(np.floor(t).astype(int), 0, len(self.kappa) - 2)
        w = np.clip(t - i, 0.0, 1.0)
        j = np.arange(len(f))
        C0 = np.zeros((len(self.kappa) + 1, len(f)))
        C0[1 + i, j] = 1.0 - w
        C0[2 + i, j] += w
        self.default = C0 * (f / np.maximum(M_ref_mean @ C0, 1e-12))
        self.C = self.default

    def fit(self, B: sp.csr_matrix, W: sp.csr_matrix, rows: np.ndarray | None = None) -> "DepthCurves":
        """B cells by genes in {0, 1}; W non-negative neighbour weights without the cell itself; only cells in `rows` are used."""
        out = object.__new__(DepthCurves)
        out.__dict__.update(self.__dict__)
        rows = np.arange(len(self.M)) if rows is None else np.asarray(rows)
        if len(rows) < 2:
            return out
        M, Br = self.M[rows], B[rows].astype(np.float64)
        Wr = W[rows][:, rows].tocsr()
        s = np.asarray(Wr.sum(1)).ravel()
        Z = np.asarray(Wr @ M[:, 1:]) / np.maximum(s, 1e-12)[:, None]
        Z = np.where(s[:, None] > 0, Z, M[:, 1:].mean(0))
        Z = np.column_stack([np.ones(len(rows)), Z / np.maximum(M[:, 1:].mean(0), 1e-12) - 1.0])
        first = np.linalg.pinv(Z.T @ Z, hermitian=True, rcond=1e-10) @ (Z.T @ M)
        Mh = Z @ first                                                      # the part of the curves that places explain
        q = M.shape[1]
        noise = q * ((M - Mh).T @ (M - Mh)) / max(len(rows) - q, 1)         # what chance alone puts into Mh'Mh
        G = Mh.T @ Mh
        out.C = _nnls(
            G + noise + 1e-10 * np.trace(G) / q * np.eye(q), first.T @ np.asarray(Br.T @ Z).T + noise @ self.default, self.default
        )
        return out

    def predicted(self, rows, cols) -> np.ndarray:
        return np.clip(self.M[rows] @ self.C[:, cols], 0.0, 1.0)

    def residual(self, B_block: np.ndarray, rows, cols) -> np.ndarray:
        return B_block - self.M[rows] @ self.C[:, cols]
