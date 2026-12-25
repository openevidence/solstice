"""
Hot spots: places around which a gene is higher than chance would ever make it.

A place is the end of a short random walk around a cell, its value the mean of the gene there, the cell itself left out. An approximate law finds the
best place, an exact one judges it: cells trade places with cells like them, and the saddlepoint formula gives the tail to a few percent. That law needs
no model of the counts, only the values and the weights around the place. p = number of places x chance of the best one.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from scipy.special import erfcx

VALUES = np.linspace(0.0, 1.0, 64) ** 2                          # histogram of the values of a gene, between its smallest and its largest
WEIGHTS = np.r_[0.0, 0.9 ** np.arange(45, -1, -1)]               # histogram of the weights around a place, in units of the largest


def like_cells(depth: np.ndarray, sections: list[slice]) -> np.ndarray:
    """Class of every cell inside its sample: n^(1/4) classes of about equally many cells of like depth; cells of the same depth are in one class."""
    cls = np.empty(len(depth), dtype=np.int64)
    for cells in sections:
        d = np.round(depth[cells] / max(float(np.abs(depth[cells]).max()), 1e-300), 10)
        n = len(d)
        less = np.searchsorted(np.sort(d), d)
        cls[cells] = np.unique(less * int(np.ceil(n ** 0.25)) // n, return_inverse=True)[1].ravel()
    return cls


def _split(x: np.ndarray, nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower neighbour of x on a growing grid, and the share of x that goes to the upper one so that the mean is kept (the tail is never too light)."""
    i = np.clip(np.searchsorted(nodes, x, side="right") - 1, 0, len(nodes) - 2)
    return i, np.clip((x - nodes[i]) / (nodes[i + 1] - nodes[i]), 0.0, 1.0)


class HotSpots:
    """
    The test for walks of some lengths. own, rest: for every length the weight of a cell in its own neighbourhood and the sum of the squares of the other
    weights; cls: which cells trade places (class inside the sample).
    """

    def __init__(self, arrays, cells, lengths: dict[int, tuple[np.ndarray, np.ndarray]], sections: list[slice], cls: np.ndarray):
        self.a, self.cells, self.cls, self.n_classes = arrays, cells, cls, int(cls.max()) + 1
        self.group = arrays.index(cells.codes * self.n_classes + cls)
        self.sections = sections
        inside = np.zeros((cells.n, self.n_classes))
        inside[np.arange(cells.n), cls] = 1.0
        inside, self.lengths = arrays.put(inside), []
        for steps, (own, rest) in lengths.items():
            # a place is a cell whose neighbours weigh more than it does itself; the others are worth so many equal cells
            place = own < 0.5
            others = np.where(place, 1.0 - own, 1.0)
            equal_cells = np.where(place, others ** 2 / np.maximum(rest, 1e-300), 0.0)
            own_, others_ = arrays.put(own[:, None]), arrays.put(others[:, None])
            mix = ((cells.walk(inside, steps) - own_ * inside) / others_).clip(0.0)              # classes of a neighbourhood
            self.lengths.append((steps, np.bincount(cells.codes[place], minlength=len(sections)), own_, others_, arrays.put(equal_cells[:, None]), mix))

    def __call__(self, U, measured: np.ndarray, balanced: bool) -> np.ndarray:
        """
        p-value of the best place of every gene for every length (lengths x genes). U: values, cells x genes; measured: samples x genes, 1 where a gene can
        be tested; balanced: values with mean 0 at every place without a pattern. Otherwise a place is expected to have the mean of its classes.
        """
        xp, g = self.a.xp, U.shape[1]
        law = _Exchange(self.a, U, self.group, len(self.sections), self.n_classes, balanced)
        skewness = (xp.abs(U) ** 3).sum(0) / (U * U).sum(0).clip(1e-30)
        out, around, done = [], U, 0
        for steps, places, own, others, equal_cells, mix in self.lengths:
            around, done = self.cells.walk(around, steps - done), steps
            # Fast law for the choice: the mean of so many equal cells, whose values are scaled Poisson with the variance and the skewness of the gene.
            t, V = (around - own * U) / others, xp.zeros_like(U)
            for i, part in enumerate(self.sections):
                t[part] -= mix[part] @ law.mean[i]
                V[part] = mix[part] @ law.variance[i]
            V = V.clip(1e-12)
            u = t.clip(0.0) * skewness / V
            best = self.a.host(xp.argmax(equal_cells * V * ((1.0 + u) * xp.log1p(u) - u), 0))
            # The exact weights around the best places
            W = self.cells.ends(best, steps).tocoo()
            gene, cell, w = W.row.astype(np.int64), W.col.astype(np.int64), W.data * (W.col != best[W.row])
            w = w / np.maximum(np.bincount(gene, w, g), 1e-300)[gene]
            largest = np.maximum(sp.csr_matrix((w, (gene, cell)), shape=W.shape).max(axis=1).toarray().ravel(), 1e-300)
            i, up = _split(w / largest[gene], WEIGHTS)
            shape = (g, self.n_classes, len(WEIGHTS))
            node, size = (gene * self.n_classes + self.cls[cell]) * len(WEIGHTS) + i, int(np.prod(shape))
            count = (np.bincount(node, (1.0 - up), size) + np.bincount(node + 1, up, size)).reshape(shape)
            value = np.bincount(gene, w * self.a.get(U[self.a.index(cell), self.a.index(gene)]), g)
            chance = law.tail(value, largest, count, self.cells.codes[best])
            out.append(np.where(measured.any(axis=0), np.minimum(0.95, (places @ measured) * chance), 0.95))
        return np.stack(out)


class _Exchange:
    """The values of every gene in every class, as histograms that keep their means, and the tail of weighted means of exchanged cells."""

    def __init__(self, arrays, U, group, n_samples: int, n_classes: int, balanced: bool):
        self.a, xp, g, B = arrays, arrays.xp, U.shape[1], len(VALUES)
        low, high = xp.amin(U, 0), xp.amax(U, 0)
        grid = arrays.put(VALUES)
        y = ((U - low) / (high - low).clip(1e-30)).clip(0.0, 1.0)
        b = arrays.whole((y ** 0.5 * (B - 1)).clip(0, B - 2))
        up = ((y - grid[b]) / (grid[b + 1] - grid[b])).clip(0.0, 1.0)
        at = ((group[:, None] * g + arrays.index(np.arange(g))[None]) * B + b).reshape(-1)
        size = n_samples * n_classes * g * B
        count = arrays.double(xp.bincount(at, (1.0 - up).reshape(-1), size) + xp.bincount(at + 1, up.reshape(-1), size)).reshape(n_samples, n_classes, g, B)
        self.share = count / count.sum(3)[..., None].clip(1e-30)                                # samples x classes x genes x values
        self.high, self.below = arrays.double(high), arrays.double(high - low)[:, None] * (arrays.double(grid) - 1.0)[None]          # values: high + below
        mean = (self.share * self.below).sum(3)
        variance = ((self.share * self.below ** 2).sum(3) - mean ** 2).clip(0.0)
        mean = mean + self.high
        # Balanced values: cells of like depth differ between places (small ones where capture is good, large ones where it is poor). What the mean of a
        # class is not zero by cancels between the classes of a place; it counts as noise.
        self.extra = mean * float(balanced)                                                     # samples x classes x genes
        self.mean, self.variance = arrays.like(mean - self.extra, U), arrays.like(variance + self.extra ** 2, U)

    def tail(self, value: np.ndarray, largest: np.ndarray, count: np.ndarray, sample: np.ndarray) -> np.ndarray:
        """
        Chance that exchanged cells give at least such a mean, one place per gene. largest: the largest weight there; count: how many cells there are
        of every class and weight (genes x classes x WEIGHTS); sample: that of the place.
        """
        a, xp, gene = self.a, self.a.xp, self.a.index(np.arange(len(value)))
        put = lambda v: a.double(a.put(v))  # noqa: E731
        share, extra = self.share[a.index(sample), :, gene], self.extra[a.index(sample), :, gene]              # genes x classes (x values)
        below, n, w = self.below, put(count), put(largest)[:, None] * put(WEIGHTS)[None]
        noise = ((n * w[:, None] ** 2).sum(2) * extra ** 2).sum(1)
        t = put(value - a.get(self.high)) + ((n * w[:, None]).sum(2) * extra).sum(1)

        def law(s):          # cumulant generating function of the mean, less the largest value, and its first two derivatives
            e = xp.exp((s[:, None] * w)[:, :, None] * below[:, None, :])                         # genes x weights x values
            m0, m1, m2 = (share @ xp.swapaxes(e * below[:, None, :] ** i, 1, 2) for i in range(3))              # genes x classes x weights
            m0 = m0.clip(1e-300)
            m1, m2 = m1 / m0, m2 / m0
            K, K1, K2 = (n * xp.log(m0)).sum((1, 2)), (n * w[:, None] * m1).sum((1, 2)), (n * w[:, None] ** 2 * (m2 - m1 ** 2)).sum((1, 2))
            return K + 0.5 * noise * s ** 2, K1 + noise * s, (K2 + noise).clip(1e-300)

        _, mean, var = law(xp.zeros_like(t))
        more = t > mean
        low, up, s = xp.zeros_like(t), xp.full_like(t, np.inf), ((t - mean) / var).clip(0.0)
        last = xp.full_like(t, np.inf)
        for _ in range(100):          # Newton's method, and halves wherever its steps do not shrink
            K, K1, K2 = law(s)
            done = (xp.abs(K1 - t) <= 1e-5 * (t - mean)) | ~more
            if bool(done.all()):
                break
            low, up = xp.where(K1 > t, low, s), xp.where(K1 > t, s, up)
            step = (t - K1) / K2
            newton = (s + step > low) & (s + step < up) & (xp.abs(step) < 0.5 * last)
            new = xp.where(done, s, xp.where(newton, s + step, xp.where(xp.isinf(up), 2.0 * s, 0.5 * (low + up))))
            s, last = new, xp.abs(new - s)
        else:
            K, _, K2 = law(s)
        r, q = np.sqrt(np.maximum(2.0 * a.get(s * t - K), 1e-12)), np.maximum(a.get(s * K2 ** 0.5), 1e-12)
        # Lugannani and Rice, between the simplest saddlepoint formula and Chernoff's bound (exact if the mean is the largest there can be)
        b = 0.5 * erfcx(r / np.sqrt(2.0)) + (1.0 / q - 1.0 / r) / np.sqrt(2.0 * np.pi)
        P = np.exp(-0.5 * r ** 2) * np.clip(b, 0.5 * erfcx(q / np.sqrt(2.0)), 1.0)
        return np.where(a.get(more) > 0.5, np.where(r > 1e-3, P, 0.5), 1.0)
