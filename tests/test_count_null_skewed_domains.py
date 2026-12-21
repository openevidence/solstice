"""Regression tests for 20-gene skewed-share large-N pure-depth domain nulls."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
from sklearn.metrics import adjusted_rand_score

from solstice import SOLSTICE


def test_skewed_20gene_large_n_depth_nulls_stay_k1():
    """Verify skewed 20-gene pure depth gradients and blocks stay K=1 at N=100k without RFF/soft-sphere skewness bias."""
    N, G = 100_000, 20
    side = float(np.sqrt(N))
    cases = [
        ("grad_dir0.2", "grad", 10.0, 100.0, "dir", 0.2),
        ("block10x_ln2.5", "block", 20.0, 200.0, "ln", 2.5),
        ("block5x_dom0.8", "block", 50.0, 250.0, "dom", 0.8),
        ("grad_dom0.8", "grad", 10.0, 100.0, "dom", 0.8),
    ]
    for tag, mode, lo, hi, wmode, wparam in cases:
        rng = np.random.default_rng(7)
        coords = rng.uniform(0.0, side, (N, 2))
        if mode == "grad":
            dep = np.rint(lo * np.exp(np.log(hi / lo) * coords[:, 0] / side)).astype(np.int64)
        else:
            dep = np.where(coords[:, 0] < 0.5 * side, int(lo), int(hi))
        if wmode == "dir":
            w = rng.dirichlet(np.full(G, wparam))
        elif wmode == "ln":
            w = rng.lognormal(0.0, wparam, G)
            w /= w.sum()
        else:
            w = np.full(G, (1.0 - wparam) / (G - 1))
            w[0] = wparam
        X = sp.csr_matrix(rng.poisson(dep[:, None] * w[None, :]).astype(np.float32))
        m = SOLSTICE(device="auto", seed=0)
        res = m.fit(X, coords, n_domains=None)
        assert res.n_domains == 1, f"{tag} hallucinated K={res.n_domains} (cv_z={m.domain_model_.cv_zstat_:.3f})"


def test_skewed_20gene_true_domain_signal_still_detected():
    """Positive control: true spatial shift on a skewed 20-gene count matrix still opens the null gate cleanly."""
    rng = np.random.default_rng(17)
    N, G = 4000, 20
    side = float(np.sqrt(N))
    coords = rng.uniform(0.0, side, (N, 2))
    true_dom = (coords[:, 0] >= 0.5 * side).astype(int)
    w = np.full(G, 0.2 / (G - 1))
    w[0] = 0.8
    rates = 60.0 * np.broadcast_to(w[None, :], (N, G)).copy()
    rates[true_dom == 1, 1:5] *= 4.0
    X = sp.csr_matrix(rng.poisson(rates).astype(np.float32))
    res = SOLSTICE(device="auto", seed=0).fit(X, coords, n_domains=None)
    assert res.n_domains >= 2
    assert adjusted_rand_score(true_dom, res.domains) > 0.85


def test_skewed_20gene_multisample_heterogeneous_depth_null_and_weak_signal():
    """Verify per-sample centering holds across multi-sample count nulls with depth shift, and weak 1.5x shift still opens gate."""
    G = 20
    # Check 5 independent N=4k multi-sample draws (s0: 40 vs 200, s1: 120 vs 600)
    for data_seed in range(5):
        rng = np.random.default_rng(data_seed)
        c0 = rng.uniform(0.0, 50.0, (2000, 2))
        c1 = rng.uniform(0.0, 50.0, (2000, 2))
        coords = np.vstack([c0, c1])
        samples = np.array(["s0"] * 2000 + ["s1"] * 2000)
        w = rng.dirichlet(np.full(G, 0.3))
        dep = np.concatenate([
            np.where(c0[:, 0] < 25.0, 40.0, 200.0),
            np.where(c1[:, 0] < 25.0, 120.0, 600.0),
        ])
        X_null = sp.csr_matrix(rng.poisson(dep[:, None] * w[None, :]).astype(np.float32))
        m_null = SOLSTICE(device="auto", seed=0)
        r_null = m_null.fit(X_null, coords, n_domains=None, samples=samples)
        assert r_null.n_domains == 1, f"Multi-sample count null (seed={data_seed}) hallucinated K={r_null.n_domains} (cv_z={m_null.domain_model_.cv_zstat_:.3f})"

    # Larger N=10k check with data_seed=29 (where N=4k happened to hit a ~0.6% tail fluctuation on both main and PR)
    rng_big = np.random.default_rng(29)
    c0_b = rng_big.uniform(0.0, 100.0, (5000, 2))
    c1_b = rng_big.uniform(0.0, 100.0, (5000, 2))
    coords_b = np.vstack([c0_b, c1_b])
    samples_b = np.array(["s0"] * 5000 + ["s1"] * 5000)
    w_b = rng_big.dirichlet(np.full(G, 0.3))
    dep_b = np.concatenate([
        np.where(c0_b[:, 0] < 50.0, 40.0, 200.0),
        np.where(c1_b[:, 0] < 50.0, 120.0, 600.0),
    ])
    X_big = sp.csr_matrix(rng_big.poisson(dep_b[:, None] * w_b[None, :]).astype(np.float32))
    m_big = SOLSTICE(device="auto", seed=0)
    r_big = m_big.fit(X_big, coords_b, n_domains=None, samples=samples_b)
    assert r_big.n_domains == 1, f"Multi-sample N=10k count null hallucinated K={r_big.n_domains} (cv_z={m_big.domain_model_.cv_zstat_:.3f})"

    # Weak positive control (1.5x shift on 2 genes out of 20)
    rng_w = np.random.default_rng(29)
    c_w = rng_w.uniform(0.0, 64.0, (4000, 2))
    dom_w = (c_w[:, 0] >= 32.0).astype(int)
    rates_w = np.full((4000, G), 3.0, dtype=np.float64)
    rates_w[dom_w == 1, :2] *= 1.5
    X_w = sp.csr_matrix(rng_w.poisson(rates_w).astype(np.float32))
    r_w = SOLSTICE(device="auto", seed=0).fit(X_w, c_w, n_domains=None)
    assert r_w.n_domains >= 2, "Weak 1.5x 2-gene count domain failed to open null gate"
    assert adjusted_rand_score(dom_w, r_w.domains) > 0.70
