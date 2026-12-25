import numpy as np
from solstice import SpatialComplex, find_signaling


def test_ccc_unqueried_and_triplet_scale_invariance():
    """Targeted find_signaling p_val is exact-invariant to unqueried-gene rescaling and 1e-6..1e+6 rescaling of L, R, or T; w_het is also exact-invariant to additive R shifts."""
    rng = np.random.default_rng(501)
    side = 25
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    N, G = len(c), 80
    dec = SpatialComplex(c, device="cpu", seed=0)
    dom = (c[:, 0] >= side / 2.0).astype(np.int64)
    L_sig = np.maximum(np.exp(-((c[:, 0] - 8.0) ** 2 + (c[:, 1] - 12.0) ** 2) / 18.0) + rng.normal(0.0, 0.08, N), 0.0)
    u_L = dec.solve_resolvent(L_sig, lam=2.0 * dec.h0)
    R_var = np.maximum(rng.normal(1.0, 0.8, N), 0.0)
    R_dom_con = np.where(dom == 1, 2.4, 0.0) + rng.normal(0.0, 0.01, N)
    hyp = np.exp(-((c[:, 0] - 16.0) ** 2 + (c[:, 1] - 12.0) ** 2) / 30.0)

    X = rng.normal(0.0, 0.5, (N, G)).astype(np.float64)
    X[:, 0] = L_sig
    X[:, 1] = R_var
    X[:, 2] = R_dom_con
    X[:, 3] = 1.5 * R_var * u_L + 0.3 * hyp + rng.normal(0.0, 0.2, N)
    X[:, 4] = 1.5 * R_dom_con * u_L + rng.normal(0.0, 0.2, N)
    X[:, 5] = 2.0 * hyp + rng.normal(0.0, 0.25, N)
    pairs = [(0, 1, [3]), (0, 2, [4]), (0, 1, [5]), (0, 2, [5])]

    r0 = find_signaling(dec, X, dom, lr_pairs=pairs, seed=0)
    p0 = r0.table["p_val"].to_numpy()
    w0 = r0.table["w_het"].to_numpy()
    assert p0[0] < 0.05 and p0[1] < 0.05 and p0[2] > 0.05 and p0[3] > 0.05

    # 1. Rescaling 70 unqueried genes by 1e4 must produce zero p-value or w_het drift!
    Xu = X.copy()
    Xu[:, 10:] *= 1e4
    ru = find_signaling(dec, Xu, dom, lr_pairs=pairs, seed=0)
    assert float(np.max(np.abs(ru.table["p_val"].to_numpy() - p0))) < 1e-8
    assert float(np.max(np.abs(ru.table["w_het"].to_numpy() - w0))) < 1e-12

    # 2. Rescaling L, R, or T across 1e-6..1e+6 must produce zero p-value or w_het drift!
    for cols in ([0], [1, 2], [3, 4, 5]):
        for sc in (1e-6, 1e-3, 1e3, 1e6):
            Xs = X.copy()
            Xs[:, cols] *= sc
            rs = find_signaling(dec, Xs, dom, lr_pairs=pairs, seed=0).table
            assert float(np.max(np.abs(rs["p_val"].to_numpy() - p0))) < 1e-8
            assert float(np.max(np.abs(rs["w_het"].to_numpy() - w0))) < 1e-12

    # 3. Additive shifts to R leave ANOVA w_het exact-invariant, and keep varying-R p_val exact-invariant!
    X_add = X.copy()
    X_add[:, [1, 2]] += 5.0
    t_add = find_signaling(dec, X_add, dom, lr_pairs=pairs, seed=0).table
    assert float(np.max(np.abs(t_add["w_het"].to_numpy() - w0))) < 1e-12
    assert float(np.max(np.abs(t_add["p_val"].to_numpy()[[0, 2]] - p0[[0, 2]]))) < 1e-8


def test_ccc_domain_marker_sender_abundance_null():
    """Domain-marker receptors with 10%-70% within-domain variance must not fire on sender-abundance nulls (Channel 2 stays off)."""
    rng = np.random.default_rng(601)
    side = 30
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    N = len(c)
    dec = SpatialComplex(c, device="cpu", seed=0)
    dom = (c[:, 0] >= side / 2.0).astype(np.int64)
    # Sender-abundance-confounded ligand & target (target follows ligand field, NO receptor effect)
    L_src = np.exp(-((c[:, 0] - 10.0) ** 2 + (c[:, 1] - 15.0) ** 2) / 20.0)
    u_L = dec.solve_resolvent(L_src, lam=2.0 * dec.h0)
    dom_step = (dom == 1).astype(np.float64)
    dom_step = (dom_step - dom_step.mean()) / dom_step.std()

    tot_p05, tot_q05 = 0, 0
    for share in (0.1, 0.3, 0.5, 0.7):
        cols = [L_src + rng.normal(0.0, 0.05, N)]
        pairs = []
        for j in range(10):
            w_noise = rng.normal(0.0, 1.0, N)
            for k in (0, 1):
                m = dom == k
                w_noise[m] -= w_noise[m].mean()
            w_noise /= w_noise.std()
            R = np.sqrt(1.0 - share) * dom_step + np.sqrt(share) * w_noise
            R = R - R.min()
            T_null = 1.5 * u_L + rng.normal(0.0, 0.4, N)
            r_idx = len(cols)
            cols.append(R)
            t_idx = len(cols)
            cols.append(T_null)
            pairs.append((0, r_idx, [t_idx]))
        X = np.column_stack(cols)
        res = find_signaling(dec, X, dom, lr_pairs=pairs, seed=0)
        tot_p05 += int((res.table["p_val"] < 0.05).sum())
        tot_q05 += int((res.table["q_val"] < 0.05).sum())
    assert tot_q05 <= 1 and tot_p05 <= 6, f"Domain-marker sender-abundance null inflated: p05={tot_p05}/40, q05={tot_q05}/40"


def test_ccc_broader_hill_lookalike_trap_domain_marker():
    """A broader spatial hill around the ligand source must not trigger false signaling for a domain-marker receptor."""
    rng = np.random.default_rng(602)
    side = 30
    gx, gy = np.meshgrid(np.arange(float(side)), np.arange(float(side)))
    c = np.column_stack([gx.ravel(), gy.ravel()]) + rng.normal(0.0, 0.05, (side * side, 2))
    N = len(c)
    dec = SpatialComplex(c, device="cpu", seed=0)
    dom = (c[:, 0] >= side / 2.0).astype(np.int64)
    r2 = (c[:, 0] - 11.0) ** 2 + (c[:, 1] - 15.0) ** 2
    L_src = np.exp(-r2 / 14.0) + rng.normal(0.0, 0.05, N)
    broad_hill = np.exp(-r2 / 70.0)
    broad_hill = (broad_hill - broad_hill.mean()) / broad_hill.std()
    dom_step = (dom == 1).astype(np.float64)
    dom_step = (dom_step - dom_step.mean()) / dom_step.std()

    cols = [np.maximum(L_src, 0.0)]
    pairs = []
    for j in range(12):
        w_noise = rng.normal(0.0, 1.0, N)
        for k in (0, 1):
            m = dom == k
            w_noise[m] -= w_noise[m].mean()
        w_noise /= w_noise.std()
        R = np.sqrt(0.6) * dom_step + np.sqrt(0.4) * w_noise
        R = R - R.min()
        T_trap = 1.5 * broad_hill + rng.normal(0.0, 0.5, N)
        r_idx = len(cols)
        cols.append(R)
        t_idx = len(cols)
        cols.append(T_trap)
        pairs.append((0, r_idx, [t_idx]))
    X = np.column_stack(cols)
    res = find_signaling(dec, X, dom, lr_pairs=pairs, seed=0)
    assert int((res.table["q_val"] < 0.05).sum()) == 0, f"Broader-hill trap fired: {res.table[['p_val', 'q_val']]}" 
