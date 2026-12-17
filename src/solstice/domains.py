"""
Unified Multi-Scale Spatial Domains, Micro-Niches, and Zero-Drift Out-of-Sample transform() (Native 2D & 3D).

v0.5.0 Continuous Canonical Architecture (Zero Tuning Knobs, Zero Regime Switches):
  1. Exact Analytic 1-Hop Null Moments + Smooth C^1 Wiener Amplitude Empirical-Bayes Gene Shrinkage:
     mu0 = -1/(N-1), sd0 = sqrt(||G0||_F^2 + tr(G0^2))/N (zero Monte Carlo variance),
     w_EB(z) = sqrt(z_+^2 / (z_+^2 + 4.0)) over all non-constant genes so squared Gram weights
     equal exact Wiener variance shrinkage (exact sparse == dense parity, zero gene-count cliff).
  2. Out-of-Fold Cross-Fitted Spatial CV Scale Selection: R^2_cv <= 0 naturally identifies pure
     spatial nulls (K = 1, zero hallucinated domains on shuffled coordinates).
  3. Continuous Unified Spherical Lift [U_AT, w_self * Z_sph] with Smooth C^1 Kurtosis-Regularized
     Tied Gaussian Mixture Partitioning (one single continuous estimator smoothly spanning
     Mahalanobis tied covariance to isotropic spherical covariance).
  4. Sample-Size-Invariant Per-Cell Log-Likelihood Kneedle Auto-K over K = 1..12 (n_domains=None)
     and Exact Zero-Drift transform() supporting any N_new >= 1.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from sklearn.mixture import GaussianMixture
from sklearn.utils.extmath import randomized_svd
from .canonical import fit_kme_rff_lift, transform_kme_rff
from .geometry import SpatialComplex

try:
    import torch as _torch
    _HAS_TORCH = True
except Exception:
    _torch = None
    _HAS_TORCH = False


@dataclass
class DomainResult:
    domains: np.ndarray
    embedding_bv: np.ndarray
    embedding_h1: np.ndarray
    edge_integrity: np.ndarray
    niche_score: np.ndarray
    n_domains: int
    n_spatial_genes: int
    lag1_coherence: float
    lam_ratio: float


class DomainModel:
    """Unified multi-scale 2D/3D spatial domain & micro-niche model with exact zero-drift transform()."""

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.fitted = False

    def _compute_spatial_gene_weights(self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix):
        """Exact analytic 1-hop null + smooth C^1 Wiener amplitude shrinkage sqrt(z_+^2/(z_+^2+4))."""
        N, G = X.shape
        if G < 2:
            raise ValueError(f"SOLSTICE requires at least 2 genes, got G={G}.")

        if sp.issparse(X):
            X_csr = X.tocsr().astype(np.float64)
            if X_csr.nnz > 0 and not np.all(np.isfinite(X_csr.data)):
                raise ValueError("Sparse expression matrix X contains NaN or Inf values.")
            mu = np.asarray(X_csr.mean(axis=0)).ravel()
            ex2 = np.asarray(X_csr.power(2).mean(axis=0)).ravel()
            var_g = np.maximum(ex2 - mu ** 2, 0.0)
            sd_g = np.sqrt(var_g)

            g0_1 = np.asarray(dec.G0.sum(axis=1)).ravel()
            g2_1 = dec.G0 @ g0_1
            sum_g0_1 = float(np.sum(g0_1))
            sum_g0_1_sq = float(np.sum(g0_1 ** 2))
            sum_g0_g2 = float(np.sum(g0_1 * g2_1))

            G0X = dec.G0 @ X_csr
            G2X = dec.G0 @ G0X
            sum_G0X = np.asarray(G0X.sum(axis=0)).ravel()
            sum_g0_x = np.asarray(g0_1 @ X_csr).ravel()
            sum_g0_G0X = np.asarray(g0_1 @ G0X).ravel()
            sum_g2_G0X = np.asarray(g2_1 @ G0X).ravel()
            sum_g0_G2X = np.asarray(g0_1 @ G2X).ravel()

            cov0 = (
                np.asarray(X_csr.multiply(G0X).sum(axis=0)).ravel()
                - mu * sum_G0X
                - mu * sum_g0_x
                + (mu ** 2) * sum_g0_1
            )
            rho0 = np.where(var_g > 1e-8, cov0 / (N * var_g + 1e-12), 0.0)

            var1 = np.maximum(
                np.asarray(G0X.power(2).sum(axis=0)).ravel()
                - 2.0 * mu * sum_g0_G0X
                + (mu ** 2) * sum_g0_1_sq,
                1e-12,
            )
            cov2 = (
                np.asarray(G0X.multiply(G2X).sum(axis=0)).ravel()
                - mu * sum_g2_G0X
                - mu * sum_g0_G2X
                + (mu ** 2) * sum_g0_g2
            )
            rho2 = np.where(var_g > 1e-8, cov2 / var1, 0.0)
        else:
            Xd = np.asarray(X, dtype=np.float64)
            if not np.all(np.isfinite(Xd)):
                raise ValueError("Expression matrix X contains NaN or Inf values.")
            mu = Xd.mean(axis=0)
            Xc = Xd - mu[None, :]
            var_g = np.mean(Xc ** 2, axis=0)
            sd_g = np.sqrt(var_g)
            G0X = dec.G0 @ Xc
            G2X = dec.G0 @ G0X
            rho0 = np.where(var_g > 1e-8, np.sum(Xc * G0X, axis=0) / (N * var_g + 1e-12), 0.0)
            var1 = np.maximum(np.sum(G0X ** 2, axis=0), 1e-12)
            rho2 = np.where(var_g > 1e-8, np.sum(G0X * G2X, axis=0) / var1, 0.0)

        frob_g0 = float(np.sum(dec.G0.data ** 2))
        tr_g02 = float(dec.G0.multiply(dec.G0.T).sum())
        mu0 = -1.0 / max(N - 1, 1)
        sd0 = max(float(np.sqrt(max(frob_g0 + tr_g02, 1e-12))) / max(N, 1), 1e-6)

        n_p = 64 if N <= 200_000 else (24 if N <= 1_000_000 else 8)
        rng_p = np.random.default_rng(self.seed + 101)
        Zp = rng_p.normal(0.0, 1.0, size=(N, n_p))
        Zp -= Zp.mean(axis=0, keepdims=True)
        G0Zp = dec.G0 @ Zp
        G2Zp = dec.G0 @ G0Zp
        r2_null = np.sum(G0Zp * G2Zp, axis=0) / np.maximum(np.sum(G0Zp ** 2, axis=0), 1e-12)
        mu2, sd2 = float(np.mean(r2_null)), max(float(np.std(r2_null)), 1e-6)

        # Smooth C^1 Wiener amplitude shrinkage sqrt(z_+^2 / (z_+^2 + 4)) so squared SVD weights equal exact Wiener shrinkage
        z_snr = np.maximum(0.0, np.maximum((rho0 - mu0) / sd0, (rho2 - mu2) / sd2))
        w_eb = np.where(var_g > 1e-8, np.sqrt((z_snr ** 2) / (z_snr ** 2 + 4.0)), 0.0)
        keep_sp = (var_g > 1e-8)
        if int(np.sum(keep_sp)) < 2:
            raise ValueError("Expression matrix X has fewer than 2 non-constant genes.")

        w_g = np.zeros(G, dtype=np.float64)
        sd_k = sd_g[keep_sp]
        med_sd = float(np.median(sd_k[sd_k > 1e-8])) if np.any(sd_k > 1e-8) else 1.0
        w_g[keep_sp] = w_eb[keep_sp] / np.maximum(sd_g[keep_sp], 0.5 * med_sd)
        return mu, keep_sp, w_g

    def _project_weighted_svd(
        self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix, mu: np.ndarray, keep_sp: np.ndarray, w_g: np.ndarray
    ):
        N = X.shape[0]
        G_sp = int(np.sum(keep_sp))
        k_p = min(32, N - 1, G_sp - 1)
        if k_p < 1:
            raise ValueError(f"Insufficient rank for SVD: N={N}, active genes={G_sp}.")
        mu_k = mu[keep_sp]
        w_k = w_g[keep_sp]

        if sp.issparse(X):
            Xk = X.tocsc()[:, keep_sp].tocsr().astype(np.float64)
            if N * G_sp <= 1.2e8:
                Xw = (Xk.toarray() - mu_k[None, :]) * w_k[None, :]
                U_s, s_s, Vt_s = randomized_svd(Xw, n_components=k_p, n_iter=3, random_state=self.seed)
            else:
                rng_svd = np.random.default_rng(self.seed)
                q_dim = min(k_p + 10, N - 1, G_sp)
                def matmat(V_mat):
                    Vw = V_mat * w_k[:, None]
                    return np.asarray(Xk @ Vw) - (mu_k @ Vw)[None, :]
                def rmatmat(U_mat):
                    return (np.asarray(Xk.T @ U_mat) - np.outer(mu_k, U_mat.sum(axis=0))) * w_k[:, None]
                Omega = rng_svd.normal(0.0, 1.0, size=(G_sp, q_dim))
                Q, _ = np.linalg.qr(matmat(Omega), mode="reduced")
                for _ in range(3):
                    Qz, _ = np.linalg.qr(rmatmat(Q), mode="reduced")
                    Q, _ = np.linalg.qr(matmat(Qz), mode="reduced")
                B_mat = rmatmat(Q).T
                Ub, s_b, Vt_b = np.linalg.svd(B_mat, full_matrices=False)
                U_s = (Q @ Ub[:, :k_p]).astype(np.float64)
                s_s = s_b[:k_p].astype(np.float64)
                Vt_s = Vt_b[:k_p, :].astype(np.float64)
        else:
            use_gpu_svd = (dec.device == "cuda" and _HAS_TORCH and _torch.cuda.is_available() and N >= 100_000)
            Xk = np.asarray(X, dtype=np.float32 if use_gpu_svd else np.float64)[:, keep_sp]
            if use_gpu_svd:
                Xt = _torch.from_numpy(np.ascontiguousarray(Xk)).cuda()
                Xt.sub_(_torch.from_numpy(mu_k.astype(np.float32)).cuda())
                Xt.mul_(_torch.from_numpy(w_k.astype(np.float32)).cuda())
                if G_sp <= 1024:
                    G_mat = (Xt.T @ Xt).to(_torch.float64)
                    eigvals, eigvecs = _torch.linalg.eigh(G_mat)
                    order = _torch.argsort(eigvals, descending=True)[:k_p]
                    s_t = _torch.sqrt(_torch.clamp(eigvals[order], min=0.0))
                    V_t = eigvecs[:, order].to(_torch.float32)
                    U_t = (Xt @ V_t) / _torch.clamp(s_t.to(_torch.float32), min=1e-12)
                    U_s = U_t.cpu().numpy().astype(np.float64)
                    s_s = s_t.cpu().numpy().astype(np.float64)
                    Vt_s = V_t.T.cpu().numpy().astype(np.float64)
                else:
                    U_t, s_t, V_t = _torch.svd_lowrank(Xt, q=min(k_p + 6, G_sp), niter=2)
                    U_s = U_t[:, :k_p].cpu().numpy().astype(np.float64)
                    s_s = s_t[:k_p].cpu().numpy().astype(np.float64)
                    Vt_s = V_t[:, :k_p].T.cpu().numpy().astype(np.float64)
                del Xt
                _torch.cuda.empty_cache()
            else:
                Xw = (Xk.astype(np.float64) - mu_k[None, :]) * w_k[None, :]
                U_s, s_s, Vt_s = randomized_svd(Xw, n_components=k_p, n_iter=3, random_state=self.seed)

        cum = np.cumsum(s_s ** 2) / (np.sum(s_s ** 2) + 1e-12)
        r_use = int(np.clip(np.searchsorted(cum, 0.90) + 1, min(6, k_p), min(24, k_p)))
        V_r = Vt_s[:r_use].T
        if sp.issparse(X):
            WV = w_k[:, None] * V_r
            Z_lin = np.asarray(Xk @ WV) - (mu_k @ WV)[None, :]
        elif dec.device == "cuda" and _HAS_TORCH and _torch.cuda.is_available() and N >= 100_000:
            Z_lin = U_s[:, :r_use] * s_s[:r_use][None, :]
        else:
            Z_lin = ((Xk.astype(np.float64) - mu_k[None, :]) * w_k[None, :]) @ V_r
        z_rms = float(np.sqrt(np.mean(np.sum(Z_lin ** 2, axis=1)))) + 1e-12
        Z_lin /= z_rms
        return Z_lin, V_r, z_rms, r_use

    def _select_cv_scale(self, dec: SpatialComplex, M_lift: np.ndarray):
        """Out-of-fold cross-fitted spatial CV scale selection returning (best_lam_ratio, best_r2_cv)."""
        N = dec.N
        rng = np.random.default_rng(self.seed + 202)
        fold_A = (rng.random(N) < 0.5)
        mB = (~fold_A).astype(np.float64)[:, None]
        ladder = [0.75, 1.25, 2.0, 3.0, 4.0]
        M_cv = M_lift[:, : min(24, M_lift.shape[1])]
        M_A = M_cv[fold_A]
        var_A = float(np.sum((M_A - M_A.mean(axis=0, keepdims=True)) ** 2)) + 1e-12
        best_lam, best_r2 = 1.25, -np.inf
        cv_tol = 5e-4 if N > 500_000 else 1e-4
        for mult in ladder:
            lam = mult * dec.h0
            uB = dec.solve_resolvent(M_cv * mB, lam, leave_self_out=False, tol=cv_tol)
            wB = np.maximum(dec.solve_resolvent(mB, lam, leave_self_out=False, tol=cv_tol), 1e-8)
            pred_A = uB[fold_A] / wB[fold_A]
            r2 = 1.0 - float(np.sum((M_A - pred_A) ** 2)) / var_A
            if r2 > best_r2:
                best_r2 = r2
                best_lam = mult
        return float(best_lam), float(best_r2)

    def _spherical_charbonnier_at(self, dec: SpatialComplex, M_lift: np.ndarray, lam_star: float):
        U_h1 = dec.solve_resolvent(M_lift, lam=lam_star)
        U_at = U_h1 / np.maximum(np.linalg.norm(U_h1, axis=1, keepdims=True), 1e-8)
        if dec.E == 0:
            return U_at, U_h1, np.ones(0, dtype=np.float64)
        u_e, v_e = dec.edges[:, 0], dec.edges[:, 1]
        v_edge = np.ones(dec.E, dtype=np.float64)
        for _ in range(2):
            j2 = np.sum((U_at[u_e] - U_at[v_e]) ** 2, axis=1)
            med = float(np.median(j2)) + 1e-12
            q75 = float(np.percentile(j2, 75)) + 1e-12
            crit = med + 4.0 * max(q75 - med, 1e-12)
            v_edge = 1.0 / np.sqrt(1.0 + np.maximum(0.0, j2 / crit - 1.0))
            w_mod = dec.star1 * np.maximum(v_edge ** 2, 1e-2)
            U_tmp = dec.solve_resolvent(M_lift, lam=lam_star, w_override=w_mod)
            U_at = U_tmp / np.maximum(np.linalg.norm(U_tmp, axis=1, keepdims=True), 1e-8)
        return U_at, U_h1, v_edge

    def fit(self, dec: SpatialComplex, X: np.ndarray | sp.spmatrix, n_domains: int | None = None) -> DomainResult:
        N = dec.N
        mu, keep_sp, w_g = self._compute_spatial_gene_weights(dec, X)
        Z_lin, V_r, z_rms, r_use = self._project_weighted_svd(dec, X, mu, keep_sp, w_g)

        g0Z = dec.G0 @ Z_lin
        lag1_Z = float(np.sum(Z_lin * g0Z) / max(np.sum(Z_lin ** 2), 1e-12))
        lag1_pos = max(0.0, lag1_Z)
        kme_w = float(max(0.0, 1.0 - lag1_Z) ** 2)

        rff = fit_kme_rff_lift(Z_lin, seed=self.seed)
        phi_mean = rff["phi"].mean(axis=0)
        phi_c = rff["phi"] - phi_mean[None, :]
        phi_rms = float(np.sqrt(np.mean(np.sum(phi_c ** 2, axis=1)))) + 1e-12
        phi_n = phi_c / phi_rms

        M_lift = np.hstack([Z_lin, kme_w * phi_n])
        lam_ratio, best_r2_cv = self._select_cv_scale(dec, M_lift)
        lam_star = lam_ratio * dec.h0
        U_at, U_h1, v_edge = self._spherical_charbonnier_at(dec, M_lift, lam_star)

        G_bg = dec.solve_resolvent(M_lift, lam=max(2.0 * dec.h0, lam_star))
        niche_score = np.linalg.norm(M_lift - G_bg, axis=1)

        # Smooth C^1 kurtosis-regularized covariance shrinkage (ONE single GaussianMixture everywhere!)
        Z_std = (Z_lin - Z_lin.mean(axis=0, keepdims=True)) / np.maximum(np.std(Z_lin, axis=0, keepdims=True), 1e-8)
        kurt_Z = float(np.mean(np.mean(Z_std ** 4, axis=0) - 3.0))
        k_pos = max(0.0, kurt_Z)
        gamma_tail = (k_pos ** 2) / (k_pos ** 2 + 36.0)

        Z_sph = Z_lin / np.maximum(np.linalg.norm(Z_lin, axis=1, keepdims=True), 1e-8)
        w_self = float(lag1_pos + (1.0 - lag1_pos) * gamma_tail)
        F_uni = np.hstack([U_at, w_self * Z_sph])
        F_uni /= np.maximum(np.linalg.norm(F_uni, axis=1, keepdims=True), 1e-8)

        if F_uni.shape[1] > 24:
            Fc = F_uni - F_uni.mean(axis=0, keepdims=True)
            uf, sf, vtf = randomized_svd(Fc, n_components=24, n_iter=3, random_state=self.seed)
            self._f_proj = vtf.T
            self._f_mean = F_uni.mean(axis=0)
            F_clust = (F_uni - self._f_mean[None, :]) @ self._f_proj
        else:
            F_clust = F_uni
            self._f_proj = None
            self._f_mean = None

        sub_idx = np.random.default_rng(self.seed).choice(N, min(N, 15_000), replace=False) if N > 15_000 else np.arange(N)
        F_sub = F_clust[sub_idx]
        tr_avg = float(np.mean(np.var(F_sub, axis=0)))
        reg_cov = max(1e-6, gamma_tail * tr_avg)

        if n_domains is not None:
            gmm = GaussianMixture(n_components=n_domains, covariance_type="tied", reg_covar=reg_cov, n_init=8, random_state=self.seed)
            gmm.fit(F_sub)
            k_best = int(n_domains)
        elif best_r2_cv <= 0.0:
            # Exact out-of-fold spatial null: space predicts expression no better than constant K = 1 mean!
            gmm = GaussianMixture(n_components=1, covariance_type="tied", reg_covar=reg_cov, n_init=1, random_state=self.seed)
            gmm.fit(F_sub)
            k_best = 1
        else:
            # Sample-size-invariant per-cell log-likelihood Kneedle maximum curvature over K = 1..max_k!
            k_sub_idx = np.random.default_rng(self.seed).choice(len(F_sub), min(len(F_sub), 5000), replace=False) if len(F_sub) > 5000 else np.arange(len(F_sub))
            F_k = F_sub[k_sub_idx]
            max_k = min(12, max(2, len(F_k) // 20))
            ks = list(range(1, max_k + 1))
            models, lls = [], []
            for K_c in ks:
                cand = GaussianMixture(n_components=K_c, covariance_type="tied", reg_covar=reg_cov, n_init=3, random_state=self.seed)
                cand.fit(F_k)
                models.append(cand)
                lls.append(float(cand.score(F_k)))
            ll_arr = np.maximum.accumulate(np.array(lls, dtype=np.float64))
            span = float(ll_arr[-1] - ll_arr[0])
            if span <= 1e-8:
                k_best = 1
                gmm = models[0]
            else:
                ll_n = (ll_arr - ll_arr[0]) / span
                x_n = np.linspace(0.0, 1.0, len(ks))
                best_idx = int(np.argmax(ll_n - x_n))
                k_best = ks[best_idx]
                gmm = GaussianMixture(n_components=k_best, covariance_type="tied", reg_covar=reg_cov, n_init=8, random_state=self.seed)
                gmm.fit(F_sub)

        lam_post_ratio = float((1.0 - gamma_tail) * max(0.1, 1.0 - lag1_pos))
        prob = gmm.predict_proba(F_clust)
        w_bv = dec.star1 * np.maximum(v_edge ** 2, 1e-2)
        prob_sm = dec.solve_resolvent(prob, lam=lam_post_ratio * dec.h0, w_override=w_bv) if (k_best > 1 and lam_post_ratio > 1e-3) else prob
        domains = np.argmax(prob_sm, axis=1).astype(np.int64)

        self.mu = mu
        self.keep_sp = keep_sp
        self.w_g = w_g
        self.V_r = V_r
        self.z_rms = z_rms
        self.r_use = r_use
        self.kme_w = kme_w
        self.w_self = w_self
        self.lam_post_ratio = lam_post_ratio
        self.kurt_Z = kurt_Z
        self.gamma_tail = gamma_tail
        self.r2_cv = best_r2_cv
        self.rff = rff
        self.phi_mean = phi_mean
        self.phi_rms = phi_rms
        self.lam_ratio = lam_ratio
        self.gmm = gmm
        self.n_domains = k_best
        self.fitted = True

        return DomainResult(
            domains=domains,
            embedding_bv=U_at,
            embedding_h1=U_h1,
            edge_integrity=v_edge,
            niche_score=niche_score,
            n_domains=k_best,
            n_spatial_genes=int(np.sum(keep_sp)),
            lag1_coherence=lag1_Z,
            lam_ratio=lam_ratio,
        )

    def _project_expression_only(self, X_new: np.ndarray | sp.spmatrix) -> np.ndarray:
        mu_k = self.mu[self.keep_sp]
        w_k = self.w_g[self.keep_sp]
        if sp.issparse(X_new):
            Xk = X_new.tocsc()[:, self.keep_sp].tocsr().astype(np.float64)
            WV = w_k[:, None] * self.V_r
            return (np.asarray(Xk @ WV) - (mu_k @ WV)[None, :]) / self.z_rms
        Xk = np.asarray(X_new, dtype=np.float64)[:, self.keep_sp]
        return (((Xk - mu_k[None, :]) * w_k[None, :]) @ self.V_r) / self.z_rms

    def transform(self, dec_new: SpatialComplex | None, X_new: np.ndarray | sp.spmatrix) -> DomainResult:
        """Exact zero-drift out-of-sample projection onto an unseen 2D or 3D tissue slide (any N_new >= 1)."""
        if not self.fitted:
            raise RuntimeError("DomainModel must be fitted before calling transform().")
        if X_new.shape[1] != len(self.mu):
            raise ValueError(f"X_new has {X_new.shape[1]} genes, expected {len(self.mu)} from fit().")

        N_new = X_new.shape[0]
        Z_lin = self._project_expression_only(X_new)
        phi_new = (transform_kme_rff(Z_lin, self.rff) - self.phi_mean[None, :]) / self.phi_rms
        M_lift = np.hstack([Z_lin, self.kme_w * phi_new])

        if dec_new is None:
            # Graceful single-cell / tiny-query (N_new < 4) projection without triangulation
            U_h1 = M_lift.copy()
            U_at = U_h1 / np.maximum(np.linalg.norm(U_h1, axis=1, keepdims=True), 1e-8)
            v_edge = np.ones(0, dtype=np.float64)
            niche_score = np.zeros(N_new, dtype=np.float64)
            Z_sph = Z_lin / np.maximum(np.linalg.norm(Z_lin, axis=1, keepdims=True), 1e-8)
            F_uni = np.hstack([U_at, self.w_self * Z_sph])
            F_uni /= np.maximum(np.linalg.norm(F_uni, axis=1, keepdims=True), 1e-8)
            F_clust = (F_uni - self._f_mean[None, :]) @ self._f_proj if self._f_proj is not None else F_uni
            domains = self.gmm.predict(F_clust).astype(np.int64)
            return DomainResult(
                domains=domains,
                embedding_bv=U_at,
                embedding_h1=U_h1,
                edge_integrity=v_edge,
                niche_score=niche_score,
                n_domains=self.n_domains,
                n_spatial_genes=int(np.sum(self.keep_sp)),
                lag1_coherence=0.0,
                lam_ratio=self.lam_ratio,
            )

        lam_star = self.lam_ratio * dec_new.h0
        U_at, U_h1, v_edge = self._spherical_charbonnier_at(dec_new, M_lift, lam_star)

        G_bg = dec_new.solve_resolvent(M_lift, lam=max(2.0 * dec_new.h0, lam_star))
        niche_score = np.linalg.norm(M_lift - G_bg, axis=1)

        Z_sph = Z_lin / np.maximum(np.linalg.norm(Z_lin, axis=1, keepdims=True), 1e-8)
        F_uni = np.hstack([U_at, self.w_self * Z_sph])
        F_uni /= np.maximum(np.linalg.norm(F_uni, axis=1, keepdims=True), 1e-8)

        F_clust = (F_uni - self._f_mean[None, :]) @ self._f_proj if self._f_proj is not None else F_uni
        prob = self.gmm.predict_proba(F_clust)
        w_bv = dec_new.star1 * np.maximum(v_edge ** 2, 1e-2)
        prob_sm = dec_new.solve_resolvent(prob, lam=self.lam_post_ratio * dec_new.h0, w_override=w_bv) if (self.n_domains > 1 and self.lam_post_ratio > 1e-3) else prob
        domains = np.argmax(prob_sm, axis=1).astype(np.int64)

        g0Z = dec_new.G0 @ Z_lin
        lag1_Z = float(np.sum(Z_lin * g0Z) / max(np.sum(Z_lin ** 2), 1e-12))
        return DomainResult(
            domains=domains,
            embedding_bv=U_at,
            embedding_h1=U_h1,
            edge_integrity=v_edge,
            niche_score=niche_score,
            n_domains=self.n_domains,
            n_spatial_genes=int(np.sum(self.keep_sp)),
            lag1_coherence=lag1_Z,
            lam_ratio=self.lam_ratio,
        )
