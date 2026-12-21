"""Verify finite-support intensity calibration and leave-self-out confirmation."""
import math

import numpy as np
import pytest

from solstice import SpatialComplex, find_svgs, svg


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_focal_intensity_respects_two_spot_permutation_floor(device):
    if device == "cuda":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(72631)
    left = np.indices((24, 32)).reshape(2, -1).T
    right = np.indices((9, 11)).reshape(2, -1).T * 3 + [24, 0]
    coords = np.concatenate((left, right)) + rng.uniform(-0.15, 0.15, (len(left) + len(right), 2))
    count = np.zeros((len(coords), 3), dtype=np.int64)
    count[[len(left) + 8, len(left) + 11 + 8], 0] = 1
    inside = (coords[:, 0] - 12) ** 2 + (coords[:, 1] - 16) ** 2 <= 5 ** 2
    count[inside, 1] = 4
    count[:, 2] = 1000 - count[:, :2].sum(axis=1)

    dec = SpatialComplex(coords, device=device, seed=0)
    for near_integer in (False, True):
        observed = count.astype(float) if near_integer else count
        if near_integer:
            observed[len(left) + 11 + 8, 0] += 1e-7
            observed[len(left) + 11 + 8, 2] -= 1e-7
        assert np.ptp(observed.sum(axis=1)) == 0
        results = find_svgs(dec, observed, seed=0)
        # Distinct near integers have two arrangements for every integer-tie
        # arrangement; their support floor is smaller, but never zero.
        floor = (1.0 / (len(coords) * (len(coords) - 1)) if near_integer
                 else 1.0 / math.comb(len(coords), 2))
        assert results.table["p_focal_gkf"].iloc[0] >= floor
        assert results.qvals[1] < 0.05


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_focal_multisample_inactive_sample_preserves_active_support(device):
    from scipy import sparse

    if device == "cuda":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA unavailable")
    rng = np.random.default_rng(72631)
    left = np.indices((24, 32)).reshape(2, -1).T
    right = np.indices((9, 11)).reshape(2, -1).T * 3 + [24, 0]
    base = np.concatenate((left, right)) + rng.uniform(-0.15, 0.15, (len(left) + len(right), 2))
    n = len(base)
    coords = np.concatenate((base, base + [100, 0]))
    samples = np.repeat(["a", "b"], n)
    counts = np.zeros((2 * n, 3), dtype=np.int64)
    counts[[len(left) + 8, len(left) + 11 + 8], 0] = 1
    # This singleton sample is skipped by the existing count model, so its
    # permutations all have the same zero intensity field and factor one.
    counts[n + len(left) + 8, 0] = 1
    inside = (base[:, 0] - 12) ** 2 + (base[:, 1] - 16) ** 2 <= 5 ** 2
    counts[np.r_[inside, inside], 1] = 4
    counts[:, 2] = 1000 - counts[:, :2].sum(axis=1)
    floor = 1.0 / math.comb(n, 2)
    fits = []
    for shuffled in (False, True):
        order = rng.permutation(2 * n) if shuffled else np.arange(2 * n)
        observed = sparse.csr_matrix(counts[order]) if shuffled else counts[order]
        dec = SpatialComplex(coords[order], samples=samples[order], device=device, seed=0)
        result = find_svgs(dec, observed, seed=0)
        assert result.table["p_focal_gkf"].iloc[0] >= floor
        assert result.qvals[1] < 0.05
        fits.append(result.table["p_focal_gkf"].to_numpy())
    np.testing.assert_allclose(fits[0], fits[1], rtol=1e-8, atol=1e-12)


@pytest.mark.parametrize("constant_probability", [False, True])
def test_bennett_confirmation_uses_off_diagonal_resolvent_weights(constant_probability):
    coords = np.indices((7, 9)).reshape(2, -1).T.astype(float)
    coords[:, 0] += 0.01 * coords[:, 1] ** 2
    dec = SpatialComplex(coords, device="cpu", seed=0)
    lam = float(dec.lams[2])
    center = int(np.argmin(dec.M_diag))
    observed = np.ones((dec.N, 1))
    observed[center, 0] = 0.0
    probability = np.array([[0.05]]) if constant_probability else (
        np.linspace(0.03, 0.12, dec.N)[:, None]
    )
    q = np.broadcast_to(probability.ravel(), (dec.N,))
    mass = np.diag(dec.M_diag)
    resolvent = np.linalg.solve(mass + lam * lam * dec.K.toarray(), mass)
    weights = (resolvent @ resolvent)[center]
    weights[center] = 0.0
    variance = (weights ** 2) @ (q * (1.0 - q))
    bound = weights.max()
    u = bound * (weights @ (observed.ravel() - q)) / variance
    expected = np.sqrt(2.0 * variance / bound ** 2 * ((1.0 + u) * np.log1p(u) - u))
    assert expected > 0.0

    args = dec, lam, np.array([center]), np.array([0]), observed, probability
    np.testing.assert_allclose(svg._confirmed_detection_peaks(*args), [expected], rtol=1e-10)
    observed[center, 0] = 1.0
    np.testing.assert_allclose(svg._confirmed_detection_peaks(*args), [expected], rtol=1e-10)


@pytest.mark.parametrize("batched", [False, True])
def test_confirmation_preserves_competing_focal_peaks_under_ties_and_row_shuffle(batched):
    from types import SimpleNamespace
    from solstice.canonical import gkf_exact_metric_pvalue

    # Two local maxima have the same optimistic score. The first is a
    # self-dominated proposal. A separate weaker proposal is also eligible.
    optimistic = np.array([8.0, 3.0, 8.0, 2.0, 7.0, 1.0])
    verified = np.array([1.0, 3.0, 5.0, 2.0, 6.0, 1.0])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4], [4, 5]])
    top, area, boundary = 100.0, 1.0, 4.0
    expected = gkf_exact_metric_pvalue(6.0, top, area, boundary, two_sided=False)
    initial = gkf_exact_metric_pvalue(8.0, top, area, boundary, two_sided=False)
    for order in (np.arange(6), np.array([4, 2, 5, 0, 3, 1])):
        dec = SimpleNamespace(edges=np.argsort(order)[edges], ndim=2, area=area, perim=boundary,
                              N=len(order), device="cuda" if batched else "cpu",
                              _direct_resolvent_available=lambda: False)
        p = np.array([initial])
        svg._confirm_focal_scan(
            dec, optimistic[order, None], p, np.ones(1), top, False, 0.5 * svg._SENTINEL,
            lambda centers, genes: verified[order[centers]],
        )
        np.testing.assert_array_equal(p, [expected])


def test_focal_routes_confirm_the_competitor_after_an_optimistic_lead():
    detection = np.array([0.001, 0.002, 0.001])
    intensity = np.array([0.002, 0.001, 0.001])
    detection_verified = [0.09, 0.04, 0.09]
    intensity_verified = [0.03, 0.08, 0.07]

    def confirm(pvalues, verified, upper):
        np.maximum(pvalues, np.minimum(verified, upper), out=pvalues)

    svg._confirm_focal_routes(
        detection, intensity,
        lambda upper: confirm(detection, detection_verified, upper),
        lambda upper: confirm(intensity, intensity_verified, upper),
    )
    np.testing.assert_array_equal(np.minimum(detection, intensity), [0.03, 0.04, 0.07])


@pytest.mark.parametrize("batched", [False, True])
def test_focal_confirmation_preserves_nonmaximal_candidates(batched):
    from types import SimpleNamespace
    from solstice.canonical import gkf_exact_metric_pvalue

    # Correcting the first proposal can move the maximum to its neighbor.
    optimistic = np.array([8.0, 7.9, 1.0, 7.5, 0.5])
    verified = np.array([1.0, 7.8, 1.0, 7.4, 0.5])
    edges = np.array([[0, 1], [1, 2], [2, 3], [3, 4]])
    top, area, boundary = 100.0, 1.0, 4.0
    expected = gkf_exact_metric_pvalue(7.8, top, area, boundary, two_sided=False)
    initial = gkf_exact_metric_pvalue(8.0, top, area, boundary, two_sided=False)
    for order in (np.arange(5), np.array([3, 2, 4, 0, 1])):
        dec = SimpleNamespace(edges=np.argsort(order)[edges], ndim=2, area=area, perim=boundary,
                              N=len(order), device="cuda" if batched else "cpu",
                              _direct_resolvent_available=lambda: False)
        p = np.array([initial])
        svg._confirm_focal_scan(
            dec, optimistic[order, None], p, np.ones(1), top, False, 0.5 * svg._SENTINEL,
            lambda centers, genes: verified[order[centers]],
        )
        np.testing.assert_array_equal(p, [expected])


def test_focal_permutation_floor_uses_supplied_multiplicities_without_rounding():
    from scipy import sparse
    from solstice.canonical import is_raw_integer_counts

    counts = np.array([[0., 0., 10.], [1., 1., 8.], [1., 1. + 1e-7, 8. - 1e-7]])
    assert is_raw_integer_counts(counts)
    assert np.ptp(counts.sum(axis=1)) == 0
    for order in (np.arange(3), np.array([2, 0, 1])):
        for observed in (counts[order], sparse.csr_matrix(counts[order])):
            p = np.full(2, 1e-8)
            svg._bound_intensity_permutation_floor(
                p, observed, np.arange(2), [np.arange(3)], np.ones(2, dtype=bool), np.full(2, -1.0),
            )
            np.testing.assert_allclose(p, [1.0 / 3.0, 1.0 / 6.0], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("continuous", [False, True])
def test_focal_multisample_row_shuffle_and_sparse_dense_parity(continuous):
    from scipy import sparse

    rng = np.random.default_rng(167)
    grid = np.indices((19, 23)).reshape(2, -1).T
    coords = np.concatenate((grid, grid * 1.15))
    coords = coords + rng.uniform(-0.2, 0.2, coords.shape)
    samples = np.repeat(["a", "b"], len(grid))
    near = np.linalg.norm(coords - [9.0, 11.0], axis=1) < 4
    counts = rng.poisson([0.03, 0.09, 0.18], size=(len(coords), 3))
    counts[near, 0] += 5
    totals = np.where(samples == "a", 900, 1100)
    x = np.column_stack((counts, totals - counts.sum(axis=1)))
    if continuous:
        x = np.log1p(x.astype(float))
    first = SpatialComplex(coords, samples=samples, device="cpu", seed=0)
    first_fit = find_svgs(first, x, seed=0)
    order = rng.permutation(len(coords))
    second = SpatialComplex(coords[order], samples=samples[order], device="cpu", seed=0)
    second_fit = find_svgs(second, sparse.csr_matrix(x[order]), seed=0)
    assert first_fit.qvals[0] < 0.05
    assert (first_fit.exposure_mode == "raw") == (not continuous)
    for col in ("p_val", "q_val", "p_focal_gkf"):
        np.testing.assert_allclose(first_fit.table[col], second_fit.table[col], rtol=1e-8, atol=1e-12)


def test_confirmed_intensity_norms_match_dense_bands():
    coords = np.indices((7, 9)).reshape(2, -1).T.astype(float)
    coords[:, 0] += 0.01 * coords[:, 1] ** 2
    dec = SpatialComplex(coords, device="cpu", seed=0)
    first, second = map(float, dec.lams[:2])
    mass = np.diag(dec.M_diag)
    stiffness = dec.K.toarray()
    r1 = np.linalg.solve(mass + first ** 2 * stiffness, mass)
    r2 = np.linalg.solve(mass + second ** 2 * stiffness, mass)
    centers = np.array([4, 27, 38, 51])
    projector = svg._build_component_projector(dec)
    for next_lam, dense in [(second, r1 - r2), (None, r1 - r1.mean(axis=0))]:
        norms = np.full(dec.N, -1.0)
        svg._intensity_row_norms(dec, first, next_lam, centers, projector, norms)
        np.testing.assert_allclose(norms[centers], np.linalg.norm(dense[centers], axis=1), rtol=1e-10)


def test_welch_power_matches_squared_complex_magnitudes(monkeypatch):
    from solstice import geometry

    coords = np.indices((140, 20)).reshape(2, -1).T.astype(float)
    grid = geometry.NyquistGrid(coords, h0=1.0, L_omega=140.0, max_dim=128)
    assert grid.use_welch and len(grid._welch_tiles) > 1
    original_fft = geometry.rfftn
    batches = []
    fields = []

    def record_fft(*args, **kwargs):
        fields.extend(args[0].copy())
        value = original_fft(*args, **kwargs)
        batches.append(value)
        return value

    monkeypatch.setattr(geometry, "rfftn", record_fft)
    values = np.random.default_rng(16).standard_normal(len(coords))
    actual = grid.power_spectrum_1d(values)
    # Independent corner-by-corner deposition retains the former summation
    # order; the single-pass mesh must differ only by floating-point rounding.
    for field, (ids, indices, weights) in zip(fields, grid._welch_tiles):
        reference = np.zeros(field.size)
        for index, weight in zip(indices.reshape(len(weights), -1), weights):
            reference += np.bincount(index, weights=values[ids] * weight, minlength=field.size)
        eps = np.finfo(float).eps
        np.testing.assert_allclose(field.ravel(), reference, rtol=32 * eps,
                                   atol=32 * eps * np.max(np.abs(reference)))
    expected = sum(np.sum(np.abs(batch) ** 2, axis=0) for batch in batches) / len(grid._welch_tiles)
    np.testing.assert_allclose(actual, expected, rtol=4e-15)


def test_satterthwaite_array_preserves_scalar_tails_and_guards():
    from scipy.stats import chi2
    from solstice.canonical import satterthwaite_chi2_pvalue

    rng = np.random.default_rng(413)
    q = 10.0 ** rng.uniform(-12, 12, size=(71, 1))
    mean = 10.0 ** rng.uniform(-6, 6, size=(1, 83))
    variance = 10.0 ** rng.uniform(-12, 12, size=(71, 83))
    q[:4, 0] = [-1.0, 0.0, np.nan, np.inf]
    mean[0, :5] = [0.0, 1e-15, np.nextafter(1e-15, np.inf), -1.0, np.nan]
    variance[4, :4] = [0.0, 1e-15, -1.0, np.nan]
    qq, mm, vv = np.broadcast_arrays(q, mean, variance)
    expected = np.empty(qq.shape)
    for index in np.ndindex(qq.shape):
        value, m, v = map(float, (qq[index], mm[index], vv[index]))
        if m <= 1e-15 or v <= 1e-15:
            expected[index] = 1.0
        else:
            expected[index] = chi2.sf(max(value, 0.0) / max(v / m, 1e-15),
                                      df=max(m ** 2 / v, 1e-3))
    actual = satterthwaite_chi2_pvalue(q, mean, variance)
    np.testing.assert_array_equal(actual, expected)
    assert isinstance(satterthwaite_chi2_pvalue(3.0, 2.0, 1.0), float)
