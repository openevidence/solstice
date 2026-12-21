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
    results = find_svgs(dec, count, seed=0)
    floor = 1.0 / math.comb(len(coords), 2)
    assert results.table.loc[0, "p_focal_gkf"] >= floor
    assert results.qvals[1] < 0.05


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
