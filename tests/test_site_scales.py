"""An order statistic on physical sites cannot depend on an RNG stream."""

import numpy as np
import pytest
from scipy.spatial import cKDTree

import solstice.geometry as geometry
from solstice.canonical import canonical_spatial_scales


@pytest.mark.parametrize("dim,overlap", [(2, 0), (3, 4001)])
def test_site_spacing_above_a_hundred_thousand(dim, overlap, monkeypatch):
    n = 131071
    rng = np.random.default_rng(134)
    points = rng.normal(size=(n, dim))
    points[: n // 2] *= 0.2
    points[n - overlap :] = points[:overlap]
    unique = np.unique(points, axis=0)
    d = cKDTree(unique).query(unique, k=[2, 2 * dim + 1])[0]
    expected = [np.median(d[:, 0]), np.percentile(d[:, 1], 95)]
    observed = []

    # Capture the two scales where they enter finite-volume construction.
    # No solvers or pair matrices are required to check their definition.
    def scales(coords, spacing, radius, device):
        observed.append([spacing, radius])
        return (None,) * 6

    monkeypatch.setattr(geometry, "_void_pruned_knn_nd", scales)
    for seed, c in [(0, points), (113, points[rng.permutation(n)])]:
        geometry._build_single_sample_geometry(c, "cpu", "knn_fv", seed)
        assert observed[-1][0] == canonical_spatial_scales(c, seed=seed)[0]
        np.testing.assert_allclose(observed[-1], expected, rtol=1.0e-13, atol=0.0)
