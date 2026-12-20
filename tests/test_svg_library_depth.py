"""Raw-count SVGs condition on per-spot exposure within each sample."""

import numpy as np
import pytest
import scipy.sparse as sp

from solstice import SOLSTICE


def _counts_with_depth_and_spikes(samples):
    rng = np.random.default_rng(0)
    coords = np.indices((20, 20)).reshape(2, -1).T
    x, y = coords.T / 19
    base = rng.lognormal(0, .8, 320)
    base /= base.sum()
    base[:6] = .005
    base[6:9] = .00001
    base[9:12] = .003
    base /= base.sum()
    counts = []
    for sample in range(samples):
        weights = np.broadcast_to(base, (len(x), len(base))).copy()
        if sample == 0:
            weights[:, :3] *= np.exp(2 * x - 1)[:, None]
            weights[:, 3:6] *= np.exp(1.6 * np.cos(6 * np.pi * y))[:, None]
            hotspot = (x - .22) ** 2 + (y - .60) ** 2 < .04
            weights[:, 6:9] *= np.exp(7.5 * hotspot)[:, None]
            weights[:, 9:12] *= np.exp(2 * y - 1)[:, None]
        else:
            weights[:, 6:9] = 0
            weights[:, 12:] *= rng.lognormal(0, .75, len(base) - 12)
        # One remainder feature absorbs the change in total composition.
        weights *= .6
        weights[:, -1] += 1 - weights.sum(axis=1)
        gradient = x if sample == 0 else 1 - x
        depth = np.rint(75 * np.exp(np.log(40) * gradient)).astype(int)
        depth[0] = 0
        counts.append(np.stack([rng.multinomial(n, p) for n, p in zip(depth, weights)]))
    return np.vstack(counts), np.tile(coords, (samples, 1)), np.repeat(np.arange(samples), len(x))


def _has_cuda():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _has_cuda(), reason="requires CUDA")),
])
@pytest.mark.parametrize(("samples", "angle"), [(1, 0), (2, 0), (1, 37)])
def test_svg_depth_gradient_preserves_planted_signal(device, samples, angle):
    ad = pytest.importorskip("anndata")
    X, coords, sample_ids = _counts_with_depth_and_spikes(samples)
    if samples == 2:
        order = np.arange(len(X)).reshape(samples, -1).T.ravel()
        X, coords, sample_ids = X[order], coords[order], sample_ids[order]
    counts = X if samples == 1 else sp.csr_matrix(X, dtype=np.float32)
    study = ad.AnnData(counts)
    phi = np.deg2rad(angle)
    rotation = np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])
    study.obsm["spatial"] = coords @ rotation.T
    study.obs["sample"] = sample_ids.astype(str)

    SOLSTICE(device=device, seed=0).fit_anndata(
        study, sample_key="sample" if samples == 2 else None,
        normalize=True if samples == 1 else None, batch_genes=73,
    )
    qvals = study.var["solstice_svg_qval"].to_numpy()
    np.testing.assert_array_equal(study.X.toarray() if sp.issparse(study.X) else study.X, X)
    assert np.isfinite(qvals).all()
    assert np.count_nonzero(qvals[:12] < .05) == 12
    assert np.count_nonzero(qvals[12:-1] < .05) <= 5


@pytest.mark.parametrize("device", [
    "cpu", pytest.param("cuda", marks=pytest.mark.skipif(not _has_cuda(), reason="requires CUDA")),
])
def test_svg_depth_calibration_retains_weak_detection_hotspots(device):
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(0)
    coords = np.indices((40, 40)).reshape(2, -1).T
    x, y = coords.T
    hotspot = (x - 18) ** 2 + (y - 19) ** 2 <= 5**2
    weights = np.full((len(coords), 121), .001)
    weights[:, :10] = .0002
    weights[hotspot, :10] = .0015
    weights[:, -1] = 1 - weights[:, :-1].sum(axis=1)
    X = sp.csr_matrix(np.stack([rng.multinomial(120, p) for p in weights]))
    study = ad.AnnData(X)
    study.obsm["spatial"] = coords
    SOLSTICE(device=device, seed=0).fit_anndata(study, normalize=True)
    called = study.var["solstice_svg_qval"].to_numpy() < .05
    assert np.count_nonzero(called[:10]) >= 8
    assert not np.any(called[10:-1])
