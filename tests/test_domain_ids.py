"""Fitted domains keep canonical size-first IDs regardless of internal mixture column order."""
import numpy as np
import pytest

from solstice import SOLSTICE
from solstice.canonical import canonical_cell_order
from solstice.domains import _PottsMRFGMM


@pytest.mark.parametrize("fixed", [None, 3])
def test_equivalent_fitted_components_keep_ids(fixed, monkeypatch):
    rng = np.random.default_rng(4519)
    coords = rng.uniform(0., 40., (1240, 2))
    counts = rng.normal(size=(len(coords), 30))
    for i in range(3):
        counts[(coords[:, 0] * 3 // 40) == i, i::3] += 2.0
    ref = SOLSTICE(device="cpu")
    initial = ref.fit(counts, coords, n_domains=fixed)
    assert initial.n_domains > 1
    original = _PottsMRFGMM.fit_spatial

    def equivalent_fit(*args, **kwargs):
        model, labels = original(*args, **kwargs)
        model.means_ = model.means_[::-1].copy()
        model.weights_ = model.weights_[::-1].copy()
        return model, model.n_components - 1 - labels

    monkeypatch.setattr(_PottsMRFGMM, "fit_spatial", staticmethod(equivalent_fit))
    other = SOLSTICE(device="cpu")
    updated = other.fit(counts, coords, n_domains=fixed)
    np.testing.assert_array_equal(updated.domains, initial.domains)
    np.testing.assert_array_equal(other.transform(counts, coords).domains, initial.domains)
    order = canonical_cell_order(coords)
    _, first = np.unique(updated.domains[order], return_index=True)
    sizes = np.bincount(updated.domains)
    expected_order = np.lexsort((first, -sizes))
    np.testing.assert_array_equal(expected_order, np.arange(len(sizes)))
