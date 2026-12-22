import sys

import numpy as np
import pytest

from md_simulations.analysis.tica import (
    backbone_torsion_features,
    ca_distance_features,
    compute_features,
    fit_tica,
    load_tica_model,
    save_tica_model,
)


class _Projection:
    """A stand-in for a fitted TICA model: a pickleable linear projection."""

    def __init__(self, matrix: np.ndarray) -> None:
        self.matrix = matrix

    def transform(self, features: np.ndarray) -> np.ndarray:
        return features @ self.matrix


@pytest.fixture
def chain(ca_trajectory):
    """Return a two-frame, six-bead Cα chain along x with exact 0.38 nm spacing."""
    xyz = np.zeros((2, 6, 3))
    xyz[..., 0] = 0.38 * np.arange(6)
    return ca_trajectory(xyz)


def test_ca_distances_skip_the_near_neighbours_and_match_the_geometry(chain):
    """Pairs closer than the exclusion window in sequence are dropped; the rest are exact distances."""
    feats = ca_distance_features(chain, exclude_neighbors=2)
    assert feats.shape == (2, 6)
    assert np.allclose(feats, 0.38 * np.array([3, 4, 5, 3, 4, 3]), atol=1e-6)
    assert np.allclose(ca_distance_features(chain, exclude_neighbors=4), 0.38 * 5, atol=1e-6)


def test_compute_features_concatenates_blocks_and_forwards_the_exclusion_window(chain):
    """Each requested set contributes its columns in order, with the window passed on."""
    once = ca_distance_features(chain, exclude_neighbors=3)
    twice = compute_features(chain, ["ca_distances", "ca_distances"], exclude_neighbors=3)
    assert once.shape == (2, 3)
    assert np.array_equal(twice, np.hstack([once, once]))


def test_unknown_feature_raises(chain):
    """An unrecognised feature name is rejected."""
    with pytest.raises(KeyError, match="Unknown feature"):
        compute_features(chain, ["nope"])


def test_backbone_torsions_need_a_backbone(chain):
    """A Cα-only topology has no φ/ψ to featurise."""
    with pytest.raises(ValueError, match="torsions"):
        backbone_torsion_features(chain)


def test_fitting_without_deeptime_names_the_analysis_extra(monkeypatch):
    """A missing deeptime is reported with the extra that installs it."""
    monkeypatch.setitem(sys.modules, "deeptime", None)
    with pytest.raises(ImportError, match="analysis extra"):
        fit_tica(np.zeros((10, 2)), lagtime=1, dim=1, scaling=None)


def test_a_saved_model_reloads_and_projects_identically(tmp_path):
    """The pickle round trip preserves the model's projection."""
    features = np.random.default_rng(0).standard_normal((20, 4))
    model = _Projection(np.random.default_rng(1).standard_normal((4, 2)))
    save_tica_model(model, tmp_path / "model.pkl")
    reloaded = load_tica_model(tmp_path / "model.pkl")
    assert np.array_equal(reloaded.transform(features), model.transform(features))
