"""``cgschnet.priors_merge``: coverage of a refit against a reference, and the union merge."""

import importlib.util
from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch
from torch.nn import ModuleDict

from md_simulations.cgschnet import priors as cgp
from md_simulations.cgschnet import priors_merge as pm
from md_simulations.cgschnet import topology as cgt

from .peptides import molecule

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mlcg") is None, reason="requires the 'cgschnet-potentials' extra"
)

CB_ALA_CA = (cgt.CB_TYPES["ALA"], cgt.BACKBONE_TYPES["CA"])
CB_THR_CA = (cgt.CB_TYPES["THR"], cgt.BACKBONE_TYPES["CA"])


@pytest.fixture(scope="module")
def rich() -> ModuleDict:
    """Priors fitted on ALA-VAL-THR-SER, which has the CB(THR)-CA bond."""
    return cgp.fit_transferable_priors([molecule(["ALA", "VAL", "THR", "SER"])], 310.0)


@pytest.fixture(scope="module")
def poor() -> ModuleDict:
    """Priors fitted on ALA-ALA-ALA-ALA, which lacks every other residue's tuples."""
    return cgp.fit_transferable_priors([molecule(["ALA"] * 4, seed=3)], 310.0)


def test_prior_modules_unwrap_the_analytic_terms_and_skip_the_rest(rich: ModuleDict) -> None:
    """A ``GradientsOut`` unwraps to its prior and a combined checkpoint's trainable term is skipped."""
    combined = SimpleNamespace(models={**dict(rich), "SchNet": torch.nn.Linear(1, 1)})
    unwrapped = pm.prior_modules(combined)

    assert set(unwrapped) == set(rich)
    assert all(hasattr(module, "allowed_interaction_keys") for module in unwrapped.values())
    assert CB_ALA_CA in pm.populated_keys(unwrapped["n_term_bonds"])


def test_coverage_reports_what_a_refit_missed(rich: ModuleDict, poor: ModuleDict) -> None:
    """A fit on one sequence covers its own tuples and reports the richer set's as missing."""
    assert pm.prior_coverage(rich, rich)["n_missing"] == 0

    coverage = pm.prior_coverage(poor, rich)
    assert coverage["n_missing"] > 0
    assert coverage["n_covered"] + coverage["n_missing"] == coverage["n_reference_keys"]
    missing = {tuple(key) for keys in coverage["missing_terms"].values() for key in keys}
    assert CB_THR_CA in missing
    assert "THR_phi" in coverage["missing_terms_absent"]


def test_merge_fills_the_gaps_and_keeps_the_refit(rich: ModuleDict, poor: ModuleDict) -> None:
    """The union merge takes the refit's value where it has one and the reference's elsewhere."""
    merged = pm.merge_priors(poor, rich)

    assert pm.prior_coverage(merged, rich)["n_missing"] == 0
    assert set(merged) >= set(poor)
    n_term = {
        name: pm.prior_modules(priors)["n_term_bonds"].x_0[CB_ALA_CA]
        for name, priors in (("merged", merged), ("poor", poor), ("rich", rich))
    }
    assert n_term["merged"] == n_term["poor"] != n_term["rich"]
    bulk = {
        name: pm.prior_modules(priors)["bulk_bonds"].x_0[CB_THR_CA]
        for name, priors in (("merged", merged), ("poor", poor), ("rich", rich))
    }
    assert bulk["poor"] == 0.0 < bulk["rich"] == bulk["merged"]


def test_unfit_type_tuples_are_zeroed_and_forgotten(rich: ModuleDict) -> None:
    """A tuple whose fit returned NaN is dropped, so it cannot poison the forces its term touches."""
    bonds = deepcopy(pm.prior_modules(rich)["bulk_bonds"])
    assert pm.drop_unfit_keys(bonds) == 0

    bonds.x_0[CB_THR_CA] = bonds.x_0[CB_THR_CA[::-1]] = float("nan")
    assert pm.drop_unfit_keys(bonds) == 1
    assert pm.canonical_key(CB_THR_CA) not in pm.populated_keys(bonds)
    assert bonds.x_0[CB_THR_CA] == 0.0
    kept = {pm.canonical_key(key) for key in bonds.allowed_interaction_keys}
    assert pm.canonical_key(CB_THR_CA) not in kept


def test_terms_with_different_parameters_cannot_be_merged(
    rich: ModuleDict, poor: ModuleDict
) -> None:
    """Two priors of one name whose parameter tensors differ raise rather than mixing."""
    other = deepcopy(rich)
    pm.prior_modules(other)["n_term_bonds"].register_buffer("extra", torch.zeros(1))
    with pytest.raises(ValueError, match="cannot merge"):
        pm.merge_priors(poor, other)
