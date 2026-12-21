"""``cgschnet.masses``: the unit of stored bead masses and the mlcg time unit it fixes."""

import numpy as np
import pytest

from md_simulations.cgschnet.masses import MassConvention

AMU = np.array([12.011, 14.007, 15.999])


def test_infers_amu_and_model_masses_from_their_magnitude() -> None:
    """ala2's amu masses read as amu, trp-cage's 12 / 418.4 masses as kcal/mol ps^2/A^2."""
    assert MassConvention.infer([AMU], "kcal/mol").unit == "amu"
    assert MassConvention.infer([AMU / 418.4], "kcal/mol").unit == "model"
    assert MassConvention.infer([AMU / 100.0], "kJ/mol").unit == "model"


@pytest.mark.parametrize("energy_unit", ["kcal/mol", "kJ/mol"])
def test_both_conventions_give_the_same_physical_mass_and_dynamics(energy_unit: str) -> None:
    """One bead stored either way is the same amu mass, and dt^2 / m (each step's dx) is the same.

    A wrong time unit leaves the run plausible-looking until it blows up, hence this test."""
    amu = MassConvention("amu", energy_unit)
    model = MassConvention("model", energy_unit)
    stored_model = AMU / model.amu_per_unit

    np.testing.assert_allclose(model.to_amu(stored_model), amu.to_amu(AMU), rtol=1e-12)
    dt_amu, friction_amu = amu.mlcg_time_units(0.002, 1.0)
    dt_model, friction_model = model.mlcg_time_units(0.002, 1.0)
    np.testing.assert_allclose(dt_amu**2 / AMU, dt_model**2 / stored_model, rtol=1e-12)
    assert friction_amu * dt_amu == pytest.approx(friction_model * dt_model, rel=1e-12)


def test_time_units_match_the_analytic_values() -> None:
    """amu masses give the AKMA unit, 48.89 fs for kcal/mol and 100 fs for kJ/mol; model masses give 1 ps."""
    assert MassConvention("amu", "kcal/mol").mlcg_time_unit_ps == pytest.approx(
        0.04888821, rel=1e-6
    )
    assert MassConvention("amu", "kJ/mol").mlcg_time_unit_ps == pytest.approx(0.1, rel=1e-12)
    assert MassConvention("model", "kcal/mol").mlcg_time_unit_ps == pytest.approx(1.0, rel=1e-12)


def test_a_declared_unit_overrides_the_magnitudes() -> None:
    """The config's ``masses_unit`` decides even where the magnitudes would say otherwise."""
    assert MassConvention.infer([AMU], "kcal/mol", declared="model").unit == "model"


@pytest.mark.parametrize(
    "masses", [np.array([1.0, 2.0]), np.array([1e-4, 1e4])], ids=["both", "neither"]
)
def test_masses_that_fit_both_readings_or_neither_raise(masses: np.ndarray) -> None:
    """Hydrogen-sized kJ/mol masses fit both readings and a 1e-4 to 1e4 spread fits neither."""
    with pytest.raises(ValueError, match="masses_unit"):
        MassConvention.infer([masses], "kJ/mol")


def test_configurations_without_masses_raise() -> None:
    """A configuration without masses cannot set mlcg's time unit."""
    with pytest.raises(ValueError, match="no bead masses"):
        MassConvention.infer([None], "kcal/mol")
