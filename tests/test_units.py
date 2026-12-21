"""``units`` is the one home of the conversion factors and the gas constant."""

import pytest

from md_simulations import units


def test_kb_matches_the_gas_constant_per_unit() -> None:
    """The Boltzmann constant per kelvin is the molar gas constant in either energy unit."""
    assert units.kb("kJ/mol") == units.R_KJMOL
    assert units.kb("kcal/mol") == pytest.approx(0.0019872041, rel=1e-7)
    assert units.R_KCALMOL == units.kb("kcal/mol")


def test_energy_to_kjmol_knows_two_units_and_rejects_the_rest() -> None:
    """kcal/mol is 4.184 kJ/mol, kJ/mol is 1, and any other unit raises."""
    assert units.energy_to_kjmol("kcal/mol") == 4.184
    assert units.energy_to_kjmol("kJ/mol") == 1.0
    with pytest.raises(ValueError, match="unknown energy unit"):
        units.energy_to_kjmol("eV")


def test_mlcg_time_unit_matches_the_analytic_values() -> None:
    """amu masses give the AKMA unit, 48.89 fs for kcal/mol and 100 fs for kJ/mol; model masses give 1 ps."""
    assert units.mlcg_mass_to_amu("kcal/mol") == pytest.approx(418.4, rel=1e-12)
    assert units.mlcg_time_unit_ps("kcal/mol", 1.0) == pytest.approx(0.04888821, rel=1e-6)
    assert units.mlcg_time_unit_ps("kJ/mol", 1.0) == pytest.approx(0.1, rel=1e-12)
    for unit in ("kcal/mol", "kJ/mol"):
        assert units.mlcg_time_unit_ps(unit, units.mlcg_mass_to_amu(unit)) == pytest.approx(
            1.0, rel=1e-12
        )


def test_length_factors_are_inverse() -> None:
    """Nanometre to Angstrom and back is the identity."""
    assert units.NM_TO_ANG * units.ANG_TO_NM == pytest.approx(1.0)
