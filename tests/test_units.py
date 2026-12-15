"""``units`` is the one home of the conversion factors and the gas constant."""

import pytest

from md_simulations import units


def test_kb_matches_the_gas_constant_per_unit() -> None:
    assert units.kb("kJ/mol") == units.R_KJMOL
    assert units.kb("kcal/mol") == pytest.approx(0.0019872041, rel=1e-7)
    assert units.R_KCALMOL == units.kb("kcal/mol")


def test_energy_to_kjmol() -> None:
    assert units.energy_to_kjmol("kcal/mol") == 4.184
    assert units.energy_to_kjmol("kJ/mol") == 1.0
    with pytest.raises(ValueError, match="unknown energy unit"):
        units.energy_to_kjmol("eV")


def test_length_factors_are_inverse() -> None:
    assert units.NM_TO_ANG * units.ANG_TO_NM == pytest.approx(1.0)
