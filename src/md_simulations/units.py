"""Unit-conversion factors and physical constants, the one home for the whole package.

Stdlib only, so numpy-only code (prep, analysis) and the torch and OpenMM layers share the values.
The public torch API is nm / kJ mol^-1; mlcg-family models and their datasets are Angstrom / kcal mol^-1."""

KCALMOL_TO_KJMOL: float = 4.184
NM_TO_ANG: float = 10.0
ANG_TO_NM: float = 0.1

# Molar gas constant in kJ mol^-1 K^-1: OpenMM's (CODATA) value, so REMD betas and thermostat
# temperatures agree with the integrators.
R_KJMOL: float = 8.31446261815324e-3
R_KCALMOL: float = R_KJMOL / KCALMOL_TO_KJMOL

# Coulomb constant 1/(4 pi eps0) in kJ mol^-1 nm e^-2: OpenMM's ONE_4PI_EPS0 (all digits it carries), so the
# native NonbondedForce kernel agrees with a Reference Context to rounding.
ONE_4PI_EPS0: float = 138.93545764438198

_ENERGY_TO_KJMOL = {"kcal/mol": KCALMOL_TO_KJMOL, "kJ/mol": 1.0}


def energy_to_kjmol(unit: str) -> float:
    """Factor that turns an energy in ``unit`` (``"kcal/mol"`` or ``"kJ/mol"``) into kJ/mol."""
    try:
        return _ENERGY_TO_KJMOL[unit]
    except KeyError:
        raise ValueError(f"unknown energy unit {unit!r}; expected 'kcal/mol' or 'kJ/mol'") from None


def kb(unit: str) -> float:
    """Boltzmann constant per kelvin in the energy ``unit`` (``"kcal/mol"`` or ``"kJ/mol"``)."""
    return R_KJMOL / energy_to_kjmol(unit)
