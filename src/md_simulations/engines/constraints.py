"""Read the bonds a reference simulation constrained, and their harmonic parameters.

Shared by the resampler in ``sampling/resample_h_bonds.py``, the Langevin equilibrator in
``sampling/equilibrate_h_bonds.py`` and ``torch_potentials/resampled.py``, so the tool scripts and the
library agree on one bond set and one ``r0``/``sigma``."""

import logging
from pathlib import Path

import numpy as np
import openmm
import openmm.unit as unit

from md_simulations.config import SimulationConfig
from md_simulations.engines import build_engine
from md_simulations.engines.base import OpenMMEngine
from md_simulations.units import R_KJMOL

NM = unit.nanometer
KJ_PER_NM2 = unit.kilojoule_per_mole / unit.nanometer**2
BOLTZMANN = R_KJMOL  # kJ/mol/K


def _build(config: SimulationConfig, data_root: Path, logger: logging.Logger) -> openmm.System:
    """Build the OpenMM system for a configuration."""
    engine = build_engine(config, data_root, logger)
    if not isinstance(engine, OpenMMEngine):
        raise NotImplementedError(f"resampling needs an OpenMM engine, got {config.engine!r}")

    return engine.build_system().system


def constrained_bond_parameters(
    config: SimulationConfig,
    data_root: Path,
    constrained_as: str = "hbonds",
    logger: logging.Logger | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Find the bonds a reference simulation constrained, and their harmonic parameters.

    :param config: An unconstrained configuration (``constraints: none``).
    :return: The moving atom indices, their anchor atom indices, the equilibrium lengths in nm,
        and the Gaussian widths ``sqrt(kT / k)`` in nm."""
    if getattr(config, "constraints", None) != "none":
        raise ValueError(
            f"config has constraints={getattr(config, 'constraints', 'n/a')!r}; the equilibrium "
            "lengths and force constants live in the HarmonicBondForce, which OpenMM deletes for "
            "constrained bonds. Pass the `constraints: none` twin of the potential."
        )

    quiet = logging.getLogger("md_simulations.resample") if logger is None else logger
    flexible = _build(config, data_root, quiet)
    constrained = _build(
        config.model_copy(update={"constraints": constrained_as}), data_root, quiet
    )

    if flexible.getNumConstraints() != 0:
        # rigidWater is a separate createSystem argument, is not exposed by AmberConfig, and
        # defaults to True, so a solvated system keeps rigid water even under `constraints: none`.
        raise ValueError(
            f"the unconstrained build still carries {flexible.getNumConstraints()} constraints, so "
            "some bonds have no force constant to draw from. This is rigid water: the system needs "
            "rigidWater=False, which no config exposes yet."
        )

    harmonic = [f for f in flexible.getForces() if isinstance(f, openmm.HarmonicBondForce)]
    if not harmonic:
        raise ValueError("the unconstrained build has no HarmonicBondForce to read")
    springs = {}
    for i in range(harmonic[0].getNumBonds()):
        a, b, length, k = harmonic[0].getBondParameters(i)
        springs[frozenset((a, b))] = (length.value_in_unit(NM), k.value_in_unit(KJ_PER_NM2))

    kT = BOLTZMANN * config.temperature
    movers, anchors, r0, sigma = [], [], [], []
    for i in range(constrained.getNumConstraints()):
        a, b, _distance = constrained.getConstraintParameters(i)
        if (spring := springs.get(frozenset((a, b)))) is None:
            raise ValueError(
                f"constrained bond {a}-{b} has no HarmonicBondForce term in the unconstrained "
                "build, so there is nothing to draw from"
            )
        # the lighter atom moves; for a bond to hydrogen that is the hydrogen
        mass_a = constrained.getParticleMass(a).value_in_unit(unit.dalton)
        mass_b = constrained.getParticleMass(b).value_in_unit(unit.dalton)
        mover, anchor = (a, b) if mass_a < mass_b else (b, a)

        movers.append(mover)
        anchors.append(anchor)
        r0.append(spring[0])
        sigma.append(np.sqrt(kT / spring[1]))

    movers = np.array(movers, dtype=int)
    if len(np.unique(movers)) != len(movers):
        raise ValueError(
            "an atom moves in more than one constrained bond, so the draws would overwrite each "
            "other; resampling assumes each constrained bond has its own free end"
        )

    return movers, np.array(anchors, dtype=int), np.array(r0), np.array(sigma)
