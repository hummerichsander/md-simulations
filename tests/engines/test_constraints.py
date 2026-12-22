from collections.abc import Callable

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from md_simulations.engines.amber import AmberEngine
from md_simulations.engines.constraints import constrained_bond_parameters


def _spring_lengths(system: openmm.System) -> dict[frozenset[int], float]:
    """The equilibrium length in nm of every harmonic bond, keyed by its atom pair."""
    force = next(f for f in system.getForces() if isinstance(f, openmm.HarmonicBondForce))
    pairs = (force.getBondParameters(i) for i in range(force.getNumBonds()))
    return {frozenset((a, b)): length.value_in_unit(unit.nanometer) for a, b, length, _ in pairs}


def test_every_constrained_bond_comes_back_with_its_spring(
    ala3_amber: Callable[..., AmberEngine],
) -> None:
    """The bonds hbonds constrains are returned once each, lighter atom first, with the flexible build's r0."""
    engine = ala3_amber("none")
    movers, anchors, r0, sigma = constrained_bond_parameters(engine.config, engine.data_root)

    constrained = ala3_amber("hbonds").build_system().system
    flexible = engine.build_system()
    atoms = list(flexible.topology.atoms())
    springs = _spring_lengths(flexible.system)

    assert len(movers) == constrained.getNumConstraints() > 0
    assert {atoms[i].element.symbol for i in movers} == {"H"}
    assert {atoms[i].element.symbol for i in anchors} <= {"C", "N", "O"}
    assert np.allclose(r0, [springs[frozenset(p)] for p in zip(movers, anchors, strict=True)])
    assert (sigma > 0).all() and sigma.shape == r0.shape


def test_constraints_none_keeps_every_bond_a_spring(
    ala3_amber: Callable[..., AmberEngine],
) -> None:
    """The flexible build holds one spring for each constraint the hbonds build turned into a rigid bond."""
    constrained = ala3_amber("hbonds").build_system().system
    flexible = ala3_amber("none").build_system().system

    def n_springs(system: openmm.System) -> int:
        return len(_spring_lengths(system))

    assert flexible.getNumConstraints() == 0
    assert n_springs(flexible) == n_springs(constrained) + constrained.getNumConstraints()


def test_a_constrained_config_is_refused(ala3_amber: Callable[..., AmberEngine]) -> None:
    """The springs of a constrained bond are deleted by OpenMM, so a config that constrains is an error."""
    engine = ala3_amber("hbonds")
    with pytest.raises(ValueError, match="constraints: none"):
        constrained_bond_parameters(engine.config, engine.data_root)


def test_two_constrained_bonds_may_not_share_a_free_end(
    ala3_amber: Callable[..., AmberEngine],
) -> None:
    """Constraining every bond gives an atom two constrained bonds, so the resampler's draws would overwrite each other."""
    engine = ala3_amber("none")
    with pytest.raises(ValueError, match="more than one constrained bond"):
        constrained_bond_parameters(engine.config, engine.data_root, constrained_as="allbonds")
