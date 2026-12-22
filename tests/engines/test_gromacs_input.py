from pathlib import Path

import openmm
import openmm.unit as unit
import pytest

from md_simulations.config.base import GromacsInputConfig
from md_simulations.engines.gromacs_input import GromacsInputEngine

from .conftest import LOG


def _engine(root: Path | None, **fields) -> GromacsInputEngine:
    """The engine of the argon ``a.gro``/``a.top`` pair under *root*."""
    config = GromacsInputConfig(
        system="argon", output_subdir="argon", input_gro="a.gro", input_top="a.top", **fields
    )
    return GromacsInputEngine(config, root, LOG)


def _force(system: openmm.System, kind: type) -> openmm.Force:
    """The one force of type *kind* in *system*."""
    (force,) = (f for f in system.getForces() if isinstance(f, kind))
    return force


def test_the_pair_builds_a_periodic_system_with_the_gro_positions(lj_root: Path) -> None:
    """Every atom of the topology is a particle, placed where the GRO puts it, in the GRO's box."""
    built = _engine(lj_root).build_system()

    assert built.system.getNumParticles() == built.topology.getNumAtoms() == 8
    assert built.system.usesPeriodicBoundaryConditions()
    assert built.positions[0].value_in_unit(unit.nanometer) == pytest.approx((0.5, 0.5, 0.5))
    assert built.topology.getPeriodicBoxVectors()[0][0].value_in_unit(unit.nanometer) == 3.0


def test_velocities_are_initialised_only_when_the_config_asks(lj_root: Path) -> None:
    """The ``initialize_velocities`` flag of the config is the engine's, and defaults to keeping the GRO's velocities."""
    assert _engine(lj_root, initialize_velocities=True).initialize_velocities is True
    assert _engine(lj_root, initialize_velocities=False).initialize_velocities is False
    assert _engine(lj_root).initialize_velocities is False


def test_the_settings_mimic_gromacs_and_the_barostat_is_opt_in(lj_root: Path) -> None:
    """PME at the config's cutoff with an LJ switch at its distance and no barostat, which only ``use_barostat`` adds.

    It exists because a missing switch changes the energy slightly and never raises."""
    system = _engine(lj_root, nonbonded_cutoff=1.2, switch_distance=1.0).build_system().system
    nonbonded = _force(system, openmm.NonbondedForce)

    assert nonbonded.getNonbondedMethod() == openmm.NonbondedForce.PME
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == 1.2
    assert nonbonded.getUseSwitchingFunction()
    assert nonbonded.getSwitchingDistance().value_in_unit(unit.nanometer) == 1.0
    assert not any(isinstance(f, openmm.MonteCarloBarostat) for f in system.getForces())

    with_barostat = _engine(lj_root, use_barostat=True, pressure=2.0, temperature=310.0)
    barostat = _force(with_barostat.build_system().system, openmm.MonteCarloBarostat)
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == 2.0
    assert barostat.getDefaultTemperature().value_in_unit(unit.kelvin) == 310.0


def test_a_relative_input_needs_a_data_root() -> None:
    """Without a data root a relative GRO path cannot be resolved."""
    with pytest.raises(ValueError, match="data root"):
        _engine(None).build_system()


def test_scoring_a_topology_is_not_implemented(lj_root: Path) -> None:
    """The engine does not parameterise a caller's topology and says which engine it is."""
    with pytest.raises(NotImplementedError, match="gromacs_input"):
        _engine(lj_root).scoring_system(None)  # type: ignore[arg-type]
