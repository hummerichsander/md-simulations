from pathlib import Path

import numpy as np
import openmm
import openmm.unit as unit
import pytest

from md_simulations.config.base import MartiniConfig
from md_simulations.engines.martini_openmm import MartiniEngine

from .conftest import LOG


def _engine(root: Path | None, **fields) -> MartiniEngine:
    """The engine of the two-chain ``a.gro``/``a.top`` pair under *root*, whose ITP is in ``itp/``."""
    config = MartiniConfig(
        system="chains",
        output_subdir="chains",
        input_gro="a.gro",
        top="a.top",
        include_dir="itp",
        **fields,
    )
    return MartiniEngine(config, root, LOG)


def _restricted_angle_energy(system: openmm.System, positions: np.ndarray) -> float:
    """The energy in kJ/mol of the restricted-bending force alone, on the Reference platform."""
    (force,) = (f for f in system.getForces() if isinstance(f, openmm.CustomAngleForce))
    force.setForceGroup(1)
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(positions)
    energy = context.getState(getEnergy=True, groups={1}).getPotentialEnergy()
    return energy.value_in_unit(unit.kilojoule_per_mole)


def test_the_topology_is_read_through_the_include_dir_with_two_field_defaults(
    martini_root: Path,
) -> None:
    """The ITP is found in ``include_dir`` and a MARTINI3 ``[ defaults ]`` of two fields parses into a periodic system."""
    built = _engine(martini_root).build_system()

    assert built.system.getNumParticles() == built.topology.getNumAtoms() == 6
    assert built.system.usesPeriodicBoundaryConditions()
    assert built.box_vectors[0][0].value_in_unit(unit.nanometer) == 4.0
    assert not any(isinstance(f, openmm.MonteCarloBarostat) for f in built.system.getForces())


def test_a_restricted_angle_has_the_martini_energy(martini_root: Path) -> None:
    """Each type-10 angle adds ``k/2 (cos t - cos t0)^2 / sin^2 t`` to the system, which plain GROMACS parsing would drop.

    It exists because a dropped angle term returns a plausible, merely floppier, chain."""
    system = _engine(martini_root).build_system().system
    chain = np.array(
        [[0.0, 0.0, 0.0], [0.47, 0.0, 0.0], [0.47, 0.47, 0.0]]
    )  # 90 degrees at the middle bead
    positions = np.concatenate([chain + 1.0, chain + 3.0])

    assert _restricted_angle_energy(system, positions) == pytest.approx(
        2 * 0.5 * 25.0 * np.cos(np.radians(120.0)) ** 2
    )


def test_a_pressure_adds_a_barostat_at_the_configs_state(martini_root: Path) -> None:
    """Only a configured pressure adds the Monte Carlo barostat, held at the config's temperature."""
    system = _engine(martini_root, pressure=1.0, temperature=310.0).build_system().system
    (barostat,) = (f for f in system.getForces() if isinstance(f, openmm.MonteCarloBarostat))

    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == 1.0
    assert barostat.getDefaultTemperature().value_in_unit(unit.kelvin) == 310.0


def test_a_relative_input_needs_a_data_root() -> None:
    """Without a data root a relative GRO path cannot be resolved."""
    with pytest.raises(ValueError, match="data root"):
        _engine(None).build_system()


def test_scoring_a_topology_is_not_implemented(martini_root: Path) -> None:
    """The engine does not parameterise a caller's topology and says which engine it is."""
    with pytest.raises(NotImplementedError, match="martini"):
        _engine(martini_root).scoring_system(None)  # type: ignore[arg-type]
