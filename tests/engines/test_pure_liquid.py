from pathlib import Path

import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.config.base import PureLiquidConfig
from md_simulations.engines.pure_liquid import PureLiquidEngine

from .conftest import LOG


def _engine(root: Path | None, pdb: str = "box.pdb", **fields) -> PureLiquidEngine:
    """The engine of the water box *pdb* under *root*, with the TIP3P-FB force field."""
    config = PureLiquidConfig(
        system="water",
        output_subdir="water",
        input_pdb=pdb,
        forcefield=["amber14/tip3pfb.xml"],
        **fields,
    )
    return PureLiquidEngine(config, root, LOG)


def _force(system: openmm.System, kind: type) -> openmm.Force:
    """The one force of type *kind* in *system*."""
    (force,) = (f for f in system.getForces() if isinstance(f, kind))
    return force


def test_the_box_is_built_periodic_with_pme(water_box: Path) -> None:
    """The system is periodic with PME at 1.2 nm, and carries the box the PDB declares."""
    built = _engine(water_box).build_system()
    nonbonded = _force(built.system, openmm.NonbondedForce)
    box = np.asarray(built.box_vectors.value_in_unit(unit.nanometer))

    assert built.system.usesPeriodicBoundaryConditions()
    assert nonbonded.getNonbondedMethod() == openmm.NonbondedForce.PME
    assert nonbonded.getCutoffDistance().value_in_unit(unit.nanometer) == 1.2
    assert np.diag(box).tolist() == [2.5, 2.5, 2.5]


def test_the_liquid_keeps_its_atoms_and_density_under_a_barostat_at_the_configs_state(
    water_box: Path,
) -> None:
    """Nothing is added to the PDB's box, so its density is the system's, and the barostat holds the config's pressure and temperature.

    It exists because an added solvent or a rescaled box still returns a plausible NPT system."""
    pdb = app.PDBFile(str(water_box / "box.pdb"))
    built = _engine(water_box, pressure=2.0, temperature=310.0).build_system()
    barostat = _force(built.system, openmm.MonteCarloBarostat)

    assert built.system.getNumParticles() == pdb.topology.getNumAtoms()
    assert np.array_equal(
        np.asarray(built.positions.value_in_unit(unit.nanometer)),
        np.asarray(pdb.positions.value_in_unit(unit.nanometer)),
    )
    mass = sum(
        built.system.getParticleMass(i).value_in_unit(unit.dalton)
        for i in range(built.system.getNumParticles())
    )
    edge = built.system.getDefaultPeriodicBoxVectors()[0][0].value_in_unit(unit.nanometer)
    assert mass / edge**3 / 602.214 == pytest.approx(0.96, abs=0.02)  # g/mL of 501 TIP3P-FB waters
    assert barostat.getDefaultPressure().value_in_unit(unit.bar) == 2.0
    assert barostat.getDefaultTemperature().value_in_unit(unit.kelvin) == 310.0


def test_a_pdb_without_a_box_raises(water_box: Path, tmp_path: Path) -> None:
    """A structure with no periodic box is refused by OpenMM's PME setup, since the engine needs a pre-built box."""
    lines = (water_box / "box.pdb").read_text().splitlines()
    (tmp_path / "open.pdb").write_text("\n".join(x for x in lines if not x.startswith("CRYST1")))
    with pytest.raises(ValueError, match="periodic box"):
        _engine(tmp_path, "open.pdb").build_system()


def test_a_relative_input_needs_a_data_root() -> None:
    """Without a data root a relative PDB path cannot be resolved."""
    with pytest.raises(ValueError, match="data root"):
        _engine(None).build_system()


def test_scoring_a_topology_is_not_implemented(water_box: Path) -> None:
    """The engine does not parameterise a caller's topology and says which engine it is."""
    with pytest.raises(NotImplementedError, match="pure_liquid"):
        _engine(water_box).scoring_system(app.Topology())
