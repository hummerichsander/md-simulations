import argparse
from pathlib import Path

import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.core.system import BuiltSystem
from md_simulations.sampling.umbrella import (
    identify_dihedral_atoms,
    run_single_umbrella_window,
    setup_system,
    window_simulation,
)

ALA2_PDB = Path(__file__).parent.parent / "examples/multiscale_ala2/data/pdbs/ala2.pdb"


def _args(output_dir: Path) -> argparse.Namespace:
    return argparse.Namespace(
        temperature=300.0,
        friction=1.0,
        timestep=0.002,
        force_constant=100.0,
        num_equilibration_steps=10,
        gradual_heating=False,
        num_umbrella_samples=20,
        output_freq=10,
        output_dir=str(output_dir),
        platform="Reference",
    )


@pytest.fixture(scope="module")
def vacuum_ala2() -> BuiltSystem:
    """Alanine dipeptide in vacuum, built the way setup_system builds the solvated one."""
    pdb = app.PDBFile(str(ALA2_PDB))
    forcefield = app.ForceField("amber14-all.xml")
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.addHydrogens(forcefield)
    system = forcefield.createSystem(modeller.topology, nonbondedMethod=app.NoCutoff)
    return BuiltSystem(modeller.topology, system, modeller.positions)


def test_window_runs_and_writes_files(vacuum_ala2: BuiltSystem, tmp_path: Path) -> None:
    """One window of a few steps on the Reference platform writes its PDB, DCD and dihedrals."""
    phi_atoms, psi_atoms = identify_dihedral_atoms(vacuum_ala2.topology)
    ok = run_single_umbrella_window(
        vacuum_ala2, phi_atoms, psi_atoms, -60.0, -45.0, tmp_path, _args(tmp_path)
    )
    assert ok
    name = "phi_-060.00_psi_-045.00"
    assert (tmp_path / f"{name}_equilibrated.pdb").stat().st_size > 0
    assert (tmp_path / f"{name}.dcd").stat().st_size > 0
    rows = (tmp_path / f"{name}_dihedrals.txt").read_text().splitlines()
    assert len(rows) == 3  # header, steps 10 and 20 of the production run


def test_windows_do_not_share_forces(vacuum_ala2: BuiltSystem, tmp_path: Path) -> None:
    """Each window gets its own system copy: the base system and other windows keep their forces."""
    phi_atoms, psi_atoms = identify_dihedral_atoms(vacuum_ala2.topology)
    n_base = vacuum_ala2.system.getNumForces()
    args = _args(tmp_path)
    first = window_simulation(vacuum_ala2, phi_atoms, psi_atoms, -60.0, -45.0, args)
    second = window_simulation(vacuum_ala2, phi_atoms, psi_atoms, 60.0, 45.0, args)
    assert vacuum_ala2.system.getNumForces() == n_base
    assert first.system.getNumForces() == second.system.getNumForces() == n_base + 2
    assert first.system is not second.system


def test_water_box_vectors_reach_the_context() -> None:
    """The solvated system carries the Modeller's box, and the context uses exactly it."""
    args = _args(Path("."))
    built = setup_system(str(ALA2_PDB), ["amber14-all.xml", "amber14/tip3pfb.xml"], padding=1.0)
    topology_box = built.topology.getPeriodicBoxVectors()
    assert topology_box is not None and built.box_vectors is not None
    phi_atoms, psi_atoms = identify_dihedral_atoms(built.topology)
    simulation = window_simulation(built, phi_atoms, psi_atoms, -60.0, -45.0, args)
    box = simulation.context.getState().getPeriodicBoxVectors()
    for got, want in zip(box, topology_box, strict=True):
        for a, b in zip(
            got.value_in_unit(unit.nanometer), want.value_in_unit(unit.nanometer), strict=True
        ):
            assert a == pytest.approx(b)
    assert isinstance(simulation.integrator, openmm.LangevinMiddleIntegrator)
