import argparse
import math
from pathlib import Path

import mdtraj as md
import numpy as np
import openmm
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.core.system import BuiltSystem
from md_simulations.sampling import umbrella
from md_simulations.sampling.umbrella import (
    add_umbrella_potential,
    identify_dihedral_atoms,
    run_grid_umbrella_sampling,
    run_single_umbrella_window,
    setup_system,
    window_simulation,
)

ALA2_PDB = Path(__file__).parents[2] / "examples/multiscale_ala2/data/pdbs/ala2.pdb"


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


def _energy(built: BuiltSystem) -> float:
    """Return the potential energy of *built* at its own positions, in kJ/mol, on the Reference platform."""
    simulation = built.simulation(300.0, friction=1.0, timestep=0.002, platform="Reference")
    state = simulation.context.getState(getEnergy=True)
    return state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)


def test_the_bias_is_the_harmonic_of_the_displacement_from_the_centre(
    vacuum_ala2: BuiltSystem,
) -> None:
    """The added energy is k/2 times the squared phi and psi offsets from their centres, in radians."""
    phi_atoms, psi_atoms = identify_dihedral_atoms(vacuum_ala2.topology)
    xyz = np.array(vacuum_ala2.positions.value_in_unit(unit.nanometer))[None]
    angles = md.compute_dihedrals(
        md.Trajectory(xyz, md.Topology.from_openmm(vacuum_ala2.topology)), [phi_atoms, psi_atoms]
    )[0]
    phi_0, psi_0 = np.degrees(angles) + np.array([20.0, -35.0])
    k = 100.0

    system = openmm.XmlSerializer.deserialize(openmm.XmlSerializer.serialize(vacuum_ala2.system))
    add_umbrella_potential(system, phi_atoms, psi_atoms, phi_0, psi_0, k)
    biased = _energy(BuiltSystem(vacuum_ala2.topology, system, vacuum_ala2.positions))

    expected = 0.5 * k * (math.radians(20.0) ** 2 + math.radians(35.0) ** 2)
    assert biased - _energy(vacuum_ala2) == pytest.approx(expected, rel=1e-4)


def test_a_centre_at_the_seam_biases_by_the_minimum_image_offset() -> None:
    """A torsion at +175 against centres at -180 and -170 costs the 5 and 15 degree offsets, not 355 and 345.

    The unwrapped bias returns a plausible wrong number instead of raising, hence this test."""
    a = math.radians(175.0)
    system = openmm.System()
    for _ in range(4):
        system.addParticle(1.0)
    positions = [(1.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (math.cos(a), math.sin(a), 1.0)]
    atoms = (0, 1, 2, 3)
    k = 100.0

    add_umbrella_potential(system, atoms, atoms, -180.0, -170.0, k)
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions(positions)
    energy = (
        context.getState(getEnergy=True).getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    )

    expected = 0.5 * k * (math.radians(5.0) ** 2 + math.radians(15.0) ** 2)
    assert energy == pytest.approx(expected, rel=1e-9)


def test_the_grid_runs_every_window_on_the_full_circle(
    vacuum_ala2: BuiltSystem, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The grid steps phi and psi through [-180, 180) and the summary counts a failed window."""
    windows: list[tuple[float, float]] = []

    def fake_window(built, phi_atoms, psi_atoms, phi, psi, output_dir, args) -> bool:
        windows.append((float(phi), float(psi)))
        return (phi, psi) != (60.0, -60.0)

    monkeypatch.setattr(umbrella, "setup_system", lambda *a, **k: vacuum_ala2)
    monkeypatch.setattr(umbrella, "run_single_umbrella_window", fake_window)
    args = _args(tmp_path)
    args.num_grid_points, args.input_pdb = 3, str(ALA2_PDB)
    args.forcefield, args.ph, args.padding, args.water_model = [], 7.0, 1.0, "tip3p"

    run_grid_umbrella_sampling(args)

    angles = [-180.0, -60.0, 60.0]
    assert windows == [(phi, psi) for phi in angles for psi in angles]
    summary = (tmp_path / "grid_summary.txt").read_text()
    assert "Successful: 8" in summary and "Failed (NaN/errors): 1" in summary


def test_a_topology_without_a_middle_residue_has_no_ramachandran_atoms() -> None:
    """Phi and psi need a residue with a neighbour on both sides."""
    topology = app.PDBFile(str(ALA2_PDB)).topology
    modeller = app.Modeller(topology, app.PDBFile(str(ALA2_PDB)).positions)
    modeller.delete([r for r in modeller.topology.residues() if r.index > 0])

    with pytest.raises(RuntimeError, match="phi/psi"):
        identify_dihedral_atoms(modeller.topology)
