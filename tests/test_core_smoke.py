import logging
from pathlib import Path

import openmm
import openmm.app as app
import openmm.unit as unit
from openmm import Vec3

from md_simulations.config.base import AmberConfig
from md_simulations.core.reporters import add_standard_reporters
from md_simulations.core.runner import run_simulation_loop, save_structure
from md_simulations.core.summary import write_simulation_summary
from md_simulations.core.system import BuiltSystem


def _tiny_built() -> BuiltSystem:
    """Build a self-contained 2-particle harmonic system (no data files needed)."""
    topology = app.Topology()
    chain = topology.addChain()
    residue = topology.addResidue("AR2", chain)
    argon = app.Element.getBySymbol("Ar")
    topology.addAtom("A1", argon, residue)
    topology.addAtom("A2", argon, residue)

    system = openmm.System()
    system.addParticle(39.948)
    system.addParticle(39.948)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.2, 1000.0)
    system.addForce(bond)

    return BuiltSystem(topology, system, [Vec3(0, 0, 0), Vec3(0.2, 0, 0)] * unit.nanometer)


def _tiny_simulation() -> app.Simulation:
    """The 2-particle system as a simulation on OpenMM's default platform."""
    return _tiny_built().simulation(300.0, friction=1.0, timestep=0.002)


def test_simulation_seed_platform_and_box() -> None:
    """``BuiltSystem.simulation`` seeds the integrator, honours the platform and sets the box."""
    built = _tiny_built()
    built.box_vectors = (Vec3(3, 0, 0), Vec3(0, 3, 0), Vec3(0, 0, 3)) * unit.nanometer

    def make() -> app.Simulation:
        return built.simulation(
            300.0,
            friction=1.0,
            timestep=0.002,
            integrator="langevin",
            seed=7,
            platform="Reference",
        )

    positions = []
    for _ in range(2):  # one after the other: the Reference platform shares one RNG
        simulation = make()
        assert isinstance(simulation.integrator, openmm.LangevinIntegrator)
        assert simulation.context.getPlatform().getName() == "Reference"
        assert simulation.integrator.getRandomNumberSeed() == 7
        box = simulation.context.getState().getPeriodicBoxVectors(asNumpy=True)
        assert box.value_in_unit(unit.nanometer)[0][0] == 3.0
        simulation.context.setVelocitiesToTemperature(300.0, 1)
        simulation.step(5)
        state = simulation.context.getState(getPositions=True)
        positions.append(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))
    assert (positions[0] == positions[1]).all()

    default = built.simulation(300.0, friction=1.0, timestep=0.002)
    assert isinstance(default.integrator, openmm.LangevinMiddleIntegrator)


def test_core_reporters_and_loop(tmp_path: Path) -> None:
    """Reporters + run loop + final-structure write produce the standard outputs."""
    simulation = _tiny_simulation()
    simulation.minimizeEnergy()

    add_standard_reporters(simulation, tmp_path, report_interval=2, output_freq=2, num_steps=10)
    run_simulation_loop(simulation, num_steps=10, output_freq=2)
    save_structure(
        simulation, tmp_path / "final_structure.pdb", logging.getLogger("test"), "final structure"
    )

    for name in ("trajectory.dcd", "energies.csv", "forces.npy", "final_structure.pdb"):
        f = tmp_path / name
        assert f.exists(), f"missing output {name}"
        assert f.stat().st_size > 0


def test_initial_structure_and_summary(tmp_path: Path) -> None:
    """Initial frame and parameter summary are written with expected content."""
    simulation = _tiny_simulation()
    config = AmberConfig(system="ala2", output_subdir="x", input_pdb="a.pdb")

    save_structure(simulation, tmp_path / "initial_structure.pdb", label="initial structure")
    write_simulation_summary(tmp_path, config, simulation)

    initial = tmp_path / "initial_structure.pdb"
    summary = tmp_path / "simulation_summary.txt"
    assert initial.exists() and initial.stat().st_size > 0
    assert summary.exists()

    text = summary.read_text()
    assert "Simulation summary" in text
    assert "Ensemble" in text
    assert "Timestep" in text
    assert "Simulated time" in text
    assert "OpenMM" in text


def test_implicit_summary_omits_water_model(tmp_path: Path) -> None:
    """An implicit-solvent config reports GB, not a (meaningless) water model."""
    simulation = _tiny_simulation()
    config = AmberConfig(
        system="cln",
        output_subdir="x",
        input_pdb="a.pdb",
        implicit_solvent=True,
        forcefield=["amber14-all.xml", "implicit/gbn2.xml"],
    )
    assert config.implicit_solvent

    write_simulation_summary(tmp_path, config, simulation)
    text = (tmp_path / "simulation_summary.txt").read_text()
    assert "Water model" not in text
    assert "Solvent padding" not in text
    assert "Implicit solvent" in text
