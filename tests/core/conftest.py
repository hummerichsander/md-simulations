import openmm
import openmm.app as app
import openmm.unit as unit
import pytest
from openmm import Vec3

from md_simulations.core.system import BuiltSystem

N_ARGON = 50
BOX_NM = 3.0


@pytest.fixture(scope="session")
def argon_system() -> BuiltSystem:
    """A periodic 50-particle argon lattice with a Lennard-Jones force and no solvent.

    :return: The built system; read-only, tests that change a system copy it first."""
    topology = app.Topology()
    residue = topology.addResidue("AR", topology.addChain())
    argon = app.Element.getBySymbol("Ar")
    for i in range(N_ARGON):
        topology.addAtom(f"A{i}", argon, residue)

    system = openmm.System()
    nonbonded = openmm.NonbondedForce()
    nonbonded.setNonbondedMethod(openmm.NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(1.0 * unit.nanometer)
    for _ in range(N_ARGON):
        system.addParticle(39.948)
        nonbonded.addParticle(0.0, 0.34, 0.996)
    system.addForce(nonbonded)
    system.addForce(openmm.CMMotionRemover())
    system.setDefaultPeriodicBoxVectors(Vec3(BOX_NM, 0, 0), Vec3(0, BOX_NM, 0), Vec3(0, 0, BOX_NM))

    positions = [Vec3(0.4 * (i % 5), 0.4 * (i // 5 % 5), 0.4 * (i // 25)) for i in range(N_ARGON)]
    box = (Vec3(BOX_NM, 0, 0), Vec3(0, BOX_NM, 0), Vec3(0, 0, BOX_NM)) * unit.nanometer
    return BuiltSystem(topology, system, positions * unit.nanometer, box)


@pytest.fixture
def simulation(argon_system: BuiltSystem) -> app.Simulation:
    """The argon system as a fresh Langevin simulation on the Reference platform.

    A new one per test: the tests step it and attach reporters to it."""
    return argon_system.simulation(
        300.0, friction=1.0, timestep=0.002, integrator="langevin", seed=1, platform="Reference"
    )
