"""Support module: a two-argon OpenMM engine that runs without data files."""

import openmm
import openmm.app as app
import openmm.unit as unit
from openmm import Vec3

from md_simulations.config.base import AmberConfig
from md_simulations.engines.base import BuiltSystem, OpenMMEngine


class ArgonEngine(OpenMMEngine):
    """OpenMM engine on a harmonic pair of argon atoms."""

    def build_system(self) -> BuiltSystem:
        """Build the 2-particle system."""
        topology = app.Topology()
        residue = topology.addResidue("AR2", topology.addChain())
        argon = app.Element.getBySymbol("Ar")
        topology.addAtom("A1", argon, residue)
        topology.addAtom("A2", argon, residue)

        system = openmm.System()
        system.addParticle(39.948)
        system.addParticle(39.948)
        bond = openmm.HarmonicBondForce()
        bond.addBond(0, 1, 0.2, 1000.0)
        system.addForce(bond)
        positions = [Vec3(0, 0, 0), Vec3(0.2, 0, 0)] * unit.nanometer
        return BuiltSystem(topology=topology, system=system, positions=positions)


def argon_config(**kwargs) -> AmberConfig:
    """Build a tiny AMBER config for :class:`ArgonEngine`; keyword arguments override its fields."""
    fields = dict(
        system="argon",
        output_subdir="argon/pair_300K",
        input_pdb="a.pdb",
        num_steps=10,
        output_freq=2,
        report_interval=2,
    )
    return AmberConfig(**(fields | kwargs))
