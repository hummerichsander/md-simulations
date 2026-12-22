"""Forces that have no potential energy (``CMMotionRemover``, barostats, ``AndersenThermostat``) compile to no term."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.kernels import zero  # noqa: E402
from md_simulations.torch_potentials.native.registry import kernel_for  # noqa: E402

from ..parity import assert_batch_invariance, assert_parity  # noqa: E402

POS = np.array([[0.0, 0.0, 0.0], [0.12, 0.05, 0.0], [0.2, 0.2, 0.1]])


def _forces() -> list[openmm.Force]:
    """One instance of every force class ``zero`` claims, in ``FORCE_CLASSES`` order."""
    return [
        openmm.CMMotionRemover(),
        openmm.MonteCarloBarostat(1.0, 300.0),
        openmm.MonteCarloAnisotropicBarostat(openmm.Vec3(1.0, 1.0, 1.0), 300.0),
        openmm.AndersenThermostat(300.0, 1.0),
    ]


def _bond_system(*forces: openmm.Force) -> openmm.System:
    """Three unit-mass particles with one harmonic bond, then ``forces``."""
    system = openmm.System()
    for _ in range(3):
        system.addParticle(1.0)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    system.addForce(bond)
    for force in forces:
        system.addForce(force)
    return system


def test_every_claimed_class_is_found_and_compiles_to_no_term():
    """The registry resolves each class of ``FORCE_CLASSES`` to this kernel, and ``from_force`` returns no ``TermSpec``."""
    forces = _forces()
    assert tuple(type(f).__name__ for f in forces) == zero.FORCE_CLASSES
    for force in forces:
        assert kernel_for(type(force).__name__) is zero
        assert zero.from_force(force, None) == []


def _energyless_system() -> openmm.System:
    """Three particles holding only the forces of ``_forces``."""
    system = openmm.System()
    for _ in range(3):
        system.addParticle(1.0)
    for force in _forces():
        system.addForce(force)
    return system


def test_a_system_of_energyless_forces_has_no_terms_and_zero_energy():
    """A system holding only these forces has an empty spec and zero energy."""
    spec = system_spec(_energyless_system())
    assert spec.terms == []
    assert energy(torch.tensor(POS), collate([spec])).item() == 0.0


def test_an_energyless_sample_beside_one_with_terms_equals_each_alone():
    """A batch of an empty spec and a bonded one evaluates each as it would alone, in either order."""
    specs = [system_spec(_energyless_system()), system_spec(_bond_system(*_forces()))]
    assert_batch_invariance(specs, [POS, POS])


def test_the_bond_energy_is_untouched_by_the_forces_beside_it():
    """Adding the energyless forces to a bonded system leaves its energy and forces equal to OpenMM's."""
    system = _bond_system(openmm.CMMotionRemover(), openmm.AndersenThermostat(300.0, 1.0))
    assert_parity(system, POS)
    assert len(system_spec(system).terms) == 1
