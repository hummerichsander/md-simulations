"""``OpenMMCalculator``: an ASE calculator over an OpenMM ``Context``, driven through ``Potential``.

OpenMM works in nm and kJ/mol, ASE in A and eV, so the unit tests compare the torch result with a
second ``Context`` of the same system rather than with ASE's own numbers."""

import numpy as np
import pytest
import torch
from openmm import (
    Context,
    HarmonicBondForce,
    NonbondedForce,
    Platform,
    System,
    VerletIntegrator,
    unit,
)

from md_simulations.torch_potentials import Potential
from md_simulations.torch_potentials.calculators.openmm import OpenMMCalculator

from ..traj_util import make_traj

DIATOMIC_POS_NM = np.array([[0.0, 0.0, 0.0], [0.17, 0.01, 0.0]])


def _reference_context(system: System) -> Context:
    """Build a double-precision Reference-platform context for ``system``."""
    integrator = VerletIntegrator(1.0 * unit.femtosecond)  # unused for single-point
    platform = Platform.getPlatformByName("Reference")
    return Context(system, integrator, platform)


def _diatomic_system(group_bond: int = 0, group_nb: int = 0) -> System:
    """A two-particle system: stiff harmonic bond + Lennard-Jones nonbonded."""
    system = System()
    system.addParticle(16.0)
    system.addParticle(16.0)

    bond = HarmonicBondForce()
    bond.addBond(0, 1, 0.15 * unit.nanometer, 4.0e5)  # r0 = 0.15 nm, k stiff but smooth
    bond.setForceGroup(group_bond)
    system.addForce(bond)

    nb = NonbondedForce()
    nb.addParticle(0.0, 0.3, 0.5)  # charge e, sigma nm, epsilon kJ/mol
    nb.addParticle(0.0, 0.3, 0.5)
    nb.setForceGroup(group_nb)
    system.addForce(nb)
    return system


@pytest.fixture
def diatomic_pot() -> Potential:
    """A ``Potential`` over the diatomic OpenMM system (all force groups)."""
    context = _reference_context(_diatomic_system())
    traj = make_traj(["O", "O"], DIATOMIC_POS_NM)
    return Potential(traj.topology, OpenMMCalculator(context))


def test_openmm_gradcheck(diatomic_pot: Potential) -> None:
    """``gradcheck`` through the real OpenMM context validates units and sign."""
    x = torch.tensor(DIATOMIC_POS_NM, dtype=torch.float64, requires_grad=True)

    assert torch.autograd.gradcheck(diatomic_pot, (x,), atol=1e-5)


def test_energy_and_forces_are_openmms_in_kjmol_and_nm(diatomic_pot: Potential) -> None:
    """The torch energy and ``-x.grad`` equal a plain OpenMM context's energy and forces."""
    x = torch.tensor(DIATOMIC_POS_NM, dtype=torch.float64, requires_grad=True)
    energy = diatomic_pot(x)
    energy.backward()

    reference = _reference_context(_diatomic_system())
    reference.setPositions(DIATOMIC_POS_NM * unit.nanometer)
    state = reference.getState(getEnergy=True, getForces=True)
    e_ref = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    f_ref = state.getForces(asNumpy=True).value_in_unit(unit.kilojoule_per_mole / unit.nanometer)

    assert np.isclose(energy.item(), e_ref, rtol=1e-6)
    np.testing.assert_allclose(-x.grad.numpy(), f_ref, rtol=1e-6, atol=1e-6)


def test_from_system_matches_manual_context() -> None:
    """``OpenMMCalculator.from_system`` matches a hand-wired context."""
    traj = make_traj(["O", "O"], DIATOMIC_POS_NM)
    x = torch.tensor(DIATOMIC_POS_NM, dtype=torch.float64)

    manual = Potential(traj.topology, OpenMMCalculator(_reference_context(_diatomic_system())))(
        x
    ).item()
    from_sys = Potential(
        traj.topology,
        OpenMMCalculator.from_system(
            _diatomic_system(), DIATOMIC_POS_NM * unit.nanometer, platform="Reference"
        ),
    )(x).item()

    assert np.isclose(manual, from_sys, atol=1e-6)


def test_force_group_subset() -> None:
    """Force groups select a subset of terms; the parts sum to the whole."""
    context = _reference_context(_diatomic_system(group_bond=0, group_nb=1))
    traj = make_traj(["O", "O"], DIATOMIC_POS_NM)
    x = torch.tensor(DIATOMIC_POS_NM, dtype=torch.float64)

    e_all = Potential(traj.topology, OpenMMCalculator(context, groups=-1))(x).item()
    e_bond = Potential(traj.topology, OpenMMCalculator(context, groups={0}))(x).item()
    e_nb = Potential(traj.topology, OpenMMCalculator(context, groups={1}))(x).item()

    assert not np.isclose(e_bond, e_all)
    assert np.isclose(e_all, e_bond + e_nb, atol=1e-6)


def test_the_periodic_box_reaches_the_context() -> None:
    """A box given to ``Potential`` replaces the system's default one in the context."""
    box = np.eye(3)  # nm; the system's own default box is twice as large
    positions = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0]])  # 0.1 nm apart through the boundary
    system = _diatomic_system()
    nonbonded = next(f for f in system.getForces() if isinstance(f, NonbondedForce))
    nonbonded.setNonbondedMethod(NonbondedForce.CutoffPeriodic)
    nonbonded.setCutoffDistance(0.45)
    system.setDefaultPeriodicBoxVectors(*(2 * np.eye(3)))

    reference = _reference_context(system)
    reference.setPeriodicBoxVectors(*box)
    reference.setPositions(positions * unit.nanometer)
    state = reference.getState(getEnergy=True)
    e_ref = state.getPotentialEnergy().value_in_unit(unit.kilojoule_per_mole)
    topology = make_traj(["O", "O"], positions).topology
    pot = Potential(topology, OpenMMCalculator(_reference_context(system)))
    x = torch.tensor(positions, dtype=torch.float64)

    in_default_box = pot(x).item()
    in_small_box = pot(x, unitcell_lengths=torch.ones(3)).item()

    assert np.isclose(in_small_box, e_ref, rtol=1e-6)
    assert not np.isclose(in_default_box, e_ref, rtol=1e-3)
