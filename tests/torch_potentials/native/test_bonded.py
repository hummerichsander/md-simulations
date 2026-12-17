"""Bond, angle and torsion kernels: RB parity on villin's dihedrals, the sign convention and geometry limits."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.kernels import bonded  # noqa: E402

from .parity import (  # noqa: E402
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    openmm_terms,
)


def _system(n: int, *forces) -> openmm.System:
    """A system of ``n`` unit-mass particles holding ``forces``."""
    system = openmm.System()
    for _ in range(n):
        system.addParticle(1.0)
    for force in forces:
        system.addForce(force)
    return system


def _rb_villin(fixture) -> openmm.System:
    """Villin's proper dihedrals as an ``RBTorsionForce`` with seeded coefficients (kJ/mol)."""
    (periodic,) = [
        f for f in fixture.system.getForces() if type(f).__name__ == "PeriodicTorsionForce"
    ]
    rng = np.random.default_rng(5)
    rb = openmm.RBTorsionForce()
    for i in range(periodic.getNumTorsions()):
        a, b, c, d = periodic.getTorsionParameters(i)[:4]
        rb.addTorsion(a, b, c, d, *rng.normal(0.0, 5.0, 6).tolist())
    return _system(fixture.system.getNumParticles(), rb)


def test_rb_torsion_parity_on_villin(fixture_systems):
    """``RBTorsionForce`` on villin's dihedrals equals OpenMM on every conformer, twice differentiable."""
    fixture = fixture_systems["villin-amber14-vac"]
    system = _rb_villin(fixture)
    assert system.getForce(0).getNumTorsions() > 100
    for pos in fixture.conformers:
        assert_parity(system, pos, "RBTorsionForce")
    assert_double_backward(system_spec(system), fixture.conformers[0])


def test_rb_equals_periodic_cosine_series(fixture_systems):
    """RB with ψ = φ - 180° on a known series: C1 = 1 gives E = -cos(φ) = 1 + cos(φ - π) - 1."""
    pos = fixture_systems["ala2-amber14-vac"].conformers[0]
    quad = (0, 1, 2, 3)
    rb = openmm.RBTorsionForce()
    rb.addTorsion(*quad, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0)
    periodic = openmm.PeriodicTorsionForce()
    periodic.addTorsion(*quad, 1, np.pi, 1.0)  # 1 + cos(φ - π) = 1 - cos(φ)
    n = len(pos)
    rb_system = _system(n, rb)
    ((_, e_rb, _),) = openmm_terms(rb_system, pos)
    ((_, e_p, _),) = openmm_terms(_system(n, periodic), pos)
    assert e_p == pytest.approx(e_rb + 1.0)  # OpenMM itself puts ψ = φ - π in RB
    assert_parity(rb_system, pos, "RBTorsionForce")


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_dihedral_sign_convention(sign):
    """A torsion at +60 and at -60 degrees gets the right sign, checked against OpenMM."""
    phi = sign * np.pi / 3
    pos = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [np.cos(phi), np.sin(phi), 1.0]]
    )
    torch.testing.assert_close(
        bonded.dihedral(torch.tensor(pos), torch.arange(4)[:, None]),
        torch.tensor([phi]),
        rtol=1e-12,
        atol=1e-12,
    )
    periodic = openmm.PeriodicTorsionForce()
    periodic.addTorsion(0, 1, 2, 3, 1, 0.7, 3.0)  # asymmetric in φ
    assert_parity(_system(4, periodic), pos, "PeriodicTorsionForce")


def test_bond_and_angle_parity_synthetic():
    """Plain bonds and angles with a zero-length bond and a fully folded angle match OpenMM."""
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.15, 3.0e5)
    angle = openmm.HarmonicAngleForce()
    angle.addAngle(0, 1, 2, 1.9, 400.0)
    system = _system(3, bond, angle)
    pos = np.array([[0.0, 0.0, 0.0], [0.1, 0.05, 0.0], [0.15, 0.2, 0.1]])
    assert_parity(system, pos)
    assert_double_backward(system_spec(system), pos)


def test_linear_angle_gradient_finite():
    """The angle gradient is finite for a linear and a fully folded (0 and π) angle, as is the bond's at r = 0."""
    angle = openmm.HarmonicAngleForce()
    angle.addAngle(0, 1, 2, 1.9, 400.0)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    system = _system(3, angle, bond)
    collated = collate([system_spec(system)])
    for rows in (
        [[0.0, 0, 0], [0.1, 0, 0], [0.2, 0, 0]],  # θ = π
        [[0.2, 0, 0], [0.1, 0, 0], [0.3, 0, 0]],  # θ = 0
        [[0.0, 0, 0], [0.0, 0, 0], [0.2, 0, 0]],  # zero-length bond
    ):
        x = torch.tensor(rows, dtype=torch.float64, requires_grad=True)
        e = energy(x, collated)
        (g,) = torch.autograd.grad(e.sum(), x)
        assert torch.isfinite(e).all() and torch.isfinite(g).all(), rows


def test_repeated_force_class_and_batching():
    """Two torsion forces in one system make two groups, and a heterogeneous batch equals each alone."""
    first, second = openmm.PeriodicTorsionForce(), openmm.PeriodicTorsionForce()
    first.addTorsion(0, 1, 2, 3, 2, 0.3, 5.0)
    second.addTorsion(0, 1, 2, 3, 3, 0.0, 2.0)
    small = _system(4, first, second)
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    other = _system(2, bond)
    specs = [system_spec(small), system_spec(other)]
    assert len(collate(specs).groups) == 3
    pos = [np.random.default_rng(i).normal(0.0, 0.3, (n, 3)) for i, n in enumerate((4, 2))]
    assert_batch_invariance(specs, pos)
    assert_parity(small, pos[0])
