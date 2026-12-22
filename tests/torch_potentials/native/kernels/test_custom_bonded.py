"""Custom bond, angle and torsion kernels: globals, name precedence, the torsion's branch cut, collation."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.kernels import custom_bonded  # noqa: E402
from md_simulations.torch_potentials.native.spec import UnsupportedForceError  # noqa: E402

from ..parity import assert_batch_invariance, assert_double_backward, assert_parity  # noqa: E402


def _system(n: int, *forces) -> openmm.System:
    """A system of ``n`` unit-mass particles holding ``forces``."""
    system = openmm.System()
    for _ in range(n):
        system.addParticle(1.0)
    for force in forces:
        system.addForce(force)
    return system


def _positions(n: int, seed: int = 0) -> np.ndarray:
    """Seeded positions (nm) a few tenths of a nanometre apart."""
    return np.random.default_rng(seed).normal(0.0, 0.25, (n, 3))


def test_villin_charmm36_custom_bonds_and_torsions_match_openmm(fixture_systems):
    """The CHARMM fixture's Urey-Bradley-type bonds and improper torsions equal OpenMM on a real conformer."""
    fixture = fixture_systems["villin-charmm36-vac"]
    classes = {type(f).__name__ for f in fixture.system.getForces()}
    assert {"CustomBondForce", "CustomTorsionForce"} <= classes
    for name in ("CustomBondForce", "CustomTorsionForce"):
        assert_parity(fixture.system, fixture.conformers[0], name)


def test_globals_and_per_term_parameters_match_openmm_for_bonds_and_angles():
    """Bond and angle expressions with globals, per-term parameters, sqrt, exp and cos match OpenMM, twice differentiable."""
    force = openmm.CustomBondForce("scale*k*(r-r0)^2 + exp(-r/lam) + sqrt(r)")
    force.addGlobalParameter("scale", 0.7)
    force.addGlobalParameter("lam", 0.3)
    force.addPerBondParameter("k")
    force.addPerBondParameter("r0")
    force.addBond(0, 1, [1000.0, 0.12])
    force.addBond(1, 2, [250.0, 0.2])
    force.addBond(2, 3, [10.0, 0.05])
    system, pos = _system(4, force), _positions(4)
    assert_parity(system, pos, "CustomBondForce")
    assert_double_backward(system_spec(system), pos)

    force = openmm.CustomAngleForce("0.5*k*(theta-theta0)^2 + shift*cos(theta)")
    force.addGlobalParameter("shift", 3.0)
    force.addPerAngleParameter("k")
    force.addPerAngleParameter("theta0")
    force.addAngle(0, 1, 2, [400.0, 1.9])
    force.addAngle(1, 2, 3, [90.0, 2.4])
    system, pos = _system(4, force), _positions(4, 1)
    assert_parity(system, pos, "CustomAngleForce")
    assert_double_backward(system_spec(system), pos)


def test_per_term_parameter_beats_global_and_geometry_beats_both():
    """OpenMM resolves a repeated name as geometry, then per-term parameter, then global; so does the kernel."""
    clash = openmm.CustomBondForce("k*r")
    clash.addGlobalParameter("k", 5.0)
    clash.addPerBondParameter("k")
    clash.addBond(0, 1, [2.0])
    shadow = openmm.CustomBondForce("r*r")
    shadow.addPerBondParameter("r")
    shadow.addBond(0, 1, [7.0])
    pos = _positions(2)
    clash_system = _system(2, clash)
    for system in (clash_system, _system(2, shadow)):
        assert_parity(system, pos, "CustomBondForce")
    r = float(np.linalg.norm(pos[0] - pos[1]))
    e = energy(torch.tensor(pos), collate([system_spec(clash_system)]))
    assert e.item() == pytest.approx(2.0 * r)  # not 5 r


@pytest.mark.parametrize("offset", [-0.02, 0.02, 0.0])
@pytest.mark.parametrize("side", [1.0, -1.0])
def test_custom_torsion_branch_cut(side, offset):
    """Just either side of φ = ±π (and at 0) the angle has OpenMM's value, so a θ-dependent energy matches."""
    phi = side * (np.pi - abs(offset)) if offset else 0.0
    pos = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [np.cos(phi), np.sin(phi), 1.0]]
    )
    force = openmm.CustomTorsionForce("k*(theta-theta0)^2 + 2*theta")
    force.addPerTorsionParameter("k")
    force.addPerTorsionParameter("theta0")
    force.addTorsion(0, 1, 2, 3, [3.0, 0.4])
    system = _system(4, force)
    assert_parity(system, pos, "CustomTorsionForce")
    theta = custom_bonded._geometry("torsion", torch.tensor(pos), torch.arange(4)[:, None])
    assert -np.pi < theta.item() <= np.pi
    assert theta.item() == pytest.approx(phi if offset else 0.0, abs=1e-12)


def test_custom_torsion_with_step():
    """A ``step`` and ``select`` of the torsion angle follow OpenMM on both signs of θ."""
    force = openmm.CustomTorsionForce("step(theta)*a + select(step(-theta), b*theta, 0)")
    force.addGlobalParameter("a", 4.0)
    force.addPerTorsionParameter("b")
    force.addTorsion(0, 1, 2, 3, [1.5])
    system = _system(4, force)
    for seed in range(6):
        assert_parity(system, _positions(4, seed), "CustomTorsionForce")


def test_constant_expression_and_empty_force():
    """An expression without variables still gives one energy per term; a force without terms is no term."""
    force = openmm.CustomBondForce("2.5")
    force.addBond(0, 1, [])
    force.addBond(1, 2, [])
    system = _system(3, force, openmm.CustomAngleForce("theta"))
    assert_parity(system, _positions(3), "CustomBondForce")
    assert len(system_spec(system).terms) == 1


def test_periodic_and_unsupported_forces_raise():
    """A periodic force, energy parameter derivatives and an undefined name raise ``UnsupportedForceError``."""
    periodic = openmm.CustomBondForce("r")
    periodic.addBond(0, 1, [])
    periodic.setUsesPeriodicBoundaryConditions(True)
    assert periodic.usesPeriodicBoundaryConditions()
    with pytest.raises(UnsupportedForceError, match="CustomBondForce"):
        custom_bonded.from_force(periodic, None)
    system = _system(2, periodic)
    system.setDefaultPeriodicBoxVectors((2, 0, 0), (0, 2, 0), (0, 0, 2))
    with pytest.raises(UnsupportedForceError, match="CustomBondForce"):
        system_spec(system)

    derivative = openmm.CustomAngleForce("lam*theta")
    derivative.addGlobalParameter("lam", 1.0)
    derivative.addEnergyParameterDerivative("lam")
    derivative.addAngle(0, 1, 2, [])
    with pytest.raises(UnsupportedForceError, match="derivatives"):
        system_spec(_system(3, derivative))

    undefined = openmm.CustomTorsionForce("kk*theta")
    undefined.addTorsion(0, 1, 2, 3, [])
    with pytest.raises(UnsupportedForceError, match="kk"):
        system_spec(_system(4, undefined))


def test_collation_groups_and_batch_invariance():
    """Equal expressions share a group, a different expression or global value makes another; the batch matches each alone."""

    def bond(expression: str, scale: float, n: int = 3) -> openmm.System:
        force = openmm.CustomBondForce(expression)
        force.addGlobalParameter("scale", scale)
        force.addPerBondParameter("k")
        for i in range(n - 1):
            force.addBond(i, i + 1, [100.0 * (i + 1)])
        return _system(n, force)

    angle = openmm.CustomAngleForce("scale*theta^2")
    angle.addGlobalParameter("scale", 2.0)
    angle.addAngle(0, 1, 2, [])
    systems = [
        bond("scale*k*r^2", 1.0),
        bond("scale*k*r^2", 1.0, 4),  # same group as the first
        bond("scale*k*r^2", 2.0),  # other global
        bond("scale*k*r", 1.0),  # other expression
        _system(3, angle),
    ]
    specs = [system_spec(s) for s in systems]
    assert len(collate(specs).groups) == 4
    positions = [_positions(s.getNumParticles(), i) for i, s in enumerate(systems)]
    assert_batch_invariance(specs, positions)
    for system, pos in zip(systems, positions, strict=True):
        assert_parity(system, pos)
