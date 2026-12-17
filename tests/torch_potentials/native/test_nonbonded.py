"""``NonbondedForce`` kernel: exceptions replace their pair, exclusions make no term, cutoffs raise."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import (  # noqa: E402
    UnsupportedForceError,
    collate,
    energy,
    system_spec,
)

from .parity import (  # noqa: E402
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    openmm_terms,
)

POS = np.array([[0.0, 0.0, 0.0], [0.31, 0.02, 0.0], [0.1, 0.4, 0.05], [0.5, 0.45, 0.3]])


def _nonbonded(
    particles: list[tuple[float, float, float]],
    exceptions=(),
    method=openmm.NonbondedForce.NoCutoff,
) -> openmm.System:
    """A system of ``particles`` ``(charge, sigma, epsilon)`` with ``exceptions`` ``(i, j, qq, σ, ε)``."""
    system = openmm.System()
    force = openmm.NonbondedForce()
    for q, sigma, eps in particles:
        system.addParticle(1.0)
        force.addParticle(q, sigma, eps)
    for exception in exceptions:
        force.addException(*exception)
    force.setNonbondedMethod(method)
    system.addForce(force)
    return system


PARTICLES = [(0.4, 0.31, 0.5), (-0.6, 0.28, 0.9), (0.3, 0.35, 0.2), (-0.1, 0.0, 0.0)]


def test_lorentz_berthelot_pairs_without_exceptions():
    """Plain pairs of unequal particles (one with sigma = epsilon = 0) match OpenMM, twice differentiable."""
    system = _nonbonded(PARTICLES)
    assert_parity(system, POS, "NonbondedForce")
    assert_double_backward(system_spec(system), POS)


def test_exception_replaces_pair():
    """A 1-4 style exception gives its pair its own parameters instead of adding to the combined ones."""
    plain = _nonbonded(PARTICLES)
    scaled = _nonbonded(PARTICLES, [(0, 1, 0.1, 0.25, 0.3)])
    assert_parity(scaled, POS, "NonbondedForce")
    ((_, e_plain, _),) = openmm_terms(plain, POS)
    ((_, e_scaled, _),) = openmm_terms(scaled, POS)
    assert e_plain != pytest.approx(e_scaled, abs=1e-3)
    # The exception energy alone, from the same formula: only the other five pairs plus it remain.
    only = _nonbonded([PARTICLES[0], PARTICLES[1]], [(0, 1, 0.1, 0.25, 0.3)])
    ((_, e_pair, _),) = openmm_terms(only, POS[:2])
    spec = system_spec(scaled)
    (term,) = spec.terms
    assert term.indices["atoms"].shape == (2, 1) and term.pairs["exceptions"].shape == (2, 1)
    without = _nonbonded(PARTICLES, [(0, 1, 0.0, 1.0, 0.0)])
    ((_, e_without, _),) = openmm_terms(without, POS)
    assert e_scaled == pytest.approx(e_without + e_pair, abs=1e-9)
    e = float(energy(torch.tensor(POS), collate([spec]))[0])
    assert e == pytest.approx(e_scaled, rel=1e-9)


def test_zero_exceptions_are_exclusions_and_make_no_term():
    """``chargeProd = epsilon = 0`` drops the pair from the sum and adds no indexed term."""
    system = _nonbonded(PARTICLES, [(0, 1, 0.0, 0.3, 0.0), (2, 3, 0.0, 0.0, 0.0)])
    (term,) = system_spec(system).terms
    assert term.n_terms == 0
    assert term.pairs["exceptions"].shape == (2, 2)
    assert_parity(system, POS, "NonbondedForce")


def test_exception_with_only_lennard_jones_or_only_charge():
    """Exceptions that keep one of the two interactions are indexed terms."""
    system = _nonbonded(PARTICLES, [(0, 1, 0.0, 0.3, 0.4), (2, 3, 0.2, 0.0, 0.0)])
    (term,) = system_spec(system).terms
    assert term.n_terms == 2
    assert_parity(system, POS, "NonbondedForce")
    assert_double_backward(system_spec(system), POS)


def test_close_pair_and_exception_parity():
    """Atoms 0.12 nm apart, with and without an exception, match OpenMM (the near-clash case)."""
    pos = POS.copy()
    pos[1] = pos[0] + [0.12, 0.0, 0.0]
    assert_parity(_nonbonded(PARTICLES), pos, "NonbondedForce")
    assert_parity(_nonbonded(PARTICLES, [(0, 1, -0.2, 0.3, 0.6)]), pos, "NonbondedForce")


@pytest.mark.parametrize(
    "method", [openmm.NonbondedForce.CutoffNonPeriodic, openmm.NonbondedForce.CutoffPeriodic]
)
def test_cutoff_methods_raise(method):
    """A non-periodic cutoff (K8 lifts it) and a periodic method raise ``UnsupportedForceError`` naming the force."""
    system = _nonbonded(PARTICLES, method=method)
    with pytest.raises(UnsupportedForceError, match="NonbondedForce"):
        system_spec(system)


def test_parameter_offsets_raise():
    """Global-parameter offsets are not compiled, so they raise rather than drop silently."""
    system = _nonbonded(PARTICLES)
    force = system.getForce(0)
    force.addGlobalParameter("lambda", 1.0)
    force.addParticleParameterOffset("lambda", 0, 0.1, 0.0, 0.0)
    with pytest.raises(UnsupportedForceError, match="offsets"):
        system_spec(system)


def test_heterogeneous_batch_with_a_sample_without_nonbonded():
    """Systems of different size and exceptions, plus one without the force, equal each alone."""
    a = _nonbonded(PARTICLES, [(0, 1, 0.1, 0.25, 0.3)])
    b = _nonbonded(PARTICLES[:3], [(1, 2, 0.0, 0.3, 0.0)])
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    c = openmm.System()
    for _ in range(2):
        c.addParticle(1.0)
    c.addForce(bond)
    systems, positions = [a, c, b], [POS, POS[:2], POS[:3]]
    specs = [system_spec(s) for s in systems]
    assert_batch_invariance(specs, positions)
    energies = energy(torch.tensor(np.concatenate(positions)), collate(specs))
    assert energies[1] == pytest.approx(0.5 * 1000.0 * (np.linalg.norm(POS[0] - POS[1]) - 0.1) ** 2)
    ((_, e_a, _),) = openmm_terms(a, POS)
    ((_, e_b, _),) = openmm_terms(b, POS[:3])
    torch.testing.assert_close(energies[[0, 2]], torch.tensor([e_a, e_b]), rtol=1e-9, atol=1e-9)


def test_two_nonbonded_forces_in_one_system():
    """Two ``NonbondedForce``s in one system are two groups and add, as in OpenMM."""
    system = _nonbonded(PARTICLES)
    second = openmm.NonbondedForce()
    for q, sigma, eps in PARTICLES:
        second.addParticle(q, sigma, eps)
    second.addException(0, 2, 0.0, 0.3, 0.0)
    second.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    system.addForce(second)
    spec = system_spec(system)
    assert len(collate([spec]).groups) == 2
    assert_parity(system, POS, "NonbondedForce")
