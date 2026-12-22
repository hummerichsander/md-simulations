"""``NonbondedForce`` kernel: exceptions replace their pair, exclusions make no term, cutoff, reaction field,
switching; periodic methods raise."""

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

from ..parity import (  # noqa: E402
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
    """Plain pairs of unequal particles (one with sigma = epsilon = 0) match OpenMM, twice differentiable, also 0.12 nm apart."""
    system = _nonbonded(PARTICLES)
    assert_parity(system, POS, "NonbondedForce")
    assert_double_backward(system_spec(system), POS)
    close = POS.copy()
    close[1] = close[0] + [0.12, 0.0, 0.0]
    assert_parity(system, close, "NonbondedForce")
    assert_parity(_nonbonded(PARTICLES, [(0, 1, -0.2, 0.3, 0.6)]), close, "NonbondedForce")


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


def test_zero_exceptions_are_exclusions_and_partial_ones_are_indexed_terms():
    """``chargeProd = epsilon = 0`` drops the pair from the sum and adds no indexed term; one that keeps the
    Lennard-Jones or the Coulomb interaction is an indexed term."""
    excluded = _nonbonded(PARTICLES, [(0, 1, 0.0, 0.3, 0.0), (2, 3, 0.0, 0.0, 0.0)])
    (term,) = system_spec(excluded).terms
    assert term.n_terms == 0
    assert term.pairs["exceptions"].shape == (2, 2)
    assert_parity(excluded, POS, "NonbondedForce")

    partial = _nonbonded(PARTICLES, [(0, 1, 0.0, 0.3, 0.4), (2, 3, 0.2, 0.0, 0.0)])
    (term,) = system_spec(partial).terms
    assert term.n_terms == 2
    assert_parity(partial, POS, "NonbondedForce")
    assert_double_backward(system_spec(partial), POS)


def _cutoff(cutoff, eps_rf=78.3, switch=None, exceptions=(), particles=PARTICLES) -> openmm.System:
    """A ``CutoffNonPeriodic`` system with ``cutoff``, reaction-field dielectric and optional switching."""
    system = _nonbonded(particles, exceptions, openmm.NonbondedForce.CutoffNonPeriodic)
    force = system.getForce(0)
    force.setCutoffDistance(cutoff)
    force.setReactionFieldDielectric(eps_rf)
    if switch is not None:
        force.setUseSwitchingFunction(True)
        force.setSwitchingDistance(switch)
    return system


# Pair distances 0.31, 0.41, 0.69, 0.55, 0.63, 0.63 straddle the cutoffs below.
@pytest.mark.parametrize(
    "cutoff, switch, eps_rf",
    [(0.45, None, 78.3), (0.45, 0.3, 4.0), (0.6, 0.5, 1.0), (2.0, None, 4.0)],
)
def test_cutoff_reaction_field_and_switching_parity(cutoff, switch, eps_rf):
    """Reaction field (``eps_rf = 1`` gives ``k_rf = 0`` but ``c_rf = 1/r_c``) and switching match OpenMM."""
    system = _cutoff(cutoff, eps_rf, switch)
    assert_parity(system, POS, "NonbondedForce")
    assert_double_backward(system_spec(system), POS)


def test_exceptions_cutoff():
    """Exceptions and exclusions get neither the cutoff nor the reaction field, even beyond ``r_c``."""
    far = np.array([[0.0, 0.0, 0.0], [0.9, 0.0, 0.0], [0.0, 0.8, 0.0], [0.5, 0.5, 0.6]])
    exceptions = [(0, 1, -0.2, 0.3, 0.4), (2, 3, 0.0, 0.0, 0.0), (0, 2, 0.0, 0.3, 0.5)]
    for switch in (None, 0.3):
        system = _cutoff(0.5, 4.0, switch, exceptions)
        assert_parity(system, far, "NonbondedForce")
        assert_parity(system, POS, "NonbondedForce")
    # An exception pair beyond the cutoff still carries its plain Coulomb energy.
    only = _cutoff(0.5, 4.0, None, [(0, 1, -0.2, 0.3, 0.0)], PARTICLES[:2])
    spec = system_spec(only)
    e = float(energy(torch.tensor(far[:2]), collate([spec]))[0])
    assert e == pytest.approx(138.93545764438198 * -0.2 / 0.9, rel=1e-12)


def test_the_cutoff_is_exclusive_and_beyond_it_nothing_contributes():
    """Beyond ``r_c`` the energy and gradient are exactly zero; OpenMM keeps ``r < r_c``, so ``r = r_c`` gives zero and 1e-9 nm inside does not."""
    system = _cutoff(0.5, 78.3, 0.4, particles=PARTICLES[:2])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.7, 0.1, 0.0]], requires_grad=True)
    e = energy(pos, collate([system_spec(system)]))
    assert e.item() == 0.0
    (grad,) = torch.autograd.grad(e.sum(), pos)
    assert torch.count_nonzero(grad) == 0
    assert_parity(system, pos.detach().numpy(), "NonbondedForce")

    plain = _cutoff(0.5, 78.3, None, particles=PARTICLES[:2])
    spec = collate([system_spec(plain)])
    on = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    inside = np.array([[0.0, 0.0, 0.0], [0.5 - 1e-9, 0.0, 0.0]])
    assert energy(torch.tensor(on), spec).item() == 0.0
    assert energy(torch.tensor(inside), spec).item() != 0.0
    assert_parity(plain, inside, "NonbondedForce")


def test_batches_group_by_cutoff_parameters_and_equal_each_sample_alone():
    """Cutoff, ``eps_rf`` and switching are part of the key, so differing forces collate apart; heterogeneous
    samples, one without the force and one with two ``NonbondedForce``s, equal each alone."""
    specs = [
        system_spec(_cutoff(0.6, 78.3, 0.5)),
        system_spec(_cutoff(0.6, 78.3, 0.5)),
        system_spec(_cutoff(0.45, 78.3, 0.5)),
        system_spec(_cutoff(0.6, 1.0, 0.5)),
        system_spec(_cutoff(0.6, 78.3, 0.4)),
        system_spec(_cutoff(0.6, 78.3)),
        system_spec(_nonbonded(PARTICLES)),
    ]
    keys = [spec.terms[0].key for spec in specs]
    assert keys[0] == keys[1]
    assert len(set(keys)) == 6
    assert specs[0].terms[0].meta["cutoff"] == 0.6 and specs[0].terms[0].meta["switch"] == 0.5
    assert specs[5].terms[0].meta["switch"] is None

    a = _nonbonded(PARTICLES, [(0, 1, 0.1, 0.25, 0.3)])
    b = _nonbonded(PARTICLES[:3], [(1, 2, 0.0, 0.3, 0.0)])
    bond = openmm.HarmonicBondForce()
    bond.addBond(0, 1, 0.1, 1000.0)
    c = openmm.System()
    for _ in range(2):
        c.addParticle(1.0)
    c.addForce(bond)
    cut = _cutoff(0.6, 78.3, 0.5, [(0, 1, 0.1, 0.25, 0.3)])
    two = _nonbonded(PARTICLES)
    second = openmm.NonbondedForce()
    for q, sigma, eps in PARTICLES:
        second.addParticle(q, sigma, eps)
    second.addException(0, 2, 0.0, 0.3, 0.0)
    second.setNonbondedMethod(openmm.NonbondedForce.NoCutoff)
    two.addForce(second)
    assert len(collate([system_spec(two)]).groups) == 2
    assert_parity(two, POS, "NonbondedForce")  # two forces add, as in OpenMM
    systems, positions = [a, c, b, cut], [POS, POS[:2], POS[:3], POS]
    specs = [system_spec(s) for s in systems]
    assert_batch_invariance(specs, positions)
    energies = energy(torch.tensor(np.concatenate(positions)), collate(specs))
    assert energies[1] == pytest.approx(0.5 * 1000.0 * (np.linalg.norm(POS[0] - POS[1]) - 0.1) ** 2)
    ((_, e_a, _),) = openmm_terms(a, POS)
    ((_, e_b, _),) = openmm_terms(b, POS[:3])
    torch.testing.assert_close(energies[[0, 2]], torch.tensor([e_a, e_b]), rtol=1e-9, atol=1e-9)


def test_periodic_methods_and_parameter_offsets_raise():
    """A periodic or Ewald method, and global-parameter offsets, raise ``UnsupportedForceError`` rather than drop silently."""
    for method in (
        openmm.NonbondedForce.CutoffPeriodic,
        openmm.NonbondedForce.Ewald,
        openmm.NonbondedForce.PME,
        openmm.NonbondedForce.LJPME,
    ):
        with pytest.raises(UnsupportedForceError, match="NonbondedForce"):
            system_spec(_nonbonded(PARTICLES, method=method))

    system = _nonbonded(PARTICLES)
    force = system.getForce(0)
    force.addGlobalParameter("lambda", 1.0)
    force.addParticleParameterOffset("lambda", 0, 0.1, 0.0, 0.0)
    with pytest.raises(UnsupportedForceError, match="offsets"):
        system_spec(system)
