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
    "method",
    [
        openmm.NonbondedForce.CutoffPeriodic,
        openmm.NonbondedForce.Ewald,
        openmm.NonbondedForce.PME,
        openmm.NonbondedForce.LJPME,
    ],
)
def test_periodic_methods_raise(method):
    """A periodic or Ewald method raises ``UnsupportedForceError`` naming the force."""
    system = _nonbonded(PARTICLES, method=method)
    with pytest.raises(UnsupportedForceError, match="NonbondedForce"):
        system_spec(system)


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
@pytest.mark.parametrize("eps_rf", [1.0, 4.0, 78.3])
@pytest.mark.parametrize(
    "cutoff, switch", [(0.45, None), (0.45, 0.3), (0.6, None), (0.6, 0.5), (2.0, None), (2.0, 0.5)]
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


def test_pairs_beyond_cutoff_contribute_nothing_with_zero_gradient():
    """Two particles beyond ``r_c`` have zero energy and an exactly zero gradient."""
    system = _cutoff(0.5, 78.3, 0.4, particles=PARTICLES[:2])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.7, 0.1, 0.0]], requires_grad=True)
    e = energy(pos, collate([system_spec(system)]))
    assert e.item() == 0.0
    (grad,) = torch.autograd.grad(e.sum(), pos)
    assert torch.count_nonzero(grad) == 0
    assert_parity(system, pos.detach().numpy(), "NonbondedForce")


def test_pair_exactly_at_the_cutoff_is_dropped_and_one_just_inside_is_kept():
    """OpenMM keeps ``r < r_c``: a pair at ``r = r_c`` gives zero energy, one 1e-9 nm inside does not."""
    system = _cutoff(0.5, 78.3, None, particles=PARTICLES[:2])
    spec = collate([system_spec(system)])
    on = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    inside = np.array([[0.0, 0.0, 0.0], [0.5 - 1e-9, 0.0, 0.0]])
    assert energy(torch.tensor(on), spec).item() == 0.0
    assert energy(torch.tensor(inside), spec).item() != 0.0
    assert_parity(system, inside, "NonbondedForce")


def test_cutoff_parameters_enter_the_key():
    """Cutoff, ``eps_rf`` and switching distance are in ``meta``, so differing forces collate apart."""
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


def test_heterogeneous_cutoff_batch():
    """Samples with different cutoffs, switching and sizes in one pass equal each alone."""
    systems = [
        _cutoff(0.45, 1.0),
        _cutoff(0.6, 78.3, 0.5, [(0, 1, 0.1, 0.25, 0.3)]),
        _nonbonded(PARTICLES[:3]),
        _cutoff(0.6, 78.3, 0.5, particles=PARTICLES[:3]),
    ]
    positions = [POS, POS, POS[:3], POS[:3]]
    assert_batch_invariance([system_spec(s) for s in systems], positions)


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
