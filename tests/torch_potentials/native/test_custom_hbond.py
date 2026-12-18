"""``CustomHbondForce`` kernel: a villin-backbone case (donors N/H/CA, acceptors O/C/CA, a ``Discrete2D``
table, exclusions, a cutoff on ``d1-a1``), ``-1`` placeholder particles, exclusions by list index, shared
particles, collation across samples with different donors and acceptors, and unsupported configurations."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.expressions import (  # noqa: E402
    ExpressionError,
    compile_expression,
)
from md_simulations.torch_potentials.native.kernels import custom_hbond  # noqa: E402
from md_simulations.torch_potentials.native.spec import UnsupportedForceError  # noqa: E402

from .parity import (  # noqa: E402
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
)

CLASS = "CustomHbondForce"
# a hydrogen-bond-like energy: a 12-10 well on the d1-a1 distance, weighted by two angles, a dihedral and a table
BACKBONE = (
    "tab(kd, ka)*eps*(5*(r0/r)^12-6*(r0/r)^10)*cos(theta)^2*cos(psi)^2*(1+cos(phi)^2);"
    "r=distance(a1,d1); theta=angle(d2,d1,a1); psi=angle(a2,a1,d1); phi=dihedral(a3,a2,a1,d1)"
)


def _force(
    expression: str,
    donors,
    acceptors,
    donor_parameters: dict[str, list[float]] | None = None,
    acceptor_parameters: dict[str, list[float]] | None = None,
    exclusions=(),
    globals_: dict[str, float] | None = None,
    cutoff: float | None = None,
) -> openmm.CustomHbondForce:
    """A force over ``donors`` and ``acceptors`` (particle triples); each parameter maps a name to its values."""
    force = openmm.CustomHbondForce(expression)
    donor_parameters, acceptor_parameters = donor_parameters or {}, acceptor_parameters or {}
    for name in donor_parameters:
        force.addPerDonorParameter(name)
    for name in acceptor_parameters:
        force.addPerAcceptorParameter(name)
    for name, value in (globals_ or {}).items():
        force.addGlobalParameter(name, value)
    for k, atoms in enumerate(donors):
        force.addDonor(*atoms, [v[k] for v in donor_parameters.values()])
    for k, atoms in enumerate(acceptors):
        force.addAcceptor(*atoms, [v[k] for v in acceptor_parameters.values()])
    for pair in exclusions:
        force.addExclusion(*pair)
    if cutoff is None:
        force.setNonbondedMethod(openmm.CustomHbondForce.NoCutoff)
    else:
        force.setNonbondedMethod(openmm.CustomHbondForce.CutoffNonPeriodic)
        force.setCutoffDistance(cutoff)
    return force


def _system(n: int, *forces) -> openmm.System:
    """A system of ``n`` unit-mass particles holding ``forces``."""
    system = openmm.System()
    for _ in range(n):
        system.addParticle(1.0)
    for force in forces:
        system.addForce(force)
    return system


def _positions(n: int, seed: int = 0, scale: float = 0.3) -> np.ndarray:
    """Seeded positions (nm), a few tenths of a nanometre apart."""
    return np.random.default_rng(seed).normal(0.0, scale, (n, 3))


def _check(system: openmm.System, n: int, seeds=(0, 1, 2), scale: float = 0.3) -> None:
    """Parity on a few conformers, then a second-derivative check on the first."""
    for seed in seeds:
        assert_parity(system, _positions(n, seed, scale), CLASS)
    assert_double_backward(system_spec(system), _positions(n, seeds[0], scale))


def _backbone(topology, cutoff: float | None = 1.0) -> tuple[openmm.CustomHbondForce, int, int]:
    """The villin backbone as donors N/H/CA and acceptors O/C/CA (a proline has no H), with the
    donor/acceptor pairs of residues at most one apart excluded; returns the force and both counts."""
    donors, acceptors, d_residue, a_residue = [], [], [], []
    for residue in topology.residues():
        atoms = {a.name: a.index for a in residue.atoms()}
        if "H" in atoms:
            donors.append((atoms["N"], atoms["H"], atoms["CA"]))
            d_residue.append(residue.index)
        if "O" in atoms:
            acceptors.append((atoms["O"], atoms["C"], atoms["CA"]))
            a_residue.append(residue.index)
    exclusions = [
        (i, j)
        for i, di in enumerate(d_residue)
        for j, aj in enumerate(a_residue)
        if abs(di - aj) <= 1
    ]
    force = _force(
        BACKBONE,
        donors,
        acceptors,
        {"kd": [float(i % 2) for i in range(len(donors))]},
        {"ka": [float(j % 2) for j in range(len(acceptors))]},
        exclusions=exclusions,
        globals_={"eps": 4.0, "r0": 0.29},
        cutoff=cutoff,
    )
    force.addTabulatedFunction("tab", openmm.Discrete2DFunction(2, 2, [1.0, 0.5, -0.25, 2.0]))
    return force, len(donors), len(acceptors)


def test_villin_backbone(fixture_systems):
    """Donors N/H/CA, acceptors O/C/CA, a ``Discrete2D`` table, exclusions and a cutoff on ``d1-a1``."""
    fixture = fixture_systems["villin-amber14-vac"]
    force, n_donors, n_acceptors = _backbone(fixture.topology)
    system = _system(fixture.system.getNumParticles(), force)
    assert force.getNumExclusions() > 0 and n_donors > 20 and n_acceptors > 20
    spec = system_spec(system)
    (term,) = spec.terms
    assert term.kernel == "custom_hbond" and term.meta["cutoff"] == 1.0
    for pos in fixture.conformers:
        assert_parity(system, pos, CLASS)
    assert_double_backward(spec, fixture.conformers[0])
    # the cutoff on d1-a1 splits the pairs: some are kept, some dropped
    pos = fixture.conformers[0]
    d1 = np.array([force.getDonorParameters(i)[0] for i in range(n_donors)])
    a1 = np.array([force.getAcceptorParameters(i)[0] for i in range(n_acceptors)])
    r = np.linalg.norm(pos[d1][:, None] - pos[a1][None], axis=-1)
    assert (r < 1.0).any() and (r >= 1.0).any()


def test_placeholder_particles():
    """``-1`` for an absent ``d2, d3, a2, a3`` parses; an expression that reads none of them matches OpenMM."""
    n = 8
    donors = [(0, 1, -1), (2, -1, -1), (3, 4, 5), (6, -1, 7)]
    acceptors = [(5, -1, -1), (7, 1, -1), (1, 0, 2)]
    # d2 is absent for donor 1 and a2 for acceptor 0, so the expression reads d1 and a1 only
    force = _force(
        "kd*ka*distance(d1,a1)^2 + kd*distance(d1,a1)",
        donors,
        acceptors,
        {"kd": [1.0, 2.0, 0.5, -1.5]},
        {"ka": [0.5, 1.5, -2.0]},
        exclusions=[(0, 1), (3, 2)],
    )
    _check(_system(n, force), n)
    # donors with d2 only (no d3), acceptors with a2 only: an angle at d1 and at a1
    two = _force(
        "kd*ka*distance(d1,a1)*(2+cos(angle(d2,d1,a1)))+cos(angle(a2,a1,d1))",
        [(0, 1, -1), (2, 3, -1)],
        [(4, 5, -1), (6, 7, -1)],
        {"kd": [1.0, 2.0]},
        {"ka": [3.0, -1.0]},
        cutoff=0.8,
    )
    system = _system(n, two)
    _check(system, n, scale=0.35)
    spec = system_spec(system)
    assert (
        spec.terms[0].indices["atoms"] >= 0
    ).all()  # a placeholder never reaches collation as -1


def test_reading_an_absent_particle_raises():
    """OpenMM crashes on an expression that reads a particle a donor or acceptor lacks; the kernel raises."""
    absent_donor = _force("distance(d1,a1)*angle(d2,d1,a1)", [(0, 1, 2), (3, -1, -1)], [(4, 5, 6)])
    with pytest.raises(UnsupportedForceError, match="reads d2.*donor"):
        system_spec(_system(7, absent_donor))
    absent_acceptor = _force("distance(d1,a3)", [(0, 1, 2)], [(4, 5, -1)])
    with pytest.raises(UnsupportedForceError, match="reads a3.*acceptor"):
        system_spec(_system(7, absent_acceptor))
    ok = _force("distance(d1,a1)*angle(d2,d1,a1)", [(0, 1, 2), (3, 2, -1)], [(4, 5, -1)])
    system_spec(_system(7, ok))  # d3 and a2/a3 are not read


def test_exclusions_are_list_indices_and_donors_may_share_particles():
    """An exclusion names the donor and acceptor by list index; donors and acceptors may share particles,
    and two donors on the same particles keep their own parameters and exclusions."""
    n = 6
    donors = [(0, 1, 2), (0, 1, 2), (3, 4, 5), (1, 2, 3)]
    acceptors = [
        (4, 5, 0),
        (2, 0, 1),
        (5, 3, 1),
    ]  # acceptor 1 shares all its particles with donor 0 and 1
    expression = "kd*ka*distance(d1,a1)+0.3*kd*angle(d2,d1,a1)"
    parameters = ({"kd": [1.0, -2.0, 0.7, 1.3]}, {"ka": [0.4, 1.1, -0.6]})
    force = _force(expression, donors, acceptors, *parameters, exclusions=[(1, 0), (0, 2), (3, 1)])
    with_exclusions = _system(n, force)
    _check(with_exclusions, n)
    # the exclusions change the energy: without them the same force sums more pairs
    kept = _force(expression, donors, acceptors, *parameters)
    pos = torch.tensor(_positions(n))
    value = lambda s: energy(pos, collate([system_spec(s)])).item()  # noqa: E731
    assert value(_system(n, kept)) != pytest.approx(value(with_exclusions))


@pytest.mark.parametrize("cutoff", [0.45, 0.8])
def test_cutoff_acts_on_d1_and_a1_only(cutoff):
    """A pair whose ``d1-a1`` distance is within the cutoff counts with all its other geometry, however far."""
    n = 8
    donors = [(0, 1, 2), (3, 4, 5)]
    acceptors = [(6, 7, 0), (1, 2, 3), (7, 5, 4)]
    force = _force(
        "kd*(distance(d2,a2)+0.5*distance(d3,a3))*ka",
        donors,
        acceptors,
        {"kd": [1.0, 2.0]},
        {"ka": [1.0, -1.5, 0.5]},
        cutoff=cutoff,
    )
    _check(_system(n, force), n, scale=0.35)
    pos = _positions(n, 0, 0.35)
    r = np.linalg.norm(
        pos[[d[0] for d in donors]][:, None] - pos[[a[0] for a in acceptors]][None], axis=-1
    )
    assert (r < cutoff).any() and (r >= cutoff).any()


def test_one_dimensional_table_and_globals():
    """A ``Discrete1D`` table of a per-donor type, a global and an acceptor parameter."""
    n = 6
    force = _force(
        "w*tab(kd)*ka*distance(d1,a1)",
        [(0, 1, 2), (1, 2, 3), (2, 3, 4)],
        [(3, 4, 5), (5, 0, 1)],
        {"kd": [0.0, 2.0, 1.0]},
        {"ka": [1.0, 2.0]},
        globals_={"w": 1.5},
    )
    force.addTabulatedFunction("tab", openmm.Discrete1DFunction([0.5, -1.0, 3.0]))
    _check(_system(n, force), n)


def test_collation_groups_and_batch_invariance():
    """Equal forces share a group across systems with different donors and acceptors (the acceptor count aside);
    the batch gives each sample its own pairs; a sample without donors or without the force contributes zero."""

    def system(
        n_donors: int, n_acceptors: int, n: int = 8, expression="kd*ka*distance(d1,a1)", cutoff=None
    ):
        donors = [(i % n, (i + 1) % n, (i + 2) % n) for i in range(n_donors)]
        acceptors = [(n - 1 - i, (i + 5) % n, (i + 1) % n) for i in range(n_acceptors)]
        rng = np.random.default_rng(n_donors * 10 + n_acceptors)
        return _system(
            n,
            _force(
                expression,
                donors,
                acceptors,
                {"kd": rng.uniform(0.5, 2.0, n_donors).tolist()},
                {"ka": rng.uniform(0.5, 2.0, n_acceptors).tolist()},
                exclusions=[(0, 0)] if n_donors and n_acceptors else [],
                cutoff=cutoff,
            ),
        )

    systems = [
        system(3, 2),
        system(5, 2, n=9),  # same group as the first: only the donor count differs
        system(3, 3),  # another acceptor count: another group
        system(3, 2, expression="kd*ka*distance(d1,a1)^2"),  # another expression
        system(3, 2, cutoff=0.7),  # another cutoff
        system(0, 2),  # no donors: no term
        _system(5),  # no force at all
    ]
    specs = [system_spec(s) for s in systems]
    assert len(collate(specs).groups) == 4
    positions = [_positions(s.getNumParticles(), i, 0.35) for i, s in enumerate(systems)]
    assert_batch_invariance(specs, positions)
    for s, pos in zip(systems, positions, strict=True):
        if s.getNumForces():
            assert_parity(s, pos)
    batched = energy(torch.tensor(np.concatenate(positions)), collate(specs))
    assert batched[5].item() == 0.0 and batched[6].item() == 0.0


def test_two_forces_of_one_system_are_separate_groups():
    """Two hydrogen-bond forces with one expression keep their own donors, acceptors and parameters."""
    n = 6
    expression = "kd*ka*distance(d1,a1)"
    first = _force(expression, [(0, 1, 2)], [(3, 4, 5)], {"kd": [1.0]}, {"ka": [2.0]})
    second = _force(
        expression, [(1, 2, 3), (4, 5, 0)], [(2, 3, 4)], {"kd": [0.5, 3.0]}, {"ka": [1.0]}
    )
    system = _system(n, first, second)
    spec = system_spec(system)
    assert len(spec.terms) == 2 and len(collate([spec]).groups) == 2
    assert_parity(system, _positions(n), CLASS)


def test_unsupported_configurations_raise():
    """Periodic methods, duplicate names, ``Continuous*`` tables and undefined names raise."""
    periodic = _force("distance(d1,a1)", [(0, 1, 2)], [(3, 4, 5)])
    periodic.setNonbondedMethod(openmm.CustomHbondForce.CutoffPeriodic)
    with pytest.raises(UnsupportedForceError, match="CutoffPeriodic"):
        custom_hbond.from_force(periodic, None)

    twice = _force("k*distance(d1,a1)", [(0, 1, 2)], [(3, 4, 5)], {"k": [1.0]}, {"k": [2.0]})
    with pytest.raises(UnsupportedForceError, match="twice"):
        system_spec(_system(6, twice))
    shared = _force(
        "k*distance(d1,a1)", [(0, 1, 2)], [(3, 4, 5)], {"k": [1.0]}, globals_={"k": 1.0}
    )
    with pytest.raises(UnsupportedForceError, match="twice"):
        system_spec(_system(6, shared))

    continuous = _force("f(distance(d1,a1))", [(0, 1, 2)], [(3, 4, 5)])
    continuous.addTabulatedFunction("f", openmm.Continuous1DFunction([0.0, 1.0, 4.0], 0.0, 2.0))
    with pytest.raises(UnsupportedForceError, match="Continuous1DFunction"):
        system_spec(_system(6, continuous))

    undefined = _force("kk*distance(d1,a1)", [(0, 1, 2)], [(3, 4, 5)])
    with pytest.raises(UnsupportedForceError, match="kk"):
        system_spec(_system(6, undefined))


def test_particle_names_are_compiled_by_name():
    """``distance(a1, d1)`` and friends lower to the coordinates of their own names; other names raise."""
    names = ("d1", "d2", "d3", "a1", "a2", "a3")
    expression = compile_expression("distance(a1,d1)+angle(d2,d1,a1)", particles=names)
    assert expression.variables == ("xa1", "xd1", "xd2", "ya1", "yd1", "yd2", "za1", "zd1", "zd2")
    for text in ("distance(d1,p2)", "distance(d1,xd1)", "angle(d1,d2)", "dihedral(d1,d2,d3)"):
        with pytest.raises(ExpressionError):
            compile_expression(text, particles=names)
    with pytest.raises(ExpressionError, match="unknown function"):
        compile_expression("distance(d1,a1)")
    one = {"xd1": 0.0, "yd1": 0.0, "zd1": 0.0, "xa1": 3.0, "ya1": 4.0, "za1": 0.0}
    assert compile_expression("distance(a1,d1)", particles=names)(one).item() == pytest.approx(5.0)
    # the integer form keeps its meaning
    assert compile_expression("distance(p1,p2)", particles=2).variables == (
        "x1", "x2", "y1", "y2", "z1", "z2",
    )  # fmt: skip


@pytest.mark.parametrize("block", [1, 5, 1 << 22])
def test_blocked_donor_acceptor_pairs_equal_the_unblocked_ones(block):
    """The bipartite build in blocks of donors gives the same pairs in the same order as one block, cutoff included."""
    n = 10

    donors = [(k, (k + 1) % n, (k + 2) % n) for k in range(4)]
    acceptors = [((k + 3) % n, (k + 4) % n, (k + 5) % n) for k in range(3)]
    force = _force("distance(d1,a1)", donors, acceptors, exclusions=[(0, 1), (1, 0)], cutoff=0.5)
    collated = collate([system_spec(_system(n, force))] * 3)
    pos = torch.tensor(_positions(3 * n, 5, 0.4))
    ((_, term),) = [g for g in collated.groups.values() if g[0] == "custom_hbond"]
    batch = collated.particles
    whole = custom_hbond._donor_acceptor_pairs(term, batch, pos, 0.5)
    parts = custom_hbond._donor_acceptor_pairs(term, batch, pos, 0.5, block=block)
    everything = custom_hbond._donor_acceptor_pairs(term, batch, pos, None)
    assert whole[0].numel() and whole[0].numel() < everything[0].numel()
    assert all(torch.equal(a, b) for a, b in zip(whole, parts, strict=True))
