"""``CustomNonbondedForce`` kernel: the CHARMM table fixture, per-particle suffixes, interaction groups,
exclusions, cutoff and switching (AWSEM ``excl_term``-like), tables, collation and unsupported configurations."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.kernels import custom_nonbonded  # noqa: E402
from md_simulations.torch_potentials.native.spec import UnsupportedForceError  # noqa: E402

from ..parity import (  # noqa: E402
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    subsystem,
)

CLASS = "CustomNonbondedForce"
# openawsem's excl_term: a one-sided quadratic wall at r_excl, for the pairs of one interaction group
EXCL = "k_excl*step(r_excl-r)*(r-r_excl)^2"


def _force(
    expression: str,
    n: int,
    parameters: dict[str, list[float]] | None = None,
    groups=(),
    exclusions=(),
    globals_: dict[str, float] | None = None,
    cutoff: float | None = None,
    switch: float | None = None,
) -> openmm.CustomNonbondedForce:
    """A force over ``n`` particles; ``parameters`` maps each per-particle name to its ``n`` values."""
    force = openmm.CustomNonbondedForce(expression)
    parameters = parameters or {}
    for name in parameters:
        force.addPerParticleParameter(name)
    for name, value in (globals_ or {}).items():
        force.addGlobalParameter(name, value)
    for i in range(n):
        force.addParticle([values[i] for values in parameters.values()])
    for set1, set2 in groups:
        force.addInteractionGroup(set1, set2)
    for pair in exclusions:
        force.addExclusion(*pair)
    if cutoff is None:
        force.setNonbondedMethod(openmm.CustomNonbondedForce.NoCutoff)
    else:
        force.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffNonPeriodic)
        force.setCutoffDistance(cutoff)
    if switch is not None:
        force.setUseSwitchingFunction(True)
        force.setSwitchingDistance(switch)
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


def _parameters(n: int, seed: int = 0) -> dict[str, list[float]]:
    """Two distinct per-particle parameters, ``a`` and ``b``."""
    rng = np.random.default_rng(100 + seed)
    return {"a": rng.uniform(0.5, 3.0, n).tolist(), "b": rng.uniform(-1.0, 1.0, n).tolist()}


def _check(system: openmm.System, n: int, seeds=(0, 1, 2), scale: float = 0.3) -> None:
    """Parity on a few conformers, then a second-derivative check on the first."""
    for seed in seeds:
        assert_parity(system, _positions(n, seed, scale), CLASS)
    assert_double_backward(system_spec(system), _positions(n, seeds[0], scale))


def test_charmm_table_fixture(fixture_systems):
    """CHARMM36's ``acoef(type1, type2)/r^12 - bcoef(type1, type2)/r^6`` over ``Discrete2D`` tables and exclusions."""
    fixture = fixture_systems["villin-charmm36-vac"]
    force = next(f for f in fixture.system.getForces() if type(f).__name__ == CLASS)
    assert force.getNumTabulatedFunctions() == 2 and force.getNumExclusions() > 0
    spec = system_spec(subsystem(fixture.system, CLASS))
    (term,) = spec.terms
    assert term.meta["groups"] == 0 and set(term.particle) == {"type"}
    for pos in fixture.conformers:
        assert_parity(fixture.system, pos, CLASS, spec=spec)


def test_suffixes_follow_the_lower_index_without_groups():
    """Without groups particle 1 is the lower index (``NoCutoff``) or the higher one (``CutoffNonPeriodic``,
    Reference's neighbour-list order), so an asymmetric ``a1*r + b2*r^2`` matches OpenMM either way."""
    n = 6
    system = _system(n, _force("a1*r+b2*r^2+a1*b2", n, _parameters(n), exclusions=[(0, 1), (3, 2)]))
    _check(system, n)
    cut = _system(
        n, _force("a1*r+b2*r^2+a1*b2", n, _parameters(n), exclusions=[(0, 1)], cutoff=0.5)
    )
    _check(cut, n, scale=0.35)
    # swapping the two parameters of the expression changes the energy
    swapped = _system(
        n, _force("b1*r+a2*r^2+b1*a2", n, _parameters(n), exclusions=[(0, 1), (3, 2)])
    )
    pos = _positions(n)
    energies = [
        energy(torch.tensor(pos), collate([system_spec(s)])).item() for s in (system, swapped)
    ]
    assert energies[0] != pytest.approx(energies[1])


@pytest.mark.parametrize(
    "groups",
    [
        [([2], [0])],  # set1 member is particle 1 although its index is higher
        [([0, 2], [2])],
        [([0, 2], [0])],
        [([0, 2, 4], [1, 2, 3])],  # particle 2 in both sets: its pairs run both ways
        [([0, 1, 2], [0, 1, 2])],  # one set against itself: each pair once, the lower index first
        [([0, 1], [2, 3, 4, 5]), ([4, 5], [0, 1])],
        [([0, 1], [])],  # an empty set gives no pairs
    ],
    ids=["high-set1", "set2-subset", "set1-in-set2", "overlap", "self", "two-groups", "empty"],
)
def test_interaction_groups_orientation(groups):
    """Particle 1 is the ``set1`` member, the lower index when both orders qualify; each pair once per group."""
    n = 6
    system = _system(n, _force("a1*r+b2*r^2+a1*b2", n, _parameters(n), groups=groups))
    _check(system, n)


def test_groups_count_a_pair_once_per_group_and_exclusions_drop_it_in_both_modes():
    """A pair in two groups adds its energy twice (OpenMM's Reference), one in both sets of a group counts once,
    excluded pairs drop in either order, and AWSEM's ``excl_term`` (``step`` wall, cutoff, chain exclusions) matches."""
    n, pos = 4, _positions(4)
    once = _system(n, _force("a1*a2*r", n, _parameters(n), groups=[([0, 1], [2, 3])]))
    twice = _system(
        n, _force("a1*a2*r", n, _parameters(n), groups=[([0, 1], [2, 3]), ([0, 1], [2, 3])])
    )
    overlap = _system(
        n, _force("a1*a2*r", n, _parameters(n), groups=[([0, 1], [2, 3]), ([0], [2])])
    )
    value = lambda s: energy(torch.tensor(pos), collate([system_spec(s)])).item()  # noqa: E731
    assert value(twice) == pytest.approx(2.0 * value(once))
    for system in (once, twice, overlap):
        assert_parity(system, pos, CLASS)

    both = _system(n, _force("a1*a2*r", n, _parameters(n), groups=[([0, 1, 2], [0, 1, 2])]))
    plain = _system(n, _force("a1*a2*r", n, _parameters(n), exclusions=[(3, i) for i in range(3)]))
    assert value(both) == pytest.approx(value(plain))
    assert_parity(both, pos, CLASS)

    n = 6
    exclusions = [(0, 1), (3, 2), (4, 5), (1, 4)]
    for groups in ([], [([0, 1, 4], [1, 4, 5]), ([2, 3], [0, 1, 2, 3])]):
        system = _system(
            n, _force("a1*r+b2", n, _parameters(n), groups=groups, exclusions=exclusions)
        )
        _check(system, n)

    n = 10
    cb = [1, 3, 4, 6, 8, 9]
    force = _force(
        EXCL,
        n,
        groups=[(cb, cb)],
        exclusions=[(i, i + 1) for i in range(n - 1)],
        globals_={"k_excl": 8368.0, "r_excl": 0.35},
        cutoff=0.6,
    )
    system = _system(n, force)
    _check(system, n, scale=0.3)
    (term,) = system_spec(system).terms
    assert term.meta["method"] == "CutoffNonPeriodic" and term.meta["cutoff"] == 0.6


@pytest.mark.parametrize("switch", [None, 0.25, 0.0])
def test_cutoff_and_switching(switch):
    """Pairs beyond the cutoff give nothing, a switching function scales the energy beyond ``r_s``, and the long-range flag is inert."""
    n = 8
    system = _system(
        n,
        _force(
            "a1*a2*(r^-4-r^-2)+b1",
            n,
            _parameters(n),
            exclusions=[(0, 1)],
            cutoff=0.5,
            switch=switch,
        ),
    )
    _check(system, n, scale=0.35)
    pos = _positions(n, 0, 0.35)
    r = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    assert ((r > 0.25) & (r < 0.5)).any() and (r > 0.5).any()  # the case exercises both regions

    # OpenMM applies the long-range correction to periodic systems only, so the flag changes nothing here
    force = _force("a1*a2*r^-6", n, _parameters(n), cutoff=0.5)
    force.setUseLongRangeCorrection(True)
    assert_parity(_system(n, force), pos, CLASS)


def test_tables_globals_and_constants():
    """A ``Discrete2DFunction`` of per-particle types, a global and a per-particle parameter; a constant gives one value per pair."""
    n = 7
    sizes = (3, 3)
    table = np.random.default_rng(1).uniform(-2.0, 2.0, sizes[0] * sizes[1]).tolist()
    types = [float(i % 3) for i in range(n)]
    force = _force(
        "tab(t1, t2)/r^6 + w*b1*b2 + k1*r",
        n,
        {"t": types, "b": _parameters(n)["b"], "k": [0.5] * n},
        globals_={"w": 1.5},
        exclusions=[(0, 3)],
    )
    force.addTabulatedFunction("tab", openmm.Discrete2DFunction(*sizes, table))
    _check(_system(n, force), n)

    constant = _system(4, _force("2.5", 4, exclusions=[(0, 1)]))
    assert_parity(constant, _positions(4), CLASS)
    one = _system(1, _force("r", 1))  # no pairs at all
    assert energy(torch.zeros(1, 3, dtype=torch.float64), collate([system_spec(one)])).item() == 0.0


def test_collation_groups_and_batch_invariance():
    """Equal forces share a group across systems of different size; a changed expression, cutoff, switching
    distance or group count makes another; a system without the force contributes zero; two forces of one system
    with one expression keep their own parameters."""

    def system(expression: str, n: int, groups=(), cutoff=0.6, switch=None, seed: int = 0):
        return _system(
            n,
            _force(
                expression, n, _parameters(n, seed), groups=groups, cutoff=cutoff, switch=switch
            ),
        )

    text = "a1*r+b2"
    systems = [
        system(text, 6),
        system(text, 8, seed=1),  # same group as the first
        system("a1*r-b2", 6),  # other expression
        system(text, 6, cutoff=0.5),  # other cutoff
        system(text, 6, cutoff=0.6, switch=0.3),  # switching
        system(text, 7, groups=[([0, 1, 2], [3, 4, 5, 6])]),  # one group
        system(text, 7, groups=[([0, 1, 2], [3, 4, 5, 6]), ([0, 6], [1, 5])]),  # two groups
        _system(5),  # no force at all
    ]
    specs = [system_spec(s) for s in systems]
    assert len(collate(specs).groups) == 6
    positions = [_positions(s.getNumParticles(), i, 0.35) for i, s in enumerate(systems)]
    assert_batch_invariance(specs, positions)
    for s, pos in zip(systems[:-1], positions, strict=False):
        assert_parity(s, pos)

    n = 5
    first = _force("a1*a2*r", n, _parameters(n, 0), exclusions=[(0, 1)])
    second = _force("a1*a2*r", n, _parameters(n, 1), groups=[([0, 1], [2, 3, 4])])
    twice = _system(n, first, second)
    spec = system_spec(twice)
    assert len(spec.terms) == 2 and len(collate([spec]).groups) == 2  # one expression, two forces
    assert_parity(twice, _positions(n), CLASS)


def test_unsupported_configurations_raise():
    """Periodic methods, computed values, energy parameter derivatives, ``Continuous*`` tables and undefined names raise."""
    periodic = _force("r", 2)
    periodic.setNonbondedMethod(openmm.CustomNonbondedForce.CutoffPeriodic)
    with pytest.raises(UnsupportedForceError, match="CutoffPeriodic"):
        custom_nonbonded.from_force(periodic, None)

    computed = _force("a1*c1*r", 2, {"a": [1.0, 2.0]})
    computed.addComputedValue("c", "a1*2")
    with pytest.raises(UnsupportedForceError, match="computed values"):
        system_spec(_system(2, computed))

    derivative = _force("lam*r", 2, globals_={"lam": 1.0})
    derivative.addEnergyParameterDerivative("lam")
    with pytest.raises(UnsupportedForceError, match="derivatives"):
        system_spec(_system(2, derivative))

    continuous = _force("f(r)", 2)
    continuous.addTabulatedFunction("f", openmm.Continuous1DFunction([0.0, 1.0, 4.0], 0.0, 2.0))
    with pytest.raises(UnsupportedForceError, match="Continuous1DFunction"):
        system_spec(_system(2, continuous))

    undefined = _force(
        "kk*r + a", 2, {"a": [1.0, 2.0]}
    )  # ``a`` alone is not defined: only ``a1`` and ``a2``
    with pytest.raises(UnsupportedForceError, match="kk"):
        system_spec(_system(2, undefined))
