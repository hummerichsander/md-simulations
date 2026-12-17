"""``CustomGBForce`` kernel: the OBC2 and GBn2 fixtures, an AWSEM burial-like case, asymmetric pair sums and
energy terms, exclusions, cutoff, tables, collation (sparse batches) and unsupported configurations."""

import numpy as np
import pytest

pytest.importorskip("openmm", reason="requires the 'simulate' extra")
import openmm  # noqa: E402
import torch  # noqa: E402

from md_simulations.torch_potentials.native import collate, energy, system_spec  # noqa: E402
from md_simulations.torch_potentials.native.kernels import custom_gb  # noqa: E402
from md_simulations.torch_potentials.native.spec import UnsupportedForceError  # noqa: E402

from .parity import (  # noqa: E402
    assert_batch_invariance,
    assert_double_backward,
    assert_parity,
    subsystem,
)

CLASS = "CustomGBForce"
GB = openmm.CustomGBForce
SINGLE, PAIR, NO_EXCLUSIONS = GB.SingleParticle, GB.ParticlePair, GB.ParticlePairNoExclusions


def _force(
    n: int,
    parameters: dict[str, list[float]],
    values=(),
    terms=(),
    exclusions=(),
    globals_: dict[str, float] | None = None,
    cutoff: float | None = None,
) -> openmm.CustomGBForce:
    """A force over ``n`` particles; ``parameters`` maps each per-particle name to its ``n`` values,
    ``values`` holds ``(name, expression, type)`` and ``terms`` ``(expression, type)``."""
    force = openmm.CustomGBForce()
    for name in parameters:
        force.addPerParticleParameter(name)
    for name, value in (globals_ or {}).items():
        force.addGlobalParameter(name, value)
    for i in range(n):
        force.addParticle([column[i] for column in parameters.values()])
    for name, expression, kind in values:
        force.addComputedValue(name, expression, kind)
    for expression, kind in terms:
        force.addEnergyTerm(expression, kind)
    for pair in exclusions:
        force.addExclusion(*pair)
    if cutoff is not None:
        force.setNonbondedMethod(GB.CutoffNonPeriodic)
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


def _parameters(n: int, seed: int = 0) -> dict[str, list[float]]:
    """Two distinct per-particle parameters, ``a`` and ``b``."""
    rng = np.random.default_rng(100 + seed)
    return {"a": rng.uniform(0.5, 3.0, n).tolist(), "b": rng.uniform(0.2, 1.0, n).tolist()}


def _check(system: openmm.System, n: int, seeds=(0, 1, 2), scale: float = 0.3) -> None:
    """Parity on a few conformers, then a second-derivative check on the first."""
    for seed in seeds:
        assert_parity(system, _positions(n, seed, scale), CLASS)
    assert_double_backward(system_spec(system), _positions(n, seeds[0], scale))


def _energy(system: openmm.System, pos: np.ndarray) -> float:
    """The native energy of ``system`` at ``pos``."""
    return energy(torch.tensor(pos), collate([system_spec(system)])).item()


def test_customgb_amber_fixtures_compile_to_one_term(fixture_systems):
    """OBC2 and GBn2 are one ``custom_gb`` term each, with GBn2's two ``Discrete2D`` tables in ``meta``;
    a batch of the two fixtures equals each alone, in any order."""
    specs, positions = [], []
    for name, tables in (("ala2-amber14-obc2", 0), ("villin-amber14-gbn2", 2)):
        fixture = fixture_systems[name]
        spec = system_spec(subsystem(fixture.system, CLASS))
        (term,) = spec.terms
        assert term.kernel == "custom_gb" and len(term.meta["tables"]) == tables
        assert [v["type"] for v in term.meta["values"]] == [
            "ParticlePairNoExclusions",
            "SingleParticle",
        ]
        specs.append(spec)
        positions.append(fixture.conformers[0])
    assert_batch_invariance(specs, positions)


def test_customgb_near_clash_gradients_are_finite(fixture_systems):
    """The near-clash conformers of both GB fixtures give a finite energy and gradient."""
    for name in ("ala2-amber14-obc2", "villin-amber14-gbn2"):
        fixture = fixture_systems[name]
        spec = system_spec(subsystem(fixture.system, CLASS))
        x = torch.tensor(fixture.conformers[3], requires_grad=True)
        e = energy(x, collate([spec])).sum()
        (grad,) = torch.autograd.grad(e, x)
        assert torch.isfinite(e) and torch.isfinite(grad).all(), name


def _burial(n: int, seed: int = 0, cutoff: float | None = 0.9, exclusions=()):
    """An AWSEM burial-like force: a ``ParticlePair`` density of CB-like particles with a sequence gap
    and exclusions, a ``SingleParticle`` value of it, and per-type ``Discrete2D`` weights in a
    ``SingleParticle`` energy; a second energy term is a ``ParticlePair`` over the density."""
    rng = np.random.default_rng(seed)
    parameters = {
        "kind": rng.integers(0, 3, n).astype(float).tolist(),
        "cb": rng.integers(0, 2, n).astype(float).tolist(),
        "res": np.arange(n, dtype=float).tolist(),
    }
    values = [
        (
            "rho",
            "cb1*cb2*step(abs(res1-res2)-2.1)*0.25*(1+tanh(8*(r-0.3)))*(1+tanh(8*(0.7-r)))",
            PAIR,
        ),
        ("sat", "cb*(rho+0.1*rho^2)", SINGLE),
    ]
    terms = [
        (
            "-0.5*kb*cb*(w(kind, 0)*(tanh(6*(sat-0.4))+tanh(6*(1.2-sat)))"
            "+w(kind, 1)*(tanh(6*(sat-1.0))+tanh(6*(2.0-sat))))",
            SINGLE,
        ),
        ("0.01*kb*cb1*cb2*(sat1-sat2)^2*exp(-r)", PAIR),
    ]
    force = _force(
        n, parameters, values, terms, exclusions=exclusions, globals_={"kb": 2.5}, cutoff=cutoff
    )
    force.addTabulatedFunction(
        "w", openmm.Discrete2DFunction(3, 2, [1.0, -0.5, 0.25, 2.0, -1.5, 0.75])
    )
    return force


@pytest.mark.parametrize("cutoff", [None, 0.9])
def test_customgb_awsem_burial_like(cutoff):
    """A single-particle value of a pair density, exclusions, a ``Discrete2D`` table, a cutoff and a global parameter."""
    n = 12
    system = _system(n, _burial(n, cutoff=cutoff, exclusions=[(0, 1), (2, 5), (7, 3)]))
    spec = system_spec(system)
    (term,) = spec.terms
    assert set(term.particle) == {"kind", "cb", "res"} and term.meta["globals"] == {"kb": 2.5}
    _check(system, n, scale=0.4)
    assert abs(_energy(system, _positions(n, 0, 0.4))) > 1e-3  # a case that is not all zero


def test_customgb_pair_value_sums_both_orders():
    """A pair value is added to particle 1 for each order of a pair, so an asymmetric expression
    (``a1*r+5*b2*r^2``) gives particle ``i`` its own sum; the energy term reads it back per particle."""
    n = 6
    values = [("v", "a1*r+5*b2*r^2+a1*b2", NO_EXCLUSIONS)]
    for cutoff in (None, 0.5):
        force = _force(n, _parameters(n), values, [("v*a", SINGLE)], cutoff=cutoff)
        _check(_system(n, force), n, scale=0.35)
    # swapping the parameters in the expression changes the energy: the order matters
    other = [("v", "b1*r+5*a2*r^2+b1*a2", NO_EXCLUSIONS)]
    pos = _positions(n)
    energies = [
        _energy(_system(n, _force(n, _parameters(n), v, [("v*a", SINGLE)])), pos)
        for v in (values, other)
    ]
    assert energies[0] != pytest.approx(energies[1])


def test_customgb_pair_energy_term_runs_over_unordered_pairs_once():
    """A pair energy term counts each pair once; particle 1 is the lower index (``NoCutoff``) or the higher
    one (``CutoffNonPeriodic``, as in Reference's neighbour list), so ``a1*r+5*a2*r^2`` matches OpenMM either way."""
    n = 6
    values = [("v", "r", NO_EXCLUSIONS)]
    energies = []
    for cutoff in (None, 0.6):
        for kind in (PAIR, NO_EXCLUSIONS):
            force = _force(
                n,
                _parameters(n),
                values,
                [("a1*r+5*a2*r^2+v1*v2", kind)],
                exclusions=[(0, 1), (3, 2)],
                cutoff=cutoff,
            )
            system = _system(n, force)
            _check(system, n, seeds=(0, 1), scale=0.35)
            energies.append(_energy(system, _positions(n, 0, 0.35)))
    assert len({round(e, 6) for e in energies}) == len(energies)  # all four configurations differ


def test_customgb_pair_and_no_exclusion_types_differ_by_the_excluded_pairs():
    """``ParticlePair`` drops the excluded pairs of a value and of an energy term, ``ParticlePairNoExclusions``
    keeps them, with and without a cutoff."""
    n = 6
    pos = _positions(n, 3, 0.3)
    for cutoff in (None, 0.7):
        energies = {}
        for kind in (PAIR, NO_EXCLUSIONS):
            force = _force(
                n,
                _parameters(n),
                [("v", "b1*b2*r", kind)],
                [("v*a", SINGLE), ("a1*a2*exp(-r)", kind)],
                exclusions=[(0, 1), (2, 4), (4, 5)],
                cutoff=cutoff,
            )
            system = _system(n, force)
            assert_parity(system, pos, CLASS)
            energies[kind] = _energy(system, pos)
        assert energies[PAIR] != pytest.approx(energies[NO_EXCLUSIONS])


def test_customgb_single_particle_chain_and_globals():
    """Single-particle values read earlier values by name, a pair energy term reads them as ``name1``/``name2``,
    a global parameter enters at its default value and a constant energy term broadcasts."""
    n = 5
    force = _force(
        n,
        _parameters(n),
        [
            ("v", "b2*exp(-r)", PAIR),
            ("w", "v*lam+a", SINGLE),
            ("u", "w*v+b", SINGLE),
        ],
        [("u*w", SINGLE), ("lam*u1*u2/(1+r)+w1*v2", PAIR), ("2", SINGLE)],
        globals_={"lam": 0.7},
    )
    _check(_system(n, force), n)


def test_customgb_forces_are_the_energy_gradient_where_reference_is_not():
    """OpenMM's Reference platform returns a force that is not the gradient of its own energy when a value is free
    of the pair value (``z = a``) or reaches it through a chain of three single-particle values; the kernel's
    force is the gradient, checked here by finite differences of the kernel's own energy."""
    n = 5
    chains = [
        [("v", "b2*exp(-r)", PAIR), ("z", "3*a", SINGLE)],
        [
            ("v", "b2*exp(-r)", PAIR),
            ("w", "v*lam+a", SINGLE),
            ("u", "w*v+b", SINGLE),
            ("z", "3+0.1*u", SINGLE),
        ],
    ]
    for values in chains:
        force = _force(n, _parameters(n), values, [("z*a+v", SINGLE)], globals_={"lam": 0.7})
        collated = collate([system_spec(_system(n, force))])
        x = torch.tensor(_positions(n), requires_grad=True)
        assert torch.autograd.gradcheck(lambda p, c=collated: energy(p, c), (x,), eps=1e-6)


def test_customgb_second_pair_value_against_numpy():
    """OpenMM's Reference platform allows one pair value, the kernel any number: a second one reading the first
    as ``name1``/``name2``, with and without the excluded pairs, equals a direct sum."""
    n = 6
    parameters = _parameters(n)
    a, b = np.array(parameters["a"]), np.array(parameters["b"])
    pos = _positions(n, 4, 0.3)
    excluded = {(0, 1), (2, 4)}
    r = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    for kind in (PAIR, NO_EXCLUSIONS):
        force = _force(
            n,
            parameters,
            [("v", "b2*exp(-r)", NO_EXCLUSIONS), ("u", "v1*v2*r+a1", kind)],
            [("u", SINGLE)],
            exclusions=sorted(excluded),
        )
        v = np.array([sum(b[j] * np.exp(-r[i, j]) for j in range(n) if j != i) for i in range(n)])
        total = 0.0
        for i in range(n):
            for j in range(n):
                if i != j and not (kind == PAIR and (min(i, j), max(i, j)) in excluded):
                    total += v[i] * v[j] * r[i, j] + a[i]
        assert _energy(_system(n, force), pos) == pytest.approx(total, rel=1e-12)


def test_customgb_collation_groups_and_sparse_batches():
    """A system without the force sits in a batch with finite energy even when its (zero) parameters would give
    infinity; equal forces share a group across sizes, a changed expression or cutoff makes another; a repeated
    force of one system is its own group."""

    def system(expression: str, n: int, cutoff=0.8, seed: int = 0):
        return _system(
            n,
            _force(
                n,
                _parameters(n, seed),
                [("v", "1/(b1*b2)*r", PAIR)],
                [(expression, SINGLE), ("1/(b1*b2)", NO_EXCLUSIONS)],
                cutoff=cutoff,
            ),
        )

    text = "v/b"
    plain = _system(5)
    bonded = _system(4, openmm.HarmonicBondForce())
    systems = [
        system(text, 6),
        system(text, 8, seed=1),  # same group as the first
        system("v*b", 6),  # other expression
        system(text, 6, cutoff=0.5),  # other cutoff
        plain,
        bonded,
    ]
    specs = [system_spec(s) for s in systems]
    assert len(collate(specs).groups) == 3
    positions = [_positions(s.getNumParticles(), i, 0.35) for i, s in enumerate(systems)]
    assert_batch_invariance(specs, positions)
    flat = torch.cat([torch.tensor(p) for p in positions])
    assert torch.isfinite(energy(flat, collate(specs))).all()
    for s, pos in zip(systems[:4], positions, strict=False):
        assert_parity(s, pos)

    n = 5
    twice = _system(
        n,
        *(
            _force(n, _parameters(n, k), [("v", "a1*a2*r", PAIR)], [("v*b", SINGLE)])
            for k in range(2)
        ),
    )
    assert len(collate([system_spec(twice)]).groups) == 2
    assert_parity(twice, _positions(n), CLASS)


def test_customgb_unsupported_configurations_raise():
    """Periodic methods, energy parameter derivatives, ``Continuous*`` tables, undefined and repeated names raise."""
    periodic = _force(2, {"a": [1.0, 2.0]}, [("v", "a1*r", PAIR)], [("v", SINGLE)])
    periodic.setNonbondedMethod(GB.CutoffPeriodic)
    with pytest.raises(UnsupportedForceError, match="CutoffPeriodic"):
        custom_gb.from_force(periodic, None)

    derivative = _force(
        2, {"a": [1.0, 2.0]}, [("v", "lam*a1*r", PAIR)], [("v", SINGLE)], globals_={"lam": 1.0}
    )
    derivative.addEnergyParameterDerivative("lam")
    with pytest.raises(UnsupportedForceError, match="derivatives"):
        system_spec(_system(2, derivative))

    continuous = _force(2, {"a": [1.0, 2.0]}, [("v", "f(r)", PAIR)], [("v", SINGLE)])
    continuous.addTabulatedFunction("f", openmm.Continuous1DFunction([0.0, 1.0, 4.0], 0.0, 2.0))
    with pytest.raises(UnsupportedForceError, match="Continuous1DFunction"):
        system_spec(_system(2, continuous))

    # a pair value needs suffixed names, a single-particle one plain names, a term only earlier values
    cases = [
        ([("v", "a*r", PAIR)], [("v", SINGLE)], "a"),
        ([("v", "a1*r", PAIR), ("w", "a1", SINGLE)], [("w", SINGLE)], "a1"),
        ([("v", "a1*r", PAIR), ("w", "x", SINGLE)], [("w", SINGLE)], "x"),
        ([("v", "a1*r", PAIR)], [("v1", SINGLE)], "v1"),
        ([("v", "a1*r+w1", PAIR), ("w", "a", SINGLE)], [("w", SINGLE)], "w1"),
        ([("v", "a1*r", PAIR)], [("r", SINGLE)], "r"),
    ]
    for values, terms, name in cases:
        with pytest.raises(UnsupportedForceError, match=name):
            system_spec(_system(2, _force(2, {"a": [1.0, 2.0]}, values, terms)))

    repeated = _force(2, {"v": [1.0, 2.0]}, [("v", "r", PAIR)], [("v", SINGLE)])
    with pytest.raises(UnsupportedForceError, match="more than once"):
        system_spec(_system(2, repeated))
