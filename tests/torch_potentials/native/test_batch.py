"""Specs, collation, pair lists and the energy pass of the native torch path, on a toy kernel."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from md_simulations.torch_potentials.native import (
    Batch,
    SystemSpec,
    TermSpec,
    UnsupportedForceError,
    collate,
    energy,
    flatten,
    pair_list,
    register_kernel,
    system_spec,
    term_key,
    unflatten,
)
from md_simulations.torch_potentials.native.geometry import take


def _toy_energy(pos, term, batch):
    """Harmonic bonds plus a q_i q_j / r sum over non-excluded pairs, per sample."""
    out = pos.new_zeros(batch.size)
    if "bond" in term.indices:
        i, j = term.indices["bond"]
        r = (pos[i] - pos[j]).norm(dim=-1)
        out = out.index_add(0, term.term_batch, term.params["k"] * (r - term.params["r0"]) ** 2)
    if "q" in term.particle:
        i, j = pair_list(batch, exclude=term.pairs["exclusions"], samples=term.samples)
        q = term.particle["q"]
        e = q[i] * q[j] / (pos[i] - pos[j]).norm(dim=-1)
        out = out.index_add(0, term.particle_batch[i], e)
    return out


TOY = SimpleNamespace(
    FORCE_CLASSES=("ToyForce",), from_force=lambda force, system: [], energy=_toy_energy
)
register_kernel("toy", TOY)


def _bonds(n: int, seed: int) -> TermSpec:
    """A chain of harmonic bonds over ``n`` particles."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.stack([torch.arange(n - 1), torch.arange(1, n)])
    return TermSpec(
        kernel="toy",
        key=term_key("toy", {"form": "bond"}),
        indices={"bond": idx},
        params={
            "k": torch.rand(n - 1, generator=g) + 1.0,
            "r0": torch.rand(n - 1, generator=g) * 0.1 + 0.1,
        },
    )


def _charges(n: int, seed: int) -> TermSpec:
    """Charges on ``n`` particles with the chain's 1-2 pairs excluded."""
    g = torch.Generator().manual_seed(seed + 100)
    excl = torch.stack([torch.arange(1, n), torch.arange(n - 1)])  # reversed order on purpose
    return TermSpec(
        kernel="toy",
        key=term_key("toy", {"form": "coulomb"}),
        particle={"q": torch.rand(n, generator=g) - 0.5},
        pairs={"exclusions": excl},
    )


def _spec(n: int, seed: int, coulomb: bool = True) -> SystemSpec:
    terms = [_bonds(n, seed)] + ([_charges(n, seed)] if coulomb else [])
    return SystemSpec(n_particles=n, n_input=n, terms=terms)


def _positions(sizes: list[int]) -> list[torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    return [torch.rand(n, 3, generator=g) for n in sizes]


def test_batched_energies_match_each_system_alone() -> None:
    """Three systems of 3, 5 and 4 particles give the same (3,) energies and forces batched as alone."""
    sizes = [3, 5, 4]
    specs = [_spec(n, s) for s, n in enumerate(sizes)]
    xs = _positions(sizes)
    alone = torch.cat([energy(x, collate([s])) for s, x in zip(specs, xs, strict=True)])

    flat = torch.cat(xs).requires_grad_(True)
    batched = energy(flat, collate(specs))
    assert batched.shape == (3,)
    torch.testing.assert_close(batched, alone, rtol=1e-12, atol=1e-12)

    (grad,) = torch.autograd.grad(batched.sum(), flat, create_graph=True)
    for k, (s, x) in enumerate(zip(specs, xs, strict=True)):
        x = x.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(energy(x, collate([s])).sum(), x)
        torch.testing.assert_close(grad[sum(sizes[:k]) : sum(sizes[: k + 1])], g)
    (hess_row,) = torch.autograd.grad(grad[0, 0], flat)  # differentiable twice
    assert torch.isfinite(hess_row).all()


def test_collate_offsets() -> None:
    """Indices and pairs are offset by each sample's ptr exactly once."""
    sizes = [3, 5, 4]
    specs = [_spec(n, s) for s, n in enumerate(sizes)]
    c = collate(specs)
    assert c.particles.ptr.tolist() == [0, 3, 8, 12]
    assert c.source is None and c.virtual_sites is None

    _, bonds = c.groups[specs[0].terms[0].key]
    expected = torch.cat(
        [s.terms[0].indices["bond"] + p for s, p in zip(specs, [0, 3, 8], strict=True)], dim=1
    )
    assert torch.equal(bonds.indices["bond"], expected)
    assert bonds.term_batch.tolist() == [0, 0, 1, 1, 1, 1, 2, 2, 2]
    assert bonds.params["k"].dtype == torch.float64

    _, coulomb = c.groups[specs[0].terms[1].key]
    expected = torch.cat(
        [s.terms[1].pairs["exclusions"] + p for s, p in zip(specs, [0, 3, 8], strict=True)], dim=1
    )
    assert torch.equal(coulomb.pairs["exclusions"], expected)
    assert coulomb.particle["q"].shape == (12,)
    assert coulomb.particle_batch.tolist() == [0] * 3 + [1] * 5 + [2] * 4


def test_sparse_keys() -> None:
    """A key present in only some systems pairs up only those samples; the others get zero particle data."""
    sizes = [3, 5, 4]
    specs = [_spec(3, 0), _spec(5, 1, coulomb=False), _spec(4, 2)]
    xs = _positions(sizes)
    c = collate(specs)
    _, coulomb = c.groups[specs[0].terms[1].key]
    assert coulomb.samples.tolist() == [0, 2]
    assert torch.equal(coulomb.particle["q"][3:8], torch.zeros(5, dtype=torch.float64))

    alone = torch.cat([energy(x, collate([s])) for s, x in zip(specs, xs, strict=True)])
    torch.testing.assert_close(energy(torch.cat(xs), c), alone, rtol=1e-12, atol=1e-12)


def test_repeated_key_in_one_system_gets_its_own_group() -> None:
    """Two terms of one key in a system land in separate groups, so their particle data cannot collide."""
    spec = _spec(4, 0)
    spec.terms.append(_charges(4, 5))
    other = _spec(3, 1)
    c = collate([spec, other])
    key = spec.terms[1].key
    assert set(c.groups) == {spec.terms[0].key, key, f"{key}#1"}
    assert c.groups[f"{key}#1"][1].samples.tolist() == [0]
    xs = _positions([4, 3])
    alone = torch.cat([energy(x, collate([s])) for s, x in zip([spec, other], xs, strict=True)])
    torch.testing.assert_close(energy(torch.cat(xs), c), alone, rtol=1e-12, atol=1e-12)


def test_source_maps_input_atoms_to_particles() -> None:
    """A spec's source gathers its particles from the input positions, offset per sample."""
    plain = _spec(3, 0)
    permuted = _spec(4, 1)
    permuted.n_input = 5  # one input atom is not a particle
    permuted.source = torch.tensor([4, 0, 2, 1])
    x0, x1 = _positions([3, 5])
    c = collate([plain, permuted])
    assert c.source.tolist() == [0, 1, 2, 7, 3, 5, 4]
    e = energy(torch.cat([x0, x1]), c)
    torch.testing.assert_close(e[1], energy(x1[[4, 0, 2, 1]], collate([_spec(4, 1)]))[0])


def test_pair_list_empty_sample() -> None:
    """Samples of 0 or 1 particles contribute no pairs; a batch without any pair returns empty tensors."""
    batch = Batch.from_counts([1, 3, 0, 2])
    i, j = pair_list(batch)
    assert list(zip(i.tolist(), j.tolist(), strict=True)) == [(1, 2), (1, 3), (2, 3), (4, 5)]

    i, j = pair_list(Batch.from_counts([1, 0, 1]))
    assert i.shape == j.shape == (0,) and i.dtype == torch.long


def test_pair_list_excludes_either_order_and_selects_samples() -> None:
    """Exclusions match in either order; ``samples`` restricts the pairs to those samples."""
    batch = Batch.from_counts([3, 2, 3])
    i, j = pair_list(batch, exclude=torch.tensor([[1, 5], [0, 6]]))
    assert list(zip(i.tolist(), j.tolist(), strict=True)) == [
        (0, 2),
        (1, 2),
        (3, 4),
        (5, 7),
        (6, 7),
    ]
    i, j = pair_list(batch, samples=torch.tensor([2, 0]))
    assert list(zip(i.tolist(), j.tolist(), strict=True)) == [
        (0, 1),
        (0, 2),
        (1, 2),
        (5, 6),
        (5, 7),
        (6, 7),
    ]


def _cloud(sizes: list[int], seed: int = 0, scale: float = 0.4) -> torch.Tensor:
    """Seeded flat positions (nm) of samples of the given sizes."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(sum(sizes), 3, generator=gen, dtype=torch.float64) * scale


@pytest.mark.parametrize("block", [1, 7, 100, 1 << 22])
def test_pair_list_cutoff_equals_filtering_all_pairs(block: int) -> None:
    """With ``cutoff`` the pairs are those of the full list with ``r < cutoff``, same order, for any block."""
    sizes = [5, 8, 1, 5, 0, 8]
    batch, pos = Batch.from_counts(sizes), _cloud(sizes)
    exclude = torch.tensor([[1, 20, 6], [0, 24, 9]])
    for samples in (None, torch.tensor([3, 1, 5])):
        i, j = pair_list(batch, exclude=exclude, samples=samples)
        r = torch.linalg.vector_norm(pos[i] - pos[j], dim=-1)
        inside = r < 0.5
        assert inside.any() and not inside.all()
        fi, fj = pair_list(
            batch, exclude=exclude, samples=samples, cutoff=0.5, pos=pos, block=block
        )
        assert fi.tolist() == i[inside].tolist() and fj.tolist() == j[inside].tolist()
        ni, nj = pair_list(batch, exclude=exclude, samples=samples, block=block)
        assert ni.tolist() == i.tolist() and nj.tolist() == j.tolist()


def test_pair_list_cutoff_is_strict_and_needs_positions() -> None:
    """A pair at exactly the cutoff is dropped (``r < r_c``); a cutoff without positions raises."""
    batch = Batch.from_counts([3])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.25, 0.0]], dtype=torch.float64)
    i, j = pair_list(batch, cutoff=0.5, pos=pos)
    assert list(zip(i.tolist(), j.tolist(), strict=True)) == [(0, 2)]
    i, j = pair_list(batch, cutoff=0.5 + 1e-12, pos=pos)
    assert (0, 1) in list(zip(i.tolist(), j.tolist(), strict=True))
    with pytest.raises(ValueError, match="positions"):
        pair_list(batch, cutoff=0.5)


def test_pair_list_cutoff_keeps_the_energy_graph() -> None:
    """The selection is not differentiated, but an energy over the returned pairs has a second derivative."""
    sizes = [6, 6]
    batch = Batch.from_counts(sizes)
    pos = _cloud(sizes, seed=3).requires_grad_()
    i, j = pair_list(batch, cutoff=0.6, pos=pos)
    assert i.numel() and not i.requires_grad

    def energy_of(x: torch.Tensor) -> torch.Tensor:
        return (torch.linalg.vector_norm(x[i] - x[j], dim=-1) ** -2).sum()

    (g,) = torch.autograd.grad(energy_of(pos), pos, create_graph=True)
    (h,) = torch.autograd.grad((g * torch.arange(g.numel()).reshape(g.shape)).sum(), pos)
    assert g.requires_grad and torch.isfinite(h).all() and h.abs().sum() > 0


def test_pair_list_peak_tensor_is_bounded_by_the_block() -> None:
    """No tensor larger than about one block is made while building and filtering the pairs."""
    from torch.utils._python_dispatch import TorchDispatchMode

    class Largest(TorchDispatchMode):
        size = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            out = func(*args, **(kwargs or {}))
            for t in torch.utils._pytree.tree_leaves(out):
                if isinstance(t, torch.Tensor):
                    Largest.size = max(Largest.size, t.numel())
            return out

    sizes = [60] * 8  # 8 * 1770 = 14160 pairs, 28320 index entries in all
    batch, pos = Batch.from_counts(sizes), _cloud(sizes, scale=2.0)
    exclude = torch.tensor([[0, 1], [1, 2]])
    block = 4000
    with Largest():
        i, j = pair_list(batch, exclude=exclude, cutoff=0.4, pos=pos, block=block)
    assert 0 < i.numel() < block // 2
    assert Largest.size <= 3 * block < 28320  # the largest is a block's gathered (P, 3) positions
    full_i, _ = pair_list(batch, exclude=exclude)
    assert full_i.numel() > 3 * block


def test_flatten_unflatten_round_trip() -> None:
    """Padded and flat layouts convert into each other, with padding filled."""
    batch = Batch.from_counts([2, 3])
    flat = torch.arange(15.0).reshape(5, 3)
    padded = unflatten(flat, batch, fill=-1.0)
    assert padded.shape == (2, 3, 3)
    assert torch.equal(padded[0, 2], torch.full((3,), -1.0))
    assert torch.equal(flatten(padded, batch.n_atoms), flat)


def test_term_key_is_deterministic() -> None:
    """Key order does not matter; any constant, an array's bytes included, does."""
    a = term_key("k", {"expr": "x^2", "table": torch.arange(3.0), "cutoff": 1.0})
    assert a == term_key("k", {"cutoff": 1.0, "table": torch.arange(3.0), "expr": "x^2"})
    assert a != term_key("k", {"expr": "x^2", "table": torch.arange(1.0, 4.0), "cutoff": 1.0})
    assert a != term_key("k", {"expr": "x^2", "table": torch.arange(3.0), "cutoff": 1.1})
    assert a.startswith("k:")


class _Force:
    """A stand-in force; only its class name and periodicity matter."""

    def __init__(self, periodic: bool = False) -> None:
        self.periodic = periodic

    def usesPeriodicBoundaryConditions(self) -> bool:  # noqa: N802 - OpenMM's name
        return self.periodic


class _System:
    """A duck-typed stand-in for ``openmm.System``."""

    def __init__(self, forces: list, n: int = 3) -> None:
        self.forces, self.n = forces, n

    def getForces(self) -> list:  # noqa: N802
        return self.forces

    def getNumParticles(self) -> int:  # noqa: N802
        return self.n

    def isVirtualSite(self, i: int) -> bool:  # noqa: N802
        return False

    def usesPeriodicBoundaryConditions(self) -> bool:  # noqa: N802
        return any(f.usesPeriodicBoundaryConditions() for f in self.forces)


def test_cm_motion_remover_contributes_no_term() -> None:
    """A real OpenMM ``System`` with only a ``CMMotionRemover`` compiles to no terms."""
    openmm = pytest.importorskip("openmm")
    system = openmm.System()
    for _ in range(3):
        system.addParticle(1.0)
    system.addForce(openmm.CMMotionRemover())
    spec = system_spec(system)
    assert spec.terms == [] and spec.n_particles == spec.n_input == 3
    assert energy(torch.zeros(3, 3), collate([spec])).tolist() == [0.0]


def test_unknown_force_names_its_class() -> None:
    """A force without a kernel raises ``UnsupportedForceError`` naming its class."""
    mystery = type("MysteryForce", (_Force,), {})
    with pytest.raises(UnsupportedForceError, match="MysteryForce"):
        system_spec(_System([mystery()]))


def test_periodic_system_is_unsupported() -> None:
    """A periodic system raises, naming the periodic force."""
    periodic = type("CMMotionRemover", (_Force,), {})
    with pytest.raises(UnsupportedForceError, match="periodic.*CMMotionRemover"):
        system_spec(_System([periodic(periodic=True)]))


def test_term_key_treats_numpy_scalars_like_python_numbers() -> None:
    """A constant read as ``np.float64`` or ``np.int64`` keys like the same Python number."""
    assert term_key("k", {"c": 1.5, "n": 2}) == term_key(
        "k", {"c": np.float64(1.5), "n": np.int64(2)}
    )


def test_collate_rejects_a_source_of_the_wrong_length() -> None:
    """A source with fewer entries than particles raises instead of misaligning the batch."""
    spec = _spec(4, 0)
    spec.n_input, spec.source = 5, torch.tensor([0, 1, 2])
    with pytest.raises(ValueError, match="3 entries for 4 particles"):
        collate([_spec(3, 1), spec])


def test_two_scanned_kernels_claiming_one_class_raise(monkeypatch: pytest.MonkeyPatch) -> None:
    """Discovery refuses two modules in ``native/kernels/`` that claim the same force class."""
    from md_simulations.torch_potentials.native import registry

    fakes = {
        name: SimpleNamespace(FORCE_CLASSES=("HarmonicBondForce",)) for name in ("bonds", "other")
    }
    monkeypatch.setattr(registry, "_discovered", False)
    monkeypatch.setattr(registry, "_BY_NAME", {})
    monkeypatch.setattr(registry, "_BY_FORCE", {})
    monkeypatch.setattr(
        registry.pkgutil, "iter_modules", lambda path: [SimpleNamespace(name=n) for n in fakes]
    )
    monkeypatch.setattr(
        registry.importlib, "import_module", lambda name: fakes[name.split(".")[-1]]
    )
    with pytest.raises(RuntimeError, match="'bonds' and 'other' both claim 'HarmonicBondForce'"):
        registry.kernel_for("HarmonicBondForce")


def _op_names(fn) -> set[str]:
    """Names of the CPU ops ``fn`` records under ``torch.profiler``."""
    from torch.profiler import ProfilerActivity, profile

    with profile(activities=[ProfilerActivity.CPU]) as prof:
        fn()
    return {event.key for event in prof.key_averages()}


def _expensive(names: set[str]) -> list[str]:
    """The recorded ops that build or filter a pair list: sorts, uniques and ``isin``."""
    return sorted(n for n in names if any(word in n for word in ("sort", "unique", "isin")))


def _assert_second_pass_is_cached(collated, pos: torch.Tensor, again: torch.Tensor | None = None):
    """Evaluate twice; the first pass builds pair lists, the second records no sort, unique or isin.

    ``again`` gives the second pass other positions. Returns both energies."""
    first_names: set[str] = set()
    first = None

    def run_first() -> None:
        nonlocal first
        first = energy(pos, collated)

    first_names = _op_names(run_first)
    assert _expensive(first_names), "the helper must see the list being built"
    second = None

    def run_second() -> None:
        nonlocal second
        second = energy(pos if again is None else again, collated)

    names = _op_names(run_second)
    assert _expensive(names) == []
    if again is None:
        torch.testing.assert_close(second, first, rtol=0, atol=0)
    return first, second


def _synthetic_system(cutoff: float | None):
    """Ten particles under a nonbonded force with exceptions, a custom nonbonded force with an
    interaction group and exclusions, and a custom hbond force with exclusions."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    nb = (
        openmm.NonbondedForce.NoCutoff
        if cutoff is None
        else openmm.NonbondedForce.CutoffNonPeriodic
    )
    system = openmm.System()
    for _ in range(10):
        system.addParticle(1.0)
    force = openmm.NonbondedForce()
    for k in range(10):
        force.addParticle(0.2 * (-1) ** k, 0.15 + 0.01 * k, 0.5)
    force.addException(0, 1, -0.1, 0.2, 0.3)
    force.addException(4, 7, 0.0, 0.0, 0.0)
    force.setNonbondedMethod(nb)
    if cutoff is not None:
        force.setCutoffDistance(cutoff)
    system.addForce(force)

    custom = openmm.CustomNonbondedForce("a1*a2*exp(-r)")
    custom.addPerParticleParameter("a")
    for k in range(10):
        custom.addParticle([1.0 + 0.1 * k])
    custom.addInteractionGroup([0, 1, 2, 3, 4, 5], [3, 4, 5, 6, 7, 8, 9])
    custom.addExclusion(0, 3)
    custom.addExclusion(5, 6)
    hbond = openmm.CustomHbondForce("eps*(distance(d1,a1)-r0)^2")
    hbond.addGlobalParameter("eps", 2.0)
    hbond.addGlobalParameter("r0", 0.3)
    for atoms in ((0, 1, 2), (3, 4, 5), (6, 7, 8)):
        hbond.addDonor(*atoms, [])
    for atoms in ((9, 8, 7), (5, 6, 1), (2, 3, 4)):
        hbond.addAcceptor(*atoms, [])
    hbond.addExclusion(0, 1)
    hbond.addExclusion(2, 2)
    for f in (custom, hbond):
        if cutoff is None:
            f.setNonbondedMethod(f.NoCutoff)
        else:
            f.setNonbondedMethod(f.CutoffNonPeriodic)
            f.setCutoffDistance(cutoff)
        system.addForce(f)
    return system


@pytest.mark.parametrize("name", ["villin-amber14-gbn2", "ala2-amber14-obc2"])
def test_second_pass_builds_no_pair_list_for_a_fixture(fixture_systems, name: str) -> None:
    """A second evaluation of one ``CollatedSystem`` records no sort, unique or isin op: nonbonded and
    custom_gb read their cached pair lists (``villin-amber14-gbn2`` has no cutoff, the obc2 one a cutoff)."""
    fixture = fixture_systems[name]
    spec = system_spec(fixture.system)
    n = spec.n_particles
    conformer = torch.as_tensor(fixture.conformers[0], dtype=torch.float64)
    pos = conformer.repeat(2, 1) + 0.01 * torch.randn(2 * n, 3, dtype=torch.float64)
    _assert_second_pass_is_cached(collate([spec, spec]), pos)


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_second_pass_builds_no_pair_list_for_custom_forces(cutoff) -> None:
    """The same for nonbonded, a grouped custom_nonbonded and custom_hbond, without and with a cutoff."""
    spec = system_spec(_synthetic_system(cutoff))
    pos = _cloud([10] * 4, scale=0.3)
    _assert_second_pass_is_cached(collate([spec] * 4), pos)


def test_cutoff_lists_follow_the_positions_between_calls() -> None:
    """A pair moved across the cutoff between two calls of one ``CollatedSystem`` changes the energy exactly
    as a fresh ``collate`` at the new positions says: only the exclusions are cached, not the selection."""
    spec = system_spec(_synthetic_system(0.5))
    pos = _cloud([10] * 4, scale=0.3)
    pos[5] = pos[0] + torch.tensor([0.9, 0.0, 0.0], dtype=torch.float64)  # outside 0.5
    moved = pos.clone()
    moved[5] = pos[0] + torch.tensor([0.3, 0.0, 0.0], dtype=torch.float64)  # inside
    collated = collate([spec] * 4)
    first, second = _assert_second_pass_is_cached(collated, pos, again=moved)
    torch.testing.assert_close(second, energy(moved, collate([spec] * 4)), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(first, energy(pos, collate([spec] * 4)), rtol=1e-12, atol=1e-12)
    assert (first[0] - second[0]).abs() > 1e-6  # the moved pair mattered


@pytest.mark.parametrize("cutoff", [None, 0.5])
@pytest.mark.parametrize("sizes", [[5, 8, 5, 8], [5, 5, 8, 8]])
def test_cached_pair_list_equals_the_uncached_one_on_every_call(sizes, cutoff) -> None:
    """A cache never changes the pairs, for runs that interleave samples of two sizes or do not, over
    several blocks, and a second call (other positions under a cutoff) still equals a fresh one."""
    batch = Batch.from_counts(sizes)
    exclude = torch.tensor([[1, 20, 6], [0, 24, 9]])
    samples = torch.tensor([3, 0, 1, 2]).sort().values
    cache: dict = {}
    for seed in (0, 1, 2):
        pos = _cloud(sizes, seed=seed)
        kwargs = {"exclude": exclude, "samples": samples, "cutoff": cutoff, "pos": pos, "block": 7}
        i, j = pair_list(batch, **kwargs)
        ci, cj = pair_list(batch, **kwargs, cache=cache)
        assert ci.tolist() == i.tolist() and cj.tolist() == j.tolist()


def _assert_forward_and_backward_scatter_free(collated, pos: torch.Tensor) -> None:
    """Warm the caches with one forward and backward, then record a second: no op is an ``index_put`` or a sort."""
    pos = pos.clone().requires_grad_(True)

    def step() -> None:
        energy(pos, collated).sum().backward()

    step()
    names = _op_names(step)
    assert any("index_add" in n or "index_select" in n for n in names), (
        "the helper must see the gathers"
    )
    assert sorted(n for n in names if "index_put" in n or "sort" in n) == []


@pytest.mark.parametrize("cutoff", [0.5, None])
def test_forward_and_backward_use_no_index_put_or_sort_for_custom_forces(cutoff) -> None:
    """Gathers are ``index_select``, whose backward is ``index_add``: nonbonded, a grouped custom_nonbonded
    and custom_hbond (B = 4) record no ``index_put`` (``x[index]``'s backward) and no sort."""
    spec = system_spec(_synthetic_system(cutoff))
    _assert_forward_and_backward_scatter_free(collate([spec] * 4), _cloud([10] * 4, scale=0.3))


def test_forward_and_backward_use_no_index_put_or_sort_for_ala2_obc2(fixture_systems) -> None:
    """The same on the ala2 OBC2 fixture (bonded, nonbonded and custom_gb under a cutoff), B = 4."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    spec = system_spec(fixture.system)
    conformer = torch.as_tensor(fixture.conformers[0], dtype=torch.float64)
    pos = conformer.repeat(4, 1) + 0.01 * torch.randn(4 * spec.n_particles, 3, dtype=torch.float64)
    _assert_forward_and_backward_scatter_free(collate([spec] * 4), pos)


def test_take_equals_advanced_indexing_for_one_and_two_dimensional_indices() -> None:
    """``take(x, index)`` is ``x[index]`` for a 1-D and a ``(k, M)`` index, with the same gradient."""
    x = torch.randn(7, 3, dtype=torch.float64, requires_grad=True)
    for index in (torch.tensor([3, 0, 3, 6]), torch.tensor([[0, 1, 2], [6, 6, 3]])):
        torch.testing.assert_close(take(x, index), x[index], rtol=0, atol=0)
        weights = torch.randn(*index.shape, 3, dtype=torch.float64)
        (g,) = torch.autograd.grad((take(x, index) * weights).sum(), x)
        (h,) = torch.autograd.grad((x[index] * weights).sum(), x)
        torch.testing.assert_close(g, h, rtol=1e-14, atol=1e-14)
    column = torch.randn(7, dtype=torch.float64)
    index = torch.tensor([[1, 2], [3, 4]])
    torch.testing.assert_close(take(column, index), column[index], rtol=0, atol=0)


def _nonbonded_system(n: int, cutoff: float):
    """``n`` particles under a ``CutoffNonPeriodic`` nonbonded force with one exception."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    system = openmm.System()
    force = openmm.NonbondedForce()
    for k in range(n):
        system.addParticle(1.0)
        force.addParticle(0.2 * (-1) ** k, 0.15 + 0.01 * k, 0.5)
    force.addException(0, 1, -0.1, 0.2, 0.3)
    force.setNonbondedMethod(openmm.NonbondedForce.CutoffNonPeriodic)
    force.setCutoffDistance(cutoff)
    system.addForce(force)
    return system


def test_second_pass_with_a_cutoff_and_interleaved_sizes_sorts_nothing() -> None:
    """Samples of two sizes in turn (the benchmark's ala2/villin batch) form runs out of sample order;
    the second pass still records no sort, and the energies equal a fresh collation's."""
    small, large = (system_spec(_nonbonded_system(n, 0.5)) for n in (6, 9))
    specs = [small, large, small, large]
    pos = _cloud([6, 9, 6, 9], scale=0.3)
    first, _ = _assert_second_pass_is_cached(collate(specs), pos)
    torch.testing.assert_close(first, energy(pos, collate(specs)), rtol=0, atol=0)


@pytest.mark.parametrize("cutoff", [None, 0.5])
def test_inference_mode_pass_leaves_the_cache_usable_by_autograd(cutoff) -> None:
    """A first pass under ``torch.inference_mode`` caches nothing, so a later pass can take forces."""
    spec = system_spec(_synthetic_system(cutoff))
    pos = _cloud([10] * 2, scale=0.3)
    collated = collate([spec] * 2)
    with torch.inference_mode():
        energy(pos, collated)
    x = pos.clone().requires_grad_(True)
    energy(x, collated).sum().backward()
    torch.testing.assert_close(x.grad, _forces_fresh(spec, pos), rtol=1e-12, atol=1e-12)


def _forces_fresh(spec, pos: torch.Tensor) -> torch.Tensor:
    """The gradient of the energy at ``pos`` from a fresh collation of two copies of ``spec``."""
    x = pos.clone().requires_grad_(True)
    energy(x, collate([spec] * 2)).sum().backward()
    return x.grad
