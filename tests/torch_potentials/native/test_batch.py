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
