"""``batch``: collating ``SystemSpec``s into one flat batch, on a toy kernel."""

from types import SimpleNamespace

import pytest
import torch

from md_simulations.torch_potentials.native import (
    Batch,
    SystemSpec,
    TermSpec,
    collate,
    energy,
    flatten,
    pair_list,
    register_kernel,
    system_spec,
    term_key,
    unflatten,
)
from md_simulations.torch_potentials.native.batch import PAIR_KERNELS, cached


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
    """A bonded chain of ``n`` particles, with charges unless ``coulomb`` is off."""
    terms = [_bonds(n, seed)] + ([_charges(n, seed)] if coulomb else [])
    return SystemSpec(n_particles=n, n_input=n, terms=terms)


def _positions(sizes: list[int]) -> list[torch.Tensor]:
    """Seeded ``(n, 3)`` positions of one sample per size."""
    g = torch.Generator().manual_seed(7)
    return [torch.rand(n, 3, generator=g) for n in sizes]


def _alone(specs: list[SystemSpec], xs: list[torch.Tensor]) -> torch.Tensor:
    """The energy of each spec collated by itself, ``(len(specs),)``."""
    return torch.cat([energy(x, collate([s])) for s, x in zip(specs, xs, strict=True)])


def test_collate_offsets_indices_and_pairs_by_each_samples_start_once() -> None:
    """The batch is laid out back to back, and indices and pairs are offset by their sample's start exactly once."""
    sizes = [3, 5, 4]
    specs = [_spec(n, s) for s, n in enumerate(sizes)]
    c = collate(specs)
    assert c.particles.ptr.tolist() == [0, 3, 8, 12]
    assert c.particles.size == 3 and c.particles.total == 12
    assert c.particles.index.tolist() == [0] * 3 + [1] * 5 + [2] * 4
    assert c.source is None and c.virtual_sites is None

    _, bonds = c.groups[specs[0].terms[0].key]
    expected = torch.cat(
        [s.terms[0].indices["bond"] + p for s, p in zip(specs, [0, 3, 8], strict=True)], dim=1
    )
    assert torch.equal(bonds.indices["bond"], expected)
    assert bonds.term_batch.tolist() == [0, 0, 1, 1, 1, 1, 2, 2, 2]
    assert bonds.params["k"].dtype == torch.float64 and bonds.dtype == torch.float64

    _, coulomb = c.groups[specs[0].terms[1].key]
    expected = torch.cat(
        [s.terms[1].pairs["exclusions"] + p for s, p in zip(specs, [0, 3, 8], strict=True)], dim=1
    )
    assert torch.equal(coulomb.pairs["exclusions"], expected)
    assert coulomb.particle["q"].shape == (12,)
    assert coulomb.particle_batch.tolist() == [0] * 3 + [1] * 5 + [2] * 4


def test_batched_energies_and_forces_equal_each_system_alone() -> None:
    """Three systems of 3, 5 and 4 particles give the same (3,) energies and forces batched as alone, twice differentiably."""
    sizes = [3, 5, 4]
    specs = [_spec(n, s) for s, n in enumerate(sizes)]
    xs = _positions(sizes)

    flat = torch.cat(xs).requires_grad_(True)
    batched = energy(flat, collate(specs))
    assert batched.shape == (3,)
    torch.testing.assert_close(batched, _alone(specs, xs), rtol=1e-12, atol=1e-12)

    (grad,) = torch.autograd.grad(batched.sum(), flat, create_graph=True)
    for k, (s, x) in enumerate(zip(specs, xs, strict=True)):
        x = x.clone().requires_grad_(True)
        (g,) = torch.autograd.grad(energy(x, collate([s])).sum(), x)
        torch.testing.assert_close(grad[sum(sizes[:k]) : sum(sizes[: k + 1])], g)
    (hess_row,) = torch.autograd.grad(grad[0, 0], flat)
    assert torch.isfinite(hess_row).all()


def test_a_key_in_some_systems_only_or_twice_in_one_gets_its_own_samples_and_group() -> None:
    """A sparse key pairs up only the systems that have it (zero particle data elsewhere); a repeated one gets ``#1``."""
    sizes = [3, 5, 4]
    specs = [_spec(3, 0), _spec(5, 1, coulomb=False), _spec(4, 2)]
    xs = _positions(sizes)
    c = collate(specs)
    _, coulomb = c.groups[specs[0].terms[1].key]
    assert coulomb.samples.tolist() == [0, 2]
    assert torch.equal(coulomb.particle["q"][3:8], torch.zeros(5, dtype=torch.float64))
    torch.testing.assert_close(energy(torch.cat(xs), c), _alone(specs, xs), rtol=1e-12, atol=1e-12)

    twice, other = _spec(4, 0), _spec(3, 1)
    twice.terms.append(_charges(4, 5))
    c = collate([twice, other])
    key = twice.terms[1].key
    assert set(c.groups) == {twice.terms[0].key, key, f"{key}#1"}
    assert c.groups[f"{key}#1"][1].samples.tolist() == [0]
    xs = _positions([4, 3])
    torch.testing.assert_close(
        energy(torch.cat(xs), c), _alone([twice, other], xs), rtol=1e-12, atol=1e-12
    )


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


def test_flatten_and_unflatten_round_trip_a_padded_batch() -> None:
    """Padded and flat layouts convert into each other, with the padding filled."""
    batch = Batch.from_counts([2, 3])
    flat = torch.arange(15.0).reshape(5, 3)
    padded = unflatten(flat, batch, fill=-1.0)
    assert padded.shape == (2, 3, 3)
    assert torch.equal(padded[0, 2], torch.full((3,), -1.0))
    assert torch.equal(flatten(padded, batch.n_atoms), flat)


def test_cache_entries_are_built_once_as_plain_tensors_in_either_mode() -> None:
    """An entry made under ``inference_mode`` is a normal tensor without autograd, and a second lookup builds nothing."""
    built: list[int] = []

    def build() -> torch.Tensor:
        built.append(1)
        return torch.arange(3) * 2

    cache: dict = {}
    with torch.inference_mode():
        entry = cached(cache, "k", build)
    assert not entry.is_inference() and not entry.requires_grad
    assert cached(cache, "k", build) is entry and len(built) == 1


def test_pair_dtype_casts_only_the_pair_kernels_and_the_energy_stays_close(fixture_systems) -> None:
    """``pair_dtype`` reaches the parameters of the pair kernels and nothing else; the float32 energy is within 4e-3 kJ/mol and no further off 10 nm from the origin."""
    fixture = fixture_systems["ala2-amber14-obc2"]
    spec = system_spec(fixture.system)
    mixed = collate([spec], pair_dtype=torch.float32)

    seen = set()
    for kernel, term in mixed.groups.values():
        seen.add(kernel)
        want = torch.float32 if kernel in PAIR_KERNELS else torch.float64
        floating = [t for part in (term.particle, term.params) for t in part.values()]
        assert term.dtype == want
        assert all(t.dtype == want for t in floating if t.is_floating_point()), kernel
    assert {"nonbonded", "custom_gb"} <= seen and seen - PAIR_KERNELS

    x = torch.tensor(fixture.conformers[0])
    double = collate([spec])
    error = (energy(x, mixed) - energy(x, double)).abs()
    torch.testing.assert_close(energy(x, mixed), energy(x, double), rtol=0, atol=4e-3)
    # Distances come from the float64 positions, so moving the system 10 nm off the origin leaves the
    # error where it was; casting the positions instead would raise it by orders of magnitude here.
    far = x + torch.tensor([10.0, -10.0, 10.0], dtype=torch.float64)
    far_error = (energy(far, mixed) - energy(far, double)).abs()
    torch.testing.assert_close(far_error, error, rtol=0, atol=1e-9)


def test_malformed_batches_raise() -> None:
    """No spec, a source of the wrong length or missing, disagreeing term shapes, one key under two kernels and a bad atom count all raise."""
    with pytest.raises(ValueError, match="at least one"):
        collate([])

    wrong = _spec(4, 0)
    wrong.n_input, wrong.source = 5, torch.tensor([0, 1, 2])
    with pytest.raises(ValueError, match="3 entries for 4 particles"):
        collate([_spec(3, 1), wrong])

    unmapped = _spec(4, 0)
    unmapped.n_input = 5
    with pytest.raises(ValueError, match="needs a source"):
        collate([unmapped])

    ragged = _spec(4, 0)
    ragged.terms[0].params["k"] = ragged.terms[0].params["k"][:2]
    with pytest.raises(ValueError, match="params 'k' has 2 rows, want 3"):
        collate([ragged])

    first, second = _spec(3, 0), _spec(3, 1)
    second.terms[0] = TermSpec(kernel="other", key=first.terms[0].key)
    with pytest.raises(ValueError, match="used by kernels 'toy' and 'other'"):
        collate([first, second])

    with pytest.raises(ValueError, match="2 atom counts for 3 padded samples"):
        flatten(torch.zeros(3, 4, 3), [4, 4])
