"""``pairs``: the unordered particle pairs within each sample of a batch, filtered, chunked and cached."""

import pytest
import torch

from md_simulations.torch_potentials.native import Batch, pair_list
from md_simulations.torch_potentials.native.pairs import chunk_bounds


def _pairs(batch: Batch, **kwargs) -> list[tuple[int, int]]:
    """``pair_list`` as a list of ``(i, j)`` tuples."""
    i, j = pair_list(batch, **kwargs)
    return list(zip(i.tolist(), j.tolist(), strict=True))


def _cloud(sizes: list[int], seed: int = 0, scale: float = 0.4) -> torch.Tensor:
    """Seeded flat positions (nm) of samples of the given sizes."""
    gen = torch.Generator().manual_seed(seed)
    return torch.randn(sum(sizes), 3, generator=gen, dtype=torch.float64) * scale


def test_chunk_bounds_cover_the_items_in_runs_of_at_most_one_block() -> None:
    """Runs partition the items in order; one item larger than the block is a run of its own."""
    counts = torch.tensor([3, 5, 1, 10, 2])
    assert chunk_bounds(counts, 6) == [(0, 1), (1, 3), (3, 4), (4, 5)]
    assert chunk_bounds(counts, 1) == [(k, k + 1) for k in range(5)]
    assert chunk_bounds(counts, 1 << 20) == [(0, 5)]
    assert chunk_bounds(torch.empty(0, dtype=torch.long), 6) == []


def test_pairs_are_those_of_each_sample_in_triu_order() -> None:
    """Six atoms in samples of 1, 3, 0 and 2 give exactly the hand-enumerated pairs; no pair crosses samples."""
    assert _pairs(Batch.from_counts([1, 3, 0, 2])) == [(1, 2), (1, 3), (2, 3), (4, 5)]
    i, j = pair_list(Batch.from_counts([1, 0, 1]))
    assert i.shape == j.shape == (0,) and i.dtype == torch.long


def test_exclusions_match_in_either_order_and_samples_restrict_the_pairs() -> None:
    """An excluded pair is dropped whichever way round it is given; ``samples`` keeps only those samples."""
    batch = Batch.from_counts([3, 2, 3])
    assert _pairs(batch, exclude=torch.tensor([[1, 5], [0, 6]])) == [
        (0, 2),
        (1, 2),
        (3, 4),
        (5, 7),
        (6, 7),
    ]
    assert _pairs(batch, samples=torch.tensor([2, 0])) == [
        (0, 1),
        (0, 2),
        (1, 2),
        (5, 6),
        (5, 7),
        (6, 7),
    ]


def test_a_cutoff_keeps_the_pairs_strictly_inside_and_the_energy_graph() -> None:
    """A pair at exactly the cutoff is dropped; the selection is not differentiated but an energy over it is, twice."""
    batch = Batch.from_counts([3])
    pos = torch.tensor([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.25, 0.0]], dtype=torch.float64)
    assert _pairs(batch, cutoff=0.5, pos=pos) == [(0, 2)]
    assert (0, 1) in _pairs(batch, cutoff=0.5 + 1e-12, pos=pos)

    pos = _cloud([6, 6], seed=3).requires_grad_()
    i, j = pair_list(Batch.from_counts([6, 6]), cutoff=0.6, pos=pos)
    assert i.numel() and not i.requires_grad
    energy = (torch.linalg.vector_norm(pos[i] - pos[j], dim=-1) ** -2).sum()
    (g,) = torch.autograd.grad(energy, pos, create_graph=True)
    (h,) = torch.autograd.grad((g * torch.arange(g.numel()).reshape(g.shape)).sum(), pos)
    assert g.requires_grad and torch.isfinite(h).all() and h.abs().sum() > 0


def test_pairs_are_block_size_invariant() -> None:
    """With a cutoff and exclusions the pairs equal the filtered full list, in order, at every block size."""
    sizes = [5, 8, 1, 5, 0, 8]
    batch, pos = Batch.from_counts(sizes), _cloud(sizes)
    exclude = torch.tensor([[1, 20, 6], [0, 24, 9]])
    for samples in (None, torch.tensor([3, 1, 5])):
        full = _pairs(batch, exclude=exclude, samples=samples)
        near = [(i, j) for i, j in full if torch.linalg.vector_norm(pos[i] - pos[j]).item() < 0.5]
        assert 0 < len(near) < len(full)
        for block in (1, 7, 100, 1 << 22):
            kwargs = {"exclude": exclude, "samples": samples, "block": block}
            assert _pairs(batch, cutoff=0.5, pos=pos, **kwargs) == near
            assert _pairs(batch, **kwargs) == full


def test_a_cache_returns_the_same_pairs_as_no_cache_on_every_call() -> None:
    """Without a cutoff the cached list is the same object on every call; with one, every call equals a fresh build."""
    batch = Batch.from_counts([5, 8, 5, 8])
    exclude = torch.tensor([[1, 20, 6], [0, 24, 9]])
    samples = torch.tensor([0, 1, 2, 3])

    plain: dict = {}
    first = pair_list(batch, exclude=exclude, samples=samples, block=7, cache=plain)
    again = pair_list(batch, exclude=exclude, samples=samples, block=7, cache=plain)
    assert all(a is b for a, b in zip(first, again, strict=True))

    near: dict = {}
    for seed in (0, 1, 2):
        kwargs = {"exclude": exclude, "samples": samples, "cutoff": 0.5, "block": 7}
        kwargs["pos"] = _cloud([5, 8, 5, 8], seed=seed)
        expected = pair_list(batch, **kwargs)
        cached = pair_list(batch, **kwargs, cache=near)
        assert all(torch.equal(a, b) for a, b in zip(expected, cached, strict=True))


def test_a_cutoff_without_positions_raises() -> None:
    """``pair_list`` cannot measure a cutoff without the positions and says so."""
    with pytest.raises(ValueError, match="positions"):
        pair_list(Batch.from_counts([3]), cutoff=0.5)
