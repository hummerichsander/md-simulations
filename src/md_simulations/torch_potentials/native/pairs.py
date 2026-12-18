"""Particle pairs within each sample of a batch, the one place a pair kernel gets its pairs from."""

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch

BLOCK = 1 << 20
"""Default number of candidate pairs built at a time: 16 MB of indices, about 100 MB with temporaries."""


def chunk_bounds(counts: Tensor, block: int) -> list[tuple[int, int]]:
    """Split items with ``counts[k]`` candidate pairs each into runs of at most ``block`` pairs.

    A run holds at least one item, so one item with more than ``block`` pairs is a run of its own.

    :return: ``(start, stop)`` item ranges covering ``counts`` in order."""
    totals = torch.cumsum(counts.detach().cpu(), 0).tolist()
    bounds: list[tuple[int, int]] = []
    start, done = 0, 0
    while start < len(totals):
        stop = start + 1
        while stop < len(totals) and totals[stop] - done <= block:
            stop += 1
        bounds.append((start, stop))
        start, done = stop, totals[stop - 1]
    return bounds


def pair_list(
    batch: Batch,
    exclude: Tensor | None = None,
    samples: Tensor | None = None,
    cutoff: float | None = None,
    pos: Tensor | None = None,
    block: int = BLOCK,
) -> tuple[Tensor, Tensor]:
    """Every unordered pair ``i < j`` of flat particle indices within one sample, minus ``exclude``.

    Pairs come sample by sample, each sample's in ``torch.triu_indices`` order; one
    ``triu_indices`` is built per distinct sample size. With ``cutoff`` only the pairs with
    ``|pos[i] - pos[j]| < cutoff`` stay (OpenMM's ``r < r_c``, so a pair exactly at the cutoff is dropped).
    The candidates are built and filtered ``block`` pairs at a time, so the peak memory is the
    kept pairs plus one block, not all pairs of the batch; a single sample is never split.
    The selection is made without autograd; a kernel computes the distances of the returned pairs
    from ``pos`` itself, so the energy keeps its graph.

    :param exclude: ``(2, E)`` flat pairs to drop, in either order.
    :param samples: Samples to pair up (a group's ``CollatedTerm.samples``); ``None`` is all.
    :param cutoff: Distance in the unit of ``pos``; needs ``pos``.
    :param pos: ``(total, 3)`` flat positions the cutoff is measured on.
    :param block: Candidate pairs built at a time.
    :return: ``(i, j)``, each ``(P,)`` long."""
    if cutoff is not None and pos is None:
        raise ValueError("pair_list with a cutoff needs the positions")
    device = batch.ptr.device
    if samples is None:
        samples = torch.arange(batch.size, device=device)
    samples = samples.to(device=device, dtype=torch.long)
    sizes = batch.n_atoms[samples]
    flat = None if pos is None else pos.detach()

    excluded: Tensor | None = None
    stride = batch.total
    if exclude is not None and exclude.numel():
        exclude = exclude.to(device=device, dtype=torch.long).reshape(2, -1)
        lo, hi = torch.minimum(exclude[0], exclude[1]), torch.maximum(exclude[0], exclude[1])
        excluded = lo * stride + hi

    blocks: list[tuple[Tensor, Tensor]] = []  # (sample ids, (2, P) pairs) per run of samples
    for n in torch.unique(sizes).tolist():
        if n < 2:
            continue
        chosen = samples[sizes == n]
        tri = torch.triu_indices(n, n, offset=1, device=device)
        per_sample = tri.shape[1]
        step = max(1, block // per_sample)
        for start in range(0, chosen.numel(), step):
            run = chosen[start : start + step]
            pairs = (tri[:, None, :] + batch.ptr[run][None, :, None]).reshape(2, -1)
            owner = run.repeat_interleave(per_sample)
            keep = _keep(pairs, flat, cutoff, excluded, stride)
            if keep is not None:
                pairs, owner = pairs[:, keep], owner[keep]
            blocks.append((owner, pairs))
    if not blocks:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty.clone()

    owner = torch.cat([b for b, _ in blocks])
    pairs = torch.cat([p for _, p in blocks], dim=1)
    pairs = pairs[:, torch.argsort(owner, stable=True)]
    return pairs[0], pairs[1]


def _keep(
    pairs: Tensor, pos: Tensor | None, cutoff: float | None, excluded: Tensor | None, stride: int
) -> Tensor | None:
    """Mask of the ``(2, P)`` ``pairs`` that are not excluded and lie within ``cutoff``; ``None`` keeps all."""
    keep: Tensor | None = None
    if excluded is not None:
        keep = ~torch.isin(pairs[0] * stride + pairs[1], excluded)
    if cutoff is not None:
        r = torch.linalg.vector_norm(pos[pairs[0]] - pos[pairs[1]], dim=-1)
        inside = r < cutoff
        keep = inside if keep is None else keep & inside
    return keep
