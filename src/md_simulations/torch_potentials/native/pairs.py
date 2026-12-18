"""Particle pairs within each sample of a batch, the one place a pair kernel gets its pairs from."""

from typing import Any

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, plain_tensors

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


class _Run:
    """One run of whole samples of equal size: the samples, their ``triu_indices`` and the cached exclusions."""

    __slots__ = ("excluded_at", "samples", "tri")

    def __init__(self, samples: Tensor, tri: Tensor) -> None:
        self.samples = samples
        self.tri = tri
        self.excluded_at: Tensor | None = None
        """Positions in the run's candidate array that are excluded; ``None`` until first computed."""


class _Plan:
    """The run layout of one ``pair_list`` call, position-independent, so a cache can keep it."""

    def __init__(self, runs: list[_Run], ordered: bool) -> None:
        self.runs = runs
        self.ordered = ordered
        """Whether the runs' owners are already non-decreasing, so the reorder by sample is a no-op (checked
        only for a cached plan; ``False`` means unknown)."""


def _plan(batch: Batch, samples: Tensor, block: int, check_order: bool) -> _Plan:
    """Split the pairs of ``samples`` into runs of at most ``block`` candidates, one ``triu_indices`` per size."""
    device = batch.ptr.device
    sizes = batch.n_atoms[samples]
    runs: list[_Run] = []
    for n in torch.unique(sizes).tolist():
        if n < 2:
            continue
        chosen = samples[sizes == n]
        tri = torch.triu_indices(n, n, offset=1, device=device)
        step = max(1, block // tri.shape[1])
        runs += [
            _Run(chosen[start : start + step], tri) for start in range(0, chosen.numel(), step)
        ]
    ordered = False
    if check_order and len(runs) > 1:
        ends = torch.stack([torch.stack([r.samples[0], r.samples[-1]]) for r in runs]).tolist()
        ordered = all(prev[1] < nxt[0] for prev, nxt in zip(ends, ends[1:], strict=False))
    elif check_order:
        ordered = True
    return _Plan(runs, ordered)


@torch.compiler.disable
def pair_list(
    batch: Batch,
    exclude: Tensor | None = None,
    samples: Tensor | None = None,
    cutoff: float | None = None,
    pos: Tensor | None = None,
    block: int = BLOCK,
    cache: dict[str, Any] | None = None,
    name: str = "pairs",
) -> tuple[Tensor, Tensor]:
    """Every unordered pair ``i < j`` of flat particle indices within one sample, minus ``exclude``.

    Pairs come sample by sample, each sample's in ``torch.triu_indices`` order; one
    ``triu_indices`` is built per distinct sample size. With ``cutoff`` only the pairs with
    ``|pos[i] - pos[j]| < cutoff`` stay (OpenMM's ``r < r_c``, so a pair exactly at the cutoff is dropped).
    The candidates are built and filtered ``block`` pairs at a time, so the peak memory is the
    kept pairs plus one block, not all pairs of the batch; a single sample is never split.
    The selection is made without autograd; a kernel computes the distances of the returned pairs
    from ``pos`` itself, so the energy keeps its graph.

    With a ``cache`` (a ``CollatedTerm.cache``) the call is memoised under ``name``, so the arguments other
    than ``pos`` must be the same on every call with that name, and the returned tensors must not be
    modified. Without a cutoff the pairs depend on nothing else, so later calls return them as they are.
    With a cutoff the run layout and each run's excluded positions are kept, and a later call builds the
    candidates, clears the excluded ones by index and applies only ``r < cutoff``.

    ``torch.compiler.disable`` keeps this data-dependent build (host syncs, ``nonzero``) out of a compiled
    kernel: ``torch.compile`` runs it eagerly and compiles the energy around it.

    :param exclude: ``(2, E)`` flat pairs to drop, in either order.
    :param samples: Samples to pair up (a group's ``CollatedTerm.samples``); ``None`` is all.
    :param cutoff: Distance in the unit of ``pos``; needs ``pos``.
    :param pos: ``(total, 3)`` flat positions the cutoff is measured on.
    :param block: Candidate pairs built at a time.
    :param cache: Where to memoise, or ``None`` to recompute on every call.
    :param name: Key of this call's entries in ``cache``.
    :return: ``(i, j)``, each ``(P,)`` long."""
    if cutoff is not None and pos is None:
        raise ValueError("pair_list with a cutoff needs the positions")
    if cache is not None and cutoff is None:
        if (
            name not in cache
        ):  # nothing here reads ``pos``: the finished list is a plain tensor in either mode
            with plain_tensors():
                cache[name] = _build(batch, exclude, samples, None, None, block, cache, name)
        return cache[name]
    return _build(batch, exclude, samples, cutoff, pos, block, cache, name)


def _build(
    batch: Batch,
    exclude: Tensor | None,
    samples: Tensor | None,
    cutoff: float | None,
    pos: Tensor | None,
    block: int,
    cache: dict[str, Any] | None,
    name: str,
) -> tuple[Tensor, Tensor]:
    """The body of :func:`pair_list`; the cached plan and exclusions are made as plain tensors."""
    device = batch.ptr.device
    plan: _Plan | None = None if cache is None else cache.get(f"{name}:plan")
    if plan is None:
        if samples is None:
            samples = torch.arange(batch.size, device=device)
        samples = samples.to(device=device, dtype=torch.long)
        if cache is None:
            plan = _plan(batch, samples, block, False)
        else:
            with plain_tensors():
                plan = _plan(batch, samples, block, True)
        if cache is not None and cutoff is not None:
            cache[f"{name}:plan"] = plan  # without a cutoff the finished list is kept instead
    flat = None if pos is None else pos.detach()

    excluded: Tensor | None = None
    stride = batch.total
    fresh = cache is None or any(run.excluded_at is None for run in plan.runs)
    if exclude is not None and exclude.numel() and fresh:
        exclude = exclude.to(device=device, dtype=torch.long).reshape(2, -1)
        lo, hi = torch.minimum(exclude[0], exclude[1]), torch.maximum(exclude[0], exclude[1])
        excluded = lo * stride + hi

    blocks: list[tuple[Tensor, Tensor]] = []  # (sample ids, (2, P) pairs) per run of samples
    for run in plan.runs:
        per_sample = run.tri.shape[1]
        pairs = (run.tri[:, None, :] + batch.ptr[run.samples][None, :, None]).reshape(2, -1)
        owner = run.samples.repeat_interleave(per_sample)
        keep = _keep(pairs, flat, cutoff, excluded, stride, run, remember=cache is not None)
        if keep is not None:
            pairs, owner = pairs[:, keep], owner[keep]
        blocks.append((owner, pairs))
    if not blocks:
        empty = torch.empty(0, dtype=torch.long, device=device)
        result = empty, empty.clone()
    else:
        owner = torch.cat([b for b, _ in blocks])
        pairs = torch.cat([p for _, p in blocks], dim=1)
        if not (cache is not None and plan.ordered):
            pairs = _by_sample(pairs, owner, plan, batch.size)
        result = pairs[0], pairs[1]
    return result


def _by_sample(pairs: Tensor, owner: Tensor, plan: _Plan, size: int) -> Tensor:
    """``pairs`` reordered sample by sample, keeping each sample's order, without a sort.

    Every sample lies in one run and its pairs are contiguous there, so a pair's place is its sample's
    start in the output plus its offset within the sample's stretch of the input (a counting sort).

    :param owner: ``(P,)`` sample of each pair, in the runs' order."""
    counts = torch.bincount(owner, minlength=size)
    start = torch.cumsum(counts, 0) - counts  # each sample's first place in the output
    order = torch.cat([run.samples for run in plan.runs])  # samples in the runs' order
    stretch = torch.zeros_like(counts)
    stretch[order] = torch.cumsum(counts[order], 0) - counts[order]  # ... and in the input
    place = start[owner] + torch.arange(owner.numel(), device=owner.device) - stretch[owner]
    out = torch.empty_like(pairs)
    out[:, place] = pairs
    return out


def _keep(
    pairs: Tensor,
    pos: Tensor | None,
    cutoff: float | None,
    excluded: Tensor | None,
    stride: int,
    run: _Run,
    remember: bool,
) -> Tensor | None:
    """Mask of the ``(2, P)`` ``pairs`` of ``run`` that are not excluded and lie within ``cutoff``; ``None`` keeps all.

    With ``remember`` the run's excluded positions are found once (``isin``) and kept on ``run``, so
    a later call clears them by index; without it the exclusion is the ``isin`` mask itself."""
    keep: Tensor | None = None
    if remember and (run.excluded_at is not None or excluded is not None):
        if run.excluded_at is None:
            with plain_tensors():  # kept across calls and modes
                hit = torch.isin(pairs[0] * stride + pairs[1], excluded)
                run.excluded_at = hit.nonzero().squeeze(1)
        keep = torch.ones(pairs.shape[1], dtype=torch.bool, device=pairs.device)
        # index_fill_, not ``keep[excluded_at] = False``, which records an index_put
        keep.index_fill_(0, run.excluded_at, False)
    elif excluded is not None:
        keep = ~torch.isin(pairs[0] * stride + pairs[1], excluded)
    if cutoff is not None:
        r = torch.linalg.vector_norm(pos[pairs[0]] - pos[pairs[1]], dim=-1)
        inside = r < cutoff
        keep = inside if keep is None else keep & inside
    return keep
