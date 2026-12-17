"""All particle pairs within each sample of a batch, the one place a pair kernel gets its pairs from."""

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch


def pair_list(
    batch: Batch, exclude: Tensor | None = None, samples: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Every unordered pair ``i < j`` of flat particle indices within one sample, minus ``exclude``.

    Pairs come sample by sample, each sample's in ``torch.triu_indices`` order; one
    ``triu_indices`` is built per distinct sample size. Cutoff filtering is the caller's.

    :param exclude: ``(2, E)`` flat pairs to drop, in either order.
    :param samples: Samples to pair up (a group's ``CollatedTerm.samples``); ``None`` is all.
    :return: ``(i, j)``, each ``(P,)`` long."""
    device = batch.ptr.device
    if samples is None:
        samples = torch.arange(batch.size, device=device)
    samples = samples.to(device=device, dtype=torch.long)
    sizes = batch.n_atoms[samples]

    blocks: list[tuple[Tensor, Tensor]] = []  # (sample ids, (2, S*P) pairs) per size
    for n in torch.unique(sizes).tolist():
        if n < 2:
            continue
        chosen = samples[sizes == n]
        tri = torch.triu_indices(n, n, offset=1, device=device)
        starts = batch.ptr[chosen]
        pairs = (tri[:, None, :] + starts[None, :, None]).reshape(2, -1)
        blocks.append((chosen.repeat_interleave(tri.shape[1]), pairs))
    if not blocks:
        empty = torch.empty(0, dtype=torch.long, device=device)
        return empty, empty.clone()

    owner = torch.cat([b for b, _ in blocks])
    pairs = torch.cat([p for _, p in blocks], dim=1)
    pairs = pairs[:, torch.argsort(owner, stable=True)]

    if exclude is not None and exclude.numel():
        exclude = exclude.to(device=device, dtype=torch.long).reshape(2, -1)
        lo, hi = torch.minimum(exclude[0], exclude[1]), torch.maximum(exclude[0], exclude[1])
        stride = batch.total
        pairs = pairs[:, ~torch.isin(pairs[0] * stride + pairs[1], lo * stride + hi)]
    return pairs[0], pairs[1]
