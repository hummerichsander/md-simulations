"""Batching over independent, heterogeneous systems, each its own ``Potential``.

Items are evaluated in a loop and stacked, optionally across threads; this is not fused GPU
batching. Frames of one system go through ``Potential.__call__`` with a leading batch dimension."""

from collections.abc import Iterable

import torch
from torch import Tensor

from md_simulations.torch_potentials.potential import Potential

Item = tuple[Potential, Tensor] | tuple[Potential, Tensor, Tensor]


def batched_potential_energy(
    systems: Iterable[Item],
    num_workers: int | None = None,
) -> Tensor:
    """Evaluate several heterogeneous systems and stack the results.

    Each item is ``(potential, positions)`` or ``(potential, positions, unitcell_lengths)``. The
    result is differentiable, so ``.backward()`` flows each force into its ``positions``.

    :param systems: Iterable of items; each ``positions`` is an ``(N_i, 3)`` tensor in nanometre.
    :param num_workers: If > 1, evaluate items on a thread pool (engine calls release the GIL);
        a calculator is not safe for concurrent use, so this needs distinct ``Potential`` instances.
    :return: ``(n_items,)`` tensor of energies in kJ/mol."""
    items = list(systems)

    if num_workers is not None and num_workers > 1:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            energies = list(pool.map(_evaluate, items))
    else:
        energies = [_evaluate(item) for item in items]

    return torch.stack(energies)


def _evaluate(item: Item) -> Tensor:
    """Evaluate one ``(potential, positions[, unitcell_lengths])`` item; the cell is in nm."""
    pot, positions = item[0], item[1]
    lengths = item[2] if len(item) > 2 else None
    return pot(positions, unitcell_lengths=lengths)
