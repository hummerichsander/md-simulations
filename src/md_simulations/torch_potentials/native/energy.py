"""The native energy pass: one torch evaluation of every collation group of a batch."""

from torch import Tensor

from md_simulations.torch_potentials.native.batch import CollatedSystem
from md_simulations.torch_potentials.native.registry import kernel
from md_simulations.torch_potentials.native.virtual_sites import place_virtual_sites


def energy(pos: Tensor, collated: CollatedSystem) -> Tensor:
    """Energy of each sample of ``collated``, ``(B,)`` in kJ/mol.

    :param pos: Flat ``(ΣN_input, 3)`` input positions in nm. Particles map to input atoms by
        ``source``, and virtual sites are then placed from their parents."""
    if pos.dim() != 2 or pos.shape != (collated.input.total, 3):
        raise ValueError(
            f"positions have shape {tuple(pos.shape)}, want ({collated.input.total}, 3)"
        )
    x = pos if collated.source is None else pos[collated.source.clamp(min=0)]
    # Rows of virtual sites (source -1, gathered from row 0 above) are overwritten by their placement.
    x = place_virtual_sites(x, collated.virtual_sites)

    batch = collated.particles
    total = pos.new_zeros(batch.size)
    for name, (kernel_name, term) in collated.groups.items():
        e = kernel(kernel_name).energy(x, term, batch)
        if e.shape != (batch.size,):
            raise RuntimeError(
                f"kernel {kernel_name!r} returned shape {tuple(e.shape)} for group {name!r}"
            )
        total = total + e
    return total
