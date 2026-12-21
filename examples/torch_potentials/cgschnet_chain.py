"""Starting positions and masses for a ``LangevinBAOAB`` chain driven by a CGSchNet potential.

The checkpoint's configurations are mlcg ``AtomicData`` in the model's bead order, with positions in
Angstrom and masses in amu or in the model's energy unit times ps^2/Angstrom^2 (a carbon is 12 / 418.4
for a kcal/mol model), as ``MassConvention`` determines. A chain talks to a ``CGSchNetPotential`` in nm
and amu and in the caller's bead order, so :func:`chain_inputs` converts all three. Shared by the
benchmark and the sampling script."""

from pathlib import Path

import mdtraj as md
import torch
from torch import Tensor

from md_simulations.cgschnet.masses import MassConvention
from md_simulations.cgschnet.potential import CGSchNetCheckpoint, bead_permutation
from md_simulations.config import CGSchNetConfig
from md_simulations.units import ANG_TO_NM


def chain_inputs(
    config: CGSchNetConfig,
    data_root: Path,
    topology: "md.Topology",
    n_frames: int,
) -> tuple[Tensor, Tensor]:
    """Return ``n_frames`` starting positions and the bead masses, in the order of *topology*.

    :param topology: The caller's bead topology; it may order the beads differently from the
        config's ``input_pdb``, which is the model's order.
    :return: ``(positions, masses)``: ``(F, N, 3)`` in nm and ``(N,)`` in amu.
    :raises ValueError: If *topology* does not match the model's beads, or the stored masses' unit
        is neither stated nor clear from their magnitude."""
    ckpt = CGSchNetCheckpoint.load(config, data_root)
    permutation = torch.as_tensor(bead_permutation(ckpt.bead_topology, topology))
    frames = ckpt.initial(n_frames)

    positions = torch.stack([frame.pos.detach().cpu() for frame in frames]) * ANG_TO_NM
    masses = MassConvention.of_checkpoint(ckpt).to_amu(frames[0].masses.detach().cpu())

    # permutation[j] is the caller index of model bead j, so its argsort takes model order back.
    to_caller = permutation.argsort()
    return positions.index_select(1, to_caller), masses.index_select(0, to_caller)
