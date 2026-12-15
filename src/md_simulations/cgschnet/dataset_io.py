"""Prior forces, mlcg embeddings and the ``.h5`` writer for :mod:`.dataset`.

Positions are in Angstrom and forces in ``<model unit>/Angstrom``: kcal/mol for a dataset built
without a CGSchNet config, otherwise the energy unit of that config's model."""

import logging
from pathlib import Path

import mdtraj as md
import numpy as np

from md_simulations.units import NM_TO_ANG, energy_to_kjmol

logger = logging.getLogger("md_simulations.cgschnet.dataset")

NM_TO_ANGSTROM = NM_TO_ANG


def force_scale(energy_unit: str) -> float:
    """The factor from OpenMM forces (kJ/mol/nm) to ``<energy_unit>/Angstrom``."""
    return 1.0 / energy_to_kjmol(energy_unit) / NM_TO_ANG


def prior_forces_from_config(
    cg_coords_angstrom: np.ndarray,
    cgschnet_config: Path,
    data_root: Path,
    bead_pdb: Path,
    device: str = "cpu",
    chunk: int = 200,
) -> np.ndarray:
    """Evaluate the fixed prior's forces on CG coordinates.

    SchNet trains on *delta* forces (CG force minus prior), as the prior is added back at
    simulation time. The prior-only potential is the shipped model without its trainable ``SchNet``.

    :param cg_coords_angstrom: CG coordinates (frames, n_beads, 3) in Angstrom.
    :param data_root: Data root the config's relative paths resolve against.
    :param device: Where the model is loaded and evaluated.
    :return: Prior forces (frames, n_beads, 3) in ``<model unit>/Angstrom``, the model's
        ``model_energy_unit``, so they subtract from MD forces converted with
        :func:`force_scale`."""

    import torch

    from md_simulations.cgschnet.potential import (
        CGSchNetCheckpoint,
        CGSchNetPotential,
        bead_permutation,
        prune_empty_terms,
    )
    from md_simulations.config.load import load_config

    config = load_config(str(cgschnet_config))
    ckpt = CGSchNetCheckpoint.load(config, data_root, model_device=device, logger=logger)
    terms = ckpt.terms(priors_only=True)
    logger.info(f"prior-only potential keeps {len(terms)} terms, dropped SchNet")

    template = ckpt.template()
    kept_models, kept_neighbor_list, _ = prune_empty_terms(terms, template.neighbor_list)
    template.neighbor_list = kept_neighbor_list

    topology = md.load(str(bead_pdb)).topology
    potential = CGSchNetPotential(
        kept_models,
        template,
        topology,
        permutation=bead_permutation(ckpt.bead_topology, topology),
        device=device,
        energy_to_kjmol=energy_to_kjmol(ckpt.energy_unit),
    )

    out = []
    for start in range(0, len(cg_coords_angstrom), chunk):
        block = cg_coords_angstrom[start : start + chunk] / NM_TO_ANGSTROM
        positions = torch.tensor(block, dtype=torch.float32, device=device).requires_grad_(True)
        potential(positions).sum().backward()
        out.append((-positions.grad).detach().cpu().numpy())

    return (np.concatenate(out) * force_scale(ckpt.energy_unit)).astype(np.float32)


def write_h5(
    path: Path,
    name: str,
    cg_coords: np.ndarray,
    cg_delta_forces: np.ndarray,
    cg_embeds: np.ndarray,
    energy_unit: str = "kcal/mol",
) -> None:
    """Write a single-molecule H5 dataset in the layout mlcg's training scripts expect.

    Layout is ``<name>/<name>/``. The attributes ``N_frames`` and ``cg_embeds`` are mandatory:
    ``mlcg.datasets.h5_dataset`` reads both unconditionally, and a file without them raises on load.
    ``energy_unit`` records the unit the forces are in, which mlcg ignores.

    :param cg_coords: CG coordinates (frames, n_beads, 3) in Angstrom.
    :param cg_delta_forces: Delta forces (frames, n_beads, 3) in ``<energy_unit>/Angstrom``.
    :raises ValueError: If the embedding length does not match the bead count."""

    import h5py

    if len(cg_embeds) != cg_coords.shape[1]:
        raise ValueError(
            f"cg_embeds has {len(cg_embeds)} entries but the coordinates have "
            f"{cg_coords.shape[1]} beads."
        )

    with h5py.File(path, "w") as handle:
        group = handle.create_group(f"{name}/{name}")
        group.create_dataset("cg_coords", data=cg_coords.astype(np.float32))
        group.create_dataset("cg_delta_forces", data=cg_delta_forces.astype(np.float32))
        group.attrs["cg_embeds"] = np.asarray(cg_embeds, dtype=np.int64)
        group.attrs["N_frames"] = int(cg_coords.shape[0])
        group.attrs["energy_unit"] = energy_unit


def cg_embeddings(cgschnet_config: Path, data_root: Path, bead_pdb: Path) -> np.ndarray:
    """Per-bead embedding types for a CG topology, from the configuration at ``config.replica``.

    ``bead_permutation`` gives ``perm`` with ``perm[j]`` the caller-bead index at model slot ``j``,
    so recovering caller order is a scatter (``embeds[perm] = types``), not a gather.

    :param data_root: Data root the config's relative paths resolve against.
    :return: 1-D ``np.int64`` array of length ``n_beads``."""

    from md_simulations.cgschnet.embeddings import extract_atom_types
    from md_simulations.cgschnet.potential import CGSchNetCheckpoint, bead_permutation
    from md_simulations.config.load import load_config

    config = load_config(str(cgschnet_config))
    ckpt = CGSchNetCheckpoint.load(config, data_root, logger=logger)
    types = extract_atom_types(ckpt.template())

    bead_top = md.load(str(bead_pdb)).topology
    permutation = bead_permutation(ckpt.bead_topology, bead_top)
    if len(types) != len(permutation):
        raise ValueError(
            f"configurations carry {len(types)} bead types but the topology has "
            f"{len(permutation)} beads."
        )

    embeds = np.empty(len(permutation), dtype=np.int64)
    embeds[np.asarray(permutation, dtype=np.int64)] = types
    return embeds
