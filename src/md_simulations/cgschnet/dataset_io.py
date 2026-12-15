"""Prior forces, mlcg embeddings and the ``.h5`` writer for :mod:`.dataset`.

Everything here is in Angstrom and kcal/mol, like the rest of the dataset builder."""

import copy
import logging
from pathlib import Path

import mdtraj as md
import numpy as np

from md_simulations.units import KCALMOL_TO_KJMOL, NM_TO_ANG

logger = logging.getLogger("md_simulations.cgschnet.dataset")

# OpenMM nm / kJ mol^-1 nm^-1  ->  aggforce Angstrom / kcal mol^-1 A^-1
NM_TO_ANGSTROM = NM_TO_ANG
KJNM_TO_KCALA = 1.0 / KCALMOL_TO_KJMOL / NM_TO_ANG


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
    :return: Prior forces (frames, n_beads, 3) in kcal/mol/Angstrom."""

    import torch

    from md_simulations.cgschnet.potential import (
        CGSchNetPotential,
        bead_permutation,
        prune_empty_terms,
        unwrap_energy_models,
    )
    from md_simulations.config.load import load_config

    config = load_config(str(cgschnet_config))
    topology = md.load(str(bead_pdb)).topology
    model = torch.load(
        str(config.resolve(data_root, config.model_file)), map_location=device, weights_only=False
    )
    configurations = torch.load(
        str(config.resolve(data_root, config.configurations_file)),
        map_location="cpu",
        weights_only=False,
    )
    template = configurations[0] if isinstance(configurations, (list, tuple)) else configurations

    terms = unwrap_energy_models(model)
    dropped = terms.pop("SchNet", None)
    if dropped is None:
        raise ValueError("model has no 'SchNet' term; cannot separate prior from learned part.")
    logger.info(f"prior-only potential keeps {len(terms)} terms, dropped SchNet")

    template = copy.deepcopy(template)
    kept_models, kept_neighbor_list, _ = prune_empty_terms(terms, template.neighbor_list)
    template.neighbor_list = kept_neighbor_list

    model_top = md.load(str(config.resolve(data_root, config.input_pdb))).topology
    potential = CGSchNetPotential(
        kept_models,
        template,
        topology,
        permutation=bead_permutation(model_top, topology),
        device=device,
    )

    out = []
    for start in range(0, len(cg_coords_angstrom), chunk):
        block = cg_coords_angstrom[start : start + chunk] / NM_TO_ANGSTROM
        positions = torch.tensor(block, dtype=torch.float32, device=device).requires_grad_(True)
        potential(positions).sum().backward()
        out.append((-positions.grad).detach().cpu().numpy())

    return (np.concatenate(out) * KJNM_TO_KCALA).astype(np.float32)


def write_h5(
    path: Path,
    name: str,
    cg_coords: np.ndarray,
    cg_delta_forces: np.ndarray,
    cg_embeds: np.ndarray,
) -> None:
    """Write a single-molecule H5 dataset in the layout mlcg's training scripts expect.

    Layout is ``<name>/<name>/``. The attributes ``N_frames`` and ``cg_embeds`` are mandatory:
    ``mlcg.datasets.h5_dataset`` reads both unconditionally, and a file without them raises on load.

    :param cg_coords: CG coordinates (frames, n_beads, 3) in Angstrom.
    :param cg_delta_forces: Delta forces (frames, n_beads, 3) in kcal/mol/Angstrom.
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


def cg_embeddings(cgschnet_config: Path, data_root: Path, bead_pdb: Path) -> np.ndarray:
    """Per-bead embedding types for a CG topology, taken from the model's configurations.

    ``bead_permutation`` gives ``perm`` with ``perm[j]`` the caller-bead index at model slot ``j``,
    so recovering caller order is a scatter (``embeds[perm] = types``), not a gather.

    :param data_root: Data root the config's relative paths resolve against.
    :return: 1-D ``np.int64`` array of length ``n_beads``."""

    import torch

    from md_simulations.cgschnet.embeddings import extract_atom_types
    from md_simulations.cgschnet.potential import bead_permutation
    from md_simulations.config.load import load_config

    config = load_config(str(cgschnet_config))
    configurations = torch.load(
        str(config.resolve(data_root, config.configurations_file)),
        map_location="cpu",
        weights_only=False,
    )
    types = extract_atom_types(configurations)

    model_top = md.load(str(config.resolve(data_root, config.input_pdb))).topology
    bead_top = md.load(str(bead_pdb)).topology
    permutation = bead_permutation(model_top, bead_top)
    if len(types) != len(permutation):
        raise ValueError(
            f"configurations carry {len(types)} bead types but the topology has "
            f"{len(permutation)} beads."
        )

    embeds = np.empty(len(permutation), dtype=np.int64)
    embeds[np.asarray(permutation, dtype=np.int64)] = types
    return embeds
