"""CG topology and molecule assembly for the prior fits.

Derives bonds, angles, dihedrals and neighbour lists from the all-atom bond graph (``graph``
scheme) or mlcg's transferable protein vocabulary (``protein`` scheme), and carries one
molecule's fit input as a :class:`CGMolecule`."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import mdtraj as md
import numpy as np
import torch
from torch import Tensor

from md_simulations.units import NM_TO_ANG

# pairs this many bonds apart or closer are covered by the bond, angle and dihedral terms.
MAX_BONDED_SEPARATION = 3
CAP_RESIDUES = ("ACE", "NME")


def bead_types(aa_topology: md.Topology, indices: np.ndarray) -> Tensor:
    """Embedding type of each bead: CA by residue, cap beads by residue and name, the rest by name.

    N, C and O share one type across residues; types are numbered by first appearance.

    :param indices: All-atom index of each bead, in bead order."""
    keys = []
    for index in indices:
        atom = aa_topology.atom(int(index))
        if atom.residue.name in CAP_RESIDUES:
            keys.append((atom.residue.name, atom.name))
        elif atom.name == "CA":
            keys.append(("CA", atom.residue.name))
        else:
            keys.append((atom.name,))
    labels = {key: label for label, key in enumerate(dict.fromkeys(keys))}
    return torch.tensor([labels[key] for key in keys])


def cg_bonds(aa_topology: md.Topology, indices: np.ndarray) -> list[tuple[int, int]]:
    """Bond the beads whose all-atom path runs through non-bead atoms only.

    :return: Sorted bead pairs ``(i, j)`` with ``i < j``."""
    neighbours: dict[int, set[int]] = {atom.index: set() for atom in aa_topology.atoms}
    for a, b in aa_topology.bonds:
        neighbours[a.index].add(b.index)
        neighbours[b.index].add(a.index)
    bead_of = {int(atom): bead for bead, atom in enumerate(indices)}

    bonds = set()
    for bead, start in enumerate(indices):
        seen, frontier = {int(start)}, [int(start)]
        while frontier:
            atom = frontier.pop()
            for nxt in neighbours[atom] - seen:
                seen.add(nxt)
                if nxt in bead_of:
                    bonds.add(tuple(sorted((bead, bead_of[nxt]))))
                else:
                    frontier.append(nxt)

    return sorted(bonds)


def cg_topology(aa_topology: md.Topology, indices: np.ndarray):
    """Build the mlcg CG topology: one type per bead, with bonds, angles and dihedrals."""
    from mlcg.geometry.topology import Topology

    topology = Topology()
    for bead, index in enumerate(indices):
        atom = aa_topology.atom(int(index))
        topology.add_atom(bead, atom.name, atom.residue.name, atom.residue.resSeq)

    bonds = cg_bonds(aa_topology, indices)
    neighbours: dict[int, set[int]] = {bead: set() for bead in range(len(indices))}
    for i, j in bonds:
        topology.add_bond(i, j)
        neighbours[i].add(j)
        neighbours[j].add(i)

    for j in range(len(indices)):
        for i in neighbours[j]:
            for k in neighbours[j]:
                if i < k:
                    topology.add_angle(i, j, k)

    for j, k in bonds:
        for i in neighbours[j] - {k}:
            for m in neighbours[k] - {j, i}:
                topology.add_dihedral(i, j, k, m)

    return topology


def separated_pairs(n: int, bonds: list[tuple[int, int]], min_separation: int) -> Tensor:
    """Bead pairs at least ``min_separation`` bonds apart (or disconnected).

    :return: ``(2, n_pairs)`` index tensor with ``i < j`` in each column."""
    hops = np.full((n, n), np.inf)
    np.fill_diagonal(hops, 0)
    for i, j in bonds:
        hops[i, j] = hops[j, i] = 1
    for k in range(n):
        hops = np.minimum(hops, hops[:, [k]] + hops[[k], :])

    i, j = np.triu_indices(n, k=1)
    keep = hops[i, j] >= min_separation
    return torch.tensor(np.stack([i[keep], j[keep]]), dtype=torch.long)


def repulsion_pairs(topology) -> Tensor:
    """Bead pairs more than ``MAX_BONDED_SEPARATION`` bonds apart (or disconnected)."""
    bonds = list(zip(*topology.bonds))
    return separated_pairs(topology.n_atoms, bonds, MAX_BONDED_SEPARATION + 1)


def is_omega(topology, dihedral: tuple[int, int, int, int]) -> bool:
    """Whether a dihedral is CA-C-N-CA across a peptide bond, in either direction."""
    names = [topology.names[b] for b in dihedral]
    _, j, k, _ = dihedral
    across = topology.resids[j] != topology.resids[k]
    return across and names in (["CA", "C", "N", "CA"], ["CA", "N", "C", "CA"])


def prior_neighbor_lists(topology) -> dict[str, dict]:
    """Neighbour lists of every prior term, keyed by the prior's name.

    Omega gets its own term, so it can be fit at a lower Fourier degree than the other dihedrals."""
    from mlcg.neighbor_list.neighbor_list import make_neighbor_list
    from mlcg.nn import Dihedral, HarmonicAngles, HarmonicBonds, Repulsion

    dihedrals = torch.tensor(topology.dihedrals, dtype=torch.long).reshape(4, -1)
    # dtype, or a molecule too short for a dihedral gives an empty float tensor that `~` rejects.
    omega = torch.tensor(
        [is_omega(topology, tuple(d)) for d in dihedrals.t().tolist()], dtype=torch.bool
    )
    neighbor_lists = {
        HarmonicBonds.name: topology.neighbor_list("bonds"),
        HarmonicAngles.name: topology.neighbor_list("angles"),
        Dihedral.name: make_neighbor_list(
            tag=Dihedral.name, order=4, index_mapping=dihedrals[:, ~omega]
        ),
        "omega": make_neighbor_list(tag="omega", order=4, index_mapping=dihedrals[:, omega]),
        Repulsion.name: make_neighbor_list(
            tag=Repulsion.name, order=2, index_mapping=repulsion_pairs(topology)
        ),
    }
    return {k: v for k, v in neighbor_lists.items() if v["index_mapping"].shape[1] > 0}


def protein_neighbor_lists(aa_topology: md.Topology, indices: np.ndarray) -> dict[str, dict]:
    """Neighbour lists of mlcg's transferable protein model on N CA CB C O beads.

    The terms, names and atom orders of the transferable checkpoint's ``configurations.pt``,
    including ``gamma_1``/``gamma_2`` impropers and ``non_bonded`` for pairs five or more bonds apart.
    The proline ring is not closed: N-CB is not a bond here, unlike in :func:`cg_bonds`."""
    from mlcg.neighbor_list.neighbor_list import make_neighbor_list

    bead, resname = {}, {}
    for b, index in enumerate(indices):
        atom = aa_topology.atom(int(index))
        bead[(atom.residue.index, atom.name)] = b
        resname[atom.residue.index] = atom.residue.name
    residues = sorted(resname)
    first, last = residues[0], residues[-1]

    bonds = []
    for r in residues:
        bonds += [(bead[(r, "N")], bead[(r, "CA")]), (bead[(r, "CA")], bead[(r, "C")])]
        bonds.append((bead[(r, "C")], bead[(r, "O")]))
        if (r, "CB") in bead:
            bonds.append((bead[(r, "CA")], bead[(r, "CB")]))
    for r, nxt in zip(residues, residues[1:]):
        bonds.append((bead[(r, "C")], bead[(nxt, "N")]))

    neighbours: dict[int, set[int]] = {b: set() for b in range(len(indices))}
    for i, j in bonds:
        neighbours[i].add(j)
        neighbours[j].add(i)
    angles = [(i, j, k) for j in neighbours for i in neighbours[j] for k in neighbours[j] if i < k]

    residue_of = {b: r for (r, _), b in bead.items()}
    terms: dict[str, list[tuple[int, ...]]] = {}
    for kind, features in (("bonds", bonds), ("angles", angles)):
        for feature in features:
            touched = {residue_of[b] for b in feature}
            end = "n_term" if first in touched else "c_term" if last in touched else "bulk"
            terms.setdefault(f"{end}_{kind}", []).append(feature)

    for prev, r in zip(residues, residues[1:]):
        terms.setdefault(f"{resname[r]}_phi", []).append(
            (bead[(prev, "C")], bead[(r, "N")], bead[(r, "CA")], bead[(r, "C")])
        )
        terms.setdefault(f"{resname[prev]}_psi", []).append(
            (bead[(prev, "N")], bead[(prev, "CA")], bead[(prev, "C")], bead[(r, "N")])
        )
        omega = "pro_omega" if resname[r] == "PRO" else "non_pro_omega"
        terms.setdefault(omega, []).append(
            (bead[(prev, "CA")], bead[(prev, "C")], bead[(r, "N")], bead[(r, "CA")])
        )
        terms.setdefault("gamma_2", []).append(
            (bead[(prev, "CA")], bead[(prev, "O")], bead[(r, "N")], bead[(prev, "C")])
        )
    for r in residues:
        if (r, "CB") in bead:
            terms.setdefault("gamma_1", []).append(
                (bead[(r, "N")], bead[(r, "CB")], bead[(r, "C")], bead[(r, "CA")])
            )

    neighbor_lists = {
        name: make_neighbor_list(
            tag=name, order=len(features[0]), index_mapping=torch.tensor(features).t()
        )
        for name, features in terms.items()
    }
    neighbor_lists["non_bonded"] = make_neighbor_list(
        tag="non_bonded", order=2, index_mapping=separated_pairs(len(indices), bonds, 5)
    )
    return neighbor_lists


def atomic_data(coords: np.ndarray, types: Tensor, masses: Tensor, neighbor_lists: dict) -> list:
    """Wrap CG frames as mlcg ``AtomicData``, one per frame."""
    from mlcg.data import AtomicData

    return [
        AtomicData.from_points(
            pos=torch.as_tensor(frame, dtype=torch.float32),
            atom_types=types,
            masses=masses,
            neighborlist=neighbor_lists,
        )
        for frame in coords
    ]


# mlcg's transferable protein vocabulary: the backbone shares one type per name, CB carries the
# residue identity as the alphabetical rank of its one-letter code, and glycine's CA takes the
# type its missing CB would have had. Verified term by term against the transferable checkpoint.
ONE_LETTER = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
}
# A force field writes the protonation state into the residue name; the CG model has one type per
# residue, so they alias back. An unmapped name would silently drop the residue's beads instead.
RESIDUE_ALIASES = {
    "HIE": "HIS",
    "HID": "HIS",
    "HIP": "HIS",
    "CYX": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
}
CB_TYPES = {name: rank for rank, name in enumerate(sorted(ONE_LETTER, key=ONE_LETTER.get), 1)}
BACKBONE_TYPES = {"N": 21, "CA": 22, "C": 23, "O": 24}
GLY_CA_TYPE = CB_TYPES["GLY"]
PROTEIN_BEAD_NAMES = ("N", "CA", "CB", "C", "O")

# Trajectories are stored in nm (OpenMM's unit, and mdtraj's); mlcg fits in Angstrom.
NM_TO_ANGSTROM = NM_TO_ANG


@dataclass(frozen=True)
class CGMolecule:
    """One molecule's contribution to a pooled prior fit."""

    coords: np.ndarray
    types: Tensor
    masses: Tensor
    neighbor_lists: dict
    name: str = ""


def term_order(name: str) -> int:
    """Number of beads a protein prior term relates.

    :return: 2 for bonds and repulsion, 3 for angles, 4 for dihedrals and impropers.
    :raises ValueError: On a name that is none of those."""
    if name.endswith("_bonds") or name == "non_bonded":
        return 2
    if name.endswith("_angles"):
        return 3
    if name.endswith(("_phi", "_psi", "_omega")) or name.startswith("gamma_"):
        return 4
    raise ValueError(f"no protein prior class for term {name!r}.")


def empty_neighbor_list(name: str, order: int | None = None) -> dict:
    """An mlcg neighbour list of the right shape carrying no interaction."""
    order = term_order(name) if order is None else order
    return {
        "tag": name,
        "order": order,
        "index_mapping": torch.zeros((order, 0), dtype=torch.long),
        "cell_shifts": None,
        "rcut": None,
        "self_interaction": None,
        "mapping_batch": torch.zeros((0,), dtype=torch.long),
        "excluded_order": None,
    }


def pad_neighbor_lists(neighbor_lists: dict, terms: Iterable[str]) -> dict:
    """Give a molecule an empty entry for every term it does not have.

    ``collate`` raises ``KeyError`` when two items' neighbour-list keys differ, as they do across
    sequences. An empty term contributes no interaction, so padding changes no statistic.

    :raises ValueError: If the molecule carries a term the union does not name."""
    terms = list(terms)
    extra = sorted(set(neighbor_lists) - set(terms))
    if extra:
        raise ValueError(f"terms {extra} are not in the union to pad to.")
    padded = dict(neighbor_lists)
    for name in terms:
        if name not in padded:
            padded[name] = empty_neighbor_list(name)
    return padded


def union_terms(molecules: Sequence[CGMolecule]) -> list[str]:
    """Every term any of the molecules has, sorted."""
    return sorted({name for molecule in molecules for name in molecule.neighbor_lists})


def collated_molecules(molecules: Sequence[CGMolecule], terms: Iterable[str] | None = None):
    """Collate the frames of many topologies into one batched mlcg ``AtomicData``.

    ``compute_statistics`` pools by bead-type tuple, so different sequences share one parameter per tuple.

    :raises ValueError: If no molecule contributes a frame."""
    from torch_geometric.data.collate import collate

    terms = list(terms) if terms is not None else union_terms(molecules)
    data_list = []
    for molecule in molecules:
        padded = pad_neighbor_lists(
            {k: v for k, v in molecule.neighbor_lists.items() if k in set(terms)}, terms
        )
        data_list += atomic_data(molecule.coords, molecule.types, molecule.masses, padded)
    if not data_list:
        raise ValueError("no frames to collate.")

    data, _, _ = collate(
        data_list[0].__class__, data_list=data_list, increment=True, add_batch=True
    )
    return data


def protein_beads(aa_topology: md.Topology) -> tuple[np.ndarray, Tensor, Tensor]:
    """The N CA CB C O beads of an all-atom protein topology, typed as the transferable model does.

    Beads come out in mlcg's order (by residue, then N CA CB C O).

    :return: ``(N,)`` all-atom indices, ``(N,)`` bead types and ``(N,)`` bead masses.
    :raises ValueError: On a residue name that is neither standard nor in
        :data:`RESIDUE_ALIASES` -- its beads would otherwise be dropped without a word."""
    rank = {name: order for order, name in enumerate(PROTEIN_BEAD_NAMES)}
    beads = []
    for atom in aa_topology.atoms:
        if atom.name not in rank:
            continue
        resname = RESIDUE_ALIASES.get(atom.residue.name, atom.residue.name)
        if resname not in ONE_LETTER:
            raise ValueError(
                f"residue {atom.residue.name!r} is not a standard amino acid and has no "
                f"alias; add it to RESIDUE_ALIASES, or strip the solvent and ions first."
            )
        if atom.name == "CB":
            bead_type = CB_TYPES[resname]
        elif atom.name == "CA" and resname == "GLY":
            bead_type = GLY_CA_TYPE
        else:
            bead_type = BACKBONE_TYPES[atom.name]
        beads.append(
            (atom.residue.index, rank[atom.name], atom.index, bead_type, atom.element.mass)
        )

    beads.sort()
    indices = np.array([b[2] for b in beads], dtype=np.int64)
    types = torch.tensor([b[3] for b in beads], dtype=torch.long)
    masses = torch.tensor([b[4] for b in beads], dtype=torch.float32)
    return indices, types, masses


def _frame_picks(n_available: int, n_frames: int | None) -> np.ndarray:
    """Evenly spaced frame indices; all of them when ``n_frames`` is None or larger than the trajectory."""
    if n_frames is None or n_frames >= n_available:
        return np.arange(n_available)
    return np.linspace(0, n_available - 1, n_frames).astype(np.int64)


def load_cg_frames(
    trajectory: Path,
    pdb: Path,
    indices: np.ndarray,
    n_frames: int | None = None,
    positions_key: str = "positions",
) -> np.ndarray:
    """Read a trajectory, keep the beads and convert nm to Angstrom.

    :param trajectory: ``.npz`` with a ``positions`` array, or anything mdtraj reads.
    :param n_frames: Frames to keep, evenly spaced; all of them when None.
    :param positions_key: Array name holding ``(F, atoms, 3)`` positions in an ``.npz``.
    :return: ``(F, N, 3)`` CG coordinates in Angstrom."""
    if trajectory.suffix == ".npz":
        with np.load(trajectory) as handle:
            positions = handle[positions_key]
            picks = _frame_picks(len(positions), n_frames)
            coords = np.asarray(positions[picks], dtype=np.float32)
    else:
        frames = md.load(str(trajectory), top=str(pdb))
        coords = frames.xyz[_frame_picks(len(frames), n_frames)]

    return coords[:, indices] * NM_TO_ANGSTROM


def peptide_molecule(
    pdb: Path,
    trajectory: Path,
    n_frames: int | None = 50,
    positions_key: str = "positions",
    name: str | None = None,
) -> CGMolecule:
    """Build one molecule's fit input from its all-atom topology and trajectory.

    :param pdb: All-atom topology; its atom order must match the trajectory's."""
    aa_topology = md.load_topology(str(pdb))
    indices, types, masses = protein_beads(aa_topology)
    coords = load_cg_frames(trajectory, pdb, indices, n_frames, positions_key)
    neighbor_lists = protein_neighbor_lists(aa_topology, indices)
    return CGMolecule(coords, types, masses, neighbor_lists, name or trajectory.stem)
