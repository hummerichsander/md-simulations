#!/usr/bin/env python3
"""Fit the fixed priors of a CGSchNet trained from scratch, and write its mlcg inputs.

Fine-tuning reuses the transferable checkpoint's priors (:mod:`.cgschnet_finetune`); a
molecule outside that model's vocabulary -- alanine dipeptide on the ``AL_CG_MAP`` beads,
say -- needs its own. This module takes a force-matching dataset from
:mod:`.cgschnet_dataset` (built *without* ``--cgschnet-config``) and writes the three
things ``mlcg-train_h5`` and :class:`~md_simulations.torch_potentials.cgschnet.CGSchNetPotential`
then need:

* ``priors.pt`` -- a ``ModuleDict`` of ``GradientsOut``-wrapped bond, angle, dihedral and
  repulsion priors, Boltzmann-inverted from the dataset. ``mlcg-combine_model --prior``
  reads it as is.
* ``<name>_bysegment.h5`` -- the delta forces (total minus prior), cut into contiguous time
  blocks within each pooled run so a whole block, or a whole run, can be held out for
  validation.
* ``configurations.pt`` -- a few dataset frames as ``AtomicData`` carrying ``atom_types``,
  masses and the prior neighbour lists, keyed by prior name.

The CG topology is derived from the all-atom bond graph rather than from bead order: two
beads are bonded when the all-atom path between them runs through non-bead atoms only.
mlcg's ``add_chain_*`` helpers assume a linear chain in index order, which is wrong as
soon as a bead branches off it (CB on CA), and silently so for the dihedrals.

That generic ``graph`` scheme is the default. It fits omega (CA-C-N-CA across a peptide bond) as
its own term at Fourier degree 1 and every other dihedral at 3, which covers polyalanine on
N CA CB C. On a protein mapped to N CA CB C O its dihedrals still include stiff ones (the carbonyl
plane, the CG proline ring; ~1e11 coefficients on chignolin), so ``--scheme protein`` instead
reproduces the terms and Fourier degrees of mlcg's transferable model
(:func:`protein_neighbor_lists`).

Usage::

    md-sim-cgschnet-priors --dataset <data-root>/<system>_fm_<T>K
    md-sim-cgschnet-priors --dataset <data-root>/<system>_fm_<T>K --scheme protein

Both fit one molecule. The transferable priors are meant to be shared across sequences, so
``md-sim-cgschnet-transferable-priors`` (:func:`build_transferable_priors`) pools the frames of
many peptide topologies into a single fit -- coordinates only, no force-matching dataset -- and
reports which of a reference prior set's parameter tuples the refit covers.
"""

import argparse
import contextlib
import fnmatch
import glob
import json
import logging
import sys
from collections.abc import Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path
from typing import Literal

import mdtraj as md
import numpy as np
import torch
from torch import Tensor

from md_simulations.prep.cgschnet_finetune import write_multi_h5

logger = logging.getLogger("md_simulations.prep.cgschnet_priors")

KB_KCAL = 0.0019872041
# pairs this many bonds apart or closer are covered by the bond, angle and dihedral terms.
MAX_BONDED_SEPARATION = 3
CAP_RESIDUES = ("ACE", "NME")


def bead_types(aa_topology: md.Topology, indices: np.ndarray) -> Tensor:
    """Embedding type of each bead: CA by residue, cap beads by residue and name, the rest by name.

    The transferable models' scheme, which ``CGSchNetPotential`` checks for: N, C and O share one
    type across residues and CA carries the residue identity. Types are numbered in order of first
    appearance, so a molecule whose beads are all distinct gets ``arange``.

    :param aa_topology: All-atom topology.
    :param indices: All-atom index of each bead, in bead order.
    :return: ``(N,)`` integer bead types."""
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

    :param aa_topology: All-atom topology with bonds.
    :param indices: All-atom index of each bead, in bead order.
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
    """Build the mlcg CG topology: one type per bead, with bonds, angles and dihedrals.

    :param aa_topology: All-atom topology with bonds.
    :param indices: All-atom index of each bead, in bead order.
    :return: An ``mlcg.geometry.topology.Topology``."""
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

    :param n: Number of beads.
    :param bonds: Bead pairs bonded in the CG topology.
    :param min_separation: Fewest bonds between the two beads of a kept pair.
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
    """Bead pairs more than ``MAX_BONDED_SEPARATION`` bonds apart (or disconnected).

    :param topology: The mlcg CG topology from :func:`cg_topology`.
    :return: ``(2, n_pairs)`` index tensor with ``i < j`` in each column."""
    bonds = list(zip(*topology.bonds))
    return separated_pairs(topology.n_atoms, bonds, MAX_BONDED_SEPARATION + 1)


def is_omega(topology, dihedral: tuple[int, int, int, int]) -> bool:
    """Whether a dihedral is CA-C-N-CA across a peptide bond, in either direction.

    :param topology: The mlcg CG topology from :func:`cg_topology`.
    :param dihedral: Bead indices ``(i, j, k, m)``.
    :return: True for an omega dihedral."""
    names = [topology.names[b] for b in dihedral]
    _, j, k, _ = dihedral
    across = topology.resids[j] != topology.resids[k]
    return across and names in (["CA", "C", "N", "CA"], ["CA", "N", "C", "CA"])


def prior_neighbor_lists(topology) -> dict[str, dict]:
    """Neighbour lists of every prior term, keyed by the prior's name.

    Omega gets its own term, so it can be fit at a lower Fourier degree than the other dihedrals.

    :param topology: The mlcg CG topology from :func:`cg_topology`.
    :return: Name -> mlcg neighbour-list dict, for the terms that have interactions."""
    from mlcg.neighbor_list.neighbor_list import make_neighbor_list
    from mlcg.nn import Dihedral, HarmonicAngles, HarmonicBonds, Repulsion

    dihedrals = torch.tensor(topology.dihedrals, dtype=torch.long).reshape(4, -1)
    omega = torch.tensor([is_omega(topology, tuple(d)) for d in dihedrals.t().tolist()])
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

    The terms, names and atom orders of the transferable checkpoint's ``configurations.pt``:
    backbone-tree bonds and angles split into N-terminal, bulk and C-terminal terms, per-residue
    ``<RES>_phi`` and ``<RES>_psi``, ``pro_omega`` / ``non_pro_omega`` (by the residue after the
    peptide bond), the impropers ``gamma_1`` (N CB C CA, the CA chirality) and ``gamma_2``
    (CA O N+ C, the carbonyl plane), and ``non_bonded`` for pairs five or more bonds apart. The
    proline ring is not closed: N-CB is not a bond here, unlike in :func:`cg_bonds`.

    :param aa_topology: All-atom topology.
    :param indices: All-atom index of each bead, in bead order.
    :return: Name -> mlcg neighbour-list dict, for the terms that have interactions."""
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
    """Wrap CG frames as mlcg ``AtomicData``.

    :param coords: ``(F, N, 3)`` CG coordinates in Angstrom.
    :param types: ``(N,)`` bead types.
    :param masses: ``(N,)`` bead masses.
    :param neighbor_lists: Prior neighbour lists from :func:`prior_neighbor_lists`.
    :return: One ``AtomicData`` per frame."""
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


# Omega is a ~6 deg wide peak at 180 deg; the 6-degree fit gave it |k| ~ 3e5 on ala5.
GRAPH_DIHEDRAL_DEGREES = {"dihedrals": 3, "omega": 1}


def fit_priors(
    coords: np.ndarray, types: Tensor, masses: Tensor, neighbor_lists: dict, temperature: float
) -> torch.nn.ModuleDict:
    """Boltzmann-invert every prior term from the frames' feature histograms.

    :param coords: ``(F, N, 3)`` CG coordinates in Angstrom.
    :param types: ``(N,)`` bead types.
    :param masses: ``(N,)`` bead masses.
    :param neighbor_lists: Prior neighbour lists from :func:`prior_neighbor_lists`.
    :param temperature: Temperature of the source ensemble in K.
    :return: Prior name -> ``GradientsOut``-wrapped prior."""
    from mlcg.geometry.statistics import compute_statistics, fit_baseline_models
    from mlcg.nn import Dihedral, GradientsOut, HarmonicAngles, HarmonicBonds, Repulsion

    data = collated(coords, types, masses, neighbor_lists)
    beta = 1.0 / (KB_KCAL * temperature)
    classes = [HarmonicBonds, HarmonicAngles, Repulsion]
    priors, _ = fit_baseline_models(data, beta, [c for c in classes if c.name in neighbor_lists])

    for name, n_degs in GRAPH_DIHEDRAL_DEGREES.items():
        if name in neighbor_lists:
            statistics = compute_statistics(
                data, name, beta, TargetPrior=Dihedral, target_fit_kwargs={"n_degs": n_degs}
            )
            priors[name] = Dihedral(statistics, n_degs=n_degs, name=name)

    return torch.nn.ModuleDict({k: GradientsOut(v, targets="forces") for k, v in priors.items()})


# Fourier degrees of the transferable checkpoint's dihedral terms; every other phi / psi has 3.
# Stiff terms get few degrees: a 4-11 deg wide peak fills too few histogram bins for more.
PROTEIN_DIHEDRAL_DEGREES = {
    "PRO_phi": 1,
    "pro_omega": 2,
    "non_pro_omega": 1,
    "gamma_1": 1,
    "gamma_2": 1,
}


def fit_protein_priors(
    coords: np.ndarray, types: Tensor, masses: Tensor, neighbor_lists: dict, temperature: float
) -> torch.nn.ModuleDict:
    """Boltzmann-invert the terms of :func:`protein_neighbor_lists` with mlcg's protein classes.

    One molecule's fit; :func:`fit_transferable_priors` pools many topologies into one.

    :param coords: ``(F, N, 3)`` CG coordinates in Angstrom.
    :param types: ``(N,)`` bead types.
    :param masses: ``(N,)`` bead masses.
    :param neighbor_lists: Prior neighbour lists from :func:`protein_neighbor_lists`.
    :param temperature: Temperature of the source ensemble in K.
    :return: Prior name -> ``GradientsOut``-wrapped prior."""
    molecule = CGMolecule(coords, types, masses, neighbor_lists)
    return fit_transferable_priors([molecule], temperature, list(neighbor_lists))


def collated(coords: np.ndarray, types: Tensor, masses: Tensor, neighbor_lists: dict):
    """Collate one molecule's CG frames into one batched mlcg ``AtomicData``.

    :param coords: ``(F, N, 3)`` CG coordinates in Angstrom.
    :param types: ``(N,)`` bead types.
    :param masses: ``(N,)`` bead masses.
    :param neighbor_lists: Prior neighbour lists.
    :return: The collated ``AtomicData``."""
    molecule = CGMolecule(coords, types, masses, neighbor_lists)
    return collated_molecules([molecule], list(neighbor_lists))


# ---------------------------------------------------------------------------
# Many topologies at once: the transferable priors pooled over whole peptide sets
# ---------------------------------------------------------------------------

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
NM_TO_ANGSTROM = 10.0


@dataclass(frozen=True)
class CGMolecule:
    """One molecule's contribution to a pooled prior fit.

    :param coords: ``(F, N, 3)`` CG coordinates in Angstrom.
    :param types: ``(N,)`` bead types.
    :param masses: ``(N,)`` bead masses.
    :param neighbor_lists: Its own prior neighbour lists, over its own bead indices.
    :param name: Label for logs and the fit summary, e.g. the sequence."""

    coords: np.ndarray
    types: Tensor
    masses: Tensor
    neighbor_lists: dict
    name: str = ""


def term_order(name: str) -> int:
    """Number of beads a protein prior term relates.

    :param name: A term of :func:`protein_neighbor_lists`.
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
    """An mlcg neighbour list of the right shape carrying no interaction.

    :param name: The term's name, which becomes its tag.
    :param order: Beads per interaction; taken from :func:`term_order` when omitted.
    :return: A neighbour-list dict with a ``(order, 0)`` index mapping."""
    order = term_order(name) if order is None else order
    return {
        "tag": name,
        "order": order,
        "index_mapping": torch.zeros((order, 0), dtype=torch.long),
        "cell_shifts": None,
        "rcut": None,
        "self_interaction": None,
        "mapping_batch": torch.zeros((0,), dtype=torch.long),
    }


def pad_neighbor_lists(neighbor_lists: dict, terms: Iterable[str]) -> dict:
    """Give a molecule an empty entry for every term it does not have.

    ``collate`` raises ``KeyError`` as soon as two items' neighbour-list key sets differ, and they
    always do across sequences: a ``GV`` dipeptide has no ``VAL_phi`` term and ``MYTSE`` has no
    ``ALA_phi``. Padding to the union makes a heterogeneous set collatable; an empty term
    contributes no interaction, so it changes no statistic.

    :param neighbor_lists: One molecule's neighbour lists.
    :param terms: The union of term names to pad to.
    :return: A new dict with the molecule's lists plus an empty one per missing term.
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
    """Every term any of the molecules has, sorted.

    :param molecules: The molecules going into one fit.
    :return: The sorted union of their neighbour-list keys."""
    return sorted({name for molecule in molecules for name in molecule.neighbor_lists})


def collated_molecules(molecules: Sequence[CGMolecule], terms: Iterable[str] | None = None):
    """Collate the frames of many topologies into one batched mlcg ``AtomicData``.

    ``compute_statistics`` pools by bead-type tuple rather than by molecule, so a collated set of
    different sequences and lengths fits one shared parameter per type tuple.

    :param molecules: The molecules, each with its own beads and neighbour lists.
    :param terms: Terms to pad every molecule to; their union when omitted.
    :return: The collated ``AtomicData``.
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

    Beads come out in mlcg's order (by residue, then N CA CB C O), whatever order the all-atom
    topology lists them in.

    :param aa_topology: All-atom topology, one protein chain.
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
    """Evenly spaced frame indices.

    :param n_available: Frames in the trajectory.
    :param n_frames: How many to keep; all of them when None or larger than the trajectory.
    :return: The indices to keep, ascending."""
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
    :param pdb: The matching all-atom topology (mdtraj needs it for a bare trajectory file).
    :param indices: All-atom index of each bead.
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

    :param pdb: All-atom topology; its atom order must match the trajectory's.
    :param trajectory: ``.npz`` of positions in nm, or anything mdtraj reads.
    :param n_frames: Frames to keep, evenly spaced; all of them when None.
    :param positions_key: Array name holding the positions in an ``.npz``.
    :param name: Label; the trajectory's stem when omitted.
    :return: The molecule, ready to pool with others."""
    aa_topology = md.load_topology(str(pdb))
    indices, types, masses = protein_beads(aa_topology)
    coords = load_cg_frames(trajectory, pdb, indices, n_frames, positions_key)
    neighbor_lists = protein_neighbor_lists(aa_topology, indices)
    return CGMolecule(coords, types, masses, neighbor_lists, name or trajectory.stem)


def fit_transferable_priors(
    molecules: Sequence[CGMolecule],
    temperature: float,
    terms: Iterable[str] | None = None,
) -> torch.nn.ModuleDict:
    """Fit the transferable protein priors from many topologies at once.

    Every molecule's frames go into one collated ``AtomicData``, so each parameter is Boltzmann
    inverted from the pooled histogram of its bead-type tuple across all of them.

    :param molecules: The molecules, each with its own beads and neighbour lists.
    :param temperature: Temperature of the source ensembles in K (they must share one).
    :param terms: Terms to fit; the molecules' union when omitted. A term no molecule has an
        interaction for is skipped with a warning rather than fitted from nothing.
    :return: Prior name -> ``GradientsOut``-wrapped prior."""
    terms = list(terms) if terms is not None else union_terms(molecules)
    data = collated_molecules(molecules, terms)
    return fit_collated_protein_priors(data, terms, 1.0 / (KB_KCAL * temperature))


def fit_collated_protein_priors(data, terms: Iterable[str], beta: float) -> torch.nn.ModuleDict:
    """Boltzmann-invert the named protein terms of an already collated ``AtomicData``.

    :param data: The collated ``AtomicData`` from :func:`collated_molecules`.
    :param terms: Term names to fit.
    :param beta: Inverse temperature in 1/(kcal/mol).
    :return: Prior name -> ``GradientsOut``-wrapped prior.
    :raises ValueError: On a term with no protein prior class."""
    from mlcg.geometry.statistics import compute_statistics
    from mlcg.nn import Dihedral, GradientsOut, Repulsion
    from mlcg.nn.prior.harmonic import GeneralAngles, GeneralBonds

    priors = torch.nn.ModuleDict()
    for name in terms:
        n_interactions = data.neighbor_list[name]["index_mapping"].shape[1]
        if n_interactions == 0:
            logger.warning(f"{name}: no interaction in the pooled set; term not fit.")
            continue
        logger.info(f"{name}: fitting {n_interactions} interactions")
        match name:
            case "non_bonded":
                prior = Repulsion(compute_statistics(data, name, beta, TargetPrior=Repulsion))
                prior.name = name
            case _ if name.endswith("_bonds"):
                statistics = compute_statistics(data, name, beta, TargetPrior=GeneralBonds)
                prior = GeneralBonds(statistics, name)
            case _ if name.endswith("_angles"):
                statistics = compute_statistics(data, name, beta, TargetPrior=GeneralAngles)
                prior = GeneralAngles(statistics, name)
            case _ if term_order(name) == 4:
                n_degs = PROTEIN_DIHEDRAL_DEGREES.get(name, 3)
                statistics = compute_statistics(
                    data, name, beta, TargetPrior=Dihedral, target_fit_kwargs={"n_degs": n_degs}
                )
                prior = Dihedral(statistics, n_degs=n_degs, name=name)
            case _:  # unreachable: term_order rejects anything else first.
                raise ValueError(f"no protein prior class for term {name!r}.")
        dropped = drop_unfit_keys(prior)
        if dropped:
            logger.warning(f"{name}: dropped {dropped} type tuple(s) whose fit did not converge.")
        priors[name] = GradientsOut(prior, targets="forces")

    return priors


# ---------------------------------------------------------------------------
# Coverage against a reference prior set, and the union merge that fills the gaps
# ---------------------------------------------------------------------------


def prior_modules(priors) -> dict[str, torch.nn.Module]:
    """The analytic priors of a prior set, unwrapped and keyed by term.

    :param priors: A ``ModuleDict`` of ``GradientsOut``-wrapped priors, or the ``SumOut`` of a
        combined checkpoint (whose trainable terms, SchNet, are skipped).
    :return: Term name -> the prior module itself."""
    models = getattr(priors, "models", priors)
    unwrapped = {}
    for name, module in models.items():
        inner = getattr(module, "model", module)
        if hasattr(inner, "allowed_interaction_keys"):
            unwrapped[name] = inner
    return unwrapped


def load_prior_modules(path: Path) -> dict[str, torch.nn.Module]:
    """Read a reference prior set off disk.

    :param path: ``priors.pt``, or a combined model-and-prior checkpoint.
    :return: Term name -> the prior module itself."""
    return prior_modules(torch.load(str(path), map_location="cpu", weights_only=False))


def _parameter_buffers(prior: torch.nn.Module) -> dict[str, Tensor]:
    """The prior's parameter tensors, indexed by bead-type tuple.

    :param prior: An analytic prior (``Harmonic``, ``Dihedral``, ``Repulsion``, ...).
    :return: Buffer name -> tensor."""
    return dict(prior.named_buffers())


def _at_key(buffer: Tensor, key: tuple[int, ...]) -> Tensor:
    """One type tuple's slice of a parameter tensor.

    ``Dihedral`` keeps its Fourier coefficients as ``(n_degs, *types)``; every other buffer is
    indexed by the type tuple alone.

    :param buffer: A parameter tensor.
    :param key: The bead-type tuple.
    :return: The tensor at that key (a scalar, or one value per Fourier degree)."""
    return buffer[key] if buffer.ndim == len(key) else buffer[(slice(None), *key)]


def canonical_key(key: Iterable[int]) -> tuple[int, ...]:
    """A type tuple in the orientation-independent form mlcg's symmetrised keys share.

    :param key: A bead-type tuple.
    :return: The lesser of the tuple and its reverse."""
    key = tuple(int(t) for t in key)
    return min(key, key[::-1])


def populated_keys(prior: torch.nn.Module) -> set[tuple[int, ...]]:
    """The canonical type tuples this prior actually carries parameters for.

    :param prior: An analytic prior.
    :return: The canonical keys whose parameters are all finite."""
    buffers = _parameter_buffers(prior)
    keys = set()
    for key in prior.allowed_interaction_keys:
        key = tuple(int(t) for t in key)
        if all(torch.isfinite(_at_key(buffer, key)).all() for buffer in buffers.values()):
            keys.add(canonical_key(key))
    return keys


def drop_unfit_keys(prior: torch.nn.Module) -> int:
    """Zero out and forget the type tuples whose fit returned non-finite parameters.

    ``curve_fit`` gives up on a sparsely sampled feature and mlcg then stores NaN, which would
    poison every force the prior touches rather than only its own term.

    :param prior: An analytic prior, modified in place.
    :return: How many canonical type tuples were dropped."""
    buffers = _parameter_buffers(prior)
    good = populated_keys(prior)
    dropped = set()
    for key in list(prior.allowed_interaction_keys):
        key = tuple(int(t) for t in key)
        if canonical_key(key) in good:
            continue
        dropped.add(canonical_key(key))
        for buffer in buffers.values():
            _at_key(buffer, key)[...] = 0.0
    prior.allowed_interaction_keys = [
        key for key in prior.allowed_interaction_keys if canonical_key(key) not in dropped
    ]
    return len(dropped)


def prior_coverage(priors, reference) -> dict:
    """Which of a reference set's parameter tuples a refit populated.

    A tuple the refit missed is not an error anywhere: the prior simply evaluates to zero for
    those beads at simulation time, which is why it is reported rather than left to be noticed.

    :param priors: The refit prior set.
    :param reference: The reference prior set (``ModuleDict`` or ``SumOut``).
    :return: ``n_reference_keys``, ``n_covered``, ``n_missing``, ``missing_terms`` (term ->
        the reference's type tuples the refit does not carry) and ``missing_terms_absent``
        (reference terms the refit has no prior for at all)."""
    ours = {name: populated_keys(prior) for name, prior in prior_modules(priors).items()}
    summary = {"n_reference_keys": 0, "n_covered": 0, "n_missing": 0, "missing_terms": {}}
    absent = []
    for name, prior in prior_modules(reference).items():
        if name not in ours:
            absent.append(name)
        got = ours.get(name, set())
        for key in prior.allowed_interaction_keys:
            summary["n_reference_keys"] += 1
            if canonical_key(key) in got:
                summary["n_covered"] += 1
            else:
                summary["n_missing"] += 1
                summary["missing_terms"].setdefault(name, []).append([int(t) for t in key])
    summary["missing_terms_absent"] = absent
    return summary


def _grow(buffer: Tensor, shape: tuple[int, ...]) -> Tensor:
    """A copy of a parameter tensor zero-padded up to the given shape.

    :param buffer: The tensor to grow.
    :param shape: Target shape, at least as large as the tensor's in every dimension.
    :return: The padded tensor (the original, when it is already that large)."""
    if tuple(buffer.shape) == tuple(shape):
        return buffer
    grown = torch.zeros(shape, dtype=buffer.dtype)
    grown[tuple(slice(0, size) for size in buffer.shape)] = buffer
    return grown


def _merge_term(ours: torch.nn.Module, theirs: torch.nn.Module) -> torch.nn.Module:
    """Fill one refit term's unpopulated type tuples from the reference's.

    :param ours: The refit prior, modified in place; its values win wherever it has them.
    :param theirs: The reference prior for the same term.
    :return: The merged prior.
    :raises ValueError: If the two do not carry the same parameters (a different Fourier degree,
        say), so their tensors cannot be mixed."""
    mine, reference = _parameter_buffers(ours), _parameter_buffers(theirs)
    if set(mine) != set(reference):
        raise ValueError(
            f"cannot merge {ours.name!r}: parameters {sorted(mine)} vs {sorted(reference)}."
        )
    for name, buffer in mine.items():
        shape = tuple(max(a, b) for a, b in zip(buffer.shape, reference[name].shape, strict=True))
        ours.register_buffer(name, _grow(buffer, shape))

    mine = _parameter_buffers(ours)
    got = populated_keys(ours)
    added = []
    for key in theirs.allowed_interaction_keys:
        key = tuple(int(t) for t in key)
        if canonical_key(key) in got:
            continue
        for name, buffer in mine.items():
            _at_key(buffer, key)[...] = _at_key(reference[name], key)
        added.append(key)
    ours.allowed_interaction_keys = list(ours.allowed_interaction_keys) + added
    return ours


def merge_priors(priors, reference) -> torch.nn.ModuleDict:
    """Union-merge a refit prior set onto a reference one: refit values win, the rest falls back.

    This is what makes a hybrid refit possible -- fit only the terms the new ensemble actually
    improves (the terminal bonds and angles, phi and psi), and keep the reference's parameters
    everywhere else instead of leaving a zero prior behind.

    :param priors: The refit prior set.
    :param reference: The reference prior set (``ModuleDict`` or ``SumOut``).
    :return: A new ``ModuleDict`` of ``GradientsOut``-wrapped priors over the union of terms."""
    from mlcg.nn import GradientsOut

    ours, theirs = prior_modules(priors), prior_modules(reference)
    merged = torch.nn.ModuleDict()
    for name, prior in theirs.items():
        mine = deepcopy(ours[name]) if name in ours else None
        prior = _merge_term(mine, prior) if mine is not None else deepcopy(prior)
        merged[name] = GradientsOut(prior, targets="forces")
    for name, prior in ours.items():
        if name not in theirs:
            merged[name] = GradientsOut(deepcopy(prior), targets="forces")
    return merged


# ---------------------------------------------------------------------------
# The driver: fit the transferable priors from a directory of peptide trajectories
# ---------------------------------------------------------------------------


def discover_pairs(
    trajectories: Sequence[str], pdb_dir: Path, n_molecules: int | None, seed: int = 0
) -> list[tuple[Path, Path]]:
    """Sample (pdb, trajectory) pairs, taking from each pattern in turn.

    Round robin over the patterns rather than over their union, so one glob per peptide length
    gives a sample that spans the lengths evenly however many sequences each length has.

    :param trajectories: Trajectory files, glob patterns or directories, each sampled separately.
    :param pdb_dir: Directory holding ``<trajectory stem>.pdb`` for each one.
    :param n_molecules: How many pairs to keep; all of them when None.
    :param seed: Seed of the shuffle that picks which sequences.
    :return: The pairs, as ``(pdb, trajectory)``.
    :raises ValueError: If no pattern matched a trajectory with a topology beside it."""
    rng = np.random.default_rng(seed)
    pools = []
    for pattern in trajectories:
        path = Path(pattern)
        if path.is_dir():
            matches = sorted(path.rglob("*.npz"))
        elif path.exists():
            matches = [path]
        else:
            matches = sorted(Path(p) for p in glob.glob(pattern, recursive=True))
        pairs = []
        for trajectory in matches:
            pdb = pdb_dir / f"{trajectory.stem}.pdb"
            if pdb.exists():
                pairs.append((pdb, trajectory))
            else:
                logger.warning(f"no topology {pdb} for {trajectory}; skipped.")
        rng.shuffle(pairs)
        pools.append(pairs)

    picked: list[tuple[Path, Path]] = []
    for taken in zip_longest(*pools):
        for pair in taken:
            if pair is not None and (n_molecules is None or len(picked) < n_molecules):
                picked.append(pair)
    if not picked:
        raise ValueError(
            f"no trajectory with a topology in {pdb_dir} matched {list(trajectories)}."
        )
    return picked


def selected_terms(terms: Iterable[str], patterns: Sequence[str] | None) -> list[str]:
    """The terms whose name matches one of the glob patterns.

    :param terms: The available term names.
    :param patterns: ``fnmatch`` patterns, e.g. ``["n_term_*", "*_phi"]``; None keeps every term.
    :return: The kept terms, sorted.
    :raises ValueError: If a pattern matches nothing, which is always a typo."""
    terms = sorted(terms)
    if patterns is None:
        return terms
    kept: set[str] = set()
    for pattern in patterns:
        matches = fnmatch.filter(terms, pattern)
        if not matches:
            raise ValueError(f"term pattern {pattern!r} matches none of {terms}.")
        kept.update(matches)
    return sorted(kept)


def build_transferable_priors(
    trajectories: Sequence[str],
    pdb_dir: Path,
    out_dir: Path,
    temperature: float = 310.0,
    n_molecules: int | None = 300,
    n_frames: int = 50,
    n_configurations: int = 32,
    reference: Path | None = None,
    merge: bool = False,
    only_terms: Sequence[str] | None = None,
    seed: int = 0,
    positions_key: str = "positions",
) -> dict[str, object]:
    """Fit the transferable protein priors across many peptides and write the mlcg inputs.

    Prior fitting needs coordinates only, so this path takes trajectories directly and never asks
    for a force-matching dataset. It writes ``priors.pt`` and ``configurations.pt`` exactly as the
    single-molecule path does, plus a ``priors.json`` carrying the coverage report.

    :param trajectories: Trajectory files, glob patterns or directories; sampled in turn.
    :param pdb_dir: Directory of the matching all-atom topologies, named by trajectory stem.
    :param out_dir: Directory to write into; created if missing.
    :param temperature: Temperature of the source ensembles in K.
    :param n_molecules: Sequences to pool; all the patterns offer when None.
    :param n_frames: Frames kept per sequence, evenly spaced.
    :param n_configurations: Molecules written to ``configurations.pt``, one frame each.
    :param reference: A prior set to report coverage against, and to merge from.
    :param merge: Fill the type tuples the refit did not populate from ``reference``.
    :param only_terms: ``fnmatch`` patterns limiting which terms are refit (a hybrid refit keeps
        the rest of ``reference``); every term of the sampled molecules when None.
    :param seed: Seed of the sequence sample.
    :param positions_key: Array name holding the positions in an ``.npz`` trajectory.
    :return: Summary of what was fit and written, with the coverage report before (``coverage``)
        and, when merging, after the merge (``coverage_merged``).
    :raises ValueError: If ``merge`` or ``only_terms`` is asked for without a ``reference``."""
    if reference is None and (merge or only_terms):
        raise ValueError("--merge-reference and --only-terms need a --reference prior set.")

    pairs = discover_pairs(trajectories, pdb_dir, n_molecules, seed)
    logger.info(f"pooling {len(pairs)} sequences x {n_frames} frames at {temperature} K")
    molecules = [
        peptide_molecule(pdb, trajectory, n_frames, positions_key) for pdb, trajectory in pairs
    ]

    reference_modules = load_prior_modules(reference) if reference is not None else {}
    sampled = set(union_terms(molecules))
    # A pattern may name a term only the reference has; those are merged in, not fit from nothing.
    available = sorted(sampled | set(reference_modules))
    fit_terms = [name for name in selected_terms(available, only_terms) if name in sampled]
    logger.info(
        f"fitting {len(fit_terms)} terms over {sum(len(m.coords) for m in molecules)} frames"
    )

    priors = fit_transferable_priors(molecules, temperature, fit_terms)
    coverage = prior_coverage(priors, reference_modules) if reference_modules else {}
    if coverage:
        logger.info(
            f"coverage before merge: {coverage['n_covered']}/{coverage['n_reference_keys']} "
            f"of the reference's parameter tuples"
        )
    merged_coverage = {}
    if merge:
        priors = merge_priors(priors, reference_modules)
        merged_coverage = prior_coverage(priors, reference_modules)
        logger.info(
            f"coverage after merge: {merged_coverage['n_covered']}/"
            f"{merged_coverage['n_reference_keys']}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(priors, out_dir / "priors.pt")

    terms = sorted(priors)
    configurations = [
        atomic_data(
            molecule.coords[:1],
            molecule.types,
            molecule.masses,
            pad_neighbor_lists(
                {k: v for k, v in molecule.neighbor_lists.items() if k in set(terms)}, terms
            ),
        )[0]
        for molecule in molecules[:n_configurations]
    ]
    torch.save(configurations, out_dir / "configurations.pt")

    summary: dict[str, object] = {
        "priors": terms,
        "molecules": [molecule.name for molecule in molecules],
        "n_molecules": len(molecules),
        "n_frames_per_molecule": n_frames,
        "n_frames": int(sum(len(molecule.coords) for molecule in molecules)),
        "temperature": temperature,
        "fit_terms": fit_terms,
        "merged": bool(merge),
        "reference": str(reference) if reference is not None else None,
        "coverage": coverage,
        "coverage_merged": merged_coverage,
        "seed": seed,
    }
    (out_dir / "priors.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"wrote {out_dir / 'priors.pt'} and {len(configurations)} configurations")

    return summary


TRANSFERABLE_DESCRIPTION = """Fit the transferable protein priors across many peptide topologies.

Pools the frames of many sequences of different lengths into one fit, so each parameter is
Boltzmann inverted from the histogram of its bead-type tuple over all of them. Coordinates are
all it needs; no force-matching dataset is involved.

Usage::

    md-sim-cgschnet-transferable-priors \\
        --trajectories '<root>/trajectories/train/2AA/*/*.npz' '<root>/trajectories/train/5AA/*/*.npz' \\
        --pdb-dir <root>/pdbs/train --out <out-dir> --temperature 310 \\
        --n-molecules 300 --n-frames 30 --reference <checkpoint>.pt --merge-reference

``--reference`` reports which of that prior set's parameter tuples the refit failed to populate
(a missed tuple is a silent zero prior at simulation time). ``--merge-reference`` fills them in
from the reference, and with ``--only-terms`` that is a hybrid refit: refit the terminal and
backbone-dihedral terms, keep the reference's bulk bonds and angles.
"""


def main_transferable() -> None:
    """CLI entry point of the multi-topology fit."""
    from md_simulations.cli._output import EXIT_FAILURE, emit, fail

    parser = argparse.ArgumentParser(
        description=TRANSFERABLE_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--trajectories",
        required=True,
        nargs="+",
        help="Trajectory files, globs or directories; each is sampled in turn.",
    )
    parser.add_argument(
        "--pdb-dir", required=True, type=Path, help="All-atom topologies, named by trajectory stem."
    )
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--temperature", type=float, default=310.0, help="Ensemble temperature in K."
    )
    parser.add_argument("--n-molecules", type=int, default=300, help="Sequences to pool.")
    parser.add_argument("--n-frames", type=int, default=50, help="Frames kept per sequence.")
    parser.add_argument(
        "--n-configurations", type=int, default=32, help="Molecules in configurations.pt."
    )
    parser.add_argument(
        "--reference", type=Path, default=None, help="Prior set to check coverage against."
    )
    parser.add_argument(
        "--merge-reference",
        action="store_true",
        help="Fall back to the reference for every tuple the refit did not populate.",
    )
    parser.add_argument(
        "--only-terms",
        nargs="+",
        default=None,
        help="fnmatch patterns limiting which terms are refit, e.g. 'n_term_*' '*_phi'.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the sequence sample.")
    parser.add_argument(
        "--positions-key", default="positions", help="Positions array name in an .npz."
    )
    parser.add_argument("--json", action="store_true", help="Print one JSON object on stdout.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr)
    try:
        # mlcg prints its failed curve fits on stdout; the JSON envelope owns stdout here.
        with contextlib.redirect_stdout(sys.stderr):
            summary = build_transferable_priors(
                args.trajectories,
                args.pdb_dir,
                args.out,
                temperature=args.temperature,
                n_molecules=args.n_molecules,
                n_frames=args.n_frames,
                n_configurations=args.n_configurations,
                reference=args.reference,
                merge=args.merge_reference,
                only_terms=args.only_terms,
                seed=args.seed,
                positions_key=args.positions_key,
            )
    except (ValueError, FileNotFoundError) as exc:
        fail(
            exc, json_mode=args.json, code=EXIT_FAILURE, prog="md-sim-cgschnet-transferable-priors"
        )

    emit(
        {k: v for k, v in summary.items() if k != "molecules"},
        json_mode=args.json,
        human=f"wrote {args.out / 'priors.pt'}: {len(summary['priors'])} terms from "
        f"{summary['n_molecules']} sequences"
        + (
            f"; coverage {summary['coverage']['n_covered']}/"
            f"{summary['coverage']['n_reference_keys']}"
            if summary["coverage"]
            else ""
        ),
    )


def prior_forces(
    priors: torch.nn.ModuleDict,
    coords: np.ndarray,
    types: Tensor,
    masses: Tensor,
    neighbor_lists: dict,
    chunk: int = 20000,
) -> np.ndarray:
    """Evaluate the summed prior forces on every frame.

    :param priors: Output of :func:`fit_priors`.
    :param coords: ``(F, N, 3)`` CG coordinates in Angstrom.
    :param types: ``(N,)`` bead types.
    :param masses: ``(N,)`` bead masses.
    :param neighbor_lists: Prior neighbour lists from :func:`prior_neighbor_lists`.
    :param chunk: Frames per forward.
    :return: ``(F, N, 3)`` prior forces in kcal/mol/Angstrom."""
    from torch_geometric.loader import DataLoader

    forces = []
    for start in range(0, len(coords), chunk):
        block = coords[start : start + chunk]
        data = next(iter(DataLoader(atomic_data(block, types, masses, neighbor_lists), len(block))))
        total = torch.zeros_like(data.pos)
        for name, prior in priors.items():
            data = prior(data)
            total += data.out[name]["forces"].detach()
        forces.append(total.reshape(block.shape).numpy())

    return np.concatenate(forces)


def build_priors(
    dataset_dir: Path,
    fit_frames: int = 50000,
    n_blocks: int = 10,
    n_configurations: int = 32,
    scheme: Literal["graph", "protein"] = "graph",
    chunk: int = 20000,
) -> dict[str, object]:
    """Fit the priors of a dataset and write ``priors.pt``, the h5 and ``configurations.pt``.

    :param dataset_dir: Output directory of :mod:`.cgschnet_dataset` (no prior subtracted).
    :param fit_frames: Frames, evenly strided, the priors are fit on.
    :param n_blocks: Contiguous time blocks each run is cut into.
    :param n_configurations: Evenly spaced frames written as starting configurations.
    :param scheme: ``"graph"`` for terms read off the all-atom bond graph (any bead set, e.g.
        a bead map such as ``AL_CG_MAP``), ``"protein"`` for the transferable model's terms on N CA CB C O.
    :param chunk: Frames per prior-force forward; lower it when a large molecule runs out of memory.
    :return: Summary of what was written.
    :raises ValueError: If the dataset already has delta forces, or on an unknown scheme."""
    meta = json.loads((dataset_dir / "dataset.json").read_text())
    if meta["delta_forces"]:
        raise ValueError(f"{dataset_dir} already has delta forces; build it without a prior.")

    aa_topology = md.load_topology(meta["aa_topology"])
    indices = np.load(dataset_dir / "bead_indices.npy")
    coords = np.load(dataset_dir / "cg_coords.npy")
    forces = np.load(dataset_dir / "cg_forces.npy")

    match scheme:
        case "graph":
            neighbor_lists = prior_neighbor_lists(cg_topology(aa_topology, indices))
            fit = fit_priors
        case "protein":
            neighbor_lists = protein_neighbor_lists(aa_topology, indices)
            fit = fit_protein_priors
        case _:
            raise ValueError(f"unknown prior scheme {scheme!r}; expected 'graph' or 'protein'.")
    types = bead_types(aa_topology, indices)
    masses = torch.tensor([aa_topology.atom(int(i)).element.mass for i in indices])
    for name, nl in neighbor_lists.items():
        logger.info(f"{name}: {nl['index_mapping'].t().tolist()}")

    stride = max(1, len(coords) // fit_frames)
    priors = fit(coords[::stride], types, masses, neighbor_lists, meta["temperature"])
    torch.save(priors, dataset_dir / "priors.pt")

    delta = forces - prior_forces(priors, coords, types, masses, neighbor_lists, chunk)
    explained = 1 - (delta**2).mean() / (forces**2).mean()
    logger.info(
        f"delta forces: RMS {np.sqrt((delta**2).mean()):.2f} vs total "
        f"{np.sqrt((forces**2).mean()):.2f} kcal/mol/A (prior explains {100 * explained:.1f}%)"
    )
    np.save(dataset_dir / "cg_delta_forces.npy", delta)

    # blocks are cut within each run, so none straddles a run boundary.
    lengths = np.concatenate(
        [
            np.diff(np.linspace(0, run["n_frames"], n_blocks + 1).astype(np.int64))
            for run in meta["runs"]
        ]
    )
    names = write_multi_h5(
        dataset_dir / f"{meta['name']}_bysegment.h5",
        meta["name"],
        coords,
        delta,
        types.numpy(),
        lengths,
    )

    picks = np.linspace(0, len(coords) - 1, n_configurations).astype(np.int64)
    torch.save(
        atomic_data(coords[picks], types, masses, neighbor_lists),
        dataset_dir / "configurations.pt",
    )

    summary = {
        "priors": sorted(priors),
        "neighbor_lists": {k: v["index_mapping"].t().tolist() for k, v in neighbor_lists.items()},
        "fit_frames": int(len(coords[::stride])),
        "temperature": meta["temperature"],
        "scheme": scheme,
        "prior_explained_force_variance": float(explained),
        "segments": names,
        "segment_lengths": lengths.tolist(),
        "embedding_size": int(types.max()) + 1,
    }
    (dataset_dir / "priors.json").write_text(json.dumps(summary, indent=2))
    logger.info(f"wrote priors, {len(names)} segments and {n_configurations} configurations")

    return summary


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset", required=True, type=Path, help="md-sim-cgschnet-dataset output."
    )
    parser.add_argument(
        "--fit-frames", type=int, default=50000, help="Frames the priors are fit on."
    )
    parser.add_argument("--n-blocks", type=int, default=10, help="Contiguous h5 time blocks.")
    parser.add_argument("--n-configurations", type=int, default=32, help="Starting configurations.")
    parser.add_argument(
        "--scheme",
        default="graph",
        choices=["graph", "protein"],
        help="Prior terms: off the all-atom bond graph, or the transferable protein model's.",
    )
    parser.add_argument(
        "--chunk", type=int, default=20000, help="Frames per prior-force forward pass."
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_priors(
        args.dataset,
        args.fit_frames,
        args.n_blocks,
        args.n_configurations,
        args.scheme,
        args.chunk,
    )


if __name__ == "__main__":
    main()
