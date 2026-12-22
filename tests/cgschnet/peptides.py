"""Small peptides and a toy force-matching dataset, for the topology, prior and prior-CLI tests."""

import json
from pathlib import Path

import mdtraj as md
import numpy as np

from md_simulations.cgschnet.topology import CGMolecule, protein_beads, protein_neighbor_lists

# AL_CG_MAP on the heavy atoms of alanine_dipeptide(): ACE C, ALA N CA CB C, NME N.
ALA2_BEADS = np.array([1, 3, 4, 5, 6, 8])


def alanine_dipeptide() -> md.Topology:
    """Heavy-atom ACE-ALA-NME with bonds, in AMBER order.

    :return: An mdtraj ``Topology`` of 10 atoms."""
    topology = md.Topology()
    chain = topology.add_chain()
    atoms = {}
    layout = (
        ("ACE", ["CH3", "C", "O"]),
        ("ALA", ["N", "CA", "CB", "C", "O"]),
        ("NME", ["N", "C"]),
    )
    for resname, names in layout:
        residue = topology.add_residue(resname, chain)
        for name in names:
            element = {"N": md.element.nitrogen, "O": md.element.oxygen}.get(
                name, md.element.carbon
            )
            atoms[(resname, name)] = topology.add_atom(name, element, residue)
    bonds = [
        (("ACE", "CH3"), ("ACE", "C")),
        (("ACE", "C"), ("ACE", "O")),
        (("ACE", "C"), ("ALA", "N")),
        (("ALA", "N"), ("ALA", "CA")),
        (("ALA", "CA"), ("ALA", "CB")),
        (("ALA", "CA"), ("ALA", "C")),
        (("ALA", "C"), ("ALA", "O")),
        (("ALA", "C"), ("NME", "N")),
        (("NME", "N"), ("NME", "C")),
    ]
    for a, b in bonds:
        topology.add_bond(atoms[a], atoms[b])
    return topology


def polyalanine(n: int) -> tuple[md.Topology, np.ndarray]:
    """Heavy-atom ACE-(ALA)n-NME with bonds, and its beads: ACE C, N CA CB C per Ala, NME N."""
    topology = md.Topology()
    chain = topology.add_chain()
    ala = ("ALA", ["N", "CA", "CB", "C", "O"], [("N", "CA"), ("CA", "CB"), ("CA", "C"), ("C", "O")])
    layout = [("ACE", ["CH3", "C", "O"], [("CH3", "C"), ("C", "O")])]
    layout += [ala] * n + [("NME", ["N", "C"], [("N", "C")])]
    previous = None
    for resname, names, bonds in layout:
        residue = topology.add_residue(resname, chain)
        atoms = {name: topology.add_atom(name, md.element.carbon, residue) for name in names}
        if previous is not None:
            topology.add_bond(previous, atoms["N"])
        for a, b in bonds:
            topology.add_bond(atoms[a], atoms[b])
        previous = atoms["C"]

    beads = [
        atom.index
        for atom in topology.atoms
        if (atom.residue.name, atom.name) in {("ACE", "C"), ("NME", "N")}
        or (atom.residue.name == "ALA" and atom.name in ("N", "CA", "CB", "C"))
    ]
    return topology, np.array(beads)


def peptide(residues: list[str]) -> md.Topology:
    """One chain on N CA CB C O beads only (no CB in GLY).

    The prior terms and the bead vocabulary are read off names and residues, so a topology
    carrying just the bead atoms stands in for an all-atom one."""
    topology = md.Topology()
    chain = topology.add_chain()
    for resname in residues:
        residue = topology.add_residue(resname, chain)
        names = ["N", "CA", "C", "O"] if resname == "GLY" else ["N", "CA", "CB", "C", "O"]
        for name in names:
            element = md.element.nitrogen if name == "N" else md.element.carbon
            topology.add_atom(name, element, residue)
    return topology


def molecule(residues: list[str], n_frames: int = 60, seed: int = 0) -> CGMolecule:
    """A jittered molecule of the given sequence, ready to pool."""
    topology = peptide(residues)
    indices, types, masses = protein_beads(topology)
    rng = np.random.default_rng(seed)
    reference = 1.5 * np.cumsum(rng.standard_normal((len(indices), 3)), axis=0)
    coords = (reference + 0.1 * rng.standard_normal((n_frames, len(indices), 3))).astype(np.float32)
    lists = protein_neighbor_lists(topology, indices)
    return CGMolecule(coords, types, masses, lists, "".join(residues))


def write_toy_dataset(directory: Path, run_lengths: list[int]) -> int:
    """Write a jittered ala2 force-matching dataset pooling runs of the given lengths.

    :return: The number of frames."""
    topology = alanine_dipeptide()
    md.Trajectory(np.zeros((1, topology.n_atoms, 3)), topology).save_pdb(str(directory / "aa.pdb"))

    rng = np.random.default_rng(0)
    reference = np.array(
        [
            [0.0, 0, 0],
            [1.33, 0, 0],
            [1.9, 1.35, 0],
            [1.4, 2.1, 1.2],
            [3.4, 1.4, 0.1],
            [4.0, 2.5, 0.6],
        ]
    )
    n_frames = sum(run_lengths)
    coords = (reference + 0.05 * rng.standard_normal((n_frames, 6, 3))).astype(np.float32)
    forces = rng.standard_normal((n_frames, 6, 3)).astype(np.float32)
    np.save(directory / "cg_coords.npy", coords)
    np.save(directory / "cg_forces.npy", forces)
    np.save(directory / "bead_indices.npy", ALA2_BEADS)
    meta = {
        "runs": [{"n_frames": n} for n in run_lengths],
        "delta_forces": False,
        "aa_topology": str(directory / "aa.pdb"),
        "temperature": 330.0,
        "name": "ala2",
    }
    (directory / "dataset.json").write_text(json.dumps(meta))
    return n_frames
