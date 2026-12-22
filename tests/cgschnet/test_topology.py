"""``cgschnet.topology``: bead types, bonds and neighbour lists, padding and frame loading."""

import importlib.util
import json
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest
import torch

from md_simulations.cgschnet import topology as cgt
from md_simulations.cgschnet.dataset import bead_indices
from md_simulations.cgschnet.topology import (
    bead_types,
    cg_bonds,
    cg_topology,
    prior_neighbor_lists,
    protein_neighbor_lists,
)

from .peptides import ALA2_BEADS, alanine_dipeptide, molecule, peptide, polyalanine

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mlcg") is None, reason="requires the 'cgschnet-potentials' extra"
)


def _as_sets(neighbor_lists: dict) -> dict[str, set]:
    """Neighbour lists as sets of index tuples, keyed by term name."""
    return {
        k: {tuple(c) for c in v["index_mapping"].t().tolist()} for k, v in neighbor_lists.items()
    }


def test_ala2_beads_bonds_and_interaction_lists_by_hand() -> None:
    """On ala2 the caps type apart, CB hangs off CA, and the four dihedrals and one 1-5 pair follow."""
    topology = alanine_dipeptide()
    assert bead_types(topology, ALA2_BEADS).tolist() == [0, 1, 2, 3, 4, 5]
    assert cg_bonds(topology, ALA2_BEADS) == [(0, 1), (1, 2), (2, 3), (2, 4), (4, 5)]
    # Dropping CA routes N to CB and C through it, but never across a bead.
    assert cg_bonds(topology, np.array([1, 3, 5, 6, 8])) == [(0, 1), (1, 2), (1, 3), (2, 3), (3, 4)]

    lists = _as_sets(prior_neighbor_lists(cg_topology(topology, ALA2_BEADS)))
    assert lists["angles"] == {(0, 1, 2), (1, 2, 3), (1, 2, 4), (3, 2, 4), (2, 4, 5)}
    dihedrals = {d if d[1] < d[2] else d[::-1] for d in lists["dihedrals"]}
    assert dihedrals == {(0, 1, 2, 3), (0, 1, 2, 4), (1, 2, 4, 5), (3, 2, 4, 5)}
    assert lists["repulsion"] == {(0, 5)}


def test_omega_is_its_own_term() -> None:
    """Each peptide bond between two Ala gives one CA-C-N-CA omega, kept out of the dihedrals."""
    topology, beads = polyalanine(3)
    lists = _as_sets(prior_neighbor_lists(cg_topology(topology, beads)))

    # ACE C 0, then N CA CB C at 1-4, 5-8, 9-12, NME N 13.
    assert {min(d, d[::-1]) for d in lists["omega"]} == {(2, 4, 5, 6), (6, 8, 9, 10)}
    assert not lists["omega"] & lists["dihedrals"]
    assert len(lists["dihedrals"]) == 4 * 3

    # A molecule too short for a dihedral splits into neither term instead of failing on `~omega`.
    short = peptide(["ALA"])
    short.add_bond(short.atom(0), short.atom(1))
    short.add_bond(short.atom(1), short.atom(3))
    short_lists = prior_neighbor_lists(cg_topology(short, np.array([0, 1, 3])))
    assert set(short_lists) == {"bonds", "angles"}


def test_protein_terms_on_a_tripeptide() -> None:
    """Per-residue phi/psi, a proline omega, and no bond closing the proline ring."""
    topology = md.Topology()
    chain = topology.add_chain()
    for resname in ("GLY", "PRO", "ALA"):
        residue = topology.add_residue(resname, chain)
        names = ["N", "CA", "C", "O"] if resname == "GLY" else ["N", "CA", "CB", "C", "O"]
        for name in names:
            topology.add_atom(name, md.element.carbon, residue)
    lists = _as_sets(protein_neighbor_lists(topology, np.arange(topology.n_atoms)))

    assert set(lists) == {
        "n_term_bonds",
        "bulk_bonds",
        "c_term_bonds",
        "n_term_angles",
        "bulk_angles",
        "c_term_angles",
        "PRO_phi",
        "ALA_phi",
        "GLY_psi",
        "PRO_psi",
        "pro_omega",
        "non_pro_omega",
        "gamma_1",
        "gamma_2",
        "non_bonded",
    }
    # GLY 0-3, PRO 4-8 (N CA CB C O), ALA 9-13.
    assert lists["pro_omega"] == {(1, 2, 4, 5)}
    assert lists["non_pro_omega"] == {(5, 7, 9, 10)}
    assert lists["gamma_1"] == {(4, 6, 7, 5), (9, 11, 12, 10)}
    bonds = lists["n_term_bonds"] | lists["bulk_bonds"] | lists["c_term_bonds"]
    assert len(bonds) == topology.n_atoms - 1
    assert (4, 6) not in bonds


def test_protein_terms_match_the_transferable_model(data_root: Path) -> None:
    """On trp-cage the protein lists equal the transferable ``configurations.pt``'s, term by term."""
    trpcage = data_root / "trp-cage"
    if not (dataset := trpcage / "fm_330K" / "dataset.json").exists():
        pytest.skip(f"{dataset} not present (the data root is not part of the repo)")
    meta = json.loads(dataset.read_text())
    paths = [data_root / meta["aa_topology"], data_root / meta["bead_pdb"]]
    if not all(path.exists() for path in [*paths, trpcage / "configurations.pt"]):
        pytest.skip("the trp-cage dataset's topologies or configurations are not in the data root")
    aa_topology = md.load_topology(str(paths[0]))
    indices = bead_indices(aa_topology, md.load_topology(str(paths[1])))

    ours = _as_sets(protein_neighbor_lists(aa_topology, indices))
    reference = torch.load(trpcage / "configurations.pt", weights_only=False)[0].neighbor_list
    theirs = {k: v for k, v in _as_sets(reference).items() if v}

    def canonical(term: set) -> set:
        """Undirected form of each feature, as mlcg's symmetrised types treat them."""
        return {min(f, f[::-1]) for f in term}

    assert set(ours) == set(theirs)
    for name in theirs:
        assert canonical(ours[name]) == canonical(theirs[name]), name


def test_transferable_bead_types_share_the_backbone_and_read_aliases() -> None:
    """Backbone types are shared, CB carries the residue, HIE is a histidine, and strangers raise."""
    _, types, _ = cgt.protein_beads(peptide(["ALA", "GLY", "HIE"]))
    assert types.tolist() == [21, 22, 1, 23, 24, 21, 6, 23, 24, 21, 22, 7, 23, 24]

    with pytest.raises(ValueError, match="standard amino acid"):
        cgt.protein_beads(peptide(["ALA", "XYZ"]))


def test_padding_makes_heterogeneous_molecules_collatable() -> None:
    """Molecules whose term sets differ collate once padded to their union, with empty typed entries."""
    molecules = [molecule(["GLY", "VAL"]), molecule(["MET", "TYR", "THR", "SER", "GLU"], seed=1)]
    assert set(molecules[0].neighbor_lists) != set(molecules[1].neighbor_lists)

    data = cgt.collated_molecules(molecules)
    assert data.atom_types.shape[0] == sum(len(m.coords) * len(m.types) for m in molecules)
    # Padding adds interactions to no term: VAL_phi comes from the dipeptide alone.
    assert data.neighbor_list["VAL_phi"]["index_mapping"].shape[1] == len(molecules[0].coords)

    padded = cgt.pad_neighbor_lists({}, ["bulk_bonds", "bulk_angles", "ALA_phi", "non_bonded"])
    assert [entry["order"] for entry in padded.values()] == [2, 3, 4, 2]
    assert all(entry["index_mapping"].shape[1] == 0 for entry in padded.values())
    assert all(entry["tag"] == name for name, entry in padded.items())


def test_frames_are_converted_to_angstrom_on_the_beads_only(tmp_path: Path) -> None:
    """A trajectory in nm comes back ten times larger, on the beads only, and evenly subsampled."""
    topology = peptide(["ALA", "GLY"])
    indices, _, _ = cgt.protein_beads(topology)
    positions = np.arange(4 * (topology.n_atoms + 2) * 3, dtype=np.float32)
    positions = positions.reshape(4, topology.n_atoms + 2, 3)
    np.savez(tmp_path / "AG.npz", sequence="AG", positions=positions)
    md.Trajectory(np.zeros((1, topology.n_atoms, 3)), topology).save_pdb(str(tmp_path / "AG.pdb"))

    coords = cgt.load_cg_frames(tmp_path / "AG.npz", tmp_path / "AG.pdb", indices, n_frames=2)
    assert coords.shape == (2, len(indices), 3)
    np.testing.assert_allclose(coords, positions[[0, 3]][:, indices] * 10.0)

    built = cgt.peptide_molecule(tmp_path / "AG.pdb", tmp_path / "AG.npz", n_frames=2)
    np.testing.assert_allclose(built.coords, coords)


def test_a_term_outside_the_union_or_without_frames_raises() -> None:
    """Padding to a union that lacks a term, an unknown term name and an empty collation all raise."""
    with pytest.raises(ValueError, match="union"):
        cgt.pad_neighbor_lists({"bonds": {}}, ["bulk_bonds"])
    with pytest.raises(ValueError, match="no protein prior class"):
        cgt.term_order("bonds")
    with pytest.raises(ValueError, match="no frames"):
        cgt.collated_molecules([], ["bulk_bonds"])
