"""``load_mapping`` and ``build_cg_structure``: an all-atom PDB sliced to one bead per listed atom."""

import sys
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest

from md_simulations.cgschnet.map import build_cg_structure, load_mapping, main

TINY_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  N   GLY A   2       3.332   1.548   0.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       3.999   2.842   0.000  1.00  0.00           C
ATOM      7  C   GLY A   2       5.510   2.720   0.000  1.00  0.00           C
ATOM      8  O   GLY A   2       6.055   1.629   0.000  1.00  0.00           O
TER
END
"""


@pytest.fixture
def tiny_pdb(tmp_path: Path) -> Path:
    """An ALA-GLY dipeptide PDB with four heavy atoms per residue."""
    path = tmp_path / "tiny.pdb"
    path.write_text(TINY_PDB)
    return path


def test_load_mapping_reads_the_beads_table(cg_mapping_file: Path) -> None:
    """The JSON table becomes ``(residue, atom)`` keys with integer embedding types."""
    assert load_mapping(cg_mapping_file) == {("ALA", "CA"): 1, ("GLY", "CA"): 8}


def test_slicing_keeps_one_bead_per_listed_atom_with_its_embedding(
    tiny_pdb: Path, cg_mapping_file: Path
) -> None:
    """The beads are the listed atoms, in file order, at their all-atom positions, each with its embedding type."""
    mapping = load_mapping(cg_mapping_file)
    cg, types = build_cg_structure(tiny_pdb, mapping)
    all_atom = md.load(str(tiny_pdb))

    assert cg.n_atoms == len(types) == 2
    assert types.tolist() == [mapping[("ALA", "CA")], mapping[("GLY", "CA")]]
    assert types.dtype == np.int64
    assert [a.residue.name for a in cg.topology.atoms] == ["ALA", "GLY"]
    np.testing.assert_allclose(cg.xyz[0], all_atom.xyz[0][[1, 5]])


def test_main_writes_the_structure_and_embeddings_the_engine_reads(
    tiny_pdb: Path, cg_mapping_file: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The written PDB has as many beads as the ``.embeddings.npy`` has types."""
    out = tmp_path / "cg"
    monkeypatch.setattr(
        sys, "argv", ["md-sim-cgschnet-map", str(tiny_pdb), str(cg_mapping_file), "-o", str(out)]
    )

    main()

    beads = md.load(str(out.with_suffix(".pdb")))
    types = np.load(out.with_suffix(".embeddings.npy"))
    assert beads.n_atoms == len(types) == 2


def test_a_mapping_that_matches_no_atom_raises(tiny_pdb: Path) -> None:
    """A mapping naming no atom of the structure is an error, not an empty CG structure."""
    with pytest.raises(ValueError, match="No atoms matched"):
        build_cg_structure(tiny_pdb, {("TRP", "CA"): 3})
