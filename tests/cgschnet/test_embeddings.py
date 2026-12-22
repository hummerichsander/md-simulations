"""Recovering bead embeddings from a released configuration, and the mapping table they imply."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from md_simulations.cgschnet.embeddings import extract_atom_types, main, residue_type_table
from md_simulations.cgschnet.map import load_mapping


class _AtomicData:
    """Stand-in for an mlcg ``AtomicData`` exposing ``atom_types``."""

    def __init__(self, atom_types) -> None:
        self.atom_types = atom_types


@pytest.mark.parametrize(
    "obj",
    [
        [1, 2, 3],
        np.array([[1], [2], [3]]),
        torch.tensor([1, 2, 3]),
        {"embeddings": np.array([1, 2, 3])},
        [_AtomicData([1, 2, 3])],
        _AtomicData(np.array([1, 2, 3])),
    ],
    ids=["list", "column", "tensor", "dict", "list-of-data", "data"],
)
def test_atom_types_are_recovered_from_every_released_shape(obj) -> None:
    """Whatever container a release uses, the types come out as a 1-D int64 array."""
    out = extract_atom_types(obj)
    assert out.tolist() == [1, 2, 3]
    assert out.dtype == np.int64


def test_residue_type_table_flags_beads_with_two_types() -> None:
    """The table maps each residue to its first-seen type and reports those seen with several, such as terminal beads."""
    table, conflicts = residue_type_table(["ALA", "GLY", "ALA", "GLY"], np.array([1, 8, 1, 9]))
    assert table == {"ALA": 1, "GLY": 8}
    assert conflicts == {"GLY": [8, 9]}


def test_main_writes_embeddings_and_a_mapping_the_map_module_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A saved configuration becomes an ``.npy`` of bead types and a mapping JSON that ``load_mapping`` accepts."""
    torch.save(_AtomicData(torch.tensor([1, 8])), tmp_path / "configs.pt")
    (tmp_path / "ca.pdb").write_text(
        "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00  0.00           C\n"
        "ATOM      2  CA  GLY A   2       3.800   0.000   0.000  1.00  0.00           C\n"
        "END\n"
    )
    argv = [
        "md-sim-cgschnet-embeddings",
        str(tmp_path / "configs.pt"),
        "-o", str(tmp_path / "types.npy"),
        "--pdb", str(tmp_path / "ca.pdb"),
        "--mapping-out", str(tmp_path / "mapping.json"),
    ]  # fmt: skip
    monkeypatch.setattr(sys, "argv", argv)

    main()

    assert np.load(tmp_path / "types.npy").tolist() == [1, 8]
    assert load_mapping(tmp_path / "mapping.json") == {("ALA", "CA"): 1, ("GLY", "CA"): 8}
    assert json.loads((tmp_path / "mapping.json").read_text())["beads"][0] == ["ALA", "CA", 1]


def test_unrecognised_configurations_are_rejected() -> None:
    """A dict without a known key, data that is not 1-D and an empty container each raise."""
    with pytest.raises(KeyError):
        extract_atom_types({"coords": [1, 2, 3]})
    with pytest.raises(ValueError, match="1-D"):
        extract_atom_types(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="Empty"):
        extract_atom_types([])


def test_residue_type_table_rejects_a_length_mismatch() -> None:
    """Residue names and types of different length cannot be paired."""
    with pytest.raises(ValueError, match="Bead count mismatch"):
        residue_type_table(["ALA"], np.array([1, 2]))
