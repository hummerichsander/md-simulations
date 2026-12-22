from pathlib import Path

import numpy as np
import pytest

from md_simulations.prep import martini_cg_map
from md_simulations.prep.martini_cg_map import build_mapping_matrix

ALA_MAP = """\
[ molecule ]
ALA
[ atoms ]
1 N  BB
2 CA BB
3 C  !BB   ; kept in the topology, not in the centre of mass
4 CB SC1
"""


def _pdb(residues: dict[tuple[str, int], list[str]]) -> str:
    """Write PDB ATOM lines for each ``(resname, resid)`` and its atom names, in order."""
    lines = []
    for (resname, resid), names in residues.items():
        for name in names:
            lines.append(
                f"ATOM  {len(lines) + 1:5d} {name:<4s} {resname:3s} A{resid:4d}    "
                "   0.000   0.000   0.000  1.00  0.00\n"
            )
    return "".join(lines)


@pytest.fixture
def vermouth(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Stand in for vermouth's mappings directory with one hand-written alanine map.

    :return: The mappings directory; ``martini3001/`` inside holds ``ala.charmm36.map``."""
    base = tmp_path / "mappings"
    (base / "martini3001").mkdir(parents=True)
    (base / "martini3001" / "ala.charmm36.map").write_text(ALA_MAP)
    monkeypatch.setattr(martini_cg_map, "_vermouth_mappings_base", lambda: base)

    return base


def test_one_residue_gives_the_hand_built_matrix(vermouth: Path, tmp_path: Path) -> None:
    """A null-weight atom stays in the columns but carries no weight; the rest share a bead equally."""
    pdb = tmp_path / "ala.pdb"
    pdb.write_text(_pdb({("ALA", 1): ["N", "CA", "C", "CB"]}))

    M, beads, atoms = build_mapping_matrix(str(pdb))

    assert beads == ["ALA1:BB", "ALA1:SC1"]
    assert atoms == ["ALA1:N", "ALA1:CA", "ALA1:C", "ALA1:CB"]
    np.testing.assert_array_equal(M, [[0.5, 0.5, 0.0, 0.0], [0.0, 0.0, 0.0, 1.0]])


def test_a_row_is_renormalised_when_the_pdb_lacks_an_atom(vermouth: Path, tmp_path: Path) -> None:
    """With no N in the structure the backbone bead rests on CA alone, and its row still sums to one."""
    pdb = tmp_path / "ala.pdb"
    pdb.write_text(_pdb({("ALA", 1): ["CA", "C", "CB"]}))

    M, _, _ = build_mapping_matrix(str(pdb))

    np.testing.assert_array_equal(M, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])


def test_an_extra_mapping_overrides_the_built_in_one(vermouth: Path, tmp_path: Path) -> None:
    """A map file under ``extra_mappings`` wins over the force field's own."""
    (tmp_path / "extra" / "martini3001").mkdir(parents=True)
    (tmp_path / "extra" / "martini3001" / "ala.charmm36.map").write_text(
        "[ atoms ]\n1 N BB\n2 CA BB\n3 C BB\n4 CB BB\n"
    )
    pdb = tmp_path / "ala.pdb"
    pdb.write_text(_pdb({("ALA", 1): ["N", "CA", "C", "CB"]}))

    M, beads, _ = build_mapping_matrix(str(pdb), extra_mappings=str(tmp_path / "extra"))

    assert beads == ["ALA1:BB"]
    np.testing.assert_array_equal(M, [[0.25, 0.25, 0.25, 0.25]])


def test_a_residue_without_a_map_is_skipped_with_a_warning(
    vermouth: Path, tmp_path: Path, capsys
) -> None:
    """Its atoms keep their columns, it adds no bead, and the user is told which residue."""
    pdb = tmp_path / "mix.pdb"
    pdb.write_text(_pdb({("ALA", 1): ["N", "CA", "C", "CB"], ("XYZ", 2): ["A1", "A2"]}))

    M, beads, atoms = build_mapping_matrix(str(pdb))

    assert M.shape == (2, 6) and len(atoms) == 6 and beads == ["ALA1:BB", "ALA1:SC1"]
    assert "XYZ" in capsys.readouterr().out


def test_an_unknown_target_or_a_missing_vermouth_is_refused(
    vermouth: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A target force field with no mappings directory, and no vermouth install, both raise."""
    pdb = tmp_path / "ala.pdb"
    pdb.write_text(_pdb({("ALA", 1): ["N", "CA", "C", "CB"]}))

    with pytest.raises(FileNotFoundError, match="martini9"):
        build_mapping_matrix(str(pdb), to_ff="martini9")

    monkeypatch.undo()
    monkeypatch.setattr(martini_cg_map.importlib.util, "find_spec", lambda name: None)
    with pytest.raises(ModuleNotFoundError, match="martini"):
        build_mapping_matrix(str(pdb))
