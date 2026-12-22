from pathlib import Path

from md_simulations.prep.itp_bonds_to_pdb import (
    build_conect_records,
    parse_itp_bonds,
    parse_pdb,
    write_pdb_with_conect,
)

ITP = """\
[ moleculetype ]
W 1
#ifdef FLEXIBLE
[ bonds ]
1 2 1 0.1 5000 ; O-H1
#endif
[ constraints ]
1 3 1 0.1       ; O-H2
2 1 1 0.1       ; the first bond again, reversed
[ angles ]
2 1 3 1 109.5 400
"""


def _pdb(serials: list[int]) -> str:
    """Write PDB ATOM lines with the given serial numbers, a stale CONECT and an END."""
    atoms = [
        f"ATOM  {s:5d}  X   RES A   1       0.000   0.000   0.000  1.00  0.00\n" for s in serials
    ]
    return "".join(atoms) + "CONECT    1    2\nEND\n"


def test_bonds_and_constraints_are_read_once_each(tmp_path: Path) -> None:
    """Both sections count, guards and comments are ignored, and a reversed pair is a duplicate."""
    itp = tmp_path / "w.itp"
    itp.write_text(ITP)

    assert parse_itp_bonds(str(itp)) == [(1, 2), (1, 3)]


def test_atom_serials_come_back_in_file_order(tmp_path: Path) -> None:
    """The lines are returned verbatim and the serials are the ATOM and HETATM ones, in order."""
    pdb = tmp_path / "a.pdb"
    pdb.write_text(_pdb([10, 11, 12]).replace("ATOM  ", "HETATM", 1))

    lines, serials = parse_pdb(str(pdb))

    assert serials == [10, 11, 12]
    assert "".join(lines) == pdb.read_text()


def test_the_bond_pattern_is_replicated_per_molecule() -> None:
    """Two three-atom molecules with serials 10..15 get their own bonds, wrapped at four partners."""
    records = build_conect_records([(1, 2), (1, 3)], [10, 11, 12, 13, 14, 15])

    assert records == [
        "CONECT   10   11   12\n",
        "CONECT   11   10\n",
        "CONECT   12   10\n",
        "CONECT   13   14   15\n",
        "CONECT   14   13\n",
        "CONECT   15   13\n",
    ]
    hub = build_conect_records([(1, k) for k in range(2, 7)], list(range(1, 7)))
    assert hub[0] == "CONECT    1    2    3    4    5\n" and hub[1] == "CONECT    1    6\n"


def test_trailing_atoms_get_no_bonds_and_a_warning(capsys) -> None:
    """Atoms past the last complete molecule are left unbonded, and the user is told."""
    records = build_conect_records([(1, 2), (1, 3)], [1, 2, 3, 4, 5])

    assert [r.split()[1] for r in records] == ["1", "2", "3"]
    assert "2 trailing atom(s) will have no bonds" in capsys.readouterr().out
    assert build_conect_records([], [1, 2, 3]) == []


def test_the_output_has_fresh_conect_records_and_one_end(tmp_path: Path) -> None:
    """Stale CONECT and END lines are dropped, the new records follow the atoms, END closes."""
    out = tmp_path / "out.pdb"

    write_pdb_with_conect(_pdb([1, 2]).splitlines(keepends=True), ["CONECT    1    2\n"], str(out))

    lines = out.read_text().splitlines()
    assert [line[:6] for line in lines] == ["ATOM  ", "ATOM  ", "CONECT", "END"]
