import os
from pathlib import Path

import numpy as np
import openmm.app as app
import openmm.unit as unit
import pytest

from md_simulations.config.base import AwsemConfig
from md_simulations.engines.awsem import (
    AwsemEngine,
    _beads,
    _patch_openawsem_imports,
    _working_directory,
)

from .conftest import LOG


def _engine(root: Path | None, **fields) -> AwsemEngine:
    """An AWSEM engine that reads no file of its own."""
    config = AwsemConfig(system="ala3", output_subdir="ala3", input_pdb="a.pdb", **fields)
    return AwsemEngine(config, root, LOG)


@pytest.fixture
def ala3(tmp_path: Path, ala3_pdb: str) -> tuple[app.Topology, np.ndarray]:
    """The ALA tripeptide's topology and its positions in nm, with the terminal ``OXT``."""
    (tmp_path / "ala3.pdb").write_text(ala3_pdb)
    pdb = app.PDBFile(str(tmp_path / "ala3.pdb"))
    return pdb.topology, np.array(pdb.positions.value_in_unit(unit.nanometer))


def test_each_residue_gives_the_beads_prepare_pdb_would(ala3) -> None:
    """Real beads come from the all-atom positions by name, N, H and C are virtual and absent at a chain's ends, and a water is left out."""
    topology, xyz = ala3
    cg, positions, source, sequence = _beads(topology, xyz)

    names = [[a.name for a in r.atoms()] for r in cg.residues()]
    assert sequence == "AAA"
    assert names == [
        ["CA", "C", "O", "CB"],
        ["N", "H", "CA", "C", "O", "CB"],
        ["N", "H", "CA", "O", "CB"],
    ]
    atoms = list(topology.atoms())
    real = source >= 0
    assert all(
        atom.name == atoms[i].name for atom, i in zip(cg.atoms(), source, strict=True) if i >= 0
    )
    assert np.array_equal(positions[real], xyz[source[real]])
    assert not positions[~real].any()
    assert {atom.name for atom, i in zip(cg.atoms(), source, strict=True) if i < 0} == {
        "N",
        "H",
        "C",
    }

    wet = app.Topology()
    chain = wet.addChain("A")
    for residue in topology.residues():
        copy = wet.addResidue(residue.name, chain, residue.id)
        for atom in residue.atoms():
            wet.addAtom(atom.name, atom.element, copy)
    water = wet.addResidue("HOH", wet.addChain("W"))
    for name, symbol in (("O", "O"), ("H1", "H"), ("H2", "H")):
        wet.addAtom(name, app.Element.getBySymbol(symbol), water)
    _, _, wet_source, wet_sequence = _beads(wet, np.concatenate([xyz, np.full((3, 3), 5.0)]))
    assert wet_sequence == "AAA" and np.array_equal(wet_source, source)  # a water is left out

    other = app.Topology()
    chain = other.addChain("A")
    kept = []
    for residue in topology.residues():
        name = {1: "GLY", 2: "PRO"}.get(residue.index, residue.name)
        copy = other.addResidue(name, chain, residue.id)
        for atom in residue.atoms():
            if name == "GLY" and atom.name == "CB":
                continue
            other.addAtom(atom.name, atom.element, copy)
            kept.append(atom.index)
    cg_other, _, _, other_sequence = _beads(other, xyz[kept])
    assert other_sequence == "AGP"
    assert [r.name for r in cg_other.residues()] == ["NGP", "IGL", "IPR"]
    assert [[a.name for a in r.atoms()] for r in cg_other.residues()] == [
        ["CA", "C", "O", "CB"],
        ["N", "H", "CA", "C", "O"],  # glycine has no beta bead
        ["N", "CA", "O", "CB"],  # proline has no amide hydrogen
    ]


def test_a_residue_without_a_bead_type_or_cb_and_a_topology_without_protein_raise(ala3) -> None:
    """The bead mapping refuses an unknown residue name, a non-glycine without CB, and a topology with no CA and O residue."""
    topology, xyz = ala3
    atoms = list(topology.atoms())

    def renamed(name: str) -> app.Topology:
        other = app.Topology()
        chain = other.addChain("A")
        for residue in topology.residues():
            copy = other.addResidue(name if residue.index == 1 else residue.name, chain, residue.id)
            for atom in residue.atoms():
                other.addAtom(atom.name, atom.element, copy)
        return other

    with pytest.raises(ValueError, match="XXX"):
        _beads(renamed("XXX"), xyz)

    no_cb = app.Topology()
    residue = no_cb.addResidue("ALA", no_cb.addChain("A"))
    kept = [a for a in atoms[:5] if a.name != "CB"]
    for atom in kept:
        no_cb.addAtom(atom.name, atom.element, residue)
    with pytest.raises(ValueError, match="no CB"):
        _beads(no_cb, xyz[[a.index for a in kept]])

    with pytest.raises(ValueError, match="no protein residue"):
        _beads(app.Topology(), np.zeros((0, 3)))


def test_the_working_directory_is_restored_after_an_error(tmp_path: Path) -> None:
    """The block runs in the given folder, and the caller's folder comes back whether or not the block fails."""
    before = Path.cwd()
    with _working_directory(str(tmp_path)):
        assert Path.cwd() == tmp_path.resolve()
    assert Path.cwd() == before

    with pytest.raises(RuntimeError), _working_directory(str(tmp_path)):
        raise RuntimeError("inside")
    assert os.getcwd() == str(before)


def test_memory_entries_are_padded_with_defaults_and_a_missing_file_raises(
    tmp_path: Path,
) -> None:
    """A memory PDB without options gets chain A, weight 0.5, start 1 and the full length; a missing file is an error."""
    memory = tmp_path / "mem.pdb"
    memory.write_text("END\n")
    (entry,) = _engine(tmp_path, memory_pdbs=["mem.pdb"])._build_memories(nres=7)
    assert entry == (str(memory), "A", 1, 1, 7, 0.5)

    with pytest.raises(FileNotFoundError, match="gone.pdb"):
        _engine(tmp_path, memory_pdbs=["gone.pdb"])._build_memories(nres=7)


def test_scoring_needs_positions(ala3) -> None:
    """The beads are taken from the all-atom positions, so scoring without them is refused up front."""
    with pytest.raises(ValueError, match="needs positions"):
        _engine(None).scoring_system(ala3[0])


def test_the_import_shim_restores_the_names_openawsem_expects() -> None:
    """``three_to_one`` and ``one_to_three`` behave as in old Biopython after the idempotent patch, so ``import openawsem`` works."""
    pytest.importorskip("Bio", reason="requires the 'awsem' extra")
    import Bio.PDB.Polypeptide as polypeptide

    _patch_openawsem_imports()
    _patch_openawsem_imports()

    assert polypeptide.three_to_one("ALA") == "A" and polypeptide.three_to_one("TRP") == "W"
    assert polypeptide.one_to_three("G") == "GLY"
    for call, code in ((polypeptide.three_to_one, "XXX"), (polypeptide.one_to_three, "X")):
        with pytest.raises(KeyError):
            call(code)
    pytest.importorskip("openawsem", reason="requires the 'awsem' extra")
    import openawsem.functionTerms  # noqa: F401


def test_a_parameters_dir_does_not_leak_into_the_next_config(tmp_path: Path) -> None:
    """A config without ``parameters_dir`` reads openawsem's own tables, whatever an earlier config set."""
    pytest.importorskip("Bio", reason="requires the 'awsem' extra")
    _patch_openawsem_imports()
    pytest.importorskip("openawsem", reason="requires the 'awsem' extra")
    assert _engine(tmp_path, parameters_dir=str(tmp_path))._parameters_path() == str(tmp_path)
    assert _engine(tmp_path)._parameters_path().endswith("openawsem/parameters")
