from pathlib import Path

import md_simulations.forcefields as forcefields
from md_simulations.forcefields import resolve_forcefield_files


def test_a_bundled_name_becomes_the_absolute_path() -> None:
    """A force-field file shipped in ``forcefields/`` resolves to its path, and the order is kept."""
    bundled = Path(forcefields.__file__).parent / "charmm36_hexadecane.xml"
    assert bundled.is_file()
    assert resolve_forcefield_files(["amber14-all.xml", "charmm36_hexadecane.xml"]) == [
        "amber14-all.xml",
        str(bundled),
    ]


def test_openmm_names_and_paths_pass_through_unchanged(tmp_path: Path) -> None:
    """An OpenMM built-in, an unknown name and an existing path of the caller come back as given; nothing raises."""
    own = tmp_path / "mine.xml"
    own.write_text("<ForceField/>")
    names = ["amber14/protein.ff14SB.xml", "not_a_file.xml", str(own)]
    assert resolve_forcefield_files(names) == names
    assert resolve_forcefield_files([]) == []
