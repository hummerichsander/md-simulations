from pathlib import Path

import mdtraj as md
import numpy as np
import pytest

from md_simulations.prep.extract_frames import extract_frames, main

N_FRAMES = 5


@pytest.fixture
def written(tmp_path: Path) -> tuple[Path, Path, np.ndarray]:
    """Write a five-frame, three-atom trajectory in which frame ``i`` sits at ``x = i / 10`` nm.

    :return: The trajectory path, the topology path, and the coordinates."""
    top = md.Topology()
    residue = top.add_residue("ALA", top.add_chain())
    for name in ("N", "CA", "C"):
        top.add_atom(name, md.element.get_by_symbol(name[0]), residue)
    xyz = np.zeros((N_FRAMES, 3, 3), dtype=np.float32)
    xyz[:, :, 0] = np.arange(N_FRAMES)[:, None] / 10 + np.arange(3) / 100
    md.Trajectory(xyz, top).save(str(tmp_path / "traj.trr"))
    md.Trajectory(xyz[:1], top).save_pdb(str(tmp_path / "top.pdb"))

    return tmp_path / "traj.trr", tmp_path / "top.pdb", xyz


def test_each_frame_gets_a_numbered_pdb_with_its_provenance(written, tmp_path: Path) -> None:
    """Paths come back in request order, in a created directory, each carrying REMARK lines."""
    traj, top, _ = written

    paths = extract_frames(traj, top, [4, 0], tmp_path / "frames" / "rep")

    assert paths == [tmp_path / "frames" / "rep0.pdb", tmp_path / "frames" / "rep1.pdb"]
    head = paths[0].read_text().splitlines()[:3]
    assert head == [
        "REMARK   1 FRAME 4 OF traj.trr",
        "REMARK   1 TOPOLOGY top.pdb",
        "REMARK   1 WRITTEN BY md-sim-extract-frames",
    ]


def test_a_written_pdb_holds_the_requested_frame(written, tmp_path: Path) -> None:
    """The i-th file holds the i-th requested frame, a negative index counting from the end."""
    traj, top, xyz = written
    frames = [3, 1, -1]

    paths = extract_frames(traj, top, frames, tmp_path / "rep")

    for path, frame in zip(paths, frames, strict=True):
        # a PDB keeps 0.001 A, i.e. 1e-4 nm
        np.testing.assert_allclose(md.load(str(path)).xyz[0], xyz[frame], atol=2e-4)


def test_a_frame_past_the_end_is_refused_and_writes_nothing(written, tmp_path: Path) -> None:
    """Requested frames outside the trajectory raise before any file is written."""
    traj, top, _ = written

    with pytest.raises(ValueError, match=r"\[7, -9\] are out of range"):
        extract_frames(traj, top, [0, 7, -9], tmp_path / "bad" / "rep")
    assert not (tmp_path / "bad").exists()


def test_the_command_prints_one_path_per_frame(
    written, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """``md-sim-extract-frames`` writes the files and lists them."""
    traj, top, _ = written
    monkeypatch.setattr(
        "sys.argv",
        [
            "md-sim-extract-frames", "--trajectory", str(traj), "--topology", str(top),
            "--frames", "0", "2", "-o", str(tmp_path / "rep"),
        ],
    )  # fmt: skip

    main()

    assert capsys.readouterr().out.split() == [
        str(tmp_path / "rep0.pdb"),
        str(tmp_path / "rep1.pdb"),
    ]
