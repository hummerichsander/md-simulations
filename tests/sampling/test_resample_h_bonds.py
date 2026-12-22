from pathlib import Path

import mdtraj as md
import numpy as np
import pytest

from md_simulations.sampling.resample_h_bonds import (
    main,
    resample_bond_lengths,
    resample_trajectory,
)

R0 = np.array([0.109, 0.101])
SIGMA = np.array([0.003, 0.003])


def _two_bond_system(n_frames: int = 16, seed: int = 0):
    """Build a synthetic frame stack with two bonds sharing an anchor, plus a spectator atom.

    Atom 0 is the anchor, 1 and 2 the moving ends along orthogonal axes, 3 a spectator that no
    bond names.

    :return: Positions of shape (n_frames, 4, 3) and the bond index arrays."""
    rng = np.random.default_rng(seed)
    base = np.array([[0.0, 0.0, 0.0], [0.11, 0.0, 0.0], [0.0, 0.1, 0.0], [0.5, 0.5, 0.5]])
    positions = np.broadcast_to(base, (n_frames, 4, 3)).copy()
    # rigid-body jitter, so the bond directions differ between frames
    positions += rng.normal(0.0, 0.01, size=(n_frames, 1, 3))

    return positions, np.array([1, 2]), np.array([0, 0])


def _lengths(x: np.ndarray, movers: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    """Return the bond lengths of every frame, ``(F, n_bonds)``."""
    return np.linalg.norm(x[:, movers] - x[:, anchors], axis=-1)


def test_only_the_free_ends_move_and_the_input_is_kept() -> None:
    """Anchors and spectators come back bit-identical, the movers change, the input is untouched."""
    positions, movers, anchors = _two_bond_system()
    before = positions.copy()

    out = resample_bond_lengths(positions, movers, anchors, R0, SIGMA, np.random.default_rng(3))

    assert out.shape == positions.shape and out.dtype == positions.dtype
    assert np.array_equal(out[:, [0, 3]], positions[:, [0, 3]])
    assert not np.allclose(out[:, movers], positions[:, movers])
    assert np.array_equal(positions, before)


def test_the_seed_decides_the_draw() -> None:
    """The output is reproducible under a seed and differs under another."""
    positions, movers, anchors = _two_bond_system()
    args = (positions, movers, anchors, R0, SIGMA)

    a = resample_bond_lengths(*args, np.random.default_rng(7))
    b = resample_bond_lengths(*args, np.random.default_rng(7))
    c = resample_bond_lengths(*args, np.random.default_rng(8))

    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_a_length_is_r0_plus_sigma_times_a_standard_normal_along_the_same_axis() -> None:
    """Zero width puts every bond at r0, the offset is sigma times the generator's normal draw, and the direction is kept."""
    positions, movers, anchors = _two_bond_system()

    def draw(sigma: np.ndarray) -> np.ndarray:
        return resample_bond_lengths(
            positions, movers, anchors, R0, sigma, np.random.default_rng(2)
        )

    sharp, out = draw(0 * SIGMA), draw(SIGMA)
    axis = positions[:, movers] - positions[:, anchors]
    axis /= np.linalg.norm(axis, axis=-1, keepdims=True)
    kept = (out[:, movers] - out[:, anchors]) / _lengths(out, movers, anchors)[..., None]
    z = np.random.default_rng(2).standard_normal((len(positions), len(movers)))

    assert np.allclose(_lengths(sharp, movers, anchors), R0, atol=1e-12)
    assert np.allclose(_lengths(out, movers, anchors), R0 + SIGMA * z, atol=1e-12)
    assert np.allclose(kept, axis, atol=1e-12)


@pytest.mark.parametrize("ext", ["dcd", "trr"])
def test_chunking_does_not_change_the_output(tmp_path: Path, ext: str) -> None:
    """A chunked pass writes what a single in-memory pass over the selection would."""
    positions, movers, anchors = _two_bond_system(n_frames=50)
    top = md.Topology()
    residue = top.add_residue("X", top.add_chain())
    for name in ("C", "H1", "H2", "O"):
        top.add_atom(name, md.element.get_by_symbol(name[0]), residue)
    md.Trajectory(positions.astype(np.float32), top).save(str(tmp_path / "in.dcd"))
    md.Trajectory(positions[:1].astype(np.float32), top).save(str(tmp_path / "top.pdb"))

    n, _, after = resample_trajectory(
        str(tmp_path / "in.dcd"), str(tmp_path / "top.pdb"), tmp_path / f"out.{ext}",
        movers, anchors, R0, SIGMA, np.random.default_rng(5),
        start=3, stop=41, stride=2, chunk=4,
    )  # fmt: skip

    selected = md.load(str(tmp_path / "in.dcd"), top=str(tmp_path / "top.pdb")).xyz[3:41:2]
    expected = resample_bond_lengths(
        selected.astype(np.float64), movers, anchors, R0, SIGMA, np.random.default_rng(5)
    )
    written = md.load(str(tmp_path / f"out.{ext}"), top=str(tmp_path / "top.pdb")).xyz
    assert n == len(selected) == len(written)
    assert np.allclose(written, expected, atol=1e-6)
    assert np.allclose(after, (_lengths(expected, movers, anchors) - R0).std(axis=0), rtol=1e-6)


def test_a_foreign_topology_and_an_empty_selection_are_refused(tmp_path: Path) -> None:
    """Bond indices past the topology, or a window with no frames, raise."""
    positions, movers, anchors = _two_bond_system(n_frames=4)
    top = md.Topology()
    residue = top.add_residue("X", top.add_chain())
    for name in ("C", "H1", "H2", "O"):
        top.add_atom(name, md.element.get_by_symbol(name[0]), residue)
    md.Trajectory(positions.astype(np.float32), top).save(str(tmp_path / "in.dcd"))
    md.Trajectory(positions[:1].astype(np.float32), top).save(str(tmp_path / "top.pdb"))
    args = (str(tmp_path / "in.dcd"), str(tmp_path / "top.pdb"), tmp_path / "out.dcd")

    with pytest.raises(ValueError, match="not the same system"):
        resample_trajectory(*args, movers + 10, anchors, R0, SIGMA, np.random.default_rng(0))
    with pytest.raises(ValueError, match="no frames selected"):
        resample_trajectory(
            *args, movers, anchors, R0, SIGMA, np.random.default_rng(0), start=2, stop=2
        )


def test_a_missing_input_is_a_usage_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A path that does not exist is named in the usage error, not left to mdtraj."""
    monkeypatch.setattr(
        "sys.argv",
        [
            "md-sim-resample-hbonds", str(tmp_path / "gone.yaml"),
            "--trajectory", str(tmp_path / "gone.dcd"), "--topology", str(tmp_path / "gone.pdb"),
            "-o", str(tmp_path / "out.dcd"),
        ],
    )  # fmt: skip

    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 2
