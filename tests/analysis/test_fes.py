import numpy as np

from md_simulations.analysis.fes import (
    drop_spurious_box,
    free_energy_1d,
    free_energy_2d,
    load_segments,
    load_trajectory,
    make_ca_whole,
)


def _chain(n_res: int, n_frames: int = 1) -> np.ndarray:
    """A Cα chain along x with exact 0.38 nm spacing, shape ``(n_frames, n_res, 3)``."""
    xyz = np.zeros((n_frames, n_res, 3))
    xyz[..., 0] = 0.38 * np.arange(n_res)
    return xyz


def test_free_energy_1d_matches_a_hand_computed_histogram():
    """Counts 2, 4, 1, 1 give F = ln(4 / count), with the fullest bin at zero."""
    x = np.array([0.5] * 2 + [1.5] * 4 + [2.5] + [3.5])
    centres, F = free_energy_1d(x, bins=4, sigma=0.0, f_max=np.inf, x_range=(0.0, 4.0))
    assert np.allclose(centres, [0.5, 1.5, 2.5, 3.5])
    assert np.allclose(F, np.log(4.0 / np.array([2.0, 4.0, 1.0, 1.0])))


def test_f_max_blanks_the_high_bins_unless_infinite():
    """A finite ceiling sets the bins above it to NaN and ``np.inf`` keeps the whole surface."""
    x = np.array([0.5] * 2 + [1.5] * 4 + [2.5] + [3.5])
    _, capped = free_energy_1d(x, bins=4, sigma=0.0, f_max=1.0, x_range=(0.0, 4.0))
    _, full = free_energy_1d(x, bins=4, sigma=0.0, f_max=np.inf, x_range=(0.0, 4.0))
    assert np.isnan(capped).tolist() == [False, False, True, True]
    assert not np.isnan(full).any()


def test_empty_bins_are_inf():
    """An empty bin is infinitely high, and building it raises no floating-point warning."""
    x = np.array([0.5] * 4 + [2.5] * 2)
    with np.errstate(all="raise"):
        _, F = free_energy_1d(x, bins=4, sigma=0.0, f_max=np.inf, x_range=(0.0, 4.0))
    assert np.allclose(F, [0.0, np.inf, np.log(2.0), np.inf])


def test_free_energy_2d_matches_a_hand_computed_histogram():
    """Counts [[2, 0], [1, 1]] give F = [[0, inf], [ln 2, ln 2]]."""
    x = np.array([0.5, 0.5, 1.5, 1.5])
    y = np.array([0.5, 0.5, 0.5, 1.5])
    xc, yc, F = free_energy_2d(
        x, y, bins=2, sigma=0.0, f_max=np.inf, x_range=(0.0, 2.0), y_range=(0.0, 2.0)
    )
    assert np.allclose(xc, [0.5, 1.5]) and np.allclose(yc, [0.5, 1.5])
    assert np.allclose(F, [[0.0, np.inf], [np.log(2.0), np.log(2.0)]])


def test_drop_spurious_box_keeps_only_a_cell_that_holds_the_molecule(ca_trajectory):
    """A cell smaller than the molecule is a placeholder and goes; a larger one stays."""
    xyz = _chain(6)
    assert drop_spurious_box(ca_trajectory(xyz, box=1.0)).unitcell_lengths is None
    assert drop_spurious_box(ca_trajectory(xyz, box=3.0)).unitcell_lengths is not None
    assert drop_spurious_box(ca_trajectory(xyz)).unitcell_lengths is None


def test_make_ca_whole_on_a_split_molecule(ca_trajectory):
    """A chain wrapped across the box is made whole; the raw distances at the seam are wrong."""
    import mdtraj as md

    xyz = _chain(6, n_frames=2) - 0.8
    xyz[1] %= 3.0
    traj = ca_trajectory(xyz, box=3.0)
    bonds = np.array([[i, i + 1] for i in range(5)])
    assert md.compute_distances(traj, bonds, periodic=False)[1].max() > 2.0

    whole = make_ca_whole(traj)
    assert np.allclose(md.compute_distances(whole, bonds, periodic=False), 0.38, atol=1e-5)


def test_load_segments_keeps_files_apart_and_load_trajectory_joins_them(tmp_path, ca_trajectory):
    """One trajectory per file from ``load_segments``; ``load_trajectory`` concatenates them."""
    first, second = ca_trajectory(_chain(4, n_frames=3)), ca_trajectory(_chain(4, n_frames=2))
    first[0].save_pdb(tmp_path / "top.pdb")
    first.save_dcd(tmp_path / "a.dcd")
    second.save_dcd(tmp_path / "b.dcd")
    files = [tmp_path / "a.dcd", tmp_path / "b.dcd"]

    segments = load_segments(tmp_path / "top.pdb", files)
    assert [s.n_frames for s in segments] == [3, 2]
    assert load_trajectory(tmp_path / "top.pdb", files).n_frames == 5
    assert load_trajectory(tmp_path / "top.pdb", files, stride=2).n_frames == 3
