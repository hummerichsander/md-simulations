from pathlib import Path

import numpy as np
import pytest

from md_simulations.core.forces import ForceWriter, read_forces
from md_simulations.prep.migrate_forces import (
    convert_run,
    find_runs,
    iter_blocks,
    parse_block,
    verify,
)

N_ATOMS = 2


def _legacy(run: Path, n_frames: int = 5) -> np.ndarray:
    """Write ``forces.txt`` with six significant digits per component.

    :return: The values as the text holds them, ``(n_frames, N_ATOMS, 3)`` in float64."""
    run.mkdir(parents=True, exist_ok=True)
    values = np.random.default_rng(0).normal(0, 100, (n_frames, N_ATOMS, 3))
    lines = [" ".join(f"{v:.6g}" for v in frame.ravel()) for frame in values]
    (run / "forces.txt").write_text("\n".join(lines) + "\n")

    return np.array([[float(f"{v:.6g}") for v in frame.ravel()] for frame in values]).reshape(
        n_frames, N_ATOMS, 3
    )


def test_a_run_becomes_the_float32_array_its_text_held(tmp_path: Path) -> None:
    """The array has the text's values rounded to float32, the text is gone, and the bytes freed are returned."""
    text = _legacy(tmp_path)
    size = (tmp_path / "forces.txt").stat().st_size

    freed = convert_run(tmp_path, chunk=2)

    forces = read_forces(tmp_path / "forces.npy")
    assert forces.dtype == np.float32 and forces.shape == (5, N_ATOMS, 3)
    np.testing.assert_array_equal(forces, text.astype(np.float32))
    assert not (tmp_path / "forces.txt").exists()
    assert freed == size - (tmp_path / "forces.npy").stat().st_size


def test_keep_leaves_the_text_and_a_converted_run_is_skipped(tmp_path: Path) -> None:
    """``keep`` frees nothing, a run with a ``forces.npy`` is left alone, and an empty text is not converted."""
    _legacy(tmp_path / "kept")
    assert convert_run(tmp_path / "kept", keep=True) == 0
    assert (tmp_path / "kept" / "forces.txt").exists() and (
        tmp_path / "kept" / "forces.npy"
    ).exists()
    assert convert_run(tmp_path / "kept") == 0
    assert (tmp_path / "kept" / "forces.txt").exists()

    (tmp_path / "empty").mkdir()
    (tmp_path / "empty" / "forces.txt").write_text("\n")
    assert convert_run(tmp_path / "empty") == 0
    assert not (tmp_path / "empty" / "forces.npy").exists()


def test_blocks_hold_the_chunk_size_and_skip_blank_lines(tmp_path: Path) -> None:
    """Five data lines split into 2, 2, 1, and ragged lines are refused."""
    path = tmp_path / "forces.txt"
    path.write_text("1 2 3\n\n4 5 6\n7 8 9\n\n1 1 1\n2 2 2\n")

    blocks = list(iter_blocks(path, 2))

    assert [len(b) for b in blocks] == [2, 2, 1]
    np.testing.assert_array_equal(parse_block(blocks[0]), [[1, 2, 3], [4, 5, 6]])
    with pytest.raises(ValueError, match="ragged"):
        parse_block(["1 2 3", "1 2"])


def _converted(run: Path, values: np.ndarray, name: str = "forces.npy") -> Path:
    """Write *values* as a force file in *run*."""
    writer = ForceWriter(run / name, N_ATOMS)
    writer.write(values.astype(np.float32))
    writer.close()
    return run / name


def test_verify_rejects_a_short_file(tmp_path: Path) -> None:
    """A converted array with fewer frames than the text, or more, is not accepted."""
    text = _legacy(tmp_path)

    with pytest.raises(ValueError, match="shape"):
        verify(tmp_path / "forces.txt", _converted(tmp_path, text[:3]), chunk=5)
    with pytest.raises(ValueError, match="holds 6 frames, the text has 5"):
        verify(tmp_path / "forces.txt", _converted(tmp_path, np.vstack([text, text[:1]])), chunk=5)


def test_verify_rejects_a_changed_value(tmp_path: Path) -> None:
    """One component off by a float32 step fails, so a silently wrong array cannot replace the text."""
    text = _legacy(tmp_path)
    wrong = text.copy()
    wrong[3, 1, 2] = np.nextafter(np.float32(wrong[3, 1, 2]), np.float32(np.inf))

    with pytest.raises(ValueError, match="values differ"):
        verify(tmp_path / "forces.txt", _converted(tmp_path, wrong), chunk=2)


def test_runs_are_found_largest_text_first(tmp_path: Path) -> None:
    """Only directories still holding ``forces.txt`` are listed, the biggest first."""
    _legacy(tmp_path / "small", 1)
    _legacy(tmp_path / "big", 5)
    (tmp_path / "done").mkdir()

    assert find_runs(tmp_path) == [tmp_path / "big", tmp_path / "small"]
