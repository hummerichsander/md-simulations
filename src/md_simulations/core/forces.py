"""Append-only ``.npy`` storage for per-frame forces, as float32.

The header's frame count is rewritten after every append, so a run that dies mid-flush reads back
as the frames it completed."""

from pathlib import Path

import numpy as np

from md_simulations.run_layout import FORCES_FILE  # noqa: F401  (re-exported)

_MAGIC = b"\x93NUMPY\x01\x00"
_PREFIX = "{'descr': '<f4', 'fortran_order': False, 'shape': ("
# Digits reserved for the frame count so it can be patched without moving the data.
_COUNT_WIDTH = 20


def _header(n_frames: int, n_atoms: int) -> tuple[bytes, int]:
    """Build a ``.npy`` v1 header whose frame count is padded to a fixed width."""

    body = f"{_PREFIX}{str(n_frames).ljust(_COUNT_WIDTH)}, {n_atoms}, 3), }}"
    body += " " * (-(len(_MAGIC) + 2 + len(body) + 1) % 64) + "\n"
    header = _MAGIC + len(body).to_bytes(2, "little") + body.encode("latin1")

    return header, len(_MAGIC) + 2 + len(_PREFIX)


def count_frames(path: Path) -> int:
    """Count the frames in a force file without reading them."""

    return int(np.load(path, mmap_mode="r").shape[0])


def read_forces(path: Path) -> np.ndarray:
    """Memory-map a force file as a read-only ``(frames, n_atoms, 3)`` array in kJ mol⁻¹ nm⁻¹."""

    return np.load(path, mmap_mode="r")


class ForceWriter:
    """Append float32 frames to a ``.npy`` file, keeping its header valid throughout."""

    def __init__(self, path: Path, n_atoms: int, *, append: bool = False) -> None:
        self._n_atoms = n_atoms
        self._frame_bytes = n_atoms * 3 * 4
        header, self._count_offset = _header(0, n_atoms)
        if append:
            existing = np.load(path, mmap_mode="r")
            if existing.shape[1:] != (n_atoms, 3):
                raise ValueError(
                    f"{path} holds {existing.shape[1:]} per frame, expected ({n_atoms}, 3)"
                )
            self._n_frames = int(existing.shape[0])
            del existing
            self._out = open(path, "r+b")
        else:
            self._n_frames = 0
            self._out = open(path, "wb")
            self._out.write(header)
        self._data_offset = len(header)
        self._out.seek(self._data_offset + self._n_frames * self._frame_bytes)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    @property
    def n_frames(self) -> int:
        """Frames written so far."""

        return self._n_frames

    def write(self, forces: np.ndarray) -> None:
        """Append one ``(n_atoms, 3)`` frame or a ``(frames, n_atoms, 3)`` block, in kJ mol⁻¹ nm⁻¹."""

        block = np.ascontiguousarray(forces, dtype="<f4").reshape(-1, self._n_atoms, 3)
        self._out.write(block.tobytes())
        self._n_frames += len(block)
        self._patch()

    def truncate(self, n_frames: int) -> None:
        """Cut the file back to its first *n_frames* frames.

        :raises ValueError: If the file holds fewer frames than that."""

        if n_frames > self._n_frames:
            raise ValueError(f"force file holds {self._n_frames} frames, needs {n_frames}")
        self._out.truncate(self._data_offset + n_frames * self._frame_bytes)
        self._n_frames = n_frames
        self._patch()

    def flush(self) -> None:
        """Flush buffered writes to disk."""

        self._out.flush()

    def fileno(self) -> int:
        """Return the underlying file descriptor, so callers can ``fsync`` it."""

        return self._out.fileno()

    def close(self) -> None:
        """Flush and close the file."""

        if not self._out.closed:
            self._out.close()

    def _patch(self) -> None:
        """Rewrite the header's frame count and leave the handle at the end of the data."""

        self._out.seek(self._count_offset)
        self._out.write(str(self._n_frames).ljust(_COUNT_WIDTH).encode("latin1"))
        self._out.seek(self._data_offset + self._n_frames * self._frame_bytes)
        self._out.flush()
