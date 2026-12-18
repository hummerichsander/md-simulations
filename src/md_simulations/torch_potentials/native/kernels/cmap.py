"""CMAP torsions: OpenMM's bicubic patches over a periodic energy grid.

OpenMM fits a periodic cubic spline along each axis of the grid, takes the derivatives
``d/dφ``, ``d/dψ`` and ``d²/dφdψ`` at the nodes and builds one bicubic patch per grid cell from
them. ``from_force`` reproduces that in float64: every map becomes ``(size², 16)`` patch
coefficients ``c[i * 4 + j]`` of ``a^i b^j``, with ``a`` and ``b`` the fractional position of the
two torsion angles in their cell. The tables are per-force constants, so they live in ``meta``
(and so in the collation key) and each term only carries the offset of its map in them."""

from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.geometry import dihedral
from md_simulations.torch_potentials.native.spec import TermSpec, UnsupportedForceError, term_key

FORCE_CLASSES: tuple[str, ...] = ("CMAPTorsionForce",)
KERNEL = "cmap"

# Cubic Hermite basis: polynomial coefficients from (f(0), f'(0), f(1), f'(1)).
_HERMITE = np.array(
    [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [-3.0, -2.0, 3.0, -1.0], [2.0, 1.0, -2.0, 1.0]]
)


def _value(quantity: Any) -> Any:
    """Strip the unit of an OpenMM ``Quantity`` (already kJ/mol) by duck typing."""
    return quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity


def _node_derivative(size: int) -> np.ndarray:
    """``(size, size)`` matrix giving the periodic cubic spline's first derivative at each node.

    Per grid cell (unit node spacing), so no angle scaling is needed. The spline's second
    derivatives ``m`` solve ``m[k-1] + 4 m[k] + m[k+1] = 6 (y[k+1] - 2 y[k] + y[k-1])``."""
    eye = np.eye(size)
    nxt, prev = np.roll(eye, 1, axis=1), np.roll(eye, -1, axis=1)  # y[k+1], y[k-1]
    second = np.linalg.solve(prev + 4.0 * eye + nxt, 6.0 * (nxt - 2.0 * eye + prev))
    return (nxt - eye) - (2.0 * second + np.roll(second, -1, axis=0)) / 6.0


def patch_coefficients(grid: np.ndarray) -> np.ndarray:
    """Bicubic patch coefficients ``(size², 16)`` of a periodic ``(size, size)`` grid ``E[φ, ψ]``.

    Cell ``s * size + t`` spans node ``s`` to ``s + 1`` of the first angle and ``t`` to ``t + 1``
    of the second; ``out[cell, i * 4 + j]`` multiplies ``a^i b^j``."""
    size = grid.shape[0]
    d = _node_derivative(size)
    d1, d2 = d @ grid, grid @ d.T
    d12 = d @ d2

    def corners(table: np.ndarray, ds: int, dt: int) -> np.ndarray:
        """``table`` at nodes ``(s + ds, t + dt)`` for every cell, ``(size, size)``."""
        return np.roll(table, (-ds, -dt), axis=(0, 1))

    # G[row, col]: rows (a = 0 value, a = 0 slope, a = 1 value, a = 1 slope), columns likewise in b.
    g = np.empty((size, size, 4, 4))
    for r, (ds, in_s) in enumerate([(0, False), (0, True), (1, False), (1, True)]):
        for c, (dt, in_t) in enumerate([(0, False), (0, True), (1, False), (1, True)]):
            table = (d12 if in_t else d1) if in_s else (d2 if in_t else grid)
            g[:, :, r, c] = corners(table, ds, dt)
    coeff = _HERMITE @ g @ _HERMITE.T  # (size, size, 4, 4), [i, j] ~ a^i b^j
    return coeff.reshape(size * size, 16)


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile a ``CMAPTorsionForce`` (no term if it has no torsion)."""
    n = force.getNumTorsions()
    if n == 0:
        return []
    tables, offsets, sizes, start = [], [], [], 0
    for m in range(force.getNumMaps()):
        size, energy = force.getMapParameters(m)
        if size < 3:
            raise UnsupportedForceError(f"CMAPTorsionForce map of size {size} (need at least 3)")
        # energy[i + size * j] is E[φ_i, ψ_j] at φ_i = 2π i / size (first angle fastest).
        grid = np.array([float(_value(e)) for e in energy]).reshape(size, size).T
        tables.append(patch_coefficients(grid))
        offsets.append(start)
        sizes.append(size)
        start += size * size
    rows = [force.getTorsionParameters(i) for i in range(n)]
    maps = np.array([r[0] for r in rows], dtype=np.int64)
    meta = {"coeff": np.concatenate(tables)}
    return [
        TermSpec(
            kernel=KERNEL,
            key=term_key(KERNEL, meta),
            indices={"atoms": torch.as_tensor(np.array([r[1:] for r in rows], dtype=np.int64).T)},
            params={
                "size": torch.as_tensor(np.array(sizes, dtype=np.int64)[maps]),
                "offset": torch.as_tensor(np.array(offsets, dtype=np.int64)[maps]),
            },
            meta=meta,
        )
    ]


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's CMAP torsions, ``(B,)`` in kJ/mol."""
    atoms, size, offset = term.indices["atoms"], term.params["size"], term.params["offset"]
    key = f"coeff/{pos.dtype}/{pos.device}"  # one host-to-device copy per dtype and device, not per call
    if key not in term.cache:
        term.cache[key] = torch.as_tensor(term.meta["coeff"], dtype=pos.dtype, device=pos.device)
    coeff = term.cache[key]
    # Position in cells from the grid's origin at angle 0; a negative angle wraps to the last cells.
    frac, cell = [], []
    for angles in (dihedral(pos, atoms[:4]), dihedral(pos, atoms[4:])):
        x = angles * (size / (2.0 * torch.pi))
        base = torch.floor(x)
        frac.append(x - base)
        cell.append(base.long() % size)
    patch = coeff[offset + cell[0] * size + cell[1]].reshape(-1, 4, 4)
    a, b = frac
    row = patch[..., 3]  # Horner in b for each power of a, then in a
    for j in (2, 1, 0):
        row = row * b[:, None] + patch[..., j]
    e = row[:, 3]
    for i in (2, 1, 0):
        e = e * a + row[:, i]
    return pos.new_zeros(batch.size).index_add(0, term.term_batch, e)
