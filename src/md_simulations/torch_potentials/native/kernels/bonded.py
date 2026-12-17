"""Harmonic bonds and angles, periodic and Ryckaert-Bellemans torsions.

One kernel for four OpenMM classes: ``from_force`` gives each a ``TermSpec`` whose ``meta["form"]``
(and so its collation key) names the energy ``energy`` evaluates. Angles come from ``atan2`` of
cross and dot products, never ``acos``, so their gradient is finite up to the linear geometry."""

from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.spec import TermSpec, term_key

FORCE_CLASSES: tuple[str, ...] = (
    "HarmonicBondForce",
    "HarmonicAngleForce",
    "PeriodicTorsionForce",
    "RBTorsionForce",
)
KERNEL = "bonded"
_N_RB = 6  # C0..C5


def _value(quantity: Any) -> Any:
    """Strip the unit of an OpenMM ``Quantity`` (already nm, kJ/mol or radian) by duck typing."""
    return quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity


def _term(form: str, indices: np.ndarray, params: dict[str, np.ndarray]) -> TermSpec:
    """Wrap the arrays of one force as a ``TermSpec`` of ``form``; ``indices`` is ``(M, k)``."""
    meta = {"form": form}
    return TermSpec(
        kernel=KERNEL,
        key=term_key(KERNEL, meta),
        indices={"atoms": torch.as_tensor(indices.T.copy(), dtype=torch.long)},
        params={
            name: torch.as_tensor(
                values, dtype=torch.long if name == "periodicity" else torch.float64
            )
            for name, values in params.items()
        },
        meta=meta,
    )


def _rows(force: Any, getter: str, count: int, n_index: int) -> tuple[np.ndarray, np.ndarray]:
    """Read ``count`` parameter rows: ``(count, n_index)`` ints and ``(count, rest)`` floats."""
    rows = [getattr(force, getter)(i) for i in range(count)]
    indices = np.array([r[:n_index] for r in rows], dtype=np.int64).reshape(count, n_index)
    values = np.array([[float(_value(v)) for v in r[n_index:]] for r in rows], dtype=np.float64)
    return indices, values


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile one bond, angle, periodic-torsion or RB-torsion force (no term if it has none)."""
    name = type(force).__name__
    if name == "HarmonicBondForce":
        n = force.getNumBonds()
        if n == 0:
            return []
        atoms, v = _rows(force, "getBondParameters", n, 2)
        return [_term("bond", atoms, {"r0": v[:, 0], "k": v[:, 1]})]
    if name == "HarmonicAngleForce":
        n = force.getNumAngles()
        if n == 0:
            return []
        atoms, v = _rows(force, "getAngleParameters", n, 3)
        return [_term("angle", atoms, {"theta0": v[:, 0], "k": v[:, 1]})]
    n = force.getNumTorsions()
    if n == 0:
        return []
    atoms, v = _rows(force, "getTorsionParameters", n, 4)
    if name == "PeriodicTorsionForce":
        periodicity = v[:, 0].astype(np.int64)  # a small integer, exact in float64
        return [
            _term("periodic", atoms, {"periodicity": periodicity, "phase": v[:, 1], "k": v[:, 2]})
        ]
    return [_term("rb", atoms, {"c": v[:, :_N_RB]})]


def _norm(v: Tensor) -> Tensor:
    """Euclidean norm over the last dim, with a zero (not NaN) gradient where the vector is zero."""
    sq = (v * v).sum(-1)
    positive = sq > 0
    return torch.where(positive, torch.sqrt(torch.where(positive, sq, torch.ones_like(sq))), sq)


def _angle(a: Tensor, b: Tensor) -> Tensor:
    """Angle in ``[0, π]`` between rows of ``a`` and ``b``, by ``atan2(|a×b|, a·b)``."""
    return torch.atan2(_norm(torch.cross(a, b, dim=-1)), (a * b).sum(-1))


def dihedral_points(p0: Tensor, p1: Tensor, p2: Tensor, p3: Tensor) -> Tensor:
    """Signed dihedral in ``(-π, π]`` of the points ``p0..p3`` (rows of ``(..., 3)``), OpenMM's sign convention."""
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = torch.cross(b1, b2, dim=-1), torch.cross(b2, b3, dim=-1)
    y = _norm(b2) * (b1 * n2).sum(-1)
    return torch.atan2(y, (n1 * n2).sum(-1))


def dihedral(pos: Tensor, atoms: Tensor) -> Tensor:
    """Signed dihedral in ``(-π, π]`` of each ``(4, M)`` atom quadruple, OpenMM's sign convention."""
    return dihedral_points(*(pos[atoms[k]] for k in range(4)))


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's bonds, angles or torsions, ``(B,)`` in kJ/mol."""
    form, atoms, p = term.meta["form"], term.indices["atoms"], term.params
    if form == "bond":
        r = _norm(pos[atoms[0]] - pos[atoms[1]])
        e = 0.5 * p["k"] * (r - p["r0"]) ** 2
    elif form == "angle":
        theta = _angle(pos[atoms[0]] - pos[atoms[1]], pos[atoms[2]] - pos[atoms[1]])
        e = 0.5 * p["k"] * (theta - p["theta0"]) ** 2
    elif form == "periodic":
        phi = dihedral(pos, atoms)
        e = p["k"] * (1.0 + torch.cos(p["periodicity"] * phi - p["phase"]))
    else:  # "rb": Σ C_n cos^n(ψ) with ψ = φ - π, so cos ψ = -cos φ
        cos_psi = -torch.cos(dihedral(pos, atoms))
        c = p["c"]
        e = c[:, _N_RB - 1]
        for n in range(_N_RB - 2, -1, -1):  # Horner
            e = e * cos_psi + c[:, n]
    return pos.new_zeros(batch.size).index_add(0, term.term_batch, e)
