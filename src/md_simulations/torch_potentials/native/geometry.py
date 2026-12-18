"""Distances, angles and signed dihedrals of points, shared by the kernels and the expression compiler.

Angles come from ``atan2`` of cross and dot products, never ``acos``, so their gradient is finite
up to the linear geometry; ``norm`` has a zero (not NaN) gradient at the zero vector."""

import torch
from torch import Tensor


def take(x: Tensor, index: Tensor) -> Tensor:
    """Rows of ``x`` along dim 0 at the long ``index`` of any shape, ``(*index.shape, *x.shape[1:])``.

    The backward of ``index_select`` is ``index_add``, which needs no sort; ``x[index]``'s is
    ``index_put`` with accumulate, which sorts its indices on CUDA. Every differentiable gather in
    ``native/`` goes through here."""
    return x.index_select(0, index.reshape(-1)).reshape(*index.shape, *x.shape[1:])


def norm(v: Tensor) -> Tensor:
    """Euclidean norm over the last dim, with a zero (not NaN) gradient where the vector is zero."""
    sq = (v * v).sum(-1)
    positive = sq > 0
    return torch.where(positive, torch.sqrt(torch.where(positive, sq, torch.ones_like(sq))), sq)


def angle(a: Tensor, b: Tensor) -> Tensor:
    """Angle in ``[0, π]`` between rows of ``a`` and ``b``, by ``atan2(|a×b|, a·b)``."""
    return torch.atan2(norm(torch.cross(a, b, dim=-1)), (a * b).sum(-1))


def dihedral_points(p0: Tensor, p1: Tensor, p2: Tensor, p3: Tensor) -> Tensor:
    """Signed dihedral in ``(-π, π]`` of the points ``p0..p3`` (rows of ``(..., 3)``), OpenMM's sign convention."""
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
    n1, n2 = torch.cross(b1, b2, dim=-1), torch.cross(b2, b3, dim=-1)
    y = norm(b2) * (b1 * n2).sum(-1)
    return torch.atan2(y, (n1 * n2).sum(-1))


def dihedral(pos: Tensor, atoms: Tensor) -> Tensor:
    """Signed dihedral in ``(-π, π]`` of each ``(4, M)`` atom quadruple, OpenMM's sign convention."""
    return dihedral_points(*take(pos, atoms).unbind(0))
