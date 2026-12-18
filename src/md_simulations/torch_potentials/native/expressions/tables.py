"""OpenMM's ``Discrete1D/2D/3DFunction`` as torch lookups for a compiled expression.

OpenMM rounds each argument to the nearest integer (halves away from zero), indexes the value
list as ``x + xsize*(y + ysize*z)`` (first index fastest) and, on the Reference platform, clamps
an index outside the table to its nearest end (the other platforms were not compared); its
derivative is zero. ``table_meta`` reads an OpenMM function by duck typing (no openmm
import) into a plain dict a kernel stores in ``TermSpec.meta`` (so it is hashed into the key and
held once per group); ``table_function`` turns that dict, or the OpenMM function itself, into the
callable ``compile_expression(text, functions)`` takes. ``Continuous*`` functions raise
``UnsupportedForceError``."""

from collections.abc import Callable, Mapping
from typing import Any

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.expressions.parser import ExpressionError
from md_simulations.torch_potentials.native.spec import UnsupportedForceError

DISCRETE = ("Discrete1DFunction", "Discrete2DFunction", "Discrete3DFunction")


def table_meta(tabulated_function: Any) -> dict[str, Any]:
    """Read a ``Discrete1D/2D/3DFunction`` into ``{"kind", "sizes", "values"}`` (plain lists).

    :raises UnsupportedForceError: for a ``Continuous*`` or any other tabulated function."""
    kind = type(tabulated_function).__name__
    if kind not in DISCRETE:
        raise UnsupportedForceError(f"tabulated function {kind!r} (only Discrete1D/2D/3D)")
    parameters = tabulated_function.getFunctionParameters()
    if kind == "Discrete1DFunction":  # the values alone, without a size
        sizes, values = [len(parameters)], parameters
    else:  # the sizes, then the values
        *sizes, values = parameters
    values = [float(v) for v in values]
    sizes = [int(s) for s in sizes]
    expected = 1
    for size in sizes:
        expected *= size
    if expected != len(values):
        raise UnsupportedForceError(f"{kind} holds {len(values)} values for sizes {sizes}")
    return {"kind": kind, "sizes": sizes, "values": values}


def _round_half_away(x: Tensor) -> Tensor:
    """C ``round``: the nearest integer, halves away from zero, exact for every double."""
    whole = torch.trunc(x)
    return whole + torch.sign(x) * ((x - whole).abs() >= 0.5)


def table_function(tabulated_function: Any) -> Callable[..., Tensor]:
    """The lookup of a ``Discrete1D/2D/3DFunction`` (or of its ``table_meta`` dict) as a torch function.

    The callable takes one tensor (or float) argument per dimension, broadcasts them, and returns
    the table value at the rounded indices in the arguments' dtype and device; the result carries
    no gradient (OpenMM's derivative is zero). An index outside the table is clamped to its ends.

    :raises ExpressionError: from the callable, for a wrong argument count.
    :raises UnsupportedForceError: for a ``Continuous*`` function."""
    meta = (
        tabulated_function
        if isinstance(tabulated_function, Mapping)
        else table_meta(tabulated_function)
    )
    kind, sizes = meta["kind"], list(meta["sizes"])
    values = torch.tensor(meta["values"], dtype=torch.float64)
    cache: dict[tuple[torch.device, torch.dtype], Tensor] = {}

    def lookup(*args: Tensor | float) -> Tensor:
        if len(args) != len(sizes):
            raise ExpressionError(f"{kind} takes {len(sizes)} argument(s), got {len(args)}")
        # A number is filled in on the first tensor argument's device (no host copy), in its dtype when
        # that is floating and in float64 otherwise, so an integer argument does not truncate it before rounding.
        proto = next((a for a in args if isinstance(a, Tensor)), values)
        dtype = proto.dtype if proto.is_floating_point() else values.dtype
        tensors = [a if isinstance(a, Tensor) else proto.new_full((), a, dtype=dtype) for a in args]
        tensors = torch.broadcast_tensors(*tensors)
        like = tensors[0]
        offset = torch.zeros_like(like, dtype=torch.long)
        stride = 1
        for x, size in zip(tensors, sizes, strict=True):
            index = _round_half_away(x.detach()).clamp(0, size - 1).long()
            offset = offset + stride * index
            stride *= size
        key = (like.device, like.dtype)
        if key not in cache:
            cache[key] = values.to(device=like.device, dtype=like.dtype)
        return cache[key][offset]

    return lookup
