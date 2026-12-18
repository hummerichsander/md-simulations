"""``CustomCompoundBondForce``: a Lepton energy of the coordinates of k particles, with tables.

Each term has ``k`` particles; the expression reads their coordinates as ``x1, y1, z1, ..., xk, yk, zk``,
the geometry functions ``distance(p1, p2)``, ``angle(p1, p2, p3)`` (at ``p2``), ``dihedral(p1, ..., p4)``
and ``pointdistance``, ``pointangle``, ``pointdihedral`` of coordinates, per-bond parameters (``(M,)``),
global parameters (their default value) and ``Discrete1D/2D/3DFunction`` tables. A name that occurs
twice resolves as in OpenMM: coordinate, then per-bond parameter, then global. The expression text,
the globals and the tables are per-force constants, so they live in ``meta`` and enter the collation
key; the compiled expression (with its table lookups) is cached by that key."""

from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.expressions import (
    CompiledExpression,
    compile_expression,
    table_function,
    table_meta,
)
from md_simulations.torch_potentials.native.geometry import take
from md_simulations.torch_potentials.native.spec import TermSpec, UnsupportedForceError, term_key

FORCE_CLASSES: tuple[str, ...] = ("CustomCompoundBondForce",)
KERNEL = "custom_compound"

_COMPILED: dict[str, CompiledExpression] = {}


def _value(quantity: Any) -> Any:
    """Strip the unit of an OpenMM ``Quantity`` by duck typing."""
    return quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity


def compiled(meta: dict[str, Any], key: str) -> CompiledExpression:
    """The compiled energy expression of a group's ``meta``, cached by the group's collation key."""
    key = key.partition("#")[0]  # a repeated force of one system shares its constants
    if key not in _COMPILED:
        tables = {name: table_function(table) for name, table in meta["tables"].items()}
        _COMPILED[key] = compile_expression(meta["expression"], tables, particles=meta["particles"])
    return _COMPILED[key]


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile one custom compound bond force (no term if it has no bonds).

    :raises UnsupportedForceError: for a periodic force, energy parameter derivatives, a
        ``Continuous*`` table or an expression with a name nothing defines."""
    if force.usesPeriodicBoundaryConditions():
        raise UnsupportedForceError("CustomCompoundBondForce with periodic boundary conditions")
    if force.getNumEnergyParameterDerivatives():
        raise UnsupportedForceError("CustomCompoundBondForce with energy parameter derivatives")
    n, k = force.getNumBonds(), force.getNumParticlesPerBond()
    param_names = [force.getPerBondParameterName(i) for i in range(force.getNumPerBondParameters())]
    globals_ = {
        force.getGlobalParameterName(i): float(force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumGlobalParameters())
    }
    tables = {
        force.getTabulatedFunctionName(i): table_meta(force.getTabulatedFunction(i))
        for i in range(force.getNumTabulatedFunctions())
    }
    meta = {
        "expression": force.getEnergyFunction(),
        "particles": k,
        "globals": globals_,
        "parameters": param_names,
        "tables": tables,
    }
    coordinates = {f"{axis}{i}" for i in range(1, k + 1) for axis in "xyz"}
    expression = compiled(meta, term_key(KERNEL, meta))
    missing = set(expression.variables) - {*coordinates, *param_names, *globals_}
    if missing:
        raise UnsupportedForceError(
            f"CustomCompoundBondForce expression uses undefined {sorted(missing)}"
        )
    if n == 0:
        return []

    rows = [force.getBondParameters(i) for i in range(n)]
    atoms = np.array([r[0] for r in rows], dtype=np.int64).reshape(n, k)
    values = np.array([[float(_value(v)) for v in r[1]] for r in rows], dtype=np.float64)
    values = values.reshape(n, len(param_names))
    return [
        TermSpec(
            kernel=KERNEL,
            key=term_key(KERNEL, meta),
            indices={"atoms": torch.as_tensor(atoms.T.copy(), dtype=torch.long)},
            params={
                param: torch.as_tensor(values[:, j].copy(), dtype=torch.float64)
                for j, param in enumerate(param_names)
            },
            meta=meta,
        )
    ]


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's compound bonds, ``(B,)`` in kJ/mol."""
    meta = term.meta
    expression = compiled(meta, term.key)
    variables: dict[str, Tensor | float] = dict(meta["globals"])
    variables.update(term.params)
    wanted = set(expression.variables)
    for i, atom in enumerate(term.indices["atoms"], start=1):
        if wanted & {f"x{i}", f"y{i}", f"z{i}"}:
            xyz = take(pos, atom)
            variables.update({f"x{i}": xyz[:, 0], f"y{i}": xyz[:, 1], f"z{i}": xyz[:, 2]})
    e = expression(variables).to(device=pos.device, dtype=pos.dtype)  # a constant starts on the CPU
    return pos.new_zeros(batch.size).index_add(0, term.term_batch, e.expand(term.term_batch.shape))
