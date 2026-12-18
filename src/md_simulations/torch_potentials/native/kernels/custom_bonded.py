"""``CustomBondForce``, ``CustomAngleForce`` and ``CustomTorsionForce``: a Lepton energy of one geometric variable.

The variable is ``r`` for a bond and ``theta`` for an angle (in ``[0, π]``) and a torsion (signed, in
``(-π, π]`` like OpenMM). Per-term parameters are ``(M,)`` tensors, global parameters their default
value, and where a name occurs twice OpenMM's own precedence holds: the geometric variable beats a
per-term parameter, which beats a global. The expression text and the globals are per-force
constants, so they live in ``meta`` and enter the collation key; the compiled expression is cached
by its text. (These three OpenMM classes have no tabulated functions.)"""

from functools import lru_cache
from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.expressions import (
    CompiledExpression,
    compile_expression,
)
from md_simulations.torch_potentials.native.geometry import angle, dihedral, norm, take
from md_simulations.torch_potentials.native.spec import TermSpec, UnsupportedForceError, term_key

FORCE_CLASSES: tuple[str, ...] = ("CustomBondForce", "CustomAngleForce", "CustomTorsionForce")
KERNEL = "custom_bonded"

# class name -> (form, geometric variable, atoms per term, term count, per-term parameter, term getter)
_FORMS: dict[str, tuple[str, str, int, str, str, str]] = {
    "CustomBondForce": ("bond", "r", 2, "getNumBonds", "PerBond", "getBondParameters"),
    "CustomAngleForce": ("angle", "theta", 3, "getNumAngles", "PerAngle", "getAngleParameters"),
    "CustomTorsionForce": (
        "torsion",
        "theta",
        4,
        "getNumTorsions",
        "PerTorsion",
        "getTorsionParameters",
    ),
}


def _value(quantity: Any) -> Any:
    """Strip the unit of an OpenMM ``Quantity`` by duck typing."""
    return quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile one custom bond, angle or torsion force (no term if it has none).

    :raises UnsupportedForceError: for a periodic force, energy parameter derivatives or an expression with a name nothing defines."""
    name = type(force).__name__
    form, variable, k, count_getter, per, term_getter = _FORMS[name]
    if force.usesPeriodicBoundaryConditions():
        raise UnsupportedForceError(f"{name} with periodic boundary conditions")
    if force.getNumEnergyParameterDerivatives():
        raise UnsupportedForceError(f"{name} with energy parameter derivatives")
    n = getattr(force, count_getter)()
    if n == 0:
        return []
    param_names = [
        getattr(force, f"get{per}ParameterName")(i)
        for i in range(getattr(force, f"getNum{per}Parameters")())
    ]
    globals_ = {
        force.getGlobalParameterName(i): float(force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumGlobalParameters())
    }
    meta = {
        "form": form,
        "expression": force.getEnergyFunction(),
        "globals": globals_,
        "parameters": param_names,
    }
    missing = set(compiled(meta).variables) - {variable, *param_names, *globals_}
    if missing:
        raise UnsupportedForceError(f"{name} expression uses undefined {sorted(missing)}")

    rows = [getattr(force, term_getter)(i) for i in range(n)]
    atoms = np.array([r[:k] for r in rows], dtype=np.int64).reshape(n, k)
    values = np.array([[float(_value(v)) for v in r[k]] for r in rows], dtype=np.float64)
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


@lru_cache(maxsize=256)
def _compile(text: str) -> CompiledExpression:
    """Compile ``text`` (cached by content)."""
    return compile_expression(text)


def compiled(meta: dict[str, Any]) -> CompiledExpression:
    """The compiled energy expression of a group's ``meta``, cached by its text."""
    return _compile(meta["expression"])


def _geometry(form: str, pos: Tensor, atoms: Tensor) -> Tensor:
    """The ``(M,)`` bond length, angle or dihedral of each term's atoms."""
    if form == "bond":
        a, b = take(pos, atoms).unbind(0)
        return norm(a - b)
    if form == "angle":
        a, b, c = take(pos, atoms).unbind(0)
        return angle(a - b, c - b)
    return dihedral(pos, atoms)


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's custom bonds, angles or torsions, ``(B,)`` in kJ/mol."""
    meta = term.meta
    form = meta["form"]
    variable = "r" if form == "bond" else "theta"
    variables: dict[str, Tensor | float] = dict(meta["globals"])
    variables.update(term.params)
    variables[variable] = _geometry(form, pos, term.indices["atoms"])
    e = compiled(meta)(variables)
    return pos.new_zeros(batch.size).index_add(0, term.term_batch, e.expand(term.term_batch.shape))
