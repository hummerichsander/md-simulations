"""``CustomNonbondedForce``: a Lepton energy of a pair's distance ``r`` and per-particle parameters.

The expression reads ``r``, each per-particle parameter ``name`` as ``name1`` and ``name2`` (the two
particles of the pair), global parameters (their default value) and ``Discrete1D/2D/3DFunction``
tables. Pairs follow OpenMM's Reference platform: without interaction groups every pair of a sample
minus the exclusions, particle 1 being the lower index under ``NoCutoff`` and the higher one under
``CutoffNonPeriodic`` (the order of Reference's neighbour list, which the CPU platform reverses; it
matters only for an expression that is not symmetric in ``name1`` and ``name2``); with groups, for
each group every pair with one particle in ``set1`` and the other in ``set2``, particle 1 being the
``set1`` member (the lower index if both orders qualify), each pair once per group, so a pair that
lies in two groups counts twice; an empty set gives no pairs. Exclusions apply with or without
groups. ``CutoffNonPeriodic`` keeps the pairs with ``r < cutoff`` and, with a switching distance
``r_s``, multiplies the energy by ``S(x) = 1 - 6x^5 + 15x^4 - 10x^3``,
``x = (r - r_s)/(cutoff - r_s)``, beyond ``r_s``. The long-range correction is a periodic feature
and OpenMM ignores it without periodicity, as this kernel does.

The expression text, globals, tables, method, cutoff, switching distance and group count are
per-force constants (``meta``, hashed into the key); the group memberships are per-particle boolean
tables ``set1`` and ``set2`` of shape ``(N, groups)``. Periodic methods, computed values and energy
parameter derivatives raise ``UnsupportedForceError``, as does a name that is both a per-particle
and a global parameter (OpenMM's platforms resolve its bare name differently)."""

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
from md_simulations.torch_potentials.native.pairs import pair_list
from md_simulations.torch_potentials.native.spec import TermSpec, UnsupportedForceError, term_key

FORCE_CLASSES: tuple[str, ...] = ("CustomNonbondedForce",)
KERNEL = "custom_nonbonded"
_METHODS = {0: "NoCutoff", 1: "CutoffNonPeriodic", 2: "CutoffPeriodic"}

_COMPILED: dict[str, CompiledExpression] = {}


def _value(quantity: Any) -> Any:
    """Strip the unit of an OpenMM ``Quantity`` by duck typing."""
    return quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity


def compiled(meta: dict[str, Any], key: str) -> CompiledExpression:
    """The compiled energy expression of a group's ``meta``, cached by the group's collation key."""
    key = key.partition("#")[0]  # a repeated force of one system shares its constants
    if key not in _COMPILED:
        tables = {name: table_function(table) for name, table in meta["tables"].items()}
        _COMPILED[key] = compile_expression(meta["expression"], tables)
    return _COMPILED[key]


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile one ``CustomNonbondedForce`` into a single term: per-particle parameters, the
    interaction-group memberships and every exclusion pair.

    :raises UnsupportedForceError: for a periodic method, computed values, energy parameter
        derivatives, a name that is both a per-particle and a global parameter, a ``Continuous*``
        table or an expression with a name nothing defines."""
    method = int(force.getNonbondedMethod())
    if method not in (0, 1):
        raise UnsupportedForceError(
            f"CustomNonbondedForce with nonbondedMethod {_METHODS.get(method, method)} is not "
            "supported (only NoCutoff and CutoffNonPeriodic)"
        )
    if force.getNumComputedValues():
        raise UnsupportedForceError("CustomNonbondedForce with computed values")
    if force.getNumEnergyParameterDerivatives():
        raise UnsupportedForceError("CustomNonbondedForce with energy parameter derivatives")

    n = force.getNumParticles()
    param_names = [
        force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters())
    ]
    globals_ = {
        force.getGlobalParameterName(i): float(force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumGlobalParameters())
    }
    shared = sorted(set(param_names) & set(globals_))
    if shared:
        raise UnsupportedForceError(
            f"CustomNonbondedForce names {shared} as both per-particle and global parameter"
        )
    tables = {
        force.getTabulatedFunctionName(i): table_meta(force.getTabulatedFunction(i))
        for i in range(force.getNumTabulatedFunctions())
    }
    n_groups = force.getNumInteractionGroups()
    meta: dict[str, Any] = {
        "expression": force.getEnergyFunction(),
        "globals": globals_,
        "parameters": param_names,
        "tables": tables,
        "method": _METHODS[method],
        "groups": n_groups,
    }
    if method == 1:
        switched = bool(force.getUseSwitchingFunction())
        meta.update(
            cutoff=float(_value(force.getCutoffDistance())),
            switch=float(_value(force.getSwitchingDistance())) if switched else None,
        )

    key = term_key(KERNEL, meta)
    defined = {"r", *globals_, *(f"{p}{side}" for p in param_names for side in "12")}
    missing = set(compiled(meta, key).variables) - defined
    if missing:
        raise UnsupportedForceError(
            f"CustomNonbondedForce expression uses undefined {sorted(missing)}"
        )

    values = np.array(
        [[float(_value(v)) for v in force.getParticleParameters(i)] for i in range(n)],
        dtype=np.float64,
    ).reshape(n, len(param_names))
    exclusions = np.array(
        [force.getExclusionParticles(i) for i in range(force.getNumExclusions())], dtype=np.int64
    ).reshape(-1, 2)
    members = np.zeros((2, n, n_groups), dtype=bool)
    for g in range(n_groups):
        for side, atoms in enumerate(force.getInteractionGroupParameters(g)):
            members[side, list(atoms), g] = True
    return [
        TermSpec(
            kernel=KERNEL,
            key=key,
            particle={
                **{
                    name: torch.as_tensor(values[:, j].copy(), dtype=torch.float64)
                    for j, name in enumerate(param_names)
                },
                **(
                    {
                        "set1": torch.as_tensor(members[0].copy()),
                        "set2": torch.as_tensor(members[1].copy()),
                    }
                    if n_groups
                    else {}
                ),
            },
            pairs={"exclusions": torch.as_tensor(exclusions.T.copy(), dtype=torch.long)},
            meta=meta,
        )
    ]


def _group_pairs(term: CollatedTerm, i: Tensor, j: Tensor) -> tuple[Tensor, Tensor]:
    """The oriented pairs of every interaction group, from the pairs ``i < j``, repeated per group.

    Particle 1 is the ``set1`` member, the lower index when both orders qualify."""
    set1, set2 = term.particle["set1"], term.particle["set2"]
    first, second = [], []
    for g in range(set1.shape[1]):
        forward = set1[i, g] & set2[j, g]
        backward = set1[j, g] & set2[i, g] & ~forward
        first += [i[forward], j[backward]]
        second += [j[forward], i[backward]]
    if not first:
        empty = i.new_empty(0)
        return empty, empty.clone()
    return torch.cat(first), torch.cat(second)


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's pairs, ``(B,)`` in kJ/mol.

    Distances are taken in ``pos.dtype`` and cast to the parameters' dtype, the expression runs in that
    dtype and its energy is cast back to ``pos.dtype`` before it is summed (mixed precision; every cast
    is a no-op when both are float64)."""
    meta = term.meta
    dtype = term.dtype
    expression = compiled(meta, term.key)
    cutoff = meta.get("cutoff")
    i, j = pair_list(
        batch,
        exclude=term.pairs["exclusions"],
        samples=term.samples,
        cutoff=cutoff,
        pos=pos,
        cache=term.cache,
    )
    if meta["groups"]:
        # Without a cutoff the pairs are fixed, so the grouped list is too.
        if cutoff is None and "grouped" in term.cache:
            i, j = term.cache["grouped"]
        else:
            i, j = _group_pairs(term, i, j)
            if cutoff is None:
                term.cache["grouped"] = (i, j)
    elif cutoff is not None:
        i, j = j, i  # Reference's neighbour list puts the higher index first
    r = torch.linalg.vector_norm(take(pos, i) - take(pos, j), dim=-1).to(dtype)

    variables: dict[str, Tensor | float] = dict(meta["globals"])
    variables["r"] = r
    wanted = set(expression.variables)
    for name in meta["parameters"]:
        for side, atom in (("1", i), ("2", j)):
            if name + side in wanted:
                variables[name + side] = take(term.particle[name], atom)
    e = expression(variables).to(device=pos.device, dtype=dtype)  # a constant starts on the CPU
    e = e.expand(r.shape)
    switch = meta.get("switch")
    if switch is not None:
        x = ((r - switch) / (cutoff - switch)).clamp(0.0, 1.0)
        e = e * (1.0 + x**3 * (-10.0 + x * (15.0 - 6.0 * x)))
    e = e.to(pos.dtype)
    return pos.new_zeros(batch.size).index_add(0, term.particle_batch[i], e)
