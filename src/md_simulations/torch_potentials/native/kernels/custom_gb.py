"""``CustomGBForce``: per-particle values built from pair sums, then energy terms over those values.

The computed values are evaluated in order, each a ``SingleParticle`` expression of one particle's
parameters and the earlier values (plain names) or a pair sum, a ``ParticlePair`` or
``ParticlePairNoExclusions`` expression of ``r``, the parameters and earlier values as ``name1`` and
``name2``, accumulated into particle 1 over both orders of every pair (as OpenMM's Reference
platform does, so an asymmetric expression gives each particle its own half). The energy terms then
read every value: ``SingleParticle`` once per particle (plain names), the pair types once per
unordered pair (``name1``, ``name2``). Particle 1 of an energy pair is the lower index under
``NoCutoff`` and the higher one under ``CutoffNonPeriodic`` (Reference's neighbour-list order, which
matters only for an asymmetric expression). ``ParticlePair`` drops the exclusions,
``ParticlePairNoExclusions`` keeps every pair; ``CutoffNonPeriodic`` keeps the pairs with
``r < cutoff`` for both kinds. Global parameters enter at their default value and
``Discrete1D/2D/3DFunction`` tables as in ``custom_nonbonded``. Derivatives of the values reach the
forces through autograd, so no chain rule is written by hand.

Expression texts, types, names, globals, tables, method and cutoff are per-force constants
(``meta``, hashed into the key); the per-particle parameters are ``particle`` tensors. Periodic
methods, energy parameter derivatives, names used twice and expressions with an undefined name
raise ``UnsupportedForceError``."""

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

FORCE_CLASSES: tuple[str, ...] = ("CustomGBForce",)
KERNEL = "custom_gb"
_METHODS = {0: "NoCutoff", 1: "CutoffNonPeriodic", 2: "CutoffPeriodic"}
_TYPES = {0: "SingleParticle", 1: "ParticlePair", 2: "ParticlePairNoExclusions"}

_COMPILED: dict[tuple[str, str], CompiledExpression] = {}


def _value(quantity: Any) -> Any:
    """Strip the unit of an OpenMM ``Quantity`` by duck typing."""
    return quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity


def _compiled(meta: dict[str, Any], key: str, slot: str, text: str) -> CompiledExpression:
    """The compiled ``text`` of one value or energy term (``slot``), cached by the group's key."""
    cache_key = (key.partition("#")[0], slot)  # a repeated force of one system shares its constants
    if cache_key not in _COMPILED:
        tables = {name: table_function(table) for name, table in meta["tables"].items()}
        _COMPILED[cache_key] = compile_expression(text, tables)
    return _COMPILED[cache_key]


def _defined(kind: str, parameters: list[str], globals_: list[str], values: list[str]) -> set[str]:
    """The names an expression of ``kind`` may use, given the earlier ``values``."""
    if kind == "SingleParticle":
        return {*globals_, *parameters, *values}
    suffixed = (f"{name}{side}" for name in (*parameters, *values) for side in "12")
    return {"r", *globals_, *suffixed}


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile one ``CustomGBForce`` into a single term: per-particle parameters and every exclusion.

    :raises UnsupportedForceError: for a periodic method, energy parameter derivatives, a name
        used twice, a ``Continuous*`` table or an expression with a name nothing defines."""
    method = int(force.getNonbondedMethod())
    if method not in (0, 1):
        raise UnsupportedForceError(
            f"CustomGBForce with nonbondedMethod {_METHODS.get(method, method)} is not "
            "supported (only NoCutoff and CutoffNonPeriodic)"
        )
    if force.getNumEnergyParameterDerivatives():
        raise UnsupportedForceError("CustomGBForce with energy parameter derivatives")

    n = force.getNumParticles()
    param_names = [
        force.getPerParticleParameterName(i) for i in range(force.getNumPerParticleParameters())
    ]
    globals_ = {
        force.getGlobalParameterName(i): float(force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumGlobalParameters())
    }
    values = []
    for i in range(force.getNumComputedValues()):
        name, expression, kind = force.getComputedValueParameters(i)
        values.append({"name": name, "expression": expression, "type": _TYPES[int(kind)]})
    terms = []
    for i in range(force.getNumEnergyTerms()):
        expression, kind = force.getEnergyTermParameters(i)
        terms.append({"expression": expression, "type": _TYPES[int(kind)]})
    value_names = [v["name"] for v in values]

    names = [*param_names, *globals_, *value_names]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise UnsupportedForceError(f"CustomGBForce uses the name(s) {repeated} more than once")

    meta: dict[str, Any] = {
        "parameters": param_names,
        "globals": globals_,
        "tables": {
            force.getTabulatedFunctionName(i): table_meta(force.getTabulatedFunction(i))
            for i in range(force.getNumTabulatedFunctions())
        },
        "values": values,
        "terms": terms,
        "method": _METHODS[method],
    }
    if method == 1:
        meta["cutoff"] = float(_value(force.getCutoffDistance()))
    key = term_key(KERNEL, meta)

    for slot, item, earlier in (
        *((f"v{k}", v, value_names[:k]) for k, v in enumerate(values)),
        *((f"e{k}", t, value_names) for k, t in enumerate(terms)),
    ):
        missing = set(_compiled(meta, key, slot, item["expression"]).variables) - _defined(
            item["type"], param_names, list(globals_), earlier
        )
        if missing:
            raise UnsupportedForceError(
                f"CustomGBForce expression {item['expression']!r} uses undefined {sorted(missing)}"
            )

    parameters = np.array(
        [[float(_value(v)) for v in force.getParticleParameters(i)] for i in range(n)],
        dtype=np.float64,
    ).reshape(n, len(param_names))
    exclusions = np.array(
        [force.getExclusionParticles(i) for i in range(force.getNumExclusions())], dtype=np.int64
    ).reshape(-1, 2)
    return [
        TermSpec(
            kernel=KERNEL,
            key=key,
            particle={
                name: torch.as_tensor(parameters[:, j].copy(), dtype=torch.float64)
                for j, name in enumerate(param_names)
            },
            pairs={"exclusions": torch.as_tensor(exclusions.T.copy(), dtype=torch.long)},
            meta=meta,
        )
    ]


def _gather(
    wanted: set[str],
    columns: dict[str, Tensor],
    selections: tuple[tuple[str, Tensor | None], ...],
    dtype: torch.dtype,
) -> dict[str, Tensor]:
    """``columns`` read at each ``(suffix, index)`` of ``selections`` (``None`` is every particle),
    as ``name + suffix`` in ``dtype``, only for the names in ``wanted``."""
    out: dict[str, Tensor] = {}
    for name, column in columns.items():
        for suffix, index in selections:
            if name + suffix in wanted:
                out[name + suffix] = (column if index is None else take(column, index)).to(dtype)
    return out


def _evaluate(
    expression: CompiledExpression, variables: dict[str, Any], like: Tensor, size: int
) -> Tensor:
    """Evaluate on ``like``'s device and dtype, a constant expanded to ``size`` entries."""
    return expression(variables).to(device=like.device, dtype=like.dtype).expand(size)


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample: the computed values in order, then every energy term, ``(B,)`` in kJ/mol.

    Distances are taken in ``pos.dtype`` and cast to the parameters' dtype; every expression runs in that
    dtype (a computed value is gathered in it too) and its result is cast back to ``pos.dtype`` before
    it is summed, so the computed values and the energy accumulate in ``pos.dtype`` (mixed precision;
    every cast is a no-op when both are float64)."""
    meta = term.meta
    dtype = term.dtype
    cutoff = meta.get("cutoff")
    n = batch.total
    batch_of = term.particle_batch
    # Particles of the samples that hold this force; the rest carry zero parameters.
    atoms: Tensor | None = None
    if term.samples.numel() != batch.size:
        if "atoms" not in term.cache:
            term.cache["atoms"] = torch.isin(batch_of, term.samples).nonzero().squeeze(1)
        atoms = term.cache["atoms"]
    owner = batch_of if atoms is None else batch_of[atoms]
    size = n if atoms is None else atoms.numel()

    lists: dict[bool, tuple[Tensor, Tensor, Tensor]] = {}

    def pairs(exclusions: bool) -> tuple[Tensor, Tensor, Tensor]:
        """Pairs ``i < j`` of the group's samples within the cutoff, with their distances."""
        if exclusions not in lists:
            i, j = pair_list(
                batch,
                exclude=term.pairs["exclusions"] if exclusions else None,
                samples=term.samples,
                cutoff=cutoff,
                pos=pos,
                cache=term.cache,
                name="pairs" if exclusions else "pairs:noexcl",
            )
            r = torch.linalg.vector_norm(take(pos, i) - take(pos, j), dim=-1).to(dtype)
            lists[exclusions] = (i, j, r)
        return lists[exclusions]

    variables_base: dict[str, Any] = dict(meta["globals"])
    columns: dict[str, Tensor] = dict(term.particle)
    computed: dict[str, Tensor] = {}

    for k, value in enumerate(meta["values"]):
        expression = _compiled(meta, term.key, f"v{k}", value["expression"])
        wanted = set(expression.variables)
        if value["type"] == "SingleParticle":
            variables = {
                **variables_base,
                **_gather(wanted, {**columns, **computed}, (("", atoms),), dtype),
            }
            e = _evaluate(expression, variables, pos, size)
            full = e if atoms is None else pos.new_zeros(n).index_copy(0, atoms, e)
        else:
            i, j, r = pairs(value["type"] == "ParticlePair")
            first, second = torch.cat([i, j]), torch.cat([j, i])  # both orders of every pair
            variables = {
                **variables_base,
                "r": torch.cat([r, r]),
                **_gather(wanted, {**columns, **computed}, (("1", first), ("2", second)), dtype),
            }
            e = _evaluate(expression, variables, pos, first.numel())
            full = pos.new_zeros(n).index_add(0, first, e)
        computed[value["name"]] = full

    total = pos.new_zeros(batch.size)
    for k, item in enumerate(meta["terms"]):
        expression = _compiled(meta, term.key, f"e{k}", item["expression"])
        wanted = set(expression.variables)
        if item["type"] == "SingleParticle":
            variables = {
                **variables_base,
                **_gather(wanted, {**columns, **computed}, (("", atoms),), dtype),
            }
            e = _evaluate(expression, variables, pos, size)
            total = total.index_add(0, owner, e)
        else:
            i, j, r = pairs(item["type"] == "ParticlePair")
            if cutoff is not None:
                i, j = j, i  # Reference's neighbour list puts the higher index first
            variables = {
                **variables_base,
                "r": r,
                **_gather(wanted, {**columns, **computed}, (("1", i), ("2", j)), dtype),
            }
            e = _evaluate(expression, variables, pos, i.numel())
            total = total.index_add(0, batch_of[i], e)
    return total
