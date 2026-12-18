"""``CustomHbondForce``: a Lepton energy over every donor x acceptor pair of a sample.

A donor has up to three particles ``d1, d2, d3`` and an acceptor ``a1, a2, a3`` (``-1`` marks an
absent one, which the expression must not read; only ``d1`` and ``a1`` are required). The expression
reads ``distance``, ``angle`` and ``dihedral`` of those six particle names, the per-donor and
per-acceptor parameters by their own names, global parameters (their default value) and
``Discrete1D/2D/3DFunction`` tables. Every donor of a sample pairs with every acceptor of the same
sample (built here, bipartite, since ``pair_list`` pairs a sample's particles with themselves), minus
the exclusions, which name a donor and an acceptor by their index in the force's lists. With
``CutoffNonPeriodic`` a pair counts when ``|d1 - a1| < cutoff`` (the cutoff acts on those two particles
only). A donor and an acceptor may share particles. OpenMM crashes on an expression that reads an
absent particle, so that raises ``UnsupportedForceError`` here, as do periodic methods, a name used
twice among the per-donor, per-acceptor and global parameters and a name nothing defines.

A term is one donor or one acceptor (``is_donor``): ``indices["atoms"]`` is ``(3, M)`` with an absent
particle filled by the row's first, so collation offsets it safely and the expression never reads
it; ``params`` hold a donor's parameters in the donor rows and an acceptor's in the acceptor rows
(zero elsewhere), and ``excluded`` is ``(M, n_acceptors)``: for a donor row, the acceptors of its own
sample that are excluded, by their index in the sample. The expression, globals, tables, method,
cutoff and acceptor count are per-force constants (``meta``, hashed into the key)."""

from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm, cached, plain_tensors
from md_simulations.torch_potentials.native.expressions import (
    CompiledExpression,
    compile_expression,
    table_function,
    table_meta,
)
from md_simulations.torch_potentials.native.geometry import take
from md_simulations.torch_potentials.native.pairs import BLOCK, chunk_bounds
from md_simulations.torch_potentials.native.spec import TermSpec, UnsupportedForceError, term_key

FORCE_CLASSES: tuple[str, ...] = ("CustomHbondForce",)
KERNEL = "custom_hbond"
_METHODS = {0: "NoCutoff", 1: "CutoffNonPeriodic", 2: "CutoffPeriodic"}
_PARTICLES = ("d1", "d2", "d3", "a1", "a2", "a3")

_COMPILED: dict[str, CompiledExpression] = {}


def _value(quantity: Any) -> Any:
    """Strip the unit of an OpenMM ``Quantity`` by duck typing."""
    return quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity


def compiled(meta: dict[str, Any], key: str) -> CompiledExpression:
    """The compiled energy expression of a group's ``meta``, cached by the group's collation key."""
    key = key.partition("#")[0]  # a repeated force of one system shares its constants
    if key not in _COMPILED:
        tables = {name: table_function(table) for name, table in meta["tables"].items()}
        _COMPILED[key] = compile_expression(meta["expression"], tables, particles=_PARTICLES)
    return _COMPILED[key]


def _used_particles(expression: CompiledExpression) -> list[str]:
    """The particle names (``d1`` ... ``a3``) whose coordinates the expression reads."""
    variables = set(expression.variables)
    return [p for p in _PARTICLES if variables & {f"{axis}{p}" for axis in "xyz"}]


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile one ``CustomHbondForce`` into a term per donor and per acceptor (none without either).

    :raises UnsupportedForceError: for a periodic method, a name that is defined twice, an
        expression that reads a particle some donor or acceptor lacks or a name nothing defines,
        or a ``Continuous*`` table."""
    method = int(force.getNonbondedMethod())
    if method not in (0, 1):
        raise UnsupportedForceError(
            f"CustomHbondForce with nonbondedMethod {_METHODS.get(method, method)} is not "
            "supported (only NoCutoff and CutoffNonPeriodic)"
        )
    donor_names = [
        force.getPerDonorParameterName(i) for i in range(force.getNumPerDonorParameters())
    ]
    acceptor_names = [
        force.getPerAcceptorParameterName(i) for i in range(force.getNumPerAcceptorParameters())
    ]
    globals_ = {
        force.getGlobalParameterName(i): float(force.getGlobalParameterDefaultValue(i))
        for i in range(force.getNumGlobalParameters())
    }
    names = [*donor_names, *acceptor_names, *globals_]
    twice = sorted({name for name in names if names.count(name) > 1})
    if twice:
        raise UnsupportedForceError(
            f"CustomHbondForce defines {twice} twice among its per-donor, per-acceptor and "
            "global parameters"
        )
    tables = {
        force.getTabulatedFunctionName(i): table_meta(force.getTabulatedFunction(i))
        for i in range(force.getNumTabulatedFunctions())
    }
    donors = [force.getDonorParameters(i) for i in range(force.getNumDonors())]
    acceptors = [force.getAcceptorParameters(i) for i in range(force.getNumAcceptors())]
    meta: dict[str, Any] = {
        "expression": force.getEnergyFunction(),
        "globals": globals_,
        "donor_parameters": donor_names,
        "acceptor_parameters": acceptor_names,
        "tables": tables,
        "method": _METHODS[method],
        "n_acceptors": len(acceptors),
    }
    if method == 1:
        meta["cutoff"] = float(_value(force.getCutoffDistance()))

    key = term_key(KERNEL, meta)
    expression = compiled(meta, key)
    coordinates = {f"{axis}{p}" for p in _PARTICLES for axis in "xyz"}
    missing = set(expression.variables) - {*coordinates, *names}
    if missing:
        raise UnsupportedForceError(f"CustomHbondForce expression uses undefined {sorted(missing)}")
    for p in _used_particles(expression):
        rows = donors if p[0] == "d" else acceptors
        if any(row[int(p[1]) - 1] < 0 for row in rows):
            raise UnsupportedForceError(
                f"CustomHbondForce expression reads {p}, which a {'donor' if p[0] == 'd' else 'acceptor'}"
                " lacks (OpenMM does not define that)"
            )
    if not donors or not acceptors:
        return []

    n_d, n_a = len(donors), len(acceptors)
    atoms = np.array([row[:3] for row in (*donors, *acceptors)], dtype=np.int64)
    atoms = np.where(atoms < 0, atoms[:, :1], atoms)  # an absent particle repeats the first
    params = {name: np.zeros(n_d + n_a) for name in (*donor_names, *acceptor_names)}
    for k, row in enumerate(donors):
        for name, value in zip(donor_names, row[3], strict=True):
            params[name][k] = float(_value(value))
    for k, row in enumerate(acceptors):
        for name, value in zip(acceptor_names, row[3], strict=True):
            params[name][n_d + k] = float(_value(value))
    excluded = np.zeros((n_d + n_a, n_a), dtype=bool)
    for i in range(force.getNumExclusions()):
        donor, acceptor = force.getExclusionParticles(i)
        excluded[donor, acceptor] = True
    return [
        TermSpec(
            kernel=KERNEL,
            key=key,
            indices={"atoms": torch.as_tensor(atoms.T.copy(), dtype=torch.long)},
            params={
                "is_donor": torch.arange(n_d + n_a) < n_d,
                "excluded": torch.as_tensor(excluded),
                **{
                    name: torch.as_tensor(values, dtype=torch.float64)
                    for name, values in params.items()
                },
            },
            meta=meta,
        )
    ]


def _layout(term: CollatedTerm, batch: Batch, block: int) -> dict[str, Any]:
    """Donor rows, acceptor rows, per-donor acceptor counts and the runs of whole donors (one host sync)."""
    is_donor = term.params["is_donor"]
    rows = torch.arange(is_donor.numel(), device=is_donor.device)
    donor_rows, acceptor_rows = rows[is_donor], rows[~is_donor]
    donor_sample = term.term_batch[donor_rows]
    per_sample = torch.bincount(term.term_batch[acceptor_rows], minlength=batch.size)
    count = per_sample[donor_sample]
    return {
        "donor_rows": donor_rows,
        "acceptor_rows": acceptor_rows,
        "donor_sample": donor_sample,
        "first": torch.cumsum(per_sample, 0) - per_sample,  # acceptor rows are in sample order
        "bounds": chunk_bounds(count, block),
        "count": count,
    }


def _run_rows(
    term: CollatedTerm, lay: dict[str, Any], start: int, stop: int
) -> tuple[Tensor, Tensor]:
    """The donor and acceptor rows of the donors ``start:stop`` paired with their sample's acceptors, minus exclusions."""
    n = lay["count"][start:stop]
    device = n.device
    donor = torch.repeat_interleave(torch.arange(stop - start, device=device), n)
    within = torch.arange(donor.numel(), device=device) - torch.repeat_interleave(
        torch.cumsum(n, 0) - n, n
    )  # the acceptor's index in its sample
    donor_row = lay["donor_rows"][start:stop][donor]
    acceptor_row = lay["acceptor_rows"][
        lay["first"][lay["donor_sample"][start:stop][donor]] + within
    ]
    keep = ~term.params["excluded"][donor_row, within]
    return donor_row[keep], acceptor_row[keep]


def _donor_acceptor_pairs(
    term: CollatedTerm, batch: Batch, pos: Tensor, cutoff: float | None, block: int = BLOCK
) -> tuple[Tensor, Tensor]:
    """Every donor row with every acceptor row of its sample, minus the exclusions and beyond ``cutoff``.

    Built ``block`` candidate pairs at a time (by whole donors), so the peak memory is the kept pairs
    plus one block; the cutoff is ``|d1 - a1| < cutoff``, selected without autograd. Without a cutoff the
    pairs are kept on ``term.cache``. With one the runs are kept and, when all candidates fit one block, so
    are that run's exclusion-kept rows (more would grow with the batch), leaving a call the distance selection.

    :return: ``(donor, acceptor)``, the rows (term indices) of each pair."""
    if cutoff is None:
        return cached(
            term.cache, "pairs", lambda: _select_pairs(term, batch, pos, None, block, term.cache)
        )
    return _select_pairs(term, batch, pos, cutoff, block, term.cache)


def _select_pairs(
    term: CollatedTerm,
    batch: Batch,
    pos: Tensor,
    cutoff: float | None,
    block: int,
    cache: dict[str, Any],
) -> tuple[Tensor, Tensor]:
    """The body of :func:`_donor_acceptor_pairs`; the layout and runs it keeps are made as plain tensors."""
    lay = cache.get("layout")
    if lay is None:
        with plain_tensors():
            lay = _layout(term, batch, block)
    runs = cache.get("runs")
    if runs is None:
        runs = (_run_rows(term, lay, start, stop) for start, stop in lay["bounds"])
        if cutoff is not None:
            cache["layout"] = lay
            if len(lay["bounds"]) == 1:
                with plain_tensors():
                    runs = cache["runs"] = list(runs)
    first_atom = term.indices["atoms"][0]
    flat = pos.detach()

    kept: list[tuple[Tensor, Tensor]] = []
    for donor_row, acceptor_row in runs:
        if cutoff is not None:
            r = torch.linalg.vector_norm(
                flat[first_atom[donor_row]] - flat[first_atom[acceptor_row]], dim=-1
            )
            inside = r < cutoff
            donor_row, acceptor_row = donor_row[inside], acceptor_row[inside]
        kept.append((donor_row, acceptor_row))
    if not kept:
        empty = lay["donor_rows"][:0]
        result = empty, empty.clone()
    else:
        result = torch.cat([d for d, _ in kept]), torch.cat([a for _, a in kept])
    return result


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's donor-acceptor pairs, ``(B,)`` in kJ/mol.

    Each pair's coordinates are taken relative to its donor's first particle in ``pos.dtype`` (the
    expression sees only distances, angles and dihedrals, which a translation leaves alone) and cast to
    the parameters' dtype; the expression runs in that dtype and its energy is cast back to ``pos.dtype``
    before it is summed (mixed precision; every cast is a no-op when both are float64)."""
    meta = term.meta
    dtype = term.dtype
    expression = compiled(meta, term.key)
    donor, acceptor = _donor_acceptor_pairs(term, batch, pos, meta.get("cutoff"))
    atoms = term.indices["atoms"]

    variables: dict[str, Tensor | float] = dict(meta["globals"])
    wanted = set(expression.variables)
    for name in meta["donor_parameters"]:
        if name in wanted:
            variables[name] = take(term.params[name], donor)
    for name in meta["acceptor_parameters"]:
        if name in wanted:
            variables[name] = take(term.params[name], acceptor)
    origin = take(pos, atoms[0][donor])
    for p in _used_particles(expression):
        xyz = (take(pos, atoms[int(p[1]) - 1][donor if p[0] == "d" else acceptor]) - origin).to(
            dtype
        )
        variables.update({f"x{p}": xyz[:, 0], f"y{p}": xyz[:, 1], f"z{p}": xyz[:, 2]})
    e = expression(variables).to(device=pos.device, dtype=pos.dtype)  # a constant starts on the CPU
    e = e.expand(donor.shape)
    return pos.new_zeros(batch.size).index_add(0, term.term_batch[donor], e)
