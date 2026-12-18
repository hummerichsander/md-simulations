"""The native energy pass: one torch evaluation of every collation group of a batch."""

import warnings
from collections.abc import Callable, Iterator
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedSystem, CollatedTerm
from md_simulations.torch_potentials.native.geometry import take
from md_simulations.torch_potentials.native.registry import kernel
from md_simulations.torch_potentials.native.spec import TermLabel
from md_simulations.torch_potentials.native.virtual_sites import place_virtual_sites

_COMPILED: dict[str, tuple[Callable[..., Tensor], Callable[..., Tensor]]] = {}
"""Kernel name -> (its ``energy`` function, the ``torch.compile`` wrapper of it), built lazily. One wrapper
serves every device, dtype and batch: dynamo guards on those and keeps a graph per variant."""


def _compiled(name: str) -> Callable[..., Tensor]:
    """The ``torch.compile`` wrapper (``dynamic=True``) of kernel ``name``'s ``energy``, made on first use.

    A kernel registered again under the same name gets a new wrapper."""
    function = kernel(name).energy
    held = _COMPILED.get(name)
    if held is None or held[0] is not function:
        held = _COMPILED[name] = (function, torch.compile(function, dynamic=True))
    return held[1]


class _CompiledEnergy(torch.autograd.Function):
    """A compiled kernel energy with a once-differentiable backward.

    The compiled graph does not support double backward (aot_autograd raises), so asking for the
    forces with ``create_graph=True`` raises here, naming ``compile=False``."""

    @staticmethod
    def forward(
        ctx: Any, pos: Tensor, function: Callable[..., Tensor], term: CollatedTerm, batch: Batch
    ) -> Tensor:
        with torch.enable_grad():
            leaf = pos.detach().requires_grad_(True)
            e = function(leaf, term, batch)
        ctx.leaf, ctx.e = leaf, e
        return e.detach()

    @staticmethod
    def backward(ctx: Any, grad: Tensor) -> tuple[Tensor | None, None, None, None]:
        if torch.is_grad_enabled():
            raise RuntimeError(
                "energy(compile=True) supports first derivatives only: the compiled kernels "
                "cannot be differentiated twice; use compile=False for a second derivative "
                "(create_graph=True, Hessians, force matching)"
            )
        (g,) = torch.autograd.grad(ctx.e, ctx.leaf, grad)
        ctx.leaf = ctx.e = None
        return g, None, None, None


_FAILED: set[tuple[str, str, int]] = set()
"""(kernel name, device type, batch size) whose compilation raised, which then evaluate eagerly."""

RECOMPILE_LIMIT = 64
"""Dynamo's per-frame recompile limit while a compiled kernel runs (torch's default is 8). The kernels'
helpers (``custom_gb``'s ``_gather`` and ``_evaluate``) become their own frames at the graph breaks and
are guarded on the variables of each expression, so a villin GB force needs about ten of them; past the
limit dynamo would run those frames eagerly."""


def _kernel_energy(
    kernel_name: str, pos: Tensor, term: CollatedTerm, batch: Batch, compile: bool
) -> Tensor:
    """One group's ``(B,)`` energies, by the eager kernel or its compiled wrapper.

    A compiler failure (a ``TorchDynamoException``: torch 2.13's inductor cannot build an ``index_add``
    into a one-element float64 CPU tensor, i.e. a batch of one) is reported once by a warning and
    evaluated eagerly from then on for that kernel, device type and batch size. Any other exception is
    the kernel's own and propagates."""
    eager = kernel(kernel_name).energy
    key = (kernel_name, pos.device.type, batch.size)
    if not compile or key in _FAILED:
        return eager(pos, term, batch)
    function = _compiled(kernel_name)
    try:
        with torch._dynamo.config.patch(recompile_limit=RECOMPILE_LIMIT):
            if torch.is_grad_enabled() and pos.requires_grad:
                return _CompiledEnergy.apply(pos, function, term, batch)
            return function(pos, term, batch)
    except torch._dynamo.exc.TorchDynamoException as error:
        _FAILED.add(key)
        warnings.warn(
            f"torch.compile failed for kernel {kernel_name!r} on {key[1]} at batch size "
            f"{batch.size}; evaluating it eagerly ({type(error).__name__}: "
            f"{str(error).strip().splitlines()[0] if str(error).strip() else ''})",
            RuntimeWarning,
            stacklevel=3,
        )
        return eager(pos, term, batch)


def _selected(groups: int | set[int]) -> Callable[[int], bool] | None:
    """Predicate on a force group from ``groups`` as ``build_calculator`` reads it, ``None`` for all (``-1``).

    :param groups: ``-1`` for every group, an int bitmask or a set of group indices (0 to 31).
    :raises ValueError: For a set member outside 0 to 31."""
    if isinstance(groups, (set, frozenset)):
        bad = sorted(g for g in groups if not 0 <= g < 32)
        if bad:
            raise ValueError(f"force groups must be in 0..31, got {bad}")
        groups = sum(1 << g for g in groups)
    if groups == -1:
        return None
    mask = int(groups)
    return lambda group: bool(mask >> group & 1)


def _restrict(e: Tensor, term: CollatedTerm, labels: list[TermLabel]) -> Tensor:
    """``e`` of one group kept for the samples carrying one of ``labels``, zero elsewhere.

    ``e`` itself when ``labels`` are all of the group's labels (it is zero for absent samples already)."""
    if len(labels) == len(term.labels):
        return e
    mask = torch.zeros(e.shape, dtype=torch.bool, device=e.device)
    for label in labels:
        mask[term.labels[label]] = True
    return torch.where(mask, e, torch.zeros_like(e))


def _group_energies(
    pos: Tensor, collated: CollatedSystem, compile: bool, groups: int | set[int]
) -> Iterator[tuple[CollatedTerm, Tensor, list[TermLabel]]]:
    """Evaluate each group of ``collated`` and yield ``(term, (B,) energy, its selected labels)``.

    A group none of whose labels is in a selected force group is not evaluated. The energy is the
    group's whole one: restricting it to the selected labels is the caller's (``_restrict``)."""
    if pos.dim() != 2 or pos.shape != (collated.input.total, 3):
        raise ValueError(
            f"positions have shape {tuple(pos.shape)}, want ({collated.input.total}, 3)"
        )
    selected = _selected(groups)
    x = pos if collated.source is None else take(pos, collated.source.clamp(min=0))
    # Rows of virtual sites (source -1, gathered from row 0 above) are overwritten by their placement.
    x = place_virtual_sites(x, collated.virtual_sites)

    batch = collated.particles
    inference = torch.is_inference_mode_enabled()
    for name, (kernel_name, term) in collated.groups.items():
        if selected is None:  # the default path reads no labels and skips no group
            labels = list(term.labels)
        else:
            labels = [label for label in term.labels if selected(label.group)]
            if not labels:
                continue
        if inference:
            term = replace(term, cache={})
        e = _kernel_energy(kernel_name, x, term, batch, compile)
        if e.shape != (batch.size,):
            raise RuntimeError(
                f"kernel {kernel_name!r} returned shape {tuple(e.shape)} for group {name!r}"
            )
        yield term, e, labels


def energy(
    pos: Tensor, collated: CollatedSystem, *, compile: bool = False, groups: int | set[int] = -1
) -> Tensor:
    """Energy of each sample of ``collated``, ``(B,)`` in kJ/mol.

    :param pos: Flat ``(ΣN_input, 3)`` input positions in nm. Particles map to input atoms by
        ``source``, and virtual sites are then placed from their parents.
    :param compile: Evaluate each group's kernel through ``torch.compile(dynamic=True)`` (an
        experiment, off by default). The pair build stays eager. Forces by a plain backward pass work;
        a second derivative raises ``RuntimeError``, as the compiled graphs cannot provide it.
    :param groups: Force groups to include, as ``build_calculator`` reads them: ``-1`` for all (the
        default, a plain sum of the group energies), an int bitmask or a set of indices. A term counts
        when its ``TermLabel.group`` is selected; a term without a label is in group 0.

    Under ``torch.inference_mode`` the kernels get a throwaway ``cache``: inference tensors kept on the
    ``CollatedTerm`` would break a later pass that autograd records."""
    total = pos.new_zeros(collated.particles.size)
    for term, e, labels in _group_energies(pos, collated, compile, groups):
        total = total + (e if groups == -1 else _restrict(e, term, labels))
    return total


def energy_terms(
    pos: Tensor, collated: CollatedSystem, *, compile: bool = False, groups: int | set[int] = -1
) -> dict[str, Tensor]:
    """Energy of each sample split by the OpenMM force it came from, ``{str(label): (B,) kJ/mol}``.

    Entry ``b`` of a label's tensor is sample ``b``'s energy of the force with that label and 0 for
    a sample without it; the entries sum to :func:`energy`. A group that merges forces of different
    labels (equal constants, another force position) is split per sample by the labels' samples; a
    label met in two groups is summed. An unlabelled term is keyed by its group's name.

    :param pos: As :func:`energy`.
    :param compile: As :func:`energy`.
    :param groups: As :func:`energy`; only forces of a selected group have an entry."""
    out: dict[str, Tensor] = {}
    for term, e, labels in _group_energies(pos, collated, compile, groups):
        for label in labels:
            key = label.name if label.index == -1 else str(label)
            part = _restrict(e, term, [label])
            out[key] = part if key not in out else out[key] + part
    return out
