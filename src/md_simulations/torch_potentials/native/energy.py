"""The native energy pass: one torch evaluation of every collation group of a batch."""

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedSystem, CollatedTerm
from md_simulations.torch_potentials.native.registry import kernel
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


def energy(pos: Tensor, collated: CollatedSystem, *, compile: bool = False) -> Tensor:
    """Energy of each sample of ``collated``, ``(B,)`` in kJ/mol.

    :param pos: Flat ``(ΣN_input, 3)`` input positions in nm. Particles map to input atoms by
        ``source``, and virtual sites are then placed from their parents.
    :param compile: Evaluate each group's kernel through ``torch.compile(dynamic=True)`` (an
        experiment, off by default). The pair build stays eager. Forces by a plain backward pass work;
        a second derivative raises ``RuntimeError``, as the compiled graphs cannot provide it.

    Under ``torch.inference_mode`` the kernels get a throwaway ``cache``: inference tensors kept on the
    ``CollatedTerm`` would break a later pass that autograd records."""
    if pos.dim() != 2 or pos.shape != (collated.input.total, 3):
        raise ValueError(
            f"positions have shape {tuple(pos.shape)}, want ({collated.input.total}, 3)"
        )
    x = pos if collated.source is None else pos[collated.source.clamp(min=0)]
    # Rows of virtual sites (source -1, gathered from row 0 above) are overwritten by their placement.
    x = place_virtual_sites(x, collated.virtual_sites)

    batch = collated.particles
    total = pos.new_zeros(batch.size)
    inference = torch.is_inference_mode_enabled()
    for name, (kernel_name, term) in collated.groups.items():
        if inference:
            term = replace(term, cache={})
        e = _kernel_energy(kernel_name, x, term, batch, compile)
        if e.shape != (batch.size,):
            raise RuntimeError(
                f"kernel {kernel_name!r} returned shape {tuple(e.shape)} for group {name!r}"
            )
        total = total + e
    return total
