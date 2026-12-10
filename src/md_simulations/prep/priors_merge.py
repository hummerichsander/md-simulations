"""Coverage of a refit prior set against a reference, and the union merge that fills its gaps."""

from collections.abc import Iterable
from copy import deepcopy

import torch
from torch import Tensor


def prior_modules(priors) -> dict[str, torch.nn.Module]:
    """The analytic priors of a prior set, unwrapped and keyed by term.

    :param priors: A ``ModuleDict`` of ``GradientsOut``-wrapped priors, or the ``SumOut`` of a
        combined checkpoint (whose trainable terms, SchNet, are skipped)."""
    models = getattr(priors, "models", priors)
    unwrapped = {}
    for name, module in models.items():
        inner = getattr(module, "model", module)
        if hasattr(inner, "allowed_interaction_keys"):
            unwrapped[name] = inner
    return unwrapped


def _parameter_buffers(prior: torch.nn.Module) -> dict[str, Tensor]:
    """The prior's parameter tensors, indexed by bead-type tuple."""
    return dict(prior.named_buffers())


def _at_key(buffer: Tensor, key: tuple[int, ...]) -> Tensor:
    """One type tuple's slice of a parameter tensor.

    ``Dihedral`` keeps its Fourier coefficients as ``(n_degs, *types)``; every other buffer is
    indexed by the type tuple alone."""
    return buffer[key] if buffer.ndim == len(key) else buffer[(slice(None), *key)]


def canonical_key(key: Iterable[int]) -> tuple[int, ...]:
    """A type tuple in the orientation-independent form mlcg's symmetrised keys share."""
    key = tuple(int(t) for t in key)
    return min(key, key[::-1])


def populated_keys(prior: torch.nn.Module) -> set[tuple[int, ...]]:
    """The canonical type tuples this prior actually carries parameters for."""
    buffers = _parameter_buffers(prior)
    keys = set()
    for key in prior.allowed_interaction_keys:
        key = tuple(int(t) for t in key)
        if all(torch.isfinite(_at_key(buffer, key)).all() for buffer in buffers.values()):
            keys.add(canonical_key(key))
    return keys


def drop_unfit_keys(prior: torch.nn.Module) -> int:
    """Zero out and forget the type tuples whose fit returned non-finite parameters.

    ``curve_fit`` gives up on a sparsely sampled feature and mlcg then stores NaN, which would
    poison every force the prior touches rather than only its own term.

    :param prior: An analytic prior, modified in place.
    :return: How many canonical type tuples were dropped."""
    buffers = _parameter_buffers(prior)
    good = populated_keys(prior)
    dropped = set()
    for key in list(prior.allowed_interaction_keys):
        key = tuple(int(t) for t in key)
        if canonical_key(key) in good:
            continue
        dropped.add(canonical_key(key))
        for buffer in buffers.values():
            _at_key(buffer, key)[...] = 0.0
    prior.allowed_interaction_keys = [
        key for key in prior.allowed_interaction_keys if canonical_key(key) not in dropped
    ]
    return len(dropped)


def prior_coverage(priors, reference) -> dict:
    """Which of a reference set's parameter tuples a refit populated.

    A missed tuple is not an error: the prior evaluates to zero for those beads at simulation time,
    which is why it is reported.

    :return: ``n_reference_keys``, ``n_covered``, ``n_missing``, ``missing_terms`` (term ->
        the reference's type tuples the refit does not carry) and ``missing_terms_absent``
        (reference terms the refit has no prior for at all)."""
    ours = {name: populated_keys(prior) for name, prior in prior_modules(priors).items()}
    summary = {"n_reference_keys": 0, "n_covered": 0, "n_missing": 0, "missing_terms": {}}
    absent = []
    for name, prior in prior_modules(reference).items():
        if name not in ours:
            absent.append(name)
        got = ours.get(name, set())
        for key in prior.allowed_interaction_keys:
            summary["n_reference_keys"] += 1
            if canonical_key(key) in got:
                summary["n_covered"] += 1
            else:
                summary["n_missing"] += 1
                summary["missing_terms"].setdefault(name, []).append([int(t) for t in key])
    summary["missing_terms_absent"] = absent
    return summary


def _grow(buffer: Tensor, shape: tuple[int, ...]) -> Tensor:
    """A copy of a parameter tensor zero-padded up to the given shape."""
    if tuple(buffer.shape) == tuple(shape):
        return buffer
    grown = torch.zeros(shape, dtype=buffer.dtype)
    grown[tuple(slice(0, size) for size in buffer.shape)] = buffer
    return grown


def _merge_term(ours: torch.nn.Module, theirs: torch.nn.Module) -> torch.nn.Module:
    """Fill one refit term's unpopulated type tuples from the reference's.

    :param ours: The refit prior, modified in place; its values win wherever it has them.
    :raises ValueError: If the two do not carry the same parameters (a different Fourier degree,
        say), so their tensors cannot be mixed."""
    mine, reference = _parameter_buffers(ours), _parameter_buffers(theirs)
    if set(mine) != set(reference):
        raise ValueError(
            f"cannot merge {ours.name!r}: parameters {sorted(mine)} vs {sorted(reference)}."
        )
    for name, buffer in mine.items():
        shape = tuple(max(a, b) for a, b in zip(buffer.shape, reference[name].shape, strict=True))
        ours.register_buffer(name, _grow(buffer, shape))

    mine = _parameter_buffers(ours)
    got = populated_keys(ours)
    added = []
    for key in theirs.allowed_interaction_keys:
        key = tuple(int(t) for t in key)
        if canonical_key(key) in got:
            continue
        for name, buffer in mine.items():
            _at_key(buffer, key)[...] = _at_key(reference[name], key)
        added.append(key)
    ours.allowed_interaction_keys = list(ours.allowed_interaction_keys) + added
    return ours


def merge_priors(priors, reference) -> torch.nn.ModuleDict:
    """Union-merge a refit prior set onto a reference one: refit values win, the rest falls back.

    Lets a hybrid refit fit only the terms the new ensemble improves and keep the reference's
    parameters elsewhere instead of leaving a zero prior behind."""
    from mlcg.nn import GradientsOut

    ours, theirs = prior_modules(priors), prior_modules(reference)
    merged = torch.nn.ModuleDict()
    for name, prior in theirs.items():
        mine = deepcopy(ours[name]) if name in ours else None
        prior = _merge_term(mine, prior) if mine is not None else deepcopy(prior)
        merged[name] = GradientsOut(prior, targets="forces")
    for name, prior in ours.items():
        if name not in theirs:
            merged[name] = GradientsOut(deepcopy(prior), targets="forces")
    return merged
