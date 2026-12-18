"""Batching of ``SystemSpec``s: flat ``(ΣN, 3)`` positions plus ``ptr``, and the padded adapters.

``collate`` concatenates the terms of equal collation key across systems and offsets their
particle indices once, here, so a kernel never offsets anything itself."""

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.spec import SystemSpec, TermLabel, TermSpec
from md_simulations.torch_potentials.native.virtual_sites import collate_virtual_sites


@contextmanager
def plain_tensors() -> Iterator[None]:
    """Make tensors outside ``torch.inference_mode`` and without autograd, as cache entries must be.

    An inference tensor cannot be saved for backward, so one kept on ``CollatedTerm.cache`` would break
    the next pass that records a graph. Entries have no autograd meaning, so they are built as normal
    tensors in either mode and serve both."""
    with torch.inference_mode(False), torch.no_grad():
        yield


def cached(cache: dict[str, Any], key: str, build: Callable[[], Any]) -> Any:
    """``cache[key]``, built by ``build()`` under :func:`plain_tensors` on first use.

    ``build`` may read the batch and the term but never the positions. A hit is a plain dict read, so a
    compiled kernel traces no more than before; the build runs eagerly (``torch.compiler.disable``), as
    dynamo cannot graph-break inside the context manager."""
    if key not in cache:
        _fill(cache, key, build)
    return cache[key]


@torch.compiler.disable
def _fill(cache: dict[str, Any], key: str, build: Callable[[], Any]) -> None:
    """Store ``build()`` under ``key``, made as plain tensors."""
    with plain_tensors():
        cache[key] = build()


@dataclass(frozen=True)
class Batch:
    """Sizes of ``B`` samples laid out back to back.

    :param n_atoms: ``(B,)`` atoms per sample.
    :param ptr: ``(B + 1,)`` start of each sample in the flat layout, then the total.
    :param index: ``(ΣN,)`` sample of each atom."""

    n_atoms: Tensor
    ptr: Tensor
    index: Tensor

    @classmethod
    def from_counts(
        cls, counts: Sequence[int] | Tensor, device: torch.device | str | None = None
    ) -> "Batch":
        """Build the batch of samples with ``counts`` atoms each."""
        n_atoms = torch.as_tensor(counts, dtype=torch.long, device=device).reshape(-1)
        ptr = torch.zeros(n_atoms.numel() + 1, dtype=torch.long, device=n_atoms.device)
        ptr[1:] = torch.cumsum(n_atoms, 0)
        index = torch.repeat_interleave(
            torch.arange(n_atoms.numel(), device=n_atoms.device), n_atoms
        )
        return cls(n_atoms=n_atoms, ptr=ptr, index=index)

    @property
    def size(self) -> int:
        """Number of samples ``B``."""
        return self.n_atoms.numel()

    @property
    def total(self) -> int:
        """Number of atoms over all samples, ``ΣN``."""
        return self.index.numel()


@dataclass
class CollatedTerm:
    """The terms of one collation group over a batch, with indices into the batch's flat particles.

    ``indices`` and ``pairs`` are offset to global particle indices; ``params`` are concatenated;
    ``particle`` tensors are ``(ΣN, ...)`` over the whole batch, zero for particles of samples
    without this group. ``term_batch`` is the ``(M,)`` sample of each term, ``samples`` the sorted
    samples that have the group and ``particle_batch`` the ``(ΣN,)`` sample of each particle.

    ``cache`` memoises position-independent data of this group (pair lists, exclusion masks); its kernel
    fills it on first use (through ``cached`` or under ``plain_tensors``) and every later evaluation of this
    ``CollatedSystem`` reads it, under ``torch.no_grad`` and ``torch.inference_mode`` alike. It belongs to
    the one ``collate`` call that made the term, is not part of the collation key and not compared.

    ``labels`` maps each member's ``TermLabel`` to the sorted ``(S,)`` samples that carry it (an
    unlabelled term gets ``TermLabel(-1, kernel, <group name>, 0)``); members of one group share its
    constants but may come from different force positions, which ``energy_terms`` reports apart.

    ``dtype`` is the floating dtype ``collate`` gave the group's ``particle`` and ``params`` tensors, set
    even when it has none; a pair kernel casts its distances to it (mixed precision,
    ``collate(pair_dtype=...)``)."""

    kernel: str
    key: str
    indices: dict[str, Tensor]
    params: dict[str, Tensor]
    particle: dict[str, Tensor]
    pairs: dict[str, Tensor]
    meta: dict[str, Any]
    term_batch: Tensor
    samples: Tensor
    particle_batch: Tensor
    dtype: torch.dtype = torch.float64
    labels: dict[TermLabel, Tensor] = field(default_factory=dict, compare=False)
    cache: dict[str, Any] = field(default_factory=dict, repr=False, compare=False)


@dataclass
class CollatedSystem:
    """A batch of ``SystemSpec``s ready for ``native.energy.energy``.

    :param input: Layout of the positions a caller passes.
    :param particles: Layout of the systems' particles.
    :param source: ``(ΣN_particles,)`` flat input atom of each particle, ``-1`` for a virtual
        site; ``None`` when every particle is its input atom.
    :param groups: Collation group name to ``(kernel name, CollatedTerm)``.
    :param virtual_sites: Every spec's virtual sites in one dict (``native.virtual_sites``) with
        indices into the flat particles, or ``None`` when no spec has any."""

    input: Batch
    particles: Batch
    source: Tensor | None
    groups: dict[str, tuple[str, CollatedTerm]]
    virtual_sites: dict[str, Tensor] | None = field(default=None)


PAIR_KERNELS: frozenset[str] = frozenset(
    {"nonbonded", "custom_nonbonded", "custom_gb", "custom_hbond"}
)
"""The kernels whose parameters ``collate(pair_dtype=...)`` casts (the pair-summing ones; the names are
their modules' ``KERNEL``, spelled here since ``batch`` cannot import the kernels)."""


def _cast(tensor: Tensor, device: torch.device | str | None, dtype: torch.dtype) -> Tensor:
    """Move ``tensor`` to ``device``, giving floating tensors ``dtype`` and keeping integer ones."""
    target = dtype if tensor.is_floating_point() else tensor.dtype
    return tensor.to(device=device, dtype=target)


def _check_counts(term: TermSpec) -> int:
    """Return the term count ``M``, checking ``indices`` and ``params`` agree on it."""
    m = term.n_terms
    for name, tensor in term.indices.items():
        if tensor.dim() != 2 or tensor.shape[1] != m:
            raise ValueError(
                f"term {term.key!r}: indices {name!r} has shape {tuple(tensor.shape)}, want (k, {m})"
            )
    for name, tensor in term.params.items():
        if tensor.shape[0] != m:
            raise ValueError(
                f"term {term.key!r}: params {name!r} has {tensor.shape[0]} rows, want {m}"
            )
    return m


def collate(
    specs: Sequence[SystemSpec],
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float64,
    pair_dtype: torch.dtype | None = None,
) -> CollatedSystem:
    """Batch ``specs`` into one ``CollatedSystem``.

    Terms with equal ``key`` are concatenated across systems; a key that occurs twice in one
    system gives a second group (``<key>#1``), so per-particle data never collides.

    :param dtype: Floating dtype of every parameter; integer tensors keep theirs.
    :param pair_dtype: Floating dtype of the ``particle`` and ``params`` tensors of the groups in
        ``PAIR_KERNELS`` (mixed precision: the pair kernels evaluate in it from distances in the
        positions' dtype), or ``None`` to give them ``dtype``. ``meta`` tables follow the parameters'
        dtype at evaluation."""
    if not specs:
        raise ValueError("collate needs at least one SystemSpec")
    inputs = Batch.from_counts([s.n_input for s in specs], device=device)
    particles = Batch.from_counts([s.n_particles for s in specs], device=device)
    p_ptr, i_ptr = particles.ptr.tolist(), inputs.ptr.tolist()

    source = None
    if any(s.source is not None or s.n_input != s.n_particles for s in specs):
        parts = []
        for b, s in enumerate(specs):
            if s.source is None:
                if s.n_input != s.n_particles:
                    raise ValueError(
                        f"spec {b}: n_input {s.n_input} != n_particles {s.n_particles} needs a source"
                    )
                local = torch.arange(s.n_particles, dtype=torch.long)
            else:
                local = s.source.to(dtype=torch.long, device="cpu").reshape(-1)
                if local.numel() != s.n_particles:
                    raise ValueError(
                        f"spec {b}: source has {local.numel()} entries for {s.n_particles} particles"
                    )
            parts.append(torch.where(local >= 0, local + i_ptr[b], local))
        source = torch.cat(parts).to(device)

    # Group name -> list of (sample, term), in sample order.
    members: dict[str, list[tuple[int, TermSpec]]] = {}
    for b, s in enumerate(specs):
        seen: dict[str, int] = {}
        for term in s.terms:
            n = seen.get(term.key, 0)
            seen[term.key] = n + 1
            members.setdefault(term.key if n == 0 else f"{term.key}#{n}", []).append((b, term))

    groups = {
        name: (
            entries[0][1].kernel,
            _collate_group(
                name,
                entries,
                p_ptr,
                particles,
                device,
                pair_dtype
                if pair_dtype is not None and entries[0][1].kernel in PAIR_KERNELS
                else dtype,
            ),
        )
        for name, entries in members.items()
    }
    return CollatedSystem(
        input=inputs,
        particles=particles,
        source=source,
        groups=groups,
        virtual_sites=collate_virtual_sites([s.virtual_sites for s in specs], p_ptr, device, dtype),
    )


def _collate_group(
    group: str,
    entries: list[tuple[int, TermSpec]],
    p_ptr: list[int],
    particles: Batch,
    device: torch.device | str | None,
    dtype: torch.dtype,
) -> CollatedTerm:
    """Concatenate group ``group``'s terms, offsetting their indices and pairs by each sample's ``ptr``."""
    first = entries[0][1]
    for _, term in entries:
        if term.kernel != first.kernel:
            raise ValueError(
                f"key {first.key!r} is used by kernels {first.kernel!r} and {term.kernel!r}"
            )
        for attr in ("indices", "params", "particle", "pairs"):
            if getattr(term, attr).keys() != getattr(first, attr).keys():
                raise ValueError(f"terms of key {first.key!r} disagree on their {attr} names")
    counts = [_check_counts(term) for _, term in entries]
    samples = [b for b, _ in entries]

    indices = {
        name: torch.cat(
            [term.indices[name].to(torch.long) + p_ptr[b] for b, term in entries], dim=1
        ).to(device)
        for name in first.indices
    }
    pairs = {
        name: torch.cat(
            [term.pairs[name].to(torch.long).reshape(2, -1) + p_ptr[b] for b, term in entries],
            dim=1,
        ).to(device)
        for name in first.pairs
    }
    params = {
        name: _cast(torch.cat([term.params[name] for _, term in entries]), device, dtype)
        for name in first.params
    }
    particle = {}
    for pname in first.particle:
        ref = first.particle[pname]
        full = torch.zeros((particles.total, *ref.shape[1:]), dtype=ref.dtype)
        for b, term in entries:
            full[p_ptr[b] : p_ptr[b + 1]] = term.particle[pname]
        particle[pname] = _cast(full, device, dtype)
    by_label: dict[TermLabel, list[int]] = {}
    for b, term in entries:
        label = term.label or TermLabel(-1, term.kernel, group, 0)
        by_label.setdefault(label, []).append(b)

    return CollatedTerm(
        kernel=first.kernel,
        key=first.key,
        indices=indices,
        params=params,
        particle=particle,
        pairs=pairs,
        meta=first.meta,
        term_batch=torch.repeat_interleave(
            torch.tensor(samples, dtype=torch.long), torch.tensor(counts, dtype=torch.long)
        ).to(device),
        samples=torch.tensor(sorted(set(samples)), dtype=torch.long, device=device),
        particle_batch=particles.index,
        dtype=dtype,
        labels={
            label: torch.tensor(sorted(set(bs)), dtype=torch.long, device=device)
            for label, bs in by_label.items()
        },
    )


def flatten(pos_padded: Tensor, n_atoms: Sequence[int] | Tensor) -> Tensor:
    """Turn padded ``(B, N_max, 3)`` positions into the flat ``(ΣN, 3)`` layout, dropping padding."""
    n_atoms = torch.as_tensor(n_atoms, dtype=torch.long, device=pos_padded.device).reshape(-1)
    if n_atoms.numel() != pos_padded.shape[0]:
        raise ValueError(f"{n_atoms.numel()} atom counts for {pos_padded.shape[0]} padded samples")
    mask = torch.arange(pos_padded.shape[1], device=pos_padded.device) < n_atoms[:, None]
    return pos_padded[mask]


def unflatten(pos_flat: Tensor, batch: Batch, fill: float = 0.0) -> Tensor:
    """Turn flat ``(ΣN, 3)`` positions into padded ``(B, N_max, 3)``, padding with ``fill``."""
    n_max = int(batch.n_atoms.max()) if batch.size else 0
    local = torch.arange(batch.total, device=pos_flat.device) - batch.ptr[batch.index]
    out = pos_flat.new_full((batch.size, n_max, *pos_flat.shape[1:]), fill)
    return out.index_put((batch.index, local), pos_flat)
