"""Compiled form of an OpenMM ``System``: per-system term specs that ``collate`` batches.

An OpenMM ``System`` is read by duck typing (``getForces``, ``getNumParticles``, ...), so this
module imports no openmm. Tensors in a spec are float64 or long and live on the CPU."""

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from torch import Tensor


class UnsupportedForceError(ValueError):
    """An OpenMM force, or a system property, that the native path has no kernel for."""


@dataclass(frozen=True)
class TermLabel:
    """The OpenMM force a term came from: its position in ``System.getForces()``, class, name and force group.

    ``str(label)`` is ``"<index>:<kind>"``, plus ``":<name>"`` when the force's name differs from its
    class; it keys ``energy_terms``. The label is never part of a term's collation key."""

    index: int
    kind: str
    name: str
    group: int

    def __str__(self) -> str:
        text = f"{self.index}:{self.kind}"
        return text if self.name == self.kind else f"{text}:{self.name}"


@dataclass
class TermSpec:
    """One force's terms in one system, in the shape its kernel's ``energy`` reads.

    ``indices`` are ``(k, M)`` local particle indices, ``params`` ``(M, ...)`` per term,
    ``particle`` ``(N, ...)`` per particle and ``pairs`` ``(2, E)`` local particle pairs;
    ``meta`` holds the per-force constants that ``key`` hashes. ``label`` names the OpenMM force
    the term came from (``system_spec`` sets it) and is not hashed."""

    kernel: str
    key: str
    indices: dict[str, Tensor] = field(default_factory=dict)
    params: dict[str, Tensor] = field(default_factory=dict)
    particle: dict[str, Tensor] = field(default_factory=dict)
    pairs: dict[str, Tensor] = field(default_factory=dict)
    meta: dict[str, Any] = field(default_factory=dict)
    label: TermLabel | None = None

    @property
    def n_terms(self) -> int:
        """Number of terms ``M``, read from ``indices`` or else ``params`` (0 if it has neither)."""
        for tensor in self.indices.values():
            return int(tensor.shape[1])
        for tensor in self.params.values():
            return int(tensor.shape[0])
        return 0


@dataclass
class SystemSpec:
    """Every term of one system, plus the map from input atoms to its particles.

    :param n_particles: Particles of the ``System``, virtual sites included.
    :param n_input: Atoms in the positions a caller passes.
    :param source: ``(n_particles,)`` input atom of each particle, ``-1`` for a virtual site;
        ``None`` means particle ``i`` is input atom ``i``.
    :param virtual_sites: Placement data of the virtual sites (``native.virtual_sites``: ``index``,
        ``parents``, ``weights``), ``None`` for a system without any."""

    n_particles: int
    n_input: int
    terms: list[TermSpec] = field(default_factory=list)
    source: Tensor | None = None
    virtual_sites: dict[str, Any] | None = None


def _canonical(value: Any) -> Any:
    """Turn ``value`` into plain JSON data, arrays and tensors by dtype, shape and a digest of their bytes."""
    if isinstance(value, Tensor):
        value = value.detach().cpu().numpy()
    if isinstance(value, np.ndarray):
        data = np.ascontiguousarray(value)
        digest = hashlib.sha256(data.tobytes()).hexdigest()
        return {"__array__": [str(data.dtype), list(data.shape), digest]}
    if isinstance(value, dict):
        return {str(k): _canonical(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(v) for v in value]
    if isinstance(value, np.generic):
        return _canonical(value.item())  # np.float64 is a float: hash it like one
    if isinstance(value, float):
        return repr(value)  # exact, and JSON cannot hold nan or inf
    return value


def term_key(kernel: str, meta: dict[str, Any]) -> str:
    """Collation key of a term: the kernel name plus a deterministic hash of its per-force constants."""
    text = json.dumps(_canonical(meta), sort_keys=True, separators=(",", ":"))
    return f"{kernel}:{hashlib.sha256(text.encode()).hexdigest()[:16]}"


def system_spec(system: Any) -> SystemSpec:
    """Compile a non-periodic OpenMM ``System`` into a ``SystemSpec``, one kernel call per force.

    :raises UnsupportedForceError: for a force without a kernel (naming its class), a periodic
        system or a virtual site that is not an average of real particles."""
    # Local imports: both modules import this one for UnsupportedForceError.
    from md_simulations.torch_potentials.native.registry import kernel_for
    from md_simulations.torch_potentials.native.virtual_sites import virtual_site_data

    forces = list(system.getForces())
    if system.usesPeriodicBoundaryConditions():
        periodic = sorted({type(f).__name__ for f in forces if f.usesPeriodicBoundaryConditions()})
        raise UnsupportedForceError(
            f"periodic systems are not supported (periodic forces: {', '.join(periodic)})"
        )
    n = system.getNumParticles()
    virtual_sites = virtual_site_data(system)

    terms: list[TermSpec] = []
    for i, force in enumerate(forces):
        kind = type(force).__name__
        compiled = kernel_for(kind).from_force(force, system)
        if compiled:  # a force without a term (CMMotionRemover, an empty force) needs no label
            label = TermLabel(i, kind, force.getName(), force.getForceGroup())
            for term in compiled:
                term.label = label
                terms.append(term)
    return SystemSpec(n_particles=n, n_input=n, terms=terms, virtual_sites=virtual_sites)
