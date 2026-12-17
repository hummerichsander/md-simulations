"""Native torch potentials compiled from an OpenMM ``System``, batched over heterogeneous systems.

``system_spec`` compiles a ``System`` into a ``SystemSpec``, ``collate`` batches specs and
``energy`` evaluates a batch in one pass; ``NativePotential`` binds one spec to a topology. Nothing here imports openmm."""

from md_simulations.torch_potentials.native.batch import (
    Batch,
    CollatedSystem,
    CollatedTerm,
    collate,
    flatten,
    unflatten,
)
from md_simulations.torch_potentials.native.energy import energy
from md_simulations.torch_potentials.native.pairs import pair_list
from md_simulations.torch_potentials.native.potential import NativePotential
from md_simulations.torch_potentials.native.registry import kernel_for, register_kernel
from md_simulations.torch_potentials.native.spec import (
    SystemSpec,
    TermSpec,
    UnsupportedForceError,
    system_spec,
    term_key,
)

__all__ = [
    "Batch",
    "CollatedSystem",
    "CollatedTerm",
    "NativePotential",
    "SystemSpec",
    "TermSpec",
    "UnsupportedForceError",
    "collate",
    "energy",
    "flatten",
    "kernel_for",
    "pair_list",
    "register_kernel",
    "system_spec",
    "term_key",
    "unflatten",
]
