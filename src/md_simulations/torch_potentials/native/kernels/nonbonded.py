"""``NonbondedForce`` without a cutoff: Coulomb plus Lennard-Jones over all pairs of a sample.

Normal pairs are every pair of a sample minus all exception pairs (``pair_list(exclude=...)``);
each exception *replaces* its pair with its own ``chargeProd``, ``sigma`` and ``epsilon``, so it is
an indexed term. Exceptions with ``chargeProd = epsilon = 0`` are exclusions and make no term, but
their pair is still dropped from the all-pairs sum. Lorentz-Berthelot combining: ``sigma = (si + sj) / 2``,
``epsilon = sqrt(ei ej)``. Only ``NoCutoff`` is supported here; a cutoff method raises
``UnsupportedForceError``."""

from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.pairs import pair_list
from md_simulations.torch_potentials.native.spec import (
    TermSpec,
    UnsupportedForceError,
    term_key,
)
from md_simulations.units import ONE_4PI_EPS0

FORCE_CLASSES: tuple[str, ...] = ("NonbondedForce",)
KERNEL = "nonbonded"
_METHODS = {
    0: "NoCutoff",
    1: "CutoffNonPeriodic",
    2: "CutoffPeriodic",
    3: "Ewald",
    4: "PME",
    5: "LJPME",
}


def _value(quantity: Any) -> float:
    """Float of an OpenMM ``Quantity`` (already e, nm or kJ/mol) or a plain number, by duck typing."""
    return float(
        quantity.value_in_unit(quantity.unit) if hasattr(quantity, "value_in_unit") else quantity
    )


def from_force(force: Any, system: Any) -> list[TermSpec]:
    """Compile one ``NonbondedForce`` into a single term: per-particle charge, sigma and epsilon,
    the non-zero exceptions as indexed terms, and every exception pair for the all-pairs exclusion.

    :raises UnsupportedForceError: for a cutoff or periodic method, or parameter offsets."""
    method = int(force.getNonbondedMethod())
    if method != 0:
        raise UnsupportedForceError(
            f"NonbondedForce with nonbondedMethod {_METHODS.get(method, method)} is not supported "
            "(only NoCutoff)"
        )
    if force.getNumParticleParameterOffsets() or force.getNumExceptionParameterOffsets():
        raise UnsupportedForceError("NonbondedForce with parameter offsets is not supported")

    n = force.getNumParticles()
    table = np.array(
        [[_value(v) for v in force.getParticleParameters(i)] for i in range(n)], dtype=np.float64
    ).reshape(n, 3)
    rows = [force.getExceptionParameters(i) for i in range(force.getNumExceptions())]
    pair_index = np.array([r[:2] for r in rows], dtype=np.int64).reshape(len(rows), 2)
    values = np.array([[_value(v) for v in r[2:]] for r in rows], dtype=np.float64).reshape(-1, 3)
    live = (values[:, 0] != 0.0) | (values[:, 2] != 0.0)  # chargeProd = epsilon = 0 is an exclusion

    meta = {"form": "nonbonded", "method": "NoCutoff"}
    return [
        TermSpec(
            kernel=KERNEL,
            key=term_key(KERNEL, meta),
            indices={"atoms": torch.as_tensor(pair_index[live].T.copy(), dtype=torch.long)},
            params={
                "charge_prod": torch.as_tensor(values[live, 0], dtype=torch.float64),
                "sigma": torch.as_tensor(values[live, 1], dtype=torch.float64),
                "epsilon": torch.as_tensor(values[live, 2], dtype=torch.float64),
            },
            particle={
                "charge": torch.as_tensor(table[:, 0], dtype=torch.float64),
                "sigma": torch.as_tensor(table[:, 1], dtype=torch.float64),
                "epsilon": torch.as_tensor(table[:, 2], dtype=torch.float64),
            },
            pairs={"exceptions": torch.as_tensor(pair_index.T.copy(), dtype=torch.long)},
            meta=meta,
        )
    ]


def _pair_energy(r: Tensor, charge_prod: Tensor, sigma: Tensor, epsilon: Tensor) -> Tensor:
    """Coulomb plus 12-6 Lennard-Jones energy of pairs at distance ``r``, kJ/mol."""
    sr6 = (sigma / r) ** 6
    return ONE_4PI_EPS0 * charge_prod / r + 4.0 * epsilon * (sr6 * sr6 - sr6)


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's pairs and exceptions, ``(B,)`` in kJ/mol."""
    q, s, e = (term.particle[name] for name in ("charge", "sigma", "epsilon"))
    i, j = pair_list(batch, exclude=term.pairs["exceptions"], samples=term.samples)
    r = torch.linalg.vector_norm(pos[i] - pos[j], dim=-1)
    pair_e = _pair_energy(r, q[i] * q[j], 0.5 * (s[i] + s[j]), torch.sqrt(e[i] * e[j]))
    total = pos.new_zeros(batch.size).index_add(0, term.particle_batch[i], pair_e)

    a, b = term.indices["atoms"]
    p = term.params
    r = torch.linalg.vector_norm(pos[a] - pos[b], dim=-1)
    exc_e = _pair_energy(r, p["charge_prod"], p["sigma"], p["epsilon"])
    return total.index_add(0, term.term_batch, exc_e)
