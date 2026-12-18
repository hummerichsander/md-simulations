"""``NonbondedForce``: Coulomb plus Lennard-Jones over all pairs of a sample, with or without a cutoff.

Normal pairs are every pair of a sample minus all exception pairs (``pair_list(exclude=...)``);
each exception *replaces* its pair with its own ``chargeProd``, ``sigma`` and ``epsilon``, so it is
an indexed term. Exceptions with ``chargeProd = epsilon = 0`` are exclusions and make no term, but
their pair is still dropped from the all-pairs sum. Lorentz-Berthelot combining: ``sigma = (si + sj) / 2``,
``epsilon = sqrt(ei ej)``.

``NoCutoff`` and ``CutoffNonPeriodic`` are supported. With a cutoff ``r_c`` the normal pairs with
``r < r_c`` get the reaction field ``qq/(4 pi eps0) (1/r + k_rf r^2 - c_rf)`` and, with a switching
distance ``r_s``, the Lennard-Jones term times ``S(x) = 1 - 6x^5 + 15x^4 - 10x^3``,
``x = (r - r_s)/(r_c - r_s)``; pairs beyond ``r_c`` give nothing. Exceptions (and exclusions) keep
plain Coulomb and Lennard-Jones at any distance, as on OpenMM's Reference platform. Periodic
methods raise ``UnsupportedForceError``."""

from typing import Any

import numpy as np
import torch
from torch import Tensor

from md_simulations.torch_potentials.native.batch import Batch, CollatedTerm
from md_simulations.torch_potentials.native.geometry import take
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

    The cutoff, reaction-field dielectric and switching distance (or ``None``) go into ``meta``.

    :raises UnsupportedForceError: for a periodic method or parameter offsets."""
    method = int(force.getNonbondedMethod())
    if method not in (0, 1):
        raise UnsupportedForceError(
            f"NonbondedForce with nonbondedMethod {_METHODS.get(method, method)} is not supported "
            "(only NoCutoff and CutoffNonPeriodic)"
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

    meta: dict[str, Any] = {"form": "nonbonded", "method": _METHODS[method]}
    if method == 1:
        switched = bool(force.getUseSwitchingFunction())
        meta.update(
            cutoff=_value(force.getCutoffDistance()),
            epsilon_rf=float(force.getReactionFieldDielectric()),
            switch=_value(force.getSwitchingDistance()) if switched else None,
        )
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
    """Plain Coulomb plus 12-6 Lennard-Jones energy of pairs at distance ``r``, kJ/mol."""
    sr6 = (sigma / r) ** 6
    return ONE_4PI_EPS0 * charge_prod / r + 4.0 * epsilon * (sr6 * sr6 - sr6)


def _cutoff_pair_energy(
    r: Tensor, charge_prod: Tensor, sigma: Tensor, epsilon: Tensor, meta: dict[str, Any]
) -> Tensor:
    """Reaction-field Coulomb plus (switched) Lennard-Jones of pairs with ``r < cutoff``, kJ/mol."""
    cutoff, eps_rf, switch = meta["cutoff"], meta["epsilon_rf"], meta["switch"]
    k_rf = (eps_rf - 1.0) / (2.0 * eps_rf + 1.0) / cutoff**3
    c_rf = 3.0 * eps_rf / (2.0 * eps_rf + 1.0) / cutoff
    sr6 = (sigma / r) ** 6
    lj = 4.0 * epsilon * (sr6 * sr6 - sr6)
    if switch is not None:
        x = ((r - switch) / (cutoff - switch)).clamp(0.0, 1.0)
        lj = lj * (1.0 + x**3 * (-10.0 + x * (15.0 - 6.0 * x)))
    return ONE_4PI_EPS0 * charge_prod * (1.0 / r + k_rf * r * r - c_rf) + lj


def energy(pos: Tensor, term: CollatedTerm, batch: Batch) -> Tensor:
    """Energy of each sample from this group's pairs and exceptions, ``(B,)`` in kJ/mol.

    Distances are taken in ``pos.dtype`` and cast to the parameters' dtype, the pair energy runs in that
    dtype and is cast back to ``pos.dtype`` before it is summed (mixed precision; every cast is a no-op
    when both are float64)."""
    dtype = term.dtype
    q, s, e = (term.particle[name] for name in ("charge", "sigma", "epsilon"))
    cutoff = term.meta.get("cutoff")
    i, j = pair_list(
        batch,
        exclude=term.pairs["exceptions"],
        samples=term.samples,
        cutoff=cutoff,
        pos=pos,
        cache=term.cache,
    )
    r = torch.linalg.vector_norm(take(pos, i) - take(pos, j), dim=-1).to(dtype)
    qi, qj, si, sj, ei, ej = (take(v, k) for v in (q, s, e) for k in (i, j))
    args = (r, qi * qj, 0.5 * (si + sj), torch.sqrt(ei * ej))
    pair_e = _pair_energy(*args) if cutoff is None else _cutoff_pair_energy(*args, term.meta)
    total = pos.new_zeros(batch.size).index_add(0, term.particle_batch[i], pair_e.to(pos.dtype))

    a, b = term.indices["atoms"]
    p = term.params
    r = torch.linalg.vector_norm(take(pos, a) - take(pos, b), dim=-1).to(dtype)
    exc_e = _pair_energy(r, p["charge_prod"], p["sigma"], p["epsilon"])
    return total.index_add(0, term.term_batch, exc_e.to(pos.dtype))
