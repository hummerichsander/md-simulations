"""The exact density of a trajectory whose constrained bonds were redrawn by ``resample_h_bonds``.

Free atoms are slid along their bond to ``d ~ N(r0, sigma^2)``; with ``pi`` sliding them back,
``-log p(x) = beta U(pi(x)) + sum_bonds [ (d - r0)^2 / (2 sigma^2) + 2 log d ] + const`` for the
unconstrained potential ``U``. :class:`ResampledBondPotential` returns ``kT`` times that, in
kJ/mol, without the mass-metric (Fixman) factor of the constrained dynamics."""

from collections.abc import Callable
from pathlib import Path

import mdtraj as md
import numpy as np
import torch
from torch import Tensor

from md_simulations.config import load_config, resolve_data_root
from md_simulations.config.base import SimulationConfig
from md_simulations.torch_potentials.build import build_potential
from md_simulations.units import R_KJMOL

BOLTZMANN = R_KJMOL  # kJ/mol/K


class ResampledBondPotential:
    """A potential, scored at constrained bond lengths, plus the resampler's bond-length density."""

    def __init__(
        self,
        potential: Callable[..., Tensor],
        movers: np.ndarray,
        anchors: np.ndarray,
        r0: np.ndarray,
        sigma: np.ndarray,
        temperature: float,
    ) -> None:
        """Wrap an unconstrained potential (nm in, kJ/mol out) with the resampled bonds' density.

        ``r0`` and ``sigma`` are per-bond lengths and widths in nm; ``temperature`` is in K."""
        self.potential = potential
        self.movers = torch.as_tensor(movers, dtype=torch.long)
        self.anchors = torch.as_tensor(anchors, dtype=torch.long)
        self.r0 = torch.as_tensor(r0)
        self.sigma = torch.as_tensor(sigma)
        self.kT = BOLTZMANN * temperature

    def __call__(
        self,
        positions: Tensor,
        unitcell_lengths: Tensor | None = None,
        unitcell_angles: Tensor | None = None,
    ) -> Tensor:
        """Return ``-kT log p`` of the resampled ensemble, up to a constant.

        :param positions: ``(N, 3)`` or ``(F, N, 3)`` positions in nm.
        :return: Energy in kJ/mol, a scalar or ``(F,)``, differentiable w.r.t. ``positions``."""
        r0 = self.r0.to(positions)
        sigma = self.sigma.to(positions)

        # molecules are whole, as in the resampler, so the bond axis needs no minimum image.
        axis = positions[..., self.movers, :] - positions[..., self.anchors, :]
        d = axis.norm(dim=-1)
        projected = positions.clone()
        projected[..., self.movers, :] = (
            positions[..., self.anchors, :] + (r0 / d)[..., None] * axis
        )

        bonds = (((d - r0) / sigma) ** 2 / 2 + 2 * torch.log(d)).sum(-1)
        u = self.potential(projected, unitcell_lengths, unitcell_angles)

        return u + self.kT * bonds


def build_resampled_bond_potential(
    topology: md.Topology,
    config: SimulationConfig | str | Path,
    data_root: str | Path | None = None,
    *,
    constrained_as: str = "hbonds",
    platform: str | None = None,
    quiet: bool = True,
) -> ResampledBondPotential:
    """Build the resampled ensemble's potential from the unconstrained config the draw used.

    The bond set, ``r0`` and ``sigma`` come from the same call the resampler makes, so the density
    matches the draw exactly.

    :param config: The ``constraints: none`` config the trajectory was resampled with, or the
        path of its YAML file.
    :param platform: OpenMM platform name, or ``None`` for the default."""
    from md_simulations.engines.constraints import constrained_bond_parameters

    config = load_config(config) if isinstance(config, (str, Path)) else config
    root = resolve_data_root(config, None if data_root is None else str(data_root))
    movers, anchors, r0, sigma = constrained_bond_parameters(config, root, constrained_as)
    potential = build_potential(topology, config, root, platform=platform, quiet=quiet)

    return ResampledBondPotential(potential, movers, anchors, r0, sigma, config.temperature)
