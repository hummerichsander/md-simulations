"""Batched BAOAB Langevin dynamics on a differentiable torch potential.

Torch only: this module imports no openmm, unlike ``core/integrators.py``, so a torch-potentials
install can sample without the ``simulate`` extra. ``LangevinBAOAB`` is the class split-flows
ships, taken over with its random draws and arithmetic in the same order."""

import math
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from md_simulations.units import R_KJMOL

if TYPE_CHECKING:
    from md_simulations.torch_potentials import PotentialLike


class LangevinBAOAB:
    """BAOAB Langevin dynamics on a differentiable potential, batched over replicas.

    Units are the ones every potential in this project speaks: nm, ps, amu and kJ/mol, in which
    an acceleration ``F / m`` is already nm/ps^2. The splitting is mlcg's, so a chain driven by a
    ``CGSchNetPotential`` reproduces the dynamics of that model's own ``LangevinSimulation``.

    Constraints are not enforced. An AMBER potential must be built with ``constraints="none"``
    and stepped with a timestep that resolves the X-H bonds: the config default
    (``constraints: hbonds``) leaves their springs out of the potential.

    A potential with a callable ``forces(x)`` (as ``CGSchNetPotential`` has) is asked for its
    forces directly; any other is differentiated by autograd.

    :param potential: Differentiable potential, called as ``potential(x)`` on ``(B, N, 3)``.
    :param masses: Per-particle masses in amu, shape ``(N,)``.
    :param temperature: Absolute temperature in Kelvin.
    :param timestep: Integration step in ps.
    :param friction: Collision rate in 1/ps."""

    def __init__(
        self,
        potential: "PotentialLike",
        masses: Tensor,
        *,
        temperature: float,
        timestep: float,
        friction: float,
    ) -> None:
        self.potential = potential
        self.masses = masses[:, None]
        self.temperature = temperature
        self.timestep = timestep
        self.friction = friction

        self._positions: Tensor | None = None
        self._velocities: Tensor | None = None
        self._forces: Tensor | None = None

    @property
    def positions(self) -> Tensor:
        """Current positions of shape (B, N, 3) in nm."""

        if self._positions is None:
            raise RuntimeError("no state yet; call set_positions first.")
        return self._positions

    @property
    def velocities(self) -> Tensor:
        """Current velocities of shape (B, N, 3) in nm/ps."""

        if self._velocities is None:
            raise RuntimeError("no state yet; call set_positions first.")
        return self._velocities

    def set_positions(self, x: Tensor, randomize_velocities: bool = True) -> None:
        """Place the chain at ``x`` of shape (B, N, 3), discarding the cached force.

        :param randomize_velocities: Draw fresh Maxwell-Boltzmann velocities. An exchange move
            acts on configurations only, so the incoming state's velocities mean nothing."""

        self._positions = x.detach().clone()
        self._forces = None
        if randomize_velocities or self._velocities is None:
            self.randomize_velocities()

    def randomize_velocities(self) -> None:
        """Draw velocities from the Maxwell-Boltzmann distribution at this chain's temperature."""

        scale = (R_KJMOL * self.temperature / self.masses).sqrt()
        self._velocities = scale * torch.randn_like(self.positions)

    def forces(self, x: Tensor) -> Tensor:
        """Return ``-dU/dx`` in kJ/mol/nm at ``x`` of shape (B, N, 3)."""

        with torch.enable_grad():
            if callable(getattr(self.potential, "forces", None)):
                return self.potential.forces(x).detach()
            x = x.detach().requires_grad_(True)
            (gradient,) = torch.autograd.grad(self.potential(x).sum(), x)
        return -gradient.detach()

    def step(self, num_steps: int = 1) -> None:
        """Advance the chain by ``num_steps`` BAOAB steps, one force evaluation each."""

        half = 0.5 * self.timestep
        damping = math.exp(-self.friction * self.timestep)
        kick = (R_KJMOL * self.temperature / self.masses * (1 - damping**2)).sqrt()

        if self._forces is None:
            self._forces = self.forces(self.positions)

        for _ in range(num_steps):
            self._velocities = self._velocities + half * self._forces / self.masses
            self._positions = self._positions + half * self._velocities
            self._velocities = damping * self._velocities + kick * torch.randn_like(
                self._velocities
            )
            self._positions = self._positions + half * self._velocities
            self._forces = self.forces(self._positions)
            self._velocities = self._velocities + half * self._forces / self.masses
