from dataclasses import dataclass
from typing import Literal

import openmm
import openmm.app as app

from md_simulations.core.integrators import create_integrator


@dataclass
class BuiltSystem:
    """The pieces an OpenMM engine produces before simulation starts.

    :param box_vectors: Periodic box vectors to set on the context, if any (needed for GRO systems)."""

    topology: app.Topology
    system: openmm.System
    positions: object
    box_vectors: object | None = None

    def simulation(
        self,
        temperature: float,
        *,
        friction: float,
        timestep: float,
        integrator: Literal["langevin", "langevin_middle"] = "langevin_middle",
        seed: int | None = None,
        platform: str | None = None,
    ) -> app.Simulation:
        """Build a Langevin simulation of this system with its positions and box set.

        :param temperature: In K.
        :param friction: In ps⁻¹.
        :param timestep: In ps.
        :param seed: The integrator's random seed; OpenMM picks one when omitted.
        :param platform: An OpenMM platform name; OpenMM's default choice when omitted."""
        langevin = create_integrator(temperature, friction, timestep, kind=integrator)
        if seed is not None:
            langevin.setRandomNumberSeed(seed)
        if platform is None:
            simulation = app.Simulation(self.topology, self.system, langevin)
        else:
            simulation = app.Simulation(
                self.topology, self.system, langevin, openmm.Platform.getPlatformByName(platform)
            )
        simulation.context.setPositions(self.positions)
        if self.box_vectors is not None:
            simulation.context.setPeriodicBoxVectors(*self.box_vectors)
        return simulation
