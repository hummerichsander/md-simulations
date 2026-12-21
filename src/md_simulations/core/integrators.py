from typing import Literal

import openmm
import openmm.unit as unit


def create_integrator(
    temperature: float,
    friction: float,
    timestep: float,
    kind: Literal["langevin", "langevin_middle"] = "langevin",
) -> openmm.Integrator:
    """Create a Langevin (NVT) integrator; callers that need NPT add a barostat to the system first.

    :param friction: Langevin friction coefficient in ps⁻¹.
    :param kind: ``"langevin"`` for :class:`openmm.LangevinIntegrator` (default) or
        ``"langevin_middle"`` for :class:`openmm.LangevinMiddleIntegrator` (the GROMACS-input path,
        mimicking GROMACS ``sd``).
    :raises ValueError: If *kind* is neither."""
    T = temperature * unit.kelvin
    gamma = friction / unit.picosecond
    dt = timestep * unit.picoseconds
    match kind:
        case "langevin":
            return openmm.LangevinIntegrator(T, gamma, dt)  # type: ignore[arg-type]
        case "langevin_middle":
            return openmm.LangevinMiddleIntegrator(T, gamma, dt)  # type: ignore[arg-type]
        case _:
            raise ValueError(f"unknown integrator kind {kind!r}")
