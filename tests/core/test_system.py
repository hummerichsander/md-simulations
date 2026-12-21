import numpy as np
import openmm
import openmm.unit as unit
import pytest

from md_simulations.core.system import BuiltSystem


def test_the_simulation_carries_the_arguments_it_was_built_from(argon_system: BuiltSystem) -> None:
    """Integrator class, temperature, friction, timestep, seed and platform are what was asked."""
    simulation = argon_system.simulation(
        310.0, friction=2.0, timestep=0.001, integrator="langevin", seed=7, platform="Reference"
    )
    integrator = simulation.integrator

    assert isinstance(integrator, openmm.LangevinIntegrator)
    assert integrator.getTemperature().value_in_unit(unit.kelvin) == 310.0
    assert integrator.getFriction().value_in_unit(unit.picosecond**-1) == 2.0
    assert integrator.getStepSize().value_in_unit(unit.picosecond) == 0.001
    assert integrator.getRandomNumberSeed() == 7
    assert simulation.context.getPlatform().getName() == "Reference"


def test_the_default_integrator_is_the_middle_scheme(argon_system: BuiltSystem) -> None:
    """Without an ``integrator`` the simulation uses ``LangevinMiddleIntegrator``."""
    simulation = argon_system.simulation(300.0, friction=1.0, timestep=0.002, platform="Reference")
    assert isinstance(simulation.integrator, openmm.LangevinMiddleIntegrator)


def test_positions_and_box_are_set_on_the_context(argon_system: BuiltSystem) -> None:
    """The context starts at the built positions inside the built box."""
    simulation = argon_system.simulation(300.0, friction=1.0, timestep=0.002, platform="Reference")
    state = simulation.context.getState(getPositions=True)

    positions = state.getPositions(asNumpy=True).value_in_unit(unit.nanometer)
    assert np.array_equal(positions, np.array(argon_system.positions.value_in_unit(unit.nanometer)))
    box = state.getPeriodicBoxVectors(asNumpy=True).value_in_unit(unit.nanometer)
    assert np.array_equal(box, np.array(argon_system.box_vectors.value_in_unit(unit.nanometer)))


def test_equal_seeds_give_equal_trajectories(argon_system: BuiltSystem) -> None:
    """Two simulations seeded alike and started from alike velocities end at the same positions."""
    ends = []
    for _ in range(2):  # one after the other: the Reference platform shares one RNG
        simulation = argon_system.simulation(
            300.0, friction=1.0, timestep=0.002, seed=7, platform="Reference"
        )
        simulation.context.setVelocitiesToTemperature(300.0, 1)
        simulation.step(5)
        state = simulation.context.getState(getPositions=True)
        ends.append(state.getPositions(asNumpy=True).value_in_unit(unit.nanometer))

    assert np.array_equal(ends[0], ends[1])


def test_an_unknown_platform_raises(argon_system: BuiltSystem) -> None:
    """A platform name OpenMM does not know is an error naming it."""
    with pytest.raises(openmm.OpenMMException, match="NoSuchPlatform"):
        argon_system.simulation(300.0, friction=1.0, timestep=0.002, platform="NoSuchPlatform")
