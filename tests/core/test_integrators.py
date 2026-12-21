import openmm
import openmm.unit as unit
import pytest

from md_simulations.core.integrators import create_integrator


@pytest.mark.parametrize(
    ("kind", "cls"),
    [("langevin", openmm.LangevinIntegrator), ("langevin_middle", openmm.LangevinMiddleIntegrator)],
)
def test_each_kind_maps_to_its_openmm_class(kind: str, cls: type) -> None:
    """The kind names select the integrator class they are documented to."""
    assert type(create_integrator(300.0, 1.0, 0.002, kind=kind)) is cls  # type: ignore[arg-type]


def test_the_default_kind_is_plain_langevin() -> None:
    """Without a kind the integrator is the plain Langevin one, not the middle scheme."""
    assert type(create_integrator(300.0, 1.0, 0.002)) is openmm.LangevinIntegrator


def test_arguments_arrive_in_kelvin_per_picosecond_and_picoseconds() -> None:
    """Temperature in K, friction in 1/ps and timestep in ps reach OpenMM unchanged."""
    integrator = create_integrator(310.0, 2.5, 0.004)
    assert integrator.getTemperature().value_in_unit(unit.kelvin) == 310.0
    assert integrator.getFriction().value_in_unit(unit.picosecond**-1) == 2.5
    assert integrator.getStepSize().value_in_unit(unit.picosecond) == 0.004


def test_an_unknown_kind_raises() -> None:
    """A kind outside the two names is an error rather than a silent ``None``."""
    with pytest.raises(ValueError, match="unknown integrator kind"):
        create_integrator(300.0, 1.0, 0.002, kind="verlet")  # type: ignore[arg-type]
