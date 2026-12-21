import pytest
from pydantic import TypeAdapter, ValidationError

from md_simulations.config.base import AmberConfig, SimulationConfig

from .conftest import SAMPLE_CONFIGS


def _amber(**rex) -> AmberConfig:
    """Build an AMBER config with a replica-exchange block, left to pydantic to validate.

    :param rex: Fields of the block, or ``num_steps``/``output_freq``/``temperature`` overrides."""
    top = {k: rex.pop(k) for k in ("num_steps", "output_freq", "temperature") if k in rex}
    block = dict(exchange_interval=500) | rex
    return AmberConfig(
        system="t",
        output_subdir="t/run",
        input_pdb="a.pdb",
        num_steps=top.get("num_steps", 10_000),
        output_freq=top.get("output_freq", 1_000),
        temperature=top.get("temperature", 330.0),
        replica_exchange=block,
    )


@pytest.mark.parametrize(
    "fields",
    [
        dict(temperatures=[330, 400], t_max=500, n_replicas=3),
        dict(temperatures=[330, 400], n_replicas=3),
        dict(t_max=500),
        dict(),
        dict(temperatures=[330]),
        dict(t_max=500, n_replicas=1),
        dict(temperatures=[330, 330, 400]),
        dict(temperatures=[330, 500, 400]),
        dict(temperatures=[300, 400]),
        dict(t_max=330, n_replicas=3),
        dict(temperatures=[330, 400], exchange_interval=0),
        dict(temperatures=[330, 400], checkpoint_interval=750),
        dict(temperatures=[330, 400], exchange_interval=300),
        dict(temperatures=[330, 400], other_output_freq=700),
        dict(temperatures=[330, 400], num_steps=10_250),
        dict(temperatures=[330, 400], output_freq=750),
    ],
)
def test_invalid_replica_exchange_configs(fields: dict) -> None:
    """Every validation rule rejects its violation."""
    with pytest.raises(ValidationError):
        _amber(**fields)


def test_valid_intervals_are_accepted() -> None:
    """Intervals that divide one another pass, and `other_output_freq` is ignored when unused."""
    ok = _amber(
        temperatures=[330, 400],
        exchange_interval=500,
        other_output_freq=250,
        checkpoint_interval=1000,
        output_freq=250,
    )
    assert ok.replica_exchange.checkpoint_interval == 1000  # type: ignore[union-attr]
    _amber(temperatures=[330, 400], other_output="none", other_output_freq=700)


@pytest.mark.parametrize("engine", ["cgschnet", "gromacs_native"])
def test_non_openmm_engines_reject_replica_exchange(engine: str) -> None:
    """Engines that do not run through the OpenMM path say so."""
    payload = SAMPLE_CONFIGS[engine] | {
        "replica_exchange": {"temperatures": [300, 400], "exchange_interval": 500}
    }
    with pytest.raises(ValidationError, match="not supported by the"):
        TypeAdapter(SimulationConfig).validate_python(payload)


@pytest.mark.parametrize("engine", ["amber", "pure_liquid", "martini", "gromacs_input", "awsem"])
def test_openmm_engines_accept_replica_exchange(engine: str) -> None:
    """Every engine that runs through ``OpenMMEngine.run`` accepts the block."""
    payload = SAMPLE_CONFIGS[engine] | {
        "temperature": 300,
        "num_steps": 1000,
        "replica_exchange": {"temperatures": [300, 400], "exchange_interval": 500},
    }
    assert TypeAdapter(SimulationConfig).validate_python(payload).replica_exchange is not None
