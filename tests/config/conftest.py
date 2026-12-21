from collections.abc import Callable

import pytest
from pydantic import TypeAdapter

from md_simulations.config.base import SimulationConfig


@pytest.fixture
def make_config(sample_configs: dict[str, dict]) -> Callable[..., SimulationConfig]:
    """Return a factory ``make(kind="amber", **fields)`` that validates a sample payload with overrides.

    :param kind: The sample payload to start from, by engine name.
    :return: The validated config of the engine the merged ``engine`` field names."""
    adapter = TypeAdapter(SimulationConfig)

    def make(kind: str = "amber", **fields) -> SimulationConfig:
        return adapter.validate_python(sample_configs[kind] | fields)

    return make


@pytest.fixture
def replica_exchange_config(make_config: Callable[..., SimulationConfig]) -> Callable[..., object]:
    """Return a factory that builds an AMBER config around a replica-exchange block.

    :return: ``make(**block)``; ``num_steps``, ``output_freq`` and ``temperature`` in ``block``
        override the config, and everything else is a field of the block."""

    def make(**block):
        top = {k: block.pop(k) for k in ("num_steps", "output_freq", "temperature") if k in block}
        defaults = {"num_steps": 10_000, "output_freq": 1_000, "temperature": 330.0}
        return make_config(
            "amber", **defaults | top, replica_exchange={"exchange_interval": 500} | block
        )

    return make
