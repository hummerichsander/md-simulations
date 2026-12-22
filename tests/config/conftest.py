from collections.abc import Callable

import pytest

from md_simulations.config.base import SimulationConfig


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
