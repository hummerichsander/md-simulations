"""Session fixtures of the native torch tests: the OpenMM systems every parity case runs on."""

import pytest


@pytest.fixture(scope="session")
def fixture_systems() -> dict:
    """The fixture systems by name, each a ``FixtureSystem(topology, system, conformers)``.

    Built once per session (and shared with the collection-time parametrisation of
    ``test_parity.py``); skipped when openmm is not installed.

    :return: Name -> ``parity.FixtureSystem``."""
    pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    from .parity import build_fixture_systems

    return build_fixture_systems()
