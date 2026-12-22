import json
import os
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter

from md_simulations.config.base import SimulationConfig

# Minimal, self-contained config payloads (one per engine). Tests build configs
# from these fixtures rather than depending on the shipped configs/ files.
SAMPLE_CONFIGS: dict[str, dict] = {
    "amber": {
        "engine": "amber",
        "system": "t",
        "output_subdir": "t/run",
        "input_pdb": "a.pdb",
    },
    "pure_liquid": {
        "engine": "pure_liquid",
        "system": "t",
        "output_subdir": "t/run",
        "input_pdb": "a.pdb",
    },
    "martini": {
        "engine": "martini",
        "system": "t",
        "output_subdir": "t/run",
        "input_gro": "a.gro",
        "top": "a.top",
    },
    "gromacs_input": {
        "engine": "gromacs_input",
        "system": "t",
        "output_subdir": "t/run",
        "input_gro": "a.gro",
        "input_top": "a.top",
    },
    "awsem": {
        "engine": "awsem",
        "system": "t",
        "output_subdir": "t/run",
        "input_pdb": "a.pdb",
    },
    "cgschnet": {
        "engine": "cgschnet",
        "system": "t",
        "output_subdir": "t/run",
        "input_pdb": "cg.pdb",
        "model_file": "m.pt",
        "configurations_file": "c.pt",
    },
    "gromacs_native": {
        "engine": "gromacs_native",
        "system": "t",
        "output_subdir": "t/run",
        "input_gro": "a.gro",
        "top": "a.top",
        "mdp": "m.mdp",
    },
}


@pytest.fixture
def sample_configs() -> dict[str, dict]:
    """Return per-engine sample config payloads (deep-copied per test)."""
    return {k: dict(v) for k, v in SAMPLE_CONFIGS.items()}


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
def write_yaml(tmp_path: Path) -> Callable[[dict, str], Path]:
    """Return a factory that serialises a config dict to a YAML file.

    :return: ``write(data, name="config.yaml") -> Path`` helper."""

    def _write(data: dict, name: str = "config.yaml") -> Path:
        path = tmp_path / name
        path.write_text(yaml.safe_dump(data))
        return path

    return _write


@pytest.fixture
def cg_mapping_file(tmp_path: Path) -> Path:
    """Write a tiny CGSchNet slicing-map JSON and return its path."""
    path = tmp_path / "mapping.json"
    path.write_text(json.dumps({"beads": [["ALA", "CA", 1], ["GLY", "CA", 8]]}))
    return path


@pytest.fixture(scope="session")
def data_root() -> Path:
    """The simulation data root for tests that read real data, or skip without one.

    ``MD_DATA_ROOT`` is the only source: the package holds no data of its own and must
    never default a root, so the tests that need one skip without it."""
    if env := os.environ.get("MD_DATA_ROOT"):
        return Path(env).expanduser()
    pytest.skip("needs MD_DATA_ROOT")


@pytest.fixture(scope="session")
def ala3_pdb() -> str:
    """The ALA tripeptide, heavy atoms only; ``addHydrogens`` fills in the rest.

    :return: PDB text, written out because the repo keeps no PDB files."""
    return """ATOM      1  N   ALA A   1      -0.677   1.230  -0.491  1.00  0.00           N
ATOM      2  CA  ALA A   1      -0.001   0.000   0.000  1.00  0.00           C
ATOM      3  CB  ALA A   1      -0.523  -1.239  -0.503  1.00  0.00           C
ATOM      4  C   ALA A   1       1.499   0.000   0.000  1.00  0.00           C
ATOM      5  O   ALA A   1       2.100   1.055   0.000  1.00  0.00           O
ATOM      6  N   ALA A   2       2.130  -1.171   0.000  1.00  0.00           N
ATOM      7  CA  ALA A   2       3.570  -1.322   0.000  1.00  0.00           C
ATOM      8  CB  ALA A   2       4.077  -2.128  -1.190  1.00  0.00           C
ATOM      9  C   ALA A   2       3.983  -2.007   1.295  1.00  0.00           C
ATOM     10  O   ALA A   2       3.184  -2.740   1.884  1.00  0.00           O
ATOM     11  N   ALA A   3       5.207  -1.782   1.752  1.00  0.00           N
ATOM     12  CA  ALA A   3       5.755  -2.365   2.965  1.00  0.00           C
ATOM     13  CB  ALA A   3       7.185  -1.899   3.212  1.00  0.00           C
ATOM     14  C   ALA A   3       5.694  -3.888   2.905  1.00  0.00           C
ATOM     15  O   ALA A   3       6.048  -4.491   1.891  1.00  0.00           O
ATOM     16  OXT ALA A   3       5.262  -4.492   3.899  1.00  0.00           O
END
"""
