from collections.abc import Callable
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from md_simulations.config import load_config, resolve_data_root
from md_simulations.config.base import SimulationConfig
from md_simulations.workspace import Workspace


def test_load_config_selects_the_engine_model_from_yaml(
    sample_configs: dict[str, dict], write_yaml: Callable[..., Path]
) -> None:
    """Each sample payload written as YAML loads as the config of its ``engine``."""
    for engine, payload in sample_configs.items():
        config = load_config(write_yaml(payload))
        assert (config.engine, config.system, config.output_subdir) == (engine, "t", "t/run")


def test_every_constraint_scheme_survives_a_yaml_round_trip(
    sample_configs: dict[str, dict], write_yaml: Callable[..., Path]
) -> None:
    """``none`` is quoted by the dump, so YAML cannot read the scheme back as null."""
    for kind in ("hbonds", "allbonds", "none"):
        payload = sample_configs["amber"] | {"constraints": kind}
        assert load_config(write_yaml(payload)).constraints == kind


def test_the_data_root_comes_from_the_cli_then_the_environment_then_the_workspace_then_the_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, make_config: Callable[..., SimulationConfig]
) -> None:
    """Each source beats the ones after it."""
    config = make_config(data_root=str(tmp_path / "cfg"))
    workspace = Workspace(root=tmp_path, data_root="data")
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    assert resolve_data_root(config, None) == tmp_path / "cfg"
    assert resolve_data_root(config, None, workspace) == tmp_path / "data"
    monkeypatch.setenv("MD_DATA_ROOT", str(tmp_path / "env"))
    assert resolve_data_root(config, None, workspace) == tmp_path / "env"
    assert resolve_data_root(config, str(tmp_path / "cli"), workspace) == tmp_path / "cli"


def test_a_data_root_nobody_gave_raises_naming_the_workspace_file(
    monkeypatch: pytest.MonkeyPatch, make_config: Callable[..., SimulationConfig]
) -> None:
    """With no source at all the error points at md-workspace.yaml."""
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    with pytest.raises(ValueError, match="md-workspace.yaml"):
        resolve_data_root(make_config())


def test_a_yaml_syntax_error_or_an_invalid_payload_raises(tmp_path: Path) -> None:
    """A broken file raises the YAML error, and a payload that is not a config raises the validation error."""
    broken = tmp_path / "broken.yaml"
    broken.write_text("engine: [amber\n")
    with pytest.raises(yaml.YAMLError):
        load_config(broken)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("just text\n")
    with pytest.raises(ValidationError):
        load_config(scalar)
