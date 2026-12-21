from collections.abc import Callable
from pathlib import Path

import pytest
from pydantic import ValidationError

from md_simulations.config import load_config, resolve_data_root
from md_simulations.config.base import AmberConfig, GromacsInputConfig
from md_simulations.workspace import Workspace

from .conftest import SAMPLE_CONFIGS


@pytest.mark.parametrize("engine", sorted(SAMPLE_CONFIGS))
def test_load_dispatches_on_engine(
    engine: str, sample_configs: dict[str, dict], write_yaml: Callable[..., Path]
) -> None:
    """load_config selects the right engine model from the discriminator field."""
    config = load_config(write_yaml(sample_configs[engine]))
    assert config.engine == engine
    assert config.system == "t"
    assert config.output_subdir == "t/run"


def test_data_root_precedence(tmp_path: Path, monkeypatch) -> None:
    """CLI data root wins over MD_DATA_ROOT and the config value."""
    config = AmberConfig(system="t", output_subdir="t/run", input_pdb="a.pdb")
    monkeypatch.setenv("MD_DATA_ROOT", str(tmp_path / "env"))
    assert resolve_data_root(config, str(tmp_path / "cli")) == tmp_path / "cli"
    assert resolve_data_root(config, None) == tmp_path / "env"


def test_data_root_workspace_between_env_and_config(tmp_path: Path, monkeypatch) -> None:
    """The workspace data root sits below MD_DATA_ROOT and above the config value."""
    config = AmberConfig(
        system="t", output_subdir="t/run", input_pdb="a.pdb", data_root=str(tmp_path / "cfg")
    )
    workspace = Workspace(root=tmp_path, data_root="data")
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    assert resolve_data_root(config, None, workspace) == tmp_path / "data"
    assert resolve_data_root(config, None) == tmp_path / "cfg"
    monkeypatch.setenv("MD_DATA_ROOT", str(tmp_path / "env"))
    assert resolve_data_root(config, None, workspace) == tmp_path / "env"
    assert resolve_data_root(config, str(tmp_path / "cli"), workspace) == tmp_path / "cli"


def test_data_root_error_names_workspace(monkeypatch) -> None:
    """With no source at all the error mentions md-workspace.yaml."""
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    config = AmberConfig(system="t", output_subdir="t/run", input_pdb="a.pdb")
    with pytest.raises(ValueError, match="md-workspace.yaml"):
        resolve_data_root(config)


def test_output_dir_resolution(tmp_path: Path) -> None:
    """output_dir joins the data root with the config's output_subdir."""
    config = AmberConfig(system="t", output_subdir="t/run", input_pdb="a.pdb")
    assert config.output_dir(tmp_path) == tmp_path / "t" / "run"


def test_constraints_defaults_to_hbonds() -> None:
    """The constraints scheme defaults to the value every shipped trajectory used."""
    config = AmberConfig(system="t", output_subdir="t/run", input_pdb="a.pdb")
    assert config.constraints == "hbonds"


@pytest.mark.parametrize("kind", ["hbonds", "allbonds", "none"])
def test_constraints_round_trips(
    kind: str, sample_configs: dict[str, dict], write_yaml: Callable[..., Path]
) -> None:
    """Every accepted constraints scheme survives a YAML round-trip, with none quoted so YAML cannot read it as null."""
    payload = sample_configs["amber"] | {"constraints": kind}
    assert load_config(write_yaml(payload)).constraints == kind


def test_constraints_rejects_an_unknown_scheme(
    sample_configs: dict[str, dict], write_yaml: Callable[..., Path]
) -> None:
    """A misspelled constraints scheme fails at load rather than silently at build time."""
    payload = sample_configs["amber"] | {"constraints": "hangles"}
    with pytest.raises(ValidationError):
        load_config(write_yaml(payload))


def test_beamtime_key_rejected(
    sample_configs: dict[str, dict], write_yaml: Callable[..., Path]
) -> None:
    """The old ``beamtime:`` block fails validation and points at ``tracking:``."""
    payload = sample_configs["amber"] | {"beamtime": {"group": "g"}}
    with pytest.raises(ValidationError, match="now tracking"):
        load_config(write_yaml(payload))


FIXTURES = Path(__file__).resolve().parent / "fixtures"


def test_fixture_config_loads() -> None:
    """The vendored trp-cage CGSchNet config parses offline and matches the engine, replica and bead counts the regression tests assume."""
    config = load_config(FIXTURES / "trpcage-cgschnet.yaml")
    assert config.engine == "cgschnet"
    assert config.input_pdb == "pdbs/2JOF_5B-CG.pdb"
    assert config.model_energy_unit == "kcal/mol"
    assert config.n_replicas == 10
    pdb = (FIXTURES / "2JOF_5B-CG.pdb").read_text().splitlines()
    assert sum(line.startswith(("ATOM", "HETATM")) for line in pdb) == 97


_SECTIONS = ["Provenance", "System", "Ensemble & integrator", "Nonbonded", "Production"]


@pytest.mark.parametrize("engine", sorted(SAMPLE_CONFIGS))
def test_summary_sections_cover_every_engine(engine: str, write_yaml, sample_configs) -> None:
    """Every config names the same summary sections, with None (not an empty string) for rows that do not apply."""
    config = load_config(write_yaml(sample_configs[engine]))
    sections = config.summary_sections()
    assert list(sections) == _SECTIONS
    assert ("Engine", engine) in sections["Provenance"]
    assert all(value != "" for rows in sections.values() for _, value in rows)


def test_summary_sections_name_each_engines_own_fields() -> None:
    """Engine-specific rows come from the config that owns the field."""

    def rows(config, section: str) -> dict:
        return dict(config.summary_sections()[section])

    amber = AmberConfig(system="t", output_subdir="t/run", input_pdb="a.pdb", salt_conc=0.15)
    assert rows(amber, "System")["Water model"] == "tip3p"
    assert rows(amber, "System")["Salt concentration"] == "0.15 mol/L"
    implicit = amber.model_copy(update={"implicit_solvent": True})
    system = rows(implicit, "System")
    assert system["Water model"] is None and system["Solvent padding"] is None
    assert system["Implicit solvent"] == "yes (GB)"
    gromacs = GromacsInputConfig(
        system="t", output_subdir="t/run", input_gro="a.gro", input_top="a.top"
    )
    assert rows(gromacs, "Nonbonded") == {"Switch distance": "0.9 nm"}
    assert rows(amber, "Nonbonded") == {}


def test_input_paths_report_set_fields_with_their_kind(write_yaml, sample_configs) -> None:
    """``input_paths`` lists the path fields a config sets, as files or directories."""
    cfg = {**sample_configs["gromacs_native"], "index": "n.ndx"}
    assert load_config(write_yaml(cfg)).input_paths() == {
        "input_gro": ("a.gro", "file"),
        "top": ("a.top", "file"),
        "mdp": ("m.mdp", "file"),
        "index": ("n.ndx", "file"),
    }
    martini = load_config(write_yaml({**sample_configs["martini"], "include_dir": "inc"}))
    assert martini.input_paths()["include_dir"] == ("inc", "dir")
    awsem = load_config(write_yaml({**sample_configs["awsem"], "parameters_dir": "prm"}))
    assert awsem.input_paths() == {"input_pdb": ("a.pdb", "file"), "parameters_dir": ("prm", "dir")}


def test_unset_optional_input(write_yaml, sample_configs) -> None:
    """An optional path field left unset is not an input."""
    assert "index" not in load_config(write_yaml(sample_configs["gromacs_native"])).input_paths()
    assert "parameters_dir" not in load_config(write_yaml(sample_configs["awsem"])).input_paths()
