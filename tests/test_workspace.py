from pathlib import Path

import pytest
import yaml

from md_simulations.workspace import (
    Site,
    Workspace,
    WorkspaceError,
    WorkspaceNotFound,
    _expand,
    load_workspace,
)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    """Keep the ambient workspace variables out of every test."""
    monkeypatch.delenv("MD_WORKSPACE", raising=False)
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)


def _write(root: Path, **fields) -> Path:
    """Write an ``md-workspace.yaml`` into ``root``."""
    root.mkdir(parents=True, exist_ok=True)
    path = root / "md-workspace.yaml"
    path.write_text(yaml.safe_dump(fields))
    return path


def test_descriptor_is_found_by_walking_up_and_stops_at_the_git_root(tmp_path: Path) -> None:
    """A nested start directory finds the descriptor above it, but not one above the git root."""
    _write(tmp_path, site="outside")
    repo = tmp_path / "repo"
    nested = repo / "a" / "b"
    nested.mkdir(parents=True)
    (repo / ".git").mkdir()
    with pytest.raises(WorkspaceNotFound):
        load_workspace(nested)

    _write(repo, site="inside")
    ws = load_workspace(nested)
    assert (ws.root, ws.site) == (repo.resolve(), "inside")


def test_env_variable_wins_over_the_walk(tmp_path: Path, monkeypatch) -> None:
    """MD_WORKSPACE wins over the walk, as a directory or as the file itself."""
    _write(tmp_path / "near", site="near")
    far = _write(tmp_path / "far", site="far")
    monkeypatch.setenv("MD_WORKSPACE", str(far.parent))
    assert load_workspace(tmp_path / "near").site == "far"
    monkeypatch.setenv("MD_WORKSPACE", str(far))
    assert load_workspace(tmp_path / "near").site == "far"


def test_relative_paths_resolve_against_the_descriptor(tmp_path: Path, monkeypatch) -> None:
    """Relative config_dir and data_root resolve against the descriptor, not the cwd, and the root is not serialised."""
    root = tmp_path / "lab"
    _write(root, config_dir="cfg", data_root="./data")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    ws = load_workspace(root)
    assert ws.resolved_config_dir() == root.resolve() / "cfg"
    assert ws.resolved_data_root() == root.resolve() / "data"
    assert ws.resolve("/abs/x") == Path("/abs/x")
    assert "root" not in ws.model_dump()
    assert (Workspace(root=root).config_dir, Workspace(root=root).tracker) == (
        Path("configs"),
        "csv",
    )


def test_interpolation_takes_the_environment_then_the_default_and_is_not_a_shell(
    tmp_path: Path, monkeypatch
) -> None:
    """${MD_DATA_ROOT:-./data} takes the environment value, else the default; commands and bare $VAR are left alone."""
    _write(tmp_path, data_root="${MD_DATA_ROOT:-./data}")
    assert load_workspace(tmp_path).resolved_data_root() == tmp_path.resolve() / "data"
    monkeypatch.setenv("MD_DATA_ROOT", "/shared/data")
    assert load_workspace(tmp_path).resolved_data_root() == Path("/shared/data")
    monkeypatch.setenv("MD_DATA_ROOT", "")
    assert load_workspace(tmp_path).resolved_data_root() == tmp_path.resolve() / "data"

    monkeypatch.setenv("MD_X", "x")
    assert _expand("$(echo hi)/$MD_X/${MD_X}/${MD_Y:-}") == "$(echo hi)/$MD_X/x/"


def test_site_profile_loads_with_defaults_filled_in(tmp_path: Path) -> None:
    """The site profile loads from sites/<site>.yaml; a missing key takes its default."""
    _write(tmp_path, site="gpu04")
    (tmp_path / "sites").mkdir()
    (tmp_path / "sites" / "gpu04.yaml").write_text(
        yaml.safe_dump({"partitions": ["p1", "p2"], "modules": ["cuda"]})
    )
    site = load_workspace(tmp_path).load_site()
    assert site == Site(name="gpu04", partitions=["p1", "p2"], modules=["cuda"])
    assert site.venv_activate is None
    assert site.slurm_output == "./slurm/output"


def test_configs_are_sorted_and_skip_generated(tmp_path: Path) -> None:
    """configs() lists the YAML files under config_dir in order and leaves out generated/."""
    _write(tmp_path)
    cfg = tmp_path / "configs"
    (cfg / "generated").mkdir(parents=True)
    (cfg / "sub").mkdir()
    for name in ("b.yaml", "a.yaml", "sub/c.yaml", "generated/g.yaml", "notes.txt"):
        (cfg / name).write_text("x: 1\n")
    ws = load_workspace(tmp_path)
    assert [p.relative_to(ws.resolved_config_dir()).as_posix() for p in ws.configs()] == [
        "a.yaml",
        "b.yaml",
        "sub/c.yaml",
    ]


def test_a_missing_descriptor_site_or_config_dir_raises(tmp_path: Path, monkeypatch) -> None:
    """A missing descriptor lists where it looked; an unknown site, an unsafe site name and a missing config_dir are errors."""
    (tmp_path / ".git").mkdir()
    nested = tmp_path / "a"
    nested.mkdir()
    with pytest.raises(WorkspaceNotFound) as info:
        load_workspace(nested)
    assert info.value.searched == [nested.resolve(), tmp_path.resolve()]
    assert str(nested.resolve()) in str(info.value)
    monkeypatch.setenv("MD_WORKSPACE", str(tmp_path / "nothing"))
    with pytest.raises(WorkspaceNotFound):
        load_workspace(nested)

    ws = Workspace(root=tmp_path, site="nowhere")
    with pytest.raises(WorkspaceError, match="nowhere") as info:
        ws.load_site()
    assert str(tmp_path / "sites") in str(info.value)
    with pytest.raises(WorkspaceError, match="No site set"):
        Workspace(root=tmp_path).load_site()
    with pytest.raises(WorkspaceError, match="Invalid site name"):
        Workspace(root=tmp_path, site="../x").load_site()
    with pytest.raises(WorkspaceError, match="does not exist"):
        ws.configs()


def test_an_invalid_descriptor_raises(tmp_path: Path, monkeypatch) -> None:
    """An unset variable, a misspelt or removed field, a set root and a non-mapping are errors, never silently ignored."""
    monkeypatch.delenv("MD_NOPE", raising=False)
    cases = {
        "data_root: ${MD_NOPE}/data\n": "MD_NOPE",
        "datadir: x\n": "datadir",
        "run_store: beamtime\n": "run_store",
        "root: /x\n": "own directory",
        "- a\n": "YAML mapping",
    }
    for text, message in cases.items():
        (tmp_path / "md-workspace.yaml").write_text(text)
        with pytest.raises(WorkspaceError, match=message):
            load_workspace(tmp_path)
