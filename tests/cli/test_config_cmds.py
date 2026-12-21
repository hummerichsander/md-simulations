from pathlib import Path

import yaml

from md_simulations.cli.main import run_cli


def _workspace(root: Path, **configs: dict | str) -> None:
    """Write a workspace whose ``configs/`` holds the given configs (a str is raw YAML).

    :param configs: File stem to config dict or raw text."""
    (root / "configs").mkdir(parents=True)
    (root / "md-workspace.yaml").write_text("config_dir: configs\n")
    for name, body in configs.items():
        text = body if isinstance(body, str) else yaml.safe_dump(body)
        (root / "configs" / f"{name}.yaml").write_text(text)


def _new(source: Path, out: Path, *sets: str, extra: tuple[str, ...] = ()) -> int:
    """Run ``md-sim config new`` with ``--json``."""
    argv = ["config", "new", "--from", str(source), "-o", str(out), "--json", *extra]
    for item in sets:
        argv += ["--set", item]
    return run_cli(argv)


def test_schema_is_the_discriminated_union_or_one_engine(read_json) -> None:
    """The schema has one ``oneOf`` branch per engine; ``--engine`` keeps one branch, still resolvable."""
    assert run_cli(["config", "schema", "--json"]) == 0
    out = read_json()
    assert len(out["payload"]["oneOf"]) == len(out["engines"]) == 7
    assert out["payload"]["discriminator"]["propertyName"] == "engine"
    assert "AmberConfig" in out["payload"]["$defs"] and out["title"] == "SimulationConfig"

    assert run_cli(["config", "schema", "--engine", "amber", "--json"]) == 0
    out = read_json()
    assert out["title"] == "AmberConfig" and "input_pdb" in out["payload"]["properties"]
    assert "oneOf" not in out["payload"] and "AmberConfig" in out["payload"]["$defs"]

    assert run_cli(["config", "schema", "--engine", "nope", "--json"]) == 2
    assert "amber" in read_json()["error"]["message"]


def test_validate_exits_0_for_a_good_config_and_lists_every_error(
    sample_configs, write_yaml, read_json, capsys
) -> None:
    """A valid config exits 0; two bad fields give two ``{loc, msg, type}`` records and exit 1."""
    assert run_cli(["config", "validate", str(write_yaml(sample_configs["amber"])), "--json"]) == 0
    assert read_json()["ok"] is True

    bad = write_yaml({**sample_configs["amber"], "num_steps": "many", "log_level": "LOUD"})
    assert run_cli(["config", "validate", str(bad), "--json"]) == 1
    out = read_json()
    assert out["ok"] is False and out["error"]["type"] == "ValidationError"
    errors = out["error"]["errors"]
    assert {tuple(e["loc"]) for e in errors} == {("amber", "num_steps"), ("amber", "log_level")}
    assert all(set(e) == {"loc", "msg", "type"} for e in errors)

    assert run_cli(["config", "validate", str(bad)]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and "num_steps" in captured.err


def test_validate_reports_broken_yaml_and_missing_files_as_envelopes(
    tmp_path: Path, read_json
) -> None:
    """Broken YAML and a missing file are error envelopes, not tracebacks."""
    path = tmp_path / "broken.yaml"
    path.write_text("engine: [amber\n")
    assert run_cli(["config", "validate", str(path), "--json"]) == 1
    assert read_json()["error"]["type"] == "YAMLError"
    assert run_cli(["config", "validate", str(tmp_path / "missing.yaml"), "--json"]) == 1
    assert read_json()["error"]["type"] == "FileNotFoundError"


def test_describe_resolves_paths_against_the_data_root(
    sample_configs, write_yaml, tmp_path: Path, read_json
) -> None:
    """Describe reports resolved paths with ``exists`` flags and the derived durations."""
    root = tmp_path / "root"
    root.mkdir()
    (root / "a.pdb").write_text("")
    cfg = {**sample_configs["amber"], "num_steps": 5_000_000, "output_freq": 100}
    path = write_yaml({**cfg, "tracking": {"group": "g"}})
    assert run_cli(["config", "describe", str(path), "--data-root", str(root), "--json"]) == 0
    out = read_json()
    assert out["engine"] == "amber" and out["system"] == "t"
    assert out["output_dir"] == str(root / "t" / "run")
    assert out["inputs"] == [
        {"field": "input_pdb", "path": "a.pdb", "resolved": str(root / "a.pdb"), "exists": True}
    ]
    assert (out["tracking_group"], out["tracking_name"]) == ("g", "run")
    assert out["total_time_ns"] == 10.0 and out["frame_spacing_ps"] == 0.2
    assert out["n_frames"] == 50_000


def test_describe_without_a_flag_uses_the_workspace_root_or_warns(
    sample_configs, write_yaml, tmp_path: Path, monkeypatch, read_json, capsys
) -> None:
    """With no root anywhere describe exits 0 with paths as written and a warning; a workspace supplies one."""
    path = write_yaml({**sample_configs["amber"], "input_pdb": str(tmp_path / "nope.pdb")})
    assert run_cli(["config", "describe", str(path), "--json"]) == 0
    out = read_json()
    assert out["data_root"] is None and out["output_dir"] == "t/run"
    assert out["inputs"][0]["exists"] is False and "No data root" in out["warnings"][0]
    assert run_cli(["config", "describe", str(path)]) == 0
    assert "warning: No data root" in capsys.readouterr().out

    lab = tmp_path / "lab"
    _workspace(lab, c=sample_configs["amber"])
    (lab / "md-workspace.yaml").write_text("data_root: dat\n")
    monkeypatch.chdir(lab)
    assert run_cli(["config", "describe", str(lab / "configs" / "c.yaml"), "--json"]) == 0
    assert read_json()["data_root"] == str(lab / "dat")


def test_ls_lists_workspace_configs_and_needs_a_workspace(
    sample_configs, tmp_path: Path, monkeypatch, read_json, capsys
) -> None:
    """``ls`` shows engine and temperature, a broken config with its error, and exits 2 outside a workspace."""
    _workspace(
        tmp_path / "lab",
        good={**sample_configs["amber"], "temperature": 310},
        bad={**sample_configs["amber"], "num_steps": "many"},
        syntax="engine: [amber\n",
    )
    monkeypatch.chdir(tmp_path / "lab")
    assert run_cli(["config", "ls", "--json"]) == 0
    rows = {e["name"]: e for e in read_json()["configs"]}
    assert (rows["good.yaml"]["engine"], rows["good.yaml"]["temperature"]) == ("amber", 310)
    assert rows["good.yaml"]["error"] is None
    assert "num_steps" in rows["bad.yaml"]["error"] and rows["bad.yaml"]["engine"] is None
    assert "invalid YAML" in rows["syntax.yaml"]["error"]
    assert run_cli(["config", "ls"]) == 0
    assert "INVALID" in capsys.readouterr().out

    bare = tmp_path / "bare"
    (bare / ".git").mkdir(parents=True)
    monkeypatch.chdir(bare)
    assert run_cli(["config", "ls", "--json"]) == 2
    assert read_json()["error"]["type"] == "WorkspaceNotFound"
    assert run_cli(["config", "ls"]) == 2
    assert "md-workspace.yaml" in capsys.readouterr().err


def test_new_writes_a_config_that_validates_with_typed_overrides(
    sample_configs, write_yaml, tmp_path: Path, read_json
) -> None:
    """``new`` applies ``--set`` values as YAML scalars and dotted keys as nested edits, and ``validate`` accepts it."""
    rex = {"n_replicas": 4, "t_max": 400.0, "exchange_interval": 1000}
    cfg = {**sample_configs["amber"], "num_steps": 100_000, "replica_exchange": rex}
    out = tmp_path / "sub" / "new.yaml"
    sets = (
        "temperature=350",
        "system='350'",
        "minimize_energy=false",
        "friction=0.5",
        "replica_exchange.n_replicas=8",
    )
    assert _new(write_yaml(cfg), out, *sets) == 0
    assert read_json()["set"] == [item.split("=")[0] for item in sets]
    assert run_cli(["config", "validate", str(out), "--json"]) == 0
    written = yaml.safe_load(out.read_text())
    assert written["temperature"] == 350 and isinstance(written["temperature"], int)
    assert written["system"] == "350" and written["minimize_energy"] is False
    assert written["friction"] == 0.5
    assert written["replica_exchange"]["n_replicas"] == 8
    assert "replica_exchange.n_replicas" not in written


def test_new_refuses_to_overwrite_and_rejects_bad_overrides(
    sample_configs, write_yaml, tmp_path: Path, read_json
) -> None:
    """An existing output needs ``--force``; an invalid value, unknown field, bad ``--set`` or scalar path writes nothing."""
    src, out = write_yaml(sample_configs["amber"]), tmp_path / "new.yaml"
    out.write_text("keep")
    assert _new(src, out, "temperature=350") == 1
    assert read_json()["error"]["type"] == "FileExistsError" and out.read_text() == "keep"
    assert _new(src, out, "temperature=350", extra=("--force",)) == 0
    assert yaml.safe_load(out.read_text())["temperature"] == 350
    read_json()

    fresh = tmp_path / "fresh.yaml"
    assert _new(src, fresh, "num_steps=lots") == 1
    assert read_json()["error"]["errors"][0]["loc"] == ["amber", "num_steps"]
    assert _new(src, fresh, "temprature=350") == 2
    assert "temprature" in read_json()["error"]["message"]
    assert _new(src, fresh, "temperature") == 2
    read_json()
    assert _new(src, fresh, "system.x=1") == 2
    assert "not a block" in read_json()["error"]["message"]
    assert not fresh.exists()
