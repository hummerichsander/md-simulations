"""``md-sim mcp``: the tool handlers and the server that serves them."""

import json
import subprocess
import sys
import threading
from pathlib import Path

import pytest
import yaml

from md_simulations.cli.main import run_cli
from md_simulations.mcp_server import (
    TOOL_DESCRIPTIONS,
    McpUnavailable,
    build_server,
    make_tools,
    resolve_workspace,
)
from md_simulations.workspace import WorkspaceNotFound, load_workspace

TOOLS = {
    "list_configs",
    "describe_config",
    "validate_config",
    "config_schema",
    "new_config",
    "check_job",
}

CONFIG = {"engine": "amber", "system": "x", "output_subdir": "out/x", "input_pdb": "pdbs/x.pdb"}

SCRIPT = """#!/bin/bash
#SBATCH --job-name=t
#SBATCH --output=./slurm/%x-%j.out
md-sim run configs/x.yaml
"""


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    """Keep the ambient workspace and data root out of every test."""
    monkeypatch.delenv("MD_WORKSPACE", raising=False)
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)


@pytest.fixture
def lab(tmp_path: Path, monkeypatch) -> Path:
    """A workspace with one config and one script, pinned as the server would pin it."""
    root = tmp_path / "lab"
    (root / "configs").mkdir(parents=True)
    (root / "slurm").mkdir()
    (root / "sites").mkdir()
    (root / "configs" / "x.yaml").write_text(yaml.safe_dump(CONFIG))
    (root / "slurm" / "job.sh").write_text(SCRIPT)
    (root / "md-workspace.yaml").write_text("config_dir: configs\n")
    monkeypatch.setenv("MD_WORKSPACE", str(root))
    return root


@pytest.fixture
def tools(lab: Path) -> dict:
    """The tool handlers bound to the ``lab`` workspace."""
    return make_tools(load_workspace())


def _cli(capsys, *argv: str) -> dict:
    """Run ``md-sim <argv> --json`` and parse what it printed."""
    capsys.readouterr()
    run_cli([*argv, "--json"])
    return json.loads(capsys.readouterr().out)


def _same_as_cli(result: dict, envelope: dict, lab: Path) -> None:
    """Assert a tool result is the CLI envelope plus the workspace."""
    assert result["workspace"] == str(lab)
    assert {k: v for k, v in result.items() if k != "workspace"} == envelope


def test_tool_set_is_exact(tools: dict) -> None:
    """Exactly the six documented tools exist, each with a description."""
    assert set(tools) == TOOLS == set(TOOL_DESCRIPTIONS)
    assert all(TOOL_DESCRIPTIONS[name].strip() for name in TOOLS)


def test_results_match_the_cli(tools: dict, lab: Path, capsys) -> None:
    """Each tool returns the payload the matching ``--json`` command prints, plus the workspace."""
    cfg = str(lab / "configs" / "x.yaml")
    _same_as_cli(tools["list_configs"](), _cli(capsys, "config", "ls"), lab)
    _same_as_cli(tools["validate_config"]("x.yaml"), _cli(capsys, "config", "validate", cfg), lab)
    _same_as_cli(tools["describe_config"](cfg), _cli(capsys, "config", "describe", cfg), lab)
    _same_as_cli(tools["config_schema"](), _cli(capsys, "config", "schema"), lab)
    _same_as_cli(
        tools["config_schema"]("amber"), _cli(capsys, "config", "schema", "--engine", "amber"), lab
    )
    script = str(lab / "slurm" / "job.sh")
    _same_as_cli(tools["check_job"]("slurm/job.sh"), _cli(capsys, "check-job", script), lab)
    _same_as_cli(
        tools["check_job"](script, require_gpu=True),
        _cli(capsys, "check-job", "--require-gpu", script),
        lab,
    )


def test_new_config_writes_inside_the_config_dir(tools: dict, lab: Path) -> None:
    """``new_config`` writes a validated copy with overrides, relative to ``config_dir``, and keeps an existing file unless forced."""
    res = tools["new_config"]("x.yaml", "y/hot.yaml", ["temperature=350"])
    assert res["ok"] is True and res["set"] == ["temperature"]
    written = yaml.safe_load((lab / "configs" / "y" / "hot.yaml").read_text())
    assert written["temperature"] == 350
    again = tools["new_config"]("x.yaml", "y/hot.yaml")
    assert again["ok"] is False and again["error"]["type"] == "FileExistsError"
    assert tools["new_config"]("x.yaml", "y/hot.yaml", force=True)["ok"] is True


def test_concurrent_tool_calls_do_not_mix_results(tools: dict, lab: Path) -> None:
    """Tools called at once keep their own output: a client may have several calls in flight."""
    calls = [
        (lambda: tools["validate_config"]("x.yaml"), True),
        (lambda: tools["validate_config"]("missing.yaml"), False),
        (lambda: tools["config_schema"](), True),
        (lambda: tools["list_configs"](), True),
    ] * 4
    results: list[tuple[dict, bool]] = []
    lock = threading.Lock()

    def call(handler, expected: bool) -> None:
        res = handler()
        with lock:
            results.append((res, expected))

    threads = [threading.Thread(target=call, args=pair) for pair in calls]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    assert len(results) == len(calls)
    for res, expected in results:
        assert res["ok"] is expected, res
        assert res["workspace"] == str(lab)


def test_server_import_is_slim() -> None:
    """Importing the server and building its handlers loads no MD stack and no ``mcp`` module."""
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, json, md_simulations, md_simulations.mcp_server as s; "
            "bare = 'mcp' in sys.modules; "
            "print(json.dumps([bare, sorted(m.split('.')[0] for m in sys.modules)]))",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    bare, loaded = json.loads(proc.stdout.splitlines()[-1])
    assert bare is False
    assert not {"openmm", "beamtime", "tqdm", "mdtraj", "torch", "ase", "mcp"} & set(loaded)


def test_new_config_refuses_every_path_outside_the_config_dir(
    tools: dict, lab: Path, tmp_path: Path
) -> None:
    """``new_config`` refuses every path that leaves ``config_dir`` or hits a protected file."""
    (lab / "link").symlink_to(tmp_path, target_is_directory=True)
    outside = tmp_path / "evil.yaml"
    for output in (
        "../evil.yaml",
        str(outside),
        "../../etc/evil.yaml",
        "../sites/s.yaml",
        "../md-workspace.yaml",
        str(lab / "slurm" / "evil.yaml"),
        "notyaml.txt",
    ):
        res = tools["new_config"]("x.yaml", output, force=True)
        assert res["ok"] is False and res["error"]["type"] == "PathOutsideWorkspace", output
    (lab / "configs" / "esc").symlink_to(tmp_path, target_is_directory=True)
    res = tools["new_config"]("x.yaml", "esc/evil.yaml")
    assert res["error"]["type"] == "PathOutsideWorkspace"
    assert not outside.exists()
    assert not list((lab / "slurm").glob("evil*"))


def test_bad_input_is_a_serialisable_result_and_nothing_is_printed(
    tools: dict, lab: Path, capsys
) -> None:
    """A bad input comes back as ``{"ok": false, "error"}``, never as an exception, and stdout (the protocol) stays empty."""
    (lab / "configs" / "bad.yaml").write_text("engine: nope\n")
    (lab / "configs" / "broken.yaml").write_text("a: [unclosed\n")
    capsys.readouterr()
    failures = [
        tools["validate_config"]("missing.yaml"),
        tools["validate_config"]("bad.yaml"),
        tools["validate_config"]("broken.yaml"),
        tools["describe_config"]("missing.yaml"),
        tools["config_schema"]("nonesuch"),
        tools["new_config"]("x.yaml", "z.yaml", ["no_such_field=1"]),
        tools["new_config"]("x.yaml", "z.yaml", ["malformed"]),
        tools["new_config"]("missing.yaml", "z.yaml"),
        tools["check_job"]("slurm/missing.sh"),
    ]
    for res in failures:
        assert res["ok"] is False and res["error"]["type"] and res["error"]["message"], res
        assert res["workspace"] == str(lab)
    assert tools["validate_config"]("bad.yaml")["error"]["errors"]
    assert not (lab / "configs" / "z.yaml").exists()
    for res in [*failures, tools["list_configs"](), tools["describe_config"]("x.yaml")]:
        assert json.loads(json.dumps(res)) == res
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_a_missing_sdk_or_workspace_is_a_clean_error(
    lab: Path, tmp_path: Path, monkeypatch, capsys
) -> None:
    """``resolve_workspace`` pins what it finds and raises without one; without the ``mcp`` SDK, ``md-sim mcp`` exits 1 and names the extra."""
    monkeypatch.delenv("MD_WORKSPACE")
    monkeypatch.chdir(tmp_path)
    with pytest.raises(WorkspaceNotFound):
        resolve_workspace()
    ws = resolve_workspace(str(lab))
    assert load_workspace().root == ws.root == lab.resolve()

    monkeypatch.setitem(sys.modules, "mcp", None)
    monkeypatch.setitem(sys.modules, "mcp.server", None)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    with pytest.raises(McpUnavailable, match=r"md-simulations\[mcp\]"):
        build_server(ws)
    assert run_cli(["mcp", "--workspace", str(lab), "--json"]) == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is False and "[mcp]" in envelope["error"]["message"]
