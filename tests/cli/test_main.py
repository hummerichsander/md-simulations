import json
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from md_simulations.cli import main
from md_simulations.cli.main import run_cli

SCRIPT_HEADER = """#!/bin/bash
#SBATCH --job-name=t
#SBATCH --gres=gpu:1
#SBATCH --partition=a30
#SBATCH --output=./slurm/output/%x-%j.out
#SBATCH --error=./slurm/output/%x-%j.err
set -euo pipefail
"""


class _Engine:
    """A stand-in engine that logs to the console handler and prints to stdout."""

    fail = False

    trackers: list = []

    def __init__(self, config, data_root, logger, resume=False, *, tracker=None) -> None:
        """Keep the logger and record the tracker."""
        self.logger = logger
        self.trackers.append(tracker)

    def run(self) -> None:
        """Log, print, then finish or fail."""
        self.logger.info("engine running")
        print("reporter line on stdout")
        if self.fail:
            raise RuntimeError("kaboom")


@pytest.fixture
def run_config(tmp_path: Path, monkeypatch) -> Path:
    """A valid AMBER config on disk, with the engine factory stubbed out."""
    pytest.importorskip("openmm")
    monkeypatch.setattr("md_simulations.engines.build_engine", _Engine)
    monkeypatch.setattr(_Engine, "fail", False)
    monkeypatch.setattr(_Engine, "trackers", [])
    monkeypatch.chdir(tmp_path)
    path = tmp_path / "c.yaml"
    path.write_text(
        yaml.safe_dump(
            {"engine": "amber", "system": "t", "output_subdir": "t/run", "input_pdb": "a.pdb"}
        )
    )
    return path


@pytest.fixture
def job_script(tmp_path: Path, monkeypatch) -> Callable[[str, str], Path]:
    """Build a workspace with a site, a config and its input, and return a job-script writer.

    :return: ``write(body, header=SCRIPT_HEADER, name="job.sh") -> Path`` of ``slurm/<name>``."""
    (tmp_path / "configs").mkdir()
    (tmp_path / "data" / "pdbs").mkdir(parents=True)
    (tmp_path / "data" / "pdbs" / "x.pdb").write_text("END\n")
    (tmp_path / "slurm" / "output").mkdir(parents=True)
    (tmp_path / "sites").mkdir()
    (tmp_path / "sites" / "s.yaml").write_text(yaml.safe_dump({"partitions": ["a30"]}))
    (tmp_path / "configs" / "x.yaml").write_text(
        yaml.safe_dump(
            {"engine": "amber", "system": "x", "output_subdir": "out/x", "input_pdb": "pdbs/x.pdb"}
        )
    )
    (tmp_path / "md-workspace.yaml").write_text(yaml.safe_dump({"data_root": "data", "site": "s"}))
    monkeypatch.chdir(tmp_path)

    def write(body: str, header: str = SCRIPT_HEADER, name: str = "job.sh") -> Path:
        path = tmp_path / "slurm" / name
        path.write_text(header + body)
        return path

    return write


def _workspace_file(root: Path, text: str) -> None:
    """Make ``root`` a workspace (repo boundary plus descriptor) with the given YAML."""
    (root / ".git").mkdir()
    (root / "md-workspace.yaml").write_text(text)


def _main_exit_code(monkeypatch, *argv: str) -> int:
    """Run the ``md-sim`` entry point on ``argv`` and return its process exit code."""
    monkeypatch.setattr(sys, "argv", ["md-sim", *argv])
    with pytest.raises(SystemExit) as exc:
        main()
    return int(exc.value.code)


def test_help_and_json_list_every_command_group_and_verb(capsys, monkeypatch, read_json) -> None:
    """``--help`` names every command and group; ``--json`` and ``<group> --json`` list the verbs."""
    # argparse puts a summary on the next line when the name overruns the help column ("check-job"
    # does), so match the name alone.
    monkeypatch.setenv("COLUMNS", "120")
    assert run_cli(["--help"]) == 0
    out = capsys.readouterr().out
    for name in ("run", "config", "prep", "analysis", "sampling", "check-job", "mcp"):
        assert re.search(rf"^    {re.escape(name)}(\s|$)", out, re.MULTILINE), name

    assert run_cli(["--json"]) == 0
    surface = read_json()
    assert surface["ok"] is True
    assert {c["name"] for c in surface["commands"]} == {"run", "check-job", "mcp"}
    groups = {g["name"]: g for g in surface["groups"]}
    assert set(groups) == {"config", "prep", "analysis", "sampling"}
    assert [v["name"] for v in groups["config"]["verbs"]] == [
        "schema",
        "validate",
        "describe",
        "ls",
        "new",
    ]
    assert all("alias" not in v for v in groups["config"]["verbs"])

    assert run_cli(["analysis", "--json"]) == 0
    listing = read_json()
    assert [v["name"] for v in listing["verbs"]] == ["tica", "cvs", "basins"]
    assert listing["verbs"][0]["alias"] == "md-sim-tica"

    assert run_cli(["prep"]) == 0
    assert "cgschnet-priors" in capsys.readouterr().out


def test_an_unknown_verb_is_a_usage_error(capsys, read_json) -> None:
    """An unknown verb exits 2, as an envelope under ``--json`` and on stderr otherwise."""
    assert run_cli(["prep", "nope", "--json"]) == 2
    err = read_json()
    assert err["ok"] is False and err["error"]["type"] == "ValueError"
    assert run_cli(["config", "nope"]) == 2
    assert "unknown config verb" in capsys.readouterr().err


def test_run_json_prints_one_object(run_config: Path, tmp_path: Path, capsys) -> None:
    """Under ``--json`` stdout holds one object and the run's output moves to stderr; otherwise it stays."""
    assert run_cli(["run", str(run_config), "--json", "--data-root", str(tmp_path)]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert list(payload) == ["ok", "config", "data_root", "output_dir", "engine", "system", "steps"]
    assert payload["ok"] is True and payload["engine"] == "amber" and payload["system"] == "t"
    assert payload["output_dir"] == str(tmp_path / "t" / "run")
    assert "engine running" in captured.err and "reporter line" in captured.err
    assert "engine running" not in captured.out

    assert run_cli(["run", str(run_config), "--data-root", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "engine running" in out and "reporter line" in out and '"ok"' not in out


def test_failure_envelope(run_config: Path, tmp_path: Path, monkeypatch, capsys, read_json) -> None:
    """A failing run exits 1 with ``{"ok": false, "error": {"type", "message"}}``, in human mode too."""
    monkeypatch.setattr(_Engine, "fail", True)
    args = ["run", str(run_config), "--data-root", str(tmp_path)]
    assert run_cli([*args, "--json"]) == 1
    payload = read_json()
    assert payload["ok"] is False and payload["error"]["type"] == "RuntimeError"
    assert "kaboom" in payload["error"]["message"]
    assert run_cli(args) == 1
    capsys.readouterr()

    assert run_cli(["run", str(tmp_path / "nope.yaml"), "--json"]) == 1
    assert read_json()["error"]["type"] == "FileNotFoundError"
    monkeypatch.setattr(_Engine, "fail", False)
    assert run_cli([*args, "--json", "--resume"]) == 1
    assert "replica_exchange" in read_json()["error"]["message"]


def test_the_tracker_comes_from_the_flag_then_the_workspace_then_csv(
    run_config: Path, tmp_path: Path
) -> None:
    """No workspace gives a ``CsvTracker``, and ``--tracker csv`` wins over a workspace naming an unknown one."""
    args = ["run", str(run_config), "--data-root", str(tmp_path)]
    assert run_cli(args) == 0
    _workspace_file(tmp_path, "tracker: nope\n")
    assert run_cli([*args, "--tracker", "csv"]) == 0
    assert [type(t).__name__ for t in _Engine.trackers] == ["CsvTracker", "CsvTracker"]


def test_a_tracker_that_cannot_load_fails_the_run_before_the_engine(
    run_config: Path, tmp_path: Path, monkeypatch, read_json
) -> None:
    """An unknown workspace tracker, an invalid workspace and a plugin's ``ImportError`` exit 1 with their message."""
    from md_simulations import tracking

    args = ["run", str(run_config), "--json", "--data-root", str(tmp_path)]
    _workspace_file(tmp_path, "tracker: nope\n")
    assert run_cli(args) == 1
    message = read_json()["error"]["message"]
    assert "unknown tracker 'nope'" in message and "csv" in message

    (tmp_path / "md-workspace.yaml").write_text("run_store: beamtime\n")
    assert run_cli(args) == 1
    assert "run_store" in read_json()["error"]["message"]

    class Broken:
        name = "broken"

        def load(self):
            raise ImportError("no module named beamtime_client")

    monkeypatch.setattr(tracking, "entry_points", lambda *, group: [Broken()])
    assert run_cli([*args, "--tracker", "broken"]) == 1
    assert "beamtime_client" in read_json()["error"]["message"]
    assert not _Engine.trackers


def test_check_job_exit_codes_and_envelope(
    job_script: Callable[..., Path], monkeypatch, capsys, read_json
) -> None:
    """``check-job`` exits 0 for a passing script, 1 for a failing one and 2 for a missing one, with one JSON entry per check."""
    good = job_script("md-sim run configs/x.yaml\n")
    assert _main_exit_code(monkeypatch, "check-job", str(good)) == 0
    assert "OK" in capsys.readouterr().out
    assert _main_exit_code(monkeypatch, "check-job", str(good), "--json") == 0
    payload = read_json()
    assert payload["ok"] is True
    assert [c["name"] for c in payload["checks"]] == [
        "directives",
        "config",
        "inputs",
        "partition",
        "gres",
        "output",
        "venv",
    ]
    assert all(set(c) == {"name", "ok", "status", "detail"} for c in payload["checks"])

    bad = job_script("md-sim run configs/nope.yaml\n", name="bad.sh")
    assert _main_exit_code(monkeypatch, "check-job", str(bad), "--json") == 1
    payload = read_json()
    assert payload["ok"] is False
    assert {c["name"]: c["status"] for c in payload["checks"]}["config"] == "fail"
    assert _main_exit_code(monkeypatch, "check-job", "missing.sh") == 2
    assert _main_exit_code(monkeypatch, "check-job", "missing.sh", "--json") == 2
    assert read_json()["ok"] is False

    no_gpu = SCRIPT_HEADER.replace("#SBATCH --gres=gpu:1\n", "")
    cpu = job_script("md-sim run configs/x.yaml\n", no_gpu, name="cpu.sh")
    assert _main_exit_code(monkeypatch, "check-job", str(cpu), "--json") == 0
    assert read_json()["ok"] is True
    assert _main_exit_code(monkeypatch, "check-job", str(cpu), "--require-gpu", "--json") == 1
    assert read_json()["ok"] is False
    assert _main_exit_code(monkeypatch, "check-job", str(good), "--require-gpu", "--json") == 0


def test_help_imports_no_torch() -> None:
    """Help and listings import no heavy stack and no ``prep`` module; verbs are resolved by string."""
    code = (
        "import sys; from md_simulations.cli import main\n"
        "for argv in (['--help'], ['prep'], ['--json'], ['sampling', '--json']):\n"
        "    sys.argv = ['md-sim', *argv]\n"
        "    try:\n"
        "        main()\n"
        "    except SystemExit:\n"
        "        pass\n"
        "bad = sorted({'torch', 'openmm', 'mdtraj', 'beamtime', 'ase'} & "
        "{m.split('.')[0] for m in sys.modules})\n"
        "pre = [m for m in sys.modules if m.startswith('md_simulations.prep')]\n"
        "print(bad, pre)\n"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines()[-1] == "[] []"
