import shutil
from pathlib import Path

import pytest
import yaml
from pydantic import TypeAdapter

from md_simulations.config import SimulationConfig
from md_simulations.preflight import Check, check_job, parse_script
from md_simulations.workspace import Workspace

HEADER = """#!/bin/bash
#SBATCH --job-name=t
#SBATCH --gres=gpu:1
#SBATCH --partition=a30
#SBATCH --output=./slurm/output/%x-%j.out
#SBATCH --error=./slurm/output/%x-%j.err
set -euo pipefail
"""
RUN = "md-sim run configs/x.yaml\n"
OPTIONAL_INPUTS = {
    "martini": {"include_dir": "inc"},
    "awsem": {"parameters_dir": "prm"},
    "gromacs_native": {"index": "n.ndx"},
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch) -> None:
    """Keep the ambient workspace variables out of every test."""
    monkeypatch.delenv("MD_WORKSPACE", raising=False)
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)


def _make(root: Path, *, site: dict | None = None, **workspace) -> Workspace:
    """Write a workspace, a site, a config and its input under ``root``.

    :param site: Site profile fields, or ``None`` for a workspace without a site."""
    (root / "configs").mkdir(parents=True)
    (root / "data" / "pdbs").mkdir(parents=True)
    (root / "data" / "pdbs" / "x.pdb").write_text("END\n")
    (root / "slurm" / "output").mkdir(parents=True)
    (root / "configs" / "x.yaml").write_text(
        yaml.safe_dump(
            {"engine": "amber", "system": "x", "output_subdir": "out/x", "input_pdb": "pdbs/x.pdb"}
        )
    )
    fields = {"data_root": "data", **workspace}
    if site is not None:
        (root / "sites").mkdir()
        (root / "sites" / "s.yaml").write_text(yaml.safe_dump(site))
        fields["site"] = "s"
    (root / "md-workspace.yaml").write_text(yaml.safe_dump(fields))
    return Workspace(root=root, **fields)


def _check(
    root: Path, ws: Workspace, body: str = RUN, header: str = HEADER, **kwargs
) -> dict[str, Check]:
    """Write ``header + body`` as the job script, check it and index the checks by name."""
    path = root / "slurm" / "job.sh"
    path.write_text(header + body)
    return {c.name: c for c in check_job(path, ws, **kwargs)}


def test_parse_script_reads_every_directive_form_and_ignores_late_sbatch() -> None:
    """Long, short, joined and quoted options land under their long name; an #SBATCH after the first command is only noted."""
    text = (
        "#!/bin/bash\n"
        "#SBATCH -p a30 -J job\n"
        "#SBATCH --time 1:00:00   # comment\n"
        '#SBATCH --output="x/%j.out"\n'
        "#SBATCH --exclusive\n"
        "#SBATCH -t2\n"
        "\n"
        "# a comment\n"
        "echo hi\n"
        "#SBATCH --partition=late\n"
    )
    facts = parse_script(text)
    d = facts.directives
    assert d["partition"] == "a30" and d["job-name"] == "job"
    assert d["time"] == "2" and d["output"] == "x/%j.out" and d["exclusive"] == ""
    assert len(facts.late_sbatch) == 1


def test_parse_script_reads_exports_and_run_options_and_survives_orchestration_code() -> None:
    """``md-sim run`` options are read through ``env``, continuations and heredocs, and a run path built at run time is ``None``."""
    text = "FOO=1 md-sim run \\\n  configs/a.yaml --resume --data-root=/d\nexport MD_DATA_ROOT=/r\n"
    facts = parse_script(text)
    assert [(r.config, r.data_root) for r in facts.runs] == [("configs/a.yaml", "/d")]
    assert facts.data_root_export == "/r"

    orchestration = """
cmd=(sbatch --parsable "--job-name=${job}" "--export=ALL,CONFIG=${config}")
# md-sim run configs/commented.yaml
if ! python -m md_simulations.cli run --help 2>/dev/null | grep -q -- '--resume'; then
    python - >&2 <<'PY'
print("md-sim run nothing.yaml")
PY
    exit 1
fi
args=("$CONFIG")
python -m md_simulations.cli run "${args[@]}"
"""
    assert [r.config for r in parse_script(HEADER + orchestration).runs] == [None]


def test_a_correct_script_reports_every_check_ok(tmp_path: Path) -> None:
    """A script that agrees with the workspace, the site and its config passes all seven checks, in order."""
    venv = tmp_path / "activate"
    venv.write_text("")
    ws = _make(tmp_path, site={"partitions": ["a30", "a100"], "venv_activate": str(venv)})
    checks = _check(tmp_path, ws)
    assert list(checks) == ["directives", "config", "inputs", "partition", "gres", "output", "venv"]
    assert {c.status for c in checks.values()} == {"ok"}


def test_the_site_decides_partition_and_venv(tmp_path: Path) -> None:
    """An unknown partition or a missing venv fails naming it, a missing partition warns, and a site without a profile fails both."""
    ws = _make(tmp_path, site={"partitions": ["gpu", "cpu"], "venv_activate": ".venv/bin/activate"})
    checks = _check(tmp_path, ws)
    assert checks["partition"].status == "fail"
    assert "a30" in checks["partition"].detail and "gpu, cpu" in checks["partition"].detail
    assert checks["venv"].status == "fail"
    assert str(tmp_path / ".venv" / "bin" / "activate") in checks["venv"].detail

    (tmp_path / "sites" / "s.yaml").write_text(
        yaml.safe_dump({"partitions": ["a30", "a100"], "venv_activate": None})
    )
    both = HEADER.replace("--partition=a30", "--partition=a30,a100")
    assert _check(tmp_path, ws, header=both)["partition"].status == "ok"
    unknown_member = HEADER.replace("--partition=a30", "-p a30,zzz")
    assert _check(tmp_path, ws, header=unknown_member)["partition"].status == "fail"
    missing = HEADER.replace("#SBATCH --partition=a30\n", "")
    assert _check(tmp_path, ws, header=missing)["partition"].status == "warn"

    (tmp_path / "sites" / "s.yaml").unlink()
    checks = _check(tmp_path, ws)
    assert (checks["partition"].status, checks["venv"].status) == ("fail", "fail")


def test_the_header_decides_gres_and_output(tmp_path: Path) -> None:
    """Every GPU spelling is ok, --require-gpu fails a script without one, and an output folder slurm cannot write fails or warns."""
    ws = _make(tmp_path, site={"partitions": ["a30"]})
    for gres in ("--gres=gpu:1", "--gres=gpu:a30:2", "--gres=gpu", "--gpus=1"):
        header = HEADER.replace("--gres=gpu:1", gres)
        assert _check(tmp_path, ws, header=header)["gres"].status == "ok", gres
    cpu = HEADER.replace("#SBATCH --gres=gpu:1\n", "")
    gres = _check(tmp_path, ws, header=cpu, require_gpu=True)["gres"]
    assert gres.status == "fail" and "--gres" in gres.detail
    assert _check(tmp_path, ws, require_gpu=True)["gres"].ok

    (tmp_path / "slurm" / "output").rmdir()
    output = _check(tmp_path, ws)["output"]
    assert output.status == "warn" and "mkdir" in output.detail
    blocked = HEADER.replace("./slurm/output/%x-%j", "/proc/nope/%x-%j")
    assert _check(tmp_path, ws, header=blocked)["output"].status == "fail"
    assert not (tmp_path / "slurm" / "output").exists()


def test_the_config_path_is_checked_where_the_script_runs(tmp_path: Path) -> None:
    """A missing config fails naming it, an invalid one fails, a static --chdir moves the base, and a static run next to a dynamic one warns."""
    ws = _make(tmp_path, site={"partitions": ["a30"]})
    checks = _check(tmp_path, ws, "md-sim run configs/nope.yaml\n")
    assert checks["config"].status == "fail" and "configs/nope.yaml" in checks["config"].detail

    (tmp_path / "configs" / "bad.yaml").write_text("engine: amber\nsystem: x\n")
    bad = _check(tmp_path, ws, "md-sim run configs/bad.yaml\n")["config"]
    assert bad.status == "fail" and "invalid config" in bad.detail

    (tmp_path / "sub").mkdir()
    chdir = HEADER.replace("#SBATCH --job-name=t", "#SBATCH --job-name=t\n#SBATCH --chdir=sub")
    assert _check(tmp_path, ws, "md-sim run ../configs/x.yaml\n", chdir)["config"].status == "ok"

    mixed = RUN + 'md-sim run "$OTHER"\n'
    assert _check(tmp_path, ws, mixed)["config"].status == "warn"


def test_the_inputs_a_config_declares_must_exist_where_the_data_root_says(
    tmp_path: Path, sample_configs: dict[str, dict]
) -> None:
    """An absolute path is taken as is, the run's --data-root beats the check's, which beats an export; a missing or mistyped input fails naming it."""
    ws = _make(tmp_path, site={"partitions": ["a30"]})
    (tmp_path / "data" / "pdbs" / "x.pdb").unlink()
    inputs = _check(tmp_path, ws)["inputs"]
    assert inputs.status == "fail" and str(tmp_path / "data" / "pdbs" / "x.pdb") in inputs.detail

    other = tmp_path / "other"
    (other / "pdbs").mkdir(parents=True)
    (other / "pdbs" / "x.pdb").write_text("END\n")
    export = f"export MD_DATA_ROOT={tmp_path}/empty\n"
    assert "empty" in _check(tmp_path, ws, export + RUN)["inputs"].detail
    assert _check(tmp_path, ws, export + RUN, data_root=str(other))["inputs"].status == "ok"
    flagged = export + f"md-sim run configs/x.yaml --data-root {other}\n"
    assert _check(tmp_path, ws, flagged)["inputs"].status == "ok"
    assert _check(tmp_path, ws, f"export MD_DATA_ROOT={other}\n" + RUN)["inputs"].status == "warn"

    elsewhere = tmp_path / "elsewhere.pdb"
    elsewhere.write_text("END\n")
    cfg = yaml.safe_load((tmp_path / "configs" / "x.yaml").read_text())
    (tmp_path / "configs" / "x.yaml").write_text(
        yaml.safe_dump(cfg | {"input_pdb": str(elsewhere)})
    )
    assert _check(tmp_path, ws)["inputs"].ok
    elsewhere.unlink()
    assert str(elsewhere) in _check(tmp_path, ws)["inputs"].detail

    data = tmp_path / "data"
    for engine, payload in sample_configs.items():
        config = {**payload, **OPTIONAL_INPUTS.get(engine, {})}
        (tmp_path / "configs" / "x.yaml").write_text(yaml.safe_dump(config))
        declared = TypeAdapter(SimulationConfig).validate_python(config).input_paths()
        shutil.rmtree(data, ignore_errors=True)
        data.mkdir()
        for value, kind in declared.values():
            (data / value).mkdir() if kind == "dir" else (data / value).write_text("")
        assert _check(tmp_path, ws)["inputs"].status == "ok", engine
        for field, (value, kind) in declared.items():
            target = data / value
            target.rmdir() if kind == "dir" else target.unlink()
            inputs = _check(tmp_path, ws)["inputs"]
            assert inputs.status == "fail" and f"{field} {target}" in inputs.detail, (engine, field)
            target.mkdir() if kind == "dir" else target.write_text("")

    shutil.rmtree(data)
    data.mkdir()
    (data / "prm").write_text("")
    (tmp_path / "configs" / "x.yaml").write_text(
        yaml.safe_dump({**sample_configs["awsem"], **OPTIONAL_INPUTS["awsem"]})
    )
    (data / "a.pdb").write_text("")
    mistyped = _check(tmp_path, ws)["inputs"]
    assert mistyped.status == "fail" and "parameters_dir" in mistyped.detail


def test_what_the_script_does_not_state_is_skipped_never_ok(tmp_path: Path) -> None:
    """A fact built at run time, or one with no site to check against, makes its check skipped, not a pass."""
    ws = _make(tmp_path, site={"partitions": []})
    for body in (
        'md-sim run "$CONFIG"\n',
        'for n in 2 3; do\n  md-sim run "configs/ala${n}.yaml"\ndone\n',
        "md-sim run configs/$(date +%F).yaml\n",
    ):
        checks = _check(tmp_path, ws, body)
        assert checks["config"].status == "skipped", body
        assert "not statically determinable" in checks["config"].detail
        assert checks["inputs"].status == "skipped"
    assert (checks["partition"].status, checks["venv"].status) == ("skipped", "skipped")

    dynamic_root = 'export MD_DATA_ROOT="${MD_DATA_ROOT:-$PWD/data}"\n' + RUN
    assert _check(tmp_path, ws, dynamic_root)["inputs"].status == "skipped"
    run_time_flag = _check(tmp_path, ws, "md-sim run configs/x.yaml --data-root $D\n")
    assert (run_time_flag["config"].status, run_time_flag["inputs"].status) == ("ok", "skipped")
    dyn_chdir = HEADER.replace("#SBATCH --job-name=t", "#SBATCH --job-name=t\n#SBATCH -D $HOME/x")
    assert _check(tmp_path, ws, RUN, dyn_chdir)["config"].status == "skipped"
    dyn_output = HEADER.replace("./slurm/output/%x-%j", "$HOME/out/%x-%j")
    assert _check(tmp_path, ws, RUN, dyn_output)["output"].status == "skipped"
    cpu = HEADER.replace("#SBATCH --gres=gpu:1\n", "")
    assert _check(tmp_path, ws, RUN, cpu)["gres"].status == "skipped"

    lab = tmp_path / "lab"
    no_site = _check(lab, _make(lab, site=None))
    assert (no_site["partition"].status, no_site["venv"].status) == ("skipped", "skipped")
