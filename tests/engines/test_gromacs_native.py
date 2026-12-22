import json
import stat
import subprocess
from pathlib import Path

import pytest

from md_simulations.config.base import GromacsNativeConfig
from md_simulations.engines.gromacs_native import GromacsNativeEngine, _parse_mdp
from md_simulations.run_layout import RunLayout

from .conftest import LOG

_FAKE_GMX = """#!/bin/sh
echo "$@" >> "$PWD/calls.txt"
if [ "$1" = mdrun ]; then touch md.xtc md.trr md.edr md.gro md.log; fi
"""


@pytest.fixture
def native_inputs(tmp_path: Path, lj_root: Path) -> dict[str, str]:
    """The absolute ``input_gro``, ``top`` and ``mdp`` of a tiny argon system, plus a fake ``gmx`` that logs its calls.

    :return: Config fields; ``gmx`` is the fake, which only mimics the files ``mdrun`` writes."""
    mdp = tmp_path / "md.mdp"
    mdp.write_text("integrator = md ; leap-frog\nnsteps = 10\n")
    gmx = tmp_path / "gmx"
    gmx.write_text(_FAKE_GMX)
    gmx.chmod(gmx.stat().st_mode | stat.S_IXUSR)
    return {
        "input_gro": str(lj_root / "a.gro"),
        "top": str(lj_root / "a.top"),
        "mdp": str(mdp),
        "gmx": str(gmx),
    }


def _engine(tmp_path: Path, inputs: dict[str, str], **fields) -> GromacsNativeEngine:
    """The engine of *inputs* writing below ``tmp_path / "out"``."""
    config = GromacsNativeConfig(system="argon", output_subdir="out", **inputs | fields)
    return GromacsNativeEngine(config, tmp_path, LOG)


def test_an_mdp_parses_to_lowercase_keys_without_comments(tmp_path: Path) -> None:
    """Keys are lower-cased and stripped, ``;`` comments and lines without ``=`` are dropped, and a value keeps its own ``=``."""
    mdp = tmp_path / "x.mdp"
    mdp.write_text(
        "; header\nIntegrator = md ; leap-frog\n\n  NSteps=500\nbare line\ndefine = -DA=1\n"
    )
    assert _parse_mdp(mdp) == {"integrator": "md", "nsteps": "500", "define": "-DA=1"}


def test_the_initial_frame_is_the_gro_written_as_a_pdb(
    tmp_path: Path, native_inputs: dict[str, str]
) -> None:
    """The input GRO's atoms land in ``initial_structure.pdb`` and their count is returned, without calling ``gmx``."""
    engine = _engine(tmp_path, native_inputs)
    out = tmp_path / "out"
    out.mkdir()

    assert engine._save_initial_frame(Path(native_inputs["input_gro"]), out) == 8
    assert RunLayout(out).initial.read_text().count("ATOM") == 8
    assert not (tmp_path / "calls.txt").exists()


def test_a_gmx_run_is_one_tracked_run_of_the_grompp_and_mdrun_calls(
    tmp_path: Path, native_inputs: dict[str, str]
) -> None:
    """``run()`` calls grompp then mdrun with the config's index and extras, and records the files they write."""
    index = tmp_path / "n.ndx"
    index.write_text("[ System ]\n1 2\n")
    engine = _engine(tmp_path, native_inputs, index=str(index), mdrun_extra=["-nt", "1"])
    out = engine.run()

    grompp, mdrun = (out / "calls.txt").read_text().splitlines()
    tpr = str(out / "topol.tpr")
    assert grompp == (
        f"grompp -f {native_inputs['mdp']} -c {native_inputs['input_gro']} "
        f"-p {native_inputs['top']} -o {tpr} -n {index}"
    )
    assert mdrun == f"mdrun -s {tpr} -deffnm md -nt 1"

    (run_json,) = (out / "tracking").glob("*/run.json")
    info = json.loads(run_json.read_text())
    names = {Path(a).name for a in info["artifacts"]}
    assert info["status"] == "finished"
    assert {"md.xtc", "md.trr", "md.edr", "md.gro", "md.log"} <= names
    assert RunLayout(out).initial.name in names


def test_a_missing_gmx_binary_raises_before_any_output(
    tmp_path: Path, native_inputs: dict[str, str]
) -> None:
    """Without the ``gmx`` binary the run stops with the module hint and creates no output folder."""
    engine = _engine(tmp_path, native_inputs, gmx="no-such-gmx-binary")
    with pytest.raises(RuntimeError, match="not found on PATH"):
        engine.run()

    assert not (tmp_path / "out").exists()


def test_a_failing_gmx_call_marks_the_run_failed_and_propagates(
    tmp_path: Path, native_inputs: dict[str, str]
) -> None:
    """A non-zero exit of ``gmx`` raises ``CalledProcessError`` and ends the tracked run as failed."""
    engine = _engine(tmp_path, native_inputs, gmx="false")
    with pytest.raises(subprocess.CalledProcessError):
        engine.run()

    (run_json,) = (tmp_path / "out" / "tracking").glob("*/run.json")
    assert json.loads(run_json.read_text())["status"] == "failed"


def test_an_unreadable_gro_gives_no_initial_frame_and_no_error(
    tmp_path: Path, native_inputs: dict[str, str]
) -> None:
    """A GRO that mdtraj cannot read is logged and returns ``None``, so the run goes on to ``gmx`` and its own diagnosis."""
    bad = tmp_path / "bad.gro"
    bad.write_text("not a gro file\n")

    assert _engine(tmp_path, native_inputs)._save_initial_frame(bad, tmp_path) is None
