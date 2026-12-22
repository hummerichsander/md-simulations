import json
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest
import yaml

from md_simulations.core.system import BuiltSystem
from md_simulations.sampling.equilibrate_h_bonds import equilibrate_trajectory, main
from md_simulations.sampling.h_bond_system import bond_groups, count_trajectory_frames

N_FRAMES = 6


@pytest.fixture
def files(h_bond_system, tmp_path: Path) -> dict[str, Path]:
    """Write the built topology and a six-frame jittered ``.trr`` of it, and the config YAML.

    :return: The paths under ``topology``, ``trajectory`` and ``config``, and the jittered
        coordinates under ``positions``."""
    x = h_bond_system.positions
    rng = np.random.default_rng(0)
    positions = np.repeat(x[None], N_FRAMES, axis=0) + rng.normal(0, 0.005, (N_FRAMES, len(x), 3))
    top = md.Topology.from_openmm(h_bond_system.built.topology)
    paths = {
        "topology": tmp_path / "built.pdb",
        "trajectory": tmp_path / "in.trr",
        "config": tmp_path / "ala3.yaml",
    }
    md.Trajectory(x.astype(np.float32), top).save_pdb(str(paths["topology"]))
    md.Trajectory(positions.astype(np.float32), top).save(str(paths["trajectory"]))
    paths["config"].write_text(yaml.safe_dump(h_bond_system.config.model_dump(mode="json")))

    return paths | {"positions": positions}


def _equilibrate(h_bond_system, files, out: Path, **kwargs):
    """Run ``equilibrate_trajectory`` for 10 steps per frame on the Reference platform."""
    built, config = h_bond_system.built, h_bond_system.config
    simulation = BuiltSystem(built.topology, built.system, h_bond_system.positions).simulation(
        config.temperature, friction=1.0, timestep=0.0005, seed=3, platform="Reference"
    )
    return equilibrate_trajectory(
        str(files["trajectory"]),
        str(files["topology"]),
        out,
        simulation,
        h_bond_system.movers,
        h_bond_system.anchors,
        h_bond_system.r0,
        temperature=config.temperature,
        timestep=0.0005,
        equilibration_time=0.005,
        seed=3,
        **kwargs,
    )


def test_a_written_trajectory_round_trips_with_its_diagnostics(h_bond_system, files) -> None:
    """The frame count, the per-bond shapes and the logged metrics are what the signature promises."""
    out = files["trajectory"].parent / "out" / "equilibrated.trr"
    groups = bond_groups(h_bond_system.built.topology, h_bond_system.movers, h_bond_system.anchors)
    n, before, after, final = _equilibrate(h_bond_system, files, out, chunk=4, groups=groups)

    assert n == N_FRAMES == count_trajectory_frames(str(out), str(files["topology"]))
    assert before.shape == after.shape == h_bond_system.movers.shape
    assert final["width/out_pm"] > 0
    assert {
        "energy/in_kJ_mol",
        "energy/out_kJ_mol",
        "energy/drop_kJ_mol",
        "width/N-H_out_pm",
    } <= set(final)


def test_start_stop_and_stride_pick_the_input_frames(h_bond_system, files) -> None:
    """The frozen atoms of each output frame are those of the input frame the selection names."""
    out = files["trajectory"].parent / "out" / "selected.trr"
    n, *_ = _equilibrate(h_bond_system, files, out, start=1, stop=5, stride=2, chunk=1)

    written = md.load(str(out), top=str(files["topology"])).xyz
    frozen = np.setdiff1d(np.arange(written.shape[1]), h_bond_system.movers)
    expected = files["positions"][[1, 3]][:, frozen].astype(np.float32)
    assert n == len(written) == 2
    np.testing.assert_allclose(written[:, frozen], expected, rtol=0, atol=1e-6)


def test_a_foreign_topology_and_an_empty_selection_are_refused(h_bond_system, files) -> None:
    """A config that indexes past the topology, or a window past the end, is an error."""
    out = files["trajectory"].parent / "out" / "refused.trr"

    with pytest.raises(ValueError, match="not the same system"):
        small = files["topology"].with_name("small.pdb")
        top = md.Topology.from_openmm(h_bond_system.built.topology).subset(np.arange(5))
        md.Trajectory(np.zeros((1, 5, 3), dtype=np.float32), top).save_pdb(str(small))
        _equilibrate(h_bond_system, files | {"topology": small}, out)
    with pytest.raises(ValueError, match="no frames selected"):
        _equilibrate(h_bond_system, files, out, start=2, stop=2)


class TestMain:
    """The command, run in-process against the ALA tripeptide."""

    @staticmethod
    def _run(
        h_bond_system, files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *extra: str
    ) -> Path:
        """Run ``main`` on the written files from an empty directory.

        :return: The output trajectory path."""
        out = tmp_path / "out" / "equilibrated.trr"
        argv = [
            "md-sim-equilibrate-hbonds", str(files["config"]),
            "--trajectory", str(files["trajectory"]), "--topology", str(files["topology"]),
            "-o", str(out), "--time", "0.005", "--platform", "Reference",
            "--data-root", str(h_bond_system.data_root), *extra,
        ]  # fmt: skip
        monkeypatch.chdir(tmp_path)
        monkeypatch.setattr("sys.argv", argv)
        main()
        return out

    def test_a_default_run_writes_its_csv_track_beside_the_output(
        self, h_bond_system, files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without a workspace the run lands in ``tracking/<stem>/`` and is marked finished."""
        out = self._run(h_bond_system, files, tmp_path, monkeypatch)

        directory = out.parent / "tracking" / out.stem
        state = json.loads((directory / "run.json").read_text())
        assert state["status"] == "finished"
        assert state["artifacts"] == [str(out.resolve())]
        assert (directory / "metrics.csv").read_text().splitlines()[0] == "step,key,value"
        assert count_trajectory_frames(str(out), str(files["topology"])) == N_FRAMES

    def test_a_shard_writes_only_its_contiguous_block(
        self, h_bond_system, files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Shard 1 of 2 takes the second half of the input, frozen atoms and all."""
        out = self._run(
            h_bond_system, files, tmp_path, monkeypatch, "--shard", "1", "--n-shards", "2",
            "--no-tracking",
        )  # fmt: skip

        written = md.load(str(out), top=str(files["topology"])).xyz
        frozen = np.setdiff1d(np.arange(written.shape[1]), h_bond_system.movers)
        expected = files["positions"][N_FRAMES // 2 :][:, frozen].astype(np.float32)
        np.testing.assert_allclose(written[:, frozen], expected, rtol=0, atol=1e-6)
        assert not (out.parent / "tracking").exists()

    def test_an_unknown_tracker_is_a_usage_error(
        self, h_bond_system, files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A tracker name nothing provides stops the command before any work."""
        with pytest.raises(SystemExit) as exc:
            self._run(h_bond_system, files, tmp_path, monkeypatch, "--tracker", "nonesuch")
        assert exc.value.code == 2
        assert not (tmp_path / "out" / "equilibrated.trr").exists()

    def test_a_missing_input_is_a_usage_error(
        self, h_bond_system, files, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A trajectory path that does not exist is named in the usage error, not left to mdtraj."""
        with pytest.raises(SystemExit) as exc:
            self._run(
                h_bond_system, files | {"trajectory": tmp_path / "gone.trr"}, tmp_path, monkeypatch
            )
        assert exc.value.code == 2
