"""``CGSchNetEngine`` on a fake checkpoint and a fake mlcg ``LangevinSimulation``: no mlcg, no data files."""

import csv
import json
import logging
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import mdtraj as md
import numpy as np
import pytest
import torch

from md_simulations.cgschnet import engine as engine_module
from md_simulations.cgschnet.engine import (
    _build_output_topology,
    _IncrementalTrajectoryWriter,
    _replica_suffix,
)
from md_simulations.cgschnet.masses import MassConvention
from md_simulations.cgschnet.potential import CGSchNetCheckpoint
from md_simulations.engines import build_engine
from md_simulations.run_layout import RunLayout
from md_simulations.tracking import CsvTracker

from .fakes import _checkpoint_config, _topology, _write_checkpoint

LOG = logging.getLogger("test")
GRAPH = {"flash": True, "compile": False, "cuda_graph": True}
N_BEADS = 6


@pytest.fixture
def engine_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> SimpleNamespace:
    """Run the engine on the fake checkpoint, with mlcg's ``LangevinSimulation`` replaced by a stand-in.

    The stand-in records its keyword arguments and writes the export chunk mlcg would: replica ``r``
    frame ``f`` sits at ``r + f`` Angstrom with energy ``10 r + f + 1`` and unit forces ``r + 1``, all in
    kcal/mol and Angstrom.

    :return: ``run(name, **overrides)`` returns the output folder of a run of 30 steps saved every 10;
        ``langevin`` holds the last constructor arguments and ``loads`` the ``model_device`` of every
        checkpoint load (which then reads onto the CPU, whatever it was asked for)."""
    state = SimpleNamespace(langevin={}, loads=[], configurations=[])

    class FakeLangevin:
        def __init__(self, **kwargs) -> None:
            state.langevin = kwargs

        def attach_model_and_configurations(self, model, configurations, beta) -> None:
            state.configurations = configurations

        def simulate(self) -> None:
            kwargs, n = state.langevin, len(state.configurations)
            frames = kwargs["n_timesteps"] // kwargs["save_interval"]
            r, f = np.meshgrid(np.arange(n), np.arange(frames), indexing="ij")
            prefix = kwargs["filename"]
            np.save(
                f"{prefix}_coords_0000.npy",
                np.broadcast_to(
                    (r + f).astype(np.float32)[..., None, None], (n, frames, N_BEADS, 3)
                ),
            )
            np.save(f"{prefix}_potential_0000.npy", 10.0 * r + f + 1)
            np.save(
                f"{prefix}_forces_0000.npy",
                np.broadcast_to((r + 1.0)[..., None, None], (n, frames, N_BEADS, 3)),
            )
            kwargs["save_subroutine"]()

    simulation = types.ModuleType("mlcg.simulation")
    simulation.LangevinSimulation = FakeLangevin
    mlcg = types.ModuleType("mlcg")
    mlcg.simulation = simulation
    monkeypatch.setitem(sys.modules, "mlcg", mlcg)
    monkeypatch.setitem(sys.modules, "mlcg.simulation", simulation)
    monkeypatch.setattr(engine_module, "_preload_nvrtc_libraries", lambda: None)

    load = CGSchNetCheckpoint.load.__func__

    def spy(cls, config, data_root, *, model_device="cpu", **kwargs):
        state.loads.append(model_device)
        return load(cls, config, data_root, model_device="cpu", **kwargs)

    monkeypatch.setattr(CGSchNetCheckpoint, "load", classmethod(spy))

    def run(name: str = "run", **overrides) -> Path:
        data_root = tmp_path / name
        data_root.mkdir()
        _write_checkpoint(data_root)
        fields = {"num_steps": 30, "output_freq": 10, "device": "cpu", "masses_unit": "amu"}
        config = _checkpoint_config(**{**fields, **overrides})
        return build_engine(config, data_root, LOG).run()

    state.run = run
    return state


def _runs(root: Path) -> dict[str, tuple[dict, list[tuple[int, str, float]]]]:
    """Every tracked run under ``root`` by name: its ``run.json`` and its ``(step, key, value)`` rows."""
    runs = {}
    for info_file in sorted(root.glob("tracking/*/run.json")):
        info = json.loads(info_file.read_text())
        with (info_file.parent / "metrics.csv").open(newline="") as f:
            rows = [(int(step), key, float(value)) for step, key, value in list(csv.reader(f))[1:]]
        runs[info["name"]] = (info, rows)
    return runs


@pytest.mark.parametrize("n_replicas", [1, 2])
def test_run_writes_the_layout_and_one_tracked_run_per_replica(
    engine_run: SimpleNamespace, n_replicas: int
) -> None:
    """A run loads its checkpoint once on its own device and leaves each replica's files and tracked run in the layout."""
    root = engine_run.run(n_replicas=n_replicas)
    assert engine_run.loads == ["cpu"]
    assert len(engine_run.configurations) == n_replicas

    runs = _runs(root)
    assert len(runs) == n_replicas
    if n_replicas > 1:
        assert list(runs) == ["r00", "r01"]
    for r, (info, rows) in enumerate(runs.values()):
        layout = RunLayout(root, _replica_suffix(r, n_replicas))
        files = [layout.trajectory, layout.energies, layout.forces, layout.initial, layout.final]
        assert all(path.is_file() for path in files)
        assert {Path(a) for a in info["artifacts"]} == set(layout.outputs())
        assert info["status"] == "finished"
        first = [(s, v) for s, k, v in rows if k == "energy/potential"][0]
        assert first == pytest.approx((10, 4.184 * (10 * r + 1)))
        assert len(layout.energies.read_text().splitlines()) == 1 + 3
    assert RunLayout(root).summary.is_file()


def test_writer_logs_each_replica(tmp_path: Path) -> None:
    """The trajectory writer logs every saved frame to its own replica's run, in kJ/mol and kJ/mol/nm."""
    raw = tmp_path / "raw"
    raw.mkdir()
    np.save(raw / "sim_coords_0000.npy", np.zeros((2, 3, 4, 3), dtype=np.float32))
    np.save(raw / "sim_potential_0000.npy", np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    np.save(
        raw / "sim_forces_0000.npy",
        np.ones((2, 3, 4, 3)) * np.array([1.0, 2.0])[:, None, None, None],
    )
    runs = CsvTracker().start_group(
        root=tmp_path,
        group="ala5/ala5_CGSchNet_330K",
        names=["r00", "r01"],
        tags=["cgschnet"],
        configs=[{}, {}],
    )

    writer = _IncrementalTrajectoryWriter(tmp_path, raw, "sim", 10, 4.184, 3, 2, runs)
    writer.close()
    for run in runs:
        run.finish()

    logged = _runs(tmp_path)
    assert list(logged) == ["r00", "r01"]
    for r, (_, rows) in enumerate(logged.values()):
        potentials = [(step, value) for step, key, value in rows if key == "energy/potential"]
        assert potentials == pytest.approx(
            [(10, 4.184 * (3 * r + 1)), (20, 4.184 * (3 * r + 2)), (30, 4.184 * (3 * r + 3))]
        )
        # 1 kcal/mol/A is 4.184 / 0.1 kJ/mol/nm.
        assert [v for _, key, v in rows if key == "force/rms"] == pytest.approx(
            [41.84 * (r + 1)] * 3
        )


def test_replica_suffix_layout(tmp_path: Path) -> None:
    """One replica has no file suffix, several have a zero-padded ``_NN`` that the layout turns into the file names."""
    assert _replica_suffix(0, 1) == ""
    assert RunLayout(tmp_path, _replica_suffix(0, 1)).forces.name == "forces.npy"

    suffixes = [_replica_suffix(r, 3) for r in range(3)]
    assert suffixes == ["_00", "_01", "_02"]
    assert [RunLayout(tmp_path, s).forces.name for s in suffixes] == [
        "forces_00.npy",
        "forces_01.npy",
        "forces_02.npy",
    ]
    assert "forces_01.npy" in [p.name for p in RunLayout(tmp_path, suffixes[1]).outputs()]
    assert _replica_suffix(5, 101) == "_005"


def test_cgschnet_facts(tmp_path: Path) -> None:
    """A run's ``run_facts.json`` records 0 constraints, not a missing value, with its bead count and target temperature."""
    config = _checkpoint_config(temperature=320.0)
    engine = build_engine(config, tmp_path, LOG)

    engine._write_summary(tmp_path, 7, MassConvention("amu", "kcal/mol"), None)

    facts = RunLayout(tmp_path).read_facts()
    assert facts == {
        "engine": "cgschnet",
        "temperature": 320.0,
        "n_constraints": 0,
        "n_particles": 7,
    }
    assert facts["n_constraints"] is not None


def test_output_topology_follows_the_checkpoint_bead_topology(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The checkpoint's bead topology is the output topology when its bead count matches, else a generic chain."""
    top = _topology(["ALA", "ALA"], ("N", "CA", "C"))
    assert _build_output_topology(top, top.n_atoms, LOG) is top

    with caplog.at_level(logging.WARNING):
        generic = _build_output_topology(top, 3, LOG)
    assert generic.n_atoms == 3 and {a.name for a in generic.atoms} == {"CA"}
    assert "synthesizing a generic bead topology" in caplog.text
    assert isinstance(generic, md.Topology)


def test_cuda_graph_is_taken_only_where_it_can_run(
    engine_run: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Automatic or true ``cuda_graph`` on CUDA in float32 gets the fused-kernel options; automatic on the CPU logs one line, false none."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    root = engine_run.run("default", device="cuda")
    assert engine_run.langevin["optimize"] == GRAPH
    assert engine_run.langevin["specialize_priors"] is True
    assert "CUDA graph:       yes (fused kernels)\n" in RunLayout(root).summary.read_text()
    assert engine_run.loads == ["cuda"]
    engine_run.run("on", device="cuda", cuda_graph=True)
    assert engine_run.langevin["optimize"] == GRAPH

    with caplog.at_level(logging.INFO):
        root = engine_run.run("cpu", device="cpu")
    assert engine_run.langevin["optimize"] is None
    assert [r.message for r in caplog.records if "No CUDA graph" in r.message] == [
        "No CUDA graph, mlcg runs the plain model: the device is cpu, not CUDA."
    ]
    assert (
        "CUDA graph:       no (the device is cpu, not CUDA)\n"
        in RunLayout(root).summary.read_text()
    )

    caplog.clear()
    engine_run.run("off", device="cuda", cuda_graph=False)
    assert engine_run.langevin["optimize"] is None
    assert "No CUDA graph" not in caplog.text


def test_cuda_graph_true_without_cuda_raises(
    engine_run: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``cuda_graph: true`` raises when torch sees no CUDA device, before the checkpoint is read."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="CUDA is not available"):
        engine_run.run(device="cuda", cuda_graph=True)
    assert engine_run.loads == []


@pytest.mark.parametrize("masses_unit, dt", [("amu", 0.002 / 0.0488882), ("model", 0.002)])
def test_timestep_follows_the_stored_mass_unit(
    engine_run: SimpleNamespace, masses_unit: str, dt: float
) -> None:
    """amu masses put 0.002 ps at 0.041 AKMA units; kcal/mol ps^2/A^2 masses keep it at 0.002 ps."""
    engine_run.run(masses_unit=masses_unit, timestep=0.002)
    assert engine_run.langevin["dt"] == pytest.approx(dt, rel=1e-5)
