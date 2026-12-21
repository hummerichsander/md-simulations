import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from md_simulations.cgschnet.embeddings import extract_atom_types, residue_type_table
from md_simulations.cgschnet.map import build_cg_structure, load_mapping
from md_simulations.cgschnet.masses import MassConvention
from md_simulations.config.base import CGSchNetConfig
from md_simulations.engines import build_engine


def _config() -> CGSchNetConfig:
    """Build a CGSchNet config for tests (no external files required)."""
    return CGSchNetConfig(
        system="cln",
        output_subdir="cln/CGSchNet",
        input_pdb="cg.pdb",
        model_file="model.pt",
        configurations_file="configs.pt",
    )


_TINY_PDB = """\
ATOM      1  N   ALA A   1       0.000   0.000   0.000  1.00  0.00           N
ATOM      2  CA  ALA A   1       1.458   0.000   0.000  1.00  0.00           C
ATOM      3  C   ALA A   1       2.009   1.420   0.000  1.00  0.00           C
ATOM      4  O   ALA A   1       1.251   2.390   0.000  1.00  0.00           O
ATOM      5  N   GLY A   2       3.332   1.548   0.000  1.00  0.00           N
ATOM      6  CA  GLY A   2       3.999   2.842   0.000  1.00  0.00           C
ATOM      7  C   GLY A   2       5.510   2.720   0.000  1.00  0.00           C
ATOM      8  O   GLY A   2       6.055   1.629   0.000  1.00  0.00           O
TER
END
"""


def test_cgschnet_config() -> None:
    """The CGSchNet config skips minimization and defaults to one replica."""
    config = _config()
    assert config.minimize_energy is False
    assert config.model_energy_unit == "kcal/mol"
    assert config.n_replicas == 1


def test_cg_slicing_map(tmp_path: Path, cg_mapping_file: Path) -> None:
    """The slicing mapper keeps one Cα bead per residue with its embedding."""
    pdb = tmp_path / "tiny.pdb"
    pdb.write_text(_TINY_PDB)

    mapping = load_mapping(cg_mapping_file)
    cg, types = build_cg_structure(pdb, mapping)

    assert cg.n_atoms == 2  # one CA per residue
    assert types.tolist() == [mapping[("ALA", "CA")], mapping[("GLY", "CA")]]
    assert types.dtype == np.int64


class _FakeAtomicData:
    """Stand-in for an mlcg AtomicData exposing ``atom_types``."""

    def __init__(self, atom_types) -> None:
        self.atom_types = atom_types


@pytest.mark.parametrize(
    "obj",
    [
        [1, 2, 3],
        np.array([1, 2, 3]),
        np.array([[1], [2], [3]]),  # squeezes to 1-D
        {"atom_types": [1, 2, 3]},
        {"embeddings": np.array([1, 2, 3])},
        [_FakeAtomicData([1, 2, 3])],  # list of AtomicData → first element
        _FakeAtomicData(np.array([1, 2, 3])),
    ],
)
def test_extract_atom_types(obj) -> None:
    """atom types are recovered from the shapes a released config may take."""
    out = extract_atom_types(obj)
    assert out.tolist() == [1, 2, 3]
    assert out.dtype == np.int64


def test_extract_atom_types_errors() -> None:
    """Unrecognised dict keys and non-1-D data raise clear errors."""
    with pytest.raises(KeyError):
        extract_atom_types({"coords": [1, 2, 3]})
    with pytest.raises(ValueError):
        extract_atom_types(np.zeros((3, 3)))


def test_residue_type_table() -> None:
    """The residue→type table is built and per-residue conflicts are reported."""
    table, conflicts = residue_type_table(["ALA", "GLY", "ALA", "GLY"], np.array([1, 8, 1, 9]))
    assert table == {"ALA": 1, "GLY": 8}  # first-seen wins
    assert conflicts == {"GLY": [8, 9]}  # terminal/special variant flagged

    with pytest.raises(ValueError):
        residue_type_table(["ALA"], np.array([1, 2]))


def test_cgschnet_dispatch() -> None:
    """Selecting the cgschnet engine dispatches to CGSchNetEngine without importing torch or mlcg."""
    from md_simulations.cgschnet.engine import CGSchNetEngine

    engine = build_engine(_config(), Path("/data"), logging.getLogger("test"))
    assert isinstance(engine, CGSchNetEngine)


def test_output_topology_follows_the_checkpoint_bead_topology(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The checkpoint's bead topology is the output topology when its bead count matches, else a generic chain."""
    import mdtraj as md

    from md_simulations.cgschnet.engine import _build_output_topology

    pdb = tmp_path / "tiny.pdb"
    pdb.write_text(_TINY_PDB)
    top = md.load_topology(str(pdb))
    logger = logging.getLogger("test")

    assert _build_output_topology(top, top.n_atoms, logger) is top

    with caplog.at_level(logging.WARNING):
        generic = _build_output_topology(top, 3, logger)
    assert generic.n_atoms == 3
    assert {a.name for a in generic.atoms} == {"CA"}
    assert "synthesizing a generic bead topology" in caplog.text


def test_cuda_graph_defaults_to_off() -> None:
    """An existing config loads unchanged: no CUDA graph, so recorded runs keep the plain model."""
    assert _config().cuda_graph is False


@pytest.mark.parametrize(
    "overrides", [{"dtype": "float64"}, {"device": "cpu"}, {"dtype": "float64", "device": "cpu"}]
)
def test_cuda_graph_needs_float32_on_cuda(overrides: dict) -> None:
    """``cuda_graph`` is refused with float64 or a non-CUDA device, and accepted with float32 on cuda."""
    base = _config().model_dump()
    with pytest.raises(ValidationError, match="cuda_graph"):
        CGSchNetConfig(**{**base, "cuda_graph": True, **overrides})
    assert CGSchNetConfig(**{**base, "cuda_graph": False, **overrides}).cuda_graph is False
    assert CGSchNetConfig(**{**base, "cuda_graph": True, "device": "cuda:1"}).cuda_graph is True


def _run_engine(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, masses: float = 12.0, **overrides
) -> dict:
    """Run ``simulate`` against a fake mlcg and return the keyword arguments of ``LangevinSimulation``.

    :param masses: The mass every bead of the fake configurations stores."""
    from md_simulations.cgschnet import engine as engine_module
    from md_simulations.cgschnet.potential import CGSchNetCheckpoint

    seen: dict = {}

    class FakeLangevin:
        def __init__(self, **kwargs) -> None:
            seen.update(kwargs)

        def attach_model_and_configurations(self, model, configurations, beta) -> None:
            seen["attached"] = True

        def simulate(self) -> None:
            seen["simulated"] = True

    simulation = types.ModuleType("mlcg.simulation")
    simulation.LangevinSimulation = FakeLangevin
    mlcg = types.ModuleType("mlcg")
    mlcg.simulation = simulation
    monkeypatch.setitem(sys.modules, "mlcg", mlcg)
    monkeypatch.setitem(sys.modules, "mlcg.simulation", simulation)

    config = CGSchNetConfig(
        **{**_config().model_dump(), "num_steps": 10, "output_freq": 5, **overrides}
    )
    bead = types.SimpleNamespace(pos=types.SimpleNamespace(shape=(4, 3)), masses=np.full(4, masses))
    checkpoint = types.SimpleNamespace(
        config=config,
        model=object(),
        energy_unit="kcal/mol",
        bead_topology=None,
        configurations=[bead],
        initial=lambda n: [bead] * n,
    )
    monkeypatch.setattr(CGSchNetCheckpoint, "load", classmethod(lambda cls, *a, **k: checkpoint))
    monkeypatch.setattr(engine_module, "_preload_nvrtc_libraries", lambda: None)
    monkeypatch.setattr(engine_module, "_build_output_topology", lambda *a: None)
    monkeypatch.setattr(engine_module.CGSchNetEngine, "_write_initial_structures", lambda *a: None)

    engine = build_engine(config, tmp_path, logging.getLogger("test"))
    tmp_path.mkdir(parents=True, exist_ok=True)
    engine.simulate(tmp_path, [])
    assert seen["attached"] and seen["simulated"]
    return seen


def test_engine_passes_cuda_graph_to_mlcg(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """``optimize`` is None by default and the fused-kernel CUDA-graph dict with ``cuda_graph: true``."""
    off = _run_engine(monkeypatch, tmp_path / "off")
    assert off["optimize"] is None
    assert off["specialize_priors"] is True

    on = _run_engine(monkeypatch, tmp_path / "on", cuda_graph=True)
    assert on["optimize"] == {"flash": True, "compile": False, "cuda_graph": True}
    assert on["specialize_priors"] is True


@pytest.mark.parametrize("masses, dt", [(12.0, 0.002 / 0.0488882), (12.0 / 418.4, 0.002)])
def test_engine_timestep_follows_the_stored_mass_unit(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, masses: float, dt: float
) -> None:
    """amu masses put 0.002 ps at 0.041 AKMA units; kcal/mol ps^2/A^2 masses keep it at 0.002 ps."""
    seen = _run_engine(monkeypatch, tmp_path, masses=masses, timestep=0.002)
    assert seen["dt"] == pytest.approx(dt, rel=1e-5)


@pytest.mark.parametrize("cuda_graph, line", [(False, "no"), (True, "yes (fused kernels)")])
def test_summary_names_the_cuda_graph(tmp_path: Path, cuda_graph: bool, line: str) -> None:
    """``simulation_summary.txt`` has a ``CUDA graph:`` line that states the choice."""
    config = CGSchNetConfig(**{**_config().model_dump(), "cuda_graph": cuda_graph})
    engine = build_engine(config, tmp_path, logging.getLogger("test"))
    engine._write_summary(tmp_path, 4, MassConvention("amu", "kcal/mol"))
    text = next(tmp_path.glob("*summary*.txt")).read_text()
    assert f"CUDA graph:       {line}\n" in text
