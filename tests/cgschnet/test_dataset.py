"""``cgschnet.dataset``: projecting all-atom runs onto CG beads, paired frame by frame, in the model's unit."""

from pathlib import Path

import mdtraj as md
import numpy as np
import pytest

from md_simulations.cgschnet import dataset as dataset_module
from md_simulations.cgschnet.dataset import (
    bead_indices,
    build_dataset,
    cg_native,
    cg_trajectory,
    frame_selection,
    read_all_atom,
)
from md_simulations.cgschnet.dataset_io import NM_TO_ANGSTROM, force_scale
from md_simulations.core.forces import FORCES_FILE, ForceWriter
from md_simulations.run_layout import RunLayout

BEAD_NAMES = ["N", "CA", "CB", "C", "O"]
KJNM_TO_KCALA = force_scale("kcal/mol")


def _topologies(n_res: int = 3) -> tuple[md.Topology, md.Topology]:
    """An all-atom topology in AMBER order and a CG one in mlcg order.

    AMBER emits ``N, CA, C, O, CB`` per residue while mlcg wants ``N, CA, CB, C, O``, so
    the two orders genuinely differ and the mapping has to be by name, not position."""
    topologies = []
    for names in (["N", "CA", "C", "O", "CB"], BEAD_NAMES):
        topology = md.Topology()
        chain = topology.add_chain()
        for i in range(n_res):
            residue = topology.add_residue("ALA", chain, resSeq=i + 1)
            for name in names:
                element = {"N": md.element.nitrogen, "O": md.element.oxygen}.get(
                    name, md.element.carbon
                )
                topology.add_atom(name, element, residue)
        topologies.append(topology)
    return topologies[0], topologies[1]


def _fake_run(tmp_path: Path, n_frames: int = 40, n_res: int = 3) -> tuple[Path, int]:
    """Write a run directory whose frame *k* has every coordinate *k* nm and every force -*k* kJ/mol/nm.

    Any misalignment between the two streams is then visible in a single value.

    :return: The run directory and its atom count."""
    aa, _ = _topologies(n_res)
    run = tmp_path / "run"
    run.mkdir()
    xyz = np.repeat(np.arange(n_frames, dtype=np.float32), aa.n_atoms * 3)
    traj = md.Trajectory(xyz.reshape(n_frames, aa.n_atoms, 3), aa)
    traj.save_dcd(str(run / "trajectory.dcd"))
    traj[0].save_pdb(str(run / "initial_structure.pdb"))

    writer = ForceWriter(run / FORCES_FILE, aa.n_atoms)
    for k in range(n_frames):
        writer.write(np.full((aa.n_atoms, 3), -float(k), dtype=np.float32))
    writer.close()

    (run / "simulation_summary.txt").write_text("Temperature: 330.0 K\nConstraints:  1,234\n")
    RunLayout(run).write_facts("amber", 350.0, 0, aa.n_atoms)
    return run, aa.n_atoms


def _bead_pdb(tmp_path: Path, n_res: int = 2) -> Path:
    """Write the CG bead topology of :func:`_topologies` as a PDB."""
    _, cg = _topologies(n_res)
    path = tmp_path / "bead.pdb"
    md.Trajectory(np.zeros((1, cg.n_atoms, 3), dtype=np.float32), cg).save_pdb(str(path))
    return path


def test_bead_indices_follow_cg_order_not_all_atom_order() -> None:
    """CG slot order is N, CA, CB, C, O while AMBER stores N, CA, C, O, CB."""
    aa, cg = _topologies(n_res=2)
    assert bead_indices(aa, cg).tolist() == [0, 1, 4, 2, 3, 5, 6, 9, 7, 8]


def test_frame_selection_takes_strides_and_explicit_indices(tmp_path: Path) -> None:
    """Stride, start and stop select a slice; an index file selects its frames, sorted."""
    assert frame_selection(10, stride=3).tolist() == [0, 3, 6, 9]
    assert frame_selection(10, stride=2, start=4).tolist() == [4, 6, 8]
    assert frame_selection(10, stride=1, start=2, stop=5).tolist() == [2, 3, 4]
    assert frame_selection(10, stride=1, stop=100).tolist() == list(range(10))

    np.save(tmp_path / "idx.npy", np.array([7, 1, 3], dtype=np.int64))
    assert frame_selection(10, frame_indices=tmp_path / "idx.npy").tolist() == [1, 3, 7]


@pytest.mark.parametrize(("chunk", "stride"), [(3, 5), (100, 1)])
def test_coordinates_and_forces_stay_paired_under_stride(
    tmp_path: Path, chunk: int, stride: int
) -> None:
    """Each force is the negative partner of its own coordinate, since ``iterload(chunk, stride)`` spans c*s file frames."""
    run, n_atoms = _fake_run(tmp_path)
    selection = frame_selection(40, stride=stride)
    coords, forces = read_all_atom(run, run / "initial_structure.pdb", n_atoms, chunk, selection)

    assert len(coords) == len(selection)
    assert np.allclose(coords[:, 0, 0], selection * NM_TO_ANGSTROM)
    assert np.allclose(forces[:, 0, 0], -selection * KJNM_TO_KCALA)


def test_cg_trajectories_come_back_in_nm_on_the_beads_only(tmp_path: Path) -> None:
    """10 Angstrom is 1 nm, and the native reference keeps the bead atoms in CG order."""
    aa, cg = _topologies(n_res=2)
    bead_pdb = _bead_pdb(tmp_path)
    traj = cg_trajectory(np.full((4, cg.n_atoms, 3), 10.0, dtype=np.float32), bead_pdb)
    assert traj.n_frames == 4
    assert np.allclose(traj.xyz, 1.0)

    xyz = np.arange(aa.n_atoms * 3, dtype=np.float32).reshape(1, aa.n_atoms, 3) / 100.0
    native = tmp_path / "native.pdb"
    md.Trajectory(xyz, aa).save_pdb(str(native))
    indices = bead_indices(aa, cg)
    projected = cg_native(native, indices, bead_pdb)
    assert projected.n_atoms == cg.n_atoms
    assert np.allclose(projected.xyz[0], md.load(str(native)).xyz[0][indices], atol=1e-3)


@pytest.mark.parametrize(("unit", "factor"), [(None, KJNM_TO_KCALA), ("kJ/mol", 0.1)])
def test_a_dataset_is_in_the_models_unit_throughout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unit: str | None, factor: float
) -> None:
    """MD forces, delta forces and the recorded unit all follow the config's unit; kcal/mol without one.

    Run facts win over the summary text, so the recorded temperature is the facts' 350 K."""
    run, _ = _fake_run(tmp_path, n_frames=6, n_res=2)
    written: dict = {}
    # The force map is the bead selection itself, the prior a constant and the h5 write a recorder.
    monkeypatch.setattr(
        dataset_module, "build_force_map", lambda c, f, matrix, *a, **kw: (matrix, 0)
    )
    monkeypatch.setattr(
        dataset_module, "prior_forces_from_config", lambda c, *a, **kw: np.full(c.shape, 0.25)
    )
    monkeypatch.setattr(dataset_module, "cg_embeddings", lambda *a, **kw: np.arange(10))
    monkeypatch.setattr(
        dataset_module, "write_h5", lambda *args: written.update(energy_unit=args[-1])
    )
    config = None
    if unit is not None:
        config = tmp_path / "cgschnet.yaml"
        config.write_text(
            "engine: cgschnet\nsystem: s\noutput_subdir: s/out\ninput_pdb: cg.pdb\n"
            f"model_file: m.pt\nconfigurations_file: c.pt\nmodel_energy_unit: {unit}\n"
        )

    out = tmp_path / "out"
    meta = build_dataset(
        run,
        _bead_pdb(tmp_path),
        out,
        cgschnet_config=config,
        data_root=tmp_path if config else None,
    )

    forces = np.load(out / "cg_forces.npy")
    assert np.allclose(forces[:, 0, 0], -np.arange(6) * factor)
    assert meta["units"] == {"positions": "angstrom", "forces": f"{unit or 'kcal/mol'}/angstrom"}
    assert meta["temperature"] == 350.0
    if unit is None:
        assert not (out / "cg_delta_forces.npy").exists()
    else:
        assert np.allclose(np.load(out / "cg_delta_forces.npy"), forces - 0.25)
        assert written["energy_unit"] == unit


def test_a_run_without_facts_falls_back_to_its_summary_text(tmp_path: Path) -> None:
    """Older runs have no ``run_facts.json``, and the summary's thousands separator is not a decimal point.

    A misread constraint count is a plausible wrong number in the dataset's metadata, not an error."""
    (tmp_path / "simulation_summary.txt").write_text("Temperature: 310.0 K\nConstraints:  1,234\n")
    assert RunLayout(tmp_path).read_facts() is None
    assert dataset_module._run_temperature(tmp_path) == 310.0
    assert dataset_module._run_constraints(tmp_path) == 1234

    (tmp_path / "simulation_summary.txt").write_text("nothing here\n")
    assert dataset_module._run_temperature(tmp_path) is None
    assert dataset_module._run_constraints(tmp_path) is None


def test_a_cg_bead_missing_from_the_all_atom_topology_raises() -> None:
    """A bead with no all-atom atom of that name cannot be mapped."""
    aa, _ = _topologies(n_res=2)
    extra = md.Topology()
    residue = extra.add_residue("ALA", extra.add_chain(), resSeq=1)
    extra.add_atom("ZZ", md.element.carbon, residue)
    with pytest.raises(ValueError, match="matched"):
        bead_indices(aa, extra)


def test_frame_selection_rejects_options_it_cannot_honour(tmp_path: Path) -> None:
    """Conflicting, duplicate, out-of-range, non-integer, empty and non-positive selections raise."""
    path = tmp_path / "idx.npy"
    np.save(path, np.array([1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="cannot be combined"):
        frame_selection(10, stride=2, frame_indices=path)
    for indices, message in (
        (np.array([1, 1, 2], dtype=np.int64), "duplicate"),
        (np.array([1, 99], dtype=np.int64), "outside"),
        (np.array([1.5, 2.5]), "integers"),
    ):
        np.save(path, indices)
        with pytest.raises(ValueError, match=message):
            frame_selection(10, frame_indices=path)
    with pytest.raises(ValueError, match="empty"):
        frame_selection(10, stride=1, start=20)
    with pytest.raises(ValueError, match="at least 1"):
        frame_selection(10, stride=0)
    with pytest.raises(ValueError, match="non-negative"):
        frame_selection(10, start=-1)


def test_build_dataset_rejects_a_config_without_a_root_and_a_truncated_force_file(
    tmp_path: Path,
) -> None:
    """A cgschnet config needs a data root, and a force file shorter than the trajectory is an incomplete run."""
    with pytest.raises(ValueError, match="cgschnet_config needs a data_root"):
        build_dataset(
            tmp_path / "run",
            tmp_path / "b.pdb",
            tmp_path / "out",
            cgschnet_config=tmp_path / "c.yaml",
        )

    run, n_atoms = _fake_run(tmp_path, n_frames=10, n_res=2)
    writer = ForceWriter(run / FORCES_FILE, n_atoms)
    writer.write(np.zeros((8, n_atoms, 3), dtype=np.float32))
    writer.close()
    with pytest.raises(ValueError, match="forces.npy has 8 frames but the DCD has 10"):
        build_dataset(run, _bead_pdb(tmp_path), tmp_path / "out")
