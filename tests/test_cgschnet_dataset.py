import sys
from types import SimpleNamespace

import numpy as np
import pytest

mdtraj = pytest.importorskip("mdtraj")

import md_simulations.cgschnet.dataset as dataset_module
from md_simulations.cgschnet.dataset import (
    _run_constraints,
    _run_temperature,
    _summary_constraints,
    _summary_temperature,
    bead_indices,
    build_dataset,
    cg_native,
    cg_trajectory,
    frame_selection,
    main,
    project_run,
    read_all_atom,
)
from md_simulations.cgschnet.dataset_io import NM_TO_ANGSTROM, force_scale
from md_simulations.core.forces import FORCES_FILE, ForceWriter, count_frames
from md_simulations.run_layout import RunLayout

BEAD_NAMES = ["N", "CA", "CB", "C", "O"]
KJNM_TO_KCALA = force_scale("kcal/mol")


def _topologies(n_res: int = 3):
    """An all-atom topology in AMBER order and a CG one in mlcg order.

    AMBER emits ``N, CA, C, O, CB`` per residue while mlcg wants ``N, CA, CB, C, O``, so
    the two orders genuinely differ and the mapping has to be by name, not position."""
    aa = mdtraj.Topology()
    chain = aa.add_chain()
    for i in range(n_res):
        res = aa.add_residue("ALA", chain, resSeq=i + 1)
        for name in ["N", "CA", "C", "O", "CB"]:
            element = mdtraj.element.nitrogen if name == "N" else mdtraj.element.carbon
            aa.add_atom(name, mdtraj.element.oxygen if name == "O" else element, res)

    cg = mdtraj.Topology()
    chain = cg.add_chain()
    for i in range(n_res):
        res = cg.add_residue("ALA", chain, resSeq=i + 1)
        for name in BEAD_NAMES:
            element = mdtraj.element.nitrogen if name == "N" else mdtraj.element.carbon
            cg.add_atom(name, mdtraj.element.oxygen if name == "O" else element, res)
    return aa, cg


def _fake_run(tmp_path, n_frames: int = 40, n_res: int = 3):
    """Write a run directory whose frame *k* is uniquely identifiable by its values."""
    aa, _ = _topologies(n_res)
    n_atoms = aa.n_atoms
    run = tmp_path / "run"
    run.mkdir()

    # Frame k has every coordinate equal to k (nm) and every force to -k (kJ/mol/nm),
    # so any misalignment between the two streams is immediately visible.
    xyz = np.repeat(np.arange(n_frames, dtype=np.float32), n_atoms * 3)
    xyz = xyz.reshape(n_frames, n_atoms, 3)
    traj = mdtraj.Trajectory(xyz, aa)
    traj.save_dcd(str(run / "trajectory.dcd"))
    traj[0].save_pdb(str(run / "initial_structure.pdb"))

    writer = ForceWriter(run / FORCES_FILE, n_atoms)
    for k in range(n_frames):
        writer.write(np.full((n_atoms, 3), -float(k), dtype=np.float32))
    writer.close()

    (run / "simulation_summary.txt").write_text(
        "Particles:        15\nConstraints:      1,234\nTemperature: 330.0 K\n"
    )
    return run, aa, n_atoms


def test_bead_indices_follows_cg_order_not_all_atom_order():
    aa, cg = _topologies(n_res=2)
    indices = bead_indices(aa, cg)
    # CG slot order is N, CA, CB, C, O; AMBER stores N, CA, C, O, CB.
    assert indices.tolist() == [0, 1, 4, 2, 3, 5, 6, 9, 7, 8]


def test_bead_indices_raises_on_missing_bead():
    aa, cg = _topologies(n_res=2)
    extra = mdtraj.Topology()
    chain = extra.add_chain()
    res = extra.add_residue("ALA", chain, resSeq=1)
    extra.add_atom("ZZ", mdtraj.element.carbon, res)
    with pytest.raises(ValueError, match="matched"):
        bead_indices(aa, extra)


def test_frame_selection_stride_start_stop():
    assert frame_selection(10, stride=3).tolist() == [0, 3, 6, 9]
    assert frame_selection(10, stride=2, start=4).tolist() == [4, 6, 8]
    assert frame_selection(10, stride=1, start=2, stop=5).tolist() == [2, 3, 4]
    assert frame_selection(10, stride=1, stop=100).tolist() == list(range(10))


def test_frame_selection_explicit_indices(tmp_path):
    path = tmp_path / "idx.npy"
    np.save(path, np.array([7, 1, 3], dtype=np.int64))
    assert frame_selection(10, frame_indices=path).tolist() == [1, 3, 7]


def test_frame_selection_rejects_conflicting_options(tmp_path):
    path = tmp_path / "idx.npy"
    np.save(path, np.array([1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="cannot be combined"):
        frame_selection(10, stride=2, frame_indices=path)


def test_frame_selection_rejects_bad_indices(tmp_path):
    path = tmp_path / "idx.npy"
    np.save(path, np.array([1, 1, 2], dtype=np.int64))
    with pytest.raises(ValueError, match="duplicate"):
        frame_selection(10, frame_indices=path)

    np.save(path, np.array([1, 99], dtype=np.int64))
    with pytest.raises(ValueError, match="outside"):
        frame_selection(10, frame_indices=path)

    np.save(path, np.array([1.5, 2.5]))
    with pytest.raises(ValueError, match="integers"):
        frame_selection(10, frame_indices=path)


def test_frame_selection_rejects_empty_and_invalid():
    with pytest.raises(ValueError, match="empty"):
        frame_selection(10, stride=1, start=20)
    with pytest.raises(ValueError, match="at least 1"):
        frame_selection(10, stride=0)
    with pytest.raises(ValueError, match="non-negative"):
        frame_selection(10, start=-1)


def test_count_frames(tmp_path):
    """The frame count comes from the header, without reading the data."""
    path = tmp_path / "f.npy"
    writer = ForceWriter(path, 4)
    writer.write(np.zeros((3, 4, 3), dtype=np.float32))
    writer.close()
    assert count_frames(path) == 3


@pytest.mark.parametrize("chunk", [3, 7, 100])
@pytest.mark.parametrize("stride", [1, 3, 5])
def test_coordinates_and_forces_stay_paired_under_stride(tmp_path, chunk, stride):
    """Coordinates and forces are paired before striding, since iterload(chunk, stride) spans c*s file frames."""
    run, aa, n_atoms = _fake_run(tmp_path, n_frames=40)
    selection = frame_selection(40, stride=stride)
    coords, forces = read_all_atom(run, run / "initial_structure.pdb", n_atoms, chunk, selection)

    assert len(coords) == len(selection)
    expected_coord = selection * NM_TO_ANGSTROM
    expected_force = -selection * KJNM_TO_KCALA
    assert np.allclose(coords[:, 0, 0], expected_coord)
    assert np.allclose(forces[:, 0, 0], expected_force)
    # The pairing itself: force must be the negative partner of its own coordinate.
    assert np.allclose(forces[:, 0, 0] / KJNM_TO_KCALA, -coords[:, 0, 0] / NM_TO_ANGSTROM)


def test_explicit_frame_indices_stay_paired(tmp_path):
    run, aa, n_atoms = _fake_run(tmp_path, n_frames=40)
    wanted = np.array([0, 1, 17, 38, 39], dtype=np.int64)
    path = tmp_path / "idx.npy"
    np.save(path, wanted)
    selection = frame_selection(40, frame_indices=path)
    coords, forces = read_all_atom(run, run / "initial_structure.pdb", n_atoms, 7, selection)
    assert np.allclose(coords[:, 0, 0], wanted * NM_TO_ANGSTROM)
    assert np.allclose(forces[:, 0, 0], -wanted * KJNM_TO_KCALA)


def test_project_run_maps_into_cg_bead_order(tmp_path):
    run, aa, n_atoms = _fake_run(tmp_path, n_frames=10)
    _, cg = _topologies(n_res=3)
    indices = bead_indices(aa, cg)
    cg_matrix = np.zeros((len(indices), n_atoms))
    cg_matrix[np.arange(len(indices)), indices] = 1.0

    selection = frame_selection(10, stride=2)
    coords, forces = project_run(
        run, run / "initial_structure.pdb", cg_matrix, cg_matrix, n_atoms, 4, selection
    )
    assert coords.shape == (len(selection), len(indices), 3)
    assert np.allclose(coords[:, 0, 0], selection * NM_TO_ANGSTROM)


def test_cg_trajectory_converts_angstrom_to_nm(tmp_path):
    _, cg = _topologies(n_res=2)
    bead_pdb = tmp_path / "cg.pdb"
    mdtraj.Trajectory(np.zeros((1, cg.n_atoms, 3), dtype=np.float32), cg).save_pdb(str(bead_pdb))

    coords_angstrom = np.full((4, cg.n_atoms, 3), 10.0, dtype=np.float32)
    traj = cg_trajectory(coords_angstrom, bead_pdb)
    assert traj.n_frames == 4
    assert np.allclose(traj.xyz, 1.0)  # 10 Angstrom is 1 nm


def test_cg_native_projects_all_atom_reference(tmp_path):
    aa, cg = _topologies(n_res=2)
    indices = bead_indices(aa, cg)
    bead_pdb = tmp_path / "cg.pdb"
    mdtraj.Trajectory(np.zeros((1, cg.n_atoms, 3), dtype=np.float32), cg).save_pdb(str(bead_pdb))

    xyz = np.arange(aa.n_atoms * 3, dtype=np.float32).reshape(1, aa.n_atoms, 3) / 100.0
    native_pdb = tmp_path / "native.pdb"
    mdtraj.Trajectory(xyz, aa).save_pdb(str(native_pdb))

    projected = cg_native(native_pdb, indices, bead_pdb)
    assert projected.n_frames == 1
    assert projected.n_atoms == cg.n_atoms
    reference = mdtraj.load(str(native_pdb))
    assert np.allclose(projected.xyz[0], reference.xyz[0][indices], atol=1e-3)


def test_summary_constraints_handles_thousands_separator(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "simulation_summary.txt").write_text("Constraints:      1,234\n")
    assert _summary_constraints(run) == 1234

    (run / "simulation_summary.txt").write_text("Constraints:      136\n")
    assert _summary_constraints(run) == 136


def test_summary_temperature_is_parsed(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "simulation_summary.txt").write_text("Temperature: 330.0 K\n")
    assert _summary_temperature(run) == 330.0

    (run / "simulation_summary.txt").write_text("nothing here\n")
    assert _summary_temperature(run) is None


def test_write_h5_sets_the_attributes_mlcg_requires(tmp_path):
    h5py = pytest.importorskip("h5py")
    from md_simulations.cgschnet.dataset_io import write_h5

    coords = np.zeros((7, 5, 3), dtype=np.float32)
    delta = np.ones((7, 5, 3), dtype=np.float32)
    embeds = np.array([1, 2, 3, 4, 5], dtype=np.int64)
    path = tmp_path / "mol.h5"
    write_h5(path, "mol", coords, delta, embeds)

    with h5py.File(path) as handle:
        group = handle["mol/mol"]
        # Both are read unconditionally by mlcg's H5Dataset; without them it raises.
        assert group.attrs["N_frames"] == 7
        assert np.array_equal(group.attrs["cg_embeds"], embeds)
        assert group["cg_coords"].shape == (7, 5, 3)
        assert group["cg_delta_forces"].shape == (7, 5, 3)


def test_write_h5_rejects_mismatched_embeddings(tmp_path):
    pytest.importorskip("h5py")
    from md_simulations.cgschnet.dataset_io import write_h5

    with pytest.raises(ValueError, match="entries but"):
        write_h5(
            tmp_path / "mol.h5",
            "mol",
            np.zeros((2, 5, 3), dtype=np.float32),
            np.zeros((2, 5, 3), dtype=np.float32),
            np.array([1, 2], dtype=np.int64),
        )


def test_written_h5_loads_through_mlcg(tmp_path):
    """mlcg's own loader must accept the written file, since shape and dtype checks alone passed one it rejected."""
    h5py = pytest.importorskip("h5py")
    pytest.importorskip("mlcg")
    from mlcg.datasets.h5_dataset import MetaSet

    from md_simulations.cgschnet.dataset_io import write_h5

    n_frames, n_beads = 12, 5
    rng = np.random.default_rng(0)
    coords = rng.normal(0.0, 5.0, (n_frames, n_beads, 3)).astype(np.float32)
    delta = rng.normal(0.0, 1.0, (n_frames, n_beads, 3)).astype(np.float32)
    embeds = np.array([21, 22, 3, 23, 24], dtype=np.int64)

    path = tmp_path / "mol.h5"
    write_h5(path, "mol", coords, delta, embeds)

    with h5py.File(path) as handle:
        metaset = MetaSet.create_from_hdf5_group(handle["mol"], mol_list=["mol"])
        assert len(metaset) == n_frames
        sample = metaset[0]
        assert tuple(sample.pos.shape) == (n_beads, 3)
        assert sample.atom_types.tolist() == embeds.tolist()


def test_embedding_order_uses_an_inverse_scatter():
    """Pins the bead_permutation direction on a permuted case, since trp-cage's identity permutation cannot tell scatter from gather."""
    bead_permutation = pytest.importorskip("md_simulations.cgschnet.potential").bead_permutation

    model_top = mdtraj.Topology()
    chain = model_top.add_chain()
    res = model_top.add_residue("ALA", chain, resSeq=1)
    for name in ["N", "CA", "CB"]:
        model_top.add_atom(name, mdtraj.element.carbon, res)

    caller_top = mdtraj.Topology()
    chain = caller_top.add_chain()
    res = caller_top.add_residue("ALA", chain, resSeq=1)
    for name in ["CB", "N", "CA"]:  # deliberately permuted
        caller_top.add_atom(name, mdtraj.element.carbon, res)

    perm = np.asarray(bead_permutation(model_top, caller_top))
    assert perm.tolist() == [1, 2, 0]  # model slots N, CA, CB -> caller 1, 2, 0

    model_types = np.array([10, 20, 30], dtype=np.int64)  # types for N, CA, CB
    out = np.empty(3, dtype=np.int64)
    out[perm] = model_types
    assert out.tolist() == [30, 10, 20]  # caller order CB, N, CA
    # A gather would silently give the wrong answer here.
    assert model_types[perm].tolist() != out.tolist()


def test_build_dataset_needs_a_root_with_a_config(tmp_path):
    """A cgschnet config without a data root fails before any run is read."""
    with pytest.raises(ValueError, match="cgschnet_config needs a data_root"):
        build_dataset(
            tmp_path / "run",
            tmp_path / "bead.pdb",
            tmp_path / "out",
            cgschnet_config=tmp_path / "config.yaml",
            data_root=None,
        )


def test_no_root_without_config(tmp_path, monkeypatch):
    """Without --cgschnet-config the CLI passes no data root and needs none."""
    seen = {}
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    monkeypatch.setattr(dataset_module, "build_dataset", lambda *a, **kw: seen.update(kw))
    argv = ["md-sim-cgschnet-dataset", "--run", str(tmp_path), "--bead-pdb", "b.pdb"]
    monkeypatch.setattr(sys, "argv", [*argv, "--out", str(tmp_path)])
    main()
    assert seen["data_root"] is None


def test_config_without_any_root_raises(tmp_path, monkeypatch):
    """With --cgschnet-config and no root from any source, the CLI raises the resolver's error."""
    monkeypatch.delenv("MD_DATA_ROOT", raising=False)
    monkeypatch.setattr(dataset_module, "load_config", lambda path: SimpleNamespace(data_root=None))
    argv = [
        "md-sim-cgschnet-dataset",
        "--run",
        str(tmp_path),
        "--bead-pdb",
        "b.pdb",
        "--out",
        str(tmp_path),
        "--cgschnet-config",
        "config.yaml",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(ValueError, match="No data root"):
        main()


def test_summary_text_fallback(tmp_path):
    """A run without run_facts.json still gives its temperature and constraints from the text."""
    (tmp_path / "simulation_summary.txt").write_text("Temperature: 310.0 K\nConstraints:  1,234\n")
    assert RunLayout(tmp_path).read_facts() is None
    assert _run_temperature(tmp_path) == 310.0
    assert _run_constraints(tmp_path) == 1234


def test_run_facts_win_over_the_text(tmp_path):
    """With run_facts.json present the text is not consulted, and a null fact stays None."""
    (tmp_path / "simulation_summary.txt").write_text("Temperature: 310.0 K\nConstraints:  7\n")
    RunLayout(tmp_path).write_facts("amber", 350.0, 0, 10)
    assert _run_temperature(tmp_path) == 350.0
    assert _run_constraints(tmp_path) == 0

    RunLayout(tmp_path).write_facts("gromacs_native", None, None, None)
    assert _run_temperature(tmp_path) is None
    assert _run_constraints(tmp_path) is None


def test_force_scale_is_kjmol_per_nm_to_the_model_unit_per_angstrom():
    """The kcal factor is the historical 1 / 4.184 / 10; a kJ model only changes the length unit."""
    assert force_scale("kcal/mol") == pytest.approx(1.0 / 4.184 / 10.0)
    assert force_scale("kJ/mol") == pytest.approx(0.1)
    with pytest.raises(ValueError):
        force_scale("hartree")


def test_md_forces_follow_the_model_unit(tmp_path):
    """The same run read for a kJ/mol model gives kJ/mol/A forces, 4.184 times the kcal ones."""
    run, aa, n_atoms = _fake_run(tmp_path, n_frames=10)
    selection = frame_selection(10)
    pdb = run / "initial_structure.pdb"
    _, kcal = read_all_atom(run, pdb, n_atoms, 4, selection, "kcal/mol")
    _, kj = read_all_atom(run, pdb, n_atoms, 4, selection, "kJ/mol")

    assert np.allclose(kj[:, 0, 0], -selection * 0.1)
    assert np.allclose(kj, kcal * 4.184)


def _cg_pdb(tmp_path, n_res: int = 2):
    """Write the CG bead topology of :func:`_topologies` as a PDB."""
    _, cg = _topologies(n_res)
    path = tmp_path / "bead.pdb"
    mdtraj.Trajectory(np.zeros((1, cg.n_atoms, 3), dtype=np.float32), cg).save_pdb(str(path))
    return path


def _stub_dataset_steps(monkeypatch, prior_value: float, written: dict) -> None:
    """Replace the aggforce fit and the checkpoint-reading steps of ``build_dataset``.

    The force map becomes the bead selection itself, the prior a constant, and the h5 write a
    recorder; ``written`` receives the ``energy_unit`` the writer was given."""

    def fit(coords, forces, cg_matrix, kind, expected_constraints=None):
        return cg_matrix, 0

    def prior(coords, *args, **kwargs):
        return np.full(coords.shape, prior_value, dtype=np.float32)

    def embeds(*args, **kwargs):
        return np.arange(10, dtype=np.int64)

    def record(path, name, coords, delta, cg_embeds, energy_unit="kcal/mol"):
        written["energy_unit"] = energy_unit

    monkeypatch.setattr(dataset_module, "build_force_map", fit)
    monkeypatch.setattr(dataset_module, "prior_forces_from_config", prior)
    monkeypatch.setattr(dataset_module, "cg_embeddings", embeds)
    monkeypatch.setattr(dataset_module, "write_h5", record)


def _write_cgschnet_yaml(tmp_path, energy_unit: str):
    """A minimal cgschnet config naming the given model energy unit."""
    path = tmp_path / "cgschnet.yaml"
    path.write_text(
        "engine: cgschnet\nsystem: s\noutput_subdir: s/out\ninput_pdb: cg.pdb\n"
        f"model_file: m.pt\nconfigurations_file: c.pt\nmodel_energy_unit: {energy_unit}\n"
    )
    return path


def test_kj_model_dataset_is_kj_throughout(tmp_path, monkeypatch):
    """For a kJ/mol model the MD forces, the delta forces and the h5 unit are all kJ/mol/A."""
    run, _, _ = _fake_run(tmp_path, n_frames=6, n_res=2)
    written: dict = {}
    _stub_dataset_steps(monkeypatch, prior_value=0.25, written=written)
    out = tmp_path / "out"
    meta = build_dataset(
        run,
        _cg_pdb(tmp_path),
        out,
        cgschnet_config=_write_cgschnet_yaml(tmp_path, "kJ/mol"),
        data_root=tmp_path,
    )

    forces = np.load(out / "cg_forces.npy")
    delta = np.load(out / "cg_delta_forces.npy")
    assert np.allclose(forces[:, 0, 0], -np.arange(6) * 0.1)  # kJ/mol/nm -> kJ/mol/A
    assert np.allclose(delta, forces - 0.25)
    assert written["energy_unit"] == "kJ/mol"
    assert meta["units"] == {"positions": "angstrom", "forces": "kJ/mol/angstrom"}


def test_default_unit_kcal(tmp_path, monkeypatch):
    """Without --cgschnet-config the dataset stays in kcal/mol/A."""
    run, _, _ = _fake_run(tmp_path, n_frames=6, n_res=2)
    _stub_dataset_steps(monkeypatch, prior_value=0.0, written={})
    out = tmp_path / "out"
    meta = build_dataset(run, _cg_pdb(tmp_path), out)

    forces = np.load(out / "cg_forces.npy")
    assert np.allclose(forces[:, 0, 0], -np.arange(6) * KJNM_TO_KCALA)
    assert meta["units"]["forces"] == "kcal/mol/angstrom"
    assert not (out / "cg_delta_forces.npy").exists()


def test_kcal_model_dataset_keeps_the_kcal_scale(tmp_path, monkeypatch):
    """A kcal/mol model gives exactly the arrays a build without the unit logic gave."""
    run, _, _ = _fake_run(tmp_path, n_frames=6, n_res=2)
    written: dict = {}
    _stub_dataset_steps(monkeypatch, prior_value=0.0, written=written)
    out = tmp_path / "out"
    build_dataset(
        run,
        _cg_pdb(tmp_path),
        out,
        cgschnet_config=_write_cgschnet_yaml(tmp_path, "kcal/mol"),
        data_root=tmp_path,
    )

    assert np.allclose(np.load(out / "cg_forces.npy")[:, 0, 0], -np.arange(6) / 41.84)
    assert written["energy_unit"] == "kcal/mol"


def test_write_h5_records_the_energy_unit(tmp_path):
    """The group carries ``energy_unit``: kcal/mol by default, the given unit otherwise."""
    h5py = pytest.importorskip("h5py")
    from md_simulations.cgschnet.dataset_io import write_h5

    coords = np.zeros((3, 5, 3), dtype=np.float32)
    embeds = np.arange(5, dtype=np.int64)
    write_h5(tmp_path / "a.h5", "mol", coords, coords, embeds)
    write_h5(tmp_path / "b.h5", "mol", coords, coords, embeds, energy_unit="kJ/mol")

    with h5py.File(tmp_path / "a.h5") as handle:
        assert handle["mol/mol"].attrs["energy_unit"] == "kcal/mol"
    with h5py.File(tmp_path / "b.h5") as handle:
        assert handle["mol/mol"].attrs["energy_unit"] == "kJ/mol"
