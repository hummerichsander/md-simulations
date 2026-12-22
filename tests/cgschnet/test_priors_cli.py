"""``cgschnet.priors_cli``: the two argparse front ends parse their flags and write into the output directory."""

import importlib.util
import json
import sys
from pathlib import Path

import mdtraj as md
import numpy as np
import pytest
import torch

from md_simulations.cgschnet.priors_cli import main, main_transferable

from .peptides import peptide, write_toy_dataset

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("mlcg") is None, reason="requires the 'cgschnet-potentials' extra"
)


@pytest.fixture
def peptide_inputs(tmp_path: Path) -> tuple[Path, Path]:
    """A topology directory and a trajectory directory holding one jittered ALA-VAL peptide.

    :return: ``(pdb_dir, trajectory_dir)``."""
    pdbs, trajectories = tmp_path / "pdbs", tmp_path / "trajectories"
    pdbs.mkdir()
    trajectories.mkdir()
    topology = peptide(["ALA", "VAL"])
    rng = np.random.default_rng(0)
    reference = 0.15 * np.cumsum(rng.standard_normal((topology.n_atoms, 3)), axis=0)
    frames = reference + 0.01 * rng.standard_normal((20, topology.n_atoms, 3))
    md.Trajectory(np.zeros((1, topology.n_atoms, 3)), topology).save_pdb(str(pdbs / "AV.pdb"))
    np.savez(trajectories / "AV.npz", sequence="AV", positions=frames.astype(np.float32))
    return pdbs, trajectories


def test_main_fits_a_dataset_and_writes_its_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``--n-blocks`` and ``--n-configurations`` reach the fit, and the artifacts land in the dataset."""
    h5py = pytest.importorskip("h5py")
    write_toy_dataset(tmp_path, [60])
    argv = ["md-sim-cgschnet-priors", "--dataset", str(tmp_path), "--n-blocks", "3"]
    monkeypatch.setattr(sys, "argv", [*argv, "--n-configurations", "2"])
    main()

    summary = json.loads((tmp_path / "priors.json").read_text())
    assert summary["scheme"] == "graph"
    assert summary["segment_lengths"] == [20, 20, 20]
    assert len(torch.load(tmp_path / "configurations.pt", weights_only=False)) == 2
    with h5py.File(tmp_path / "ala2_bysegment.h5") as handle:
        assert sorted(handle["ala2"]) == summary["segments"]
    assert (tmp_path / "priors.pt").exists() and (tmp_path / "cg_delta_forces.npy").exists()


def test_main_rejects_an_unknown_scheme(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A scheme other than ``graph`` or ``protein`` is a usage error."""
    argv = ["md-sim-cgschnet-priors", "--dataset", str(tmp_path), "--scheme", "mystery"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2


def test_transferable_main_writes_priors_and_a_json_envelope(
    tmp_path: Path, peptide_inputs: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """``--json`` prints one ``ok`` object without the molecule list, and the priors land in ``--out``."""
    pdbs, trajectories = peptide_inputs
    out = tmp_path / "out"
    argv = ["md-sim-cgschnet-transferable-priors", "--trajectories", str(trajectories / "*.npz")]
    argv += ["--pdb-dir", str(pdbs), "--out", str(out), "--n-frames", "10", "--json"]
    monkeypatch.setattr(sys, "argv", argv)
    main_transferable()

    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is True
    assert envelope["n_molecules"] == 1 and "molecules" not in envelope
    assert set(torch.load(out / "priors.pt", weights_only=False)) == set(envelope["priors"])


def test_transferable_main_fails_with_the_envelope_on_a_usage_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys
) -> None:
    """Merging without a reference exits 1 and names the missing flag in the JSON error."""
    argv = ["md-sim-cgschnet-transferable-priors", "--trajectories", "*.npz", "--pdb-dir"]
    argv += [str(tmp_path), "--out", str(tmp_path / "out"), "--merge-reference", "--json"]
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as exit_info:
        main_transferable()

    assert exit_info.value.code == 1
    envelope = json.loads(capsys.readouterr().out)
    assert envelope["ok"] is False
    assert (
        envelope["error"]["type"] == "ValueError" and "--reference" in envelope["error"]["message"]
    )
