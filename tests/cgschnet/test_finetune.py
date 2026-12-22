"""``cgschnet.finetune``: the pretrained SchNet term, the prior-only model and the per-run ``.h5`` split."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from md_simulations.cgschnet.finetune import (
    PretrainedSchNet,
    load_model,
    main,
    pretrained_schnet,
    write_multi_h5,
    write_prior_model,
)

from .fakes import _write_checkpoint


def _frames(lengths: tuple[int, ...] = (4, 6, 5), n_beads: int = 5):
    """Random coordinates and delta forces for runs of the given lengths, with the embeddings and lengths."""
    rng = np.random.default_rng(0)
    total = sum(lengths)
    coords = rng.normal(0.0, 5.0, (total, n_beads, 3)).astype(np.float32)
    delta = rng.normal(0.0, 1.0, (total, n_beads, 3)).astype(np.float32)
    return coords, delta, np.arange(1, n_beads + 1), np.array(lengths)


def test_write_multi_h5_splits_the_frames_by_run(tmp_path: Path) -> None:
    """Each run is its own molecule group with the attributes mlcg reads unconditionally, frames in order."""
    h5py = pytest.importorskip("h5py")
    coords, delta, embeds, lengths = _frames()
    path = tmp_path / "multi.h5"
    names = write_multi_h5(path, "trpcage", coords, delta, embeds, lengths)
    assert names == ["seg00", "seg01", "seg02"]

    bounds = np.r_[0, np.cumsum(lengths)]
    with h5py.File(path) as handle:
        assert sorted(handle["trpcage"]) == names
        for name, a, b in zip(names, bounds[:-1], bounds[1:]):
            group = handle[f"trpcage/{name}"]
            assert group.attrs["N_frames"] == b - a
            assert np.array_equal(group.attrs["cg_embeds"], embeds)
            assert np.allclose(group["cg_coords"][:], coords[a:b])
            assert np.allclose(group["cg_delta_forces"][:], delta[a:b])


def test_pretrained_schnet_is_the_checkpoints_own_term(tmp_path: Path) -> None:
    """Both entry points return the SchNet submodule itself, so no state-dict key gains a prefix."""
    _write_checkpoint(tmp_path)
    own = load_model(tmp_path / "model.pt").models["SchNet"]

    for term in (
        pretrained_schnet(str(tmp_path / "model.pt")),
        PretrainedSchNet(str(tmp_path / "model.pt")),
    ):
        assert not isinstance(term, PretrainedSchNet)
        assert type(term) is type(own)
        assert list(term.state_dict()) == list(own.state_dict()) == ["model.scale"]
        assert torch.equal(term.state_dict()["model.scale"], own.state_dict()["model.scale"])


def test_write_prior_model_drops_only_schnet(tmp_path: Path) -> None:
    """The merge step needs the priors alone; SchNet is the one parametric term."""
    _write_checkpoint(tmp_path)
    before = list(load_model(tmp_path / "model.pt").models)
    assert before[0] == "SchNet" and len(before) > 1

    assert write_prior_model(tmp_path / "model.pt", tmp_path / "prior.pt") == len(before) - 1
    assert list(load_model(tmp_path / "prior.pt").models) == before[1:]


def test_main_writes_the_split_dataset_and_the_prior_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The CLI reads a built dataset, names the groups from ``--names``, and writes both artifacts beside it."""
    h5py = pytest.importorskip("h5py")
    coords, delta, embeds, lengths = _frames((3, 2))
    np.save(tmp_path / "cg_coords.npy", coords)
    np.save(tmp_path / "cg_delta_forces.npy", delta)
    np.save(tmp_path / "segment_lengths.npy", lengths)
    meta = {"cg_embeds": embeds.tolist(), "runs": [{"run_dir": "a/equil"}, {"run_dir": "a/r00"}]}
    (tmp_path / "dataset.json").write_text(json.dumps(meta))
    _write_checkpoint(tmp_path)

    argv = ["md-sim-cgschnet-finetune", "--dataset", str(tmp_path), "--metaset", "mol"]
    monkeypatch.setattr(sys, "argv", [*argv, "--model-file", str(tmp_path / "model.pt")])
    main()
    with h5py.File(tmp_path / "mol_bysegment.h5") as handle:
        assert sorted(handle["mol"]) == ["equil", "r00"]

    monkeypatch.setattr(
        sys, "argv", [*argv, "--model-file", str(tmp_path / "model.pt"), "--names", "x", "y"]
    )
    main()
    with h5py.File(tmp_path / "mol_bysegment.h5") as handle:
        assert sorted(handle["mol"]) == ["x", "y"]
    assert "SchNet" not in load_model(tmp_path / "prior_only.pt").models


def test_write_multi_h5_rejects_segments_that_do_not_cover_the_frames(tmp_path: Path) -> None:
    """Segment lengths that do not sum to the frame count raise before any file is written."""
    coords, delta, embeds, _ = _frames()
    with pytest.raises(ValueError, match="sum to"):
        write_multi_h5(tmp_path / "m.h5", "mol", coords, delta, embeds, np.array([1, 2]))
    assert not (tmp_path / "m.h5").exists()


def test_write_multi_h5_rejects_a_name_count_that_differs_from_the_segments(tmp_path: Path) -> None:
    """One name for three segments raises."""
    coords, delta, embeds, lengths = _frames()
    with pytest.raises(ValueError, match="names for"):
        write_multi_h5(tmp_path / "m.h5", "mol", coords, delta, embeds, lengths, names=["only"])


def test_a_checkpoint_without_schnet_cannot_be_fine_tuned_or_split(tmp_path: Path) -> None:
    """Neither the pretrained term nor the prior-only model can be taken from a priors-only checkpoint."""
    _write_checkpoint(tmp_path, with_schnet=False)
    with pytest.raises(KeyError, match="SchNet"):
        pretrained_schnet(str(tmp_path / "model.pt"))
    with pytest.raises(KeyError, match="SchNet"):
        write_prior_model(tmp_path / "model.pt", tmp_path / "prior.pt")
