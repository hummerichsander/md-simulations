#!/usr/bin/env python3
"""Fine-tuning helpers for the CGSchNet transferable checkpoint.

The checkpoint is a ``SumOut`` whose only trainable term is ``SchNet``; the other 51 are analytic
priors. :func:`pretrained_schnet` hands ``PLModel`` the pretrained term, :func:`write_prior_model`
saves the priors alone for the merge, and :func:`write_multi_h5` re-emits a dataset with one group
per source run so a whole trajectory can be held out (frames 5 ps apart are far closer than the
~10 ns correlation time, so a random frame split leaks)."""

import argparse
import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger("md_simulations.prep.cgschnet_finetune")

SCHNET_KEY = "SchNet"


def load_model(model_file: Path | str, device: str = "cpu"):
    """Load a re-exported CGSchNet checkpoint (``md-sim-cgschnet-reexport``) as its ``SumOut`` model."""

    return torch.load(str(model_file), map_location=device, weights_only=False)


def pretrained_schnet(model_file: str, device: str = "cpu") -> torch.nn.Module:
    """The pretrained ``SchNet`` term, ready to hand to ``mlcg.pl.PLModel`` as ``model``.

    The ``GradientsOut`` wrapper is kept: it turns the energy into the ``forces`` the
    force-matching loss compares against, unlike the evaluation path, which strips it.

    :raises KeyError: If the checkpoint has no ``SchNet`` term."""

    model = load_model(model_file, device)
    if SCHNET_KEY not in model.models:
        raise KeyError(f"{model_file} has no '{SCHNET_KEY}' term; available: {list(model.models)}.")
    schnet = model.models[SCHNET_KEY]
    n_params = sum(p.numel() for p in schnet.parameters())
    logger.info(f"fine-tuning from pretrained {SCHNET_KEY} ({n_params:,} parameters)")
    return schnet


class PretrainedSchNet(torch.nn.Module):
    """YAML-referenceable handle on the pretrained ``SchNet`` term.

    ``PLModel`` only accepts an ``nn.Module`` ``class_path``, so constructing this *returns the
    checkpoint's own submodule*, not a wrapper: nesting would prefix every state-dict key and
    break the merge."""

    def __new__(cls, model_file: str, device: str = "cpu") -> torch.nn.Module:  # type: ignore[misc]
        return pretrained_schnet(model_file, device)


def write_prior_model(model_file: Path | str, out_file: Path | str) -> int:
    """Save the checkpoint's fixed priors alone, for the post-training merge.

    :raises KeyError: If the checkpoint has no ``SchNet`` term to drop."""

    model = load_model(model_file)
    if SCHNET_KEY not in model.models:
        raise KeyError(f"{model_file} has no '{SCHNET_KEY}' term to drop.")
    del model.models[SCHNET_KEY]
    torch.save(model, str(out_file))
    logger.info(f"wrote {len(model.models)} prior terms to {out_file}")
    return len(model.models)


def write_multi_h5(
    path: Path | str,
    metaset: str,
    cg_coords: np.ndarray,
    cg_delta_forces: np.ndarray,
    cg_embeds: np.ndarray,
    segment_lengths: np.ndarray,
    names: list[str] | None = None,
) -> list[str]:
    """Write one molecule group per source run under a single metaset.

    The per-molecule contract of :func:`~md_simulations.prep.cgschnet_dataset_io.write_h5`, with the
    frames split back into their trajectories so ``partition_options`` can hold out a whole run.

    :param metaset: Outer group name (the mlcg "metaset").
    :param cg_coords: CG coordinates (frames, n_beads, 3) in Angstrom.
    :param cg_delta_forces: Delta forces (frames, n_beads, 3) in kcal/mol/Angstrom.
    :param segment_lengths: Frames contributed by each source run, in order.
    :param names: Molecule group names; defaults to ``seg00``, ``seg01``, ....
    :raises ValueError: If the segment lengths do not sum to the frame count."""

    import h5py

    lengths = np.asarray(segment_lengths, dtype=np.int64)
    if lengths.sum() != len(cg_coords):
        raise ValueError(
            f"segment_lengths sum to {lengths.sum()} but there are {len(cg_coords)} frames."
        )
    names = names or [f"seg{i:02d}" for i in range(len(lengths))]
    if len(names) != len(lengths):
        raise ValueError(f"got {len(names)} names for {len(lengths)} segments.")

    bounds = np.r_[0, np.cumsum(lengths)]
    with h5py.File(str(path), "w") as handle:
        parent = handle.create_group(metaset)
        for name, a, b in zip(names, bounds[:-1], bounds[1:]):
            group = parent.create_group(name)
            group.create_dataset("cg_coords", data=cg_coords[a:b].astype(np.float32))
            group.create_dataset("cg_delta_forces", data=cg_delta_forces[a:b].astype(np.float32))
            group.attrs["cg_embeds"] = np.asarray(cg_embeds, dtype=np.int64)
            group.attrs["N_frames"] = int(b - a)
            logger.info(f"{metaset}/{name}: {b - a} frames")
    return names


def main() -> None:
    """CLI entry point: split a built dataset by run and emit the prior-only model."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", required=True, type=Path, help="Directory written by md-sim-cgschnet-dataset."
    )
    parser.add_argument(
        "--model-file", required=True, type=Path, help="Re-exported CGSchNet checkpoint."
    )
    parser.add_argument(
        "--metaset", required=True, help="Metaset (outer group) name, e.g. the molecule."
    )
    parser.add_argument(
        "--names",
        nargs="*",
        default=None,
        help="Molecule group names, one per source run (default seg00, seg01, ...).",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    data = args.dataset
    coords = np.load(data / "cg_coords.npy", mmap_mode="r")
    delta = np.load(data / "cg_delta_forces.npy", mmap_mode="r")
    lengths = np.load(data / "segment_lengths.npy")

    import json

    meta = json.loads((data / "dataset.json").read_text())
    embeds = np.asarray(meta["cg_embeds"], dtype=np.int64)

    names = args.names
    if not names:
        names = [Path(r["run_dir"]).name for r in meta["runs"]]
    write_multi_h5(
        data / f"{args.metaset}_bysegment.h5", args.metaset, coords, delta, embeds, lengths, names
    )
    write_prior_model(args.model_file, data / "prior_only.pt")


if __name__ == "__main__":
    main()
