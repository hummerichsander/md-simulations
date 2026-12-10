#!/usr/bin/env python3
"""``md-sim-cgschnet-priors`` and ``md-sim-cgschnet-transferable-priors``: the argparse front ends."""

import argparse
import contextlib
import logging
import sys
from pathlib import Path

from md_simulations.prep.cgschnet_priors import build_priors, build_transferable_priors

PRIORS_DESCRIPTION = """Fit the fixed priors of a CGSchNet trained from scratch, and write its mlcg inputs.

Takes a force-matching dataset from :mod:`.cgschnet_dataset` (built *without*
``--cgschnet-config``) and writes ``priors.pt``, ``<name>_bysegment.h5`` (delta forces in
contiguous blocks per run) and ``configurations.pt`` (a few ``AtomicData`` frames).

The CG topology comes from the all-atom bond graph, not bead order: two beads are bonded when
the all-atom path between them runs through non-bead atoms only. mlcg's ``add_chain_*`` helpers
assume a linear chain in index order, which silently goes wrong once a bead branches off it
(CB on CA). ``--scheme protein`` reproduces mlcg's transferable terms instead, avoiding the stiff
dihedrals (~1e11 coefficients on chignolin) of the generic ``graph`` scheme on N CA CB C O.

Usage::

    md-sim-cgschnet-priors --dataset <data-root>/<system>_fm_<T>K [--scheme protein]

``md-sim-cgschnet-transferable-priors`` (:func:`build_transferable_priors`) pools many peptide
topologies into one fit from coordinates alone."""

TRANSFERABLE_DESCRIPTION = """Fit the transferable protein priors across many peptide topologies.

Pools the frames of many sequences of different lengths into one fit, so each parameter is
Boltzmann inverted from the histogram of its bead-type tuple over all of them. Coordinates are
all it needs; no force-matching dataset is involved.

Usage::

    md-sim-cgschnet-transferable-priors \\
        --trajectories '<root>/trajectories/train/2AA/*/*.npz' '<root>/trajectories/train/5AA/*/*.npz' \\
        --pdb-dir <root>/pdbs/train --out <out-dir> --temperature 310 \\
        --n-molecules 300 --n-frames 30 --reference <checkpoint>.pt --merge-reference

``--reference`` reports which of that prior set's parameter tuples the refit failed to populate
(a missed tuple is a silent zero prior at simulation time). ``--merge-reference`` fills them in
from the reference, and with ``--only-terms`` that is a hybrid refit: refit the terminal and
backbone-dihedral terms, keep the reference's bulk bonds and angles.
"""


def main_transferable() -> None:
    """CLI entry point of the multi-topology fit."""
    from md_simulations.cli._output import EXIT_FAILURE, emit, fail

    parser = argparse.ArgumentParser(
        description=TRANSFERABLE_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--trajectories",
        required=True,
        nargs="+",
        help="Trajectory files, globs or directories; each is sampled in turn.",
    )
    parser.add_argument(
        "--pdb-dir", required=True, type=Path, help="All-atom topologies, named by trajectory stem."
    )
    parser.add_argument("--out", required=True, type=Path, help="Output directory.")
    parser.add_argument(
        "--temperature", type=float, default=310.0, help="Ensemble temperature in K."
    )
    parser.add_argument("--n-molecules", type=int, default=300, help="Sequences to pool.")
    parser.add_argument("--n-frames", type=int, default=50, help="Frames kept per sequence.")
    parser.add_argument(
        "--n-configurations", type=int, default=32, help="Molecules in configurations.pt."
    )
    parser.add_argument(
        "--reference", type=Path, default=None, help="Prior set to check coverage against."
    )
    parser.add_argument(
        "--merge-reference",
        action="store_true",
        help="Fall back to the reference for every tuple the refit did not populate.",
    )
    parser.add_argument(
        "--only-terms",
        nargs="+",
        default=None,
        help="fnmatch patterns limiting which terms are refit, e.g. 'n_term_*' '*_phi'.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the sequence sample.")
    parser.add_argument(
        "--positions-key", default="positions", help="Positions array name in an .npz."
    )
    parser.add_argument("--json", action="store_true", help="Print one JSON object on stdout.")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr)
    try:
        # mlcg prints its failed curve fits on stdout; the JSON envelope owns stdout here.
        with contextlib.redirect_stdout(sys.stderr):
            summary = build_transferable_priors(
                args.trajectories,
                args.pdb_dir,
                args.out,
                temperature=args.temperature,
                n_molecules=args.n_molecules,
                n_frames=args.n_frames,
                n_configurations=args.n_configurations,
                reference=args.reference,
                merge=args.merge_reference,
                only_terms=args.only_terms,
                seed=args.seed,
                positions_key=args.positions_key,
            )
    except (ValueError, FileNotFoundError) as exc:
        fail(
            exc, json_mode=args.json, code=EXIT_FAILURE, prog="md-sim-cgschnet-transferable-priors"
        )

    emit(
        {k: v for k, v in summary.items() if k != "molecules"},
        json_mode=args.json,
        human=f"wrote {args.out / 'priors.pt'}: {len(summary['priors'])} terms from "
        f"{summary['n_molecules']} sequences"
        + (
            f"; coverage {summary['coverage']['n_covered']}/"
            f"{summary['coverage']['n_reference_keys']}"
            if summary["coverage"]
            else ""
        ),
    )


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description=PRIORS_DESCRIPTION, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dataset", required=True, type=Path, help="md-sim-cgschnet-dataset output."
    )
    parser.add_argument(
        "--fit-frames", type=int, default=50000, help="Frames the priors are fit on."
    )
    parser.add_argument("--n-blocks", type=int, default=10, help="Contiguous h5 time blocks.")
    parser.add_argument("--n-configurations", type=int, default=32, help="Starting configurations.")
    parser.add_argument(
        "--scheme",
        default="graph",
        choices=["graph", "protein"],
        help="Prior terms: off the all-atom bond graph, or the transferable protein model's.",
    )
    parser.add_argument(
        "--chunk", type=int, default=20000, help="Frames per prior-force forward pass."
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    build_priors(
        args.dataset,
        args.fit_frames,
        args.n_blocks,
        args.n_configurations,
        args.scheme,
        args.chunk,
    )


if __name__ == "__main__":
    main()
