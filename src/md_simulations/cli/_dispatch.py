"""Lazy dispatch of ``md-sim <group> <verb>`` to the standalone ``md-sim-<verb>`` mains.

The table holds ``module:function`` strings only; a module is imported when its verb is
chosen, so ``md-sim --help`` and a group listing never load torch, openmm or mdtraj."""

import importlib
import sys

# verb -> (group, "module:function", one-line summary). One row per verb.
VERBS: dict[str, tuple[str, str, str]] = {
    "extract-frames": (
        "prep",
        "md_simulations.prep.extract_frames:main",
        "Write the frames of a trajectory out as PDB files.",
    ),
    "cgschnet-map": (
        "prep",
        "md_simulations.prep.cgschnet_map:main",
        "Build the CG structure and embeddings a CGSchNet run needs from a PDB.",
    ),
    "cgschnet-embeddings": (
        "prep",
        "md_simulations.prep.cgschnet_embeddings:main",
        "Recover CGSchNet bead embeddings from a distributed artifact.",
    ),
    "cgschnet-reexport": (
        "prep",
        "md_simulations.prep.cgschnet_reexport:main",
        "Re-export a legacy CGSchNet/mlcg checkpoint for the current stack.",
    ),
    "cgschnet-dataset": (
        "prep",
        "md_simulations.prep.cgschnet_dataset:main",
        "Build a CGSchNet force-matching dataset from an all-atom run.",
    ),
    "migrate-forces": (
        "prep",
        "md_simulations.prep.migrate_forces:main",
        "Convert legacy forces.txt runs to forces.npy.",
    ),
    "cgschnet-finetune": (
        "prep",
        "md_simulations.prep.cgschnet_finetune:main",
        "Fine-tuning helpers for the CGSchNet transferable checkpoint.",
    ),
    "cgschnet-priors": (
        "prep",
        "md_simulations.prep.cgschnet_priors:main",
        "Fit the priors of a CGSchNet trained from scratch.",
    ),
    "cgschnet-transferable-priors": (
        "prep",
        "md_simulations.prep.cgschnet_priors:main_transferable",
        "Fit the transferable protein priors across many peptide topologies.",
    ),
    "tica": (
        "analysis",
        "md_simulations.analysis.tica:main",
        "Time-lagged independent component analysis of a trajectory.",
    ),
    "cvs": (
        "analysis",
        "md_simulations.analysis.cvs:main",
        "Collective-variable free-energy surfaces of a trajectory.",
    ),
    "basins": (
        "analysis",
        "md_simulations.analysis.basins:main",
        "Two-state basin populations, kinetics and convergence.",
    ),
    "umbrella": (
        "sampling",
        "md_simulations.sampling.umbrella:main",
        "Grid umbrella sampling of the alanine-dipeptide (phi, psi) plane.",
    ),
    "equilibrate-hbonds": (
        "sampling",
        "md_simulations.sampling.equilibrate_h_bonds:main",
        "Per-frame equilibration of constrained bonds.",
    ),
    "resample-hbonds": (
        "sampling",
        "md_simulations.sampling.resample_h_bonds:main",
        "Give a trajectory's constrained bond lengths their thermal width.",
    ),
}

GROUP_SUMMARIES: dict[str, str] = {
    "prep": "Prepare inputs: frames, CGSchNet maps, embeddings, datasets, priors.",
    "analysis": "Analyse trajectories: TICA, collective variables, basins.",
    "sampling": "Enhanced-sampling tools: umbrella grids and constrained-bond restarts.",
}


def verbs_of(group: str) -> dict[str, tuple[str, str, str]]:
    """Return the rows of one group, in table order.

    :param group: A group name, e.g. ``"prep"``.
    :return: The :data:`VERBS` rows whose group is ``group``."""
    return {verb: row for verb, row in VERBS.items() if row[0] == group}


def alias(verb: str) -> str:
    """Return the standalone command name for a verb.

    :param verb: A verb of any group, e.g. ``"cgschnet-priors"``.
    :return: The ``md-sim-<verb>`` entry-point name, also the ``prog`` its usage line shows."""
    return f"md-sim-{verb}"


def exit_code(code: object) -> int:
    """Translate a ``SystemExit`` code as the interpreter would.

    :param code: ``SystemExit.code``.
    :return: ``0`` for ``None``, the int itself, and ``1`` after printing any other value
        to stderr."""
    if code is None:
        return 0
    if isinstance(code, int):
        return code
    print(code, file=sys.stderr)
    return 1


def dispatch(group: str, verb: str, argv: list[str]) -> int:
    """Run a verb's ``main()`` as its standalone command would.

    ``sys.argv`` is set to the alias name plus ``argv`` untouched, so the script's own argparse
    shows ``md-sim-<verb>`` in its usage and sees exactly the arguments the alias would.

    :param group: The group the verb belongs to in :data:`VERBS`.
    :param verb: A verb of that group.
    :param argv: Every argument after the verb, passed through unparsed.
    :return: The process exit code (0 when ``main()`` returns or exits with ``None``)."""
    _, target, _ = VERBS[verb]
    module_name, _, func_name = target.partition(":")
    saved = sys.argv
    sys.argv = [alias(verb), *argv]
    try:
        result = getattr(importlib.import_module(module_name), func_name)()
    except SystemExit as exc:
        return exit_code(exc.code)
    finally:
        sys.argv = saved
    return result if isinstance(result, int) else 0
