"""Time ``LangevinBAOAB`` on a CGSchNet model with the fast forces off and on, per frame count.

For each frame count the chain takes ``--steps`` BAOAB steps at the config's temperature,
timestep and friction, once with ``fast_forces=False`` (autograd through the energy) and once with
``fast_forces=True`` (mlcg's fused kernels in a CUDA graph). The table has one row per path:

* ms/step: wall time of the steps after the first call, with the GPU synchronised.
* speedup: ms/step of the autograd row over this row's.
* first s: the first call, which pays the graph build for the fast path and the warm-up for
  autograd.
* peak MiB: the highest GPU allocation during the run, above what was resident before it.
* RMS dev and max dev: the forces of the path at the run's final positions against a float64
  ``fast_forces=False`` reference at the same positions, the first as the RMS of the difference
  over the RMS of the reference, the second as the largest difference over the largest reference
  force. The fast path is accepted at 1e-3 in the second.

Run on a CUDA host (the A30) with::

    python examples/torch_potentials/benchmark_cgschnet_forces.py \\
        --config trpcage-cgschnet-300K.yaml --data-root data --frames 1 8 32 128

Run it also on a peptide with an N-terminal and an internal proline (``--topology`` its PDB, in an
order other than the model's): the header says whether a bead permutation applies, and a fast path
that loses a term for such a peptide shows in the deviation columns.

The potentials are built with ``max_batch_frames`` of the largest frame count, so no count is
chunked and each one gets its own graph. Both paths run in float32 on one CUDA device."""

import argparse
import time
from typing import NamedTuple

import mdtraj as md
import torch
from cgschnet_chain import chain_inputs
from torch import Tensor

from md_simulations.cgschnet.potential import CGSchNetPotential
from md_simulations.config import CGSchNetConfig, load_config, resolve_data_root
from md_simulations.core.torch_integrators import LangevinBAOAB

DEFAULT_FRAMES = (1, 8, 32, 128)
MIB = 2**20


class Run(NamedTuple):
    """One chain of ``--steps`` steps on one force path."""

    ms_per_step: float
    first_s: float
    peak_mib: float
    final: Tensor


def _sync(device: torch.device) -> None:
    """Wait for queued GPU work so the timer sees the whole step."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def deviations(forces: Tensor, reference: Tensor) -> tuple[float, float]:
    """Return how far *forces* are from *reference*, as ``(relative RMS, relative largest)``.

    The first is the RMS of the difference over the RMS of the reference, the second the largest
    absolute difference over the largest absolute reference force (the measure the potential
    checks every fast build with)."""
    difference = forces.double() - reference.double()
    rms = difference.pow(2).mean().sqrt() / reference.double().pow(2).mean().sqrt()
    largest = difference.abs().max() / reference.double().abs().max()
    return float(rms), float(largest)


def run_chain(
    potential: CGSchNetPotential,
    positions: Tensor,
    masses: Tensor,
    config: CGSchNetConfig,
    steps: int,
    seed: int,
) -> Run:
    """Take one step to time the first call, then *steps* steps to time the rest.

    :param positions: ``(F, N, 3)`` in nm, on the potential's device."""
    device = positions.device
    torch.manual_seed(seed)
    chain = LangevinBAOAB(
        potential,
        masses,
        temperature=config.temperature,
        timestep=config.timestep,
        friction=config.friction,
    )
    chain.set_positions(positions)

    base = torch.cuda.memory_allocated(device)
    torch.cuda.reset_peak_memory_stats(device)
    _sync(device)
    start = time.perf_counter()
    chain.step(1)
    _sync(device)
    first_s = time.perf_counter() - start

    start = time.perf_counter()
    chain.step(steps)
    _sync(device)
    ms_per_step = 1000.0 * (time.perf_counter() - start) / steps
    peak_mib = (torch.cuda.max_memory_allocated(device) - base) / MIB
    return Run(ms_per_step, first_s, peak_mib, chain.positions)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Time LangevinBAOAB on a CGSchNet model with the fast forces off and on.",
    )
    parser.add_argument("--config", required=True, help="A cgschnet config (YAML).")
    parser.add_argument(
        "--data-root",
        default=None,
        help="Where the config's inputs live (default: MD_DATA_ROOT, else the config's data_root).",
    )
    parser.add_argument(
        "--topology",
        default=None,
        help="A PDB with the beads in the caller's order (default: the config's input_pdb).",
    )
    parser.add_argument(
        "--frames",
        type=int,
        nargs="+",
        default=list(DEFAULT_FRAMES),
        help="Frame counts, i.e. replicas stepped together.",
    )
    parser.add_argument("--steps", type=int, default=500, help="Steps timed per frame count.")
    parser.add_argument("--device", default="cuda", help="A CUDA device; the fast path needs one.")
    parser.add_argument("--seed", type=int, default=0, help="Seed of the chain's random draws.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the benchmark and print the table."""
    args = _parse_args(argv)
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit(f"--device {args.device}: the fast forces need a CUDA device")

    config = load_config(args.config)
    if not isinstance(config, CGSchNetConfig):
        raise SystemExit(f"{args.config}: engine is {config.engine!r}, expected 'cgschnet'")
    data_root = resolve_data_root(config, args.data_root)
    topology = md.load_topology(str(config.resolve(data_root, args.topology or config.input_pdb)))

    largest = max(args.frames)
    paths = {
        fast: CGSchNetPotential.from_config(
            config,
            data_root,
            topology,
            device=device,
            dtype=torch.float32,
            max_batch_frames=largest,
            fast_forces=fast,
        )
        for fast in (False, True)
    }
    reference = CGSchNetPotential.from_config(
        config,
        data_root,
        topology,
        device=device,
        dtype=torch.float64,
        max_batch_frames=largest,
        fast_forces=False,
    )

    permuted = paths[False].permutation is not None
    print(
        f"{torch.cuda.get_device_name(device)}  torch {torch.__version__}  "
        f"{topology.n_atoms} beads  bead permutation: {'yes' if permuted else 'no'}  "
        f"steps {args.steps}  T {config.temperature} K  dt {config.timestep} ps  "
        f"friction {config.friction}/ps"
    )
    print(
        f"{'frames':>6} {'fast':>5} {'ms/step':>9} {'speedup':>8} {'first s':>8} "
        f"{'peak MiB':>9} {'RMS dev':>9} {'max dev':>9}"
    )
    for n_frames in args.frames:
        positions, masses = chain_inputs(config, data_root, topology, n_frames)
        positions, masses = positions.to(device, torch.float32), masses.to(device, torch.float32)

        baseline = None
        for fast, potential in paths.items():
            run = run_chain(potential, positions, masses, config, args.steps, args.seed)
            rms, worst = deviations(
                potential.forces(run.final), reference.forces(run.final.double())
            )
            baseline = run.ms_per_step if baseline is None else baseline
            print(
                f"{n_frames:>6} {fast!s:>5} {run.ms_per_step:>9.3f} "
                f"{baseline / run.ms_per_step:>8.2f} {run.first_s:>8.2f} {run.peak_mib:>9.1f} "
                f"{rms:>9.1e} {worst:>9.1e}"
            )


if __name__ == "__main__":
    main()
