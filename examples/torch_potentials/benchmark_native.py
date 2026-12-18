"""Time the ASE and the native torch potentials on a mixed ala2/villin AMBER14+OBC2 batch.

Each step is a forward pass plus the backward pass that yields the forces. The ASE path
evaluates one sample at a time through its calculator; the native path evaluates the whole
batch in one ``energy`` pass over the collated specs. Both score the same hydrogenated
structures, so the energies are printed side by side as a sanity check.

Run with::

    python examples/torch_potentials/benchmark_native.py --device cpu --repeats 2

``--device cuda`` runs the native path on the GPU and adds a peak-memory column; the ASE path
always runs on the CPU. ``--dtype float32`` runs the whole native evaluation (positions and
collated parameters) in single precision, the ASE path stays float64; ``--dtype mixed`` keeps
float64 positions and evaluates the four pair kernels in float32 from float64 distances
(``collate(..., pair_dtype=torch.float32)``, the ``NativePotential(precision="mixed")`` mode).
``--profile`` runs a few native steps of one batch (``--profile-batch``) under ``torch.profiler``
after the table and prints the heaviest ops; ``--trace PATH`` also writes a Chrome trace. ``--compile`` evaluates the native
path through ``torch.compile`` (``energy(..., compile=True)``, an experiment) and adds the first
step's time, which holds the compilation, as its own column. Collation is done once per batch,
outside the timed step, as ``NativePotential`` does."""

import argparse
import tempfile
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path

import mdtraj as md
import numpy as np
import openmm.app as app
import openmm.unit as unit
import torch

from md_simulations.config.base import AmberConfig
from md_simulations.torch_potentials.build import build_potential, build_spec
from md_simulations.torch_potentials.native import CollatedSystem, collate, energy
from md_simulations.torch_potentials.protocol import PotentialLike

FORCEFIELD = ["amber14-all.xml", "implicit/obc2.xml"]
ION_RESIDUES = frozenset({"CL", "NA", "K", "MG", "CA", "ZN", "LI", "RB", "CS", "F", "BR", "I"})
SYSTEMS = ("ala2", "villin")
BATCH_SIZES = (1, 64, 256)
PROFILE_STEPS = 3
PROFILE_ROWS = 25
REPO = Path(__file__).resolve().parents[2]


def _structure(name: str) -> app.PDBFile:
    """Read the ``ala2`` fixture or OpenMM's villin test structure."""
    if name == "ala2":
        return app.PDBFile(str(REPO / "tests" / "fixtures" / "ala2.pdb"))
    return app.PDBFile(str(Path(app.__file__).parent / "data" / "test.pdb"))


def _prepared(name: str, workdir: Path) -> tuple[app.Topology, np.ndarray, Path]:
    """Hydrogenate a structure for ``FORCEFIELD`` and write it as the config's ``input_pdb``.

    :return: ``(topology, positions in nm, pdb path)``; the written file keeps the atom order.
    """
    pdb = _structure(name)
    modeller = app.Modeller(pdb.topology, pdb.positions)
    modeller.deleteWater()
    modeller.delete([r for r in modeller.topology.residues() if r.name.upper() in ION_RESIDUES])
    modeller.topology.setPeriodicBoxVectors(None)
    modeller.addHydrogens(app.ForceField(*FORCEFIELD))
    positions = np.asarray(modeller.positions.value_in_unit(unit.nanometer), dtype=np.float64)
    path = workdir / f"{name}.pdb"
    with open(path, "w") as handle:
        app.PDBFile.writeFile(modeller.topology, modeller.positions, handle)
    return modeller.topology, positions, path


def _timed(
    step: Callable[[], torch.Tensor], repeats: int, device: torch.device
) -> tuple[float, np.ndarray, float]:
    """Best wall time of ``repeats`` steps after one warm-up, and the warm-up's energies and time.

    :return: ``(seconds per step, energies in kJ/mol, seconds of the warm-up step)``.
    """
    start = time.perf_counter()
    first = step()
    _sync(device)
    warm_up = time.perf_counter() - start
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        _sync(device)
        best = min(best, time.perf_counter() - start)
    return best, first.detach().cpu().numpy(), warm_up


def _native_step(
    flat: torch.Tensor, collated: CollatedSystem, compile: bool = False
) -> torch.Tensor:
    """One forward and backward pass of the batch on the native path.

    :return: The ``(B,)`` energies in kJ/mol.
    """
    x = flat.clone().requires_grad_(True)
    e = energy(x, collated, compile=compile)
    e.sum().backward()
    return e.detach()


def _ase_step(
    potentials: dict[str, PotentialLike], names: list[str], coords: list[np.ndarray]
) -> torch.Tensor:
    """One forward and backward pass of the batch on the ASE path, one sample at a time.

    :return: The ``(B,)`` energies in kJ/mol.
    """
    xs = [torch.as_tensor(c, dtype=torch.float64).requires_grad_(True) for c in coords]
    es = torch.stack([potentials[n](x) for n, x in zip(names, xs)])
    es.sum().backward()
    return es.detach()


def _sync(device: torch.device) -> None:
    """Wait for queued GPU work so the timer sees the whole step."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _profile(
    flat: torch.Tensor,
    collated: CollatedSystem,
    device: torch.device,
    trace: str | None,
    compile: bool = False,
) -> None:
    """Profile ``PROFILE_STEPS`` native steps and print the heaviest ops by self device time.

    :param trace: Path for a Chrome trace of the profiled steps, or ``None``.
    """
    from torch.profiler import ProfilerActivity, profile

    activities = [ProfilerActivity.CPU]
    sort_by = "self_cpu_time_total"
    if device.type == "cuda":
        activities.append(ProfilerActivity.CUDA)
        sort_by = "self_device_time_total"
    _native_step(flat, collated, compile)  # warm-up, so one-off setup stays out of the profile
    _sync(device)
    with profile(activities=activities) as prof:
        for _ in range(PROFILE_STEPS):
            _native_step(flat, collated, compile)
        _sync(device)
    print(f"\nprofile: {PROFILE_STEPS} native steps, top {PROFILE_ROWS} ops by {sort_by}")
    print(prof.key_averages().table(sort_by=sort_by, row_limit=PROFILE_ROWS))
    if trace:
        prof.export_chrome_trace(trace)
        print(f"chrome trace written to {trace}")


def main() -> None:
    """Build both paths for the two systems, time them at each batch size, and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3, help="timed steps per batch size")
    parser.add_argument(
        "--dtype",
        choices=("float64", "float32", "mixed"),
        default="float64",
        help="floating dtype of the native path's positions and parameters; mixed = float64 "
        "positions with float32 pair kernels",
    )
    parser.add_argument(
        "--compile",
        action="store_true",
        help="evaluate the native path through torch.compile (energy(..., compile=True))",
    )
    parser.add_argument(
        "--profile", action="store_true", help="profile native steps of one batch after the table"
    )
    parser.add_argument(
        "--profile-batch",
        type=int,
        choices=BATCH_SIZES,
        default=64,
        help="batch size to profile (with --profile)",
    )
    parser.add_argument(
        "--trace", metavar="PATH", help="write a Chrome trace here (with --profile)"
    )
    args = parser.parse_args()
    if args.trace and not args.profile:
        parser.error("--trace needs --profile")
    mixed = args.dtype == "mixed"
    dtype = torch.float64 if mixed else getattr(torch, args.dtype)
    pair_dtype = torch.float32 if mixed else None
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda requested but torch sees no CUDA device")

    rng = np.random.default_rng(0)
    largest = max(BATCH_SIZES)
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        specs, ase, base = {}, {}, {}
        for name in SYSTEMS:
            topology, positions, pdb = _prepared(name, workdir)
            config = AmberConfig(
                system=name,
                output_subdir=name,
                input_pdb=str(pdb),
                forcefield=FORCEFIELD,
                implicit_solvent=True,
            )
            # The structures are absolute paths in the temporary directory, which is the data root.
            specs[name] = build_spec(config, topology, data_root=workdir)
            ase[name] = build_potential(
                md.Topology.from_openmm(topology), config, workdir, backend="ase"
            )
            base[name] = positions

        # Sample i is the system i % 2, perturbed by a few thousandths of a nanometre.
        names = [SYSTEMS[i % len(SYSTEMS)] for i in range(largest)]
        coords = [base[n] + rng.normal(0.0, 0.002, size=base[n].shape) for n in names]

        print(
            f"device={device} dtype={args.dtype} torch={torch.__version__} "
            f"repeats={args.repeats} (best time per step) "
            f"native={'torch.compile' if args.compile else 'eager'}"
        )
        peak = device.type == "cuda"
        print(
            f"{'B':>5} {'ASE s/step':>12} {'native s/step':>14} {'speedup':>9} {'max |dE| kJ/mol':>17}"
            + (f" {'peak MiB':>9}" if peak else "")
            + (f" {'1st step s':>11}" if args.compile else "")
        )
        for size in BATCH_SIZES:
            batch_names = names[:size]
            batch_coords = coords[:size]
            collated = collate(
                [specs[n] for n in batch_names], device=device, dtype=dtype, pair_dtype=pair_dtype
            )
            flat = torch.as_tensor(np.concatenate(batch_coords), dtype=dtype, device=device)

            t_ase, e_ase, _ = _timed(
                partial(_ase_step, ase, batch_names, batch_coords),
                args.repeats,
                torch.device("cpu"),
            )
            if peak:
                torch.cuda.reset_peak_memory_stats(device)
            t_native, e_native, first = _timed(
                partial(_native_step, flat, collated, args.compile), args.repeats, device
            )
            max_diff = float(np.max(np.abs(e_native.astype(np.float64) - e_ase)))
            row = f"{size:>5} {t_ase:>12.4f} {t_native:>14.4f} {t_ase / t_native:>8.1f}x {max_diff:>17.2e}"
            if peak:
                row += f" {torch.cuda.max_memory_allocated(device) / 2**20:>9.0f}"
            if args.compile:
                row += f" {first:>11.2f}"
            print(row)
            del collated, flat

        if args.profile:
            size = args.profile_batch
            collated = collate(
                [specs[n] for n in names[:size]], device=device, dtype=dtype, pair_dtype=pair_dtype
            )
            flat = torch.as_tensor(np.concatenate(coords[:size]), dtype=dtype, device=device)
            _profile(flat, collated, device, args.trace, args.compile)


if __name__ == "__main__":
    main()
