"""Time the ASE and the native torch potentials on a mixed ala2/villin AMBER14+OBC2 batch.

Each step is a forward pass plus the backward pass that yields the forces. The ASE path
evaluates one sample at a time through its calculator; the native path evaluates the whole
batch in one ``energy`` pass over the collated specs. Both score the same hydrogenated
structures, so the energies are printed side by side as a sanity check.

Run with::

    python examples/torch_potentials/benchmark_native.py --device cpu --repeats 2

``--device cuda`` runs the native path on the GPU; the ASE path always runs on the CPU.
Collation is done once per batch, outside the timed step, as ``NativePotential`` does."""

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
) -> tuple[float, np.ndarray]:
    """Best wall time of ``repeats`` steps after one warm-up, and the warm-up's energies.

    :return: ``(seconds per step, energies in kJ/mol)``.
    """
    first = step()
    _sync(device)
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        _sync(device)
        best = min(best, time.perf_counter() - start)
    return best, first.detach().cpu().numpy()


def _native_step(flat: torch.Tensor, collated: CollatedSystem) -> torch.Tensor:
    """One forward and backward pass of the batch on the native path.

    :return: The ``(B,)`` energies in kJ/mol.
    """
    x = flat.clone().requires_grad_(True)
    e = energy(x, collated)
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


def main() -> None:
    """Build both paths for the two systems, time them at each batch size, and print the table."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--repeats", type=int, default=3, help="timed steps per batch size")
    args = parser.parse_args()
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
            f"device={device} torch={torch.__version__} repeats={args.repeats} (best time per step)"
        )
        print(
            f"{'B':>5} {'ASE s/step':>12} {'native s/step':>14} {'speedup':>9} {'max |dE| kJ/mol':>17}"
        )
        for size in BATCH_SIZES:
            batch_names = names[:size]
            batch_coords = coords[:size]
            collated = collate([specs[n] for n in batch_names], device=device)
            flat = torch.as_tensor(np.concatenate(batch_coords), dtype=torch.float64, device=device)

            t_ase, e_ase = _timed(
                partial(_ase_step, ase, batch_names, batch_coords),
                args.repeats,
                torch.device("cpu"),
            )
            t_native, e_native = _timed(partial(_native_step, flat, collated), args.repeats, device)
            max_diff = float(np.max(np.abs(e_native - e_ase)))
            print(
                f"{size:>5} {t_ase:>12.4f} {t_native:>14.4f} {t_ase / t_native:>8.1f}x {max_diff:>17.2e}"
            )


if __name__ == "__main__":
    main()
