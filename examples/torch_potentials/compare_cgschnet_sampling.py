"""Check that the CGSchNet fast forces sample the same distributions as the current path.

Three arms of ``--replicas`` chains (``LangevinBAOAB`` at the config's temperature, timestep and
friction) start from the same structures: the current path (``fast_forces=False``) with seeds
``--seed`` and ``--seed + 1``, and the fast path (``fast_forces=True``) with ``--seed + 2``. A frame
is taken every ``--stride`` steps and the first ``--discard`` of them are dropped. Per frame the
observables are the potential energy [kJ/mol], the radius of gyration [nm], the first-to-last CA
distance [nm], the kinetic temperature [K] and the backbone phi and psi [rad].

Two checks decide the exit code (1 if any observable fails, else 0):

* z: ``|mean_fast - mean_current| / sqrt(se_fast^2 + se_current^2)`` below ``--z-limit`` (4), on
  the scalars and on the mean cosine and sine of phi and psi over residues. A standard error comes
  from the per-replica means, never from the frames, which one chain makes correlated; both current
  arms are pooled.
* Jensen-Shannon divergence on shared bins between the fast arm and the pooled current arms,
  judged by a replica permutation test: whole replicas are shuffled among the three arms
  ``--permutations`` (1000) times, and the observable passes if the share of shuffles that diverge
  at least as much, the p-value, exceeds ``--p-limit`` (0.01). Shuffling replicas rather than
  frames keeps the correlation of a chain's frames in the null distribution, so a slowly mixing
  observable is not failed for its noise.

``--output`` receives ``report.json`` and ``histograms.png``. A chain that goes non-finite aborts
the run. The statistics are functions over arrays; the sampling needs a CUDA host (the A30 for the
default 500,000 steps)::

    python examples/torch_potentials/compare_cgschnet_sampling.py \\
        --config trpcage-cgschnet-300K.yaml --data-root data --output runs/sampling"""

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import mdtraj as md
import numpy as np
import torch
from cgschnet_chain import chain_inputs
from numpy.typing import NDArray

from md_simulations.cgschnet.potential import CGSchNetPotential
from md_simulations.config import CGSchNetConfig, load_config, resolve_data_root
from md_simulations.core.torch_integrators import LangevinBAOAB
from md_simulations.units import R_KJMOL

logger = logging.getLogger("compare_cgschnet_sampling")

SCALARS = {
    "energy": "Potential energy [kJ/mol]",
    "radius_of_gyration": "Radius of gyration [nm]",
    "end_to_end": "First-to-last CA distance [nm]",
    "temperature": "Kinetic temperature [K]",
}
ANGLES = {"phi": "Phi [rad]", "psi": "Psi [rad]"}
ARMS = ("Current A", "Current B", "Fast")


def replica_means(x: NDArray) -> NDArray:
    """Return the time average of each replica of *x*, shape ``(R, T)`` to ``(R,)``."""
    return x.mean(axis=1)


def standard_error(means: NDArray) -> float:
    """Return the standard error of the mean of independent per-replica *means*."""
    return float(means.std(ddof=1) / np.sqrt(len(means)))


def z_score(fast: NDArray, current_a: NDArray, current_b: NDArray) -> float:
    """Return ``|mean_fast - mean_current| / sqrt(se_fast^2 + se_current^2)``.

    Each argument is ``(R, T)``. The errors are over per-replica means, as a replica's frames are
    correlated, and the two current arms are pooled replica by replica."""
    fast_means = replica_means(fast)
    current_means = np.concatenate([replica_means(current_a), replica_means(current_b)])
    difference = abs(fast_means.mean() - current_means.mean())
    error = np.hypot(standard_error(fast_means), standard_error(current_means))
    if error == 0.0:
        return 0.0 if difference == 0.0 else float("inf")
    return float(difference / error)


def shared_edges(
    arrays: list[NDArray], bins: int, value_range: tuple[float, float] | None = None
) -> NDArray:
    """Return ``bins + 1`` histogram edges that span all *arrays*, or *value_range* if given."""
    if value_range is None:
        flat = np.concatenate([a.ravel() for a in arrays])
        value_range = (float(flat.min()), float(flat.max()))
    return np.linspace(*value_range, bins + 1)


def jensen_shannon(p: NDArray, q: NDArray) -> NDArray:
    """Return the Jensen-Shannon divergence in nats between histogram counts *p* and *q*.

    :param p: Counts over bins on the last axis; leading axes are batched.
    :return: One divergence per leading index, a 0-d array for 1-d counts."""
    p = p / p.sum(-1, keepdims=True)
    q = q / q.sum(-1, keepdims=True)
    m = 0.5 * (p + q)

    def kl(x: NDArray) -> NDArray:
        ratio = np.divide(x, m, out=np.ones_like(x), where=x > 0)
        return (x * np.log(ratio)).sum(-1)

    return 0.5 * (kl(p) + kl(q))


def permutation_test(
    fast: NDArray,
    current_a: NDArray,
    current_b: NDArray,
    edges: NDArray,
    *,
    permutations: int,
    rng: np.random.Generator,
) -> tuple[float, float]:
    """Return the fast-against-current divergence and its p-value under replica shuffles.

    Each arm is ``(R, ...)``; every replica is histogrammed once on *edges*, and a shuffle deals
    whole replicas to a fast-sized arm and the rest.

    :return: ``(divergence, p)``, with ``p = (1 + #{shuffled >= observed}) / (1 + permutations)``."""
    counts = np.stack([np.histogram(x, edges)[0] for x in (*fast, *current_a, *current_b)]).astype(
        float
    )
    n = len(fast)
    observed = float(jensen_shannon(counts[:n].sum(0), counts[n:].sum(0)))

    order = np.argsort(rng.random((permutations, len(counts))), axis=1)
    null = jensen_shannon(counts[order[:, :n]].sum(1), counts[order[:, n:]].sum(1))
    # a tolerance, as a shuffle that reproduces the observed split must count as at least as large.
    exceeded = int(np.sum(null >= observed - 1e-12))
    return observed, (1 + exceeded) / (1 + permutations)


def discard(samples: dict[str, NDArray], fraction: float) -> dict[str, NDArray]:
    """Drop the first *fraction* of the frames of every observable (axis 1)."""
    return {name: x[:, int(fraction * x.shape[1]) :] for name, x in samples.items()}


def compare(
    fast: dict[str, NDArray],
    current_a: dict[str, NDArray],
    current_b: dict[str, NDArray],
    *,
    z_limit: float = 4.0,
    p_limit: float = 0.01,
    permutations: int = 1000,
    seed: int = 0,
    bins: int = 50,
) -> dict[str, Any]:
    """Compare the fast arm with the two current arms observable by observable.

    Each arm maps an observable to ``(R, T)`` (or ``(R, T, K)`` for phi and psi) after burn-in.

    :param p_limit: A divergence passes if its permutation p-value exceeds this.
    :param seed: Seed of the replica shuffles, so a report can be reproduced.
    :param bins: Histogram bins of the divergences; the angles use their own range, -pi to pi.
    :return: ``{"z": {view: {...}}, "divergence": {observable: {...}}, "passed": bool}``."""
    rng = np.random.default_rng(seed)
    z_report, divergence_report = {}, {}
    for name in [*SCALARS, *ANGLES]:
        arms = [fast[name], current_a[name], current_b[name]]
        if name in ANGLES:
            views = {f"{name}_cos": [np.cos(x).mean(-1) for x in arms]}
            views[f"{name}_sin"] = [np.sin(x).mean(-1) for x in arms]
            edges = shared_edges(arms, bins, (-np.pi, np.pi))
        else:
            views = {name: arms}
            edges = shared_edges(arms, bins)

        for view, (f, a, b) in views.items():
            z = z_score(f, a, b)
            z_report[view] = {"z": z, "limit": z_limit, "passed": bool(z < z_limit)}

        divergence, p = permutation_test(*arms, edges, permutations=permutations, rng=rng)
        divergence_report[name] = {
            "fast_vs_current": divergence,
            "p": p,
            "permutations": permutations,
            "limit": p_limit,
            "passed": bool(p > p_limit),
        }

    passed = all(r["passed"] for r in z_report.values()) and all(
        r["passed"] for r in divergence_report.values()
    )
    return {"z": z_report, "divergence": divergence_report, "passed": passed}


def require_finite(positions: torch.Tensor, step: int) -> None:
    """Raise if any position is not finite: the chain has blown up and its samples mean nothing.

    :raises FloatingPointError: At *step*, naming the replicas affected."""
    bad = ~torch.isfinite(positions).flatten(1).all(dim=1)
    if bad.any():
        raise FloatingPointError(
            f"step {step}: non-finite positions in replicas {bad.nonzero().flatten().tolist()}"
        )


class Observer:
    """Reads the per-frame observables off a batch of chains in the caller's bead order."""

    def __init__(self, topology: md.Topology, masses: NDArray) -> None:
        self.topology = topology
        self.masses = masses
        ca = [a.index for a in topology.atoms if a.name == "CA"]
        self.first_ca, self.last_ca = ca[0], ca[-1]
        template = md.Trajectory(np.zeros((1, topology.n_atoms, 3)), topology)
        self.phi_indices = md.compute_phi(template)[0]
        self.psi_indices = md.compute_psi(template)[0]

    def __call__(self, x: NDArray, v: NDArray, energy: NDArray) -> dict[str, NDArray]:
        """Return the observables of ``(R, N, 3)`` positions [nm], velocities [nm/ps] and ``(R,)`` energies.

        :return: ``(R,)`` arrays, ``(R, K)`` for phi and psi."""
        m = self.masses[None, :, None]
        centre = (m * x).sum(1, keepdims=True) / m.sum()
        rg = np.sqrt((m * (x - centre) ** 2).sum((1, 2)) / m.sum())
        kinetic = (m * v**2).sum((1, 2))
        traj = md.Trajectory(x, self.topology)
        return {
            "energy": energy,
            "radius_of_gyration": rg,
            "end_to_end": np.linalg.norm(x[:, self.first_ca] - x[:, self.last_ca], axis=-1),
            "temperature": kinetic / (3 * x.shape[1] * R_KJMOL),
            "phi": md.compute_dihedrals(traj, self.phi_indices),
            "psi": md.compute_dihedrals(traj, self.psi_indices),
        }


def run_arm(
    potential: CGSchNetPotential,
    positions: torch.Tensor,
    masses: torch.Tensor,
    observer: Observer,
    config: CGSchNetConfig,
    *,
    steps: int,
    stride: int,
    seed: int,
) -> dict[str, NDArray]:
    """Run ``(R, N, 3)`` *positions* for *steps* steps and return the observables of every frame.

    :return: Observable to ``(R, T)`` (``(R, T, K)`` for phi and psi), ``T = steps // stride``."""
    torch.manual_seed(seed)
    chain = LangevinBAOAB(
        potential,
        masses,
        temperature=config.temperature,
        timestep=config.timestep,
        friction=config.friction,
    )
    chain.set_positions(positions)

    frames: list[dict[str, NDArray]] = []
    for frame in range(steps // stride):
        chain.step(stride)
        require_finite(chain.positions, (frame + 1) * stride)
        with torch.no_grad():
            energy = potential(chain.positions).double().cpu().numpy()
        frames.append(
            observer(
                chain.positions.double().cpu().numpy(),
                chain.velocities.double().cpu().numpy(),
                energy,
            )
        )
        if (frame + 1) % max(1, (steps // stride) // 10) == 0:
            logger.info("frame %d / %d", frame + 1, steps // stride)
    return {name: np.stack([f[name] for f in frames], axis=1) for name in frames[0]}


def plot_histograms(
    arms: dict[str, dict[str, NDArray]], report: dict[str, Any], path: Path, bins: int = 50
) -> None:
    """Write the histograms of every observable, one curve per arm, to *path*."""
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401

        plt.style.use(["science", "nature", "no-latex"])
    except (ImportError, OSError):
        pass

    labels = {**SCALARS, **ANGLES}
    fig, axes = plt.subplots(2, 3, figsize=(6.9, 5.0), layout="constrained")
    for ax, name in zip(axes.ravel(), labels):
        samples = [arms[arm][name] for arm in arms]
        edges = shared_edges(samples, bins, (-np.pi, np.pi) if name in ANGLES else None)
        for arm, x in zip(arms, samples):
            ax.stairs(*np.histogram(x, edges, density=True), label=arm)
        ax.set_xlabel(labels[name])
        ax.set_ylabel("Density")
        ax.text(
            0.04,
            0.96,
            f"$p = {report['divergence'][name]['p']:.3f}$",
            transform=ax.transAxes,
            va="top",
            ha="left",
        )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside lower center", ncol=len(arms))
    fig.savefig(path, dpi=400, bbox_inches="tight")
    plt.close(fig)


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Compare the sampled distributions of the CGSchNet fast and current forces.",
    )
    parser.add_argument("--config", required=True, help="A cgschnet config (YAML).")
    parser.add_argument(
        "--output", required=True, help="Directory for report.json and histograms.png."
    )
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
    parser.add_argument("--replicas", type=int, default=32, help="Chains per arm.")
    parser.add_argument("--steps", type=int, default=500_000, help="BAOAB steps per chain.")
    parser.add_argument("--stride", type=int, default=500, help="Steps between frames.")
    parser.add_argument(
        "--discard", type=float, default=0.2, help="Leading fraction of frames dropped."
    )
    parser.add_argument("--seed", type=int, default=0, help="Seed of the first current arm.")
    parser.add_argument("--device", default="cuda", help="A CUDA device; the fast path needs one.")
    parser.add_argument("--z-limit", type=float, default=4.0, help="Largest z of a scalar.")
    parser.add_argument(
        "--p-limit",
        type=float,
        default=0.01,
        help="A divergence passes if its replica-permutation p-value exceeds this.",
    )
    parser.add_argument(
        "--permutations", type=int, default=1000, help="Replica shuffles per observable."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Run the three arms, write the report and the histograms, and return the exit code."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    device = torch.device(args.device)
    if device.type != "cuda":
        raise SystemExit(f"--device {args.device}: the fast forces need a CUDA device")

    config = load_config(args.config)
    if not isinstance(config, CGSchNetConfig):
        raise SystemExit(f"{args.config}: engine is {config.engine!r}, expected 'cgschnet'")
    data_root = resolve_data_root(config, args.data_root)
    topology = md.load_topology(str(config.resolve(data_root, args.topology or config.input_pdb)))

    positions, masses = chain_inputs(config, data_root, topology, args.replicas)
    positions, masses = positions.to(device, torch.float32), masses.to(device, torch.float32)
    observer = Observer(topology, masses.double().cpu().numpy())

    arms: dict[str, dict[str, NDArray]] = {}
    for i, (arm, fast) in enumerate(zip(ARMS, (False, False, True))):
        seed = args.seed + i
        potential = CGSchNetPotential.from_config(
            config,
            data_root,
            topology,
            device=device,
            dtype=torch.float32,
            max_batch_frames=args.replicas,
            fast_forces=fast,
        )
        logger.info("%s: fast_forces=%s, seed %d", arm, fast, seed)
        arms[arm] = discard(
            run_arm(
                potential,
                positions,
                masses,
                observer,
                config,
                steps=args.steps,
                stride=args.stride,
                seed=seed,
            ),
            args.discard,
        )
        del potential
        torch.cuda.empty_cache()

    report = compare(
        arms["Fast"],
        arms["Current A"],
        arms["Current B"],
        z_limit=args.z_limit,
        p_limit=args.p_limit,
        permutations=args.permutations,
        seed=args.seed,
    )
    report["arguments"] = vars(args)

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2))
    plot_histograms(arms, report, output / "histograms.png")

    for view, r in report["z"].items():
        print(f"z   {view:<24} {r['z']:>7.2f}  {'pass' if r['passed'] else 'FAIL'}")
    for name, r in report["divergence"].items():
        print(
            f"divergence {name:<17} {r['fast_vs_current']:.2e}  p = {r['p']:.3f}  "
            f"{'pass' if r['passed'] else 'FAIL'}"
        )
    print("PASSED" if report["passed"] else "FAILED")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
