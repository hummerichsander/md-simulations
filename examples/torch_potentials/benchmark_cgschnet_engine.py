"""Time the ``cgschnet`` MD engine with and without ``cuda_graph``.

For each setting the engine first runs an untimed warm-up of ``--warmup-steps`` (default 100),
then a config for ``--steps`` and again for ``2 * --steps`` (default 2000). The difference of the
two wall times is the cost of ``--steps`` steps, so it is reported as ms per step, and what is
left of the shorter run is the startup every run pays (model load, prior specialisation, graph
capture) in seconds. Every run writes into a temporary directory, never into the data root, and
logs through the default CSV tracker.

Run on a CUDA host (the A30) with::

    python examples/torch_potentials/benchmark_cgschnet_engine.py \\
        --config trpcage-cgschnet-300K.yaml --data-root data --steps 2000

Both settings run in float32, as ``cuda_graph`` requires it, and on the config's own device,
which must be CUDA. One frame is saved per run, so the files cost the same for either setting.
The first run of a setting also pays one-time costs: CUDA initialisation and the file cache on the
first run in the process, Triton compilation of the fused kernels on the first ``cuda_graph`` run,
about 10 s on an RTX 4060. They fall on the warm-up;
without it (``--warmup-steps 0``) they land in the short run alone and shrink the difference, so
the ms per step comes out too low or even negative."""

import argparse
import logging
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from md_simulations.config import CGSchNetConfig, load_config, resolve_data_root

SETTINGS = (False, True)


class Timing(NamedTuple):
    """The measured cost of one ``cuda_graph`` setting."""

    cuda_graph: bool
    ms_per_step: float
    startup_s: float


def derived_config(
    config: CGSchNetConfig,
    scratch: Path,
    *,
    cuda_graph: bool,
    steps: int,
    n_replicas: int | None = None,
) -> CGSchNetConfig:
    """Return *config* for a benchmark run of *steps* steps that writes under *scratch*.

    The config is validated again (``model_copy`` would skip the ``cuda_graph`` check), the output
    goes to the absolute path *scratch*, which ``resolve`` passes through whatever the data root,
    and ``output_freq`` is *steps* so that one frame is saved.

    :raises ValueError: If the config cannot run with ``cuda_graph`` (not a CUDA device)."""
    data = config.model_dump()
    data.update(
        output_subdir=str(scratch),
        num_steps=steps,
        output_freq=steps,
        report_interval=steps,
        cuda_graph=cuda_graph,
        dtype="float32",
    )
    if n_replicas is not None:
        data["n_replicas"] = n_replicas
    return type(config).model_validate(data)


def run_once(config: CGSchNetConfig, data_root: Path) -> float:
    """Run the engine on *config* and return the wall time in seconds."""
    from md_simulations.engines import build_engine

    logger = logging.getLogger("benchmark_cgschnet_engine")
    engine = build_engine(config, data_root, logger)
    start = time.perf_counter()
    engine.run()
    return time.perf_counter() - start


def measure(
    config: CGSchNetConfig,
    data_root: Path,
    scratch: Path,
    steps: int,
    n_replicas: int | None = None,
    timer: Callable[[CGSchNetConfig, Path], float] = run_once,
    warmup_steps: int = 100,
) -> list[Timing]:
    """Time both ``cuda_graph`` settings from a run of *steps* and one of ``2 * steps``.

    Every config is derived before the first run, so a config that cannot run fails at once.
    ``(t2 - t1) / steps`` is the step time and ``t1 - (t2 - t1)`` the startup, so a startup that
    differs between the settings does not leak into the step time. That holds only if both runs pay
    the same startup, so an untimed warm-up run per setting takes the one-time costs first.

    :param timer: Runs a config and returns its seconds; replaced by a fake in the tests.
    :param warmup_steps: Steps of the untimed warm-up run per setting; 0 skips it."""
    factors = (0, 1, 2) if warmup_steps > 0 else (1, 2)
    plan = {
        (graph, factor): derived_config(
            config,
            scratch / f"graph-{graph}-x{factor}",
            cuda_graph=graph,
            steps=factor * steps if factor else warmup_steps,
            n_replicas=n_replicas,
        )
        for graph in SETTINGS
        for factor in factors
    }
    timings = []
    for graph in SETTINGS:
        if warmup_steps > 0:
            timer(plan[graph, 0], data_root)
        t1 = timer(plan[graph, 1], data_root)
        t2 = timer(plan[graph, 2], data_root)
        timings.append(Timing(graph, 1000.0 * (t2 - t1) / steps, t1 - (t2 - t1)))
    return timings


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(
        description="Time the cgschnet engine with and without cuda_graph.",
    )
    parser.add_argument("--config", required=True, help="A cgschnet config (YAML).")
    parser.add_argument(
        "--data-root",
        default=None,
        help="Where the config's inputs live (default: MD_DATA_ROOT, else the config's data_root).",
    )
    parser.add_argument(
        "--n-replicas",
        type=int,
        default=None,
        help="Replicas batched per step (default: the config's).",
    )
    parser.add_argument(
        "--steps", type=int, default=2000, help="Steps of the short run; the long one has twice."
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Steps of the untimed warm-up run per setting (default 100; 0 skips it).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run the benchmark and print one row per setting."""
    args = _parse_args(argv)
    config = load_config(args.config)
    if not isinstance(config, CGSchNetConfig):
        raise SystemExit(f"{args.config}: engine is {config.engine!r}, expected 'cgschnet'")
    data_root = resolve_data_root(config, args.data_root)
    print(f"config {args.config}  data root {data_root}  steps {args.steps}  (output in scratch)")
    with tempfile.TemporaryDirectory(prefix="benchmark_cgschnet_engine_") as tmp:
        try:
            timings = measure(
                config,
                data_root,
                Path(tmp),
                args.steps,
                args.n_replicas,
                warmup_steps=args.warmup_steps,
            )
        except ValueError as exc:
            raise SystemExit(f"cannot benchmark this config: {exc}") from exc
    print(f"{'cuda_graph':>10} {'ms/step':>10} {'startup s':>10}")
    for t in timings:
        print(f"{t.cuda_graph!s:>10} {t.ms_per_step:>10.3f} {t.startup_s:>10.1f}")


if __name__ == "__main__":
    main()
