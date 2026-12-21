"""The engine benchmark derives its configs into a scratch directory and times steps, not startup.

The fake timers stand in for the engine; what they test is the arithmetic and the run order."""

import importlib.util
from pathlib import Path

import pytest

from md_simulations.config import load_config

REPO = Path(__file__).resolve().parents[2]
FIXTURE = REPO / "tests" / "fixtures" / "trpcage-cgschnet.yaml"
STEPS = 2000


def _load_script():
    """Import the example script by path (``examples/`` is not a package)."""
    path = REPO / "examples" / "torch_potentials" / "benchmark_cgschnet_engine.py"
    spec = importlib.util.spec_from_file_location("benchmark_cgschnet_engine", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bench = _load_script()


def _inside(path: Path, parent: Path) -> bool:
    """Whether *path* lies under *parent*."""
    return parent in path.resolve().parents


def test_runs_write_to_scratch(tmp_path, monkeypatch):
    """Every derived config, run through a fake engine, writes under the scratch directory only."""
    data_root = tmp_path / "data"
    data_root.mkdir()
    scratch = tmp_path / "scratch"
    written: list[Path] = []

    class _FakeEngine:
        def __init__(self, config, root, logger):
            self.config, self.root = config, root

        def run(self):
            out = self.config.output_dir(self.root)
            out.mkdir(parents=True)
            written.append(out)
            return out

    monkeypatch.setattr(
        "md_simulations.engines.build_engine", lambda c, r, lg: _FakeEngine(c, r, lg)
    )
    config = load_config(FIXTURE)
    bench.measure(config, data_root, scratch, STEPS)

    assert len(written) == 6  # a warm-up, a short and a long run per setting
    assert len(set(written)) == 6
    assert all(_inside(out, scratch) for out in written)
    assert list(data_root.iterdir()) == []


@pytest.mark.parametrize("cuda_graph", [False, True])
def test_derived_config(tmp_path, cuda_graph):
    """The derived config keeps the model, applies the changes and saves at least one frame."""
    config = load_config(FIXTURE)
    derived = bench.derived_config(
        config, tmp_path / "out", cuda_graph=cuda_graph, steps=STEPS, n_replicas=3
    )
    assert derived.cuda_graph is cuda_graph
    assert derived.dtype == "float32"
    assert derived.n_replicas == 3
    assert derived.num_steps == STEPS
    assert derived.num_steps // derived.output_freq >= 1
    assert derived.output_dir(tmp_path / "data") == tmp_path / "out"
    assert derived.model_file == config.model_file
    assert derived.temperature == config.temperature


def test_n_replicas_defaults_to_config(tmp_path):
    """Without ``n_replicas`` the config's own count stays."""
    config = load_config(FIXTURE)
    derived = bench.derived_config(config, tmp_path, cuda_graph=False, steps=STEPS)
    assert derived.n_replicas == config.n_replicas


def test_cpu_config_fails_before_any_run(tmp_path):
    """A config on a CPU device is refused while the plan is built, before an engine runs."""
    config = load_config(FIXTURE).model_copy(update={"device": "cpu"})
    calls = []
    with pytest.raises(ValueError, match="cuda_graph"):
        bench.measure(config, tmp_path, tmp_path / "s", STEPS, timer=lambda c, r: calls.append(c))
    assert calls == []


def test_step_time_excludes_startup(tmp_path):
    """Startup that differs between settings does not change the ms per step."""
    startup = {False: 5.0, True: 40.0}
    per_step = {False: 0.012, True: 0.004}

    def timer(config, data_root):
        return startup[config.cuda_graph] + per_step[config.cuda_graph] * config.num_steps

    timings = bench.measure(load_config(FIXTURE), tmp_path, tmp_path / "s", STEPS, timer=timer)
    assert [t.cuda_graph for t in timings] == [False, True]
    for t in timings:
        assert t.ms_per_step == pytest.approx(1000 * per_step[t.cuda_graph])
        assert t.startup_s == pytest.approx(startup[t.cuda_graph])


@pytest.mark.parametrize("warmup_steps, positive", [(100, True), (0, False)])
def test_one_time_cost_falls_on_the_warm_up(tmp_path, warmup_steps, positive):
    """A first-run cost per setting lands on the warm-up; without one it drives the step time negative."""
    per_step, first_run = 0.002, 10.0
    seen: set[bool] = set()
    steps: list[int] = []

    def timer(config, data_root):
        steps.append(config.num_steps)
        once = 0.0 if config.cuda_graph in seen else first_run
        seen.add(config.cuda_graph)
        return once + 3.0 + per_step * config.num_steps

    timings = bench.measure(
        load_config(FIXTURE),
        tmp_path,
        tmp_path / "s",
        STEPS,
        timer=timer,
        warmup_steps=warmup_steps,
    )
    assert (steps[0] == warmup_steps) is positive
    for t in timings:
        assert (t.ms_per_step == pytest.approx(1000 * per_step)) is positive
        assert (t.ms_per_step > 0) is positive
