# md-simulations

Shared conventions come from `../claude-instructions` (loaded via `../CLAUDE.md`). Additions and
overrides for this project:

- **Python**: 3.10–3.12 for the core package and all extras except the `cgschnet`
  family; `cgschnet`, `cgschnet-potentials` and `cgschnet-dataset` all pull `mlcg`,
  which needs 3.12 (marker-gated, so it is unavailable on 3.10/3.11). The dev env
  (`.python-version`) is 3.12 so all three are available. `uv.lock` therefore resolves torch
  2.13.0+cu130 for Python >=3.12 but keeps 2.11.0+cu130 for 3.10/3.11 off macOS. On macOS
  (`required-environments` darwin arm64) it installs the PyPI CPU torch 2.13.0 through darwin-gated
  wheel URLs in `[tool.uv.sources]` (an index pin there conflicts with mlcg[cu130]'s CUDA-13 pin,
  which uv applies in every split), and `cu130` skips `mlcg[cu130]` on darwin; the Linux resolution
  is unchanged. `--extra cgschnet-potentials` syncs on macOS, but `import mlcg` fails: `pyg_lib`
  has no macOS wheel, so the cgschnet tests stay cluster-only.
- **mlcg** is pinned in `[tool.uv.sources]` to commit `31fc4e0`, an untagged commit on mlcg `main`
  (upstream had no `v0.3.0` tag when it was chosen); the pin comment says to swap in the tag's
  commit once it exists. mlcg 0.3.0 replaces `torch-cluster` with `pyg_lib`, so
  `no-build-isolation-package` and the `pyg-cu130` index (`torch-2.13.0+cu130`) follow it. The pin
  is byte-identical in `simulations` and `split-flows-public` (two URLs for one package is a hard
  uv error). `docs/mlcg-0.3.0-upgrade.md` has the evaluation and what the upgrade changed.
- The `cgschnet` extras depend on **plain `mlcg`** and leave the CUDA line to the
  top-level project; `mlcg[cu130]` (torch 2.13 + the CUDA-13 wheel indexes) is the
  separate, orthogonal `cu130` extra. Locally that means
  `uv sync --extra cgschnet --extra cu130` (the extra pins the CUDA-13 wheel indexes,
  so no `--torch-backend` flag is needed -- and `uv sync` does not accept one); a consumer pinning
  its own torch (e.g. split-flows at torch 2.9.1/cu128) takes `cgschnet` alone, but must declare
  `pyg_lib>=0.7.0` itself from the PyG index of *its* torch build: mlcg 0.3.0 imports
  `pyg_lib.ops` at module level, and plain `mlcg` does not pull it in. Never
  put `mlcg[cu130]` back into a `cgschnet*` extra — that coupling is what forced
  split-flows into a second venv.
- **`platform: CUDA` needs the `openmm-cuda` extra.** The plain `openmm` wheel on PyPI
  ships only Reference/CPU/OpenCL, so `Platform.getPlatformByName("CUDA")` raises and a
  GPU job silently has no device. `openmm-cuda` adds `openmm[cuda13]` (the separate
  OpenMM-CUDA-13 wheel) and is deliberately *not* folded into `cu130` alone, since the
  AMBER/AWSEM engines want the CUDA platform without any torch:
  `uv sync --extra openmm-cuda`. Anything running MD on a GPU — every `--gres=gpu:1`
  slurm wrapper — needs it; `cu130` includes it for the full CUDA-13 stack.
  `[tool.uv] constraint-dependencies` holds nvrtc/nvcc below 13.2 to match the cluster
  driver's CUDA 13.1; without that the newest toolkit emits PTX the driver cannot JIT
  and `Context` creation dies with `CUDA_ERROR_UNSUPPORTED_PTX_VERSION (222)`.
- Typical third-party imports are `numpy`, `openmm`, `mdtraj`; internal ones are
  `from md_simulations.core.integrators import ...`, `from md_simulations.config import ...`:

  ```python
  from pathlib import Path
  import logging

  import numpy as np
  import openmm
  import openmm.app as app
  import openmm.unit as unit
  ```

- Keep smoke tests tiny (a handful of MD steps) so the suite stays fast.
- **Lint and size**: `ruff check . && ruff format --check .` covers the whole tree including
  `tests/` (rules `E4`, `E7`, `E9`, `F`, `I`, `UP`, `B`); only `prep/_vendor/` is excluded. No
  module of ours exceeds 700 lines (the largest in `src/`, `cgschnet/dataset.py`, is 635 lines); a module that outgrows the bar is split by moving code, not by editing it.
- **Docstrings** follow `../claude-instructions/python-style.md`: a one-line summary on every public
  class, method and function; `:param`/`:return:` only where the name and annotation do not already
  say it; never `:return: None`.
- `src/md_simulations/prep/_vendor/` holds third-party code kept verbatim (`olives.py`, with its
  own README and citation header). It is exempt from ruff, docstring and size rules, nothing
  imports it and it has no entry point; do not edit it.

### Torch potentials

Applies to `src/md_simulations/torch_potentials/` (and any torch code elsewhere):

- Keep the public torch API in **nm / kJ·mol⁻¹ / kJ·mol⁻¹·nm⁻¹**. Every conversion
  factor and physical constant (kcal/mol, nm/Å, the gas constant) is *defined* in `units.py`
  (stdlib only), never per-calculator or per-module; `bridge.py` re-exports the two it uses and
  keeps only the ASE/eV factors. ASE-backed engines convert
  inside `bridge.EnergyFn`; native-torch engines apply the factors as autograd ops at
  their own module boundary, so their force conversion is derived rather than
  hand-written; the native kernels keep to the same rule (`ONE_4PI_EPS0` and the other digits are
  OpenMM's own, defined in `units.py`). The one exception is `cgschnet/fast_forces.py`: a replayed CUDA
  graph has no autograd to derive the conversion, so `CGSchNetPotential.forces` multiplies by
  `NM_TO_ANG * energy_to_kjmol` explicitly (factors from `units.py`; the build check against autograd and
  the tests cover it)
- Third-party imports stay out of the entry points that run on a core install: `import md_simulations`
  (a docstring plus `__version__`) and `md_simulations.config`, `workspace`, `preflight`, `cli` import
  none of `openmm`, `tqdm`, `mdtraj`, `torch`, `ase`. Below that the packages import
  eagerly and may need their extra: `md_simulations.torch_potentials` imports torch,
  the `md_simulations.core` submodules import openmm (except the numpy-only `core.forces`,
  `core.remd.exchange`, `core.logging`, which `prep/migrate_forces.py` and
  `cgschnet/dataset.py` rely on, and `core.torch_integrators`, which imports torch and never openmm), and only `md_simulations.engines` raises
  `ModuleNotFoundError` naming the `simulate` extra (`EXTRA_HINT`). Import them inside the function
  that needs them, never at module scope in `config`, `workspace`, `preflight` or `cli`.
  `core/__init__` is a docstring and `torch_potentials/__init__` an eager re-export; import from the defining submodule (`md_simulations.core.integrators`).
  `md_simulations/_extras.py` (stdlib only) is the one home for the install hints:
  `extra_hint`, `TORCH_POTENTIALS_HINT`, `CGSCHNET_HINT`, `SIMULATE_MODULES` and
  `reraise_missing_extra`. `tests/test_packaging.py` pins the invariant.
  `torch_potentials/native/`, `hydrogens.py`, `mapped.py`, `cgschnet/native.py`, `cgschnet/potential.py` and
  `cgschnet/fast_forces.py` import torch only,
  never openmm: they read OpenMM forces by duck typing, and only `build.py` and the engines, which it
  imports inside functions, touch openmm.
- **Extras**: `[project.dependencies]` is `numpy`, `pydantic`, `pyyaml` and nothing else. `simulate`
  (openmm, mdtraj, tqdm) is the MD half; `torch-potentials` (torch, ase, mdtraj) has no
  openmm; `openmm-potentials` is both; `prep`, `analysis`, `viz` and `mcp` carry what
  their modules import. A new third-party import goes into the extra of the module that makes it,
  never back into `dependencies`. Tests need `simulate`: `uv sync --extra simulate`. Compiling a
  config into a `SystemSpec` (`build_spec`, the native route of `build_potential`) builds a `System`,
  so it needs `openmm-potentials` (AWSEM adds `awsem`); evaluating a spec needs `torch-potentials`.

### Native potentials

`src/md_simulations/torch_potentials/native/` compiles an OpenMM `System` into torch terms and
evaluates a heterogeneous batch of systems in one pass: `(B,)` energies, CPU or GPU, twice
differentiable (eagerly), equal to OpenMM force by force. Coverage is strict: a force without a kernel or a
periodic system raises `UnsupportedForceError` naming the class; nothing is dropped silently.

- **Layout**: `spec.py` (`TermSpec`, `SystemSpec`, `system_spec`, `UnsupportedForceError`), `batch.py`
  (`Batch`, `CollatedSystem`, `collate`, `flatten`, `unflatten`), `pairs.py` (`pair_list`, cutoff
  filtering in blocks, cached per collated group), `registry.py`, `energy.py` (`energy(pos, collated)`
  and `energy_terms`, the per-force split keyed by `str(TermLabel)`), `geometry.py` (`norm`, `angle`,
  `dihedral`, and `take`, through which every gather by a long index goes: `index_select`, never
  `x[idx]`, whose backward sorts on CUDA), `virtual_sites.py`,
  `potential.py` (`NativePotential`, a `PotentialLike`), `expressions/` (own Lepton parser and
  compiler, no sympy, `Discrete*` tables) and `kernels/`.
- **Kernel contract**: one module per force family in `native/kernels/`, found by
  `registry.kernel_for(class_name)` scanning the package (no central list, so parallel kernels share
  no edited file; two modules claiming one class raise; `register_kernel(name, module)` adds one from
  elsewhere, as `cgschnet/native.py` does for `"cgschnet"`). A kernel defines `FORCE_CLASSES` (OpenMM
  class names), `from_force(force, system) -> list[TermSpec]` and `energy(pos, term, batch) -> (B,)`,
  and never offsets indices itself. A `TermSpec` carries `key` (kernel plus a hash of every per-force
  constant, so forces differing in an expression, table or cutoff evaluate in separate groups of one
  pass), `indices`, `params`, `particle`, `pairs`, `meta`, float64 or long on the CPU, and `label`
  (`TermLabel`, the OpenMM force it came from; never part of `key`). The expression compiler's
  `select` is sync-free (both branches, `torch.where`): no `bool()`, `.item()` or `argmax` per call.
- **Collation**: positions are flat `(ΣN, 3)` plus `ptr`; a group's `particle` tensors span the whole
  batch, zero for samples without it, so a kernel restricts any per-particle or all-pairs sum to
  `term.samples` (`pair_list(batch, exclude=..., samples=term.samples)`) and returns `(B,)` by
  `index_add`. Bulky per-force tables go in `meta` (hashed, held once), not `params`.
- **Parity** is against live OpenMM on the Reference platform in float64 (`tests/torch_potentials/native/
  parity.py`: `assert_parity`, `assert_batch_invariance`, `assert_double_backward`); a kernel ticket's
  Done includes "`pytest -rs` lists no skip naming its class". A feature a kernel does not compile
  raises `UnsupportedForceError`; it is never ignored.
- **Spec sources**: `build_spec(config, topology, positions=None, data_root=None, *, constraints=None)`
  (in `build.py`) calls `OpenMMEngine.scoring_system(topology, positions)`, which builds the
  non-periodic `System` of the caller's all-atom topology (no added atoms, no box, constraints as
  the config says, `constraints="none"` to keep every bond a spring; an engine without it raises
  `NotImplementedError`) and never defaults a data root. `build_potential(backend="auto")` returns
  `NativePotential` for an AMBER implicit-solvent config and the ASE `Potential` otherwise;
  `"native"` and `"ase"` force a route. `precision="mixed"` (pair kernels in float32 at
  `CollatedTerm.dtype`) and `compile=True` (`torch.compile`, first derivatives only) are native-only and
  raise `ValueError` on the ASE and CGSchNet routes; both default off. `hydrogens="virtual"` wraps either in `MappedPotential`
  (`mapped.py`) over the heavy atoms, with `HydrogenPlacement` (`hydrogens.py`) placing the hydrogens.
  CGSchNet specs come from `cgschnet/native.py`; AWSEM maps all-atom positions to its beads in
  `engines/awsem.py`, which also holds the openawsem 1.1.1 compatibility shims
  (`_patch_openawsem_imports`, `_working_directory` for the beta tables): fix openawsem there,
  never in `uv.lock` or the installed package.
- The ASE path stays as the reference and the fallback; `docs/potentials.md` has the details.

## Project shape

- `src/md_simulations/core/` — engine-agnostic building blocks (logging, integrators,
  reporters, run loop). Engines depend on core, never the reverse. `core/torch_integrators.py` holds
  `LangevinBAOAB`, BAOAB Langevin dynamics on a batch of replicas of any `PotentialLike` (torch only, not
  re-exported, nm/ps/amu/kJ/mol, no constraints), beside the openmm-only `core/integrators.py`. `core/system.py` holds
  `BuiltSystem` (re-exported by `engines.base`), whose `simulation(temperature, *, friction,
  timestep, integrator, seed, platform)` is the one place an OpenMM `Simulation` is made from a
  built system (the umbrella script wraps its solvated system in a `BuiltSystem` too);
  `OpenMMEngine.build()` is `build_system()` plus `config.frozen_atoms`, and `simulate` and
  replica exchange (`ReplicaExchange(built=...)`) start from it.
  `core/remd/` is replica exchange: a docstring-only `__init__`, `exchange.py` (numpy-only maths), `io.py`
  (`FrameWriter`, DCD/CSV truncation, checkpoint read and write) and `driver.py` (`ReplicaExchange`, the ladder helpers
  and `run_tracked`, the REMD lifecycle: checkpoint checks, ladder, tracked runs, resume, recorded outputs).
- `src/md_simulations/tracking.py` — stdlib only, importable on a core install. `Tracker` and
  `TrackedRun` are the interface, `CsvTracker` the built-in default (`<output_dir>/tracking/<run>/`
  with `metrics.csv` as `step,key,value` and `run.json`), and `load_tracker(name)` returns it for
  `"csv"` and otherwise the `md_simulations.trackers` entry point of that name. md-simulations
  neither depends on nor imports beamtime: the lab repo registers its `BeamtimeTracker` under that
  entry point, and `md-sim run --tracker` or `tracker:` in `md-workspace.yaml` selects it.
  `select_tracker(name)` makes that choice (flag, else workspace, else `csv`; it imports `workspace`
  inside the function) and raises `TrackerError` for every failure, a plugin's `ImportError` included.
  `open_runs(tracker, config, root, names=None, resume=None)` opens a simulation's one run or its
  replica group; the group string and `run_config` live only there, so no engine or CLI builds either.
- `src/md_simulations/run_layout.py` — stdlib only. `RunLayout(output_dir, suffix="")` is the one place
  that names a run directory's files (`trajectory`, `energies`, `forces`, `initial`, `final`, `summary`,
  `facts`, `exchanges`, `checkpoint_dir`), `replica(k, names)` its replica folders and `outputs()` the list a
  tracked run references; `write_facts`/`read_facts` handle `run_facts.json` (`engine`, `temperature`,
  `n_constraints`, `n_particles`), which every engine writes beside its summary and prep reads before
  falling back to the summary text. No other module in `src/` spells out one of those file names; a writer or reader
  takes the path from the layout.
- Every engine takes a `tracker=` (default `CsvTracker()`), opens its run(s) through it and hands
  them to `simulate()`. Hierarchy: system group → simulation run, or replica-set group → `rNN`
  runs. REMD checkpoints keep the run ids under `run_ids`, and resume hands them to
  `tracker.resume_group`; a tracker that does not know an id starts a new run. The OpenMM reporter
  is `TrackerReporter` in `core/reporters.py`.
- `src/md_simulations/engines/` — one module per force field / engine, each an `Engine`
  subclass building `(topology, system, positions)`. `constraints.py` holds
  `constrained_bond_parameters`, which `sampling` and `torch_potentials` both import.
- `src/md_simulations/config/` — typed pydantic config models loaded from YAML. Each config class
  has a `summary_sections()` that `core/summary.py` renders into `simulation_summary.txt`, so
  the summary reads fields by name and a new config field is added to its class's sections.
- `src/md_simulations/workspace.py` — `md-workspace.yaml` (`Workspace`) and its site profile
  `sites/<site>.yaml` (`Site`): where configs, data and the run store live and which cluster this is.
  Nothing else in `src/` may name a partition, a venv path or a data directory. Exported from
  `md_simulations.workspace`, not from `config`.
- `src/md_simulations/cli/` — the `md-sim` noun/verb dispatcher. `main.py` parses `run` and `check-job`
  itself and routes the `config` group to `config_cmds.py` (`schema|validate|describe|ls|new`, a
  `verb -> (summary, handler)` table, core-only, no alias); `config describe` and `check-job` list input paths from
  `input_paths()`, so a new path-valued config field is marked `Field(..., json_schema_extra={"input": "file" | "dir"})`; `prep`, `analysis` and `sampling` pass everything after the verb to
  the standalone script via `_dispatch.py`, whose one `VERBS` table maps each verb to
  `(group, "module:function", summary)` (the target is a *string*, so a verb's module is imported
  only when chosen and help and listings load no torch/openmm) and sets `sys.argv[0]` to
  `md-sim-<verb>` so usage lines match the alias. `_output.py` is the shared
  `--json` envelope (`{"ok": true, ...}` / `{"ok": false, "error": {"type", "message"}}`; exit
  0 ok, 1 failure, 2 usage). The 15 `md-sim-*` entry points in `pyproject.toml` stay as aliases of
  the same mains, and `tests/cli/test_dispatch.py` pins them against the dispatch table. A new script gets
  an alias and a `VERBS` row.
- `src/md_simulations/preflight.py` — `md-sim check-job`: `parse_script` reads `#SBATCH` and
  `md-sim run` out of a shell script, `check_job` checks them against the workspace, site and configs.
  Core-only imports. An undeterminable fact is `skipped`, never a pass.
- `src/md_simulations/mcp_server.py` — `md-sim mcp`: six read-and-author tools (`list_configs`,
  `describe_config`, `validate_config`, `config_schema`, `new_config`, `check_job`) that run the
  matching `md-sim ... --json` command in-process (`run_cli`, stdout captured under `_INVOKE_LOCK`,
  since the SDK runs a sync tool in a worker thread) and return its envelope
  plus `"workspace"`, so the CLI stays the one surface. Core-only imports; the `mcp` SDK (the `mcp`
  extra) is imported inside `build_server`, and its absence is `McpUnavailable` (exit 1). A new tool
  is a `make_tools` entry plus a `TOOL_DESCRIPTIONS` line; never one that runs or submits a job.
  `new_config` refuses any output outside `config_dir`. The lab repo installs its own git-ignored
  `.mcp.json` that starts this server beside the Beamtime one.
- `src/md_simulations/torch_potentials/` — differentiable torch potentials built from
  a config (`torch-potentials` extra). `bridge`/`potential`/`batch` need torch;
  `build`/`interop`/`calculators` do not, but the package `__init__` imports its names
  eagerly, so importing any submodule needs torch. `native/` (see Native potentials above) is the
  default route for AMBER; a new force class gets a kernel module and a new OpenMM-built engine a
  `scoring_system`, while the ASE calculators under `calculators/` remain the reference and fallback
  — never a change to `Potential` or `bridge`. `protocol.py` holds `PotentialLike`, the contract
  every potential satisfies. An engine whose native representation
  is *already* a differentiable, batched torch module: `cgschnet` therefore ships a
  `CGSchNetPotential` in `cgschnet/potential.py`, dispatched from `build_potential` (and, as a
  kernel, `cgschnet/native.py`), and touches neither `Potential` nor `bridge`. It imports torch only — mlcg arrives via
  `torch.load` at build time, so the module stays importable without the extra. Reading a
  checkpoint (model, configurations, bead topology) is `CGSchNetCheckpoint.load` in the same
  module; the engine and `CGSchNetPotential.from_config` call no `torch.load` themselves, and
  each passes its own `model_device` (the engine the run device, the potential the CPU). `__call__` always
  runs mlcg eagerly and stays twice differentiable: the old `force_mode` cuda-graph and compile paths and the
  `dim_size` scatter patch were removed once mlcg 0.3.0 made them redundant, and `prune_empty_terms` stays
  because mlcg's `QuarticBonds` still scatters without `dim_size`. `forces(x)` is the MD route, first
  derivatives only: on CUDA in float32 it takes `FastForces` (`cgschnet/fast_forces.py`: mlcg's fused
  kernels, condensed priors and one CUDA graph per frame count, in the model's own bead order and Angstrom
  units, checked once against autograd), elsewhere autograd. The `fast_forces: bool | None` switch on
  `CGSchNetPotential`, `from_config` and `build_potential` is `None` for automatic (a failed build warns once
  and falls back; at most 4 frame counts), `True` strict (raises on CPU or float64 and on a failed build),
  `False` off. mlcg is imported only inside functions, never at module level
  (`test_module_does_not_import_mlcg`). `forces` is optional on a potential and not part of `PotentialLike`:
  `LangevinBAOAB` uses it where a potential has a callable one, calls it under `torch.enable_grad()` only,
  and takes autograd on `pot(x)` otherwise. The engine's own option is `CGSchNetConfig.cuda_graph: bool | None`,
  independent of the switch: `None` (default) is automatic, mlcg's `optimize={"flash": True,
  "compile": False, "cuda_graph": True}` where it can run (CUDA, float32) and the plain model with one log
  line elsewhere; `True` requires it (the config refuses float64 or a non-`cuda` device, the engine raises
  without CUDA); `False` keeps the plain model. The engine's `CUDA graph:` summary line states what ran.
- `src/md_simulations/cgschnet/` — everything CGSchNet, one subpackage whose `__init__` is a docstring
  (importing it imports no torch): `engine.py` (`CGSchNetEngine`), `potential.py` (`CGSchNetPotential`),
  `masses.py` (`MassConvention`, stdlib only: the stored masses' unit, amu or the model's energy unit
  times ps^2/A^2, from the config's `masses_unit` or else their magnitude, and the mlcg time unit it
  fixes; the engine and `examples/torch_potentials/cgschnet_chain.py` both go through it), `map.py`, `embeddings.py`, `reexport.py`, `finetune.py`, `dataset.py` (with `write_h5`, `cg_embeddings`
  and `prior_forces_from_config` in `dataset_io.py`; both start from `CGSchNetCheckpoint`, and the arrays
  and the `.h5` `energy_unit` attribute are in the model's energy unit, kcal/mol without a config) and
  `priors.py` (the fitting), which imports
  `topology.py` (CG molecules, beads, neighbour lists) and `priors_merge.py` (merging and coverage of fitted
  priors); the `cgschnet-priors` mains live in `priors_cli.py`. `torch_potentials` re-exports
  `CGSchNetPotential` eagerly (`potential.py` takes its factors from `units`, so there is no cycle);
  `fast_forces.py` (`FastForces`) is its MD fast path.
  `examples/torch_potentials/` holds the measurements the user runs on the A30 (`benchmark_cgschnet_forces.py`,
  `benchmark_cgschnet_engine.py`, `compare_cgschnet_sampling.py`, with `cgschnet_chain.py` shared); the
  commands are in `docs/potentials.md`.
  `src/md_simulations/prep/` holds the other dataset builders.
  `analysis/basins*.py` and `sampling/*h_bond*.py` are split by concern, each keeping its CLI `main()` where
  its entry point already pointed.
- This repo is the package only: `src/`, `tests/`, `examples/`, `docs/`. The per-system configs,
  the orchestration slurm scripts, the Beamtime tracker and store, `md-workspace.yaml` and `sites/<site>.yaml`
  live in the sibling `simulations` repo (`../simulations`), which installs this package and keeps the
  simulation data in its own gitignored `data/` directory (the shared root `/remote/gpu04/hummerich/data`
  holds only derived datasets). Nothing here may default a data root
  (precedence is `--data-root` > `MD_DATA_ROOT` > workspace > config) or name a partition, a venv
  or a data directory. Never commit trajectories.
- **CLI contract** (`docs/agents.md`): `md-sim` is one discoverable noun/verb command, every
  command takes `--json` and answers with the `_output.py` envelope, and an agent authors against
  `md-sim config schema`, verifies with `config validate` and `check-job`, never writes into the
  data root and never submits a job. A new command keeps that contract and is added to the dispatch
  table, so `md-sim --help` and `md-sim --json` list it.
