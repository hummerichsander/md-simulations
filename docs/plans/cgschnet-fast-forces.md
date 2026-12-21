# Batched Langevin integrator and fast CGSchNet forces

Base commit `01b814b`, branch `main`. Proposed 2026-12-19, based on GitHub issues #4 and #5, split-flows
`importance-sampling` at `eee71d5` (`LangevinBAOAB`, its test and `scripts/run_resex.py`), and the mlcg source at
the pinned commit `31fc4e0`. Breaking changes are allowed; they are listed in [Breaking changes](#breaking-changes).

Run a ticket with `/run-ticket docs/plans/cgschnet-fast-forces.md <ID>` in a fresh session; review tickets marked
`+ review` with `/review-ticket docs/plans/cgschnet-fast-forces.md <ID>` on a stronger model. `ticket.py status` shows
what's done and what's next.

## Goal

- **Done means:**
  - `LangevinBAOAB` is importable from `md_simulations.core.torch_integrators` without openmm, behaves as the
    split-flows class does, and uses a potential's own `forces` where it has one.
  - `CGSchNetPotential.forces` takes mlcg's fused kernels and a CUDA graph automatically on CUDA in float32, and the
    current path everywhere else. `__call__` is unchanged and stays twice differentiable.
  - The `cgschnet` MD engine takes the same optimisation through `cuda_graph`, automatic by default (reversed from off on 2026-12-21, Decision 7).
- **Confirmed by:**
  - The same seed gives the split-flows trajectory on the autograd route (bit-identical in float32).
  - Fast and current forces agree within `1e-3 * max|F|`, also with a bead permutation and at several batch sizes.
  - The user's A30 runs of the benchmark and sampling scripts: step time, and the same sampled distributions.
  - `import md_simulations` and the core layer still load without torch (`tests/test_packaging.py`).
- **Out of scope:** any change in split-flows; the exchange move; fused kernels inside `__call__`; `torch.compile`
  for the potential; optimising `forces` of the other potentials; making the engine option the default (done later, on 2026-12-21, see Decision 7).

## Findings

Evidence: **reproduced** (run), **real data** (measured on the user's system, issue #5), **code** (read, not run).

| # | Finding | Root cause | Evidence | Ticket |
|---|---|---|---|---|
| 1 | A Langevin step takes 12.9 ms at 20 beads and 8 replicas; 0.32 ms with condensed priors, fused kernels and a CUDA graph | `CGSchNetPotential._energy` runs 2,000-3,300 small kernels, 80-86 % of the time in per-residue priors | real data | G3 G4 |
| 2 | The integrator can't benefit from a faster force path | `LangevinBAOAB.forces` differentiates `potential(x)` itself | code | L3 |
| 3 | `forces()` of every potential here raises under `torch.no_grad()`, while the split-flows integrator works there | `forces` calls autograd without enabling gradients; the integrator wraps its own call in `enable_grad` | reproduced | L3 |
| 4 | Replacing split-flows' gas constant (`0.008314462618`) by `units.R_KJMOL` changes nothing in float32 and at most 1.4e-12 nm in float64 (400 steps) | the two differ by 2e-11 relative | reproduced | L3 |
| 5 | Condensing can lose an energy term: `GeneralBonds` and `HarmonicBonds` are both named `bonds`, the angle classes both `angles`, and the condensed term is stored under that name | `condense_prior_for_simulation` assigns `models[StaticCLS.name]` and the neighbour list without checking | code | G3 |
| 6 | Condensing changes the model it is given, and builds its buffers on the CPU in the default dtype | `prior.model = desparsify_prior_module(...)` works in place; `torch.zeros(...)` takes no device or dtype | code | G3 |
| 7 | A failed CUDA graph capture isn't an error: mlcg warns and returns the plain fused model, which needs gradients enabled | `capture_cuda_graph` returns `None` on any exception | code | G3 |
| 8 | Neighbour overflow (NaN energies) can't occur here | for non-periodic systems of fixed composition `RadiusCSR` reserves all pairs; above 2^25 pairs it re-checks on every call and the graph is dropped | code | none |
| 9 | This repo has no other batched torch integrator (issue #4's open question) | `core/` is OpenMM and numpy only; the `cgschnet` engine drives mlcg's own | code | L3 |

## Brief

- **Integrator** (L3): `src/md_simulations/core/torch_integrators.py`, class `LangevinBAOAB`, beside the openmm-only
  `core/integrators.py`. Not re-exported. nm, ps, amu, kJ/mol; state `(B, N, 3)`, masses `(N,)`; no constraints.
- **Fast path** (G3): `src/md_simulations/cgschnet/fast_forces.py`. `FastForces` is bound to one frame count and works
  in the model's own bead order and units (Å in, model energy/Å out). It owns copies of everything it changes.
- **Switch** (G4): `fast_forces: bool | None = None` on `CGSchNetPotential`, `from_config` and `build_potential`.
  `None` is automatic, `True` requires the fast path, `False` disables it. The potential applies the permutation, the
  units and the chunking around `FastForces`.
- **Engine** (M2): `CGSchNetConfig.cuda_graph: bool | None = None` (first `bool = False`, see Decision 7), turned into mlcg's `LangevinSimulation(optimize=...)`. Independent of the switch above.
- **Measurement** (T8 T9 T10): scripts under `examples/torch_potentials/`; the user runs them on the A30.
- **Invariant:** `core/torch_integrators.py` imports torch and never openmm. mlcg is imported only inside functions. `cgschnet/potential.py` and `cgschnet/fast_forces.py` import
  torch only at module level (`test_module_does_not_import_mlcg`).

Done, for every ticket: its Done line holds; its Check passes; docs say what the code does; its heading is marked done
in the ticket's own commit.

## How to execute

1. **Checks:** `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; the ticket's test files while working; the
   full `.venv/bin/pytest -q` before committing. Call the venv binaries, never `uv run`.
2. **Where:** `import mlcg` fails on macOS, so tests that need it skip there. G3 and G4 need a Linux host with the
   `cgschnet-potentials` and `cu130` extras, a CUDA GPU and `MD_DATA_ROOT` set (gpu04). A skipped CUDA test doesn't
   count as passed: without such a host, stop and say so. The other tickets can run on macOS.
3. **Rules:** CLAUDE.md applies: constants only in `units.py`, no module over 700 lines, docstrings per
   `../claude-instructions/python-style.md`. Don't touch `uv.lock` or `[tool.uv.sources]`. The data root is
   read-only. Nothing in this repo names a partition, a venv or a data directory.
4. **Test dtype:** `tests/torch_potentials/conftest.py` sets the default dtype to float64. State dtypes explicitly.
   Don't pass `tests/test_config.py` and files from `tests/torch_potentials/` to one pytest call: their `conftest.py`
   modules clash at collection. The full suite is fine (1106 passed, 21 skipped on macOS in 2 min at the base commit).
5. **Spec:** `docs/potentials.md`, `docs/engines.md`. A ticket that adds a public name documents it in its own commit;
   Z4 updates CLAUDE.md.
6. **Ticket budget:** 140k tokens per session; split a ticket that would exceed it.
7. **Recording:** one commit per ticket, subject `<ID>: ...`, which also appends ` — **done**` to its heading. Review
   fixes are committed as `Review fixes for <ID>`, a clean review as `Review of <ID>: no defects`.

## Order

```
L3 ──────────┐
G3 ─ G4 ─────┼─ T8 ─ T10 ─┐
M2 ─ T9 ─────┴────────────┼─ Z4 ─ (the user's A30 runs) ─ Z5
```

L3, G3 and M2 are independent of each other. T10 reuses a helper from T8.

The run order is L3 G3 G4 M2 T8 T9 T10 Z4 Z5.

## Decisions taken; say if you want otherwise

1. **The integrator lives in `core/torch_integrators.py`** (your decision): `core/` already holds the package's
   integrators, and its `__init__` is a docstring, so the module needs torch only. Rejected: `core/integrators.py`,
   which imports openmm at the top, so either half would need the other's extra; `torch_potentials/`, as an integrator
   is not a potential; `cgschnet/`, as the class depends on nothing in it.
2. **The fast path is automatic from the start** (your decision): on for CUDA with float32. Rejected: opt-in, as
   issue #5 proposed; nothing in this package calls `CGSchNetPotential.forces`, so no recorded run changes.
3. **`True` is strict, automatic is lenient** (proposed). `True` raises where the fast path can't run or its build
   fails. Automatic logs one warning that names the cause and uses the current path from then on, so `forces` never
   breaks for a model it handles today.
4. **Every build is checked once against the current path** (proposed): forces at the build's own positions must agree
   within `1e-3 * max|F|` (the regression test's `FORCE_RTOL`), otherwise the build fails. This catches finding 5 for
   one extra force call. Rejected: detecting name clashes only, which misses other ways to lose a term.
5. **Automatic mode builds at most 4 frame counts** (proposed), as each costs seconds and GPU memory. Further counts
   use the current path, logged once. `True` has no limit. Rejected: evicting old graphs, which rebuilds without end
   when counts cycle.
6. **No `torch.compile` in the potential** (proposed): 4-13 % more speed for 8-25 s more startup, and it hit the
   recompile limit in issue #5.
7. **The engine gets a field, `cuda_graph`, on `CGSchNetConfig`** (your decision). It was `bool = False`, off by
   default because recorded runs go through the engine. **Reversed on 2026-12-21:** the user turned it on by default,
   after the RTX 4060 engine benchmark (25.6 against 1.59 ms per step, initial forces 3.9e-6 relative apart) and the
   A30 force benchmark recorded in Z5. It is now `bool | None = None`, mirroring `fast_forces`: unset is automatic
   (on where it can run, CUDA with float32; elsewhere the plain model and one log line), `true` requires it and
   raises where it cannot run, `false` keeps the plain model. A config that never set the field now takes the graph
   on CUDA in float32, so such recorded runs are not reproduced bit for bit; `false` reproduces them. This replaces the `optimize` field of Decision 11 in
   `docs/plans/cleanup-lean-scientific-code.md`. Rejected: mlcg's `"auto"`, which picks `torch.compile` by a timing at
   startup, so the config wouldn't say what ran. Decision 11's second-derivative gate doesn't apply: MD needs first
   derivatives only.
8. **The conversion factor of the fast path is explicit** (proposed): forces are multiplied by
   `NM_TO_ANG * energy_to_kjmol`, because a replayed graph has no autograd to derive it. It is the one exception to
   CLAUDE.md's derived-conversion rule, and the check in decision 4 and the tests cover it.
9. **The gas constant is `units.R_KJMOL`** (proposed), per CLAUDE.md. See finding 4.
10. **The divergence check is a replica permutation test** (your decision, after the T10 review): whole replicas
    are shuffled among the three arms, and an observable passes if its p-value exceeds 0.01 (1000 seeded shuffles).
    Rejected: the planned "at most twice the current-against-current divergence", which a correct fast path failed
    in 5-30 % of synthetic full-size runs (32 replicas, 800 frames) per slowly mixing observable, as one noisy
    divergence set the limit; the permutation test failed about 1 % in the same runs.

## L. Integrator

### L3. `LangevinBAOAB` in `core/torch_integrators.py` (sonnet + review) — reproduced — **done**

- **Touches:** new `src/md_simulations/core/torch_integrators.py`, `docs/potentials.md` (new section before "The
  CGSchNet potential", l. 284), `tests/test_packaging.py` (beside
  `test_core_numpy_submodules_import_without_openmm`); new `tests/test_torch_integrators.py`, new
  `tests/langevin_reference.py`.
- **Read:** the source class: `gh api "repos/hummerichsander/split-flows/contents/split_flows/utils/sampling.py?ref=eee71d5b43d4e3aad3c0c407bbe027937b152673" -H "Accept: application/vnd.github.raw"`;
  its test is `split_flows/tests/test_utils/test_sampling.py` at the same ref.
- **Check:** `.venv/bin/pytest -q tests/test_torch_integrators.py tests/test_packaging.py`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** `from md_simulations.core.torch_integrators import LangevinBAOAB` works with openmm blocked; with one seed it
  equals the reference copy (`torch.equal` in float32, `atol=1e-10` in float64); the packaging tests pass.
- **Risks:** stepping under `no_grad` with a potential that has `forces` → `test_steps_under_no_grad`; a stale force
  after `set_positions` → `test_set_positions_discards_the_cached_force`; forces that carry a graph, so memory grows
  with the chain → `test_state_is_detached`; a changed order of random draws →
  `test_reproduces_the_split_flows_chain`; an openmm import creeping in →
  `test_torch_integrators_import_without_openmm`.
- **Stop if:** the source at that ref isn't reachable.

1. Copy the class with its public surface unchanged:
   `LangevinBAOAB(potential, masses, *, temperature, timestep, friction)`, `positions`, `velocities`,
   `set_positions(x, randomize_velocities=True)`, `randomize_velocities()`, `forces(x)`, `step(num_steps=1)`. Keep the
   order of arithmetic and of `torch.randn_like` calls. Use `units.R_KJMOL`. Don't copy the module's other functions. Import
   `PotentialLike` under `TYPE_CHECKING` only: importing `torch_potentials` loads ase and mdtraj.
2. `forces(x)`: inside `torch.enable_grad()`, return `potential.forces(x).detach()` if
   `callable(getattr(potential, "forces", None))`, otherwise the existing autograd code. `PotentialLike` doesn't
   change: `forces` stays optional, and the ASE `Potential` has none.
3. The class docstring says that constraints are not enforced: an AMBER potential must be built with
   `constraints="none"` and stepped with a timestep that resolves the X-H bonds, as the config default
   (`constraints: hbonds`) leaves their springs out. `docs/potentials.md` says the same.
4. `langevin_reference.py`: the original class verbatim apart from its `PotentialLike` import and annotation, with its
   constant and a header naming the commit. It is the test's reference only.
5. Tests: the import test in `tests/test_packaging.py`, the other four above in `tests/test_torch_integrators.py`,
   which skips without torch. Also there: `test_samples_a_harmonic_well` (k = 500, 300 K, 12 amu, friction 10,
   dt 0.001, 256 replicas, 800 steps: width within 10 % of `sqrt(kT/k)`; six seeds gave 0.966-1.013 in each dtype); `test_force_routes_agree`
   (a potential with `forces`, which must be called, and one without); `test_state_is_required`.

## G. Fast CGSchNet forces

### G3. `FastForces`: condensed priors, fused kernels, CUDA graph (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/cgschnet/fast_forces.py`; new
  `tests/torch_potentials/test_cgschnet_fast_forces.py`.
- **Read:** `src/md_simulations/cgschnet/potential.py` (`_energy` 476, `_static_batch` 499, `_prepare_template` 548);
  in the installed mlcg, `simulation/specialize_prior.py` and `nn/flash_models/inference.py`;
  `tests/torch_potentials/test_cgschnet_regression.py` (fixtures 50-112).
- **Check:** `.venv/bin/pytest -q -rs tests/torch_potentials/test_cgschnet_fast_forces.py tests/torch_potentials/test_cgschnet_mlcg.py`
  on the CUDA host; `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** on CUDA, for trp-cage at 1, 3 and 8 frames, forces agree with the current path within `1e-3 * max|F|`
  after conversion, and `graphed` is true; `-rs` lists no skip from the new file.
- **Risks:** two terms condensed under one name → `test_self_check_rejects_a_dropped_term`; the caller's modules are
  changed by condensing → `test_build_leaves_the_potential_unchanged`; buffers left in float64 under the float64
  default → `test_buffers_follow_the_dtype`; a returned tensor that the next replay overwrites →
  `test_results_survive_the_next_call`; excluded pairs offset for frame 0 only → `test_frames_are_independent`.
- **Stop if:** no capture succeeds on trp-cage, or forces disagree for a reason other than finding 5.

1. `unsupported_reason(device: torch.device, dtype: torch.dtype) -> str | None`: names what rules the fast path out
   (not CUDA, not float32), else `None`.
2. `FastForces(models, template, positions, *, device, dtype)`. `positions` is `(F, N, 3)` in Å and model bead order.
   It fixes `n_frames` and serves as the representative input. Build inside
   `torch.inference_mode(False), torch.enable_grad()`, with mlcg and torch-geometric imported there:
   1. Deep-copy the prior terms to the CPU, wrap each as `GradientsOut`, and put them in a `SumOut`. Leave SchNet out
      here: condensing deep-copies its input once per prior type, and SchNet has nothing to condense.
   2. Make `F` separate deep copies of the template on the CPU, each with its frame's positions, and call
      `condense_all_priors_for_simulation(priors, frames)`. One object repeated `F` times raises `KeyError`.
   3. Add `GradientsOut` of a deep copy of SchNet, if there is one, then move the `SumOut` to `device` and `dtype` in
      eval mode with frozen parameters.
   4. Collate as mlcg's `_Simulation.collate` does (`increment=True, add_batch=True`), move to `device`, and cast
      `pos` to `dtype`.
   5. Call `optimize_for_inference(model, data, optimize={"flash": True, "compile": False, "cuda_graph": True})`.
3. `__call__(positions) -> Tensor`: set `data.pos` to a detached flat copy and `data.out = {}`, run the model under
   `torch.enable_grad()` (the ungraphed fallback needs it), and return `data.out["forces"]` detached, as `(F, N, 3)`.
   Raise `ValueError` for another shape.
4. `graphed: bool`: whether a CUDA graph was captured. Log at INFO the frame count, the build seconds and `graphed`.
5. `check(reference: Tensor) -> None`: raise `RuntimeError` with the deviation if
   `max|fast - reference| > 1e-3 * max|reference|` at the build positions, or if any force isn't finite.
6. Tests use the trp-cage potential from the regression fixtures, and skip without mlcg, CUDA or the data root.
   `test_unsupported_reason` is hermetic: put it before the `importorskip` or in `test_cgschnet_potential.py`.

### G4. `fast_forces` on `CGSchNetPotential` and `build_potential` (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/cgschnet/potential.py` (module docstring 1-25, `__init__` 270-320, `from_config`
  323-382, `to` 404-419, `forces` 468-474), `src/md_simulations/torch_potentials/build.py` (`build_potential` 236-342,
  `_require_native` 345, `_build_cgschnet_potential` 461-506), `docs/potentials.md` § The CGSchNet potential (l. 284);
  `tests/torch_potentials/test_cgschnet_potential.py`, `tests/torch_potentials/test_cgschnet_fast_forces.py`,
  `tests/torch_potentials/test_build.py`.
- **Read:** `src/md_simulations/cgschnet/fast_forces.py`; `tests/torch_potentials/cgschnet_fakes.py`.
- **Check:** `.venv/bin/pytest -q -rs tests/torch_potentials/test_cgschnet_potential.py tests/torch_potentials/test_cgschnet_fast_forces.py tests/torch_potentials/test_cgschnet_regression.py tests/torch_potentials/test_build.py tests/test_packaging.py`
  on the CUDA host; `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** on CUDA with float32, `pot.forces(x)` takes the fast path unasked and agrees with `fast_forces=False`
  within `1e-3 * max|F|`, for model-order and reordered trp-cage topologies and for 1, 3 and 8 frames; on the CPU
  `forces` is unchanged; `__call__` and its tests are untouched.
- **Risks:** the permutation applied in the wrong direction → `test_fast_forces_undo_the_permutation`; a graph kept
  after `to()` → `test_to_drops_the_fast_path`; a short last chunk sent to the wrong graph →
  `test_fast_forces_chunk_by_frame_count`; a failed build breaking automatic mode →
  `test_automatic_falls_back_once`; `True` on the CPU silently slow → `test_required_fast_forces_raise_on_cpu`.
- **Stop if:** `potential.py` would pass 700 lines (it has 590); move code into `fast_forces.py` first.

1. `CGSchNetPotential(..., fast_forces: bool | None = None)`, and the same keyword on `from_config`. `True` raises
   `ValueError` with `unsupported_reason(...)` at construction, and in `to(...)` before anything is moved.
2. Factor the shape checks of `__call__` (455-463) into a helper that both paths use.
3. `forces(positions)`: without the fast path, exactly today's code. With it:
   1. Convert to `(F, N, 3)`, `device`, `dtype`, model bead order and Å. Split by `max_batch_frames`.
   2. For each chunk use the `FastForces` cached for its frame count, or build one. Call `check` on a new build with
      forces from the current path at the same positions.
   3. Multiply by `NM_TO_ANG * energy_to_kjmol` and reorder with the inverse permutation (`argsort` of `_perm_index`),
      so that `forces[:, perm]` is the model's order. Return in the caller's dtype, device and shape.
4. Automatic mode follows decisions 3 and 5: a build that raises any `Exception`, `check` included, is logged once as
   a warning and turns the fast path off until `to(...)`. A fifth frame count uses the current path, logged once.
5. `to(...)` drops the cached `FastForces` and the "off" state together with `_batch_cache`.
6. `build_potential(..., fast_forces: bool | None = None)` passes it on for `cgschnet`. On every other route a value
   other than `None` raises `ValueError` naming the option, as `compile=True` does through `_require_native`.
7. Hermetic tests run on the CPU: monkeypatch `unsupported_reason` to return `None` and `FastForces` with a fake that
   differentiates the fake terms and records its frame counts.
8. Docs: what is automatic, the startup cost per frame count, the limit of 4, setting `max_batch_frames` to at least
   the replica count, and that `forces` returns detached forces while `__call__` is the differentiable route. Correct
   the module docstring's remark that `specialize_priors` is unusable: that holds for `__call__` only.

## M. MD engine

### M2. `cuda_graph` on the `cgschnet` engine (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/config/base.py` (`CGSchNetConfig` 387-421),
  `src/md_simulations/cgschnet/engine.py` (`simulate` 275-292, `_write_summary` 324-346), `docs/engines.md`
  § The CGSchNet engine (l. 24); `tests/test_config.py`, `tests/test_cgschnet.py`.
- **Read:** `_optimize_options` (36) and `compile_model` (521) in the installed mlcg's `simulation/base.py`, or the
  same file at commit `31fc4e0` on GitHub.
- **Check:** `.venv/bin/pytest -q tests/test_config.py tests/test_cgschnet.py tests/test_cli.py tests/test_mcp_server.py`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** an existing config loads unchanged and passes `optimize=None` to mlcg; `cuda_graph: true` passes
  `{"flash": True, "compile": False, "cuda_graph": True}`; `md-sim config schema --engine cgschnet` lists the field;
  `simulation_summary.txt` names the choice.
- **Risks:** the option set with `dtype: float64` or a CPU device → `test_cuda_graph_needs_float32_on_cuda`; a default
  that changes recorded runs → `test_cuda_graph_defaults_to_off`; a value that never reaches mlcg →
  `test_engine_passes_cuda_graph_to_mlcg`.
- **Stop if:** mlcg at the pinned commit doesn't take `optimize` together with `specialize_priors=True`.

1. `cuda_graph: bool = False`, with a comment: mlcg's fused kernels and a CUDA graph of the force evaluation. A model
   validator raises `ValueError` if it is true while `dtype != "float32"` or `device` doesn't start with `cuda`.
2. `simulate` passes `optimize={"flash": True, "compile": False, "cuda_graph": True}` to `LangevinSimulation` when it is
   true, else `None`.
3. `_write_summary` gets a `CUDA graph:` line, `yes (fused kernels)` or `no`.
4. The engine test puts a fake `mlcg.simulation` into `sys.modules`, whose `LangevinSimulation` records its keyword
   arguments. Stub `CGSchNetCheckpoint.load`, so that no checkpoint or GPU is needed.
5. Docs: what the field does, that forces agree to float32 accuracy while individual trajectories diverge, that mlcg
   warns and runs the fused kernels without a graph if the capture fails, and that the gain is unmeasured until Z5.

## T. Measurement scripts

### T8. Force and step-time benchmark (sonnet) — code — **done**

- **Touches:** new `examples/torch_potentials/benchmark_cgschnet_forces.py`, new
  `examples/torch_potentials/cgschnet_chain.py`; new `tests/torch_potentials/test_cgschnet_examples.py`.
- **Read:** `examples/torch_potentials/benchmark_native.py` (`_timed`, `_sync`, `main`);
  `src/md_simulations/cgschnet/potential.py` (`CGSchNetCheckpoint` 146-260).
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/test_cgschnet_examples.py`;
  `.venv/bin/python examples/torch_potentials/benchmark_cgschnet_forces.py --help`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** `--help` works without mlcg; the helper's tests pass; on a CUDA host a run with `--frames 1 8 --steps 20`
  prints the table.
- **Risks:** masses left in the model's bead order for a reordered topology → `test_chain_inputs_follow_the_caller_order`;
  timing without synchronising the GPU → reuse the `_sync` pattern; chunking that hides the batch size → build the
  potential with `max_batch_frames` of the largest count.

1. `cgschnet_chain.chain_inputs(config, data_root, topology, n_frames)` returns the starting positions `(F, N, 3)` in
   nm and the masses `(N,)` in amu, both in the caller's bead order. They come from `CGSchNetCheckpoint.initial`, whose
   arrays are in Å and model order. T10 uses it too.
2. Arguments: `--config`, `--data-root`, `--topology` (a PDB, default the config's `input_pdb`),
   `--frames` (default `1 8 32 128`), `--steps` (default 500), `--device`.
3. For each frame count, run `LangevinBAOAB` with `fast_forces=False` and with `True`, at the config's temperature,
   timestep and friction. Print ms per step, speedup, seconds of the first call, peak MiB, and the relative RMS and
   largest force deviation of each path from a float64 `fast_forces=False` reference at the final positions.
4. The header names the GPU, the torch version, the bead count and whether a permutation applies. The docstring says to
   run it also on a peptide with an N-terminal and an internal proline, the case issue #5 names.

### T9. Engine benchmark (sonnet) — code — **done**

- **Touches:** new `examples/torch_potentials/benchmark_cgschnet_engine.py`;
  new `tests/torch_potentials/test_cgschnet_engine_benchmark.py`.
- **Read:** `src/md_simulations/cgschnet/engine.py` (`run` 203, `simulate` 222); `CGSchNetConfig` in
  `src/md_simulations/config/base.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/test_cgschnet_engine_benchmark.py`;
  `.venv/bin/python examples/torch_potentials/benchmark_cgschnet_engine.py --help`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** `--help` works without mlcg; a test shows every derived config writes to the scratch directory; on a CUDA
  host a short run prints ms per step for both settings.
- **Risks:** output written into the data root → `test_runs_write_to_scratch`; startup counted as step time → the
  difference of two run lengths, `test_step_time_excludes_startup`.

1. For `cuda_graph` false and true, run the engine for `--steps` and for `2 * --steps`
   (default 2000), and report `(t2 - t1) / steps` as ms per step and `t1 - (t2 - t1)` as startup seconds.
2. Derive each config by validating `config.model_dump()` with the changes applied (`model_copy` skips validators).
   Set `output_subdir` to an absolute path in a temporary directory, which `resolve` passes through, and
   `output_freq` so that at least one frame is saved.
3. Arguments: `--config`, `--data-root`, `--n-replicas` (default the config's), `--steps`. Use the default CSV tracker.

### T10. Sampling comparison (sonnet + review) — code — **done**

- **Touches:** new `examples/torch_potentials/compare_cgschnet_sampling.py`;
  `tests/torch_potentials/test_cgschnet_examples.py`.
- **Read:** `examples/torch_potentials/cgschnet_chain.py`; `src/md_simulations/core/torch_integrators.py`.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/test_cgschnet_examples.py`;
  `.venv/bin/python examples/torch_potentials/compare_cgschnet_sampling.py --help`;
  `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** on synthetic samples the comparison passes for equal distributions and fails for a mean shifted by one
  standard deviation; `--help` works without mlcg; a short CUDA run writes its report.
- **Risks:** correlated frames counted as independent → errors come from per-replica means,
  `test_errors_use_replicas`; a fixed threshold that two current-path runs would fail → a replica permutation
  test (Decision 10), `test_divergence_is_judged_against_replica_shuffles`; a chain that blows up → raise on non-finite positions.

1. Run three arms from the same starting structures: current path with seeds `s` and `s + 1`, fast path with `s + 2`.
   Defaults: 32 replicas, 500,000 steps, a frame every 500 steps, first 20 % discarded. By issue #5's table one
   current-path arm takes about 1.9 h at 20 beads on an RTX 4060, so `--steps` and `--replicas` are arguments.
2. Observables per frame: potential energy, radius of gyration, first-to-last CA distance, kinetic temperature, and
   backbone phi and psi.
3. Scalars: `z = |mean_fast - mean_current| / sqrt(se_fast^2 + se_current^2)`, with standard errors over per-replica
   means and both current arms pooled. Pass: `z < 4`.
4. Distributions, phi and psi included: Jensen-Shannon divergence on shared bins between fast and pooled current,
   judged by shuffling whole replicas among the three arms (1000 seeded shuffles). Pass: p > 0.01 (Decision 10;
   the planned "at most twice the current-against-current divergence" failed correct runs too often).
5. Keep the statistics in functions over arrays, so the tests need neither mlcg nor a GPU. Write a JSON report and a
   PNG with the histograms to `--output`, which is required, and exit 1 if any observable fails.

## Z. Close

### Z4. Documentation and CLAUDE.md (sonnet) — code — **done**

- **Touches:** `CLAUDE.md` (§ Torch potentials, § Project shape), `docs/potentials.md`, `docs/engines.md`,
  `docs/mlcg-0.3.0-upgrade.md` (§ Open questions for the refactor plan, l. 221).
- **Check:** `.venv/bin/pytest -q`; `.venv/bin/ruff check . && .venv/bin/ruff format --check .`.
- **Done:** CLAUDE.md names `core/torch_integrators.py`, `cgschnet/fast_forces.py`, the `fast_forces` switch and `cuda_graph`; no
  document still says that `CGSchNetPotential` always runs eagerly; the docs give the commands for the A30 runs.

1. CLAUDE.md: the new modules, `core.torch_integrators` as the `core` submodule that imports torch and not openmm, the
   exception of decision 8, the rule that mlcg is imported only inside functions, and
   that `forces` on a potential is optional and may be called under `enable_grad` only.
2. Upgrade note: both answered questions about `optimize` point to this plan, and say the field is now `cuda_graph`.
3. Docs: the three commands the user wraps in a job (T8, T9, T10), with their defaults and expected run time.

### Z5. Record the A30 results (sonnet) — code — **done**

- **Touches:** `docs/potentials.md` § The CGSchNet potential, `docs/engines.md` § The CGSchNet engine, this plan's
  "Not verified" section.
- **Read:** "Not verified"; the output the user supplies from T8, T9 and T10.
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; `.venv/bin/pytest -q`.
- **Done:** the docs hold the A30 table for the potential and the engine and the result of the sampling comparison,
  each with GPU, torch version and system; every "Not verified" item is settled or still named as open.
- **Stop if:** the user hasn't supplied the output, the sampling comparison fails, or the A30 shows no speedup. The
  automatic default is then the user's decision again.

## Breaking changes

| What | Before | After | Migration |
|---|---|---|---|
| `CGSchNetPotential.forces` on CUDA in float32 | autograd through the eager terms | fused kernels and a CUDA graph; same accuracy, different float32 rounding; the first call for a frame count takes seconds and keeps GPU memory | `fast_forces=False` |

Everything else is additive. split-flows keeps its own `LangevinBAOAB` until it changes its import, and gains the speed
only then, because its copy differentiates the energy itself.

## Not verified

Recorded by Z5. The full A30 runs of T9 and T10 were cancelled at the user's request (about 27 hours); only the
force benchmark (T8) ran in full on the A30. Results are in `docs/potentials.md` § Measured results.

- Settled: the fast path on a GPU. On the A30 (torch 2.13.0+cu130, trp-cage, 97 beads) it is 15 to 123 times faster
  per step than the current path at 128 to 1 frames, with forces 4e-5 to 1e-4 from the float64 reference (T8).
- Open: GPU memory per cached frame count, and so whether a limit of 4 is right. T8 gives the peak of one build per
  count (278 MiB at 1 frame to 9.99 GiB at 128), not what a cached graph keeps afterwards; the 128-frame run logged
  two transient out-of-memory warnings from the caching allocator on the 24 GiB card and completed.
- Open: long-run sampling with the fast path. No full-size comparison (T10) ran. Only short RTX 4060 runs (4 replicas,
  1000 to 2000 steps; all z below 4, permutation p-values 0.16 to 0.71) and L3's chain check (10 replicas, 400
  steps, same temperatures and energies, initial forces 3.8e-6 relative) exist; they show that the pipeline runs.
- Partly settled: the engine's gain. No A30 number (T9 cancelled; its first attempt hit the mass-unit defect). On the
  RTX 4060 after the fix, trp-cage with 10 replicas ran 25.6 ms per step without and 1.59 ms with `cuda_graph`
  (about 16 times), initial forces 3.9e-6 relative apart, peak memory 1.19 GB against 0.77 GB (M2). The A30 gain and the
  long-run equivalence of the engine's sampling remain open.
- Open: mlcg's fused kernels with torch 2.9.1+cu128, which split-flows pins. This repo tests torch 2.13.0+cu130 only.
  If they fail there, automatic mode falls back with a warning (decision 3).
- Open: whether a released checkpoint triggers finding 5. The check of decision 4 covers it either way.
- Open: whether the automatic default of `fast_forces` stays. It is the user's decision; the evidence for it is the
  T8 table, and the sampling equivalence is not demonstrated.
- Settled, found on the way: the engine integrated trp-cage with a timestep 20.45 times too large from 9b15f84 (5
  November 2026) until 4bd1ec4, because it treated the masses of the transferable checkpoint's configurations as amu.
  Fixed in 4bd1ec4 (reviewed in 6beb331) with `MassConvention` and the `masses_unit` field. The T8 chain helper was
  not affected for trp-cage (it assumed the energy unit, which is right there).
