# Deepen the run, checkpoint, input, tracking and setup modules

Base commit `6248658`, branch `main` (the plan was written on `worktree-tracker-interface`, whose tip is the
same commit; it was moved to this checkout on 2026-12-14 and its line numbers and file paths re-checked here).
Proposed 2026-12-13. It is based on the
architecture review of that branch: six candidates and four defects, each confirmed in the code, and an
interview with the user, who chose a 140k ticket budget, `run_facts.json`, datasets in the model's energy
unit, and umbrella in scope. A structure review of the whole package added I1–I3. Breaking changes are allowed; they are listed in
[Breaking changes](#breaking-changes).

Run a ticket with `/run-ticket docs/plans/architecture-deepening.md <ID>` in a fresh session. Review the tickets
marked `+ review` with `/review-ticket docs/plans/architecture-deepening.md <ID>` on a stronger model.
`ticket.py status docs/plans/architecture-deepening.md` shows what is done and what is next.

## Goal

- **Done means:** each of these concepts is owned by one module:
  - the run directory's file names and replica folders: `run_layout.py`
  - loading a CGSchNet checkpoint: `CGSchNetCheckpoint`
  - physical constants: `units.py`
  - a config's input paths: `input_paths()`
  - opening tracked runs and choosing the tracker: `tracking.open_runs` and `tracking.select_tracker`
  - the logged metric names: `thermo.state_metrics`
  - the REMD lifecycle: `remd.run_tracked`
  - building an OpenMM `Simulation` from a built system: `BuiltSystem.simulation`

  The package structure follows the features:
  - CGSchNet lives in one subpackage, `cgschnet/`.
  - REMD is one package, `core/remd/` (`exchange`, `io`, `driver`).
  - `torch_potentials` imports nothing from `sampling`.

  These defects are gone:
  - CGSchNet runs record the force files they actually write.
  - `check-job` checks every input path.
  - prep never defaults a data root.
  - A kJ/mol model's dataset has consistent delta forces.
- **Confirmed by:**
  - `.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q` passes.
  - `git grep -n '_INPUT_FIELDS\|Path("data")\|minimize_and_equilibrate' src` returns nothing.
  - `git grep -nE '4\.184|0\.0019872|8\.314|0\.00831' src | grep -v units.py` lists only the AWSEM config
    defaults.
  - `git grep -n '"trajectory.dcd"\|"energies.csv"\|"simulation_summary.txt"' src | grep -v run_layout.py`
    returns nothing.
  - `git grep -nE 'engines\.cgschnet|torch_potentials\.cgschnet|prep\.(cg_topology|cgschnet_|priors_merge)|core\.replica_exchange|md_simulations\.sampling' -- src/md_simulations/torch_potentials src/md_simulations/engines src/md_simulations/cli tests examples pyproject.toml`
    returns nothing.
- **Out of scope:**
  - Changing the `Tracker`/`TrackedRun` interface, or the `run_ids` key in the REMD checkpoint.
  - Unifying `priors_merge.prior_modules` with checkpoint loading (it also reads plain `priors.pt` sets).
  - Changing the human `simulation_summary.txt` text.
  - Migrating existing run directories or datasets.

## Findings

| # | Finding | Root cause | Evidence | Ticket |
|---|---|---|---|---|
| 1 | CGSchNet runs never list their force file | `engines/cgschnet.py:245` records `forces{sfx}.txt`; line 140 writes `.npy`; `record_outputs` skips missing files without a word | code | G1 |
| 2 | Output file names spelled out in about 10 places; the REMD folder rule in 2 | no module owns the layout (`engines/base.py:31,134,166,226-230`, `core/reporters.py:77-79`, `core/remd.py:322,384,429`, `engines/cgschnet.py:135-140,242-249,368,381,404`, `engines/gromacs_native.py:36,68`) | code | G1 |
| 3 | prep parses the human summary text for temperature and constraints; CGSchNet's summary has no Constraints row | `prep/cgschnet_dataset.py:453-482`; tests feed it hand-written strings | code | G2 |
| 4 | `check-job` passes a job whose `configurations_file`, `input_top`, `mdp`, `index`, `include_dir` or `parameters_dir` is missing | `preflight._INPUT_FIELDS` (l. 52) has 4 names; `cli/config_cmds._INPUT_FIELDS` (l. 29) has 10 | code | H1 |
| 5 | prep defaults the data root to `data` | `prep/cgschnet_dataset.py:367,373`, `--data-root` default (l. 518) | code | K1 |
| 6 | Tracker selection is written twice and has drifted: the h-bond CLI lets a broken plugin's `ImportError` through | `cli/main._tracker_name` (l. 56), `sampling/equilibrate_h_bonds.select_tracker` (l. 172, caught at 308) | code | N1 |
| 7 | Group naming and the start/start_group choice are copied into 3 engines | `engines/base.py:103,197`, `engines/cgschnet.py:215-236`, `engines/gromacs_native.py:61` | code | N1 |
| 8 | Metric names and the speed clock are defined twice | `core/reporters.TrackerReporter.report` (l. 131), `core/remd.ReplicaExchange._log_runs` (l. 483) | code | N2 |
| 9 | `engines/base` does REMD's bookkeeping with 6 names imported from `core.remd` | `OpenMMEngine.run_replica_exchange` (l. 172-231) | code | J1 |
| 10 | Integrator, `Simulation`, positions and box are set up in 4 places; freezing is applied by each caller; `src/md_simulations/core/equilibration.py` has 0 callers | `engines/base.py:117-128`, `core/remd.py:278-290`, `sampling/h_bond_system.py:136-153`, `sampling/umbrella.py:204` | code | Q1, Q2 |
| 11 | 7 definitions of k<sub>B</sub>/R; 4.184 and Å↔nm defined again outside `bridge` | `engines/cgschnet.py:22-25`, `prep/cgschnet_priors.py:49`, `prep/cgschnet_dataset_io.py:15-16`, `prep/cg_topology.py:276`, `sampling/resample_h_bonds.py:28`, `torch_potentials/resampled.py:20`, `analysis/basins.py:21`, `core/remd.py:55`, `core/thermo.py:6` | code | X1 |
| 12 | The checkpoint is loaded 4 ways; prep ignores `replica` | `engines/cgschnet.py:259-275`, `torch_potentials/cgschnet.py:225-291`, `prep/cgschnet_dataset_io.py:35-84,125-153` | code | X2, X3 |
| 14 | CGSchNet is 3,308 lines (about 26% of the package) over 4 packages; `cgschnet_priors_cli` is the only tool main in `cli/` | layer-oriented layout of one extra-gated feature: `engines/cgschnet.py`, `torch_potentials/cgschnet.py`, 9 `prep/` files, `cli/cgschnet_priors_cli.py` | code | I1 |
| 15 | A library imports a tool script | `torch_potentials/resampled.py:89` imports `sampling.resample_h_bonds.constrained_bond_parameters` | code | I2 |
| 16 | REMD is split by name, not by content; `core/remd.py` is at 592 of 700 lines | `core/replica_exchange.py` (maths) and `core/remd.py` (I/O, checkpoint and driver in one file) | code | I3 |
| 13 | For a kJ/mol model, prior forces are scaled by 4.184 and then subtracted from kcal MD forces | `prior_forces_from_config` builds `CGSchNetPotential` with the default `energy_to_kjmol=4.184` (`torch_potentials/cgschnet.py:162`) | code | X3 |

## Brief

- **Run layout** (G1, G2, J1): new `src/md_simulations/run_layout.py`, stdlib only.
  - `RunLayout(output_dir: Path, suffix: str = "")` has the properties `trajectory`, `energies`, `forces`,
    `initial`, `final`, `summary`, `facts`, `exchanges` and `checkpoint_dir`.
  - `replica(k: int, names: list[str]) -> RunLayout` returns `self` for k == 0 and `output_dir / names[k]` otherwise.
  - `outputs(extra: Iterable[str] = ()) -> list[Path]` is the list `record_outputs` is given.
  - `write_facts(**facts)` / `read_facts() -> dict | None` handle `run_facts.json`, which holds `engine`,
    `temperature`, `n_constraints` and `n_particles`; each value may be `None`.
  - No other module in `src/` spells out a run file name.
- **Units** (X1): new `src/md_simulations/units.py`, stdlib only:
  - `KCALMOL_TO_KJMOL = 4.184`, `NM_TO_ANG = 10.0`, `ANG_TO_NM = 0.1`
  - `R_KJMOL = 8.31446261815324e-3` (kJ mol⁻¹ K⁻¹, OpenMM's value), `R_KCALMOL = R_KJMOL / 4.184`
  - `energy_to_kjmol(unit: str) -> float` and `kb(unit: str) -> float` for `"kcal/mol"` and `"kJ/mol"`

  `bridge.py` imports these and keeps defining its ASE/eV factors.
- **Checkpoint** (X2, X3): `CGSchNetCheckpoint` in `cgschnet/potential.py`.
  - `load(config, data_root, *, model_device="cpu", logger=None)` checks that the three input files exist.
  - It exposes `model`, `configurations` (always a list), `bead_topology` (mdtraj) and `energy_unit`.
  - `template(replica: int | None = None)` returns a bounds-checked deep copy, defaulting to `config.replica`.
  - `initial(n: int)` returns `n` deep copies, tiled from `config.replica`.
  - `terms(*, priors_only: bool = False)` returns the result of `unwrap_energy_models`, with `SchNet` popped
    when `priors_only` is set; a missing `SchNet` raises.
  - The engine, `CGSchNetPotential.from_config`, `prior_forces_from_config` and `cg_embeddings` all start from it.
- **Inputs** (H1): each config class marks its path fields with
  `Field(..., json_schema_extra={"input": "file"})` or `{"input": "dir"}`.
  `_Common.input_paths() -> dict[str, tuple[str, Literal["file", "dir"]]]` collects the set ones.
  `config describe` and `check-job` both iterate over it.
- **Tracking** (N1, N2, J1): in `tracking.py`:
  - `run_config` moves here from `engines/base`.
  - `open_runs(tracker, config, root, *, names=None, resume=None) -> list[TrackedRun]` opens one run when
    `names` is `None`, and otherwise a group named `f"{config.tracking_group}/{config.tracking_name}"`, with
    `replica_index` in each run's config. `resume = {"ids": [...], "step": int}` calls `resume_group`.
  - `select_tracker(name: str | None) -> Tracker` takes the flag, else the workspace, else `"csv"`. It raises
    `TrackerError(ValueError)` for every failure, including `ImportError`.

  `core/thermo.state_metrics(potential, kinetic, dof, clock: SpeedClock | None) -> dict[str, float]` is the one
  metric vocabulary.
- **Simulation setup** (Q1, Q2, J1):
  - `BuiltSystem` moves to new `core/system.py` and gains
    `simulation(temperature, *, friction, timestep, integrator="langevin_middle", seed=None, platform=None)`.
  - `OpenMMEngine.build() -> BuiltSystem` applies `config.frozen_atoms`; `build_system()` stays the abstract hook.
  - REMD's entry point is `core/remd.run_tracked(built, config, output_dir, tracker, *, resume, logger,
    initialize_velocities)`.

- **Structure** (I1, I2, I3):
  - `src/md_simulations/cgschnet/` holds every CGSchNet module. Its `__init__.py` is a docstring only, so
    importing the package imports no torch. `build_engine`, `build_potential` and `torch_potentials.__init__`
    import from it.
  - `engines/constraints.py` holds `constrained_bond_parameters`, which both `sampling` and `torch_potentials`
    import.
  - `core/remd/` has a docstring-only `__init__.py` and these modules:
    - `exchange.py`: numpy-only maths, formerly `core/replica_exchange.py`
    - `io.py`: `FrameWriter`, DCD/CSV truncation, checkpoint read and write, and the file constants
    - `driver.py`: `ReplicaExchange`, the ladder helpers and, after J1, `run_tracked`

Done, for every ticket: its Done line holds; its Check passes; `docs/` and CLAUDE.md say what the code does; its
heading is marked done in the ticket's own commit.

## How to execute

1. **Checks:**
   - While working: `.venv/bin/ruff check . && .venv/bin/ruff format --check .` and `.venv/bin/pytest -q <the
     ticket's tests>`.
   - Before committing: the full `.venv/bin/pytest -q`, which takes a few minutes on CPU.
   - Call the venv binaries directly, never `uv run`.
   - This checkout's `.venv` is synced: `ruff`, `pytest` and the `md-sim*` scripts are in `.venv/bin`, and
     `.venv/bin/pytest -q --collect-only` collects 497 tests.
   - The sandbox cannot run `uv sync`. If a binary or an extra is missing, stop and ask the user to run
     `uv sync --extra simulate --extra cgschnet --extra prep`.
2. **Rules:** CLAUDE.md applies:
   - `run_layout.py`, `units.py` and `tracking.py` import only the stdlib. `config`, `workspace`, `preflight` and
     `cli` stay core-only (pinned by `tests/test_packaging.py`; add the new modules to it).
   - Engines depend on core, never the reverse.
   - Every module stays under 700 lines.
   - Do not edit `prep/_vendor/`.
3. **Spec:** `docs/engines.md`, `docs/cli.md`, `docs/potentials.md` and CLAUDE.md. A ticket that moves a documented
   name updates them in its own commit.
4. **Moved files:** line numbers are those at the base commit. I1 and I3 move files with `git mv` and change only
   imports, so after them a symbol sits at about the same line in its new path. I1 changes the entry-point
   targets in `pyproject.toml`, so the installed `md-sim-*` scripts need `uv sync`. The sandbox cannot run it:
   ask the user once I1's code is written.
5. **Ticket budget:** 140k tokens per session; split a ticket that would exceed it.
6. **Recording:** one commit per ticket with the subject `<ID>: …`, which also appends ` — **done**` to its heading.
   A review that finds defects commits `Review fixes for <ID>`; a clean review commits `Review of <ID>: no defects`.

## Order

```
I1   I2                      structure moves, first
H1   K1                      independent
G1 ─ G2
N1 ─ N2
Q1 ─ Q2
G1 + N2 + Q1 ─ I3 ─ J1       I3 moves the remd.py that G1, N2, Q1 edit
X1 ─ X2 ─ X3
all ─ Z2
```

The tickets run in this order: I1 I2 H1 K1 G1 N1 Q1 G2 N2 Q2 I3 J1 X1 X2 X3 Z2

## Decisions taken; say if you want otherwise

1. **`run_facts.json` is beside the summary** (your decision). prep reads it and falls back to parsing the text
   for older runs. Rejected: keeping the text as the machine interface, because the parser and writer can drift
   without a failing test.
2. **A dataset follows the model's energy unit** (your decision). MD forces and prior forces are written in
   `<model unit>/Å`, and the h5 group gets an `energy_unit` attribute. With no `--cgschnet-config`, the dataset
   stays in kcal/mol/Å. Rejected: always kcal, because a kJ model would then train on kcal targets.
3. **Umbrella is routed through `BuiltSystem` too** (your decision). It builds its own system as before and wraps
   it in a `BuiltSystem`.
4. **`run_layout.py` and `units.py` are top-level stdlib modules**, like `tracking.py`, so numpy-only prep can
   import them. Rejected: `core/`, whose submodules import openmm.
5. **`open_runs` and `run_config` live in `tracking.py`**, so `core/remd` can open runs without importing
   `engines`. Rejected: `engines/base`, which core may not import.
6. **`BuiltSystem` moves to `core/system.py`**, for the same reason. `engines.base` keeps re-exporting it, so
   engine subclasses do not change their imports.
7. **`build()` freezes and `build_system()` does not.** `sampling/h_bond_system.build_frozen_system` keeps calling
   `build_system()` and freezing its own selection, so a config with `frozen_atoms` is not frozen twice.
8. **Constants take OpenMM's CODATA value** of R. `analysis/basins.GAS_CONSTANT` (0.0083144626) changes in the
   11th digit and `KB_KCAL` in the 9th. Tests compare with `pytest.approx`.
9. **`priors_merge.prior_modules` stays as it is.** It reads plain `priors.pt` sets, which are not checkpoints.
10. **CGSchNet becomes a feature subpackage** (your decision). It comes before every ticket that edits its files.
    The `md-sim` verbs and the `md-sim-*` alias names stay the same; only their targets change. The test files
    keep their place and change only their imports. Rejected: keeping the layer layout, which spreads one
    extra-gated feature over 4 packages.
11. **`constrained_bond_parameters` moves to `engines/constraints.py`** (your decision). `ResampledBondPotential`
    stays in `torch_potentials`, because that package exports it publicly. Rejected: moving `resampled.py` into
    `sampling`, which would break that export.
12. **REMD becomes `core/remd/`** (your decision). The old module paths are not kept as aliases. Rejected: J1's
    unplanned `remd_io.py` split.
13. **`torch_potentials.CGSchNetPotential` is lazy only until X1** (review of I1). `cgschnet/potential.py` imports
    `KCALMOL_TO_KJMOL` and `NM_TO_ANG` from `torch_potentials.bridge`, so I1 exports the class through a module
    `__getattr__` to break the import cycle. X1 has `cgschnet/potential.py` import them from `units` instead, which
    removes the cycle; X1 then restores the eager re-export and CLAUDE.md's "no lazy table" rule. Rejected: keeping
    the `__getattr__`, a one-name lazy table that exists only because of a constant's home.

## I. Structure

### I1. A cgschnet subpackage (sonnet + review) — code — **done**

- **Touches:** move with `git mv` into new `src/md_simulations/cgschnet/`:
  - `src/md_simulations/engines/cgschnet.py` → `engine.py`
  - `src/md_simulations/torch_potentials/cgschnet.py` → `potential.py`
  - `src/md_simulations/prep/cg_topology.py` → `topology.py`
  - `src/md_simulations/prep/cgschnet_dataset.py` → `dataset.py`
  - `src/md_simulations/prep/cgschnet_dataset_io.py` → `dataset_io.py`
  - `src/md_simulations/prep/cgschnet_embeddings.py` → `embeddings.py`
  - `src/md_simulations/prep/cgschnet_finetune.py` → `finetune.py`
  - `src/md_simulations/prep/cgschnet_map.py` → `map.py`
  - `src/md_simulations/prep/cgschnet_priors.py` → `priors.py`
  - `src/md_simulations/prep/cgschnet_reexport.py` → `reexport.py`
  - `src/md_simulations/prep/priors_merge.py` → `priors_merge.py`
  - `src/md_simulations/cli/cgschnet_priors_cli.py` → `priors_cli.py`

  Imports change in:
  - `src/md_simulations/engines/__init__.py`, `src/md_simulations/torch_potentials/__init__.py`,
    `src/md_simulations/torch_potentials/build.py` (197)
  - `src/md_simulations/cli/_dispatch.py` (the VERBS targets), `pyproject.toml` (entry points 100-107)
  - `examples/torch_potentials/cgschnet_cg_energy.py`, CLAUDE.md
  - `tests/test_cgschnet.py`, `tests/test_cgschnet_dataset.py`, `tests/test_cgschnet_finetune.py`,
    `tests/test_cgschnet_priors.py`, `tests/test_packaging.py`, `tests/test_tracking.py`, and
    `tests/torch_potentials/test_cgschnet_{mlcg,potential,regression}.py`
- **Read:** Decision 10.
- **Check:** `.venv/bin/pytest -q tests/test_cgschnet.py tests/test_cgschnet_dataset.py
  tests/test_cgschnet_finetune.py tests/test_cgschnet_priors.py tests/test_cli.py tests/test_packaging.py
  tests/test_tracking.py tests/torch_potentials`
- **Done:**
  - The I-part of the Goal's `git grep` returns nothing.
  - `git log --follow src/md_simulations/cgschnet/potential.py` shows the old history.
  - `tests/test_packaging.py` asserts that `import md_simulations.cgschnet` loads neither torch nor mlcg.
  - `md-sim prep --json` lists the same verbs as before.
- **Risks:**
  - A lazy import inside a function still names the old path. The verbs are strings, so ruff cannot see them →
    `tests/test_cli.py` imports every VERBS target.
  - `torch_potentials.CGSchNetPotential` must keep working, because consumers import it →
    `tests/torch_potentials/test_cgschnet_potential.py`.
  - `cgschnet/map.py` shadows nothing, because only modules inside the package import it as `.map` → ruff `F`.
- **Stop if:** a module body has to change beyond its imports.

1. `git mv` each file. Write `cgschnet/__init__.py` as a docstring naming the modules.
2. Fix every import (`git grep` for the old dotted paths and the VERBS strings). Leave
   `docs/mlcg-0.3.0-upgrade.md` alone: it is a record of the past.
3. Update the CLAUDE.md Project-shape bullets that name these files, and the Torch-potentials bullet on
   `cgschnet.py`.
4. The lab repo imports the moved modules (see Not verified). Update those call sites in `../simulations` as a
   second, separate commit there — never in this repo's ticket commit — and name it in the ticket's report.

### I2. constrained_bond_parameters moves into engines (haiku) — code — **done**

- **Touches:**
  - `src/md_simulations/sampling/resample_h_bonds.py` (`_build` 31-38 and `constrained_bond_parameters` 40-109
    moved out)
  - new `src/md_simulations/engines/constraints.py`
  - `src/md_simulations/sampling/equilibrate_h_bonds.py` (52)
  - `src/md_simulations/torch_potentials/resampled.py` (89)
- **Read:** Decision 11.
- **Check:** `.venv/bin/pytest -q tests/test_resample_h_bonds.py tests/test_equilibrate_h_bonds.py
  tests/torch_potentials/test_resampled.py`
- **Done:**
  - `git grep -n 'md_simulations.sampling' src/md_simulations/torch_potentials` returns nothing.
  - The three test files pass unchanged.
- **Risks:** `resample_h_bonds.main` still finds the function → `tests/test_resample_h_bonds.py`.

1. Move both functions, with the constants they use, into `engines/constraints.py`. `resample_h_bonds` imports
   `constrained_bond_parameters` from there, so `from md_simulations.sampling.resample_h_bonds import
   constrained_bond_parameters` keeps working for one release.

### I3. REMD becomes core/remd/ (sonnet) — code — **done**

- **Touches:**
  - `src/md_simulations/core/remd.py` → `src/md_simulations/core/remd/driver.py` (`git mv`), split into new
    `src/md_simulations/core/remd/io.py`. Moved: constants 48-51, `_complete_rows` 64, `read_checkpoint` 97,
    `_atomic_write` 103, `_rewrite_lines` 113, `truncate_dcd` 126, `FrameWriter` 144-212.
  - `src/md_simulations/core/replica_exchange.py` → `src/md_simulations/core/remd/exchange.py`
  - new `src/md_simulations/core/remd/__init__.py` (a docstring only)
  - `src/md_simulations/engines/base.py` (the import 14-21), `src/md_simulations/core/__init__.py` (its docstring)
  - `tests/test_replica_exchange.py` (19-20), `tests/test_packaging.py` (147), CLAUDE.md (the numpy-only list)
- **Read:** Decision 12.
- **Check:** `.venv/bin/pytest -q tests/test_replica_exchange.py tests/test_tracking.py tests/test_packaging.py`
- **Done:**
  - `core/remd.py` and `core/replica_exchange.py` no longer exist.
  - `tests/test_packaging.py` imports `md_simulations.core.remd.exchange` without openmm.
  - `driver.py` is under 450 lines.
- **Risks:**
  - `core/remd/__init__` must import nothing, or `exchange` stops being numpy-only → `tests/test_packaging.py`.
  - A checkpoint written before the move still resumes, because the format is unchanged → the resume tests in
    `tests/test_replica_exchange.py`.
- **Stop if:** G1, N2 or Q1 is not done yet. They edit `core/remd.py` at its old path.

1. Do the moves. `driver.py` imports from `.io` and `.exchange`. Bodies change only in their imports.

## G. Run layout

### G1. One RunLayout for the run directory (sonnet + review) — code — **done**

- **Touches:**
  - new `src/md_simulations/run_layout.py`
  - `src/md_simulations/engines/base.py` (`OUTPUT_FILES` 31-38 removed; 112, 134, 166, 225-231)
  - `src/md_simulations/core/reporters.py` (`add_standard_reporters` 59-113)
  - `src/md_simulations/core/remd.py` (`CHECKPOINT_DIR`/`EXCHANGES_FILE` 48-50, 99, 322, 360, 368-393, 429, 529)
  - `src/md_simulations/cgschnet/engine.py` (135-140, 242-250, 361-404)
  - `src/md_simulations/engines/gromacs_native.py` (36, 68)
  - `src/md_simulations/core/summary.py` (`SUMMARY_FILENAME`)
  - new `tests/test_run_layout.py`, `tests/test_tracking.py`
- **Read:** this plan's Brief § Run layout.
- **Check:** `.venv/bin/pytest -q tests/test_run_layout.py tests/test_tracking.py tests/test_replica_exchange.py
  tests/test_core_smoke.py tests/test_cgschnet.py tests/test_engines.py`
- **Done:**
  - `git grep -n '"trajectory.dcd"\|"energies.csv"\|"simulation_summary.txt"\|forces{sfx}' src` lists only
    `run_layout.py`.
  - A tiny OpenMM run and a tiny REMD run record exactly the files that exist.
  - The CGSchNet output list contains `forces.npy` (or `forces_rNN.npy`).
- **Risks:**
  - The REMD replica k ≥ 1 folder holds no `initial`/`final` files → `test_remd_outputs_match_disk`.
  - A CGSchNet suffix with 1 replica is `""` and with several is `_rNN` → `test_replica_suffix_layout`.
  - gromacs_native has its own output set (`md.xtc`…) → it passes `extra=` and does not use the OpenMM list.
- **Stop if:** a file is written under a name that no reader expects (that would be a behaviour change).

1. `RunLayout` as in the Brief: a frozen dataclass of `output_dir` and `suffix`. File names use the suffix before
   the extension (`trajectory_r01.dcd`), and `summary`, `facts` and `exchanges` take no suffix.
2. `outputs()` returns `trajectory, energies, forces, initial, final, summary` plus `extra`.
3. Route every writer and recorder listed in Touches through it. `cgschnet._replica_suffix` feeds
   `RunLayout(output_dir, suffix)`.
4. Add `summary` to gromacs_native's recorded outputs.
5. Add `test_remd_outputs_match_disk`, `test_replica_suffix_layout`, and a test that each recorded artifact exists
   after a tiny OpenMM run.

### G2. Machine-readable run facts (sonnet) — code — **done**

- **Touches:**
  - `src/md_simulations/run_layout.py`
  - `src/md_simulations/core/summary.py` (`write_simulation_summary` ~150, `write_gromacs_native_summary` 161-227)
  - `src/md_simulations/cgschnet/engine.py` (`_write_summary` 384-404)
  - `src/md_simulations/cgschnet/dataset.py` (`_summary_temperature`/`_summary_constraints` 453-482, callers
    323, 334)
  - `tests/test_cgschnet_dataset.py` (212-229), `tests/test_run_layout.py`
- **Read:** Decision 1.
- **Check:** `.venv/bin/pytest -q tests/test_run_layout.py tests/test_cgschnet_dataset.py
  tests/test_core_smoke.py tests/test_replica_exchange.py`
- **Done:**
  - Every engine writes `run_facts.json`.
  - prep reads temperature and constraints from it, and from the text only when it is missing.
  - A round-trip test writes a real summary and real facts and reads them back.
- **Risks:**
  - A REMD run's facts hold the target temperature (`temperatures[0]`) → `test_remd_facts_temperature`.
  - CGSchNet has no constraints: `n_constraints` is 0, not missing → `test_cgschnet_facts`.
  - An old run without `run_facts.json` still parses → `test_summary_text_fallback`.

1. `RunLayout.write_facts(engine, temperature, n_constraints, n_particles)` writes JSON atomically (temp file and
   `replace`). `read_facts()` returns `None` when the file is missing.
2. Call it next to each summary writer. gromacs_native takes `ref-t` from the mdp params and leaves
   `n_constraints=None`.
3. `prep`: `_run_temperature(run_dir)` and `_run_constraints(run_dir)` read the facts first and fall back to the
   two existing text parsers, which become private helpers.

## H. Inputs

### H1. Configs declare their input paths (sonnet) — code — **done**

- **Touches:**
  - `src/md_simulations/config/base.py` (the path fields of `AmberConfig` 228, `PureLiquidConfig` 264,
    `MartiniConfig` 282-284, `GromacsInputConfig` 301-302, `AwsemConfig` 325/329, `CGSchNetConfig` 371-373,
    `GromacsNativeConfig` 402-405; new `_Common.input_paths`)
  - `src/md_simulations/cli/config_cmds.py` (`_INPUT_FIELDS` 29-40, 176)
  - `src/md_simulations/preflight.py` (`_INPUT_FIELDS` 52, 366-370)
  - CLAUDE.md (the `_INPUT_FIELDS` sentence)
  - `tests/test_preflight.py`, `tests/test_config.py`
- **Check:** `.venv/bin/pytest -q tests/test_preflight.py tests/test_config.py tests/test_cli.py
  tests/test_mcp_server.py tests/test_packaging.py`
- **Done:**
  - `git grep -n _INPUT_FIELDS src` is empty.
  - A parametrised test over each engine config: deleting each declared input makes `check-job` fail and name it,
    and `config describe` lists it.
- **Risks:**
  - `MartiniConfig.include_dir` defaults to `"."`, a directory → kind `"dir"` checks `is_dir()`
    (`test_dir_inputs`).
  - An optional `None` field (`index`, `parameters_dir`) is not reported → `test_unset_optional_input`.
  - The config JSON schema gains an `input` key; `md-sim config schema` must still validate →
    `tests/test_cli.py`.

1. Mark the 10 fields as in the Brief.
2. `_Common.input_paths()` walks `type(self).model_fields`, keeps fields with `json_schema_extra["input"]` whose
   value is set, and returns `{name: (value, kind)}`.
3. `config_cmds` and `preflight` iterate over it. preflight checks `exists()` for files and `is_dir()` for
   directories.

## K. Data root

### K1. prep never defaults a data root (haiku) — code — **done**

- **Touches:** `src/md_simulations/cgschnet/dataset.py` (`build_dataset` 263, 367, 373; `--data-root` 518,
  562), `tests/test_cgschnet_dataset.py`
- **Check:** `.venv/bin/pytest -q tests/test_cgschnet_dataset.py`
- **Done:**
  - `git grep -n 'Path("data")' src` is empty.
  - With `--cgschnet-config`, the root is resolved by `config.load.resolve_data_root(config, args.data_root)`.
  - With no root from any source, the command exits with the `ValueError` message.
- **Risks:** a run without `--cgschnet-config` must not need a data root → `test_no_root_without_config`.

1. `--data-root` defaults to `None`.
2. When `--cgschnet-config` is given, `main` loads it and calls `resolve_data_root`.
3. `build_dataset(..., data_root: Path | None)` raises `ValueError("cgschnet_config needs a data_root")` when the
   config is set and the root is `None`.

## N. Tracking callers

### N1. open_runs and select_tracker (sonnet + review) — code — **done**

- **Touches:**
  - `src/md_simulations/tracking.py` (new `run_config`, `open_runs`, `select_tracker`, `TrackerError`)
  - `src/md_simulations/engines/base.py` (`run_config` 41 moved; 96-112, 194-213)
  - `src/md_simulations/cgschnet/engine.py` (214-236)
  - `src/md_simulations/engines/gromacs_native.py` (61-67)
  - `src/md_simulations/cli/main.py` (`_tracker_name` 56-65, 101-106)
  - `src/md_simulations/sampling/equilibrate_h_bonds.py` (`select_tracker` 172-183, 304-309)
  - `tests/test_tracking.py`, `tests/test_cli.py`, `tests/test_equilibrate_h_bonds.py`
- **Check:** `.venv/bin/pytest -q tests/test_tracking.py tests/test_csv_tracker.py tests/test_cli.py
  tests/test_equilibrate_h_bonds.py tests/test_replica_exchange.py tests/test_packaging.py`
- **Done:**
  - No caller builds a group string.
  - `test_replica_runs_form_a_group` calls `open_runs` instead of rebuilding the string.
  - A tracker entry point that raises `ImportError` gives a usage error in both `md-sim run` and
    `equilibrate-h-bonds`.
- **Risks:**
  - `tracking` importing `workspace` must keep both core-only → `tests/test_packaging.py`.
  - A resume with ids the tracker does not know still starts new runs → existing `test_csv_tracker` resume tests.
  - The h-bond tool's own group/name flags still override the config → `test_equilibrate_h_bonds`.

1. `TrackerError(ValueError)`. `select_tracker` wraps `WorkspaceError`, `ValueError`, `TypeError` and
   `ImportError` into it, keeping the message.
2. `open_runs` as in the Brief. `tags=[config.engine]` and `config=run_config(config, root)`.
3. The three engines and both CLIs use them. `equilibrate_h_bonds.start_equilibration_run` keeps its own
   `tracker.start` call, because its config is the tool's, not a simulation's.

### N2. One metric vocabulary (sonnet) — code — **done**

- **Touches:** `src/md_simulations/core/thermo.py`, `src/md_simulations/core/reporters.py`
  (`TrackerReporter.report` 131-147), `src/md_simulations/core/remd.py` (`_log_runs` 483-505),
  `tests/test_tracking.py`
- **Check:** `.venv/bin/pytest -q tests/test_tracking.py tests/test_replica_exchange.py tests/test_core_smoke.py`
- **Done:**
  - `git grep -n '"energy/kinetic"' src` lists only `thermo.py`.
  - The reporter and REMD log the same keys.
- **Risks:** the first report has no speed (no previous clock) → `test_first_report_has_no_speed`.

1. `SpeedClock` holds `(ps, wallclock)` and has `tick(ps: float) -> float | None` (ns/day). `state_metrics` returns
   `energy/potential`, `energy/kinetic`, `energy/total` and `temperature`, plus `speed/ns_per_day` when the clock
   gives one.

## Q. Simulation setup

### Q1. BuiltSystem.simulation and Engine.build (sonnet + review) — code — **done**

- **Touches:**
  - new `src/md_simulations/core/system.py`
  - `src/md_simulations/engines/base.py` (`BuiltSystem` 47-56 moved and re-exported; `simulate` 115-128;
    `run_replica_exchange` 210-212)
  - `src/md_simulations/core/remd.py` (`_create_simulation` 278-290)
  - `src/md_simulations/sampling/h_bond_system.py` (`build_simulation` 136-153)
  - `src/md_simulations/core/equilibration.py` deleted
  - `tests/test_core_smoke.py`, `tests/test_freezing.py`
- **Read:** Decisions 6 and 7.
- **Check:** `.venv/bin/pytest -q tests/test_core_smoke.py tests/test_freezing.py tests/test_replica_exchange.py
  tests/test_equilibrate_h_bonds.py tests/test_engines.py tests/test_packaging.py`
- **Done:**
  - `app.Simulation(` appears only in `src/md_simulations/core/system.py` and `src/md_simulations/sampling/umbrella.py` (Q2 moves the latter).
  - `src/md_simulations/core/equilibration.py` is gone.
  - The REMD canonical-ensemble test still passes.
- **Risks:**
  - The REMD seed must stay `seed + 1 + r` on the integrator → `test_replica_exchange` reproducibility.
  - `platform=None` keeps OpenMM's default choice → `test_core_smoke`.
  - h_bond freezing is not applied twice → `test_hydrogen_resampling_never_moves_a_frozen_atom`.

1. `BuiltSystem.simulation(...)` runs `create_integrator`, then `setRandomNumberSeed` when `seed` is given, then
   `app.Simulation` (with `Platform.getPlatformByName(platform)` when one is given), then `setPositions`, and
   `setPeriodicBoxVectors` when `box_vectors` is set.
2. `OpenMMEngine.build()` calls `build_system()` and then `freeze_atoms` when `config.frozen_atoms` is set. `simulate`
   and REMD call `build()`.
3. `ReplicaExchange` keeps a `BuiltSystem` and calls `built.simulation(T_r, seed=..., ...)`.

### Q2. Umbrella builds through BuiltSystem (sonnet) — code — **done**

- **Touches:** `src/md_simulations/sampling/umbrella.py` (`setup_system` 152-185, `run_single_umbrella_window`
  187-230, `run_grid_umbrella_sampling` 352-366), `tests/test_analysis.py` or a new `tests/test_umbrella.py`
- **Read:** Decision 3.
- **Check:** `.venv/bin/pytest -q tests/test_umbrella.py`
- **Done:**
  - `umbrella.py` neither calls `create_integrator` nor `app.Simulation`.
  - A test runs one window of a few steps on alanine dipeptide in vacuum (the Reference platform) and writes its
    files.
- **Risks:**
  - Each window needs its own system copy (the existing XML round-trip) → `test_windows_do_not_share_forces`.
  - The water box needs box vectors from the `Modeller` → the test asserts the context box equals the topology's.

1. `setup_system` returns a `BuiltSystem(topology, system, positions, box_vectors)`.
2. Each window copies `built.system`, adds the umbrella force, and calls
   `dataclasses.replace(built, system=copy).simulation(args.temperature, friction=..., timestep=...)`.

## J. REMD

### J1. remd.run_tracked owns the REMD lifecycle (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/core/remd/driver.py` (new `run_tracked`), `src/md_simulations/engines/base.py`
  (`run_replica_exchange` 172-231 reduced to a call; the import 14-21 shrinks), `tests/test_replica_exchange.py`
- **Read:** Brief § Run layout, § Tracking, § Simulation setup.
- **Check:** `.venv/bin/pytest -q tests/test_replica_exchange.py tests/test_tracking.py tests/test_csv_tracker.py`
- **Done:**
  - `engines/base.py` imports only `run_tracked` from `core.remd.driver`.
  - Every resume test passes unchanged, apart from where it imports from.
- **Risks:**
  - A checkpoint without `--resume` → `FileExistsError`; `--resume` without one → `FileNotFoundError`. Both keep
    their messages.
  - The resume ids and step come from the checkpoint → `test_resume_continues_runs`.
  - The ladder and names are computed once and shared with the layout → `test_remd_outputs_match_disk` (G1).
- **Stop if:** `run_tracked` needs a private helper of `io.py`. Import it; never copy it.

1. `run_tracked(built, config, output_dir, tracker, *, resume: bool, logger, initialize_velocities)` covers the
   checkpoint checks, `resolve_ladder`, `temperature_names`,
   `open_runs(..., names=names, resume={"ids": state["run_ids"], "step": state["step"]} if state else None)`,
   `ReplicaExchange(...).run(state)`, and `record_outputs` through `RunLayout.replica(k, names)`.
2. `OpenMMEngine.run_replica_exchange` becomes
   `run_tracked(self.build(), self.config, output_dir, self.tracker, ...)`.

## X. CGSchNet checkpoint and units

### X1. One units module (sonnet) — code — **done**

- **Touches:**
  - new `src/md_simulations/units.py`
  - `src/md_simulations/torch_potentials/bridge.py` (16-26)
  - `src/md_simulations/cgschnet/engine.py` (22-25)
  - `src/md_simulations/cgschnet/potential.py` (32) and `src/md_simulations/torch_potentials/__init__.py` (the
    `__getattr__` I1 added; Decision 13)
  - `src/md_simulations/cgschnet/priors.py` (49)
  - `src/md_simulations/cgschnet/dataset_io.py` (15-16)
  - `src/md_simulations/cgschnet/topology.py` (276)
  - `src/md_simulations/sampling/resample_h_bonds.py` (28)
  - `src/md_simulations/torch_potentials/resampled.py` (20)
  - `src/md_simulations/analysis/basins.py` (21)
  - `src/md_simulations/core/remd/driver.py` (`_R`, formerly `core/remd.py:55`)
  - `src/md_simulations/engines/constraints.py` (the `BOLTZMANN` it took over in I2)
  - `src/md_simulations/core/thermo.py` (6)
  - CLAUDE.md (the "defined in `bridge.py`" rule), `tests/test_packaging.py`
- **Read:** Decision 8.
- **Check:** `.venv/bin/pytest -q tests/torch_potentials tests/test_basins.py tests/test_resample_h_bonds.py
  tests/test_cgschnet_priors.py tests/test_replica_exchange.py tests/test_packaging.py`
- **Done:**
  - The Goal's `git grep` for constants lists only `units.py` and the AWSEM config defaults (`config/base.py:338-339`).
  - `units` is importable on a core install.
- **Risks:** a test that pins a free energy to many digits → switch it to `pytest.approx(rel=1e-9)` rather than
  keep the old constant.

1. `units.py` as in the Brief. `bridge` re-exports `KCALMOL_TO_KJMOL` and `NM_TO_ANG` from it, so imports of those
   names from `bridge` keep working.
2. Replace each local constant with an import. Keep the public module-level names (`BOLTZMANN`, `GAS_CONSTANT`) as
   aliases where tests or other modules import them.
3. `cgschnet/potential.py` imports its factors from `units`, not `bridge`. `torch_potentials/__init__` then imports
   `CGSchNetPotential` eagerly again and drops its `__getattr__`; CLAUDE.md's Torch-potentials and Project-shape
   bullets lose the lazy-name sentences. `test_cgschnet_potential_imports_before_torch_potentials` keeps passing.

### X2. CGSchNetCheckpoint for the engine and the potential (sonnet + review) — code — **done**

- **Touches:**
  - `src/md_simulations/cgschnet/potential.py` (new class; `from_config` 225-291)
  - `src/md_simulations/cgschnet/engine.py` (`simulate` 259-310, `mlcg_time_units` 30)
  - `tests/torch_potentials/test_cgschnet_potential.py`, `tests/test_cgschnet.py`
- **Check:** `.venv/bin/pytest -q tests/torch_potentials/test_cgschnet_potential.py tests/test_cgschnet.py
  tests/torch_potentials/test_cgschnet_regression.py tests/torch_potentials/test_cgschnet_mlcg.py`
- **Done:**
  - The engine and `from_config` hold no `torch.load`.
  - A fake checkpoint fixture (`torch.save` of a fake `SumOut` and two configurations) tests replica bounds,
    tiling with independent deep copies, `priors_only`, and the energy unit.
- **Risks:**
  - The engine loads the model onto `cfg.device` and the potential onto the CPU (OOM note, l. 241) →
    `model_device` is passed explicitly by each caller.
  - Tiling past the available configurations must still deep-copy each one → `test_initial_tiles_independent_copies`.
  - The regression test against real mlcg output must not move → `test_cgschnet_regression`.
- **Stop if:** the class needs mlcg at import time. It must stay torch-only.

1. The class as in the Brief. `energy_to_kjmol` and `kb` come from `units`.
2. `from_config` becomes `load` followed by the permutation and pruning it does today.
3. `CGSchNetEngine.simulate` uses `ckpt.model`, `ckpt.initial(cfg.n_replicas)` and `units.kb(ckpt.energy_unit)`.

### X3. prep starts from the checkpoint; datasets follow the model unit (sonnet + review) — code — **done**

- **Touches:**
  - `src/md_simulations/cgschnet/dataset_io.py` (`prior_forces_from_config` 21-84, `write_h5` 87-117,
    `cg_embeddings` 120-153)
  - `src/md_simulations/cgschnet/dataset.py` (210, 340-380)
  - `tests/test_cgschnet_dataset.py`
- **Read:** Decision 2; Finding 13.
- **Check:** `.venv/bin/pytest -q tests/test_cgschnet_dataset.py tests/test_cgschnet_finetune.py`
- **Done:**
  - For a fake kJ/mol checkpoint, `cg_forces.npy`, the prior forces and `cg_delta_forces` are all in kJ/mol/Å, and
    the h5 group has `energy_unit == "kJ/mol"`.
  - For kcal, the output matches today's byte for byte (`test_written_h5_loads_through_mlcg`).
  - prep honours `replica`.
- **Risks:**
  - A kJ model's prior forces were scaled by 4.184 → `test_kj_model_prior_forces`.
  - Without `--cgschnet-config` the dataset stays in kcal and the attribute is `"kcal/mol"` →
    `test_default_unit_kcal`.
  - mlcg's `h5_dataset` must still load the file with the extra attribute → `test_written_h5_loads_through_mlcg`.

1. `prior_forces_from_config(...)` loads the checkpoint, uses `terms(priors_only=True)` and `template()`, and passes
   `energy_to_kjmol=units.energy_to_kjmol(ckpt.energy_unit)` to `CGSchNetPotential`. It returns forces in
   `<model unit>/Å`: kJ/mol/nm × (1 / `energy_to_kjmol`) / `NM_TO_ANG`.
2. `build_dataset` converts MD forces with the same factor (replacing `KJNM_TO_KCALA` at line 210).
3. `write_h5(..., energy_unit: str = "kcal/mol")` sets `group.attrs["energy_unit"]`. Log messages name the unit.
4. `cg_embeddings` reads `ckpt.configurations`.

## Z. Close

### Z2. Docs and CLAUDE.md match the tree (haiku) — code — **done**

- **Touches:** CLAUDE.md, `docs/engines.md`, `docs/cli.md`, `docs/potentials.md`, `docs/index.md`
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q` and the Goal's
  `git grep` lines.
- **Done:**
  - CLAUDE.md's Project shape names `run_layout.py`, `units.py`, `core/system.py`, `core/remd/`,
    `cgschnet/`, `engines/constraints.py`, `run_tracked` and `input_paths()`.
  - The Goal's checks all pass.

1. Update the bullets that the earlier tickets did not already change. Add `run_facts.json` and the h5
   `energy_unit` attribute to the docs.

## Breaking changes

| What | Before | After | Migration |
|---|---|---|---|
| kJ/mol CGSchNet datasets | forces mixed kcal and wrong-scaled kJ | all in kJ/mol/Å, `energy_unit` attribute | rebuild kJ datasets; kcal datasets are unchanged |
| `cgschnet_dataset --data-root` | defaulted to `data` | resolved by precedence; error if none | pass `--data-root`, set `MD_DATA_ROOT`, or use a workspace |
| `engines.base.run_config`, `OUTPUT_FILES`, `core.equilibration` | public | `tracking.run_config`; `RunLayout.outputs()`; deleted | update imports (the lab repo imports neither name) |
| CGSchNet module paths | `engines.cgschnet`, `torch_potentials.cgschnet`, `prep.cgschnet_*`, `prep.cg_topology`, `prep.priors_merge`, `cli.cgschnet_priors_cli` | `md_simulations.cgschnet.*` | update imports, in `../simulations` too (5 files, listed under Not verified); `torch_potentials.CGSchNetPotential` and every `md-sim` command and alias still work; run `uv sync` for the new script targets |
| REMD module paths | `core.remd`, `core.replica_exchange` | `core.remd.driver`, `core.remd.io`, `core.remd.exchange` | update imports; checkpoints are unchanged |
| `constrained_bond_parameters` | `sampling.resample_h_bonds` | `engines.constraints` (still re-exported from the old module) | none needed |
| CGSchNet recorded artifacts | `forces*.txt` (never existed) | `forces*.npy` | none |

## Not verified

- **The Check commands have not been dry-run**, beyond `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
  (clean) and `.venv/bin/pytest -q --collect-only` (497 tests) on this checkout at the base commit. The per-ticket
  `pytest` selections have not been run.
- **The lab repo does not import `run_config` or `OUTPUT_FILES`.** Checked on 2026-12-14:
  `git -C ../simulations grep -n 'run_config\|OUTPUT_FILES'` is empty. N1 re-runs it before moving the name.
- **The lab repo does import the moved CGSchNet modules.** Checked on 2026-12-14,
  `git -C ../simulations grep -nE 'md_simulations\.(prep|engines|torch_potentials)\.c'` names
  `configs/training/trpcage-cgschnet-finetune-330K{,-a30}.yaml` (the `class_path`
  `md_simulations.prep.cgschnet_finetune.PretrainedSchNet`), `scripts/assemble_cgschnet_h5.py` (`prep.cg_topology`,
  `prep.cgschnet_priors`), `scripts/map_cg_forces.py` (`prep.cg_topology`, `prep.cgschnet_dataset`),
  `scripts/plot_many_peptides_force_correlation.py` (`prep.cg_topology`) and `scripts/distill_eam.py`
  (`torch_potentials.cgschnet`, plus a docstring mention). I1 re-runs the grep and fixes them in `../simulations`.
- **The lab repo's own tests for those scripts have not been run**, so I1's lab-side commit is checked by import
  only.
- **Umbrella has no test today** (Q2 adds one). A water-box window on the Reference platform may be too slow for
  the smoke budget. If it is, Q2 tests in vacuum.
