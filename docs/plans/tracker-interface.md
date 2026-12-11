# A Tracker interface: CSV in the package, Beamtime in the lab repo

Base commit `e585713` (md-simulations), `0813b19` (simulations), branch `main` in both. Proposed 2026-12-10,
based on the user's request to keep md-simulations lean, a survey of every beamtime call in both repos, and an
interview (the user chose entry points plus a lab package, a long CSV layout, a hard config rename, 140k tickets).
Breaking changes are allowed; they are listed in [Breaking changes](#breaking-changes).

Run a ticket with `/run-ticket docs/plans/tracker-interface.md <ID>` in a fresh session started in md-simulations;
review tickets marked `+ review` with `/review-ticket docs/plans/tracker-interface.md <ID>` on a stronger model.
`ticket.py status docs/plans/tracker-interface.md` shows what's done and what's next.

## Goal

- **Done means:** md-simulations neither depends on nor imports beamtime. Every run is logged through a small
  `Tracker` interface, and its default, `CsvTracker`, writes `<output_dir>/tracking/<run>/` with `metrics.csv` and
  `run.json`. The lab repo `simulations` holds the only Beamtime code: a `BeamtimeTracker` registered under the
  `md_simulations.trackers` entry point and chosen by `tracker: beamtime` in its `md-workspace.yaml`. Its runs keep
  landing in `beamtime/` as group -> run, and REMD resumes continue the same runs.
- **Confirmed by:** in md-simulations, `git grep -n -i beamtime -- src pyproject.toml` returns nothing, and
  `.venv/bin/ruff check . && .venv/bin/pytest -q` passes. In simulations, `.venv/bin/pytest -q` passes,
  `.venv/bin/md-sim config ls` shows no `INVALID` line, and a smoke `md-sim run` of a 10-step config into
  `$TMPDIR` creates a Beamtime run.
- **Out of scope:** capturing stdout in the CSV tracker (Beamtime did this for GROMACS), a run listing or viewer
  in md-simulations, migrating existing Beamtime logs, and trackers other than CSV and Beamtime (W&B and the like).

## Findings

| # | Finding | Root cause | Evidence | Ticket |
|---|---|---|---|---|
| 1 | `simulate` cannot be installed or imported without beamtime | `src/md_simulations/core/tracking.py` imports beamtime at module scope and also holds `degrees_of_freedom`/`kinetic_temperature`, which `remd.py` and `summary.py` need | code | T2, T4, T7 |
| 2 | The engines use only `log`, `event`, `artifact`, `finish(status=)`, `id`, `name` and the context manager | the API surface is small enough for an ABC | code (`git grep "run\.\|runs\["`) | T1 |
| 3 | REMD checkpoints store `run_ids` and resume them with beamtime's `continue_run`/`guard`/`settle` | `src/md_simulations/core/tracking.py` `resume_replica_runs` | code | T1, T4, L1 |
| 4 | `sampling/equilibrate_h_bonds.py` calls `beamtime.init` directly | `start_equilibration_run` (l. 172–202) | code | T6 |
| 5 | 48 lab configs carry `beamtime:`; `slurm/equilibrate-h-bonds.sh` passes `--beamtime-group`/`--no-beamtime` | the config key and the flags are beamtime-named | real data (`git grep`) | T3, T6, L2 |
| 6 | `Workspace.run_store` is never read in `src/` | the store path is beamtime's own (`simulations/beamtime.yaml`) | code | T5 |
| 7 | simulations has no `[build-system]`, so it is not installed and cannot declare entry points | an application project, until now | code | L1 |

## Brief

- **The interface** (T1): `src/md_simulations/tracking.py`, stdlib only and importable on a core install.
  - `TrackedRun(ABC)` has `id`, `name`, `log(values, *, step)`, `event(message, **fields)`, `artifact(path)` and
    `finish(status="finished")`. Its context manager finishes with `"failed"` on an exception and with
    `"finished"` otherwise.
  - `Tracker(ABC)` has `start`, `start_group` and `resume_group` (signatures in T1).
  - `record_outputs(run, paths)` skips missing files.
  - `load_tracker(name)` returns `CsvTracker()` for `"csv"` and otherwise loads the `md_simulations.trackers`
    entry point of that name.
- **CSV layout** (T1): `<root>/tracking/<name>/metrics.csv` has the header `step,key,value`, one row per value.
  `run.json` holds `{id, name, group, tags, config, status, started, finished, artifacts, events}`, rewritten
  atomically on every change of state. The `root` is the simulation's `output_dir`.
- **Physics helpers** (T2): `degrees_of_freedom` and `kinetic_temperature` move to `core/thermo.py`. The OpenMM
  reporter becomes `TrackerReporter` in `core/reporters.py`.
- **Config** (T3): `beamtime: BeamtimeConfig` becomes `tracking: TrackingConfig`, with the same `group`/`name`
  fields and the properties `tracking_group`/`tracking_name`. The old key is rejected, not aliased.
- **Engines** (T4): `Engine.__init__(config, data_root, logger, resume=False, *, tracker: Tracker | None = None)`
  falls back to `CsvTracker()`. `core/tracking.py` is deleted. The checkpoint key stays `run_ids`, and resume
  hands those ids to `tracker.resume_group`.
- **Selection** (T5): `Workspace.tracker: str = "csv"` replaces `run_store`. `md-sim run --tracker NAME`
  overrides it. Without a workspace the tracker is `csv`.
- **Lab** (L1, L2): `simulations/src/simulations_tracking/beamtime.py` holds `BeamtimeTracker` and `BeamtimeRun`,
  ported from today's `src/md_simulations/core/tracking.py`. It is registered as
  `[project.entry-points."md_simulations.trackers"] beamtime = "simulations_tracking.beamtime:BeamtimeTracker"`,
  and the exact beamtime pin moves there.

Done, for every ticket: its Done line holds; its Check passes; `docs/` says what the code does; its heading is marked
done in the ticket's own commit.

## How to execute

1. **Checks:**
   - In md-simulations, run `.venv/bin/ruff check . && .venv/bin/ruff format --check .` and `.venv/bin/pytest -q
     <tests named in the ticket>` while working.
   - Before committing, run the full `.venv/bin/pytest -q`, which takes a few minutes on CPU.
   - In simulations, run `.venv/bin/ruff check src tests` and `.venv/bin/pytest -q` (from L1 on).
   - Call the venv binaries directly, never `uv run`.
2. **Locks:** the sandbox cannot run `uv sync`/`uv lock`. A ticket that edits a `pyproject.toml` (T7, L1) stops
   after its code is written and asks the user to run `uv lock` and `uv sync` in that repo. It then runs its Check
   and commits `uv.lock` with the rest. T7 and L1 therefore run one after the other, never in parallel.
3. **Two repos:**
   - A ticket under L commits its changes in `../simulations` with the subject `<ID>: …`.
   - It then commits only this plan's done marker in md-simulations, with the same subject.
   - Edit files in simulations with the Edit/Write tools and run its git with `git -C
     /remote/gpu04/hummerich/projects/simulations …`.
   - Stage by name. Never stage the user's uncommitted files there (see "Not verified").
4. **Rules:**
   - Follow the shared style (keyword-only constructors, `:param` docstrings, no section comments).
   - `md_simulations.tracking`, `config`, `workspace`, `preflight` and `cli` import no third-party module at module
     scope; `tests/test_packaging.py` pins this.
   - No test may write outside `tmp_path`.
5. **Spec:** `docs/cli.md`, `docs/analysis.md` and `docs/agents.md` describe tracking. A ticket that changes a
   behaviour they describe updates them in the same commit. The broad rewrite is Y1.
6. **Ticket budget:** 140k tokens per session. Split a ticket that would exceed it.
7. **Recording:** one commit per ticket, with the subject `<ID>: <what changed>`, which also appends ` — **done**`
   to the ticket's heading.

## Order

```
T1 ─ T2 ─ T3 ─ T4 ─ T5 ─ T6 ─ T7 ─ L1 ─ L2 ─ Y1
```

The tickets run in this order: T1 T2 T3 T4 T5 T6 T7 L1 L2 Y1. T3 renames the config key, so from T3 until L2 the
lab configs do not validate. Do not submit lab jobs between them.

## Decisions taken; say if you want otherwise

1. **Discovery by entry point** (your decision): the lab package registers `md_simulations.trackers: beamtime`, and
   the workspace names it. Rejected: an import path in `md-workspace.yaml` (mutates `sys.path`), a third repo (one
   more thing to version).
2. **Long CSV, one directory per run beside the outputs** (your decision): `step,key,value` never needs a header
   rewrite when keys vary. Rejected: wide CSV (brittle), a central store (needs a path without a workspace).
3. **Hard config rename** (your decision): `tracking:`, with `beamtime:` rejected and the lab configs migrated in
   L2. Rejected: a deprecated alias (keeps a beamtime word in the schema).
4. **`csv` is built in, not an entry point** (proposed, confirmed): `load_tracker("csv")` needs no reinstall and always
   works on a bare checkout. Rejected: registering it in this package's own entry points (a stale install would
   break the default).
5. **`--tracker` on `md-sim run`** (proposed, confirmed): it lets a smoke test in the lab repo run with `--tracker csv`
   without writing into `beamtime/`. Precedence is flag > workspace > `csv`.
6. **The checkpoint key stays `run_ids`** (proposed, confirmed): existing REMD checkpoints still resume under
   `BeamtimeTracker`. Under `CsvTracker` an unknown id starts a new run, as beamtime does today on `LookupError`.
7. **`run_store` leaves the workspace** (proposed, confirmed): nothing in `src/` reads it, and beamtime reads its own
   `beamtime.yaml`. `Workspace` is `extra="forbid"`, so L2 removes the key from the lab's `md-workspace.yaml`.
8. **No stdout capture in `CsvTracker`** (proposed, confirmed): md-sim already logs to the output dir through `setup_logger`.
   GROMACS output captured by Beamtime is a lab feature.

## T. md-simulations

### T1. The Tracker interface and the CSV tracker (sonnet + review) — code — **done**

- **Touches:** new `src/md_simulations/tracking.py`, new `tests/test_csv_tracker.py`, `tests/test_packaging.py`
  (`FORBIDDEN` 17, add `md_simulations.tracking` to the core-only modules).
- **Read:** `src/md_simulations/core/tracking.py` (whole, 130 lines: the behaviour to match);
  `src/md_simulations/engines/base.py` `run_replica_exchange` 159–206.
- **Check:** `.venv/bin/pytest -q tests/test_csv_tracker.py tests/test_packaging.py`; `.venv/bin/ruff check .`.
- **Done:** every method of the CSV tracker has a test; `import md_simulations.tracking` loads no third-party
  module; nothing outside this new module changes.
- **Risks:**
  - A resume after a kill keeps no row with `step > step`, and a new attempt's rows follow
    (`test_resume_truncates_after_checkpoint`).
  - A value that is not a float is rejected with `TypeError` before anything is written
    (`test_log_rejects_non_numbers`).
  - `load_tracker("nope")` raises `ValueError` naming the installed trackers (`test_unknown_tracker`).
  - The context manager marks the run failed on an exception and re-raises (`test_failed_run`).
- **Stop if:** a method the engines need is missing from Brief / Finding 2.

1. `class TrackedRun(ABC)`. The abstract members are the property `id: str`, the property `name: str`,
   `log(self, values: dict[str, float], *, step: int) -> None`, `event(self, message: str, **fields: object) ->
   None`, `artifact(self, path: Path) -> None` and `finish(self, status: Literal["finished", "failed"] =
   "finished") -> None`. `__enter__` returns `self`. `__exit__` calls `finish("failed" if exc else "finished")`
   and does not suppress the exception.
2. `class Tracker(ABC)` has three methods, each keyword-only:
   - `start(*, root: Path, group: str, name: str, tags: list[str], config: dict) -> TrackedRun`.
   - `start_group(*, root, group, names: list[str], tags, configs: list[dict]) -> list[TrackedRun]`, which
     produces one run per name, all in the group `group/<name of the set>` as the caller passes it.
   - `resume_group(*, root, group, names, ids: list[str], tags, configs, step: int) -> list[TrackedRun]`, which
     continues each id. An unknown id starts a new run under its name. Rows logged after `step` are dropped.
3. `CsvTracker(Tracker)` and `CsvRun(TrackedRun)`:
   - The run directory is `root / "tracking" / name`, `id` is `uuid4().hex`, and `group` is stored in `run.json`
     only.
   - `log` appends `step,key,value` rows with `csv.writer` and flushes.
   - `event` appends `{step: None, message, fields, time}` to `run.json["events"]`.
   - `artifact` appends `str(path.resolve())`.
   - Every `run.json` write goes through a temp file and `os.replace`.
   - Resume finds the directory whose `run.json` has that id, rewrites `metrics.csv` without the rows where
     `step > step`, and sets `status` back to `"running"`.
4. `record_outputs(run, paths)` is moved verbatim from `src/md_simulations/core/tracking.py` (skips missing paths).
   `load_tracker(name: str) -> Tracker` uses `importlib.metadata.entry_points(group="md_simulations.trackers")`.
   An entry point must load a `Tracker` subclass, which is instantiated with no arguments.

### T2. Move the physics helpers out of tracking (haiku) — code — **done**

- **Touches:** new `src/md_simulations/core/thermo.py`; `src/md_simulations/core/tracking.py`
  (`kinetic_temperature` 69–72, `degrees_of_freedom` 82–96 moved out, `_R` 14); `src/md_simulations/core/remd.py`
  (import 46); `src/md_simulations/core/summary.py` (import 10); `src/md_simulations/core/freezing.py` (docstring
  67); `tests/test_freezing.py` (import 9); `tests/test_tracking.py` (import 13).
- **Check:** `.venv/bin/pytest -q tests/test_freezing.py tests/test_tracking.py tests/test_replica_exchange.py
  -k "not canonical"`; `.venv/bin/ruff check .`.
- **Done:** `core/thermo.py` holds both functions and `_R`, and every caller imports them from there.
  `core/tracking.py` imports `degrees_of_freedom` from `thermo` for its reporter. Behaviour is unchanged.
- **Risks:** a circular import between `core.tracking` and `core.thermo` → the Check's tests import both.

A behaviour-preserving move, so T4 can delete `core/tracking.py` without touching physics code.

### T3. Rename the config block to `tracking:` (sonnet) — code — **done**

- **Touches:** `src/md_simulations/config/base.py` (`BeamtimeConfig` 8–13, field 131, `beamtime_group`/
  `beamtime_name` 164–172); `src/md_simulations/config/__init__.py` (6, 21); `src/md_simulations/cli/config_cmds.py`
  (190–191); `src/md_simulations/mcp_server.py` (44); `src/md_simulations/core/tracking.py` and
  `src/md_simulations/sampling/equilibrate_h_bonds.py` (the `config.beamtime_*` reads only); `tests/test_cli.py`
  (343–351); `tests/test_tracking.py` (`test_beamtime_location_defaults` 68–77).
- **Check:** `.venv/bin/pytest -q tests/test_cli.py tests/test_config.py tests/test_tracking.py
  tests/test_mcp_server.py`; `.venv/bin/ruff check .`.
- **Done:** `TrackingConfig`, `tracking_group` and `tracking_name` replace the beamtime names, and
  `config describe --json` reports `tracking_group`/`tracking_name`. A config with a `beamtime:` key fails
  validation (`test_beamtime_key_rejected` in `tests/test_config.py`).
- **Risks:** the config models are not `extra="forbid"` everywhere, so an old key might be silently ignored →
  `test_beamtime_key_rejected` must fail before the fix if needed. Add a `model_validator(mode="before")` that
  raises `ValueError("the beamtime: block is now tracking:")` when a `beamtime` key is present.

### T4. Engines log through a Tracker (sonnet + review) — code — **done**

- **Touches:**
  - `src/md_simulations/engines/base.py` (imports 10, 28–34; `Engine.__init__` 65–71; `run` 87–99; `simulate`
    102 and the reporter 144; `run_replica_exchange` 159–206).
  - `src/md_simulations/engines/__init__.py` (`build_engine` 19–55: a new `tracker` keyword passed through).
  - `src/md_simulations/engines/cgschnet.py` (imports 16, 20; writer `runs` 114, 191; `run` 211–236; `simulate`
    238).
  - `src/md_simulations/engines/gromacs_native.py` (7, `run` 49–64).
  - `src/md_simulations/core/remd.py` (import 33, `runs: list[Run]` 229, `_log_runs` 483–505).
  - `src/md_simulations/core/reporters.py` (new `TrackerReporter`).
  - `src/md_simulations/core/tracking.py` (deleted).
  - Tests: `tests/conftest.py` (`beamtime_logdir` 63–68 removed), `tests/test_tracking.py` (rewritten against
    `CsvTracker`), `tests/test_replica_exchange.py` (imports 11–12, `test_remd_smoke` 297–313,
    `test_resume_matches_a_straight_run` 345–384).
- **Read:** `src/md_simulations/core/tracking.py` (whole, before deleting it).
- **Check:** `.venv/bin/pytest -q tests/test_tracking.py tests/test_replica_exchange.py tests/test_engines.py
  tests/test_cgschnet.py tests/test_packaging.py`; then the full suite.
- **Done:** `git grep -n beamtime -- src/md_simulations/core src/md_simulations/engines tests` returns nothing.
  The four tracking tests and the two REMD tests assert the same facts as before on `tracking/<name>/`: one
  finished run, a failed run on an exception, replica groups `r00…`, three `T…K` runs, and a resume that
  continues rather than adds runs.
- **Risks:**
  - A resumed REMD run must log exactly the straight run's steps (`test_resume_matches_a_straight_run`).
  - The engine fails before a run is opened → no stray `tracking/` directory, and the exception propagates
    (`test_failed_simulation_marks_run_failed`).
  - CGSchNet `n_replicas == 1` uses `start`, not `start_group` (`test_cgschnet_writer_logs_each_replica`).
- **Stop if:** the REMD resume needs more from the tracker than `resume_group` gives.

1. `start_run(config, output_dir)` becomes `tracker.start(root=output_dir, group=config.tracking_group,
   name=config.tracking_name, tags=[config.engine], config=run_config(config, output_dir))`. `run_config` moves
   into `engines/base.py` as a module function.
2. Replica sets and REMD call `start_group(group=f"{config.tracking_group}/{config.tracking_name}", ...)` with
   `configs[i] = run_config(...) | {"replica_index": i}`. A resume calls `resume_group(..., ids=state["run_ids"],
   step=state["step"])`.
3. `TrackerReporter(*, run: TrackedRun, report_interval: int)` is `BeamtimeReporter` with the type renamed.

### T5. Choose the tracker from the workspace or `--tracker` (sonnet) — code — **done**

- **Touches:** `src/md_simulations/workspace.py` (`run_store` 60 and `resolved_run_store` 76–78 removed, `tracker:
  str = "csv"` added); `src/md_simulations/cli/main.py` (`_execute_run` 56–103, the `run` parser 242–255);
  `tests/test_workspace.py` (79–88); `tests/test_cli.py`.
- **Check:** `.venv/bin/pytest -q tests/test_workspace.py tests/test_cli.py tests/test_preflight.py`;
  `.venv/bin/ruff check .`.
- **Done:**
  - `md-sim run --tracker csv` runs the argon config into `tmp_path` with a `tracking/` directory.
  - In a workspace with `tracker: nope`, `md-sim run` exits 1 with the `load_tracker` message.
  - A `run_store:` key in `md-workspace.yaml` fails as an unknown key.
- **Risks:**
  - `$MD_WORKSPACE` in the user's shell leaks into the tests → each test `monkeypatch.delenv("MD_WORKSPACE",
    raising=False)`.
  - `load_workspace` raising `WorkspaceError` when there is no workspace must mean `csv`, not a failure
    (`test_run_without_workspace_uses_csv`).

`_execute_run` resolves the name in this order: `args.tracker`, then `load_workspace().tracker`, then `"csv"`. It
calls `load_tracker` inside the existing deferred-import `try` and passes `tracker=` to `build_engine`.

### T6. `equilibrate_h_bonds` logs through a Tracker (sonnet) — code — **done**

- **Touches:** `src/md_simulations/sampling/equilibrate_h_bonds.py` (`start_equilibration_run` 172–202, flags
  252–266, `main` 333–384); `tests/test_equilibrate_h_bonds.py`.
- **Check:** `.venv/bin/pytest -q tests/test_equilibrate_h_bonds.py`; `.venv/bin/ruff check .`.
- **Done:**
  - `--beamtime-group`, `--beamtime-name` and `--no-beamtime` become `--tracking-group`, `--tracking-name` and
    `--no-tracking`, and `--tracker NAME` is added (same precedence as T5).
  - The run's root is `args.out.parent`.
  - `run.event(...)` and `record_outputs` behave as before.
  - No `import beamtime` is left.
- **Risks:** `--no-tracking` must open no run and create no `tracking/` directory
  (`test_no_tracking_writes_nothing`).

### T7. Drop beamtime from the package (haiku) — code — **done**

- **Touches:** `pyproject.toml` (`simulate` 22–23, dev group 93); `src/md_simulations/_extras.py` (7);
  `src/md_simulations/torch_potentials/build.py` (comment 73); `tests/test_packaging.py` (docstring 3, 119, 132);
  `tests/test_cli.py` (126, 480–483); `tests/test_mcp_server.py` (248); `README.md` (20); `uv.lock`.
- **Check:** after the user's `uv lock && uv sync --extra simulate`, run `.venv/bin/pytest -q` and `git grep -n -i
  beamtime -- src pyproject.toml`.
- **Done:** `git grep -n -i beamtime -- src pyproject.toml src/md_simulations/config/base.py` is empty (base.py is
  excluded on purpose: the rejection of the old `beamtime:` key must name that key to be actionable, as T3 wrote it);
  `uv.lock` has no `beamtime` package; the full suite passes in a synced venv, which is not verified here because
  no beamtime-free venv exists (the main checkout's venv is in use by running slurm jobs).
  `beamtime` stays in the forbidden-import lists of the tests as a guard.
- **Stop if:** after editing `pyproject.toml`, ask the user to run `uv lock` and `uv sync --extra simulate` in
  md-simulations and wait (How to execute 2).

## L. simulations (the lab repo)

### L1. `BeamtimeTracker` in a lab package (sonnet + review) — code — **done**

- **Touches:** (all in the simulations repo) `pyproject.toml` (add
  `[build-system]` hatchling, the `src/simulations_tracking` package, the entry point, `beamtime>=0.3.0` in
  `dependencies`, `pytest` in the dev group); new `src/simulations_tracking/__init__.py`, new
  `src/simulations_tracking/beamtime.py`, new `tests/conftest.py`, new `tests/test_beamtime_tracker.py`; `uv.lock`.
- **Read:** `git -C /remote/gpu04/hummerich/projects/md-simulations show e585713:src/md_simulations/core/tracking.py`
  and `…:tests/test_tracking.py`, `…:tests/test_replica_exchange.py` 345–384 (the beamtime behaviour to keep).
- **Check:** after the user's `uv lock && uv sync`, run `.venv/bin/pytest -q` and `.venv/bin/ruff check src tests`
  in simulations.
- **Done:**
  - `load_tracker("beamtime")` returns a `BeamtimeTracker`.
  - The ported tests pass against a `BEAMTIME_LOGDIR` in `tmp_path`: one finished run in group `argon`, a failed
    run, a replica group, and an REMD kill-and-resume with two attempts per run.
- **Risks:**
  - `start` must go through `beamtime.init`, which captures output, while the groups use `new_run` (one live
    `init` per process) → `test_replica_runs_form_a_group`.
  - Resume uses `continue_run` plus `guard("resume", settle, step + 1)`, and an unknown id falls back to `new_run`
    → `test_resume_unknown_id_starts_new`.
  - The tests import md-simulations engines, which need the `simulate` extra; the lab already has it.
- **Stop if:** the simulations working tree still has uncommitted changes to `pyproject.toml` (see "Not
  verified"); ask the user first.

`BeamtimeRun(TrackedRun)` wraps `beamtime.sdk.run.Run` and delegates `log`, `event`, `artifact(path, kind=suffix,
copy=False)` and `finish`. Its `id` and `name` come from the wrapped run.

### L2. Migrate the lab configs, workspace and job script (haiku) — code — **done**

- **Touches:** (all in the simulations repo) `configs/*.yaml` and `configs/templates/*.yaml` (the 48 `beamtime:` blocks
  become `tracking:`); `md-workspace.yaml` (`run_store: beamtime` becomes `tracker: beamtime`);
  `slurm/equilibrate-h-bonds.sh` (41–44, 186, 232, 254–255: `BEAMTIME_GROUP` becomes `TRACKING_GROUP`,
  `NO_BEAMTIME` becomes `NO_TRACKING`, and the flags follow T6); `CLAUDE.md`; `README.md`.
- **Check:** `.venv/bin/md-sim config ls` in simulations; `.venv/bin/md-sim check-job
  slurm/equilibrate-h-bonds.sh`; `git -C /remote/gpu04/hummerich/projects/simulations grep -n "^beamtime:" --
  configs`.
- **Done:**
  - `config ls` shows no `INVALID` line, and the grep is empty.
  - A 10-step smoke run of `configs/ala2-amber14-implicit-330K-r1.yaml` with `--data-root "$TMPDIR/smoke"` and
    `num_steps` overridden in a scratch copy creates a Beamtime run.
  - The same run with `--tracker csv` creates `tracking/`.
- **Risks:** untracked configs (the six `ala2-remdms-*` and `cln-…-h0*` files) also carry the key → rename them in
  place but do not stage them; say so in the handover.

## Y. Close

### Y1. Docs and instructions (sonnet) — code — **done**

- **Touches:** `docs/cli.md` (24–26, 46, 98), `docs/analysis.md` (129–142), `docs/agents.md` (53), `CLAUDE.md`
  (the import-rule and extras bullets, Project shape: `core/` and `Every engine's run()`), `README.md`.
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check . && .venv/bin/pytest -q`; `git grep -n -i
  beamtime -- src pyproject.toml docs/cli.md docs/agents.md CLAUDE.md`.
- **Done:**
  - Every Goal check passes.
  - The docs describe `Tracker`, `CsvTracker`, the `tracking/` layout, `--tracker` and the `md_simulations.trackers`
    entry point.
  - The remaining beamtime mentions are historical (`docs/mlcg-0.3.0-upgrade.md`) or name the lab's plugin as an
    example.

## Breaking changes

| What | Before | After | Migration |
|---|---|---|---|
| Config key | `beamtime: {group, name}` | `tracking: {group, name}` | L2 rewrites the lab configs |
| Config properties | `beamtime_group`, `beamtime_name` | `tracking_group`, `tracking_name` | rename at call sites |
| `config describe --json` | `beamtime_group/name` | `tracking_group/name` | consumers read the new keys |
| Workspace | `run_store:` | `tracker:` (default `csv`) | L2 |
| `simulate` extra | installs beamtime | does not | a lab installs its tracker package |
| Default run log | Beamtime run in the run store | `<output_dir>/tracking/<run>/` | set `tracker: beamtime` |
| `md-sim-equilibrate-hbonds` | `--beamtime-group/-name`, `--no-beamtime` | `--tracking-group/-name`, `--no-tracking`, `--tracker` | L2 updates the slurm script |
| `md_simulations.core.tracking` | module | removed; `md_simulations.tracking` + `core.thermo` | import from the new homes |

## Not verified

- The simulations checkout has uncommitted changes to `CLAUDE.md`, `pyproject.toml`,
  `sites/hd-gpu-cluster.yaml` and a slurm script, and has untracked configs. L1 and L2 edit two of those files.
- That hatchling picks up `src/simulations_tracking` with `[tool.hatch.build.targets.wheel] packages = [...]` in a
  project that has `configs/`, `data/` and `beamtime/` beside it. L1 checks the wheel's contents after `uv sync`.
- That beamtime's `init` keeps capturing GROMACS output when it is reached through `BeamtimeTracker.start`. L1
  checks this by hand, not in a test.
- Whether any other consumer (split-flows, descriptor-fields) reads `beamtime_group` or `md_simulations.core.tracking`.
  T3 and T4 start with `git grep` in the sibling repos.
