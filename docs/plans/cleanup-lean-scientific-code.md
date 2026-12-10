# Cleanup: lean, debuggable scientific code

Base commit `1250b6e` ("Add graphed and compiled force paths to CGSchNetPotential"), branch `main`.
Proposed 2026-12-10, based on a measured audit of the tree (16,141 src lines / 3,738 docstring lines
/ 9,400 unlinted test lines) and `docs/mlcg-0.3.0-upgrade.md`. **Every line number below is against
that commit.** Verify before starting with `git log --oneline -1`; if the tree has moved on, refresh
the numbers in the pending tickets.

Breaking changes to the public API are **allowed**; the user migrates the three consumer repos by
hand. They are listed in [Breaking changes](#breaking-changes).

Run a ticket with `/run-ticket docs/plans/cleanup-lean-scientific-code.md <ID>` in a fresh session;
review tickets marked `+ review` with `/review-ticket` on a stronger model. `ticket.py status`
shows what's done and what's next.

**On the IDs:** `C1`–`C3`, `D1`–`D2`, `P1`–`P2`, `S1`–`S4` and `W1`–`W3` are already commit
subjects in this repository's history (the November split plan), so this plan's C and D tickets start
at `C4` and `D3`. Do not renumber them: `ticket.py status` finds a ticket's commit by subject and
would report an old commit as this plan's.

## Goal

- **Done means:** no module re-exports names through a hand-maintained lazy table; no function whose
  body is a single forward to another function in the same package; no constant defined in three
  files; `ruff` lints and formats the whole tree including `tests/`; **none of the project's own
  modules exceeds 700 lines** (vendored code excluded; `torch_potentials/cgschnet.py` stays at 810
  until the gated M1 lands, by design); `summary.py` reads config fields by name, not `getattr`;
  docstrings carry no `:return: None.` and no `:param` that restates its own annotation;
  `prep/olives.py` sits behind an explicit `_vendor/` boundary; no completed-migration plan in
  `docs/`; mlcg is pinned to 0.3.0 (torch 2.13, `pyg_lib`) and the CGSchNet regression tests
  pass on it (U1).
- **Confirmed by:** `ruff check . && ruff format --check .` clean with `tests/` no longer excluded
  and `I`/`UP`/`B` enabled; `.venv/bin/python -m pytest -q` still `314 passed, 23 skipped` (plus
  whatever a re-synced venv unskips); `rg -c ':return: None' src tests` → no output;
  `find src -name '*.py' -not -path '*_vendor*' | xargs wc -l | awk '$2!="total" && $1>700'` → empty
  (after M1); `rg -n 'getattr\(config' src/md_simulations/core/summary.py` → no output;
  `.venv/bin/python -c "import md_simulations, sys; print(sorted({'openmm','torch','mdtraj','ase','beamtime','tqdm'} & {m.split('.')[0] for m in sys.modules}))"`
  → `[]`; the docstring share of `src/` is under 15% (command in D5).
- **Out of scope:** the follow-ups the mlcg 0.3.0 upgrade (U1) enables beyond M1: an `optimize`
  field on the cgschnet config, the `optimize="auto"` benchmark, filing the `QuarticBonds` bug
  upstream (see `docs/mlcg-0.3.0-upgrade.md`); the `mlcg-tk` migration of
  `compute_statistics`/`fit_baseline_models`; any change to numerical results beyond U1's float32-level mlcg drift; a Sphinx docs site; edits to the three consumer
  repos (U1's matching pin in `simulations` and `split-flows-public` is the user's).

## Findings

| # | Finding | Root cause | Evidence | Ticket |
|---|---|---|---|---|
| 1 | 219 lines of import plumbing to maintain by hand | two copies of a `_LAZY` + `__getattr__` table, needed only because `md_simulations/__init__` eagerly re-exports torch-backed names | code | A1 A2 |
| 2 | `EXTRA_HINT` defined 3×, `_SIMULATE_MODULES` 2×, each with a comment saying it must match the others | no single home for extra-install guidance | code | A3 |
| 3 | 3 dicts keyed by the same verbs, sync enforced by a CLAUDE.md rule | `GROUPS`/`SUMMARIES`/`GROUP_SUMMARIES` split one table by column | code | B1 |
| 4 | 6 public functions whose whole body forwards to a sibling | `save_initial/final_structure`, the 4 `*_from_file` | code | B2 B3 |
| 5 | typed pydantic configs read with `getattr(config, "input_pdb", None)` ~12× + 3 bare `except: pass` | `summary.py` duck-types instead of asking the config | code | C4 |
| 6 | 23.2% of src lines are docstrings; 283 are `:return: None.` | shared style rule mandates `:param`/`:return:` unconditionally | reproduced | D3 D4 D5 D6 |
| 7 | 9,400 test lines neither linted nor formatted; the import order CLAUDE.md mandates is unenforced | `tests` in `[tool.ruff] exclude`; lint runs the default rule set only | reproduced | F1 |
| 8 | 1,181 vendored lines with **no entry point and no caller** — not in `GROUPS`, not in `[project.scripts]` | `prep/olives.py` dropped in and ruff-excluded | reproduced | V1 |
| 9 | 5 modules of 722–1,348 lines, each mixing fitting/analysis/plotting/CLI | growth without splitting | reproduced | E1 E2 E3 E4 |
| 10 | 994 lines of completed split plans + an empty untracked `src/md_simulations/slurm/` | November package/lab split left them | reproduced | F2 |
| 11 | ~120 lines of pyproject prose restating CLAUDE.md; 502-line README | rationale written in every place it is relevant | reproduced | R1 R2 |
| 12 | `force_mode`'s compile/cuda-graph paths + process-wide `scatter` patch are untested and superseded upstream | mlcg ≤0.2.0 lacked a capturable neighbour search | real data (`docs/mlcg-0.3.0-upgrade.md`) | M1 |
| 13 | mlcg pinned to `v0.2.0` (`b0162fe`); 0.3.0 forces torch 2.11 → 2.13 and torch-cluster → `pyg_lib` | upstream release, 7 Dec 2026 | real data (`docs/mlcg-0.3.0-upgrade.md`) | U1 |

## Brief

- **Import surface** (A1–A3): `md_simulations/__init__.py` becomes a docstring plus `__version__`;
  `core/__init__.py` and `torch_potentials/__init__.py` become plain eager re-exports with no
  `_LAZY`/`__getattr__`/`__dir__`. Callers inside the package import from submodules
  (`from md_simulations.core.integrators import create_integrator`). New invariant, replacing the
  old one: **`import md_simulations` pulls nothing third-party, and `md_simulations.config`,
  `.workspace`, `.preflight`, `.cli` stay free of openmm/torch** — but
  `md_simulations.torch_potentials` may now require torch, and `md_simulations.core` may require
  openmm. `md_simulations/_extras.py` is the one home for `EXTRA_HINT`, `CGSCHNET_EXTRA_HINT`,
  `SIMULATE_MODULES` and `reraise_missing_extra()`.
- **Shallow wrappers** (B1–B3): one `VERBS` table in `cli/_dispatch.py` keyed by verb, valued
  `(group, target, summary)`; `save_structure` is the only structure writer; the four `*_from_file`
  functions go and their four real counterparts accept `SimulationConfig | str | Path`.
- **Typing** (C4): each config class grows `summary_sections() -> dict[str, list[tuple[str, str]]]`;
  `src/md_simulations/core/summary.py` keeps `_render`, `_fmt_time`, `_nm`, `_now`, `_inspect_system` and loses all
  `getattr` probing.
- **Docstrings** (D3–D6): `claude-instructions/python-style.md` is amended first, then the tree is
  brought to it. One-line summary always; `:param`/`:return:` only where name plus annotation do not
  already say it; never `:return: None`.
- **Module splits** (E1–E4): behaviour-preserving moves only — no signature changes, no logic edits.
  Each split keeps the CLI `main()` where its entry point already points, or updates
  `[project.scripts]` and `GROUPS` in the same commit.
- **Left alone on purpose**: `preflight.py` (645) and `core/remd.py` (685) sit under the 700-line bar
  and each covers one concern, so this plan does not split them. `prep/_vendor/olives.py` is exempt
  from every size, lint and docstring rule.
- **Gated work** (E3, E4, U1, M1): needs a venv or an upstream bump that does not exist yet. Do not
  start one before its gate holds; see How to execute §6. U1 is the mlcg 0.3.0 upgrade itself; M1
  removes what it supersedes.

Done, for every ticket: its Done line holds; its Check passes; its heading is marked done in the
ticket's own commit.

## How to execute

1. **Checks:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`, then
   `.venv/bin/python -m pytest -q`. A subset: `.venv/bin/python -m pytest -q tests/test_cli.py`.
   Baseline at the base commit is **314 passed, 23 skipped in ~29s**, ruff clean — a ticket that
   changes those numbers must say why in its commit message.
2. **The venv cannot run everything.** No `torch`, `h5py`, `matplotlib` or `deeptime` is installed,
   so `tests/test_cgschnet_priors.py`, all of `tests/torch_potentials/` and 4 of
   `tests/test_cgschnet_dataset.py` are **skipped, not passing**. Never read a green run as
   verification of `prep/cgschnet_*`, `torch_potentials/*` or the dataset builder.
3. **Rules:** `uv sync`/`uv lock` run outside Claude Code — never from a ticket session. Call
   `.venv/bin/python` directly, not `uv run`. Do not touch `uv.lock`, `[tool.uv.sources]`, or
   anything under `data/` — except U1, which edits the mlcg source and commits a `uv.lock` the
   user regenerated (Decision 10). Imports grouped stdlib / third-party / internal (ruff `I` enforces it
   from F1 on). No file over ~550 lines.
4. **Behaviour is frozen.** This plan changes no numerical result and no file format. A ticket that
   finds it cannot proceed without changing behaviour stops and reports.
5. **Ticket budget:** 140k tokens per `/run-ticket` session. Split rather than overrun.
6. **Gates.** E3 and E4 need `uv sync --extra torch-potentials --extra cgschnet-dataset` to have been
   run outside Claude Code, so their tests execute; confirm with
   `.venv/bin/python -c "import torch, h5py"`. U1 needs the same, plus `import mlcg` and a data
   root (`MD_DATA_ROOT`) holding the trp-cage `_mlcg_raw` reference. M1 needs U1 done (its commit
   exists; `rg -n 'pyg_lib' pyproject.toml` matches) and the venv synced to the new lock. If the
   gate does not hold, stop.
7. **Recording:** one commit per ticket, subject `<ID>: <what changed>`, which also appends
   ` — **done**` to the ticket's heading.

## Order

```
F1 ─ F2 ─ A3 ─ A1 ─ A2 ─ B1 ─ B2 ─ B3 ─ C4 ─ V1 ─ E1 ─ E2 ─ D3 ─ D4 ─ D5 ─ D6 ─ R2 ─ R1 ─ Z1
                                                              gated: E3 ─ E4 ─ U1 ─ M1
```

Strictly sequential: almost every ticket edits either `pyproject.toml`, a package `__init__`, or
docstrings across many files, so parallel tickets would conflict. U1 runs after E3 and E4 (which
need only the current mlcg, so their splits are verified on the stack they were written against)
and before M1, which deletes what U1's mlcg supersedes. What's left runs in this order:
F1 F2 A3 A1 A2 B1 B2 B3 C4 V1 E1 E2 D3 D4 D5 D6 R2 R1 E3 E4 U1 M1 Z1

## Decisions taken; say if you want otherwise

1. **Relax the no-third-party-import invariant from the packages to the entry points** (proposed):
   `md_simulations.torch_potentials` may import torch and `md_simulations.core` may import openmm.
   Rejected: keeping both lazy tables, because they exist only to satisfy
   `md_simulations/__init__`'s own re-exports — which no consumer uses (`simulations`,
   `split-flows-public` and `descriptor-fields` all import `md_simulations.torch_potentials...`
   or deeper). What must stay clean is `md-sim config`/`check-job` on a core install, i.e.
   `config`, `workspace`, `preflight`, `cli`. `tests/test_packaging.py` is rewritten to pin the
   narrower invariant, and CLAUDE.md's bullet on it is rewritten in A2.
2. **Break the public API; consumers are migrated by hand** (your decision): no deprecation
   forwards, no re-export shims. Every break is listed in Breaking changes with its downstream call
   sites. Rejected: back-compat shims, because they are the shallow-wrapper pattern this plan
   removes.
3. **Amend the shared style rule, not just this project's** (your decision):
   `claude-instructions/python-style.md` is edited in D3 and applies to every project under
   `projects/`. Rejected: a local override in `md-simulations/CLAUDE.md`, which would leave two
   conventions.
4. **`olives.py` moves to `prep/_vendor/`, verbatim** (your decision): the boundary becomes visible
   in the path. It stays ruff-excluded and keeps its citation header. Rejected: moving it to the
   `simulations` repo, and deleting it — it has no caller, but it is cited work. **Note:** it has no
   entry point either, so nothing can call it today; V1 does not add one.
5. **Module splits are behaviour-preserving moves and nothing else** (proposed): no signature
   change, no logic edit, no docstring rewrite in the same ticket. The docstring pass (D4–D6) comes
   after, over the settled tree. Rejected: cleaning each module as it is split, because it makes the
   diff unreviewable.
6. **`force_mode` is neither tested nor deleted now** (your decision, from
   `docs/mlcg-0.3.0-upgrade.md`): mlcg 0.3.0's flash path supersedes it, its removal is M1, and M1
   is gated on the upgrade landing (U1). Rejected: writing tests for it (work thrown away in weeks) and
   deleting it now (would lose the only working acceleration before its replacement is installed).
7. **`cgschnet_priors.py`'s deprecated mlcg calls stay** (proposed): `compute_statistics` and
   `fit_baseline_models` are `@deprecated` upstream, but migrating to `mlcg-tk` is a behaviour
   change. E4's split makes that future change smaller; it does not make it.
8. **The README follows the `egnn-mol` shape** (your decision): badges, one-paragraph pitch, Install,
   two Quickstart snippets, Documentation, Development — ~70 lines, with the narrative moved to
   plain `docs/*.md` pages. Rejected: a Sphinx/Pages site, which is a separate project.
9. **The `simulate` install hint lives on `md_simulations.engines` only** (from the A1 review): an
   openmm-backed `core` submodule imported without openmm raises the plain
   `No module named 'openmm'`. A1 took step 5's fallback — the core hint test is gone,
   `test_engines_without_openmm_names_the_simulate_extra` still pins the engines hint, and
   `md-sim run` reaches the hint through its deferred `engines` import. Rejected: wrapping each core
   submodule's openmm import in `reraise_missing_extra`, which is the per-module plumbing A1
   removed.
10. **The mlcg 0.3.0 upgrade is ticket U1 of this plan** (added at the user's request on
    2026-12-10; it was out of scope before): pin, `pyg_lib` swap, pyg index and the pin comment in
    this repo only, with `uv lock`/`uv sync` run by the user outside Claude Code and the lock
    committed in U1. It is the one ticket allowed to touch `[tool.uv.sources]` and `uv.lock` (How to
    execute §3), and its only allowed numerical change is float32-level drift within the existing
    regression tolerances (§4). Follows the upgrade note's recommendations: target the `v0.3.0`
    tag on the `cu130` line (torch 2.13.0), and leave `force_mode` to M1, an `optimize` config
    field and the benchmark to later, and `mlcg-tk` alone (Decision 7). Rejected: keeping it a
    separate effort, which left M1 gated on nothing this plan could reach.
    **Update 2026-12-10:** upstream has no `v0.3.0` tag yet; the user chose to pin `main` at
    `31fc4e0` (untagged). U1 pins that commit and its comment says to swap in the `v0.3.0` tag's
    commit once upstream tags it.
11. **`optimize` becomes a `CGSchNetConfig` field, in a follow-up outside this plan** (accepted by
    the user on 2026-12-10; from the M1 review, M1 step 5): a `Literal` field passed through to mlcg's
    `optimize_for_inference`, defaulting to eager so every existing config and recorded run keeps
    its numbers, and opting in per config, which records the choice in Beamtime with the rest of
    the config. It lands only after the `optimize="auto"` benchmark (upgrade note, staging step 4)
    and a twice-differentiability check of the flash path, both of which stay out of scope here.
    Rejected: always-on, because it silently changes MD throughput and float32 rounding of runs
    already recorded; and adding it in M1, which the ticket forbade.

## F. Foundation

### F1. Lint and format the whole tree (sonnet) — reproduced — **done**

- **Touches:** `pyproject.toml` (`[tool.ruff]` 253–266, `[tool.ruff.lint]` new), plus whatever
  `ruff` rewrites under `tests/` (35 files) and `src/`.
- **Check:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`;
  `.venv/bin/python -m pytest -q`.
- **Done:** `tests` no longer appears in `[tool.ruff] exclude`; `select = ["E4", "E7", "E9", "F",
  "I", "UP", "B"]` is set; both ruff commands are clean; pytest is still 314 passed, 23 skipped.
- **Risks:** `UP` rewriting a `typing` import that a 3.10 marker needs → `pytest -q tests/` must
  stay green, and the floor is 3.10 (`requires-python`); `B008` firing on pydantic
  `Field(default_factory=...)` in `config/base.py` → add a targeted `per-file-ignores`, never a
  blanket `noqa`; `I` reordering `tests/conftest.py` fixtures' imports and breaking collection →
  run pytest, not just ruff.
- **Stop if:** fixing `B` findings would change behaviour anywhere. Add the rule, record the
  offending file in a `per-file-ignores` entry with a one-line reason, and report it.

Everything else in this plan is easier to review once the formatter covers the files being edited,
and `I` is what makes the import-order rule in CLAUDE.md real rather than aspirational.

1. In `[tool.ruff]`, delete the `"tests"` entry from `exclude`. Keep `.venv`, `__pycache__`,
   `*.egg-info` and the `olives.py` line (V1 moves the latter).
2. Add `[tool.ruff.lint] select = ["E4", "E7", "E9", "F", "I", "UP", "B"]`. Do not add `D` — D3
   decides the docstring convention and no ruff rule expresses it.
3. Run `ruff check --fix .` then `ruff format .`. Commit the mechanical result.
4. Fix the remaining findings by hand. `B` findings are the only ones allowed to need thought; if
   one looks like a real bug, note it in the commit message rather than fixing it silently — it is
   a finding this plan did not predict.
5. Leave the `line-length = 100` comment but cut it to two lines; its warning about reformatting is
   satisfied by this ticket.

### F2. Delete the split leftovers (haiku) — reproduced — **done**

- **Touches:** `docs/plans/split-package-and-lab.md` (842 lines, deleted), `docs/split-runbook.md`
  (152 lines, deleted), `src/md_simulations/slurm/` (empty, untracked, deleted), `README.md`
  (Layout block 495–500).
- **Check:** `.venv/bin/python -m pytest -q`; `git status --porcelain` shows no stray `slurm`.
- **Done:** both documents are gone; `src/md_simulations/slurm/` does not exist; README's Layout
  block no longer mentions "drafts for the lab repo, plans"; pytest unchanged.
- **Risks:** something imports `md_simulations.slurm` → `rg -n 'md_simulations.slurm'` returns
  nothing before deleting; `docs/agents.md` or CLAUDE.md links the deleted plans →
  `rg -n 'split-runbook|split-package-and-lab'` must come back empty afterwards.
- **Stop if:** either document turns out to describe work that has not landed.

The November split landed in `39ff5ab`; git is its record. An agent reading `docs/` today takes 994
lines of finished instructions as current.

1. `git rm docs/plans/split-package-and-lab.md docs/split-runbook.md`. Keep
   `docs/mlcg-0.3.0-upgrade.md` and `docs/agents.md`, and keep this plan.
2. `rm -rf src/md_simulations/slurm` — it holds only `__pycache__` and git never tracked it.
3. In README's Layout block, change the `docs/` line to
   `docs/   agent contract (agents.md), upgrade notes, plans`.

## A. Import surface

### A3. One home for the extras guidance (sonnet) — code — **done**

- **Touches:** new `src/md_simulations/_extras.py`; `src/md_simulations/core/__init__.py`
  (`_SIMULATE_MODULES` 15, `EXTRA_HINT` 18–21, `__getattr__` 96–110);
  `src/md_simulations/engines/__init__.py` (`_SIMULATE_MODULES` 10, `EXTRA_HINT` 14–17, try/except
  19–24); `src/md_simulations/torch_potentials/build.py` (`EXTRA_HINT` 51–57, `CGSCHNET_EXTRA_HINT`
  59–64); `tests/test_packaging.py` (`test_extra_hint_is_shared` 205–211).
- **Check:** `.venv/bin/python -m ruff check .`;
  `.venv/bin/python -m pytest -q tests/test_packaging.py tests/test_cli.py`.
- **Done:** `rg -l "needs the '\{extra\}' extra|--extra torch-potentials|--extra cgschnet-potentials" src`
  → `_extras.py` only (the wording lives in one file; `EXTRA_HINT` itself stays a module-level
  name in `engines` and `build.py`, which the test and `cli/main.py` read); the three comments saying the wording must match
  are gone; `md_simulations._extras` imports nothing third-party;
  `test_extra_hint_is_shared` passes unchanged in meaning.
- **Risks:** the hint text differs per package (`core` vs `engines` name the module) → `extra_hint`
  takes the module name as an argument and the test asserts both contain `[simulate]`;
  `_extras` importing `config` and creating a cycle → it imports only `importlib` and stdlib.
- **Stop if:** `md_simulations._extras` cannot be imported without third-party packages.

Three copies of one string, each carrying a comment telling the reader about the other two.

1. New `src/md_simulations/_extras.py`, stdlib only:
   - `SIMULATE_MODULES: frozenset[str] = frozenset({"openmm", "beamtime", "tqdm", "mdtraj"})`
   - `def extra_hint(module: str, extra: str = "simulate") -> str` returning
     `f"{module} needs the '{extra}' extra: install with \`pip install 'md-simulations[{extra}]'\` (or \`uv sync --extra {extra}\`)."`
   - `TORCH_POTENTIALS_HINT` and `CGSCHNET_HINT`: the two verbatim strings from `build.py:51` and
     `build.py:59`, unchanged in wording.
   - `def reraise_missing_extra(exc: ModuleNotFoundError, hint: str, modules: frozenset[str] = SIMULATE_MODULES) -> None`:
     raises `ModuleNotFoundError(hint, name=exc.name) from exc` when
     `(exc.name or "").split(".")[0] in modules`, otherwise re-raises `exc` untouched. This is the
     body currently duplicated in `core/__init__.py:103–107` and `engines/__init__.py:21–23`.
2. `src/md_simulations/core/__init__.py` and `src/md_simulations/engines/__init__.py`: keep `EXTRA_HINT` as a module-level name (the test
   and `cli/main.py`'s error message read it) but define it as `extra_hint("md_simulations.core")` /
   `extra_hint("md_simulations.engines")`. Delete both `_SIMULATE_MODULES` definitions and both
   duplicated comments; call `reraise_missing_extra` in the handlers.
3. `src/md_simulations/torch_potentials/build.py`: `EXTRA_HINT = TORCH_POTENTIALS_HINT`, `CGSCHNET_EXTRA_HINT = CGSCHNET_HINT`. Keep the
   comment on *why* cgschnet needs its own wording (the 3.12 pin) — that is a non-obvious fact, not
   a sync note.

### A1. Delete the `core` lazy table (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/core/__init__.py` (110 → ~20 lines: `__all__` 29–57, `_C` 59,
  `_LAZY` 62–90, `__getattr__` 93–110 all removed); `src/md_simulations/engines/base.py`
  (`from md_simulations.core import (...)` 12–27); `src/md_simulations/engines/gromacs_native.py`
  (6); `src/md_simulations/engines/cgschnet.py` (28); `src/md_simulations/sampling/umbrella.py`
  (22); `src/md_simulations/cli/main.py` (73); `tests/test_core_smoke.py` (10);
  `tests/test_packaging.py` (`test_core_numpy_submodules_import_without_openmm` 156–176,
  `test_core_simulate_names_raise_the_hint_on_access` 179–203).
- **Read:** this plan's "Decisions taken" § 1; "Breaking changes".
- **Check:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`;
  `.venv/bin/python -m pytest -q` (expect 314 passed, 23 skipped);
  `.venv/bin/python -c "import md_simulations.config, md_simulations.preflight, md_simulations.cli; import sys; assert 'openmm' not in sys.modules"`.
- **Done:** `src/md_simulations/core/__init__.py` holds a docstring and nothing else executable; no `_LAZY` or
  `__getattr__` anywhere under `core/`; every former consumer imports from the submodule that
  defines the name; `md-sim config ls --json` and `md-sim check-job` still work with openmm
  importable and the suite is unchanged.
- **Risks:** `md_simulations.core.forces` must still import without openmm, since
  `prep/migrate_forces.py` and `prep/cgschnet_dataset.py` depend on it → the rewritten packaging
  test imports both modules under a blocked `openmm`; a missed re-export leaves an `ImportError`
  only on a code path tests do not reach → `rg -n 'from md_simulations.core import'` must return
  nothing in `src/` afterwards; `cli/main.py:73`'s deferred import is what produces the "needs the
  simulate extra" message a slim install sees → keep it deferred and keep the message.
- **Stop if:** some name genuinely has no single defining submodule, or a consumer repo imports
  `from md_simulations.core import ...` (checked 2026-12-10: none does).

110 lines and a CLAUDE.md rule exist so that 24 names can be spelled `md_simulations.core.X`
instead of `md_simulations.core.integrators.X`. Half the package already bypasses it.

1. Rewrite `src/md_simulations/core/__init__.py` as the module docstring only — one or two lines: engine-agnostic
   building blocks, import from the submodules. No `__all__`, no `_LAZY`, no `__getattr__`, no
   `__dir__`. Keep `EXTRA_HINT` (A3 made it one line) only if step 5 shows a caller still reads it;
   otherwise drop it too.
2. Replace each import site with submodule imports, using this map:
   `minimize_and_equilibrate`→`core.equilibration`; `freeze_atoms`, `resolve_frozen_atoms`→
   `core.freezing`; `create_integrator`→`core.integrators`; `RelativeTimeFormatter`, `setup_logger`→
   `core.logging`; `ReplicaExchange`, `read_checkpoint`→`core.remd`; `FORCES_FILE`, `ForceWriter`,
   `count_frames`, `read_forces`→`core.forces`; `ForceReporter`, `add_standard_reporters`→
   `core.reporters`; `run_simulation_loop`, `save_structure`, `save_initial_structure`,
   `save_final_structure`→`core.runner`; `BeamtimeReporter`, `record_outputs`,
   `resume_replica_runs`, `start_replica_runs`, `start_run`→`core.tracking`;
   `write_simulation_summary`, `write_gromacs_native_summary`→`core.summary`.
3. `src/md_simulations/engines/base.py:12–27` becomes six submodule imports; it already imports `core.remd` at 28, so
   merge the two `remd` imports into one.
4. `tests/test_core_smoke.py:10`: same rewrite. It is a smoke test of the names, not of the table.
5. `tests/test_packaging.py`: `test_core_simulate_names_raise_the_hint_on_access` tests the table
   and goes. Replace it with `test_core_submodules_raise_the_hint_on_access`, parametrised over
   `("md_simulations.core.integrators", "md_simulations.core.tracking", "md_simulations.core.remd")`,
   asserting `ModuleNotFoundError` whose `args[0]` is `_extras.extra_hint("md_simulations.core")`
   — which means step 1 keeps a hint on the submodules, not the package: wrap each openmm-backed
   submodule's own import in nothing, and instead assert the message comes from
   `md_simulations.engines`. **If that cannot be made to hold, stop and report**: the fallback is to
   keep the hint test only for `md_simulations.engines` and delete the core variant, recording it in
   Not verified.
6. Keep `test_core_numpy_submodules_import_without_openmm`, dropping only its
   `from md_simulations.core import setup_logger` line in favour of
   `from md_simulations.core.logging import setup_logger`.

### A2. Flatten the two remaining `__init__` files (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/__init__.py` (17 lines → ~4); `src/md_simulations/torch_potentials/__init__.py`
  (109 → ~30: module docstring 1–35 cut, `_LAZY` 67–85, `__getattr__` 88–103, `__dir__` 106–109 all
  removed); `tests/test_packaging.py` (`FORBIDDEN` 15, `CORE_MODULES` 20–27, `test_eager_imports`
  50–54, `test_core_layer_imports_are_clean` 57–64); `CLAUDE.md` (the "So do openmm and beamtime"
  bullet).
- **Read:** this plan's "Decisions taken" § 1; "Breaking changes".
- **Check:** `.venv/bin/python -m ruff check .`; `.venv/bin/python -m pytest -q`;
  `.venv/bin/python -c "import md_simulations, sys; assert not {'openmm','torch','mdtraj','ase','beamtime','tqdm'} & {m.split('.')[0] for m in sys.modules}"`.
- **Done:** `md_simulations/__init__.py` exports only `__version__`; `torch_potentials/__init__.py`
  imports its names eagerly with no `__getattr__`; `import md_simulations` still pulls nothing
  third-party; `md_simulations.config`/`.workspace`/`.preflight`/`.cli` still import with torch and
  openmm blocked; CLAUDE.md states the new invariant.
- **Risks:** a consumer does `from md_simulations import build_potential` → checked 2026-12-10, none
  does (all four use `md_simulations.torch_potentials` or deeper); `md-sim` on a core install
  importing `torch_potentials` transitively → the packaging test covers `md_simulations.cli` with
  torch blocked, and `cli/_dispatch.py` holds only strings; `torch_potentials/build.py` is imported
  by `/remote/gpu04/hummerich/projects/split-flows-public/scripts/energetics_by_term.py` for the private `_build_openmm_system` → it
  stays a submodule and keeps working.
- **Stop if:** `md_simulations.cli` or `md_simulations.preflight` turns out to need torch after the
  flattening — that would mean the narrower invariant of Decision 1 does not hold.

`md_simulations/__init__.py` re-exports four torch-backed builders, which is the *only* reason
`torch_potentials/__init__.py` needs a lazy table at all. Removing the former removes the latter.

1. `src/md_simulations/__init__.py`: keep the one-line docstring and `__version__ = "0.1.0"`. Delete
   the four-name import and `__all__`.
2. `src/md_simulations/torch_potentials/__init__.py`: cut the 35-line module docstring to about 6 lines — what the
   package is, the nm/kJ·mol⁻¹ contract, and that it needs the `torch-potentials` extra. The
   per-function tour duplicates the functions' own docstrings and README § Differentiable
   potentials; delete it.
3. Import eagerly from the submodules: `build_calculator`, `build_calculator_from_file`,
   `build_potential`, `build_potential_from_file`, `build_potential_terms`,
   `build_potential_terms_from_file`, `EXTRA_HINT` from `.build`; `PotentialLike` from `.protocol`;
   `Potential` from `.potential`; `CGSchNetPotential` from `.cgschnet`; `ResampledBondPotential`,
   `build_resampled_bond_potential_from_file` from `.resampled`; `batched_potential_energy` from
   `.batch`. Keep `__all__`. (B3 later removes the four `*_from_file` names from this list.)
4. `tests/test_packaging.py`: drop `md_simulations.torch_potentials` from `CORE_MODULES` — it now
   legitimately imports torch. `CORE_MODULES` becomes `("md_simulations", "md_simulations.config",
   "md_simulations.workspace", "md_simulations.preflight", "md_simulations.cli")`. Keep
   `test_eager_imports` as is: it must still pass.
5. `test_annotations_do_not_import_engines` (66–78) stays — `build.py` keeping its engine names
   under `TYPE_CHECKING` is still worth pinning.
6. CLAUDE.md: rewrite the bullet to state the new invariant (entry points, not packages) and delete
   the sentence requiring a new `core` name in `__all__` and `_LAZY`. Per Decision 9, drop the claim
   that the openmm-backed `core` names raise `ModuleNotFoundError` naming the extra: only
   `md_simulations.engines` does. Fix the import example above it too
   (`from md_simulations.core import ...` → `from md_simulations.core.integrators import ...`).

## B. Shallow wrappers

### B1. One CLI verb table (haiku) — code — **done**

- **Touches:** `src/md_simulations/cli/_dispatch.py` (`GROUPS` 9–32, `GROUP_SUMMARIES` 35–39,
  `SUMMARIES` 41–59, `dispatch` 69–87, `exit_code` 90–99); `src/md_simulations/cli/main.py`
  (imports 14–22, and every `GROUPS`/`SUMMARIES`/`exit_code` use); `tests/test_cli.py`.
- **Check:** `.venv/bin/python -m pytest -q tests/test_cli.py`;
  `.venv/bin/python -m md_simulations.cli --help`; `.venv/bin/python -m md_simulations.cli --json`.
- **Done:** one table keyed by verb; `md-sim --help`, `md-sim prep --help` and `md-sim --json` list
  exactly the same verbs and summaries as at the base commit; `tests/test_cli.py` passes with its
  table assertions rewritten against the new shape.
- **Risks:** `md-sim --json`'s surface listing is consumed by the MCP server → run
  `.venv/bin/python -m md_simulations.cli --json` before and after and diff the output; group
  ordering comes from `GROUP_ORDER` in `main.py:45` → keep it; a verb in `[project.scripts]` but not
  in the table (or vice versa) → `tests/test_cli.py` already pins this both ways, keep that test.
- **Stop if:** the before/after `--json` outputs differ in any way.

Three dicts keyed by the same 15 verbs, with a CLAUDE.md rule to keep them in step.

1. `VERBS: dict[str, tuple[str, str, str]]` keyed by verb, valued `(group, "module:function",
   summary)` — one row per verb, carrying everything the three dicts carried.
2. `GROUP_SUMMARIES` stays (it is keyed by group, not verb, so it is not part of the duplication).
3. Add `def verbs_of(group: str) -> dict[str, tuple[str, str, str]]` for the listings, so `main.py`
   stops indexing `GROUPS[group]` and `SUMMARIES[verb]` separately.
4. Fold `exit_code` into `dispatch` — it has one caller and its three branches are four lines.
5. Update the CLAUDE.md bullet: "A new script gets an alias and a `VERBS` row."

### B2. One structure writer (haiku) — code — **done**

- **Touches:** `src/md_simulations/core/runner.py` (`save_initial_structure` 58–75,
  `save_final_structure` 78–90 both removed; `save_structure` 38–56 keeps its docstring);
  `src/md_simulations/engines/base.py` (`save_initial_structure` call in `simulate`,
  `save_final_structure` call); `src/md_simulations/core/remd.py` (import 76, both call sites);
  `tests/test_core_smoke.py`.
- **Check:** `.venv/bin/python -m pytest -q tests/test_core_smoke.py tests/test_engines.py tests/test_replica_exchange.py`;
  then `.venv/bin/python -m pytest -q`.
- **Done:** `src/md_simulations/core/runner.py` is under 45 lines; `rg -n 'save_initial_structure|save_final_structure'`
  returns nothing; a smoke run still writes `initial_structure.pdb` and `final_structure.pdb` with
  the same names and the same log lines.
- **Risks:** the filenames are referenced in `engines/base.py:OUTPUT_FILES` and in `core/summary.py`'s
  Outputs row → both must keep the exact strings; the log label changes the words a user greps for
  → keep "Saving initial structure → …" and "Saving final structure → …" verbatim.
- **Stop if:** any output filename or log message would change.

Two one-line functions, each with a docstring longer than its body, that hard-code a filename and a
label.

1. Delete both wrappers. Call `save_structure(simulation, output_dir / "initial_structure.pdb",
   self.logger, "initial structure")` and the `final` equivalent at the four call sites
   (`engines/base.py` ×2, `core/remd.py` ×2).
2. Give `save_structure` the default `label: str = "structure"` it already has; no signature change.

### B3. Collapse the `*_from_file` family (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/torch_potentials/build.py` (`build_calculator` 126–171,
  `build_calculator_from_file` 172–194 removed, `build_potential` 195–235, `build_potential_terms`
  288–358, `build_potential_terms_from_file` 359–383 removed, `build_potential_from_file` 384–409
  removed); `src/md_simulations/torch_potentials/resampled.py`
  (`build_resampled_bond_potential_from_file` 92–121 → renamed); `src/md_simulations/torch_potentials/__init__.py`
  (`__all__`); `tests/torch_potentials/test_build.py`, `tests/torch_potentials/test_resampled.py`.
- **Read:** this plan's "Breaking changes".
- **Check:** `.venv/bin/python -m ruff check .`;
  `.venv/bin/python -m pytest -q tests/torch_potentials/` — **this is skipped without the
  `torch-potentials` extra; say so in the commit message if it did not run**;
  `.venv/bin/python -m pytest -q`.
- **Done:** the four `*_from_file` names are gone; `build_calculator`, `build_potential`,
  `build_potential_terms` and `build_resampled_bond_potential` each accept
  `SimulationConfig | str | Path` as their config argument; the three tests that called the
  `_from_file` variants now pass a path to the real function.
- **Risks:** a `str` that is a path vs a config object → dispatch on `isinstance(config, (str,
  Path))`, not on `hasattr`; `resolve_data_root` is called with the config in one path and the
  loaded config in the other → load first, then resolve, in one place; the four downstream call
  sites in `split-flows-public` and `descriptor-fields` break → they are listed in Breaking changes
  and the user migrates them.
- **Stop if:** `tests/torch_potentials/` cannot run at all (no torch) **and** the ticket would
  otherwise land unverified — report and let the user decide whether to sync the venv first.

Four public names, each a 20-line forward of `load_config(path)` into the real function, with
docstrings whose every `:param` line reads "See :func:`build_calculator`".

1. In each of the four real functions, change the config parameter to
   `config: SimulationConfig | str | Path` and open with
   `config = load_config(config) if isinstance(config, (str, Path)) else config`.
2. Delete the three `*_from_file` functions in `build.py`.
3. Rename `build_resampled_bond_potential_from_file` → `build_resampled_bond_potential` and give it
   the same union parameter.
4. Update `torch_potentials/__init__.py`'s eager imports and `__all__` (A2 left the four names in).
5. Tests: replace `build_potential_from_file(top, path)` with `build_potential(top, path)` and the
   same for the other three.

## C. Typing

### C4. Type the summary against the config models (sonnet + review) — code — **done**

- **Touches:** `src/md_simulations/config/base.py` (a `summary_sections` method on `_Common` and an
  override per engine config: `AmberConfig` 180–205, `PureLiquidConfig` 208–214, `MartiniConfig`
  217–226, `GromacsInputConfig` 229–242, `AwsemConfig` 245–275, `CGSchNetConfig` 278–320,
  `GromacsNativeConfig` 323–332); `src/md_simulations/core/summary.py`
  (`write_simulation_summary` 118–231 loses all `getattr`, `_inspect_system` 66–115 keeps its three
  `except` blocks or narrows them); `tests/test_config.py`, and a new test for the sections.
- **Read:** this plan's "Decisions taken" § 4 (behaviour frozen).
- **Check:** `.venv/bin/python -m pytest -q tests/test_config.py tests/test_engines.py tests/test_core_smoke.py`;
  then `.venv/bin/python -m pytest -q`.
- **Done:** `rg -n 'getattr\(config' src/md_simulations/core/summary.py` → 0;
  `simulation_summary.txt` for an amber run and a gromacs_native run is **byte-identical** to the
  base commit's; each config class owns the rows naming its own fields.
- **Risks:** a row currently omitted because `getattr` returned `None` must stay omitted, not become
  an empty string → `_render` already drops `None` rows, so the methods must return `None` values,
  not `""`; `implicit_solvent` suppresses the water-model and padding rows, a rule that lives in
  `summary.py` today → it moves into `AmberConfig.summary_sections`, the only class with that field;
  the `switch_distance` row is guarded by `config.engine == "gromacs_input"` → that guard disappears
  because only `GromacsInputConfig` emits it.
- **Stop if:** any produced summary file would differ from the base commit's by so much as a space.

The summary interrogates seven typed pydantic models with `getattr(..., None)` a dozen times, so a
renamed field silently prints nothing instead of failing.

1. On `_Common`, add
   `def summary_sections(self) -> dict[str, list[tuple[str, str | None]]]` returning the rows that
   are genuinely shared: Provenance's Engine/System, the Ensemble & integrator block, and
   Production. Keep the exact labels, order and formatting strings now in `summary.py:146–231`.
2. Each engine config overrides it, calls `super().summary_sections()` and fills in its own System
   and Nonbonded rows from its own fields — `AmberConfig` the solvent block, `GromacsInputConfig`
   the switch distance, `GromacsNativeConfig` nothing (its summary comes from the mdp).
3. `write_simulation_summary` merges three things: `config.summary_sections()`, the system facts
   from `_inspect_system`, and `extra_sections`. It keeps `_render`, `_fmt_time`, `_nm`, `_now`.
4. Narrow the three bare `except Exception: pass` in `_inspect_system` to the exception OpenMM
   actually raises; if that cannot be determined, keep them but add a one-line comment naming what
   is expected to fail. Do not silently keep a bare except with no reason.
5. New `tests/test_config.py::test_summary_sections_cover_every_engine`: for each config class,
   `summary_sections()` returns the expected section names and no row whose value is `""`.

## V. Vendored code

### V1. Put `olives.py` behind a visible boundary (haiku) — reproduced — **done**

- **Touches:** `src/md_simulations/prep/olives.py` (1,181 lines, moved verbatim to
  new `src/md_simulations/prep/_vendor/olives.py`); new `src/md_simulations/prep/_vendor/__init__.py`;
  new `src/md_simulations/prep/_vendor/README.md`; `pyproject.toml` (ruff `exclude` entry 261);
  `README.md` (Prep helpers bullet 484–491).
- **Check:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`;
  `.venv/bin/python -m pytest -q`;
  `rg -n 'prep.olives|prep/olives'` returns only the new paths.
- **Done:** the file is at the new path, byte-identical apart from nothing at all; the ruff exclude
  points at the new path; `src/md_simulations/prep/_vendor/README.md` names the upstream version
  (`OLIVES_v2.0.1_M3.0.0.py`), the author, the date and the DOI; `src/md_simulations/prep/_vendor/__init__.py` is a one-line
  docstring; the suite is unchanged.
- **Risks:** the ruff exclude still pointing at the old path makes the tree fail `ruff format
  --check` → run both ruff commands; `networkx` is declared in the `prep` extra for this file alone
  → leave the dependency and its comment, the file still exists.
- **Stop if:** anything imports `md_simulations.prep.olives` (checked 2026-12-10: nothing does, and
  it has no entry point either).

1,181 lines of someone else's script, excluded from ruff, with no `[project.scripts]` entry and no
`GROUPS` row — so it cannot be run through the CLI at all. The move makes that status legible
instead of hiding it in a ruff exclude line.

1. `git mv src/md_simulations/prep/olives.py src/md_simulations/prep/_vendor/olives.py`. Change
   nothing inside the file, including its `print()` banner and its citation comment.
2. `_vendor/__init__.py`: `"""Third-party code, kept verbatim. See README.md."""`
3. `_vendor/README.md`: upstream name and version, author, date, the DOI from the file's header, the
   statement that it is unmodified, and the note that it currently has no caller or entry point.
4. `pyproject.toml`: point the ruff exclude at the new `src/md_simulations/prep/_vendor/` directory.
5. README's Prep helpers bullet: say the `olives` script is vendored under `prep/_vendor/` and has no
   CLI entry point.

## E. Module splits

### E1. Split `analysis/basins.py` (sonnet) — reproduced — **done**

- **Touches:** `src/md_simulations/analysis/basins.py` (1,002 → ~635: `plot_basins`,
  `plot_melting_curve` moved out; `block_estimates`, `block_bootstrap`, `integrated_autocorr_time`,
  `reverse_cumulative_population`, `cutoff_scan`, `msm_diagnostics`, `melting_curve` moved out), new
  `src/md_simulations/analysis/basins_plots.py` and `src/md_simulations/analysis/basins_kinetics.py`;
  `tests/test_basins.py`.
- **Check:** `.venv/bin/python -m pytest -q tests/test_basins.py`; then
  `.venv/bin/python -m pytest -q`. Note `tests/test_basins.py` has 27 tests and does run.
- **Done:** none of the three files exceeds 650 lines; `md-sim analysis basins --help` works; the 27 tests pass
  unchanged except for imports; `matplotlib` and `scienceplots` are imported only in
  `basins_plots.py`.
- **Risks:** `main()` imports the plotters at module scope and would pull matplotlib into a
  numbers-only run → import them inside `main()`, as the current code already does for matplotlib;
  the `no-latex` style selection lives in the plotters → move it with them, unchanged (cluster nodes
  have no LaTeX); a test patching `basins.plot_basins` → re-point it at the new module.
- **Stop if:** any analysis number changes.

1,002 lines mixing state assignment, kinetics, MSM diagnostics, a melting-curve fit, two
matplotlib figures and a CLI.

1. Move `plot_basins` and `plot_melting_curve` verbatim into `src/md_simulations/analysis/basins_plots.py`, with the
   `plt.style.use([...])` calls and the matplotlib imports.
1b. Move the numerics `block_estimates`, `block_bootstrap`, `integrated_autocorr_time`,
   `reverse_cumulative_population`, `cutoff_scan`, `msm_diagnostics` and `melting_curve` verbatim into
   `src/md_simulations/analysis/basins_kinetics.py`. `basins_kinetics` imports the state-assignment names from
   `basins`, so `basins` imports it inside `analyse_run()` and `main()` (no module-level cycle).
   *Why a 3-file split:* moving only the plotters leaves `basins.py` at ~883 lines, not the ~600 first
   estimated, so the 650 bar needs the kinetics numerics out too (user decision, option (a)); the three
   block/autocorrelation statistics had to go with them to get under 650 (637 lines).
2. `src/md_simulations/analysis/basins.py` imports the plotters inside `main()` only. Keep `main()` and the `md-sim-basins` entry point
   where they are.
3. No signature change, no logic edit, no docstring rewrite (Decision 5).

### E2. Split `sampling/equilibrate_h_bonds.py` (sonnet) — reproduced — **done**

- **Touches:** `src/md_simulations/sampling/equilibrate_h_bonds.py` (722 → ~450: `build_frozen_system`,
  `equilibrate_frames`, `build_simulation` 93–254, `bond_groups` 255–276, `diagnostics` 277–320,
  `shard_bounds` 321–352, `count_frames` 353–367 moved out), new
  `src/md_simulations/sampling/h_bond_system.py`; `tests/test_equilibrate_h_bonds.py` (13 tests).
- **Check:** `.venv/bin/python -m pytest -q tests/test_equilibrate_h_bonds.py tests/test_resample_h_bonds.py`;
  then `.venv/bin/python -m pytest -q`.
- **Done:** neither file over 500 lines (448 and 298); the 13 tests pass with imports re-pointed;
  `md-sim sampling equilibrate-hbonds --help` works; `count_frames` is no longer a second function
  of that name reachable beside `core.forces.count_frames`.
- **Risks:** the two `count_frames` functions do different things (force-file frames vs trajectory
  frames) → rename the moved one `count_trajectory_frames` and check `rg -n 'count_frames'` for
  every call site; `shard_bounds` is used by the slurm wrappers in the `simulations` repo via the
  CLI, not by import → the CLI flags must not change.
- **Stop if:** a CLI flag or default would change.

1. Move `build_frozen_system`, `equilibrate_frames`, `build_simulation`, `bond_groups`, `diagnostics`,
   `shard_bounds` and `count_frames` into new `src/md_simulations/sampling/h_bond_system.py`; rename
   the last to `count_trajectory_frames`. *Amended in E2 (decision from the user):* the plan's four
   moves alone left 609 lines, over the 500 Done; the ~450 estimate also needs the three builders
   (162 lines) out, and the new module is named `h_bond_system`, not `h_bond_shards`, because it
   holds more than shard arithmetic.
2. Re-point imports in `src/md_simulations/sampling/equilibrate_h_bonds.py` (and the tests).
   `resample_h_bonds.py` imports nothing that moved (it only names the module in a docstring), so it
   is unchanged.
3. Keep `main()`, `equilibrate_trajectory` and `start_equilibration_run` in `equilibrate_h_bonds.py`.

### E3. Split `prep/cgschnet_dataset.py` (sonnet + review) — reproduced, **gated** — **done**

- **Touches:** `src/md_simulations/prep/cgschnet_dataset.py` (838 → ~520: `write_h5` 645–684,
  `cg_embeddings` 685–727, `prior_forces` 568–644 moved out), new
  `src/md_simulations/prep/cgschnet_dataset_io.py`; `tests/test_cgschnet_dataset.py` (19 tests, 4
  currently skipped).
- **Read:** this plan's "How to execute" § 6 (the gate); "Not verified".
- **Check:** gate first: `.venv/bin/python -c "import torch, h5py"`. Then
  `.venv/bin/python -m pytest -q tests/test_cgschnet_dataset.py` — **all 19 must run, not skip**;
  then `.venv/bin/python -m pytest -q`.
- **Done:** neither file over ~580 lines (relaxed from 560: the file is 708 lines, not 838, and the planned moves leave about 575); all 27 dataset tests execute and pass except the one that needs `mlcg` (1 skipped); `md-sim prep
  cgschnet-dataset --help` works; `build_force_map` stays importable at
  `md_simulations.prep.cgschnet_dataset` (the `simulations` repo imports it there).
- **Risks:** `prior_forces` here and in `cgschnet_priors.py` are different functions with one name →
  moving this one is the chance to name it `prior_forces_from_config`; check both call sites;
  `simulations/scripts/map_cg_forces.py:117` imports `build_force_map` from this module → it must
  not move; h5 layout is a data format → no change to `write_h5`'s output, byte-for-byte.
- **Stop if:** the gate does not hold — four of these tests skip without `h5py` and splitting a
  file whose tests cannot run is how a silent break lands.

1. Move `write_h5`, `cg_embeddings` and `prior_forces` (renamed `prior_forces_from_config`) into
   new `src/md_simulations/prep/cgschnet_dataset_io.py`.
2. Leave `build_force_map`, `build_dataset`, `project_run`, `frame_selection` and `main` in place.
3. No change to the h5 layout, the file names, or any CLI flag.

### E4. Split `prep/cgschnet_priors.py` (sonnet + review) — reproduced, **gated** — **done**

- **Touches:** `src/md_simulations/prep/cgschnet_priors.py` (1,348 → ~450), new
  `src/md_simulations/prep/cg_topology.py` (`bead_types` 72, `cg_bonds` 95, `cg_topology` 122,
  `separated_pairs` 156, `repulsion_pairs` 175, `is_omega` 184, `prior_neighbor_lists` 196,
  `protein_neighbor_lists` 222, `protein_beads` 552, `peptide_molecule` 628, `CGMolecule` 443–459,
  `term_order` 460, `empty_neighbor_list` 475, `pad_neighbor_lists` 493, `union_terms` 516,
  `collated_molecules` 524), new `src/md_simulations/prep/priors_merge.py` (`_parameter_buffers`
  743, `_at_key` 751, `canonical_key` 763, `populated_keys` 772, `drop_unfit_keys` 786,
  `prior_coverage` 810, `_grow` 839, `_merge_term` 852, `merge_priors` 883), new
  `src/md_simulations/cli/cgschnet_priors_cli.py` (`main` 1312, `main_transferable` 1104,
  `TRANSFERABLE_DESCRIPTION`); `pyproject.toml` (`[project.scripts]` two entries);
  `src/md_simulations/cli/_dispatch.py` (two `VERBS` rows); `tests/test_cgschnet_priors.py` (22
  tests, **all currently skipped**).
- **Read:** this plan's "How to execute" § 6; "Decisions taken" § 5 and § 7; "Breaking changes".
- **Check:** gate first: `.venv/bin/python -c "import torch"`. Then
  `.venv/bin/python -m pytest -q tests/test_cgschnet_priors.py` — **all 22 must run, not skip**;
  `.venv/bin/python -m md_simulations.cli prep cgschnet-priors --help` and
  `... cgschnet-transferable-priors --help`; then `.venv/bin/python -m pytest -q`.
- **Done:** no file over 560 lines; all 22 tests execute and pass; both CLIs show the same `--help`
  as the base commit; the six symbols the `simulations` repo imports still resolve (from their new
  modules — listed in Breaking changes).
- **Risks:** `/remote/gpu04/hummerich/projects/simulations/scripts/` imports `CGMolecule`, `collated_molecules`, `protein_beads`,
  `protein_neighbor_lists`, `load_prior_modules`, `pad_neighbor_lists` from this module at 6 call
  sites → every one is in Breaking changes with its new path; `fit_priors`/`fit_protein_priors` call
  mlcg's `@deprecated` `compute_statistics`/`fit_baseline_models` → leave them exactly as they are
  (Decision 7); the two `main`s share `TRANSFERABLE_DESCRIPTION` and argparse setup → move both
  together so the shared string moves once.
- **Stop if:** the gate does not hold, or the split would require touching a `fit_*` function's
  body. This is the largest ticket in the plan; if it will not fit the budget, split it as
  E4a (topology + molecules) and E4b (merge/coverage + CLIs) and say so.

1,348 lines holding four concerns: CG topology derivation from the all-atom bond graph, prior
fitting, prior merge/coverage reporting, and two argparse CLIs.

1. New `src/md_simulations/prep/cg_topology.py`: the topology and molecule-assembly helpers listed above, including
   `CGMolecule`, `MAX_BONDED_SEPARATION` and `CAP_RESIDUES`.
2. New `src/md_simulations/prep/priors_merge.py`: coverage and merge — `prior_coverage`, `merge_priors`, `drop_unfit_keys`
   and their private helpers, plus `canonical_key`.
3. New `src/md_simulations/cli/cgschnet_priors_cli.py`: `main`, `main_transferable` and `TRANSFERABLE_DESCRIPTION`. Update
   `[project.scripts]` and the two `VERBS` rows to the new module path in the same commit.
4. `src/md_simulations/prep/cgschnet_priors.py` keeps the fitting itself: `fit_priors`, `fit_protein_priors`,
   `fit_transferable_priors`, `fit_collated_protein_priors`, `collated`, `atomic_data`,
   `prior_modules`, `load_prior_modules`, `prior_forces`, `build_priors`,
   `build_transferable_priors`, `discover_pairs`, `selected_terms`, `load_cg_frames`, `_frame_picks`.
5. Cut the 45-line module docstring to about 12: what the module fits and the `graph` vs `protein`
   scheme choice. The usage examples belong in `--help`, which already has them.

## D. Docstrings

### D3. Amend the shared style rule (haiku) — reproduced — **done**

- **Touches:** `/remote/gpu04/hummerich/projects/claude-instructions/python-style.md` (the
  Docstrings section).
- **Check:** none automatable; read the result back.
- **Done:** the Docstrings section states: a one-line summary on every public class, method and
  function; `:param`/`:return:` only where the name and type annotation do not already say it;
  never `:return: None`; the closing `"""` still on the last text line. The example is updated to
  match.
- **Risks:** the file is shared by every project under `projects/`, so an over-broad edit changes
  conventions elsewhere → change only the Docstrings section, leave Imports, Type Annotations,
  Naming, Class Structure and Comments untouched.
- **Stop if:** the rewrite would permit *no* docstring on a public function. The one-line summary
  stays mandatory.

This is a different repository from the one the plan otherwise edits; commit it there, with the same
`D3:` subject.

1. Replace the three bullets under Docstrings with the rule above, keeping the format example but
   removing its `:return:` line where the function returns `None`.
2. Add one sentence: a `:param` that restates the parameter name and annotation is noise; a `:param`
   that gives units, a range, or what `None` means is not.
3. Add: test functions need a one-line summary only.

### D4. Drop every `:return: None.` (haiku) — reproduced — **done**

- **Touches:** every file under `src/` and `tests/` that matches (283 lines across ~60 files).
- **Read:** `/remote/gpu04/hummerich/projects/claude-instructions/python-style.md` § Docstrings (as D3 left it).
- **Check:** `rg -c ':return: None' src tests` → no output;
  `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`;
  `.venv/bin/python -m pytest -q`.
- **Done:** zero matches for `:return: None`; no docstring left with a dangling blank line or a
  `:param` block ending mid-sentence; the suite is unchanged.
- **Risks:** a docstring whose *only* body was `:return: None.` after the summary, leaving a
  trailing blank line before `"""` → the closing quotes must end up on the last text line;
  `:return: None` inside a *string literal* used by a test fixture → inspect each match rather than
  running a blind `sed -i`; a docstring where the summary line itself is missing → add one rather
  than leaving an empty docstring.
- **Stop if:** more than ~10 matches need a judgment call. Report them and do the rest.

Purely mechanical, and worth its own commit so the judgment calls in D5/D6 are reviewable apart from
it.

1. For each match, delete the `:return: None.` line. Where it was the only line after the summary,
   also delete the blank line before it and move the closing `"""` up to the summary line.
2. Do not touch any other `:return:` line.

### D5. Trim the redundant `:param` lines and the essay docstrings in `src/` (sonnet) — reproduced — **done**

- **Touches:** `src/` — expected to touch most modules; in particular
  `src/md_simulations/torch_potentials/build.py` (the `See :func:` blocks),
  `src/md_simulations/core/runner.py`, `src/md_simulations/core/summary.py`,
  `src/md_simulations/prep/`, `src/md_simulations/analysis/`.
- **Read:** `/remote/gpu04/hummerich/projects/claude-instructions/python-style.md` § Docstrings; this plan's "Decisions taken" § 5.
- **Check:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`;
  `.venv/bin/python -m pytest -q`;
  the docstring share, which prints `3738/16141 = 23.2%` at the base commit:
  `.venv/bin/python -c "import ast,pathlib;fs=[f for f in pathlib.Path('src').rglob('*.py') if '_vendor' not in str(f)];t=sum(len(f.read_text().splitlines()) for f in fs);d=sum(len(ast.get_docstring(n,clean=False).splitlines()) for f in fs for n in ast.walk(ast.parse(f.read_text())) if isinstance(n,(ast.Module,ast.FunctionDef,ast.AsyncFunctionDef,ast.ClassDef)) and ast.get_docstring(n,clean=False));print(f'{d}/{t} = {100*d/t:.1f}%')"`
- **Done:** the docstring share of `src/` is **under 15%** (23.2% at the base commit); every public
  function still has a one-line summary; no `:param x: See :func:\`y\`.` line survives; the
  comments explaining *why* (the mlcg workarounds in `src/md_simulations/torch_potentials/cgschnet.py`, the
  `constraints: hbonds` note in `src/md_simulations/config/base.py`, the frozen-atoms rationale) are **kept**.
- **Risks:** deleting a `:param` that carried units or the meaning of `None` → keep any line
  mentioning a unit, a range, a default's meaning, or a side effect; flattening the three
  numbered workaround explanations in `src/md_simulations/torch_potentials/cgschnet.py:1–40`, which document real
  upstream bugs → that docstring may be *compressed* but not stripped of its three points;
  rewriting a docstring a test asserts on → `rg -n '__doc__' tests`.
- **Stop if:** it becomes unclear whether a paragraph is explaining a non-obvious constraint or
  padding. Keep it and list it in the commit message.

The target is the 23.2% figure, not any individual docstring. Work module by module; a module whose
docstrings are already lean is left alone.

1. Delete `:param`/`:return:` lines that restate the parameter name and its annotation
   (`:param path: Path to the file.`, `:param logger: Optional logger for a confirmation message.`
   ×15, `:return: The written PDB path.` on a function annotated `-> Path`).
2. Delete the `:param x: See :func:\`build_calculator\`.` blocks (B3 removed most of their
   functions; the rest are in `build_potential_terms`).
3. Cut module docstrings that tour their own contents — `src/md_simulations/prep/cgschnet_priors.py`
   (E4 already cut it), `src/md_simulations/torch_potentials/build.py` (28 lines → ~8). Keep
   `src/md_simulations/torch_potentials/cgschnet.py`'s three
   numbered points; compress the prose around them.
4. Do not add docstrings anywhere. This ticket only removes.

### D6. The same pass over `tests/` (haiku) — reproduced — **done**

- **Touches:** `tests/` (35 files).
- **Read:** `/remote/gpu04/hummerich/projects/claude-instructions/python-style.md` § Docstrings.
- **Check:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`;
  `.venv/bin/python -m pytest -q` (expect the same counts as the base commit).
- **Done:** every test function has a one-line summary and nothing else; fixture and test-class
  docstrings keep `:param`/`:return:` only where they carry information; no test's behaviour
  changed.
- **Risks:** a docstring that pytest reports in `-v` output and something greps → nothing does;
  deleting a parametrised test's `:param name:` line that explained the parameter space → keep it
  where it names the cases.
- **Stop if:** a test docstring turns out to be the only explanation of why the test exists. Turn it
  into a one-line summary rather than deleting it.

## R. Prose

### R2. Trim the pyproject commentary (haiku) — reproduced — **done**

- **Touches:** `pyproject.toml` (comment blocks at 10–22, 24–33, 34–40, 43–52, 54–66, 68–78,
  79–82, 84–93, 94–98, 99–107, and the `[tool.uv.sources]` block).
- **Read:** `docs/mlcg-0.3.0-upgrade.md` § Compatibility (the paragraph on the pin comment).
- **Check:** `.venv/bin/python -c "import tomllib,pathlib;tomllib.loads(pathlib.Path('pyproject.toml').read_text())"`;
  `.venv/bin/python -m pytest -q tests/test_packaging.py`; `git diff --stat` shows **no change to
  any dependency, extra, marker, index or script entry**.
- **Done:** the comment lines in `pyproject.toml` are under 40 (about 120 now); every retained
  comment states a fact that breaks something if forgotten — the 3.12 mlcg pin, why `cgschnet` is
  not `mlcg[cu130]`, why `openmm-cuda` is its own extra, the nvrtc `<13.2` constraint, the
  openawsem 1.1.1 `NameError`; no dependency line changed.
- **Risks:** deleting a comment that is the only record of a hard-won pin → the five facts above are
  named explicitly and must survive; the `[tool.uv.sources]` comment about checkpoints being pickled
  against a given mlcg/torch-geometric pair is **wrong** per the upgrade note (the pickled class
  surface was stable for five months; the risk is torch) → rewrite it to say that, do not simply
  delete it.
- **Stop if:** any dependency, marker, index or constraint would change. This ticket edits comments
  only.

Rationale written in every place it is relevant: the extras essays restate CLAUDE.md, which an agent
reads anyway.

1. Cut each extras comment to one or two lines. Where the full reasoning matters, point at
   `CLAUDE.md` rather than repeating it.
2. Keep the five load-bearing facts named in Done, each as one or two lines.
3. Rewrite the `[tool.uv.sources]` checkpoint-pickling comment per the upgrade note.
4. Cut the `line-length` comment to the two lines F1 left.

### R1. A short README in the `egnn-mol` shape (sonnet) — reproduced — **done**

- **Touches:** `README.md` (502 → ~75); new `docs/engines.md`, new `docs/potentials.md`,
  new `docs/cli.md`, new `docs/analysis.md`, new `docs/index.md`.
- **Read:** `/remote/gpu04/hummerich/projects/egnn-mol/README.md` (reference shape, 67 lines) — outside this repo;
  this plan's "Decisions taken" § 8.
- **Check:** `rg -n '\]\(' README.md docs/*.md` — every relative link resolves
  (`for f in $(rg -o '\]\(([^)#]+)' -r '$1' README.md docs/*.md); do test -e "$f" || echo "MISSING $f"; done`);
  `.venv/bin/python -m pytest -q`.
- **Done:** `README.md` is under 90 lines and has the sections badges / pitch / Install /
  Quickstart / Documentation / Development, in that order; every section cut from it survives under
  `docs/`; no link is broken; the Quickstart snippets are runnable against the current API (post-B3,
  so `build_potential(top, "config.yaml")`, not `build_potential_from_file`).
- **Risks:** a Quickstart snippet that no longer matches the API after B3 → write it against the
  post-B3 signatures and say in the commit message that it was not executed (no torch in the venv);
  the `md-sim check-job` and `md-sim mcp` sections are the agent contract, duplicated in
  `docs/agents.md` → move them to `docs/cli.md` and have `docs/agents.md` link there rather than
  restate; badges referencing CI that does not exist for this repo → include only the badges that
  resolve (Python version, License, Ruff), not a GitHub Actions or codecov badge.
- **Stop if:** a README section has no obvious home under `docs/`.

The reference is `/remote/gpu04/hummerich/projects/egnn-mol/README.md`: badges, a two-sentence pitch, Install, two Quickstart
snippets, a Documentation pointer, Development. 67 lines.

1. `docs/engines.md` ← README §§ Engines (231), The CGSchNet engine (254), Fine-tuning (297).
2. `docs/potentials.md` ← §§ Differentiable potentials (344), The CGSchNet potential (399).
3. `docs/cli.md` ← §§ The `md-sim` command (162), check-job (187), mcp (206), Other tools (481).
4. `docs/analysis.md` ← §§ Analysis (448), Repairing constrained bonds (118), Conditional sampling
   (85), Replica exchange (63), Workspaces (53).
5. `docs/index.md`: one line per page.
6. `README.md`: badges (Python version, License, Ruff only); a two-sentence pitch; Install
   (`uv sync --extra simulate`); two Quickstart blocks — a config-driven `md-sim run`, and
   `build_potential(topology, "config.yaml")` returning energies in kJ/mol; Documentation pointing
   at `docs/index.md`; Development (`uv sync --extra simulate`, the pytest and ruff commands, and
   the note that `tests/torch_potentials/` needs `--extra torch-potentials`); a short Layout block.

## M. The mlcg upgrade and what it supersedes

### U1. Upgrade mlcg to 0.3.0 (sonnet + review) — real data, **gated** — **done**

- **Touches:** `pyproject.toml` (mlcg comment 35 "pins torch 2.11"; `no-build-isolation-package`
  125 and its comment 124; `[tool.uv.sources]` comment 141–143 and the `mlcg` rev 144; the
  `pyg-cu130` index URL 155); `uv.lock` (regenerated **by the user**, committed here); `CLAUDE.md`
  (the "torch 2.11" in the `cgschnet` extras bullet, one phrase).
- **Read:** `docs/mlcg-0.3.0-upgrade.md` §§ "What it costs", "Compatibility: verified clean",
  "Numerical changes that move results", "Not verified", "Suggested staging", "Open questions for
  the refactor plan"; this plan's "How to execute" § 3, § 4, § 6; "Decisions taken" § 7 and § 10;
  "Breaking changes"; "Not verified".
- **Check:** gate first: `.venv/bin/python -c "import torch, h5py, mlcg"` and
  `test -n "$MD_DATA_ROOT"`. After the user's sync:
  `rg -n 'mlcg.git\?rev=' uv.lock`; `rg -n -A1 '^name = "(torch|pyg-lib)"$' uv.lock`;
  `MD_DATA_ROOT=… .venv/bin/python -m pytest -q -rs tests/torch_potentials/`; then
  `.venv/bin/python -m pytest -q` and the ruff pair.
- **Done:**
  1. `pyproject.toml`'s mlcg rev is `31fc4e02193798faee187d27474839df07b75935`, the untagged tip
     of mlcg `main` (user's choice 2026-12-10; no `v0.3.0` tag yet, and the pin comment says to
     replace it with that tag's commit once upstream tags it; check
     `git ls-remote https://github.com/ClementiGroup/mlcg.git refs/heads/main`); `no-build-isolation-package =
     ["pyg_lib"]`; the pyg index is `torch-2.13.0+cu130.html`; `rg -n 'torch-cluster|2\.11'
     pyproject.toml CLAUDE.md` → nothing; the pin comment says the checkpoints' risk is torch.
  2. `uv.lock` holds that mlcg rev, torch 2.13.0 and `pyg-lib`, and was produced by the user's
     `uv lock` (outside Claude Code) from exactly this `pyproject.toml`.
  3. With the user's `uv sync --extra simulate --extra cgschnet-dataset` (plus `--extra cu130` on
     a CUDA-13 host), `tests/torch_potentials/test_cgschnet_regression.py` and
     `test_cgschnet_mlcg.py` **run, not skip** (`-rs` lists neither) and pass at their existing
     tolerances — they compare against output mlcg v0.2.0 produced, so this is the cross-stack
     equivalence check;
     `test_double_backward_on_real_model` passes. The full suite has no new failure.
  4. All 18 checkpoints in the lab repo's CGSchNet model directory (under its data root) load
     with `torch.load(..., weights_only=False)`, pass through `unwrap_energy_models`, and give finite energies on one
     frame (a throwaway snippet, not committed; numbers in the commit message).
  5. **User, on the cluster** (`--gres=gpu:1`): a handful of `cgschnet` engine MD steps on CUDA end
     with finite energies; the user pastes the tail of the log.
- **Risks:** no `torch-2.13.0+cu130` cp312 wheel or matching `pyg_lib` on the indexes
  (`download.pytorch.org`, `data.pyg.org` are outside the sandbox allowlist) → `uv lock` fails, and
  nothing else matters; there is **no `v0.3.0` tag on the remote as of 2026-12-10** (latest
  `v0.2.2` `48b108a`; `main` is `31fc4e0`) → do not pin `main` on your own; the 0.3.0 Cython build
  needs `Python.h` (upstream sets `python-preference = "only-managed"`) and may need the
  `e3nn`/`setuptools<80` workarounds revisited; Triton flash kernels under the cluster's CUDA 13.1
  driver cap are reasoning, not a test → Done 5; the triclinic and TF32 fixes move results in
  general (no-ops for the non-periodic CG systems) → nothing re-run is bit-comparable to Beamtime.
- **Stop if:** the gate does not hold; the `v0.3.0` tag does not exist (ask which rev to pin); after
  editing `pyproject.toml` — always — to ask the user to run `uv lock` and the `uv sync` in Done 3
  outside Claude Code and report the result; `uv lock` fails (paste its error; do not loosen any
  pin, constraint or index to make it resolve); `MD_DATA_ROOT` or the 18 checkpoints are not
  reachable from this session (ask the user to run Done 3–4 where they are); a regression test fails
  beyond tolerance; Done 5 has not been reported. Never `uv lock`/`uv sync` yourself.

1. Resolve the rev: `git ls-remote --tags https://github.com/ClementiGroup/mlcg.git v0.3.0`.
2. Edit `pyproject.toml` per Done 1, all at once. Rewrite the `[tool.uv.sources]` comment: the
   pin is byte-identical in this repo, `simulations` and `split-flows-public` (two URLs is a hard
   uv error) and the pickled class surface checked clean against 0.3.0 (31 of 31 symbols); the
   real risk is torch. Fix the one CLAUDE.md phrase.
3. Stop; the user runs `uv lock` and the sync, and makes the matching pin edit in the two consumer
   repos (Breaking changes).
4. Run the Check and Done 3–4; collect Done 5 from the user. Commit `pyproject.toml`, `uv.lock` and
   `CLAUDE.md` together.
5. Do not touch `cgschnet.py`, `force_mode`, the cgschnet config model or `cgschnet_priors.py`:
   those are M1, a later ticket, and Decision 7.

### M1. Remove the superseded acceleration (sonnet + review) — real data, **gated** — **done**

- **Touches:** `src/md_simulations/torch_potentials/cgschnet.py` (`_patch_scatter_dim_size` 89–140,
  `_scatter_frames` 142–155, `_SCATTER_MODULES` 73–81, `_FRAME_COUNT` 85, `_SCATTER_PATCHED` 86,
  `ForceMode` 70, `force_mode` plumbing in `__init__` 277–360 and `from_config` 361–459,
  `force_mode` property 551, `forces` 555–611, `_warm_batch_cache` 612, `_eager_forces` 619,
  `_graphed_forces` 627, `_capture` 643, `_fused_forces` 680, `_static_batch` 713,
  `_prepare_template` 762, and the module docstring's points 2 and 3);
  `tests/torch_potentials/test_cgschnet_potential.py` (the 7 `force_mode` tests).
- **Read:** `docs/mlcg-0.3.0-upgrade.md` § "What happens to the `force_mode` work", § "Not
  verified"; this plan's "How to execute" § 6.
- **Check:** gate first: U1 is done (`ticket.py status` finds its commit), `rg -n 'pyg_lib'
  pyproject.toml` matches, and `.venv/bin/python -c "import mlcg.nn.flash_models"` succeeds (the
  venv is synced to U1's lock). Then
  `.venv/bin/python -m pytest -q tests/torch_potentials/` — **must run, not skip**; then
  `.venv/bin/python -m pytest -q`.
- **Done:** `rg -n 'force_mode|_SCATTER_PATCHED|cuda-graph' src tests` returns nothing;
  `src/md_simulations/torch_potentials/cgschnet.py` is under 550 lines; the CGSchNet engine and `CGSchNetPotential` produce the same
  energies and forces as before on a fixed ala2 frame, to the ~2.4e-4 kJ/mol/nm eager noise floor
  the upgrade note records.
- **Risks:** `prune_empty_terms` depended on the patched `scatter` supplying `dim_size` → 0.3.0
  passes `dim_size=get_num_graphs(data)` itself, but **verify on the installed version** before
  deleting the patch, since the whole empty-term bug returns if it does not; the flash path's
  double-differentiability is reasoning, not a measurement (upgrade note § Not verified) → confirm
  twice-differentiable forces before removing the eager fallback; `/remote/gpu04/hummerich/projects/simulations/scripts/distill_eam.py`
  constructs `CGSchNetPotential(...)` positionally without `force_mode` → unaffected, but re-check.
- **Stop if:** the gate does not hold (U1 not done, or done but the venv not re-synced), or `optimize_for_inference` turns out not to be
  differentiable on the installed 0.3.0. In the second case the `force_mode` code stays and this
  ticket closes as "not applicable", recorded in Decisions.

Per `docs/mlcg-0.3.0-upgrade.md`, 0.3.0's `RadiusCSR` flash path captures the whole model, SchNet
included, and upstream passes the `dim_size` this module monkey-patches in. Both accelerated modes
and the patch become dead weight — about 200 lines plus 7 tests.

1. Confirm on the installed 0.3.0 that `prune_empty_terms` is still correct with the patch removed
   (an empty term must not collapse the energy to length 0). This is the gate inside the gate.
2. Delete the patch, the `_scatter_frames` context manager and their module-level state.
3. Delete `force_mode` and everything reachable only from its non-eager branches; `forces()` keeps
   the `_eager_forces` body inline.
4. Delete the 7 `force_mode` tests. Keep every other test in the file.
5. Decide — and record as the next numbered Decision — whether `optimize="auto"` becomes a field on
   `CGSchNetConfig` (the upgrade note's first open question). Do not add the field in this ticket.

## Z. Close

### Z1. Bring the documents to the tree (sonnet) — code — **done**

- **Touches:** `CLAUDE.md`, `README.md`, `docs/index.md`, `docs/mlcg-0.3.0-upgrade.md`, this plan.
- **Check:** `.venv/bin/python -m ruff check . && .venv/bin/python -m ruff format --check .`;
  `.venv/bin/python -m pytest -q`; every command in the Goal's "Confirmed by" line.
- **Done:** all of the Goal's "Confirmed by" checks pass; `CLAUDE.md` describes the project as it now
  is (the import invariant, the `VERBS` table, the `_vendor/` boundary, the new module names, the
  docstring rule); no section of `CLAUDE.md` describes a file that no longer exists; Breaking changes
  below lists every downstream call site the user still has to migrate.

1. Walk `CLAUDE.md` section by section against the tree. The "Project shape" and "Torch potentials"
   bullets are the ones this plan invalidates most.
2. Re-run the audit numbers in the Goal and record the final figures in the commit message.
3. List any ticket that closed as "not applicable", and anything left in Not verified.
4. Bring `docs/mlcg-0.3.0-upgrade.md` up to M1 (from the M1 review): `force_mode`, the
   `cuda-graph`/`compile` modes and `_patch_scatter_dim_size` are gone, `prune_empty_terms` stays
   because `QuarticBonds` still scatters without `dim_size`, and the `optimize` open question is
   answered by Decision 11. Add a Breaking changes row for the removed `force_mode` keyword of
   `CGSchNetPotential` and `CGSchNetPotential.from_config` (no downstream call site passes it).

## Breaking changes

| What | Before | After | Migration |
|---|---|---|---|
| Package re-exports | `from md_simulations import build_potential` | removed | import from `md_simulations.torch_potentials` |
| `core` re-exports | `from md_simulations.core import create_integrator` | removed | `from md_simulations.core.integrators import create_integrator` (full map in A1 step 2) |
| Config from a path | `build_potential_from_file(top, path)` | `build_potential(top, path)` | drop the suffix; same for `build_calculator`, `build_potential_terms` |
| Resampled potential | `build_resampled_bond_potential_from_file` | `build_resampled_bond_potential` | drop the suffix. **Call sites:** `split-flows-public/scripts/prepare_target_scores.py:114`, `descriptor-fields/scripts/prepare_alanine_bg.py:26`, `descriptor-fields/descriptor_fields/models/boltzmann_generator.py:501`, `descriptor-fields/.../tests/test_models/test_boltzmann_generator.py:347` |
| `build_potential_from_file` | imported in 2 repos | removed | `split-flows-public/scripts/backmap_with_weights.py:76`, `split-flows-public/scripts/prepare_target_scores.py:26`, `split-flows-public/split_flows/models/split_flow_base.py:14,15,202,207,210,216,222` (also `build_potential_terms_from_file` and `build_resampled_bond_potential_from_file`), and the monkeypatch target in `split-flows-public/split_flows/tests/test_models/test_split_flow_egnn.py:545` |
| CG topology helpers | `from md_simulations.prep.cgschnet_priors import CGMolecule, collated_molecules, protein_beads, protein_neighbor_lists, pad_neighbor_lists` | moved to `prep.cg_topology` | `simulations/scripts/plot_many_peptides_force_correlation.py:114`, `assemble_cgschnet_h5.py:177,252,264`, `map_cg_forces.py:105` |
| `load_prior_modules` | `prep.cgschnet_priors` | stays there | no change (`assemble_cgschnet_h5.py:197`) |
| `prior_forces` (dataset) | `prep.cgschnet_dataset.prior_forces` | `prep.cgschnet_dataset_io.prior_forces_from_config` | no known external caller |
| `count_frames` (trajectory) | `sampling.equilibrate_h_bonds.count_frames` | `sampling.h_bond_system.count_trajectory_frames` | internal only |
| `olives.py` | `md_simulations.prep.olives` | `md_simulations.prep._vendor.olives` | no caller exists |
| Import invariant | `md_simulations.torch_potentials` imports no torch | it may | code relying on the old behaviour must import `md_simulations.config` instead |
| mlcg pin (U1) | `rev = "b0162fe…"` (v0.2.0), torch 2.11, `torch-cluster`, pyg index `torch-2.11.0+cu130` | untagged `main` commit `31fc4e0` (no `v0.3.0` tag yet; swap it in once upstream tags), torch 2.13.0 for Python >=3.12 (3.10/3.11 keep 2.11.0), `pyg_lib`, `torch-2.13.0+cu130` | **yours, same day as U1:** copy the `[tool.uv.sources]` mlcg entry byte-identically, plus the `no-build-isolation-package` and pyg index changes, into `simulations/pyproject.toml` and `split-flows-public/pyproject.toml`, then `uv lock` each; `descriptor-fields` is unaffected. Results re-run after the bump are not bit-comparable to what Beamtime holds. `simulations` (torch 2.13 via `cu130`) takes the `pyg_lib` and `torch-2.13.0+cu130` index changes. `split-flows-public` keeps torch 2.9.1/cu128 and `torch-cluster`, and adds `pyg_lib>=0.7.0` from its `pyg-cu128` index, because mlcg 0.3.0 imports `pyg_lib.ops` at module level; checked 2026-12-10 with `pyg_lib 0.7.0+pt29cu128`: trp-cage energies and forces match mlcg's stored output on CPU and on a `gshort` RTX 2080 Ti (job 93609), and its suite runs 616 passed |
| `CGSchNetPotential` `force_mode` (M1) | `CGSchNetPotential(..., force_mode=...)` and `CGSchNetPotential.from_config(..., force_mode=...)`, modes `eager`/`cuda-graph`/`compile` | keyword removed; always eager | no downstream call site passes it (`simulations/scripts/distill_eam.py` constructs the potential without it); the flash path returns only as the `optimize` follow-up of Decision 11 |
| Moved modules (E1–E4) | `analysis.basins` held the kinetics and plot functions; `sampling.equilibrate_h_bonds` held the system builders; `prep.cgschnet_dataset` held `write_h5`/`cg_embeddings`; `prep.cgschnet_priors` held the `main`s and prior merging | `analysis.basins_kinetics`/`basins_plots`; `sampling.h_bond_system`; `prep.cgschnet_dataset_io`; `cli.cgschnet_priors_cli`, `prep.priors_merge` | no external caller found in `simulations`, `split-flows-public` or `descriptor-fields` beyond the rows above |

## Not verified

Status at the close (2026-12-10, on au002a with the synced `simulate`/`cgschnet-dataset`/`cu130`
venv and `MD_DATA_ROOT` set): the full suite runs 460 passed, 2 skipped (`deeptime` missing; the
trp-cage `fm_330K` dataset absent). The venv gap that once skipped a third of the suite is closed,
and the `force_mode` tests (5 functions, 8 cases) were deleted by M1 without ever being measured.

- **`a30` (sm_80) on torch 2.13.** U1's CUDA MD check (200 `cgschnet` steps, ala2) passed on
  au002a's RTX 4060 (sm_89) and, on 2026-12-10, on a `gshort` RTX 2080 Ti (sm_75, driver
  595.104.02, job 93529: finite energies -65.4 to -69.7 kJ/mol, ~51 steps/s). The `a30` run was
  cancelled before it started.
- **The flash path** (`optimize_for_inference`) was never launched; its benchmark and
  twice-differentiability check belong to Decision 11's follow-up.
- **The raw `transferable_model_and_prior.pt`** does not unpickle under torch-geometric 2.8.0 (it
  needs the removed `torch_geometric.nn.conv.utils.inspector`); its `.reexport.pt`, which every
  config uses, loads. U1 counted 17 of 18 checkpoints plus the reexport.
- **`import md_simulations` purity after A2** is asserted by `tests/test_packaging.py`, which runs —
  but the narrower invariant of Decision 1 has not been tested against a genuinely core-only
  install, only against this venv with modules blocked in a subprocess.
- **Byte-identical summary files (C4)** are claimed from reading `summary.py`, not from diffing two
  generated files. C4's first step should be to generate one from a smoke run and keep it for
  comparison.
- **The README Quickstart snippets (R1)** were written without torch and have not been executed
  since the venv was synced.
- **No `v0.3.0` tag** was on `github.com/ClementiGroup/mlcg` on 2026-12-10 (`git ls-remote`:
  latest `v0.2.2` `48b108a`, `main` at `31fc4e0`); the upgrade note read `main`, not a tag.
- **The two-stack checkpoint comparison** the upgrade note's staging step 3 proposes was not run:
  U1 checked the 18 checkpoints on 0.3.0 only, and the trp-cage regression tests stand in for the
  comparison against output mlcg v0.2.0 produced.
- **The consumer repos** (`simulations`, `split-flows-public`) carry the `31fc4e0` rev line but
  not yet the `pyg_lib`/torch-2.13 index changes, and neither lock was re-made (Breaking changes).
