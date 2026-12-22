# Tests that mirror the package

Base commit `58e52d9`, branch `main`. Proposed 2026-12-21, based on `../claude-instructions/testing.md` and a timed
run of the suite at that commit (1219 tests, 1153 passed, 66 skipped, 255 s on au002a, CPU, all extras). Breaking
changes are allowed, but only in `tests/` and in the two files that configure it; they are listed in
[Breaking changes](#breaking-changes).

Run a ticket with `/run-ticket docs/plans/tests-mirror-the-package.md <ID>` in a fresh session; review tickets marked
`+ review` with `/review-ticket docs/plans/tests-mirror-the-package.md <ID>` on a stronger model.
`ticket.py status docs/plans/tests-mirror-the-package.md` shows what's done and what's next.

## Goal

- **Done means:**
  - `tests/` mirrors `src/md_simulations/`: a module is tested by the file that bears its name, and nowhere else.
    Every module with behaviour of its own has `tests/<same path>/test_<name>.py`; no module is at zero.
  - Each such file holds 4–8 tests in the three slots of `testing.md`: the construction contract, the defining
    invariant, and one `pytest.raises` per `raise` a caller can reach.
  - No test file imports another test file. Shared setup is a fixture in the `conftest.py` of the narrowest
    directory that needs it; shared machinery that is not a fixture is a support module (no `test_` prefix),
    imported relatively.
  - Nothing in the suite asserts a timing, a speedup, a recompile count, or a statistic that is not checked against
    an exact or analytic counterpart; nothing tests an `examples/` script.
  - `pytest -q` finishes in **under 120 s** on a CPU box with every extra installed.
- **Confirmed by:**
  - `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
  - `.venv/bin/python -m pytest -q` — passes, prints a wall time under 120 s, and reports no error collected from a
    stale import.
  - The two layout checks in `docs/testing.md` (§ Checking the layout) print nothing: no module without a file, no
    file over 8 tests.
  - `pytest -rs` lists no skip that names a native force class (the native parity coverage is unchanged).
- **Out of scope:** any change to `src/`, except a bug a new test uncovers (then: its own commit, named in the
  ticket's report); new features; CI; the `simulations` repo; renaming or moving source modules to make the mirror
  prettier.

## Findings

Evidence: **reproduced** (run), **real data** (measured on this machine), **code** (read, not run).

| # | Finding | Root cause | Evidence | Ticket |
|---|---|---|---|---|
| 1 | 63 test files cover 110 modules; the tree is flat and thematic, not a mirror | `tests/test_cli.py` covers 4 `cli/` modules, `tests/test_replica_exchange.py` covers `core/remd/*` plus `config`, `tests/test_basins.py` covers three `analysis/` modules | reproduced | all |
| 2 | ~40 modules have no file of their own; `analysis/tica`, `analysis/fes`, `prep/*`, `engines/base`, `core/summary`, `core/reporters`, `native/pairs`, `native/registry` among them | no owner file, so no one noticed | reproduced | A20 C20 E20 N20 S20 |
| 3 | One module can hold 30–70 tests: `tracking.py` has 32 across two files, `cgschnet/potential.py` ~70 across five | thematic files grow without a per-file budget | code | G20 K20 |
| 4 | 11 test files import names from a sibling test file (`from test_engines import _ALA3_PDB`, `from .test_batch import _cloud`, `from test_cgschnet_potential import _write_checkpoint`) | shared setup went into whichever test file wrote it first | reproduced | H20 and the area tickets |
| 5 | 255 s wall clock; six files are 150 s of it: `test_replica_exchange` 48 s, `native/test_compile` 34 s, `test_equilibrate_h_bonds` 30 s, `test_packaging` 18 s, `test_cgschnet_dataset` 13 s, `native/test_potential` 12 s | REMD resume cases each run a fresh 4-replica simulation; `test_equilibrate_h_bonds` rebuilds its OpenMM system per test (1.6–2.1 s of setup × 14); `test_compile` compiles villin | real data | C21 N20 S20 K20 |
| 6 | Two files test `examples/` scripts, not the package: `test_cgschnet_engine_benchmark.py` imports and times `examples/torch_potentials/benchmark_cgschnet_engine.py`, `test_cgschnet_examples.py` the others | scripts were treated as modules | code | G20 |
| 7 | Efficiency and statistics are asserted as unit tests: `test_villin_kernels_stay_under_the_recompile_limit`, `test_batch_size_recompiles_little`, `test_samples_follow_the_canonical_ensemble_at_every_temperature` (5.8 s), ten `test_basins` cases that fit or bootstrap a planted series | no line between a unit test and a benchmark | code | A20 C21 N20 |
| 8 | Mirroring produces duplicate basenames (`test_potential.py` under `cgschnet/`, `torch_potentials/` and `native/`), which pytest's default import mode rejects without packages | only `native/` has an `__init__.py` today | code | H20 |
| 9 | `pyproject.toml` names five test files in `per-file-ignores`, and `docs/potentials.md`, `docs/mlcg-0.3.0-upgrade.md` and `CLAUDE.md` name test paths | paths are spelled out in four places | reproduced | H20 Z20 |

## Brief

What the tickets build together:

- **The tree** (H20): `tests/` becomes a package — `__init__.py` in `tests/` and in every subdirectory — mirroring
  `src/md_simulations/`. Module names are then `tests.core.remd.test_driver`, so duplicate basenames are fine and
  every intra-test import is relative.
- **The slots**: each file opens with the construction contract, holds exactly one test for the defining invariant,
  and closes with one `pytest.raises` per reachable `raise`. 4–8 tests, names that state the claim.
- **Fixtures and support**: `tests/conftest.py` keeps only what the whole tree uses (`sample_configs`, `write_yaml`,
  `cg_mapping_file`, `data_root`, and the new `ala3_pdb`); a package's own fixtures go in that package's
  `conftest.py`. Machinery that is not a fixture is a support module without the `test_` prefix:
  `tests/torch_potentials/native/parity.py`, `tests/torch_potentials/traj_util.py`, `tests/cgschnet/fakes.py`
  (today `tests/torch_potentials/cgschnet_fakes.py`), `tests/core/langevin_reference.py`.
- **The budget**: 120 s for the whole suite, with per-area ceilings named in each ticket. ~25 s of that is import
  and collection (torch, openmm, mdtraj), which no ticket can cut.
- **Kept against the rules, deliberately** (decision 5): `tests/test_packaging.py` (subprocess import-boundary
  checks) and the entry-point check in `tests/cli/test_main.py`, because `CLAUDE.md` makes both invariants, and both
  fail by returning a plausible working import rather than by raising.
- **Deleted, not moved**: benchmarks and example-script tests, recompile-count and speedup assertions, statistics
  without an exact counterpart, and the duplicate half of every pair of files that tests one module.

Done, for every ticket: its Done line holds; its Check passes; `docs/testing.md` says what the layout is; its heading
is marked done in the ticket's own commit.

## How to execute

1. Checks: `.venv/bin/ruff check . && .venv/bin/ruff format --check .`, then the ticket's own
   `.venv/bin/python -m pytest -q tests/<area>`. The full suite (`.venv/bin/python -m pytest -q`, ~4 min today) runs
   in H20, in every `+ review` ticket, and in Z20. Call `.venv/bin/python` directly, never `uv run`.
2. Generated files: none. `pyproject.toml` is shared — H20 rewrites its `per-file-ignores` and
   `[tool.pytest.ini_options]` once; an area ticket that needs a new `E402` ignore adds its own line there, so two
   area tickets must not run concurrently in the same checkout.
3. Rules: `../claude-instructions/testing.md` is the spec; `python-style.md` applies to tests too (test functions
   get a one-line docstring only). Never change `src/` to make a test pass — if a test finds a real bug, fix it in
   its own commit and say so. Never add a test for `prep/_vendor/`.
4. Spec: `../claude-instructions/testing.md` and, from H20 onwards, `docs/testing.md`. A deviation is written back
   into `docs/testing.md` in the same commit.
5. Ticket budget: 200k tokens per session. A ticket that would exceed it splits at a package boundary.
6. Recording: one commit per ticket, subject `<ID>: <what changed>`, which also appends ` — **done**` to the
   ticket's heading.

## Order

```
H20 ─┬─ C20 ─ C21        core, then remd
    ├─ K20 ─ K21        top level, then cli
    ├─ E20
    ├─ G20 ─ G21        cgschnet
    ├─ P20 ─ N20 ─┬─ N21  torch potentials, then native, then its kernels
    │           └─ N22
    ├─ A20
    └─ S20
                 Z20  close
```

What's left runs in this order: H20 C20 C21 K20 K21 E20 G20 G21 P20 N20 N21 N22 A20 S20 Z20. Area tickets are independent of each
other once H20 is in, but they share `pyproject.toml`, so run them one at a time in this checkout.

## Decisions taken; say if you want otherwise

1. **`tests/` becomes a package** (proposed): `__init__.py` everywhere, default import mode kept. Rejected:
   `importmode = "importlib"`, because it would leave every support-module import to be rewritten as a path hack;
   rejected: unique basenames (`test_native_potential.py`), because the mirror is the point.
2. **One file per module, not per class** (proposed): `core/remd/driver.py` gets one file even though it holds
   `ReplicaExchange` and the ladder helpers. Rejected: a file per public class, which re-creates thematic files.
3. **Trivial modules have no file** (proposed): a module that is only re-exports or a shim gets no file of its own
   and is listed in `docs/testing.md` as deliberate — `src/md_simulations/cli/__main__.py`, `src/md_simulations/torch_potentials/interop.py` (13 lines,
   one re-export, kept because it has a test today), `core/__init__.py`, `cgschnet/__init__.py`,
   `config/__init__.py`, `torch_potentials/__init__.py`, `native/__init__.py`, `calculators/__init__.py`,
   `sampling/__init__.py`, `prep/__init__.py`, `analysis/__init__.py`, `core/remd/__init__.py`. A package
   `__init__.py` with behaviour does get one, named `test_init.py`: `engines/__init__.py` (`build_engine`),
   `forcefields/__init__.py` (`resolve_forcefield_files`). `native/expressions/__init__.py` is 31 lines of re-exports and
   joins the list of files without a test (Z20 settled it).
4. **The layout is checked by two documented shell commands, not by a test** (proposed): `testing.md` forbids tests
   that validate the repo's own configuration, and a checker script would be new machinery in a repo whose shape is
   `src/ tests/ examples/ docs/`. The commands live in `docs/testing.md` § Checking the layout.
5. **`test_packaging.py` and the entry-point check stay** (proposed): `CLAUDE.md` makes the import boundaries and
   the `md-sim-*` aliases invariants of this package, and `CLAUDE.md` overrides the shared instructions where the
   two disagree. Both are the "exception worth naming": a broken boundary imports fine and only costs a core
   install later. H20 caps `test_packaging.py` at 15 s by giving each boundary one subprocess instead of several
   (decision 9).
6. **The native parity harness stays as it is** (proposed): `parity.py` and the seven fixture systems are the
   defining invariant of every kernel, and `pytest -rs` must keep listing no skip that names a force class. What
   goes is the parametrisation around it, not the comparison.
7. **Every zero is filled** (your decision): a module that ends this plan without a test file is a defect, even
   where the new file is four small tests (`cli/_output.py`, `native/geometry.py`, `core/logging.py`).
8. **120 s budget** (your decision), measured as the wall time `pytest -q` prints on this machine with every extra
   installed.
9. **`test_packaging.py` is capped at 15 s, and a test may spawn a boundary's subprocesses concurrently** (your
   decision, from H20's review): the file measures 11–14 s, and three of its six tests pay for an interpreter that
   imports torch and mdtraj — the gap is interpreter startup plus that import, not test logic, and the 120 s
   whole-suite budget is the number that matters. So the ceiling is 15 s, the shape rule is one *boundary* per
   test rather than one `subprocess.run`, and `test_import_order_is_free` keeps its two concurrent subprocesses.
   Z20 records the measured wall time against this ceiling; it does not re-tighten it.
10. **Two invariants C20 deleted are owed to K20 and E20** (your decision, from C20's review): the old
   `tests/test_freezing.py` also asserted `FrozenAtomsConfig`'s selection rule (names or indices, never both or
   neither) and that `Engine.build()` applies `config.frozen_atoms` while `build_system()` leaves the system
   alone. Both belong to another module's file under the mirror rule, so deleting them from the core file was
   right — but neither is asserted anywhere in the suite until its owner lands, and a zero is a defect
   (decision 7). K20 owns the first in `tests/config/test_base.py`, E20 the second in
   `tests/engines/test_base.py`; both Done lines name them, and neither ticket is done without them.
11. **K20 deletes what C21 left of `tests/test_replica_exchange.py`** (your decision, from C21's review): C21's
   own Done line lets it keep the four `replica_exchange` config-validation tests in place until K20 moves them,
   and K20 is not yet in, so the file survives as an 81-line remainder. It is the last thematic file at the top
   level, and the Goal is not met while it stands: K20's Touches now names its deletion, together with the
   cases moving into `tests/config/test_base.py`.
12. **Six invariants K20 deleted are owed to E20, G20 and K21** (your decision, from K20's review): K20 deleted,
   rather than moved, the tests of the old `tests/test_tracking.py`, `tests/test_run_layout.py` and
   `tests/test_preflight.py` that belong to modules other tickets own. Deleting them from K20's files was right
   under the mirror rule, but none is asserted anywhere in the suite until its owner lands, and a zero is a
   defect (decision 7), so each is named in the Done line of the ticket that owns it, as in decision 10:
   E20 owes `test_openmm_engine_logs_one_run` and `test_failed_simulation_marks_run_failed`, G20 owes
   `test_cgschnet_writer_logs_each_replica`, `test_replica_suffix_layout` and `test_cgschnet_facts`, K21 owes
   `check-job`'s exit codes and `--json` envelope (`test_cli_exit_codes_and_json`, with the `--require-gpu`
   half of `test_require_gpu`). All are recoverable with `git show 262329f^:<path>`. What K20 cut outright was
   cut rightly: `test_degrees_of_freedom` and the two speed cases live in `tests/core/test_thermo.py`,
   `test_tracking_location_defaults` and the per-engine `input_paths` cases moved into
   `tests/config/test_base.py`, and `config describe`'s input listing stays in the CLI file K21 rewrites.
13. **A private module drops its leading underscore in its test file's name** (your decision, from K20's
   review): `_extras.py` is tested by `tests/test_extras.py`, and `cli/_output.py` by `tests/cli/test_output.py`
   — the names K21's Touches already uses. `docs/testing.md` states the rule and its first layout command
   allows the underscore (`s|^\./(.*/)?_?([^/]+)\.py$|\1test_\2.py|`), so plan, docs and the check agree.
14. **`resolve_forcefield_files` raises nothing** (your decision, from K20's review): the plan's K20 step 5 said
   it "raises on an unknown one", but `forcefields/__init__.py` rewrites a name that is a file in
   `forcefields/` and passes every other entry — an OpenMM built-in, a caller's path, an unknown name — through
   unchanged, as its docstring says; OpenMM is what reports an unknown force field. K20 wrote the test to the
   source and left `src/` alone, which is right (the Goal puts `src/` out of scope); the plan's step was the
   inaccuracy and is corrected. With no `raise` to cover, the third slot is empty and
   `tests/forcefields/test_init.py` holds two tests rather than four: the module has one function and two
   behaviours, and a third test would restate one of them. Z20 does not pad it.
15. **The openawsem import shim is tested in `tests/engines/test_awsem.py`, and N21 deletes the native copy**
   (your decision, from E20's review): E20 wrote `test_the_import_shim_restores_the_names_openawsem_expects`
   while `tests/torch_potentials/native/test_awsem.py::test_import_shim_restores_the_removed_names` still holds
   a near-copy. `_patch_openawsem_imports` lives in `engines/awsem.py`, so the engines file is its home under
   the mirror rule, and E20 rightly left the native file alone — N21 owns its split. N21's step 3 and Done now
   name the deletion; the one surviving test keeps the native copy's two extra assertions (the `KeyError` on an
   unknown code, and `three_to_one("TRP")`).
16. **`make_config` is one fixture in `tests/conftest.py`, lifted by Z20** (your decision, from E20's review):
   K20 put it in `tests/config/conftest.py` and E20 copied it into `tests/engines/conftest.py`, since neither
   ticket may touch a file outside its Touches. Two packages need it, so the narrowest directory is `tests/`;
   the Brief's list of root fixtures gains it. Z20's Touches and a new step carry the lift, keeping the fuller
   docstring (the `:param kind:` line the engines copy dropped), and `docs/testing.md` lists it with the other
   root fixtures.
17. **Two of E20's sub-items are covered elsewhere or deliberately untested** (your decision, from E20's
   review): step 2's "`ModuleNotFoundError` from a missing extra carries `EXTRA_HINT`" is not `base.py`'s
   behaviour at all — it is `engines/__init__.py`'s `reraise_missing_extra` guard, asserted by
   `tests/test_packaging.py::test_engines_without_openmm_names_the_simulate_extra` (in a subprocess, the only
   honest way to block openmm) and by `tests/test_extras.py`'s two `reraise_missing_extra` tests. It is covered,
   and E20 was right not to add a third, reload-based copy. Step 5's "a missing beta table raises there" has no
   test: the raise comes from inside openawsem, which is not installed here, so the assertion would be a blind
   guess behind a permanent skip; the half that is this repo's own — the `_working_directory` chdir the tables
   need — is asserted in `tests/engines/test_awsem.py`. Z20 names the beta table in its gap list.
18. **Two of G21's sub-items describe behaviour the source does not have** (your decision, from G21's review):
   step 3's "a residue with no CA raises; caps are exempt" is not `topology.py`'s behaviour — `protein_beads`
   raises only on a residue that is neither standard nor in `RESIDUE_ALIASES`, and the caps are not exempt from
   that (`ACE` and `NME` have no alias, so they raise too); a residue that merely lacks its CA fails later in
   `protein_neighbor_lists` with a bare `KeyError`, which is not an error mode the interface documents. Step 5's
   "fine-tuning ... freezes what the config says" is not `finetune.py`'s behaviour either: the module takes a
   model file rather than a config and never touches `requires_grad` (the freezing in this repo is
   `cgschnet/native.py` and `potential.py`, for evaluation). G21 wrote both files to the source and left `src/`
   alone, which is right; the plan's steps were the inaccuracy and are corrected, as in decision 14.
19. **The empty-dihedral crash G21 found is a real bug, fixed in the review's commit** (your decision, from
   G21's review): `prior_neighbor_lists` built its omega mask as `torch.tensor([...])`, which is float32 when
   the list is empty, so a molecule with no dihedral — fewer than four beads in a chain — died at `~omega` with
   `TypeError: ~ (operator.invert) is only implemented on integer and Boolean-type tensors`, on the
   `build_dataset` and `build_priors` paths. The fix is `dtype=torch.bool` on that one call (the list already
   holds Python bools, so nothing else moves), and the assertion rides in `test_omega_is_its_own_term`, which
   keeps `tests/cgschnet/test_topology.py` at eight tests. G21 was right to use four beads and leave `src/`
   alone under the ticket; the Goal allows the fix its own commit, as C20 had.
20. **`tests/test_cgschnet_masses.py` is G21's to move** (your decision, from G21's review): no ticket's Touches
   names it, so the last thematic file of the cgschnet area would have survived the plan at the top level.
   `cgschnet/masses.py` is a cgschnet module, so `tests/cgschnet/test_masses.py` is its home under the mirror
   rule, and G21 moved the file unchanged (a pure rename, 51 lines, five tests). The review also restored the
   one invariant G21's thinning left nowhere: `dataset.py`'s summary-text fallback for a run without
   `run_facts.json`, whose thousands separator is a silent wrong number, is asserted again in
   `tests/cgschnet/test_dataset.py` as its eighth test.
21. **Three invariants of `native/test_build_spec.py` are owed to N20, which deletes it** (your decision, from
   P20's review): P20 rewrote `tests/torch_potentials/test_build.py` without carrying over everything the native
   file holds, and N20 deletes that file. Most of it is not orphaned — the Martini and PureLiquid
   `NotImplementedError` live in `tests/engines/test_martini_openmm.py` and `test_pure_liquid.py`, the cgschnet
   one is the same `build.py` raise P20 asserts for `gromacs_native`, `system_spec`'s `UnsupportedForceError` is
   N20's `test_spec.py` (it is never raised by `build_spec`'s own code), the mdtraj topology is what P20's routing
   tests already pass, and "no template found" is OpenMM's error, not an error mode this interface documents. Three
   are at zero the moment the file goes: `_with_constraints`' "engine has no 'constraints' setting" `ValueError`
   (`build.py:120`); `AmberEngine.scoring_system` applying the config's constraints as constraints and passing
   given positions through; and an explicit-solvent config scoring in vacuum (no water, no box, no GB force), which
   is the sharp case of `scoring_system`'s "no added atoms or box". N20's Touches therefore reaches into
   `tests/torch_potentials/test_build.py` (the first, as a row of its existing raises table — the file is at its
   eight-test ceiling) and `tests/engines/test_amber.py` (the other two, which belong to `engines/amber.py` under
   the mirror rule and are the only tests that engine's `scoring_system` has), and its Done line names all three.
22. **`fixture_systems` lives in `tests/torch_potentials/conftest.py`** (your decision, from P20's review): P20
   deleted `tests/torch_potentials/native/conftest.py` and lifted the fixture to the parent, because
   `test_protocol.py`, `test_hydrogens.py` and `test_mapped.py` need the same systems — the narrowest directory
   that needs it is now `torch_potentials/`. The native tests inherit it unchanged (473 pass, no skip names a force
   class). N21's step 2 said the fixture "stays in `tests/torch_potentials/native/conftest.py`"; that file is gone,
   and the step is corrected. The parent conftest importing `.native.parity` is accepted: `parity.py` stays where
   decision 6 puts it, and only the import direction inverts.
23. **P20's 15 s area ceiling is informational, not re-tightened** (your decision, from P20's review):
   `pytest -q tests/torch_potentials --ignore=native` measures 14.3-16.2 s, because the session-scoped
   `fixture_systems` builds all seven parity systems (5.8 s) and that cost is charged to whichever area runs first
   — in the full suite it is paid once and shared with `native/`. Trimming it would mean a per-name fixture, which
   decision 6 rules out. As with decision 9, Z20 records the measured number against the ceiling and does not
   re-tighten it.
24. **Compiled-equals-eager stays on the vacuum fixture, and the GB compile gap is recorded, not closed** (your
   decision, from N20's review): N20 moved that test from ala2 OBC2 to ala2 vacuum (20 s → 7 s), so `custom_gb` —
   the costliest kernel — is compiled nowhere in the suite. The trade is accepted: `energy.py` compiles one
   wrapper per collation group, so the compile path itself is kernel-independent; a compiler failure warns and
   evaluates eagerly, which `test_only_compiler_failures_fall_back_to_eager` pins; and the full suite already
   measures 121.7 s against the 120 s budget, which the OBC2 case would push towards 135 s. What is unchecked is
   narrow and named in Z20's gap list: a kernel that compiles to a *wrong value* rather than failing would not be
   caught for `custom_gb`.
25. **Of the three gaps N20 names, one is restored, one is recorded and one is not a gap** (your decision, from
   N20's review): (a) the deleted `test_awsem_beads_report_every_force` is not AWSEM parity — `native/
   test_awsem.py` still asserts every bead force against OpenMM and the whole-system energy and forces through
   the virtual sites. What is at zero is only `energy_terms` over a source-mapped system with virtual sites, and
   it needs the `awsem` extra, which is not installed here, so writing it would hide it behind a permanent skip
   (decision 17): Z20's gap list names it and N21 does not owe it. (b) Cutting the seven-fixture mixed-precision
   error grid is what the plan asks for, and the raises and the `build_potential` routing are covered in
   `native/test_potential.py` and `torch_potentials/test_build.py`; the one invariant there that returns a
   plausible wrong number — the pair kernels take their distances from the float64 positions — is restored in the
   review's commit as two lines of `test_batch.py`'s existing `pair_dtype` test (the mixed-against-double error
   10 nm from the origin is the error at it, to 1e-9; casting the positions raises it by 3e-4), so the file stays
   at eight tests. (c) The inference-mode check by cache-entry identity is the same invariant checked at its
   mechanism instead of through the profiler, and is better, not weaker; the partial-group case it drops fails
   loudly (an inference tensor cannot be saved for backward), so it is not an invariant that keeps its test.
26. **The explicit-solvent `NotImplementedError` belongs to `test_build.py`** (your decision, from N20's review):
   the raise is `build_potential`'s native-route guard in `torch_potentials/build.py` ("explicit solvent is
   periodic and would be scored in vacuum"), not `NativePotential`'s, so under the mirror rule its home is that
   module's raises table, where N20 put it beside the `_with_constraints` `ValueError` of decision 21. N20's
   step 5 listed it in `test_potential.py`; the step was the inaccuracy and is corrected, as in decisions 14 and
   18. `test_potential.py` holds its eight tests without it.
27. **Of the invariants N21's deletion of `native/test_awsem.py` orphans, two are restored, two go on the gap
   list** (your decision, from N21's review): restored, because neither needs the `awsem` extra or villin —
   the glycine and proline bead shapes (`IGL` has no `CB`, `IPR` no `H`), as three assertions of
   `tests/engines/test_awsem.py::test_each_residue_gives_the_beads_prepare_pdb_would`, which keeps that file at
   eight tests (precedent decision 20); and, as two lines of N21's own combined test, the three beta
   `CustomHbondForce`s and the associative-memory term as one force beside the default ones, which the thinning
   dropped, so a `memory_pdbs` that silently did nothing would have passed. Recorded instead, because both need
   villin plus the extra, `fixture_systems` lives in `tests/torch_potentials/conftest.py` out of reach of
   `tests/engines/`, and that file is at its ceiling: `build_system` on a bead PDB giving the force list and
   energy of `scoring_system` (`test_build_system_and_scoring_build_the_same_system`), and the scoring system's
   virtual sites being exactly the `source == -1` beads, as three-particle averages. Writing either here would
   hide it behind a permanent skip, as decisions 17 and 25(a) already settled; Z20's step 4 names both.
28. **The AWSEM bead-system test stays in `tests/torch_potentials/native/kernels/test_custom_compound.py`**
   (your decision, from N21's review): it spans four kernels, so under the mirror rule it has no single home,
   and splitting it per kernel would mean building villin's AWSEM system four times behind a shared
   `kernels/conftest.py` fixture. `custom_compound` evaluates most of AWSEM's forces, `docs/testing.md` records
   the placement with its reason, and the deviation costs one test rather than four. N21's `kernels/conftest.py`
   is likewise not created: `fixture_systems` is inherited from `tests/torch_potentials/conftest.py`
   (decision 22), so the file would hold nothing (decision 3's rule against a file with no content of its own).

## H. Harness

### H20. The test tree becomes a mirrored package (sonnet + review) — reproduced — **done**

- **Touches:** new `tests/__init__.py` and one per subdirectory; `tests/conftest.py` (99 lines, add `ala3_pdb`);
  `tests/torch_potentials/conftest.py` (63); `tests/torch_potentials/native/conftest.py` (17);
  `tests/torch_potentials/traj_util.py` → relative imports; `tests/test_packaging.py` (232, 12 tests → 6);
  `pyproject.toml` (`[tool.ruff.lint.per-file-ignores]` l. 25–32, `[tool.pytest.ini_options]` l. 34); new
  `docs/testing.md`; `docs/index.md`.
- **Read:** `../claude-instructions/testing.md` (whole); this plan's Brief and Decisions.
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check .`; `.venv/bin/python -m pytest -q` (full
  suite, every existing test still collected and passing); `.venv/bin/python -m pytest -q tests/test_packaging.py`
  under 15 s (decision 9).
- **Done:** the full suite passes with `tests/` as a package and no file importing a sibling test file by a bare
  name; `docs/testing.md` states the layout, the three slots, the support-module convention, the 120 s budget and
  the two layout commands; `test_packaging.py` holds 6 tests and runs in under 15 s.
- **Risks:** `tests/__init__.py` changes what pytest puts on `sys.path`, so a bare `from traj_util import …` fails
  at collection → run the full suite, not a subset; `test_packaging.py` spawns subprocesses that import
  `md_simulations` from the repo, which must still work from the package tree → `test_import_order_both_ways`;
  `per-file-ignores` paths that no longer exist are silently dead → `ruff check .` after the rename.
- **Stop if:** the package tree needs `importmode` or `consider_namespace_packages` to collect — that is decision 1
  and comes back to the user.

This ticket moves no test between files and deletes none, apart from `test_packaging.py`'s duplicates. It only makes
the tree a package so the area tickets can move files freely.

1. Add `tests/__init__.py` and an `__init__.py` to `tests/fixtures`'s siblings — every existing and every
   directory the Order creates later is added by its own ticket. Rewrite the eleven sibling-test imports of
   finding 4 as relative imports of the file they name, unchanged otherwise; the area tickets replace them properly.
2. `tests/conftest.py`: add `ala3_pdb() -> str`, the `_ALA3_PDB` text now in `tests/test_engines.py` (l. 51–…), and
   point the four importers at the fixture. Keep the existing four fixtures; add nothing else.
3. `git mv tests/torch_potentials/cgschnet_fakes.py tests/cgschnet/fakes.py` and
   `git mv tests/langevin_reference.py tests/core/langevin_reference.py`, creating those directories with their
   `__init__.py`; update the importers relatively.
4. `test_packaging.py`: one subprocess per boundary instead of per module — merge `test_import_order_both_ways`'s
   two parametrisations and the three `test_*_imports_before_*` cases into `test_core_install_imports_no_extras`
   and `test_import_order_is_free`; keep `test_annotations_do_not_import_engines` and the `EXTRA_HINT` cases. 6
   tests, one boundary per test — a test may spawn that boundary's subprocesses concurrently (decision 9).
5. `pyproject.toml`: `per-file-ignores` keys become the new paths (keep `E402` only where an `importorskip`
   precedes an import); `[tool.pytest.ini_options]` keeps `testpaths = ["tests"]` and gains nothing else.
6. `docs/testing.md`, about 60 lines: the mirror rule, the three slots, 4–8 tests, the support-module convention,
   the fixture-locality rule, the 120 s budget with today's 255 s baseline, decision 3's list of modules with no
   file of their own and why, decision 5's two named exceptions, and § Checking the layout with the two commands
   (a `comm` of module paths against test paths; a `grep -c '^def test_'` filtered to counts above 8). Link it from
   `docs/index.md`.

## C. Core

### C20. core/ gets one file per module (sonnet + review) — code — **done**

- **Touches:** new `tests/core/test_forces.py`, `test_freezing.py`, `test_integrators.py`, `test_logging.py`,
  `test_reporters.py`, `test_runner.py`, `test_summary.py`, `test_system.py`, `test_thermo.py`,
  `test_torch_integrators.py`, new `tests/core/conftest.py`; deletes `tests/test_forces.py` (99),
  `tests/test_freezing.py` (165), `tests/test_torch_integrators.py` (139), `tests/test_core_smoke.py` (127).
- **Read:** `../claude-instructions/testing.md`; `CLAUDE.md` § Project shape (`core/`).
- **Check:** `.venv/bin/python -m pytest -q tests/core` (under 12 s); `.venv/bin/ruff check . && .venv/bin/ruff
  format --check .`.
- **Done:** ten files, 4–8 tests each; `core/logging.py`, `core/reporters.py`, `core/runner.py`, `core/summary.py`,
  `core/system.py`, `core/integrators.py` have a file for the first time; `tests/core` runs in under 12 s.
- **Risks:** `core/thermo.SpeedClock` reads the wall clock → inject `now=` rather than sleeping
  (`test_speed_clock_uses_the_clock_it_is_given`); `write_simulation_summary` opens an OpenMM `Simulation` →
  build one 50-particle system once in `tests/core/conftest.py`; `core/freezing` and `sampling/resample_h_bonds`
  share a frozen-atom invariant that must not be tested twice (it belongs to `freezing`).
- **Stop if:** a module turns out to have no reachable behaviour of its own (then it is decision 3, not a file).

Today `core/` is covered by four thematic files; six of its ten modules have none.

1. `test_forces.py`, `test_freezing.py`, `test_torch_integrators.py`: keep the existing tests that match a slot,
   cut the rest to 8. `test_torch_integrators.py` keeps the comparison against `langevin_reference` as its
   invariant and drops the parametrised seed grid.
2. `test_system.py`: `BuiltSystem.simulation(...)` builds a `Simulation` whose integrator, temperature, timestep
   and platform are what the arguments said; a bad platform name raises.
3. `test_summary.py`: `write_simulation_summary` writes every section a config declares (read the sections back by
   name, not by a golden file), and `run_facts.json` round-trips through `run_layout`.
4. `test_reporters.py`: `ForceReporter` writes `(frames, n, 3)` at its interval; `TrackerReporter` emits one metric
   row per report; `add_standard_reporters` attaches the reporters the config asks for.
5. `test_runner.py`, `test_logging.py`, `test_integrators.py`, `test_thermo.py`: the construction contract and the
   one invariant each — `run_simulation_loop` advances exactly `num_steps`; `RelativeTimeFormatter` renders a
   monotone elapsed field; each integrator name maps to its OpenMM class and an unknown one raises;
   `degrees_of_freedom` counts constraints and `kinetic_temperature` inverts it exactly.
6. `tests/core/conftest.py`: `argon_system` (50 particles, no solvent) and `simulation`, session-scoped, replacing
   the per-test builds.

### C21. core/remd/ gets three files and loses its simulations (sonnet + review) — real data — **done**

- **Touches:** new `tests/core/remd/test_driver.py`, `test_exchange.py`, `test_io.py`, new `tests/core/remd/conftest.py`,
  new `tests/core/remd/__init__.py`; deletes `tests/test_replica_exchange.py` (627, 26 tests, 48 s).
- **Read:** `../claude-instructions/testing.md` § What is not a unit test; `docs/analysis.md` § replica exchange.
- **Check:** `.venv/bin/python -m pytest -q tests/core/remd` (under 12 s); then the full suite.
- **Done:** three files, 4–8 tests each, together under 12 s; the resume rules each have exactly one test; the
  canonical-ensemble sampling test is gone; `config` validation of `replica_exchange` has moved to
  `tests/config/test_base.py` (K20 owns it, so C21 only deletes it there if K20 is already in — otherwise C21 leaves it
  and K20 picks it up).
- **Risks:** a resume that silently restarts from step 0 returns plausible files → `test_resume_continues_the_same
  _trajectory` asserts on the frames, not on the file count; truncation off by one frame → `test_io` checks the
  exact frame index; the ladder's endpoints drifting → `test_geometric_ladder_endpoints`.
- **Stop if:** cutting the resume cases to one file would drop a rule that `io.py` enforces and `driver.py` does
  not — then split the rule between the two files rather than dropping it.

`test_replica_exchange.py` is the single most expensive file (48 s): each resume case runs a fresh four-replica
simulation, and `test_samples_follow_the_canonical_ensemble_at_every_temperature` (5.8 s) is a statistics test.

1. `test_exchange.py` (numpy only, milliseconds): the hand-computed swap probability, downhill swaps accepting
   without overflow, parity alternation keeping `replica_at` a permutation, and the scripted round-trip. Drop
   `test_equal_temperatures_always_accept` (a corollary of the hand-computed case) and `test_stats_record_acceptance`.
2. `test_io.py`: `FrameWriter` writes what it says; truncation cuts DCD, CSV and `.npy` back to the checkpoint's
   step exactly; a checkpoint round-trips including `run_ids`; a file behind the checkpoint raises, once, with the
   file named.
3. `test_driver.py`: one two-replica, ~200-step run in a session fixture, reused by every test — the lifecycle
   (`run_tracked` writes the recorded outputs), resume equals a straight run on the same seed, resume may extend
   `num_steps`, a changed ladder or a barostat raises.
4. Delete: the canonical-ensemble test (decision 7 of `testing.md`), `test_exchange_moves_temperatures_not
   _coordinates`'s parametrisation down to one case, and `test_target_files_match_plain_md` (`run_layout` owns it).

## K. Top level and the CLI

### K20. The top-level modules get one file each (sonnet + review) — code — **done**

- **Touches:** new `tests/test_tracking.py` (replacing `tests/test_tracking.py` 300 and
  `tests/test_csv_tracker.py` 286), `tests/test_run_layout.py` (rewritten from 190),
  `tests/test_workspace.py` (175), `tests/test_preflight.py` (472), `tests/test_mcp_server.py` (353),
  `tests/test_units.py` (22), new `tests/test_extras.py`, new new `tests/config/test_base.py`,
  new `tests/config/test_load.py`, new `tests/config/conftest.py`, new `tests/forcefields/test_init.py`; deletes
  `tests/test_csv_tracker.py`, `tests/test_config.py` (158), `tests/test_replica_exchange.py` (the 84-line
  config-validation remainder C21 left, decision 11).
- **Read:** `../claude-instructions/testing.md`; `CLAUDE.md` § Project shape (`tracking.py`, `run_layout.py`,
  `workspace.py`, `preflight.py`, `mcp_server.py`).
- **Check:** `.venv/bin/python -m pytest -q tests/test_tracking.py tests/test_run_layout.py
  tests/test_workspace.py tests/test_preflight.py tests/test_mcp_server.py tests/test_units.py
  tests/test_extras.py tests/config tests/forcefields` (under 10 s).
- **Done:** `tracking.py` is tested in one file of at most 8 tests, not 32 across two; `preflight.py` keeps its
  parse and check contracts in 8; `_extras.py` and `forcefields/__init__.py` have a file for the first time;
  `config/base.py` owns every config-validation test, including the `replica_exchange` cases C21 released.
  `tests/config/test_base.py` **must** assert `FrozenAtomsConfig`'s selection rule — names or indices, never both
  and never neither (and no repeated index) — the assertion C20 deleted with the old `tests/test_freezing.py`
  (decision 10). It is not optional and the ticket is not done without it.
- **Risks:** `select_tracker`'s precedence (flag > workspace > csv) is three branches and one of them is the
  default → `test_select_tracker_precedence`; a plugin that raises `ImportError` must become `TrackerError`, not
  propagate → `test_broken_plugin_is_a_tracker_error`; `run_layout` names files other modules read back →
  `test_outputs_match_disk`.
- **Stop if:** the `preflight` cases cannot be cut to 8 without losing a `skipped`-vs-`fail` distinction — then say
  which, and keep the file at 9 with a one-line reason.

1. `test_tracking.py`: the `Tracker`/`TrackedRun` interface (a fake tracker in the file), `CsvTracker`'s layout
   (`metrics.csv` as `step,key,value`, `run.json`), `load_tracker` for `"csv"` and for an entry point,
   `select_tracker`'s precedence, `open_runs` for the single and the replica-group case, and the two `TrackerError`
   paths. 8 tests, replacing 32.
2. `test_run_layout.py`: every name the layout owns in one test against a written directory; `replica(k, names)`;
   `outputs()`; `write_facts`/`read_facts` round-trip; the REMD and MD cases come from fixtures here, not from
   `test_replica_exchange` and `test_tracking`.
3. `test_preflight.py`: `parse_script` (directive forms, exports, run options) in two tests; `check_job` for a
   correct script, for each failure class (partition, venv, gres, config, input path, output dir) merged into one
   table-driven test per class, and one for `skipped` never being a pass. 8 tests, replacing 27.
4. `tests/config/test_base.py`: the discriminated union builds each engine's config from `sample_configs`; a
   missing required field, an unknown engine and an invalid `replica_exchange` each raise;
   `summary_sections()` names every field a config declares; `input_paths()` returns what is marked.
   `test_load.py`: YAML load, a syntax error, a data-root override.
5. `test_extras.py`: `extra_hint` names the extra; `reraise_missing_extra` turns a `ModuleNotFoundError` for a
   listed module into the hint and leaves anything else alone. `tests/forcefields/test_init.py`:
   `resolve_forcefield_files` resolves a shipped name and passes everything else — an OpenMM built-in, a
   caller's path, an unknown name — through unchanged (it has no `raise`; decision 14).
6. `test_mcp_server.py` and `test_workspace.py`: cut to 8 each, keeping the envelope contract, `new_config`
   refusing an output outside `config_dir`, and `McpUnavailable`; drop the per-tool repetition.

### K21. cli/ gets one file per module (sonnet) — code — **done**

- **Touches:** new `tests/cli/test_main.py`, `test_config_cmds.py`, `test_dispatch.py`, `test_output.py`,
  new `tests/cli/conftest.py`, new `tests/cli/__init__.py`; deletes `tests/test_cli.py` (577, 37 tests).
- **Read:** `docs/agents.md` § the CLI contract; `CLAUDE.md` § Project shape (`cli/`).
- **Check:** `.venv/bin/python -m pytest -q tests/cli` (under 5 s).
- **Done:** four files, 4–8 tests each; the alias/dispatch-table check lives in `test_dispatch.py` (decision 5);
  `src/md_simulations/cli/_output.py` has a file for the first time (decision 13 names it `test_output.py`).
  `test_main.py` **must** assert `check-job`'s exit codes — 0 for a passing script, 1 for a failing one, 2 for a
  missing one, and 1 for `--require-gpu` on a script with no GPU request — and that `--json` prints the envelope
  with one entry per check; K20 deleted those assertions with the old `tests/test_preflight.py` and nothing else
  asserts them (decision 12). They are not optional and the ticket is not done without them.
- **Risks:** `--json` on failure must still exit 1 with the envelope → `test_failure_envelope`; a passthrough verb
  must keep `sys.argv[0]` as `md-sim-<verb>` → `test_passthrough_sets_argv0`; help must import no torch →
  `test_help_imports_no_torch` (one subprocess, kept).
- **Stop if:** a `config` verb's behaviour is only covered by a test that spawns the CLI as a subprocess and cannot
  be reached in-process.

1. `test_output.py`: `emit` in both modes; `fail` writes the error envelope and the exit code; human mode goes to
   stderr. 4 tests.
2. `test_dispatch.py`: the `VERBS` table maps each verb to an importable target; `sys.argv[0]` is set; the 15
   `md-sim-*` entry points in `pyproject.toml` match the table (decision 5); an unknown verb is a usage error.
3. `test_main.py`: `--help` lists commands and groups; `--json` enumerates the surface; a group without a verb
   lists its verbs; `run` prints one object and propagates the exit code; `run` picks the tracker by precedence.
   8 tests, folding the six `test_run_*` tracker cases into two.
4. `test_config_cmds.py`: `schema`, `validate` (good, every error listed, YAML syntax), `describe` (paths
   resolved, with and without a data root), `ls`, `new` (writes a valid config, refuses to overwrite, rejects an
   unknown key). 8 tests.

## E. Engines

### E20. engines/ gets one file per engine (sonnet + review) — code — **done**

- **Touches:** new `tests/engines/test_init.py`, `test_amber.py`, `test_awsem.py`, `test_base.py`,
  `test_constraints.py`, `test_gromacs_input.py`, `test_gromacs_native.py`, `test_martini_openmm.py`,
  `test_pure_liquid.py`, new `tests/engines/conftest.py`, new `tests/engines/__init__.py`; deletes `tests/test_engines.py`
  (136).
- **Read:** `docs/engines.md`; `CLAUDE.md` § Project shape (`engines/`).
- **Check:** `.venv/bin/python -m pytest -q tests/engines` (under 15 s).
- **Done:** nine files; seven engines that had no file have one; `build_engine`'s dispatch is tested once, in
  `test_init.py`. `tests/engines/test_base.py` **must** assert that `Engine.build()` applies
  `config.frozen_atoms` (`engines/base.py:62-65`) while `build_system()` leaves the masses alone — the assertion
  C20 deleted with the old `tests/test_freezing.py` (decision 10). It is not optional and the ticket is not done
  without it. The same file also owes the two run-level invariants K20 deleted (decision 12): an OpenMM engine's
  `run()` is **one finished tracked run** with its energies, tags and artifacts
  (`test_openmm_engine_logs_one_run`), and an exception during the simulation ends that run as `failed` and
  propagates (`test_failed_simulation_marks_run_failed`); both are at zero in the suite until they land.
- **Risks:** an engine that needs a force field or a `.gro`/`.top` on disk → build the smallest input in
  `tests/engines/conftest.py` from `ala3_pdb`, and skip (never pass) where a file is genuinely unavailable;
  `scoring_system` must build a non-periodic system with no added atoms → one test per engine that implements it,
  and `pytest.raises(NotImplementedError)` for those that do not; atom order from a freshly built system differs
  from a stored PDB, so compare by name, not by index.
- **Stop if:** an engine cannot be built without the data root — then its file skips on the `data_root` fixture and
  says so in its docstring.

1. `test_init.py`: `build_engine` returns the class each config asks for (one parametrised test over the seven
   configs), and an unknown engine raises.
2. `test_base.py`: `OpenMMEngine.build()` applies `config.frozen_atoms`; `run()` writes the layout's outputs;
   `scoring_system` is abstract and raises `NotImplementedError` on a subclass that does not implement it;
   `ModuleNotFoundError` from a missing extra carries `EXTRA_HINT`.
3. `test_constraints.py`: `constrained_bond_parameters` returns every constrained bond's length and the parameters
   the system holds; `constraints="none"` leaves every bond a spring.
4. `test_amber.py`: `resolve_constraints` maps each scheme and raises on an unknown one; the built system's
   constraint count matches the scheme; `scoring_system` adds no atoms and has no box.
5. `test_awsem.py`: the bead mapping from all-atom positions; the openawsem shims are applied inside
   `engines/awsem.py` (`_patch_openawsem_imports`, `_working_directory`); a missing beta table raises there and
   nowhere else.
6. `test_gromacs_input.py`, `test_gromacs_native.py`, `test_martini_openmm.py`, `test_pure_liquid.py`: the
   construction contract, the one invariant each (`_parse_mdp` round-trip; the `.top` include path; the liquid
   box's density), and the error the interface documents. 4–5 tests each.

## G. CGSchNet

### G20. cgschnet potential, fast forces and engine (sonnet + review) — code — **done**

- **Touches:** new `tests/cgschnet/test_potential.py`, `test_fast_forces.py`, `test_native.py`, `test_engine.py`,
  `test_map.py`, `test_embeddings.py`, `test_reexport.py`, new `tests/cgschnet/conftest.py`; deletes
  `tests/torch_potentials/test_cgschnet_potential.py` (857, 62 tests),
  `tests/torch_potentials/test_cgschnet_fast_forces.py` (209), `tests/torch_potentials/test_cgschnet_mlcg.py` (91),
  `tests/torch_potentials/test_cgschnet_regression.py` (237),
  `tests/torch_potentials/test_cgschnet_examples.py` (190),
  `tests/torch_potentials/test_cgschnet_engine_benchmark.py` (106),
  `tests/torch_potentials/native/test_cgschnet_native.py` (322), `tests/test_cgschnet.py` (227).
- **Read:** `docs/potentials.md` § CGSchNet (l. 300–400); `CLAUDE.md` § Torch potentials, § `cgschnet/`;
  `docs/plans/cgschnet-fast-forces.md` § Decisions.
- **Check:** `.venv/bin/python -m pytest -q tests/cgschnet` (G20's files under 10 s); then the full suite.
- **Done:** `cgschnet/potential.py` is tested in one file of at most 8 tests, not ~70 across five; no test imports
  an `examples/` script; `fast_forces`, `native`, `map`, `embeddings`, `reexport` each have their own file;
  `test_module_does_not_import_mlcg` survives, in `test_potential.py`. `test_engine.py` also owes the three
  invariants K20 deleted (decision 12), all at zero until they land: the incremental trajectory writer logs every
  saved frame to its own replica's run, in that replica's units
  (`test_cgschnet_writer_logs_each_replica`); `_replica_suffix` is `""` for one replica and `_NN` for several
  (`test_replica_suffix_layout`); and a CGSchNet run's `run_facts.json` records 0 constraints — not a missing
  value — with its bead count and target temperature (`test_cgschnet_facts`).
- **Risks:** the fast path falls back silently on failure → `test_required_fast_forces_raise_rather_than_fall_back`;
  a bead permutation applied in the wrong direction gives plausible forces →
  `test_forces_undo_the_permutation`; an empty prior term collapses to a length-0 energy instead of raising →
  `test_unpruned_empty_term_raises`; `to()` must clear the static-batch cache → `test_to_clears_the_cache`.
- **Stop if:** cutting `test_cgschnet_potential.py` to 8 would drop a case that `docs/potentials.md` or
  `docs/mlcg-0.3.0-upgrade.md` cites by name — then move it to the module that owns it rather than deleting it.

The 62 tests of `test_cgschnet_potential.py` cover four different modules: the potential, the checkpoint loader
(`CGSchNetCheckpoint`, which lives in the same source module), the fast-force switch, and the bead permutation.

1. `test_potential.py` (8): satisfies `PotentialLike`; batched equals per-frame and a single frame is a scalar;
   `gradcheck` and double backward; the permutation round-trips and its four rejections become one
   `pytest.raises` table; `to()` moves dtype and clears the cache; `test_module_does_not_import_mlcg`.
2. `test_fast_forces.py` (6): `FastForces` returns the current forces within `1e-3·max|F|`; it undoes the
   permutation; chunking by frame count does not change the answer; `fast_forces=False` keeps it off;
   `fast_forces=True` raises on CPU and on a capture failure; `to()` drops the fast path.
3. `test_native.py` (6): the `"cgschnet"` kernel registers itself; `from_config` builds the spec; a collated batch
   of two systems gives the same energies as one at a time; an unsupported term raises naming the class.
4. `test_engine.py` (6): the engine builds from its config, writes the layout's outputs, opens one tracked run per
   replica, and loads its checkpoint exactly once with its own `model_device`.
5. `test_map.py`, `test_embeddings.py`, `test_reexport.py` (4–5 each): the slicing map from `cg_mapping_file`; the
   embedding table's round-trip and its rejection of an unknown bead; `reexport` strips the force heads and
   installs the legacy shims.
6. `tests/cgschnet/conftest.py`: the new `tests/cgschnet/fakes.py` (H20 moves it) wired as `potential`, `coords` and
   `checkpoint_dir` fixtures. Delete the two example-script files outright (finding 6); the benchmark scripts stay
   in `examples/` and are run by hand.

### G21. cgschnet dataset, priors and fine-tuning (sonnet + review) — code — **done**

- **Touches:** new `tests/cgschnet/test_dataset.py`, `test_dataset_io.py`, `test_topology.py`, `test_priors.py`,
  `test_priors_merge.py`, `test_priors_cli.py`, `test_finetune.py`; deletes `tests/test_cgschnet_dataset.py` (518,
  30 tests, 13 s), `tests/test_cgschnet_priors.py` (522, 22 tests), `tests/test_cgschnet_finetune.py` (129),
  `tests/torch_potentials/test_cgschnet_dataset_checkpoint.py` (103); moves `tests/test_cgschnet_masses.py`
  unchanged to `tests/cgschnet/test_masses.py` (decision 20).
- **Read:** `docs/engines.md` § fine-tuning; `CLAUDE.md` § `cgschnet/`.
- **Check:** `.venv/bin/python -m pytest -q tests/cgschnet` (G20 + G21 together under 20 s; measured 21–31 s,
  ~8 s of it mlcg's first import, which the Brief's import allowance covers — Z20 records the number).
- **Done:** seven files, 4–8 tests each; `topology.py`, `priors_merge.py`, `priors_cli.py` have a file for the
  first time; the `.h5` energy-unit contract is tested once, in `test_dataset_io.py`.
- **Risks:** the `.h5` `energy_unit` attribute and the arrays must be in the model's unit — a mismatch is a silent
  factor of 4.184 → `test_h5_arrays_are_in_the_models_unit`; a prior fitted on pooled lengths must cover every
  tuple it claims → `test_coverage_reports_what_a_refit_missed`; `scipy`'s `curve_fit` warns and returns a
  plausible fit on a degenerate sample → assert on the fitted parameter, not on convergence.
- **Stop if:** a test needs a real checkpoint from the data root — then it uses the `data_root` fixture and skips
  without one.

1. `test_dataset.py` (8): `write_h5` from a `CGSchNetCheckpoint` and a trajectory; the bead count and embeddings
   match the topology; prior forces from a config; a missing force key raises. Drop the mlcg round-trip
   (`test_written_h5_loads_through_mlcg`, 10 s) in favour of reading the file back with `h5py` and checking the
   datasets mlcg requires.
2. `test_dataset_io.py` (5): `cg_embeddings`, `prior_forces_from_config`, the `energy_unit` attribute, and the
   checkpoint cases now in `test_cgschnet_dataset_checkpoint.py`.
3. `test_topology.py` (6): beads and the neighbour list of a two-residue molecule by hand; a residue that is
   neither standard nor aliased raises (decision 18).
4. `test_priors.py` (6) and `test_priors_merge.py` (5): one fit against a hand-made histogram with a known
   minimum; pooling across lengths; merging keeps the refit and fills the gaps; coverage reports what is missing.
5. `test_priors_cli.py` (4) and `test_finetune.py` (5): the two mains parse their arguments and write their
   artifacts into a `tmp_path`; fine-tuning hands back the checkpoint's own SchNet term and the priors without
   it (decision 18).

## P. Torch potentials

### P20. torch_potentials/ gets one file per module (sonnet + review) — code — **done**

- **Touches:** new `tests/torch_potentials/test_mapped.py`, `test_protocol.py`, `test_hydrogens.py`; rewrites
  `tests/torch_potentials/test_batch.py` (67), `test_bridge.py` (76), `test_build.py` (348), `test_potential.py`
  (112), `test_resampled.py` (140), `test_interop.py` (15), new
  `tests/torch_potentials/calculators/test_openmm.py` from `tests/torch_potentials/test_openmm.py` (154); deletes
  `tests/torch_potentials/native/test_hydrogens.py` (388, which tests `torch_potentials/hydrogens.py`) and
  `tests/torch_potentials/native/test_virtual_hydrogens.py` (266, which tests `mapped.py`).
- **Read:** `docs/potentials.md` § the ASE route, § hydrogens; `CLAUDE.md` § Torch potentials.
- **Check:** `.venv/bin/python -m pytest -q tests/torch_potentials --ignore=tests/torch_potentials/native` (under
  15 s).
- **Done:** ten files; `hydrogens.py` and `mapped.py` are tested under `torch_potentials/`, not under `native/`;
  `protocol.py` holds the one test that every potential satisfies `PotentialLike`.
- **Risks:** `build_potential`'s routing (`auto`/`native`/`ase`, `precision`, `compile`, `hydrogens`) is six
  branches and three of them raise → one `pytest.raises` table in `test_build.py`; hydrogen placement that silently
  moves a heavy atom → `test_placement_leaves_heavy_atoms_fixed`; units at the ASE boundary → `test_bridge`
  compares against a hand-computed eV→kJ/mol conversion.
- **Stop if:** a `build_potential` branch needs an engine that only exists with the data root.
- 
1. `test_protocol.py` (4): a minimal in-file potential satisfies `PotentialLike`; `Potential`, `NativePotential`,
   `MappedPotential` and `CGSchNetPotential` each do (one test, four `isinstance` checks).
2. `test_build.py` (8): `build_spec` builds a non-periodic system with the config's constraints and never defaults
   a data root; `build_potential` routes AMBER implicit solvent to native and everything else to ASE; `"native"`
   and `"ase"` force a route; `precision="mixed"` and `compile=True` raise on the ASE and CGSchNet routes;
   `hydrogens="virtual"` wraps in `MappedPotential`.
3. `test_hydrogens.py` (6): `HydrogenPlacement` places the hydrogens of a residue at the geometry OpenMM's
   `Modeller` gives (one villin case, float64); heavy atoms are untouched; an input it cannot place raises.
   (`hydrogens.py` has no per-residue raise: `from_system`'s eight `ValueError`s are about `rotors`, the particle
   count, and one hydrogen's or parent's bonding, and the file covers all eight in one table, the eighth added by
   the review.)
4. `test_mapped.py` (6): the mapped potential's energy equals the inner potential's at placed positions; forces
   are the chain rule through `place`; `to()` moves both; a shape mismatch raises.
5. `test_batch.py`, `test_bridge.py`, `test_potential.py`, `test_resampled.py`, `test_interop.py`,
   `calculators/test_openmm.py`: keep what matches a slot, cut to 8, and move every test that is really about
   another module to that module's file.

### N20. native/ core modules (sonnet + review) — real data — **done**

- **Touches:** new `tests/torch_potentials/native/test_spec.py`, `test_pairs.py`, `test_energy.py`,
  `test_geometry.py`, `test_registry.py`, `test_virtual_sites.py`; rewrites `native/test_batch.py` (619, 28 tests),
  `native/test_potential.py` (321, 12 s); deletes `native/test_compile.py` (264, 34 s), `native/test_precision.py`
  (235), `native/test_inference_cache.py` (208), `native/test_terms.py` (427), `native/test_parity.py` (175),
  `native/test_build_spec.py` (202, → P20's `test_build.py`); keeps `native/parity.py` unchanged; adds the three
  invariants that file alone holds to `tests/torch_potentials/test_build.py` and `tests/engines/test_amber.py`
  (decision 21).
- **Read:** `docs/potentials.md` § Native potentials, § Parity tests (l. 700–790); `CLAUDE.md` § Native potentials.
- **Check:** `.venv/bin/python -m pytest -q tests/torch_potentials/native` (N20 + the untouched kernels under
  25 s); `.venv/bin/python -m pytest -rs tests/torch_potentials/native` lists no skip naming a force class.
- **Done:** eight files for the eight core modules; `pairs.py`, `geometry.py`, `registry.py`, `virtual_sites.py`,
  `spec.py`, `energy.py` have a file for the first time; `tests/torch_potentials/native` runs in under 25 s, from
  61 s today; no test asserts a recompile count or a speedup. Before `native/test_build_spec.py` goes, its three
  orphaned invariants have a home (decision 21): `_with_constraints`' "engine has no 'constraints' setting"
  `ValueError` as a row of the raises table in `tests/torch_potentials/test_build.py`, and
  `AmberEngine.scoring_system`'s constraints and positions pass-through together with an explicit-solvent config
  scoring in vacuum as one test in `tests/engines/test_amber.py`.
- **Risks:** `pair_list`'s block chunking must give the same pairs at every block size → `test_pairs_are_block
  _size_invariant`; a kernel that forgets `term.samples` sums over the whole batch → `test_batch_invariance` in
  `test_energy.py`; `take` must use `index_select` (a plain `x[idx]` is correct but sorts on CUDA) →
  `test_take_matches_index_select`; `torch.compile` falling back silently → `test_only_compiler_failures_fall_back`
  survives, in `test_potential.py`.
- **Stop if:** removing `test_compile.py` would lose the only check that a compiled potential equals the eager one
  — it must survive as one test in `test_potential.py`.

`native/test_compile.py` is 34 s for twelve tests, four of which assert recompile counts or compile-time behaviour
rather than a result (finding 7).

1. `test_spec.py` (6): `system_spec` compiles a small system into terms whose `key` separates forces differing in a
   constant; `label` is never part of `key`; tensors are float64/long on the CPU; an unsupported force raises
   `UnsupportedForceError` naming the class; a periodic system raises.
2. `test_batch.py` (8): `collate`/`flatten`/`unflatten` round-trip a heterogeneous batch; `ptr` and the per-group
   `samples` are what the docstring says; a group's `particle` tensors span the batch; `CollatedTerm.dtype` follows
   `precision="mixed"` (the one test `test_precision.py` leaves behind, plus a float32 parity case).
3. `test_pairs.py` (6): `chunk_bounds` partitions exactly; `pair_list` with and without exclusions against a
   hand-enumerated 6-atom system; the cutoff filter; block-size invariance; the per-group cache returns the same
   object.
4. `test_energy.py` (8): `energy` equals OpenMM force by force on one fixture system (`assert_parity`); a
   heterogeneous batch equals the systems one at a time (`assert_batch_invariance`); `energy_terms` splits by
   `str(TermLabel)` and sums to `energy`; double backward (`assert_double_backward`). This file is where the
   fixture-system parametrisation lives, one representative system plus villin — not the seven-way grid of
   `test_parity.py` and `test_terms.py`.
5. `test_potential.py` (8): `NativePotential` satisfies `PotentialLike`; compiled equals eager (one case);
   `compile=True` raises on a second derivative, naming `compile=False`; only compiler failures fall back; the
   inference cache is shared across modes (the explicit-solvent raise is `test_build.py`'s, decision 26).
6. `test_geometry.py`, `test_registry.py`, `test_virtual_sites.py` (4–6 each): `norm`, `angle`, `dihedral` against
   hand-computed values and `take`'s `index_select`; `kernel_for` finds a kernel, two modules claiming one class
   raise, `register_kernel` adds one; virtual sites are placed where OpenMM places them and a system without them
   collates to `None`.

### N21. native/kernels/ gets one file per kernel (sonnet + review) — code — **done**

- **Touches:** new `tests/torch_potentials/native/kernels/` (new directory, `__init__.py`; no `conftest.py`,
  decision 28) with
  `test_bonded.py`, `test_cmap.py`, `test_custom_bonded.py`, `test_custom_compound.py`, `test_custom_gb.py`,
  `test_custom_hbond.py`, `test_custom_nonbonded.py`, `test_nonbonded.py`, `test_zero.py`; moves the nine existing
  `native/test_*.py` kernel files; `native/test_awsem.py` (468, 20 tests) splits between `test_custom_*` kernels
  and the one new in E20, `tests/engines/test_awsem.py`.
- **Read:** `docs/potentials.md` § Parity tests; `CLAUDE.md` § Native potentials (the kernel contract).
- **Check:** `.venv/bin/python -m pytest -q tests/torch_potentials/native/kernels` (under 12 s);
  `.venv/bin/python -m pytest -rs tests/torch_potentials/native` lists no skip naming a force class.
- **Done:** nine files, 4–8 tests each, each importing `..parity` relatively; `zero.py` has a file for the first
  time; every force class a kernel claims still has a parity test; `native/test_awsem.py` is gone, its
  `test_import_shim_restores_the_removed_names` deleted rather than moved (decision 15).
- **Risks:** dropping a parity case silently loses coverage of a force class → check `FORCE_CLASSES` of each
  kernel against the tests in its file; a kernel that offsets indices itself → `test_indices_are_not_offset`;
  `Discrete*` tables rounding half away from zero → `test_custom_compound`'s table case.
- **Stop if:** a kernel needs more than 8 tests to cover its `FORCE_CLASSES` — then say so and keep the file at the
  smallest number that covers them, with the reason in the file's module docstring.

1. Each file: the construction contract (`from_force` returns the `TermSpec`s the force declares), one
   `assert_parity` against live OpenMM, `assert_batch_invariance`, `assert_double_backward`, and the
   `UnsupportedForceError` the kernel raises. That is 5; the custom kernels add their expression or table case.
2. `conftest.py` in the new directory holds nothing new — `fixture_systems` lives in
   `tests/torch_potentials/conftest.py` since P20 (decision 22) and is inherited from there.
3. `test_awsem.py`'s content splits: the virtual-site and bead-mapping tests go to E20's `tests/engines/
   test_awsem.py`, the per-force parity cases to the kernel that evaluates them. Its
   `test_import_shim_restores_the_removed_names` is deleted, not moved — E20 already wrote that test in
   `tests/engines/test_awsem.py` (decision 15); fold its two extra assertions (the `KeyError` on an unknown
   code, `three_to_one("TRP")`) into the surviving one.

### N22. native/expressions/ gets three files (sonnet) — code — **done**

- **Touches:** new `tests/torch_potentials/native/expressions/` (`__init__.py`, `test_parser.py`,
  `test_compile.py`, `test_tables.py`); deletes `tests/torch_potentials/native/test_expressions.py` (815, 36 tests).
- **Read:** `CLAUDE.md` § Native potentials (the expression compiler).
- **Check:** `.venv/bin/python -m pytest -q tests/torch_potentials/native/expressions` (under 3 s).
- **Done:** three files, 4–8 tests each; the sync-free `select` contract is tested once, in `test_compile.py`.
- **Risks:** `select` compiling to a Python `bool()` would still pass a value test → `test_select_evaluates_both
  _branches`; operator precedence → one table of expressions with hand-computed values; a table lookup rounding
  the wrong way → `test_round_half_away_from_zero`.
- **Stop if:** the 36 tests turn out to cover distinct Lepton features that do not fit in 8 per file — then keep
  one table-driven test per feature family rather than one test per feature.

1. `test_parser.py` (6): the grammar — literals, unary minus, precedence, calls, variables, and a syntax error
   that raises quoting the offending text.
2. `test_compile.py` (8): a compiled expression equals a hand-computed value on a tensor; `select` evaluates both
   branches with `torch.where` and never calls `bool()`/`.item()`/`argmax`; an unknown function raises; a
   `Discrete*` function compiles to a table lookup; gradients flow.
3. `test_tables.py` (5): `table_meta` hashes the table into `meta`, not `params`; `table_function` interpolates and
   clamps at the edges; half-way values round away from zero.

## A. Analysis, sampling, prep

### A20. analysis/ gets one file per module (sonnet) — code — **done**

- **Touches:** new `tests/analysis/test_basins.py`, `test_basins_kinetics.py`, `test_basins_plots.py`,
  `test_cvs.py`, `test_fes.py`, `test_tica.py`, new `tests/analysis/__init__.py`, new `tests/analysis/conftest.py`; deletes
  `tests/test_basins.py` (284, 27 tests), `tests/test_cvs.py` (122), `tests/test_analysis.py` (67).
- **Read:** `docs/analysis.md`; `../claude-instructions/testing.md` § What is not a unit test.
- **Check:** `.venv/bin/python -m pytest -q tests/analysis` (under 5 s).
- **Done:** six files, 4–8 tests each; `fes.py`, `tica.py`, `basins_plots.py` have a file for the first time; no
  test fits a model to a bootstrapped sample or asserts a recovered timescale within a tolerance.
- **Risks:** `free_energy_1d` on empty bins returns `inf` rather than warning → `test_empty_bins_are_inf`;
  `locate_basins` on a unimodal surface must raise, not return one basin → `pytest.raises`; `make_ca_whole` on a
  molecule split across the box returns plausible but wrong distances → `test_make_ca_whole_on_a_split_molecule`.
- **Stop if:** a statistical helper has no exact counterpart to check against — then it keeps one test against a
  hand-built series with a known answer, and the rest go.

1. `test_basins.py` (8): the planted two-minimum surface; `locate_basins` finds both and the barrier; core cutoffs
   bracket it; hysteresis suppresses dithering; the prefix is unassigned; overlapping cores raise; an excursion
   counts once; a unimodal surface raises.
2. `test_basins_kinetics.py` (6): dwell times drop the censored first and last visits; populations and MFPT match a
   scripted chain exactly; segments do not transition across a seam; `integrated_autocorr_time` of a constant
   series is zero. Drop the AR(1) timescale recovery, the block bootstrap, the non-stationarity flag and the
   reverse-cumulative burn-in test (statistics without an exact counterpart).
3. `test_fes.py` (6): `free_energy_1d`/`_2d` against a hand-computed histogram; `f_max=inf` keeps the surface;
   empty bins; `drop_spurious_box` and `make_ca_whole` on a two-frame trajectory built in the test.
4. `test_cvs.py` (6) and `test_tica.py` (5): one CV per family against a hand-computed geometry;
   `ca_distance_features` excludes the right neighbours; `compute_features` dispatches and raises on an unknown
   name; `save_tica_model`/`load_tica_model` round-trip.
5. `test_basins_plots.py` (4): each plotting entry point writes a non-empty PDF into `tmp_path` with the
   `no-latex` style, and raises on an empty result list. No image comparison.
6. `test_melting_curve_*` moves to whichever module holds the fit (`basins_kinetics`), keeping only the
   hand-planted-parameter case and the "too few points declines to fit" raise.

### S20. sampling/ and prep/ get one file per module (sonnet) — real data — **done**

- **Touches:** new `tests/sampling/test_equilibrate_h_bonds.py`, `test_h_bond_system.py`,
  `test_resample_h_bonds.py`, `test_umbrella.py`, new `tests/sampling/conftest.py`, new
  `tests/sampling/__init__.py`; new `tests/prep/__init__.py`, new `tests/prep/test_extract_frames.py`,
  `test_itp_bonds_to_pdb.py`, `test_martini_cg_map.py`, `test_migrate_forces.py`,
  `test_polyalanine.py`; deletes `tests/test_equilibrate_h_bonds.py` (309, 18 tests, 30 s),
  `tests/test_resample_h_bonds.py` (197), `tests/test_umbrella.py` (86), `tests/test_polyalanine.py` (104).
- **Read:** `docs/analysis.md` § repairing constrained bonds, § umbrella sampling.
- **Check:** `.venv/bin/python -m pytest -q tests/sampling tests/prep` (under 12 s, from 32 s today).
- **Done:** nine files, 4–8 tests each; `h_bond_system.py` and the four `prep/` modules have a file for the first
  time; `tests/sampling` builds its OpenMM system once per session, not once per test.
- **Risks:** `test_equilibrate_h_bonds` spends 20 s of its 30 s in per-test setup → a session-scoped fixture in
  `tests/sampling/conftest.py`; resampling that moves a frozen atom returns a plausible structure →
  `test_frozen_atoms_come_back_bit_identical` (the invariant, kept here because `core/freezing` owns the
  freezing rule and this owns the resampling one); `migrate_forces.verify` comparing a truncated legacy file →
  `test_verify_rejects_a_short_file`.
- **Stop if:** a `prep/` script needs an input only the data root has — then its file uses `data_root` and skips.

1. `tests/sampling/conftest.py`: one session-scoped `h_bond_system` (the ALA tripeptide from `ala3_pdb`, hydrogens
   added) and the frozen variant, replacing the fourteen per-test builds.
2. `test_h_bond_system.py` (5): the system's constrained bonds and free ends; only the free ends are mobile; a
   topology with no hydrogen raises.
3. `test_equilibrate_h_bonds.py` (8): the same seed reproduces the output and a different one does not; frozen
   atoms come back bit-identical; the free ends move; a trajectory round-trips; the tracker cases collapse to two
   (a default CSV run, and an unknown tracker as a usage error).
4. `test_resample_h_bonds.py` (6) and `test_umbrella.py` (5): resampling keeps bond lengths at their constrained
   values; a frozen atom never moves; the umbrella's bias is the hand-computed harmonic at a displaced centre, and
   its window grid covers the range the config asks for.
5. In the new `tests/prep/`: `test_polyalanine.py` keeps its two cases plus the chain-length contract;
   `test_extract_frames.py` (4) strides and indexes a written trajectory; `test_itp_bonds_to_pdb.py` (5) parses a
   two-bond `.itp` and writes the CONECT records, raising on an index out of range; `test_martini_cg_map.py` (5)
   builds the mapping matrix of one residue by hand and raises on an unknown bead;
   `test_migrate_forces.py` (5) converts a written legacy block, verifies it, and rejects a short file.

## Z. Close

### Z20. Docs, CLAUDE.md and the measured budget (sonnet) — code — **done**

- **Touches:** `docs/testing.md`, `docs/potentials.md` (l. 366, 706–708, 780), `docs/mlcg-0.3.0-upgrade.md`
  (l. 157), `docs/index.md`, `CLAUDE.md` (the test paths it names), `pyproject.toml` (`per-file-ignores`);
  `tests/conftest.py`, `tests/config/conftest.py`, `tests/engines/conftest.py` (the `make_config` lift,
  decision 16).
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check .`;
  `.venv/bin/python -m pytest -q` (wall time under 120 s); `.venv/bin/python -m pytest -rs` (no skip naming a
  native force class); the two layout commands of `docs/testing.md` § Checking the layout print nothing.
- **Risks:** a doc line that names a deleted test file reads as a working reference → the two layout commands; a `per-file-ignores` key with no file is silently dead → `ruff check .`.
- **Done:** every test path named in the docs and in `CLAUDE.md` exists; the Goal's "Confirmed by" checks pass;
  `docs/testing.md` records the measured wall time and the per-area ceilings that produced it.

1. Update every documented test path, and the `CLAUDE.md` lines that name `tests/test_packaging.py`,
   `tests/test_cli.py` and `tests/torch_potentials/native/parity.py`.
2. Drop the `per-file-ignores` entries that no longer have a file.
3. Record the measured wall time in `docs/testing.md`, with the per-area numbers, replacing the 255 s baseline.
4. Report the gap list: any module that still has no file, with the reason, under decision 3, and the behaviours
   left deliberately untested: a missing AWSEM beta table (decision 17); `torch.compile` exercised on ala2 vacuum
   only, so no `custom_gb` group is ever compiled (decision 24); and `energy_terms` over a source-mapped system
   with virtual sites, which only AWSEM exercises and only with its extra installed (decision 25); and the two
   AWSEM invariants of decision 27 — `build_system` on a bead PDB equalling `scoring_system`, and the scoring
   system's virtual sites being exactly the `source == -1` beads.
5. Lift `make_config` to `tests/conftest.py` and delete the two copies in `tests/config/conftest.py` and
   `tests/engines/conftest.py` (decision 16), keeping the fuller docstring; add it to the root-fixture list in
   `docs/testing.md`.

## Breaking changes

| What | Before | After | Migration |
|---|---|---|---|
| Test layout | 63 thematic files, flat under `tests/` | ~94 files mirroring `src/md_simulations/` | run `pytest` by directory, not by file name |
| `tests/` is a package | no `__init__.py` except `native/` | `__init__.py` everywhere; module names are `tests.…` | intra-test imports become relative |
| Support modules | `tests/langevin_reference.py`, `tests/torch_potentials/cgschnet_fakes.py` | `tests/core/langevin_reference.py`, `tests/cgschnet/fakes.py` | import relatively |
| Example-script tests | `test_cgschnet_examples.py`, `test_cgschnet_engine_benchmark.py` | deleted | run the scripts in `examples/` by hand |
| Statistical and timing tests | ~15 cases across `test_basins`, `test_replica_exchange`, `native/test_compile` | deleted | measure in a benchmark script and record it in the experiment record |

## Not verified

- That `tests/__init__.py` plus a per-directory `__init__.py` collects cleanly under this pytest with
  `testpaths = ["tests"]` and no `importmode` setting — H20 checks it first, and decision 1 comes back to the user
  if it does not.
- That the per-area ceilings add up to under 120 s. They sum to about 95 s of test time against ~25 s of import
  and collection; if the sum lands over 120 s, Z20 reports which area to cut further rather than relaxing the budget.
- That cutting `native/test_compile.py` to one test in `test_potential.py` keeps `torch.compile` coverage — N20's
  Stop-if covers it.
- That every kernel's `FORCE_CLASSES` is covered by 4–8 tests; N21 checks the mapping before it cuts.
