# Testing

The spec is `../claude-instructions/testing.md`; this page says how this repository applies it.

## The layout mirrors the package

`tests/` is a package (an `__init__.py` in it and in every subdirectory) laid out like `src/md_simulations/`: a module
is tested by the file that bears its name, `tests/<same path>/test_<name>.py`, and nowhere else. Duplicate basenames
are fine, because test modules are imported by their full name (`tests.core.remd.test_driver`) and pytest keeps its
default import mode. A test that fits no module's file means the seam is in the wrong place.

Every module with behaviour of its own has such a file, so no module is at zero. A private module drops its
leading underscore: `_extras.py` is tested by `test_extras.py`. One file per module, not per class:
`core/remd/driver.py` gets one file although it holds several public names.

## Three slots, four to eight tests

Each file holds 4-8 tests:

1. the construction contract: it builds from its arguments, and the shapes, dtypes and types are what the signature
   promises;
2. the defining invariant, exactly one test: the symmetry, conservation law, analytic reference or exact counterpart
   that makes the module correct rather than merely runnable;
3. the error modes the interface documents: one `pytest.raises` per `raise` a caller can reach.

Test names state the claim (`test_samples_keep_the_total_mass`), and a test function gets a one-line docstring.
Nothing in the suite asserts a timing, a speedup or a recompile count, a statistic that has no exact or analytic
counterpart, or the behaviour of an `examples/` script; those belong in a benchmark and the experiment record.

## Fixtures and support modules

- A fixture lives in the `conftest.py` of the narrowest directory that needs it. `tests/conftest.py` holds only what
  the whole tree uses: `sample_configs`, `make_config` (a factory validating a sample payload with overrides, for
  `config/` and `engines/`), `write_yaml`, `cg_mapping_file`, `data_root` and `ala3_pdb`.
  `torch_potentials/conftest.py` holds the fixtures its native and top-level files share: `fixture_systems` (the
  OpenMM systems of `native/parity.py`, built once per session), `fixtures_dir`, `ala2_config` and `ala2_built`.
  `sampling/conftest.py` holds `h_bond_system`, the ALA tripeptide with every atom outside the constrained bonds' free
  ends frozen, built once per session (the root `ala3_pdb` is session-scoped for it), with the bond selection and
  parameters beside it. `analysis/conftest.py` holds `ca_trajectory` (a Cα-only mdtraj trajectory from coordinates), `no_latex` (appends
  scienceplots' `no-latex` style to whatever style a plot selects, since the nodes have no LaTeX) and an autouse
  `scipy` guard. `analysis/basins.py` is the one module whose file holds `dwell_times` and `basin_populations`: they
  live in `basins.py`, not `basins_kinetics.py`, so `test_basins.py` owns them.
- A test file never imports another test file. Machinery that is not a fixture is a support module without the
  `test_` prefix, imported relatively: `torch_potentials/native/parity.py`, `torch_potentials/traj_util.py`,
  `cgschnet/fakes.py`, `cgschnet/peptides.py` (small peptide topologies, molecules and a toy dataset for the
  topology and prior tests), `core/langevin_reference.py`, `argon.py` (a two-argon OpenMM engine for tests that
  need a finished run).
- The AWSEM tests need the `awsem` extra (`Bio`, `openawsem`) and skip without it: the bead system's parity in
  `torch_potentials/native/kernels/test_custom_compound.py` (the kernel that evaluates most of its forces) and the
  import shim and `parameters_dir` in `engines/test_awsem.py`.
- Some invariants return a plausible wrong number instead of raising; those keep their test even where the rules
  above would cut it, and the test says in one line why it exists.

## Budget

The whole suite, `.venv/bin/python -m pytest -q`, finishes in under 120 s on a CPU box with every extra installed. The
baseline before this layout was 255-271 s.

Measured on 2026-12-22 on the development machine (`au002a`, CPU only, load average about 1.7 from other sessions):
**677 passed, 9 skipped in 104.1 s**. Earlier runs of the finished layout gave 105.6-132 s, so expect that spread with
machine load; 120 s is a budget to hold on a quiet machine, not a guarantee under load. Test time per area (setup, call
and teardown; a session fixture is charged to the first test that uses it), against the ceiling each ticket set:

| Area                                   | Measured | Ceiling |
| -------------------------------------- | -------- | ------- |
| `cgschnet/`                            | 19.2 s   | 20 s    |
| `torch_potentials/native/` (all)       | 17.5 s   | 25 s    |
| `core/` and `core/remd/`               | 13.3 s   | 12 s each |
| `engines/`                             | 12.3 s   | 15 s    |
| `torch_potentials/` outside `native/`  | 11.3 s   | 15 s    |
| `tests/` top level (incl. `test_packaging.py`, 8.1 s) | 11.4 s | 10 s, packaging 15 s |
| `sampling/` and `prep/`                | 9.0 s    | 12 s    |
| `analysis/`                            | 2.1 s    | 5 s     |
| `cli/`                                 | 0.4 s    | 5 s     |
| `config/` and `forcefields/`           | under 0.1 s | in the top-level 10 s |

The areas sum to 96.6 s of test time; the remaining 7.5 s is importing and collecting (torch, openmm, mdtraj), less than
the 25 s the plan allowed. The two single costs worth knowing are `cgschnet/test_priors.py` (14.7 s, most of it mlcg's
first import) and the session-scoped `fixture_systems` (7.8 s here, charged to whichever `torch_potentials` file runs
first: `native/kernels/test_bonded.py`). `parity.py` still builds all seven parity systems, although no test names `ala2-amber14-cut-switch` or
`villin-amber19-vac` any more; the two cost 0.6 s together and are the parity set a new kernel's test can reach for, so
they stay.

## Deliberately without a file

A module that is only re-exports or a shim has no file: `cli/__main__.py`, `torch_potentials/interop.py` (one
re-export), and the `__init__.py` of `core`, `core/remd`, `cgschnet`, `config`, `torch_potentials`,
`torch_potentials/native`, `torch_potentials/native/expressions` (31 lines of re-exports), `torch_potentials/calculators`,
`sampling`, `prep` and `analysis`. A package `__init__.py` with behaviour does get one, named `test_init.py`:
`engines` (`build_engine`) and `forcefields` (`resolve_forcefield_files`, which raises nothing: a name that is not a file
in `forcefields/` goes through to OpenMM unchanged, so the file holds two tests).
`prep/_vendor/` is third-party code kept verbatim and is never tested.

## Kept against the rules, on purpose

`tests/test_packaging.py` (the import boundaries, checked in subprocesses), the entry-point check in
`tests/cli/test_dispatch.py` (the `md-sim-*` aliases in `pyproject.toml` against the dispatch table) and the
no-torch-on-help check in `tests/cli/test_main.py` (one subprocess) break the "no scripts" rule. `CLAUDE.md` makes the
import boundaries and the `md-sim-*` aliases invariants of this package, and all fail by returning a plausible working
import rather than by raising.
`test_packaging.py` runs in under 15 s, one boundary per test; three of its six tests pay for a subprocess that
imports torch and mdtraj, which is interpreter startup rather than test logic.

## Known gaps

Behaviours that no test asserts, on purpose. Each would need a dependency or a fixture the suite cannot hold without a
permanent skip, and a skipped test asserts nothing.

- **A missing AWSEM beta table** raises from inside openawsem, which is not installed here. The half that is this
  repository's own, the `_working_directory` change the tables need, is tested in `engines/test_awsem.py`.
- **`custom_gb` under `torch.compile`.** Compiled-equals-eager runs on the ala2 vacuum fixture only, so no `custom_gb`
  group is ever compiled in the suite. `energy.py` compiles one wrapper per collation group, which makes the compile
  path kernel-independent, and a compiler failure falls back to eager (`test_only_compiler_failures_fall_back_to_eager`).
  What is unchecked: a GB kernel that compiles to a wrong value instead of failing.
- **`energy_terms` over a source-mapped system with virtual sites**, which only AWSEM produces and only with the `awsem`
  extra installed.
- **AWSEM `build_system` against `scoring_system`.** `build_system` on a bead PDB should give the force list and the
  energy of `scoring_system` (the one place the two engine routes could drift apart), and the scoring system's virtual
  sites should be exactly the `source == -1` beads, as three-particle averages. Both need villin and the extra, and
  `fixture_systems` lives in `torch_potentials/conftest.py`, out of reach of `engines/`.
- **A residue without a CA** fails in `protein_neighbor_lists` with a bare `KeyError`; it is not an error mode
  `cgschnet/topology.py` documents, so it has no `pytest.raises`.
- **Tests that need `MD_DATA_ROOT`** (`cgschnet/test_topology.py`, `test_fast_forces.py`, `test_potential.py`,
  `prep/test_polyalanine.py`) skip without it, so a run with it set is the user's to make.

## Line length in test docstrings

`line-length` is 100 and `ruff format` holds code to it, but E501 is not among the selected rules, and about 450 lines
in `tests/` (docstring summaries and comments) run longer, as do some in `src/` and `examples/`. That is accepted:
the one-line-summary rule of `python-style.md` outranks a column count, and wrapping a summary onto a second line
would break it. Do not shorten a claim to fit; do not add E501 to the selection.

## Checking the layout

Both commands print nothing when the layout holds. They are not a test, because `testing.md` forbids tests that
validate the repository's own configuration. The first lists the source modules without a test file:

```bash
comm -23 \
  <( (cd src/md_simulations && find . -name '*.py' ! -name '__init__.py' ! -name '__main__.py' \
        ! -path './prep/_vendor/*' ! -path './torch_potentials/interop.py' \
      | sed -E 's|^\./(.*/)?_?([^/]+)\.py$|\1test_\2.py|'; \
      printf '%s\n' engines/test_init.py forcefields/test_init.py) | sort) \
  <( (cd tests && find . -name 'test_*.py' | sed 's|^\./||') | sort)
```

The second lists the test files holding more than eight tests:

```bash
grep -rcE '^\s*def test_' tests --include='test_*.py' | awk -F: '$2 > 8'
```
