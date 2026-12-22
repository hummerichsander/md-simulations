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
  the whole tree uses: `sample_configs`, `write_yaml`, `cg_mapping_file`, `data_root` and `ala3_pdb`.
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

The whole suite, `.venv/bin/python -m pytest -q`, finishes in under 120 s on a CPU box with every extra installed.
About 25 s of that is importing and collecting (torch, openmm, mdtraj). The baseline when this layout was introduced
was 255 s.

## Deliberately without a file

A module that is only re-exports or a shim has no file: `cli/__main__.py`, `torch_potentials/interop.py` (one
re-export), and the `__init__.py` of `core`, `core/remd`, `cgschnet`, `config`, `torch_potentials`,
`torch_potentials/native`, `torch_potentials/calculators`, `sampling`, `prep` and `analysis`. A package `__init__.py`
with behaviour does get one, named `test_init.py`: `engines`, `forcefields` and `torch_potentials/native/expressions`.
`prep/_vendor/` is third-party code kept verbatim and is never tested.

## Kept against the rules, on purpose

`tests/test_packaging.py` (the import boundaries, checked in subprocesses), the entry-point check in
`tests/cli/test_dispatch.py` (the `md-sim-*` aliases in `pyproject.toml` against the dispatch table) and the
no-torch-on-help check in `tests/cli/test_main.py` (one subprocess) break the "no scripts" rule. `CLAUDE.md` makes the
import boundaries and the `md-sim-*` aliases invariants of this package, and all fail by returning a plausible working
import rather than by raising.
`test_packaging.py` runs in under 15 s, one boundary per test; three of its six tests pay for a subprocess that
imports torch and mdtraj, which is interpreter startup rather than test logic.

## Checking the layout

Both commands print nothing when the layout holds (until the plan `plans/tests-mirror-the-package.md` is done they list what is left). They are not a test, because `testing.md` forbids tests that
validate the repository's own configuration. The first lists the source modules without a test file:

```bash
comm -23 \
  <( (cd src/md_simulations && find . -name '*.py' ! -name '__init__.py' ! -name '__main__.py' \
        ! -path './prep/_vendor/*' ! -path './torch_potentials/interop.py' \
      | sed -E 's|^\./(.*/)?_?([^/]+)\.py$|\1test_\2.py|'; \
      printf '%s\n' engines/test_init.py forcefields/test_init.py \
        torch_potentials/native/expressions/test_init.py) | sort) \
  <( (cd tests && find . -name 'test_*.py' | sed 's|^\./||') | sort)
```

The second lists the test files holding more than eight tests:

```bash
grep -rcE '^\s*def test_' tests --include='test_*.py' | awk -F: '$2 > 8'
```
