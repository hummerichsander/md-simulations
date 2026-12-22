# Umbrella wrap and plot guards

Base commit `8f42b19`, branch `main`. Proposed 2026-12-22, based on two source bugs found while rewriting the test
suite (`docs/plans/tests-mirror-the-package.md`) and deliberately left for later, plus a probe of each in OpenMM and
matplotlib on this machine. Breaking changes are allowed but there are none: both fixes leave valid input untouched
([Breaking changes](#breaking-changes)).

Run a ticket with `/run-ticket docs/plans/umbrella-wrap-and-plot-guards.md <ID>` in a fresh session.
`ticket.py status docs/plans/umbrella-wrap-and-plot-guards.md` shows what's done and what's next.

## Goal

- **Done means:**
  - A umbrella window centred anywhere on the circle, `-180` included, biases phi and psi by the minimum-image
    angular distance, so the bias is never larger than `k/2 * pi^2`. Today a centre near the `+/-180` seam is
    biased against the wrong side of the circle.
  - `plot_melting_curve` and `plot_basins` raise a `ValueError` that names the function and the empty result list,
    whatever the fit holds. `plot_melting_curve` no longer writes an empty figure when the fit has no `t_m`.
  - Valid input behaves exactly as before: same bias for any offset inside `[-180, 180]`, same figures.
- **Confirmed by:**
  - `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
  - `.venv/bin/python -m pytest -q` passes in under 120 s (about 105 s today).
  - The new tests fail on the old source: the umbrella test reads about 3730 kJ/mol where 3.81 is expected, and the
    declined-fit melting case finds a written PDF where a `ValueError` is expected.
- **Out of scope:** any other change to `src/md_simulations/sampling/umbrella.py` (the grid, the window loop, `DihedralReporter`); any
  other plotting function (`analysis/tica.py:plot_free_energy`, `analysis/cvs.py:plot_cv_free_energy`);
  re-running umbrella data already produced with the unwrapped bias (see [Not verified](#not-verified)).

## Findings

Evidence: **reproduced** (run), **real data** (measured on this machine), **code** (read, not run).

| # | Finding | Root cause | Evidence | Ticket |
|---|---|---|---|---|
| 1 | A window near the seam is biased across the whole circle: with `k = 100`, an angle of `+175` against a centre of `-175` costs 1865.8 kJ/mol where the minimum-image offset of 10 degrees costs 1.52; against `-180` it costs 1919.5 where 0.38 is right | `add_umbrella_potential` (`src/md_simulations/sampling/umbrella.py`, l. 138) builds `CustomTorsionForce("0.5 * k * (theta - theta0)^2")`; OpenMM reports `theta` in `(-pi, pi]` and nothing wraps the difference | reproduced | W30 |
| 2 | `run_grid_umbrella_sampling` (l. 362-363) starts its grid at `-180` (`np.linspace(-180, 180, n, endpoint=False)`), so the first row and column are exactly the worst case, and every other window is one-sided for any structure more than 180 degrees from its centre | same | code | W30 |
| 3 | `plot_melting_curve([], fit_without_t_m, out)` writes a 12 KB PDF with an empty axis and no error | `src/md_simulations/analysis/basins_plots.py`, l. 95-118: nothing checks `results`; with `fit["t_m"]` set it fails only at `T.min()` (l. 104) with numpy's "zero-size array to reduction operation minimum which has no identity" | reproduced | P30 |
| 4 | `plot_basins([], {}, out)` raises, but with matplotlib's "Number of rows must be a positive integer, not 0" | l. 37, `plt.subplots(n, 3, ...)` with `n = 0`; the message names neither function nor cause | reproduced | P30 |

## Brief

- **The umbrella angle** (W30): `phi_0_deg` and `psi_0_deg` are degrees, converted by `math.radians` at l. 133-134;
  the OpenMM torsion angle and the `k` (kJ/mol/rad^2) are radians. Nothing outside `src/md_simulations/sampling/umbrella.py` calls
  `add_umbrella_potential`: its one caller is `window_simulation` (l. 205), reached from
  `run_single_umbrella_window` and the `md-sim-umbrella` CLI (`docs/cli.md` l. 126). No config, `simulations` file
  or analysis module reads or depends on the unwrapped form, and `DihedralReporter` logs measured angles, not the
  bias, so its files are unaffected.
- **The fix** (W30): the offset becomes `atan2(sin(theta - theta0), cos(theta - theta0))`, which is the signed
  minimum-image difference for any `theta0`, so no `pi` literal and no wrapping of the centre in Python. The
  `min(diff, 2*pi - diff)` form of the OpenMM user guide gives the same energy for a centre inside `[-pi, pi]` (both
  checked against a closed form at several offsets), but needs a `pi` constant and is wrong for a centre more than one
  turn out; the `atan2` form has neither problem. For `|theta - theta0| <= pi` it equals `theta - theta0`, so every
  existing window keeps its bias to rounding.
- **The guard** (P30): an empty `results` is a caller error, checked first thing in each function, before
  matplotlib is imported. `ValueError`, as the sibling analysis functions raise.
- **The tests**: one file per module (`docs/testing.md`). `tests/sampling/test_umbrella.py` holds 6 tests of 8, so
  W30 adds one. `tests/analysis/test_basins_plots.py` holds 4 of 8 and already has an empty-list test for each
  function; P30 tightens those two rather than adding. The suite's wall time (about 105 s against the 120 s budget)
  and the known-gaps list live in `docs/testing.md`; both new tests are millisecond-scale, and a new gap goes there.

Done, for every ticket: its Done line holds; its Check passes; `docs/testing.md` still says what the code does; its
heading is marked done in the ticket's own commit.

## How to execute

1. Checks: `.venv/bin/ruff check . && .venv/bin/ruff format --check .`, then the ticket's own `pytest` target. The
   full suite (`.venv/bin/python -m pytest -q`, about 105 s) runs once at the end of each ticket. Call
   `.venv/bin/python` directly, never `uv run`.
2. Generated files: none.
3. Rules: `../claude-instructions/testing.md` and `python-style.md` apply (one-line test docstrings, tests named for
   the claim, a docstring `:raises` line where the function raises). Edit only the files in the ticket's Touches.
   Both tickets are independent and touch different files; run them in either order.
4. Spec: `docs/testing.md`; a deviation is written back there in the same commit.
5. Ticket budget: 140k tokens per session; neither ticket comes near it.
6. Recording: one commit per ticket, subject `<ID>: <what changed>`, which also appends ` — **done**` to the
   ticket's heading.

## Order

```
W30    umbrella bias wraps       independent
P30    plot guards               independent
```

What's left runs in this order: W30 P30. Neither ticket has a `+ review`: each source change is under ten lines and
guarded by an exact test, so a review would read as much as the ticket wrote.

## Decisions taken; say if you want otherwise

1. **`atan2(sin, cos)` rather than `min(diff, 2*pi - diff)`** (proposed): same energy inside the circle, no `pi`
   literal, and correct for a centre outside `[-pi, pi]`. Rejected: wrapping `theta0` in Python before passing it,
   because the force would still carry the unwrapped `theta - theta0` for the angle.
2. **`plot_basins` gets the guard too** (proposed): its current `ValueError` is incidental, from
   `plt.subplots(0, 3)`, and its message says nothing about temperatures; its existing test passes only because
   matplotlib happens to raise a `ValueError` today. Both functions are called back to back from `analysis/basins.py:main` and share their
   result list, so one rule for both. Two inline two-line checks, no shared helper: a helper would be a
   pass-through (deletion test). The CLI cannot reach the empty list (`cvs_npz` is paired with `temperatures`), so
   the guard protects library callers only.
3. **The existing empty-list tests are tightened, not duplicated** (proposed): `match=` makes each assert the new
   message, so they stop passing on the incidental error; the melting test also runs the declined fit, the case
   that used to write a figure. `test_basins_plots.py` stays at 4 tests.
4. **No review tickets** (proposed): see Order.

## W. Umbrella sampling

### W30. The umbrella bias wraps at the seam (sonnet) — reproduced — **done**

- **Touches:** `src/md_simulations/sampling/umbrella.py` (`add_umbrella_potential` 120-150: the expression at l. 138
  and the docstring at l. 128-132); `tests/sampling/test_umbrella.py` (6 tests, one added).
- **Read:** `docs/testing.md` § Three slots; nothing else.
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check .`;
  `.venv/bin/python -m pytest -q tests/sampling/test_umbrella.py` (a few seconds, mostly the existing system builds);
  then `.venv/bin/python -m pytest -q`.
- **Done:** the new test passes and fails on the old expression; `test_the_bias_is_the_harmonic_of_the_displacement_from_the_centre`
  and the other five umbrella tests pass unchanged; the full suite passes and `ruff check` and `ruff format --check`
  are clean; the file holds 7 tests.
- **Risks:** a centre inside the circle and an offset under 180 must give the same bias as before →
  the existing harmonic test, unchanged; the force must use the wrapped offset too, which holds because it is the
  derivative of the same expression; OpenMM's `Lepton` must parse the `;` definition with `atan2` → the new test
  builds and evaluates a `Context` on the Reference platform; the CUDA and OpenCL platforms compile the same
  expression and are not run here (see [Not verified](#not-verified)).
- **Stop if:** `add_umbrella_potential` turns out to have a caller outside `src/md_simulations/sampling/umbrella.py` that passes a
  centre in radians, or the new test's energy differs from the closed form by more than rounding.

`add_umbrella_potential` adds `0.5 * k * (theta - theta0)^2` per angle. The torsion angle `theta` lies in
`(-pi, pi]`, so a window centred at `-180` (the first window of the grid, `np.linspace(-180, 180, n, endpoint=False)`)
or `-175` sees a structure at `+175` as 350 degrees away instead of 10, and the bias pushes it round the circle.

1. `add_umbrella_potential`: change the expression (l. 138) to
   `"0.5 * k * dtheta^2; dtheta = atan2(sin(theta - theta0), cos(theta - theta0))"`. Keep the global `k`, the
   per-torsion `theta0` and everything else as it is. Extend the docstring summary or add one line: the offset is the
   minimum-image angular difference, so a centre anywhere on the circle is valid. Do not touch `window_simulation`,
   the grid or the logger line.
2. `tests/sampling/test_umbrella.py`: add `test_a_centre_at_the_seam_biases_by_the_minimum_image_offset` as the 7th
   test, after `test_the_bias_is_the_harmonic_of_the_displacement_from_the_centre`. The file has room (6 of 8) and the
   existing test cannot hold the case: it picks centres at `+20` and `-35` degrees from the molecule's own angles, so
   no offset wraps, and the molecule's phi and psi are not at the seam.
   - Build a `openmm.System` of four unit-mass particles with no other force, positions
     `(1, 0, 0), (0, 0, 0), (0, 0, 1), (cos a, sin a, 1)` with `a = radians(175)`, so the torsion angle is exactly
     `+175` degrees. Pass `phi_atoms = psi_atoms = (0, 1, 2, 3)`.
   - Call `add_umbrella_potential(system, atoms, atoms, -180.0, -170.0, k=100.0)`: the minimum-image offsets are
     5 and 15 degrees (the unwrapped ones would be 355 and 345).
   - Evaluate the energy on a `Context` with `Platform.getPlatformByName("Reference")` (double precision, no force
     field, no `BuiltSystem`; the helper `_energy` of the same file needs a topology and is not used) and assert
     `energy == pytest.approx(0.5 * 100.0 * (math.radians(5.0) ** 2 + math.radians(15.0) ** 2), rel=1e-9)`, which is
     3.8077 kJ/mol. The old expression gives about 3730. Write the closed form in the test, not the number.
   - One line in the docstring or a comment says why the test exists: the unwrapped bias returns a plausible wrong
     number rather than raising.
3. Run the Check. Confirm the new test fails on the old expression (stash the source edit, run, restore) and say so
   in the commit message body.

## P. Plot guards

### P30. plot_melting_curve and plot_basins raise on an empty result list (sonnet) — reproduced — **done**

- **Touches:** `src/md_simulations/analysis/basins_plots.py` (`plot_basins` docstring l. 23-26 and body before
  l. 27; `plot_melting_curve` docstring l. 85 and body before l. 86); `tests/analysis/test_basins_plots.py` (4 tests,
  two tightened, none added).
- **Read:** `docs/testing.md` § Three slots; nothing else.
- **Check:** `.venv/bin/ruff check . && .venv/bin/ruff format --check .`;
  `.venv/bin/python -m pytest -q tests/analysis/test_basins_plots.py`; then `.venv/bin/python -m pytest -q`.
- **Done:** both functions raise `ValueError` naming themselves and the empty list, for any `fit` including
  `{"t_m": None, "delta_h": None}`, and write no file; the two valid-input tests pass unchanged; the full suite
  passes and `ruff check` and `ruff format --check` are clean; the file still holds 4 tests.
- **Risks:** a valid call must not be rejected: a single temperature is valid → the existing
  `test_plot_basins_writes_a_pdf` (one result) stays unchanged; the guard must sit before the matplotlib import so
  an empty call loads nothing, and must not shadow a later failure for non-empty input →
  `test_plot_melting_curve_writes_a_pdf_with_and_without_a_fit`.
- **Stop if:** the CLI (`analysis/basins.py:main`) turns out to reach either function with an empty list on a path
  where raising is wrong; it cannot today, since results has one entry per `cvs_npz` file.

`plot_melting_curve([], fit_without_t_m, out)` writes an empty figure, and with a `t_m` it raises from `T.min()`;
`plot_basins([], ...)` raises from `plt.subplots(0, 3)`. Both are accidents of what comes next, and the first is
silent.

1. `plot_melting_curve`: first statement of the body, before the matplotlib import:
   `if not results: raise ValueError("plot_melting_curve needs at least one temperature result; got an empty list.")`.
   Add `:raises ValueError: If *results* is empty.` to the docstring, which has only a summary today.
2. `plot_basins`: the same guard first in the body, message `"plot_basins needs at least one temperature result;
   got an empty list."`, and the same `:raises` line after `:param f_max:`. Decision 2 has the reasoning for guarding
   both; do not add a helper.
3. `tests/analysis/test_basins_plots.py`: edit the last two tests, adding none.
   - `test_plot_basins_raises_on_an_empty_result_list`: `pytest.raises(ValueError, match="at least one temperature")`
     and assert the output file was not written.
   - `test_plot_melting_curve_raises_on_an_empty_result_list`: loop over the `declined` and `fitted` fits of the
     test above (the `t_m=None` case is the one that used to write a figure), each under
     `pytest.raises(ValueError, match="at least one temperature")`, and assert no file was written. Update the
     docstring: an empty list raises whether or not the fit declined.
   - Leave the `no_latex` marker, the `result` fixture and the two valid-input tests as they are.

## Breaking changes

| What | Before | After | Migration |
|---|---|---|---|
| `plot_melting_curve` on an empty list with a declined fit | writes an empty PDF | raises `ValueError` | none; no caller reaches it |
| Umbrella bias for a structure more than 180 degrees from the window centre | the unwrapped square, up to about 1975 kJ/mol at `k = 100` | the minimum-image square, at most `k/2 * pi^2` | re-run windows whose data matter; see Not verified |

## Not verified

- That OpenCL and CUDA compile the `atan2(sin, cos)` expression the same as Reference. OpenMM's Lepton and its GPU
  kernels support all three, and the force constant and expression are the only things that change, but this
  machine runs W30's test on the Reference platform only. A cluster smoke test of `md-sim-umbrella` with
  `--num-grid-points 2 --num-umbrella-samples 20` is the user's to make.
- Whether umbrella data already produced with the unwrapped bias is in use. Windows at or near `-180`, and any
  window whose structures sit more than 180 degrees from the centre, were sampled under a wrong bias; the
  repository holds no WHAM or reweighting code that reads it, so what to re-run is the user's call.
