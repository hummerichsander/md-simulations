import sys

import numpy as np
import pytest

from md_simulations.analysis.basins import GAS_CONSTANT
from md_simulations.analysis.basins_kinetics import (
    block_bootstrap,
    block_estimates,
    cutoff_scan,
    integrated_autocorr_time,
    melting_curve,
    msm_diagnostics,
    reverse_cumulative_population,
)


def _folded_fraction(T: np.ndarray, t_m: float, delta_h: float) -> np.ndarray:
    """The two-state melting curve ``1 / (1 + exp(-dH (1/T - 1/T_m) / R))``."""
    return 1.0 / (1.0 + np.exp(-delta_h * (1.0 / T - 1.0 / t_m) / GAS_CONSTANT))


def test_a_constant_series_has_zero_autocorrelation_time():
    """With no variance there is nothing to correlate, so tau and its window are zero."""
    assert integrated_autocorr_time(np.full(1000, 0.5), dt_ps=5.0) == (0.0, 0)


def test_block_helpers_are_exact_on_a_scripted_series():
    """Block fractions, bootstrap bounds and the reverse-cumulative fraction follow from the counts alone."""
    states = np.r_[np.ones(500), np.zeros(500)].astype(np.int8)
    assert np.allclose(block_estimates(states, n_blocks=5), [1.0, 1.0, 0.5, 0.0, 0.0])
    assert np.isnan(block_estimates(np.full(10, -1), n_blocks=2)).all()

    assert block_bootstrap(np.ones(100, dtype=np.int8), block_frames=10, n_resamples=20) == (
        1.0,
        1.0,
    )

    # Tails start at frames 0, 45 and 90 of 100: 50/100, 5/55 and 0/10 folded.
    start, pop = reverse_cumulative_population(np.r_[np.ones(50), np.zeros(50)], n_points=3)
    assert np.allclose(start, [0.0, 0.45, 0.9])
    assert np.allclose(pop, [0.5, 5 / 55, 0.0])


def test_cutoff_scan_counts_round_trips_on_a_scripted_series():
    """One round trip at cutoffs that separate the series, and NaN where the cores overlap."""
    cv = np.r_[np.full(10, 0.9), np.full(10, 0.1), np.full(10, 0.9)]
    grid = cutoff_scan([cv], np.array([0.2, 0.7]), np.array([0.6, 0.8]))
    assert grid["transitions"][0, 0] == 1
    assert grid["p_folded"][0, 0] == pytest.approx(20 / 30)
    assert np.isnan(grid["transitions"][1, 0]) and np.isnan(grid["p_folded"][1, 0])


def test_melting_curve_recovers_planted_parameters_and_censors_a_saturated_point():
    """Noise-free points on the curve return its T_m and dH; a point at exactly 1 is censored."""
    T = np.array([300.0, 320.0, 340.0, 360.0, 380.0])
    p = _folded_fraction(T, t_m=350.0, delta_h=60.0)
    p[0] = 1.0
    fit = melting_curve(T, p)
    assert fit["t_m"] == pytest.approx(350.0, abs=1e-2)
    assert fit["delta_h"] == pytest.approx(60.0, abs=1e-2)
    assert fit["n_used"] == 4 and len(fit["censored"]) == 1


def test_melting_curve_declines_to_fit_fewer_than_three_points():
    """Two points cannot fix two parameters, so no fit is attempted and the result is flagged indicative."""
    fit = melting_curve(np.array([300.0, 330.0]), np.array([1.0, 0.5]))
    assert fit["t_m"] is None and fit["delta_h"] is None
    assert fit["indicative"] is True


def test_msm_diagnostics_reports_a_missing_deeptime_instead_of_raising(monkeypatch):
    """Without deeptime the diagnostic is empty and unconverged, with the reason in the note."""
    monkeypatch.setitem(sys.modules, "deeptime", None)
    result = msm_diagnostics(np.zeros((20, 2)), lags=[1, 2])
    assert result["converged"] is None
    assert result["timescales_ns"] == [] and "deeptime" in result["note"]
