"""Convergence statistics, cutoff scans, MSM diagnostics and the melting-curve fit.

The numerics that sit on top of the state assignment in
:mod:`~md_simulations.analysis.basins`; split out of it so each file stays one concern.
"""

import numpy as np

from md_simulations.analysis.basins import (
    FOLDED,
    GAS_CONSTANT,
    count_transitions,
    merge_events,
    state_series,
)


def block_estimates(states: np.ndarray, n_blocks: int = 5) -> np.ndarray:
    """Folded fraction in each of ``n_blocks`` consecutive blocks.

    A spread far larger than the sampling error is the signature of a non-stationary
    trajectory — e.g. one that starts folded and only unfolds halfway through.

    :param states: Output of :func:`state_series` (optionally merged).
    :param n_blocks: Number of equal, non-overlapping blocks.
    :return: Array of shape ``(n_blocks,)``, NaN where a block has no assigned frame."""
    out = []
    for block in np.array_split(np.asarray(states), n_blocks):
        valid = block[block >= 0]
        out.append(float(np.mean(valid == FOLDED)) if len(valid) else float("nan"))
    return np.array(out)


def block_bootstrap(
    states: np.ndarray,
    block_frames: int,
    n_resamples: int = 2000,
    seed: int = 0,
    ci: float = 95.0,
) -> tuple[float, float]:
    """Moving-block bootstrap confidence interval on the folded fraction.

    Blocks preserve the correlation the series carries within ``block_frames``, which an
    i.i.d. bootstrap would destroy — giving a confidence interval far too narrow.

    :param states: Output of :func:`state_series` (optionally merged).
    :param block_frames: Block length in frames; use roughly 2 correlation times.
    :param n_resamples: Number of bootstrap resamples.
    :param seed: RNG seed.
    :param ci: Central confidence level in percent.
    :return: ``(ci_low, ci_high)`` on the folded fraction, or ``(nan, nan)``."""
    seq = np.asarray(states)
    seq = seq[seq >= 0]
    n = len(seq)
    block = max(1, min(int(block_frames), n))
    if n == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    n_blocks = max(1, n // block)
    starts = rng.integers(0, n - block + 1, size=(n_resamples, n_blocks))
    offsets = np.arange(block)
    samples = seq[(starts[:, :, None] + offsets[None, None, :]).reshape(n_resamples, -1)]
    means = (samples == FOLDED).mean(axis=1)
    half = (100.0 - ci) / 2.0
    return float(np.percentile(means, half)), float(np.percentile(means, 100.0 - half))


def integrated_autocorr_time(x: np.ndarray, dt_ps: float, c: float = 6.0) -> tuple[float, int]:
    """Integrated autocorrelation time by Sokal's automatic windowing, in ns.

    The window is the smallest ``M`` with ``M >= c * tau(M)``; summing the noisy tail
    beyond it adds variance, not signal.

    :param x: A real-valued series, shape ``(n_frames,)``.
    :param dt_ps: Time between consecutive frames in ps.
    :param c: Sokal window factor; 6 is the usual choice.
    :return: ``(tau_ns, window_frames)``. ``tau`` is 0 for a constant series."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n < 2:
        return 0.0, 0
    x = x - x.mean()
    size = 1 << int(np.ceil(np.log2(2 * n)))
    f = np.fft.rfft(x, size)
    acf = np.fft.irfft(f * np.conjugate(f), size)[:n].real
    if acf[0] <= 0:
        return 0.0, 0
    acf /= acf[0]

    taus = 2.0 * np.cumsum(acf) - 1.0
    window = n - 1
    below = np.flatnonzero(np.arange(n) >= c * taus)
    if len(below):
        window = int(below[0])
    return float(max(taus[window], 0.0)) * dt_ps / 1000.0, window


def reverse_cumulative_population(
    states: np.ndarray, n_points: int = 50
) -> tuple[np.ndarray, np.ndarray]:
    """Folded fraction computed from frame ``i`` onward, as a function of ``i``.

    A stronger stationarity test than comparing FES halves, whose well *depths* agree
    long before the populations do. A trajectory that needed a burn-in shows a curve
    that drifts and then flattens; the flat part is the equilibrated portion.

    :param states: Output of :func:`state_series` (optionally merged).
    :param n_points: Number of start offsets to evaluate.
    :return: ``(start_fractions, p_folded)``, both shape ``(n_points,)``."""
    seq = np.asarray(states)
    n = len(seq)
    starts = np.linspace(0, int(0.9 * n), n_points).astype(int)
    out = []
    for s in starts:
        tail = seq[s:]
        valid = tail[tail >= 0]
        out.append(float(np.mean(valid == FOLDED)) if len(valid) else float("nan"))
    return starts / max(n, 1), np.array(out)


def cutoff_scan(
    cv_segments: list[np.ndarray],
    lo_grid: np.ndarray,
    hi_grid: np.ndarray,
    min_dwell_frames: int = 1,
) -> dict[str, np.ndarray]:
    """Transition count and folded population over a grid of core cutoffs.

    The point is to show the verdict does not hinge on one hand-picked pair: a robust
    result holds across a plateau of the grid. Entries where the cores overlap are NaN.

    :param cv_segments: One CV array per independent segment.
    :param lo_grid: Candidate ``q_unfolded`` values.
    :param hi_grid: Candidate ``q_folded`` values.
    :param min_dwell_frames: Passed to :func:`merge_events`.
    :return: ``{"lo", "hi", "transitions", "p_folded"}``; the 2-D arrays are
        ``(len(lo_grid), len(hi_grid))``."""
    transitions = np.full((len(lo_grid), len(hi_grid)), np.nan)
    populations = np.full((len(lo_grid), len(hi_grid)), np.nan)
    for i, lo in enumerate(lo_grid):
        for j, hi in enumerate(hi_grid):
            if lo >= hi:
                continue
            total, folded, assigned = 0, 0, 0
            for cv in cv_segments:
                st = merge_events(state_series(cv, lo, hi), min_dwell_frames)
                n_uf, n_fu = count_transitions(st)
                total += min(n_uf, n_fu)
                valid = st[st >= 0]
                folded += int(np.sum(valid == FOLDED))
                assigned += len(valid)
            transitions[i, j] = total
            populations[i, j] = folded / assigned if assigned else np.nan
    return {
        "lo": np.asarray(lo_grid),
        "hi": np.asarray(hi_grid),
        "transitions": transitions,
        "p_folded": populations,
    }


def msm_diagnostics(
    features: np.ndarray | list[np.ndarray],
    lags: list[int],
    n_clusters: int = 50,
    dt_ps: float = 5.0,
    seed: int = 0,
) -> dict[str, object]:
    """Implied timescales from a Markov state model, as a convergence *diagnostic*.

    Not used for any reported population or rate. Its job is to record whether a
    Markov model would have been trustworthy: timescales that keep growing with lag
    mean it would not, and that fact belongs in the output alongside the core-set
    numbers rather than being quietly omitted.

    :param features: Discretisation input, ``(n_frames, n_features)`` or a list of such.
    :param lags: Lag times in frames.
    :param n_clusters: k-means cluster count.
    :param dt_ps: Time between consecutive frames in ps.
    :param seed: RNG seed for k-means.
    :return: ``{"lags_ns", "timescales_ns", "converged", "note"}``; on failure
        ``converged`` is None and ``note`` carries the reason."""
    blocks = features if isinstance(features, list) else [features]
    try:
        from deeptime.clustering import KMeans
        from deeptime.markov.msm import MaximumLikelihoodMSM
    except ImportError as e:
        return {"lags_ns": [], "timescales_ns": [], "converged": None, "note": str(e)}

    try:
        clustering = KMeans(
            n_clusters=n_clusters, max_iter=50, fixed_seed=seed, progress=None
        ).fit_fetch(np.concatenate(blocks, axis=0))
        dtrajs = [clustering.transform(b) for b in blocks]
        lags_ns, timescales = [], []
        for lag in lags:
            if lag >= min(len(d) for d in dtrajs):
                continue
            msm = MaximumLikelihoodMSM(lagtime=lag).fit_fetch(dtrajs)
            ts = msm.timescales()
            lags_ns.append(lag * dt_ps / 1000.0)
            timescales.append(float(ts[0]) * dt_ps / 1000.0 if len(ts) else float("nan"))
    except Exception as e:  # deeptime raises a variety of estimation errors
        return {"lags_ns": [], "timescales_ns": [], "converged": None, "note": repr(e)}

    converged = None
    if len(timescales) >= 2 and np.isfinite(timescales[-2:]).all() and timescales[-2] > 0:
        # A plateau means the slowest timescale stops growing as the lag grows.
        converged = bool(abs(timescales[-1] - timescales[-2]) / timescales[-2] < 0.2)
    return {
        "lags_ns": lags_ns,
        "timescales_ns": timescales,
        "converged": converged,
        "note": "implied timescales; a plateau is required for MSM validity",
    }


def melting_curve(
    temperatures: np.ndarray, p_folded: np.ndarray, p_err: np.ndarray | None = None
) -> dict[str, object]:
    """Two-state van't Hoff fit of the folded fraction against temperature.

    Model ``dG(T) = dH (1 - T/T_m)`` with ``p_f = 1/(1 + exp(-dG/RT))``. Points at
    exactly 0 or 1 carry no information about the equilibrium constant (``ln K`` is
    infinite there) and are excluded from the fit and reported as censored bounds —
    without that, a fully folded run alone makes the fit diverge.

    :param temperatures: Temperatures in K.
    :param p_folded: Folded fraction at each temperature.
    :param p_err: Optional standard errors, used as fit weights.
    :return: ``{"t_m", "delta_h", "n_used", "censored", "indicative"}``; ``t_m`` and
        ``delta_h`` are None when fewer than three points are usable."""
    from scipy.optimize import curve_fit

    T = np.asarray(temperatures, dtype=float)
    p = np.asarray(p_folded, dtype=float)
    usable = np.isfinite(p) & (p > 0.0) & (p < 1.0)
    censored = [
        {"temperature": float(t), "p_folded": float(v)} for t, v in zip(T[~usable], p[~usable])
    ]
    if usable.sum() < 3:
        return {
            "t_m": None,
            "delta_h": None,
            "n_used": int(usable.sum()),
            "censored": censored,
            "indicative": True,
            "note": "fewer than three unsaturated points; no fit attempted",
        }

    def model(t, delta_h, t_m):
        return 1.0 / (1.0 + np.exp(-delta_h * (1.0 / t - 1.0 / t_m) / GAS_CONSTANT))

    sigma = None
    if p_err is not None:
        err = np.asarray(p_err, dtype=float)[usable]
        sigma = np.where(np.isfinite(err) & (err > 0), err, 1.0)
    popt, _ = curve_fit(
        model,
        T[usable],
        p[usable],
        p0=[50.0, float(np.mean(T))],
        sigma=sigma,
        maxfev=20000,
    )
    return {
        "t_m": float(popt[1]),
        "delta_h": float(popt[0]),
        "n_used": int(usable.sum()),
        "censored": censored,
        # Two parameters from a handful of points: a bracket, not a measurement.
        "indicative": bool(usable.sum() < 5),
        "note": "dG(T) = dH (1 - T/T_m); dH in kJ/mol, T_m in K",
    }
