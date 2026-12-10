"""Matplotlib figures for :mod:`~md_simulations.analysis.basins`.

Kept apart so a numbers-only run never imports matplotlib or scienceplots.
"""

from pathlib import Path

import numpy as np

from md_simulations.analysis.basins import GAS_CONSTANT
from md_simulations.analysis.fes import free_energy_1d


def plot_basins(
    results: list[dict],
    cv_by_temperature: dict[float, list[np.ndarray]],
    out_file: Path,
    cv_label: str = r"Fraction of native contacts $Q$",
    bins: int = 90,
    sigma: float = 2.0,
    f_max: float = 7.0,
) -> None:
    """Three diagnostic panels per temperature into one PDF.

    Columns: the CV trace with the cores marked, the 1-D free energy, and the
    reverse-cumulative folded fraction. Read together they say whether both basins are
    visited, whether they are separated, and whether the populations have settled.

    :param results: Per-temperature dicts from :func:`analyse_run`.
    :param cv_by_temperature: The CV segments each result was computed from.
    :param out_file: Output ``.pdf`` path.
    :param cv_label: Axis label for the collective variable.
    :param bins: Histogram bins for the FES panel.
    :param sigma: Gaussian smoothing width in bins.
    :param f_max: Free-energy ceiling in kT for the FES panel."""
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401

        plt.style.use(["science", "nature"])
    except (ImportError, OSError):
        pass

    n = len(results)
    fig, axes = plt.subplots(n, 3, figsize=(6.9, 1.8 * n), constrained_layout=True, squeeze=False)
    for row, res in enumerate(results):
        T = res["temperature"]
        segments = cv_by_temperature[T]
        pooled = np.concatenate(segments)
        dt_ns = res["dt_ps"] / 1000.0

        ax = axes[row][0]
        ax.plot(np.arange(len(pooled)) * dt_ns, pooled, lw=0.2, rasterized=True)
        for key, style in (("q_folded", "-"), ("q_unfolded", "--")):
            if res.get(key) is not None:
                ax.axhline(res[key], color="k", ls=style, lw=0.6)
        # Segment seams are where continuity in time breaks.
        edge = 0
        for seg in segments[:-1]:
            edge += len(seg)
            ax.axvline(edge * dt_ns, color="0.6", lw=0.4)
        ax.set_ylabel(f"{T:.0f} K\n{cv_label}")
        ax.set_xlabel("Time [ns]")

        ax = axes[row][1]
        centres, F = free_energy_1d(pooled, bins, sigma, f_max, (0.0, 1.0))
        ax.plot(centres, F)
        if res.get("cv_barrier") is not None:
            ax.axvline(res["cv_barrier"], color="k", ls=":", lw=0.6)
        ax.set_xlabel(cv_label)
        ax.set_ylabel(r"$F$ $[k_{\mathrm{B}}T]$")

        ax = axes[row][2]
        if res.get("reverse_cumulative_p_folded") is not None:
            start = np.asarray(res["reverse_cumulative_start"], dtype=float)
            pop = np.array([np.nan if v is None else v for v in res["reverse_cumulative_p_folded"]])
            ax.plot(start, pop)
            if res.get("p_folded") is not None and np.isfinite(res.get("sigma_p", np.nan)):
                ax.axhspan(
                    res["p_folded"] - res["sigma_p"],
                    res["p_folded"] + res["sigma_p"],
                    color="0.85",
                )
        ax.set_ylim(-0.05, 1.05)
        ax.set_xlabel("Discarded initial fraction")
        ax.set_ylabel(r"$p_{\mathrm{folded}}$")

    fig.savefig(out_file, dpi=400, bbox_inches="tight")
    plt.close(fig)


def plot_melting_curve(results: list[dict], fit: dict, out_file: Path) -> None:
    """Folded fraction against temperature with the two-state fit overlaid.

    :param results: Per-temperature dicts from :func:`analyse_run`.
    :param fit: Output of :func:`melting_curve`.
    :param out_file: Output ``.pdf`` path."""
    import matplotlib.pyplot as plt

    try:
        import scienceplots  # noqa: F401

        plt.style.use(["science", "nature"])
    except (ImportError, OSError):
        pass

    T = np.array([r["temperature"] for r in results], dtype=float)
    p = np.array([r.get("p_folded", np.nan) for r in results], dtype=float)
    lo = np.array([r.get("ci_low", np.nan) for r in results], dtype=float)
    hi = np.array([r.get("ci_high", np.nan) for r in results], dtype=float)

    fig, ax = plt.subplots(figsize=(3.3, 2.5), constrained_layout=True)
    err = np.vstack([np.abs(p - lo), np.abs(hi - p)])
    ax.errorbar(T, p, yerr=np.where(np.isfinite(err), err, 0.0), fmt="o", capsize=2)
    if fit.get("t_m") is not None:
        grid = np.linspace(T.min() - 20, T.max() + 20, 200)
        dh, tm = fit["delta_h"], fit["t_m"]
        ax.plot(
            grid,
            1.0 / (1.0 + np.exp(-dh * (1.0 / grid - 1.0 / tm) / GAS_CONSTANT)),
            "-",
            label=rf"$T_m$ = {tm:.0f} K, $\Delta H$ = {dh:.0f} kJ/mol",
        )
        ax.axvline(tm, color="k", ls=":", lw=0.6)
        ax.legend(fontsize=6)
    ax.set_xlabel("Temperature [K]")
    ax.set_ylabel(r"$p_{\mathrm{folded}}$")
    ax.set_ylim(-0.05, 1.05)
    fig.savefig(out_file, dpi=400, bbox_inches="tight")
    plt.close(fig)
