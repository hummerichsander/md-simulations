import numpy as np
import pytest

from md_simulations.analysis.basins_plots import plot_basins, plot_melting_curve

pytestmark = pytest.mark.usefixtures("no_latex")


@pytest.fixture
def result() -> dict:
    """Return the per-temperature summary the plots read, for one temperature at 5 ps per frame."""
    return {
        "temperature": 300.0,
        "dt_ps": 5.0,
        "q_unfolded": 0.25,
        "q_folded": 0.6,
        "cv_barrier": 0.45,
        "p_folded": 0.7,
        "sigma_p": 0.05,
        "reverse_cumulative_start": [0.0, 0.5],
        "reverse_cumulative_p_folded": [0.7, None],
        "ci_low": 0.6,
        "ci_high": 0.8,
    }


def test_plot_basins_writes_a_pdf(tmp_path, result):
    """Three panels for one temperature are written to a non-empty PDF."""
    rng = np.random.default_rng(0)
    segments = [rng.uniform(0.0, 1.0, 200), rng.uniform(0.0, 1.0, 100)]
    out = tmp_path / "basins.pdf"
    plot_basins([result], {300.0: segments}, out)
    assert out.stat().st_size > 0


def test_plot_melting_curve_writes_a_pdf_with_and_without_a_fit(tmp_path, result):
    """The folded fractions are drawn alone when the fit declined, and with the curve when it did not."""
    results = [result | {"temperature": t} for t in (300.0, 320.0, 340.0)]
    declined = {"t_m": None, "delta_h": None}
    fitted = {"t_m": 320.0, "delta_h": 60.0}
    for name, fit in (("declined", declined), ("fitted", fitted)):
        plot_melting_curve(results, fit, tmp_path / f"{name}.pdf")
        assert (tmp_path / f"{name}.pdf").stat().st_size > 0


def test_plot_basins_raises_on_an_empty_result_list(tmp_path):
    """An empty result list is refused by name before anything is drawn or written."""
    out = tmp_path / "basins.pdf"
    with pytest.raises(ValueError, match="at least one temperature"):
        plot_basins([], {}, out)
    assert not out.exists()


def test_plot_melting_curve_raises_on_an_empty_result_list(tmp_path):
    """An empty result list raises whether or not the fit declined, and writes no figure."""
    fits = {"declined": {"t_m": None, "delta_h": None}, "fitted": {"t_m": 320.0, "delta_h": 60.0}}
    for name, fit in fits.items():
        out = tmp_path / f"{name}.pdf"
        with pytest.raises(ValueError, match="at least one temperature"):
            plot_melting_curve([], fit, out)
        assert not out.exists()
