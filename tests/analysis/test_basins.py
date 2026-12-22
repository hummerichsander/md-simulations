import numpy as np
import pytest

from md_simulations.analysis.basins import (
    analyse_run,
    basin_populations,
    core_cutoffs,
    count_transitions,
    dwell_times,
    load_cv_segments,
    locate_basins,
    merge_events,
    state_series,
)


@pytest.fixture
def bimodal() -> np.ndarray:
    """Return a CV with minima planted at 0.20 and 0.85, 3000 and 7000 frames."""
    rng = np.random.default_rng(0)
    return np.r_[rng.normal(0.20, 0.04, 3000), rng.normal(0.85, 0.04, 7000)].clip(0.0, 1.0)


def test_basins_are_located_and_the_cores_bracket_the_barrier(bimodal):
    """Both planted minima and the barrier between them are found, and the cores flank the barrier."""
    lo, barrier, hi = locate_basins(bimodal)
    assert lo == pytest.approx(0.20, abs=0.05)
    assert hi == pytest.approx(0.85, abs=0.05)
    assert lo < barrier < hi

    q_unfolded, q_folded = core_cutoffs(bimodal)
    assert lo <= q_unfolded < barrier < q_folded <= hi


def test_state_series_holds_a_state_between_the_cores_and_leaves_the_prefix_unassigned():
    """Dithering between the cores makes no transition, and frames before the first core visit are -1."""
    dithering = np.array([0.9, 0.5, 0.55, 0.45, 0.5, 0.58, 0.42, 0.9])
    assert count_transitions(state_series(dithering, 0.25, 0.6)) == (0, 0)

    states = state_series(np.r_[np.full(5, 0.4), np.full(5, 0.9)], 0.25, 0.6)
    assert (states[:5] == -1).all() and (states[5:] == 1).all()


def test_merge_events_keeps_one_fragmented_excursion_as_one_event():
    """Jitter across the folded core cuts one 60-frame excursion into many raw crossings, and merging restores one."""
    cv = np.full(600, 0.9)
    cv[200:260] = 0.1
    cv[np.arange(205, 255, 4)] = 0.7
    raw = state_series(cv, 0.25, 0.6)
    assert sum(count_transitions(raw)) > 20
    assert count_transitions(merge_events(raw, min_dwell_frames=10)) == (1, 1)


def test_dwell_times_and_populations_of_a_scripted_series():
    """The censored first and last visits are dropped from the dwells, and unassigned frames from the populations."""
    states = np.r_[
        np.full(3, -1), np.ones(7), np.zeros(20), np.ones(30), np.zeros(20), np.ones(5)
    ].astype(np.int8)
    folded, unfolded = dwell_times(states, dt_ps=1000.0)
    assert np.allclose(folded, [30.0])
    assert np.allclose(unfolded, [20.0, 20.0])

    p_folded, p_unfolded = basin_populations(states)
    assert p_folded == pytest.approx(42 / 82)
    assert p_folded + p_unfolded == pytest.approx(1.0)


def test_analyse_run_never_counts_a_transition_across_a_segment_seam():
    """A segment ending unfolded followed by one starting folded would splice into a refolding; it must not."""
    ends_unfolded = np.r_[np.full(50, 0.9), np.full(50, 0.1)]
    starts_folded = np.full(100, 0.9)
    result = analyse_run(
        [ends_unfolded, starts_folded],
        temperature=300.0,
        dt_ps=1.0,
        q_unfolded=0.25,
        q_folded=0.6,
        min_dwell_ps=1.0,
        n_bootstrap=10,
    )
    assert result["n_events_folded_to_unfolded"] == 1
    assert result["n_events_unfolded_to_folded"] == 0
    assert result["p_folded"] == pytest.approx(150 / 200)


def test_load_cv_segments_splits_on_segment_lengths_and_names_a_missing_cv(tmp_path):
    """The CV comes back as independent segments in the file's frame spacing; an absent CV is a KeyError."""
    path = tmp_path / "cv_cvs.npz"
    np.savez(
        path,
        native_contacts=np.arange(30, dtype=float),
        dt_ps=np.float64(5.0),
        stride=np.int64(1),
        segment_lengths=np.array([10, 20], dtype=np.int64),
    )
    segments, dt_ps, meta = load_cv_segments(path, "native_contacts")
    assert [len(s) for s in segments] == [10, 20]
    assert dt_ps == 5.0
    assert meta["segment_lengths"] == [10, 20]

    with pytest.raises(KeyError, match="rg"):
        load_cv_segments(path, "rg")


def test_state_series_rejects_overlapping_cores():
    """A folded core edge at or below the unfolded one cannot define two states."""
    with pytest.raises(ValueError, match="overlap"):
        state_series(np.linspace(0, 1, 10), 0.7, 0.3)


def test_locate_basins_raises_on_a_surface_with_one_basin():
    """A trajectory that never leaves one basin is not two-state, and says so rather than returning one."""
    cv = np.random.default_rng(0).normal(0.9, 0.02, 5000).clip(0, 1)
    with pytest.raises(ValueError, match="not two-state"):
        locate_basins(cv)
