import numpy as np
import pytest

from md_simulations.analysis.cvs import (
    CVS,
    compute_cvs,
    fraction_native_contacts,
    fraction_nonnative_contacts,
    plot_cv_free_energy,
)

# Contacts (0, 3), (0, 4), (1, 4) are native at 0.3-0.37 nm; bead 5 sits far from beads 0-2.
NATIVE = np.array(
    [[0, 0, 0], [0.3, 0, 0], [0.3, 0.3, 0], [0, 0.3, 0], [0.15, 0.15, 0.3], [1.5, 0.15, 0]]
)


@pytest.fixture
def chain(ca_trajectory):
    """Return ``(trajectory, native)`` of five frames of the six-bead chain.

    The frames are the native structure, a rigid motion of it, a 1.5x scaling, bead 4 pulled away
    from the native contacts, and bead 5 pushed into contact with beads 0-2."""
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    moved = NATIVE @ rotation.T + [2.0, -1.0, 0.5]
    pulled, pushed = NATIVE.copy(), NATIVE.copy()
    pulled[4] = [0.15, 0.15, 3.0]
    pushed[5] = [0.15, 0.15, -0.3]
    traj = ca_trajectory(np.stack([NATIVE, moved, 1.5 * NATIVE, pulled, pushed]))
    return traj, traj[0]


def test_compute_cvs_returns_one_array_per_cv_and_forwards_the_contact_cutoff(chain):
    """Every registered CV is returned in order, and ``q_native_cutoff`` reaches ``Q``."""
    traj, native = chain
    cvs = compute_cvs(traj, native, list(CVS))
    assert list(cvs) == list(CVS)
    assert all(v.shape == (traj.n_frames,) for v in cvs.values())

    # Only contact (0, 3), at 0.3 nm, is native below 0.34 nm, and the pulled bead leaves it intact.
    narrow = compute_cvs(traj, native, ["native_contacts"], q_native_cutoff=0.34)
    assert narrow["native_contacts"][3] > 0.99
    assert cvs["native_contacts"][3] < 0.4


def test_size_and_shape_cvs_match_their_closed_forms(chain):
    """Rg and end-to-end follow the coordinates; RMSD is zero for a rigid motion and (s - 1) Rg for a scaling by s."""
    traj, native = chain
    cvs = compute_cvs(traj, native, ["rg", "end_to_end", "rmsd"])
    x = traj.xyz.astype(float)
    rg = np.sqrt(((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=2).mean(axis=1))
    assert np.allclose(cvs["rg"], rg, atol=1e-5)
    assert np.allclose(cvs["end_to_end"], np.linalg.norm(x[:, 5] - x[:, 0], axis=1), atol=1e-5)
    assert np.allclose(cvs["rmsd"][:3], [0.0, 0.0, 0.5 * rg[0]], atol=2e-3)


def test_native_contacts_fall_with_each_broken_contact(chain):
    """Q is 1 for the native structure and a rigid motion, and 1/3 once two of three contacts break."""
    traj, native = chain
    q = compute_cvs(traj, native, ["native_contacts"])["native_contacts"]
    assert np.allclose(q[[0, 1, 4]], 1.0, atol=1e-3)
    assert q[3] == pytest.approx(1 / 3, abs=1e-3)


def test_nonnative_contacts_count_pairs_that_were_apart_in_the_reference(chain):
    """Three pairs are apart in the reference; pushing bead 5 in forms all three, which is 3 / n_native."""
    traj, native = chain
    nonnative = compute_cvs(traj, native, ["nonnative_contacts"])["nonnative_contacts"]
    assert np.allclose(nonnative, [0.0, 0.0, 0.0, 0.0, 1.0])


@pytest.mark.parametrize(
    ("cv", "native_given", "error"), [("nope", True, KeyError), ("rmsd", False, ValueError)]
)
def test_compute_cvs_rejects_what_it_cannot_compute(chain, cv, native_given, error):
    """An unknown CV name and a native-requiring CV without a reference are both refused."""
    traj, native = chain
    with pytest.raises(error):
        compute_cvs(traj, native if native_given else None, [cv])


@pytest.mark.parametrize("contacts", [fraction_native_contacts, fraction_nonnative_contacts])
def test_contact_cvs_refuse_a_reference_without_native_contacts(ca_trajectory, contacts):
    """An extended chain has no pair within the cutoff, so there is no native set to measure."""
    xyz = np.zeros((1, 8, 3))
    xyz[..., 0] = 0.38 * np.arange(8)
    traj = ca_trajectory(xyz)
    with pytest.raises(ValueError, match="No native contacts"):
        contacts(traj, traj[0])


def test_plot_cv_free_energy_writes_a_pdf(tmp_path, no_latex):
    """Two CVs give one panel, written as a non-empty PDF."""
    rng = np.random.default_rng(0)
    out = tmp_path / "cv_fes.pdf"
    plot_cv_free_energy({"rg": rng.normal(1.0, 0.1, 200), "rmsd": rng.normal(0.3, 0.05, 200)}, out)
    assert out.stat().st_size > 0


def test_plot_cv_free_energy_needs_two_cvs(tmp_path):
    """A single CV has no pairwise surface."""
    with pytest.raises(ValueError, match="at least two"):
        plot_cv_free_energy({"rg": np.zeros(10)}, tmp_path / "cv_fes.pdf")
