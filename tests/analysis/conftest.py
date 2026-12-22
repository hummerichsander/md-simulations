from collections.abc import Callable
from typing import Any

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def _analysis_extra() -> None:
    """Skip the analysis tests where scipy, which the free-energy helpers import lazily, is absent."""
    pytest.importorskip("scipy")


@pytest.fixture
def ca_trajectory() -> Callable[..., Any]:
    """Build Cα-only mdtraj trajectories from coordinates.

    :return: ``make(xyz, box=None)``, where ``xyz`` is ``(n_frames, n_res, 3)`` in nm and ``box``
        is the edge of a cubic cell in nm, or ``None`` for a non-periodic trajectory."""
    mdtraj = pytest.importorskip("mdtraj")

    def make(xyz: np.ndarray, box: float | None = None):
        xyz = np.asarray(xyz, dtype=np.float32)
        top = mdtraj.Topology()
        chain = top.add_chain()
        for i in range(xyz.shape[1]):
            res = top.add_residue("ALA", chain, resSeq=i + 1)
            top.add_atom("CA", mdtraj.element.carbon, res)
        cell = {}
        if box is not None:
            cell = {
                "unitcell_lengths": np.full((len(xyz), 3), box, dtype=np.float32),
                "unitcell_angles": np.full((len(xyz), 3), 90.0, dtype=np.float32),
            }
        return mdtraj.Trajectory(xyz, top, **cell)

    return make


@pytest.fixture
def no_latex(monkeypatch: pytest.MonkeyPatch) -> None:
    """Append scienceplots' ``no-latex`` style wherever the code under test selects a style."""
    plt = pytest.importorskip("matplotlib.pyplot")
    use = plt.style.use
    monkeypatch.setattr(plt.style, "use", lambda styles: use([*styles, "no-latex"]))
