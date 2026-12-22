import logging
from pathlib import Path

import numpy as np
import openmm.unit as unit
import pytest

from md_simulations.config import CGSchNetConfig
from md_simulations.core.system import BuiltSystem
from md_simulations.sampling.h_bond_system import (
    bond_groups,
    build_frozen_system,
    diagnostics,
    equilibrate_frames,
    shard_bounds,
)

LOG = logging.getLogger("test")


def _equilibrate(h_bond_system, seed: int = 11, n_frames: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Equilibrate copies of the built structure for 10 steps on the Reference platform.

    :return: The input positions and the output, both ``(n_frames, N, 3)``."""
    config, built = h_bond_system.config, h_bond_system.built
    positions = np.repeat(h_bond_system.positions[None], n_frames, axis=0)
    simulation = BuiltSystem(built.topology, built.system, positions[0]).simulation(
        config.temperature, friction=1.0, timestep=0.0005, seed=seed, platform="Reference"
    )
    out = equilibrate_frames(
        positions,
        built.system,
        built.topology,
        h_bond_system.movers,
        temperature=config.temperature,
        timestep=0.0005,
        equilibration_time=0.005,
        seed=seed,
        simulation=simulation,
    )
    return positions, out


def test_only_the_free_ends_are_mobile(h_bond_system) -> None:
    """Every atom that is not a constrained bond's free end has zero mass, and no constraint is left."""
    system = h_bond_system.built.system
    mobile = {
        i
        for i in range(system.getNumParticles())
        if system.getParticleMass(i).value_in_unit(unit.dalton) > 0
    }

    assert mobile == set(h_bond_system.movers.tolist())
    assert 0 < len(mobile) < system.getNumParticles()
    assert system.getNumConstraints() == 0


def test_bond_groups_split_the_bonds_by_element_pair(h_bond_system) -> None:
    """Each bond lands in exactly one ``<anchor>-<mover>`` group, label-sorted."""
    groups = bond_groups(h_bond_system.built.topology, h_bond_system.movers, h_bond_system.anchors)

    assert list(groups) == sorted(groups)
    assert {"C-H", "N-H"} <= set(groups)
    assert np.array_equal(np.sort(np.concatenate(list(groups.values()))), np.arange(17))


def test_frozen_atoms_come_back_bit_identical_while_the_free_ends_move(h_bond_system) -> None:
    """The conditioning coordinates are preserved exactly, and the atoms being equilibrated leave theirs."""
    movers = h_bond_system.movers
    positions, out = _equilibrate(h_bond_system)

    frozen = np.setdiff1d(np.arange(positions.shape[1]), movers)
    assert np.array_equal(out[:, frozen], positions[:, frozen])
    assert not np.allclose(out[:, movers], positions[:, movers])


def test_the_seed_decides_the_draw_of_every_frame(h_bond_system) -> None:
    """The same seed reproduces the output, another one does not, and identical frames differ."""
    _, a = _equilibrate(h_bond_system, seed=11)
    _, b = _equilibrate(h_bond_system, seed=11)
    _, c = _equilibrate(h_bond_system, seed=12)

    assert np.array_equal(a, b)
    assert not np.allclose(a, c)
    assert not np.allclose(a[0], a[1])


def test_shards_tile_the_selection_in_order() -> None:
    """The shards are contiguous, disjoint and in order, cover the selection, and a stop is clamped."""
    bounds = [shard_bounds(1000, i, 7, start=100, stop=900) for i in range(7)]

    assert bounds[0][0] == 100 and bounds[-1][1] == 900
    assert all(stop == start for (_, stop), (start, _) in zip(bounds, bounds[1:]))
    assert max(b - a for a, b in bounds) - min(b - a for a, b in bounds) <= 1
    assert shard_bounds(10, 0, 1, stop=99) == (0, 10)


def test_diagnostics_turn_moments_into_picometre_widths() -> None:
    """Widths come from the running moments in pm, energies in kJ/mol, ratios against sigma."""
    # two bonds over two frames: d - r0 is {1, 3} pm then {2, 4} pm for the first, {0, 0} then
    # {1, 1} pm for the second, so the widths are 1 pm and 0 pm before and after
    moments = np.array([[0.004, 0.0], [1e-5, 0.0], [0.006, 0.002], [2e-5, 2e-6]])
    values = diagnostics(
        moments,
        2,
        np.array([30.0, 10.0]),
        sigma=np.array([0.001, 0.001]),
        groups={"C-H": np.array([0]), "N-H": np.array([1])},
    )

    assert values["width/in_pm"] == pytest.approx(0.5)
    assert values["width/out_pm"] == pytest.approx(0.5)
    assert values["shift/out_pm"] == pytest.approx(2.0)
    assert values["energy/drop_kJ_mol"] == pytest.approx(10.0)
    assert values["width/out_over_analytic"] == pytest.approx(0.5)
    assert values["width/C-H_out_pm"] == pytest.approx(1.0)
    assert values["width/N-H_out_over_analytic"] == pytest.approx(0.0, abs=1e-6)


def test_equilibrate_frames_refuses_input_it_would_silently_get_wrong(h_bond_system) -> None:
    """A constrained system, a sub-step time, no friction and a seed count off by one all raise."""
    config, built = h_bond_system.config, h_bond_system.built
    positions = np.repeat(h_bond_system.positions[None], 2, axis=0)
    base = dict(
        mobile=h_bond_system.movers,
        temperature=config.temperature,
        timestep=0.0005,
        equilibration_time=0.005,
    )

    constrained = built.system.__copy__()
    constrained.addConstraint(0, 1, 0.1)
    with pytest.raises(ValueError, match="constraints"):
        equilibrate_frames(positions, constrained, built.topology, friction=1.0, **base)
    with pytest.raises(ValueError, match="shorter than one"):
        equilibrate_frames(
            positions,
            built.system,
            built.topology,
            friction=1.0,
            **base | {"equilibration_time": 1e-4},
        )
    with pytest.raises(ValueError, match="friction"):
        equilibrate_frames(positions, built.system, built.topology, **base)
    with pytest.raises(ValueError, match="frame seeds"):
        equilibrate_frames(
            positions, built.system, built.topology, friction=1.0, frame_seeds=np.arange(3), **base
        )


def test_unusable_selections_are_refused(h_bond_system, sample_configs: dict[str, dict]) -> None:
    """A non-OpenMM engine, a selection with nothing frozen, and a bad shard all raise."""
    n_atoms = h_bond_system.built.system.getNumParticles()

    with pytest.raises(NotImplementedError, match="OpenMM engine"):
        build_frozen_system(
            CGSchNetConfig(**sample_configs["cgschnet"]), Path("."), np.array([0]), LOG
        )
    with pytest.raises(ValueError, match="nothing to condition on"):
        build_frozen_system(h_bond_system.config, h_bond_system.data_root, np.arange(n_atoms), LOG)
    with pytest.raises(ValueError, match="out of range"):
        shard_bounds(100, 3, 3)
    with pytest.raises(ValueError, match="empty selection"):
        shard_bounds(100, 0, 2, start=50, stop=50)
