"""Discrete tables: OpenMM's ``Discrete1D/2D/3DFunction`` read into plain lists and looked up as in OpenMM."""

import numpy as np
import pytest
import torch

from md_simulations.torch_potentials.native.expressions import ExpressionError
from md_simulations.torch_potentials.native.expressions.tables import table_function, table_meta
from md_simulations.torch_potentials.native.spec import UnsupportedForceError

DISCRETE_SIZES = {1: (5,), 2: (3, 4), 3: (2, 3, 4)}  # asymmetric: a swapped index order is caught
DISCRETE_ARGS = ("x", "y", "z")
# Integers, near-integers (rounding either way), halves (away from zero) and a value just below one half.
DISCRETE_INDEX_POINTS = (
    0.0, 1.0, 1.0 + 1e-9, 1.0 - 1e-9, 0.4999999, 0.5, 0.49999999999999994, 1.5, 2.0, 2.5, 3.0 - 1e-12,
    -0.4, -1e-3, 1.0000001, 1.4999999,
)  # fmt: skip


def _discrete_function(openmm, dim: int):
    """An OpenMM ``Discrete{dim}DFunction`` with distinct values and its flat value list."""
    sizes = DISCRETE_SIZES[dim]
    values = np.random.default_rng(dim).uniform(-3.0, 3.0, int(np.prod(sizes))).tolist()
    cls = getattr(openmm, f"Discrete{dim}DFunction")
    return (cls(values) if dim == 1 else cls(*sizes, values)), values


def _openmm_table(function, dim: int, points: list[tuple[float, ...]]) -> np.ndarray:
    """OpenMM's table value at each point: the arguments are global parameters of a compound force."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    names = DISCRETE_ARGS[:dim]
    force = openmm.CustomCompoundBondForce(2, f"tab({','.join(names)})")
    force.addTabulatedFunction("tab", function)
    for name in names:
        force.addGlobalParameter(name, 0.0)
    force.addBond([0, 1], [])
    system = openmm.System()
    system.addParticle(1.0)
    system.addParticle(1.0)
    system.addForce(force)
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    context.setPositions([openmm.Vec3(0, 0, 0), openmm.Vec3(1, 0, 0)])
    out = np.empty(len(points))
    for i, point in enumerate(points):
        for name, value in zip(names, point, strict=True):
            context.setParameter(name, value)
        out[i] = context.getState(getEnergy=True).getPotentialEnergy()._value
    return out


def _arguments(points: list[tuple[float, ...]], dim: int) -> list[torch.Tensor]:
    """One tensor per table axis from a list of index points."""
    return [torch.tensor([p[axis] for p in points]) for axis in range(dim)]


def test_table_meta_reads_a_function_into_plain_lists() -> None:
    """``table_meta`` gives ``kind``, ``sizes`` and ``values`` as plain lists, and ``table_function`` takes either form."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    for dim, sizes in DISCRETE_SIZES.items():
        function, values = _discrete_function(openmm, dim)
        meta = table_meta(function)
        assert meta == {"kind": f"Discrete{dim}DFunction", "sizes": list(sizes), "values": values}
        assert all(type(s) is int for s in meta["sizes"])
        assert all(type(v) is float for v in meta["values"])
        corner = tuple(float(s - 1) for s in sizes)
        from_function, from_meta = table_function(function), table_function(meta)
        assert from_function(*corner).item() == from_meta(*corner).item() == values[-1]


def test_lookups_equal_openmm_in_every_argument_position() -> None:
    """Lookups equal OpenMM's at integer, near-integer and half indices, and at every point of the table."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    for dim, sizes in DISCRETE_SIZES.items():
        function, _ = _discrete_function(openmm, dim)
        # Every in-range rounded index per axis, so each point of the table is read at least once.
        valid = [
            [
                v
                for v in DISCRETE_INDEX_POINTS
                if 0 <= int(np.sign(v) * np.floor(abs(v) + 0.5)) < size
            ]
            for size in sizes
        ]
        rng = np.random.default_rng(10 + dim)
        points = [tuple(float(rng.choice(axis)) for axis in valid) for _ in range(120)]
        points += [tuple(float(c) for c in corner) for corner in np.ndindex(*sizes)]
        lookup = table_function(function)  # read before OpenMM's force takes ownership
        expected = _openmm_table(function, dim, points)
        got = lookup(*_arguments(points, dim))
        torch.testing.assert_close(got, torch.tensor(expected), rtol=0, atol=0)


def test_round_half_away_from_zero() -> None:
    """An index of exactly one half rounds up in magnitude (2.5 reads 3, -0.5 reads -1, clamped to 0), a hair below rounds down."""
    values = [0.0, 10.0, 20.0, 30.0, 40.0]
    lookup = table_function({"kind": "Discrete1DFunction", "sizes": [5], "values": values})
    x = torch.tensor(
        [0.5, 1.5, 2.5, 0.49999999999999994, 1.4999999, -0.5, -0.4, 3.5], dtype=torch.float64
    )
    assert lookup(x).tolist() == [10.0, 20.0, 30.0, 0.0, 10.0, 0.0, 0.0, 40.0]


def test_indices_outside_the_table_clamp_like_openmm() -> None:
    """An index outside the table reads the nearest end, as OpenMM's Reference platform does.

    ``1e30`` is not among the points: OpenMM converts the index to a C++ ``int``, which is undefined
    behaviour there (arm64 saturates to the top end, x86_64 gives the bottom end), while the native lookup
    clamps to the top end everywhere."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    for dim in (1, 2):
        function, _ = _discrete_function(openmm, dim)
        lookup = table_function(function)
        out_of_range = [-1e9, -2.0, -0.5000001, 2.4, 2.5, 7.0]
        points = [(v,) * dim for v in out_of_range] + [(-3.0,) + (1.0,) * (dim - 1)]
        expected = _openmm_table(function, dim, points)
        got = lookup(*_arguments(points, dim))
        torch.testing.assert_close(got, torch.tensor(expected), rtol=0, atol=0)


def test_arguments_may_be_floats_and_the_result_takes_their_dtype() -> None:
    """Float arguments are accepted, the result takes a tensor argument's dtype, and an integer tensor does not truncate a float."""
    lookup = table_function(
        {
            "kind": "Discrete2DFunction",
            "sizes": [2, 3],
            "values": [0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
        }
    )
    assert lookup(1.0, 1.0).item() == 11.0
    assert lookup(torch.tensor([0.0, 1.0], dtype=torch.float32), 1.0).dtype == torch.float32
    assert lookup(torch.tensor([0]), 1.5).item() == 20.0


def test_a_wrong_argument_count_raises_when_called() -> None:
    """A lookup called with the wrong number of arguments raises ``ExpressionError``."""
    lookup = table_function({"kind": "Discrete2DFunction", "sizes": [2, 2], "values": [0.0] * 4})
    with pytest.raises(ExpressionError, match="2 argument"):
        lookup(1.0)


def test_a_table_with_the_wrong_number_of_values_raises() -> None:
    """A function whose value list does not fill its sizes raises ``UnsupportedForceError``."""

    class Discrete2DFunction:
        """A duck-typed function holding three values for a 2 x 2 table."""

        def getFunctionParameters(self):
            return (2, 2, [0.0, 1.0, 2.0])

    with pytest.raises(UnsupportedForceError, match="3 values for sizes"):
        table_meta(Discrete2DFunction())


def test_continuous_functions_raise_unsupported() -> None:
    """``Continuous1D/2D/3DFunction`` raise ``UnsupportedForceError`` naming the class."""
    for name in ("Continuous1DFunction", "Continuous2DFunction", "Continuous3DFunction"):
        function = type(name, (), {})()
        for convert in (table_meta, table_function):
            with pytest.raises(UnsupportedForceError, match=name):
                convert(function)
