"""Lepton compiler: every operator, built-in and definition against OpenMM's own evaluation."""

import contextlib

import numpy as np
import pytest
import torch

from md_simulations.torch_potentials.native.expressions import (
    ExpressionError,
    compile_expression,
)
from md_simulations.torch_potentials.native.expressions.tables import table_function

RTOL = 1e-12
ATOL = 1e-14

# Obc2 and GBn2 strings of openmm/app/data/implicit (Finding 3), as built by the AMBER engine.
OBC2_I = (
    "select(step(r+sr2-or1), 0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r), 0);"
    "U=r+sr2;L=max(or1, D);D=abs(r-sr2)"
)
OBC2_B = "1/(1/or-tanh(psi-0.8*psi^2+4.85*psi^3)/radius);psi=I*or; radius=or+offset; offset=0.009"
GB_SELF = (
    "-0.5*138.935485*(1/soluteDielectric-1/solventDielectric)*charge^2/B; solventDielectric=78.5; "
    "soluteDielectric=1; kappa=0; offset=0.008999999999999999; cutoff=2"
)
GB_SURFACE = (
    "28.3919551*(radius+0.14)^2*(radius/B)^6; radius=or+offset; solventDielectric=78.5; "
    "soluteDielectric=1; kappa=0; offset=0.008999999999999999; cutoff=2"
)
GB_PAIR = (
    "-138.935485*(1/soluteDielectric-1/solventDielectric)*charge1*charge2*(1/f-0.5);"
    "f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2))); solventDielectric=78.5; soluteDielectric=1; "
    "kappa=0; offset=0.008999999999999999; cutoff=2"
)
GBN2_I = (
    "Ivdw+neckScale*Ineck;Ineck=step(radius1+radius2+neckCut-r)*getm0(radindex1,radindex2)/"
    "(1+100*(r-getd0(radindex1,radindex2))^2+0.3*1000000*(r-getd0(radindex1,radindex2))^6);"
    "Ivdw=select(step(r+sr2-or1), 0.5*(1/L-1/U+0.25*(r-sr2^2/r)*(1/(U^2)-1/(L^2))+0.5*log(L/U)/r), 0);"
    "U=r+sr2;L=max(or1, D);D=abs(r-sr2);radius1=or1+offset; radius2=or2+offset;"
    "neckScale=0.826836; neckCut=0.68; offset=0.0195141"
)
GBN2_B = "1/(1/or-tanh(alpha*psi-beta*psi^2+gamma*psi^3)/radius);psi=I*or; radius=or+offset; offset=0.0195141"
GBN2_PAIR = (
    "-138.935485*(1/soluteDielectric-1/solventDielectric)*charge1*charge2/f;"
    "f=sqrt(r^2+B1*B2*exp(-r^2/(4*B1*B2))); solventDielectric=78.5; soluteDielectric=1; kappa=0; "
    "offset=0.0195141"
)
CHARMM_BOND = "4*epsilon*((sigma/r)^12-(sigma/r)^6)"
CHARMM_TORSION = "k*(theta-theta0)^2"
CHARMM_NONBONDED = "acoef(type1, type2)/r^12 - bcoef(type1, type2)/r^6;"

TABLE_SIZE = 4
_RNG = np.random.default_rng(2)
TABLE_NAMES = (("getm0", "m0"), ("getd0", "d0"), ("acoef", "acoef"), ("bcoef", "bcoef"))
TABLES = {
    name: _RNG.uniform(0.1, 2.0, TABLE_SIZE * TABLE_SIZE) for name in ("m0", "d0", "acoef", "bcoef")
}


def _lookup(name: str):
    """A ``Discrete2DFunction`` lookup of the table ``name`` (first index fastest)."""
    values = TABLES[name[3:] if name.startswith("get") else name].tolist()
    return table_function(
        {"kind": "Discrete2DFunction", "sizes": [TABLE_SIZE, TABLE_SIZE], "values": values}
    )


FUNCTIONS = {name: _lookup(name) for name, _ in TABLE_NAMES}


def _openmm_values(text: str, points: dict[str, list[float]]) -> np.ndarray:
    """OpenMM's value of ``text`` per sample: a two-particle bond force, variables as globals.

    ``r`` is the distance of the pair. An expression without tabulated functions runs in a
    ``CustomBondForce``; one with them (``CustomBondForce`` takes none) in a two-particle
    ``CustomCompoundBondForce`` with ``r = distance(p1, p2)`` appended, the ``Discrete2DFunction``
    tables of ``TABLES`` attached under their names."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    n = len(next(iter(points.values())))
    tables = [(name, key) for name, key in TABLE_NAMES if name in text]
    if tables:
        suffix = "r=distance(p1,p2)" if "r" in points else ""
        force = openmm.CustomCompoundBondForce(2, text.rstrip().rstrip(";") + ";" + suffix)
        for name, key in tables:
            force.addTabulatedFunction(
                name, openmm.Discrete2DFunction(TABLE_SIZE, TABLE_SIZE, TABLES[key].tolist())
            )
        force.addBond([0, 1], [])
    else:
        force = openmm.CustomBondForce(text)
        force.addBond(0, 1, [])
    for name in points:
        if name != "r":
            force.addGlobalParameter(name, 0.0)
    system = openmm.System()
    system.addParticle(1.0)
    system.addParticle(1.0)
    system.addForce(force)
    context = openmm.Context(
        system, openmm.VerletIntegrator(0.001), openmm.Platform.getPlatformByName("Reference")
    )
    out = np.empty(n)
    for i in range(n):
        for name, values in points.items():
            if name != "r":
                context.setParameter(name, values[i])
        distance = points["r"][i] if "r" in points else 1.0
        context.setPositions([openmm.Vec3(0, 0, 0), openmm.Vec3(distance, 0, 0)])
        out[i] = context.getState(getEnergy=True).getPotentialEnergy()._value
    return out


def assert_matches_openmm(text: str, points: dict[str, list[float]]) -> None:
    """The compiled ``text`` equals OpenMM's value at every point (``rtol=1e-12``, NaN equal to NaN)."""
    expected = _openmm_values(text, points)
    got = compile_expression(text, FUNCTIONS)({k: torch.tensor(v) for k, v in points.items()})
    expected = torch.tensor(expected)
    torch.testing.assert_close(
        torch.broadcast_to(got, expected.shape),
        expected,
        rtol=RTOL,
        atol=ATOL,
        equal_nan=True,
        msg=lambda m: f"{text}\n{m}",
    )


def _draw(
    spec: dict[str, tuple[float, float]], n: int = 12, seed: int = 0
) -> dict[str, list[float]]:
    """``n`` uniform samples per variable from its ``(low, high)`` range."""
    rng = np.random.default_rng(seed)
    return {name: rng.uniform(lo, hi, n).tolist() for name, (lo, hi) in spec.items()}


XY = {"x": (-2.0, 2.0), "y": (0.3, 2.5)}

OPERATORS = [
    "x+y",
    "x-y",
    "x*y",
    "x/y",
    "y^x",
    "x-y-x",
    "x/y/y",
    "x+y*x",
    "(x+y)*x",
    "x/(y+1)",
    "-x^2",
    "-x*y",
    "-2^2",
    "2^3^2",
    "2^-1",
    "2^-y^2",
    "y^-x^2",
    "-y^-x",
    "x^-1^2",
    "2*-x",
    "x- -y",
    "--x",
    "1/-x",
    "-1/y^2",
    "-(x)^2",
    "(-x)^2",
    "2*3^2",
    "y^x^2",
    "(y^x)^2",
    "x^3",
    "x^0",
    "y^0.5",
    "y^-0.5",
    "1e2+.5+5.",
    "1e-3*x",
    "2 ^ 3 * 2",
]

DEFINITIONS = [
    "a;a=1+b;b=2",
    "a*b+x;b=a+1;a=x^2",
    "a+b+c;a=x*b;b=y/c;c=2+x^2",
    "x*(a+a);a=y+1",
    "5;",
    "x+1 ; ",
    "a/b; a = x+1 ;  b = y*y+1;",
    "step(a)*b;a=x-1;b=y",
]

UNARY_DOMAINS = {
    "sqrt": (0.0, 3.0),
    "exp": (-3.0, 3.0),
    "log": (0.1, 5.0),
    "sin": (-4.0, 4.0),
    "cos": (-4.0, 4.0),
    "sec": (-1.2, 1.2),
    "csc": (0.2, 2.9),
    "tan": (-1.2, 1.2),
    "cot": (0.2, 2.9),
    "asin": (-0.99, 0.99),
    "acos": (-0.99, 0.99),
    "atan": (-5.0, 5.0),
    "sinh": (-3.0, 3.0),
    "cosh": (-3.0, 3.0),
    "tanh": (-3.0, 3.0),
    "erf": (-3.0, 3.0),
    "erfc": (-3.0, 3.0),
    "step": (-2.0, 2.0),
    "delta": (-2.0, 2.0),
    "square": (-3.0, 3.0),
    "cube": (-3.0, 3.0),
    "recip": (0.2, 4.0),
    "abs": (-3.0, 3.0),
    "floor": (-3.0, 3.0),
    "ceil": (-3.0, 3.0),
}


@contextlib.contextmanager
def no_host_sync():
    """Make ``Tensor.__bool__``, ``Tensor.item`` and ``torch.argmax`` raise: a host sync or a value read."""

    def refuse(*args, **kwargs):
        raise AssertionError("a host sync (bool, item or argmax of a tensor) ran")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch.Tensor, "__bool__", refuse)
        patch.setattr(torch.Tensor, "item", refuse)
        patch.setattr(torch, "argmax", refuse)
        yield


@contextlib.contextmanager
def no_host_constants():
    """Make ``torch.tensor`` and ``torch.as_tensor`` raise: a constant must be filled in on the device.

    On the GPU a ``torch.tensor(x, device=...)`` is a synchronising host-to-device copy; the CPU has no copy
    to observe, so the call itself is what the tests refuse."""

    def refuse(*args, **kwargs):
        raise AssertionError("a constant was built by torch.tensor/as_tensor (a host copy on CUDA)")

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(torch, "tensor", refuse)
        patch.setattr(torch, "as_tensor", refuse)
        yield


def test_compiled_expressions_take_their_dtype_and_shape_from_the_variables() -> None:
    """Constants fold to 0-d float64, variables carry dtype and shape, a supplied function wins and shared subtrees run once."""
    assert compile_expression("2^3^2")({}).item() == 512.0
    assert compile_expression("1/4")({}).dtype == torch.float64
    assert compile_expression("x+3")({"x": 2.0}).item() == 5.0
    x = torch.linspace(1, 2, 5, dtype=torch.float32)
    out = compile_expression("sqrt(x)+2*x^2-1/x")({"x": x})
    assert out.dtype == torch.float32 and out.shape == (5,)
    grid = compile_expression("a*b")({"a": torch.ones(3, 1), "b": torch.ones(1, 4)})
    assert grid.shape == (3, 4)

    f = compile_expression("a*getm0(i, j)+x;a=y^2", FUNCTIONS)
    assert f.variables == ("i", "j", "x", "y")
    assert (
        compile_expression("abs(x)", {"abs": lambda a: a + 100})({"x": torch.tensor(1.0)}) == 101.0
    )
    assert compile_expression("foo(x)", {"foo": lambda a: 2 * a})({"x": torch.tensor(3.0)}) == 6.0

    calls = []

    def counting(a: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return a

    compile_expression("g+g*g+g^2;g=probe(x)", {"probe": counting})({"x": torch.tensor(2.0)})
    assert len(calls) == 1


def test_operators_and_definitions_equal_openmm() -> None:
    """Every operator, the binding of ``^`` and a prefix minus, and the ``;`` definitions give OpenMM's values."""
    for text in (*OPERATORS, *DEFINITIONS):
        assert_matches_openmm(text, _draw(XY))


def test_builtin_functions_equal_openmm() -> None:
    """Each built-in over its domain, a tie in ``min``/``max``, ``step``/``delta`` at the boundary and ``select`` match OpenMM."""
    for name, domain in UNARY_DOMAINS.items():
        assert_matches_openmm(f"{name}(x)", _draw({"x": domain}))
        assert_matches_openmm(f"2*{name}(x/2)+y", _draw({"x": domain, "y": (0.0, 1.0)}, seed=1))
    for name in ("atan2", "min", "max"):
        assert_matches_openmm(f"{name}(x, y)", _draw(XY))
        assert_matches_openmm(f"{name}(x, y)", {"x": [1.5, -1.0, 0.0], "y": [1.5, -1.0, 0.0]})

    # OpenMM answers 0 for both step and delta at -0.0; the compiler follows IEEE, where -0.0 == 0.
    x = [0.0, 1e-300, -1e-300, 1e-16, -1e-16, 1.0, -1.0, float(np.finfo(float).tiny), -5e-324]
    assert_matches_openmm("step(x)+3*delta(x)+step(x-1)", {"x": x})
    got = compile_expression("step(x)")({"x": torch.tensor([0.0, -0.0, -1e-300])})
    assert got.tolist() == [1.0, 1.0, 0.0]
    got = compile_expression("delta(x)")({"x": torch.tensor([0.0, -0.0, 1e-300])})
    assert got.tolist() == [1.0, 1.0, 0.0]

    c = [0.0, 1e-300, -1.0, 1.0, 5.0, -1e-300, 0.0, 2.0]
    points = {"c": c, "x": list(range(1, 9)), "y": [10.0 * i for i in range(1, 9)]}
    assert_matches_openmm("select(c, x, y)*2+select(step(x-4), y, c)", points)
    assert_matches_openmm("select(1, x, y)+select(0, x, y)", points)


def test_the_gb_and_charmm_expressions_equal_openmm() -> None:
    """The OBC2 and GBn2 computed values and energy terms and the CHARMM36 custom terms (with their tables) match OpenMM."""
    pair = {
        "r": (0.1, 1.5),
        "B1": (0.1, 0.9),
        "B2": (0.1, 0.9),
        "charge1": (-1, 1),
        "charge2": (-1, 1),
    }
    assert_matches_openmm(
        OBC2_I, _draw({"r": (0.05, 1.2), "sr2": (0.05, 0.18), "or1": (0.08, 0.2)}, 40)
    )
    assert_matches_openmm(OBC2_B, _draw({"I": (0.5, 6.0), "or": (0.08, 0.2)}, 20))
    assert_matches_openmm(GB_SELF, _draw({"B": (0.1, 0.9), "charge": (-1.0, 1.0)}))
    assert_matches_openmm(GB_SURFACE, _draw({"B": (0.1, 0.9), "or": (0.08, 0.2)}))
    assert_matches_openmm(GB_PAIR, _draw(pair))

    indices = {
        "radindex1": [float(i % TABLE_SIZE) for i in range(30)],
        "radindex2": [float((i // 3) % TABLE_SIZE) for i in range(30)],
    }
    neck = _draw(
        {"r": (0.05, 1.0), "sr2": (0.05, 0.18), "or1": (0.08, 0.2), "or2": (0.08, 0.2)}, 30
    )
    assert_matches_openmm(GBN2_I, {**neck, **indices})
    born = {
        "I": (0.5, 6.0),
        "or": (0.08, 0.2),
        "alpha": (0.7, 1.1),
        "beta": (0.0, 0.5),
        "gamma": (1.0, 2.5),
    }
    assert_matches_openmm(GBN2_B, _draw(born, 20))
    assert_matches_openmm(GBN2_PAIR, _draw(pair))

    assert_matches_openmm(
        CHARMM_BOND, _draw({"r": (0.1, 0.9), "epsilon": (0.1, 1.0), "sigma": (0.2, 0.4)})
    )
    assert_matches_openmm(
        CHARMM_TORSION, _draw({"theta": (-3.0, 3.0), "theta0": (-3.0, 3.0), "k": (1.0, 100.0)})
    )
    types = {
        "type1": [float(i % TABLE_SIZE) for i in range(16)],
        "type2": [float(i // TABLE_SIZE) for i in range(16)],
    }
    assert_matches_openmm(CHARMM_NONBONDED, {**_draw({"r": (0.2, 1.0)}, 16), **types})


def test_select_evaluates_both_branches_without_a_host_sync() -> None:
    """A vector ``select`` runs both branches through ``torch.where``, and no value or constant is read on the host."""
    seen = []

    def probe(label: str):
        def run(a: torch.Tensor) -> torch.Tensor:
            seen.append(label)
            return a

        return run

    both = compile_expression(
        "select(c, one(x), two(x))", {"one": probe("one"), "two": probe("two")}
    )
    assert both({"c": torch.ones(3), "x": torch.arange(1.0, 4.0)}).tolist() == [1.0, 2.0, 3.0]
    assert sorted(seen) == ["one", "two"]

    r = torch.tensor([0.02, 0.1, 0.1, 0.3, 0.8, 0.05], dtype=torch.float64, requires_grad=True)
    other = {
        "sr2": torch.tensor([0.1, 0.1, 0.05, 0.1, 0.1, 0.05], dtype=torch.float64),
        "or1": torch.tensor([0.15, 0.12, 0.2, 0.1, 0.1, 0.5], dtype=torch.float64),
    }
    x = torch.tensor([0.0, 0.5, 0.0, 2.0, -1.0], dtype=torch.float64, requires_grad=True)
    obc2, recip = compile_expression(OBC2_I), compile_expression("select(x, 1/x, 0)")
    eager_obc2 = obc2({"r": r, **other})
    with no_host_sync():
        got_obc2, got_recip = obc2({"r": r, **other}), recip({"x": x})
        grads = torch.autograd.grad(got_obc2.sum() + got_recip.sum(), (r, x), create_graph=True)
    torch.testing.assert_close(got_obc2, eager_obc2)
    assert got_recip.tolist() == [0.0, 2.0, 0.0, 0.5, -1.0]
    assert all(torch.isfinite(g).all() for g in grads)

    tab = table_function({"kind": "Discrete1DFunction", "sizes": [3], "values": [10.0, 20.0, 30.0]})
    texts = ["select(x, 1/x, 0)", "2*x + 1", "x^2 + 3^x", "max(x, 0.25) - min(x, 1)", "atan2(x, 2)"]
    compiled = [compile_expression(t, {"tab": tab}) for t in (*texts, "tab(1)*x + tab(x)")]
    for dtype in (torch.float64, torch.float32):
        v = torch.tensor([0.5, 1.5, -2.0, 3.0], dtype=dtype, requires_grad=True)
        expected = [f({"x": v}) for f in compiled]
        with no_host_constants():
            got = [f({"x": v}) for f in compiled]
        for g, e in zip(got, expected, strict=True):
            assert g.dtype == dtype
            torch.testing.assert_close(g, e)


def test_select_gradients_stay_finite_where_an_unchosen_branch_is_singular() -> None:
    """The branch ``select`` does not choose feeds no NaN or infinity back, at first or second order."""
    x = torch.tensor([0.0, 0.5, 0.0, 2.0, -1.0], requires_grad=True)
    for text, expected in (
        ("select(x, 1/x, 0)", [0.0, -4.0, 0.0, -0.25, -1.0]),
        ("select(step(x-1), sqrt(x-1), 0)", [0.0, 0.0, 0.0, 0.5, 0.0]),
        ("select(step(x-1), log(x-1), 0)", [0.0, 0.0, 0.0, 1.0, 0.0]),
        # The fallback 1.0 is itself singular here: the unchosen entry still gets a zero cotangent.
        ("select(step(x-2), 1/(x-1), 0)", [0.0, 0.0, 0.0, -1.0, 0.0]),
    ):
        y = compile_expression(text)({"x": x})
        (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        (h,) = torch.autograd.grad(g.sum(), x)
        assert torch.isfinite(g).all() and torch.isfinite(h).all(), text
        torch.testing.assert_close(g, torch.tensor(expected), msg=lambda m, t=text: f"{t}\n{m}")

    for shape in ((), (1,)):
        for text, point in (("select(x, 1/x, 0)", 0.0), ("select(step(x-2), 1/(x-1), 0)", 1.0)):
            one = torch.full(shape, point, dtype=torch.float64, requires_grad=True)
            y = compile_expression(text)({"x": one})
            (g,) = torch.autograd.grad(y.sum(), one, create_graph=True)
            (h,) = torch.autograd.grad(g.sum(), one)
            assert y.item() == g.item() == h.item() == 0.0, text

    x = torch.tensor([0.0, 2.0, 0.5, 3.0], dtype=torch.float64, requires_grad=True)
    for text in (
        "select(step(x-1), select(step(x-2), 1/(x-1), log(x-1)), 1/(x-2))",
        "s + x; s = select(step(x-2), 1/(x-1), 0)",
        "select(step(d), sqrt(d), d^2); d = x-1",
    ):
        y = compile_expression(text)({"x": x})
        (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        (h,) = torch.autograd.grad(g.sum(), x)
        assert torch.isfinite(y).all() and torch.isfinite(g).all() and torch.isfinite(h).all(), text

    # A condition true everywhere or nowhere takes that branch's gradient and discards the other, 1/0.
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    (g,) = torch.autograd.grad(compile_expression("select(x, x^2, 1/0)")({"x": x}).sum(), x)
    torch.testing.assert_close(g, 2 * x.detach())
    (g,) = torch.autograd.grad(compile_expression("select(x-x, 1/0, x^3)")({"x": x}).sum(), x)
    torch.testing.assert_close(g, 3 * x.detach() ** 2)

    # The descreening term I of OBC2 and GBn2, on both sides of r + sr2 = or1 and at r = sr2.
    r = [0.05, 0.049, 0.051, 0.1, 0.1, 0.4]
    other = {
        "sr2": torch.full((6,), 0.1, dtype=torch.float64),
        "or1": torch.tensor([0.15, 0.15, 0.15, 0.2, 0.1, 0.1], dtype=torch.float64),
        "or2": torch.full((6,), 0.12, dtype=torch.float64),
        "radindex1": torch.arange(6, dtype=torch.float64),
        "radindex2": torch.arange(6, dtype=torch.float64).flip(0),
    }
    smooth_tables = {
        "getm0": lambda i, j: 0.02 * (i + 1) * (j + 2),
        "getd0": lambda i, j: 0.3 + 0.01 * i + 0.02 * j,
    }
    for text, functions in ((OBC2_I, {}), (GBN2_I, smooth_tables)):
        pos = torch.tensor(r, dtype=torch.float64, requires_grad=True)
        y = compile_expression(text, functions)({"r": pos, **other})
        (g,) = torch.autograd.grad(y.sum(), pos, create_graph=True)
        (h,) = torch.autograd.grad(g.sum(), pos)
        assert torch.isfinite(y).all() and torch.isfinite(g).all() and torch.isfinite(h).all(), text


def test_gradients_flow_through_smooth_terms_and_stop_at_steps_and_tables() -> None:
    """A smooth expression passes ``gradcheck`` to second order; ``step``, ``delta``, ``floor``, ``ceil`` and a table lookup have a zero derivative."""
    f = compile_expression(
        "x^3*exp(-y)/(1+x^2) + atan2(x, y) + erf(x*y) - sqrt(y)*sinh(x)^2 + 2^x - cot(y)"
    )
    x = torch.tensor([0.3, 0.9, -0.5], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.1, 0.7, 1.9], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: f({"x": a, "y": b}), (x, y))
    assert torch.autograd.gradgradcheck(lambda a, b: f({"x": a, "y": b}), (x, y))

    x = torch.tensor([-1.0, 0.0, 0.5, 2.0], dtype=torch.float64, requires_grad=True)
    value = compile_expression("step(x)*x + 5*delta(x) + floor(x) + ceil(x)")({"x": x})
    (g,) = torch.autograd.grad(value.sum(), x)
    assert g.tolist() == [0.0, 1.0, 1.0, 1.0]

    lookup = table_function(
        {"kind": "Discrete1DFunction", "sizes": [3], "values": [10.0, 20.0, 30.0]}
    )
    f = compile_expression("tab(i)*r^2 + tab(i+1)", {"tab": lookup})
    i = torch.tensor([0.0, 1.0], dtype=torch.float64)
    r = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    value = f({"i": i, "r": r})
    assert value.tolist() == [10.0 * 4 + 20.0, 20.0 * 9 + 30.0]
    (gr,) = torch.autograd.grad(value.sum(), r, create_graph=True)
    assert gr.tolist() == [40.0, 120.0]
    (hr,) = torch.autograd.grad(gr.sum(), r)
    assert hr.tolist() == [20.0, 40.0]


def test_compile_errors_name_the_function_or_variable() -> None:
    """An unknown function or a wrong argument count fails at compile time, a missing variable at call time."""
    with pytest.raises(ExpressionError, match="unknown function 'foo'"):
        compile_expression("foo(x)")
    with pytest.raises(ExpressionError, match="sqrt takes 1 argument"):
        compile_expression("sqrt(x, y)")
    with pytest.raises(ExpressionError, match="select takes 3"):
        compile_expression("select(x, y)")
    with pytest.raises(ExpressionError, match="no value for variable 'y'"):
        compile_expression("x+y")({"x": torch.tensor(1.0)})
    x = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
    got = compile_expression("select(x, 1/x, 0)")({"x": x, "unused": torch.zeros(5)})
    assert got.tolist() == [0.0, 0.5, 0.25]
    with pytest.raises(ExpressionError, match="no value for variable 'y'"):
        compile_expression("select(x, 1/y, 0)")({"x": x})
