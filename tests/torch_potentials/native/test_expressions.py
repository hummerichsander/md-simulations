"""Lepton parser and torch compiler: every operator, built-in and definition against OpenMM's own evaluation."""

import contextlib

import numpy as np
import pytest
import torch

from md_simulations.torch_potentials.native.expressions import (
    ExpressionError,
    compile_expression,
    free_names,
    parse,
)
from md_simulations.torch_potentials.native.expressions.tables import (
    table_function,
    table_meta,
)
from md_simulations.torch_potentials.native.spec import UnsupportedForceError

RTOL = 1e-12
ATOL = 1e-14
BUILTIN_NAMES = (
    "sqrt exp log sin cos sec csc tan cot asin acos atan atan2 sinh cosh tanh erf erfc "
    "step delta square cube recip min max abs floor ceil select"
).split()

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


FUNCTIONS = {
    "getm0": _lookup("getm0"),
    "getd0": _lookup("getd0"),
    "acoef": _lookup("acoef"),
    "bcoef": _lookup("bcoef"),
}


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
    "x-y+x",
    "x*y/y",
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
    "-x^3",
    "x^3",
    "x^2",
    "x^4",
    "x^0",
    "y^0.5",
    "y^-0.5",
    "1e2+.5+5.",
    "1e-3*x",
    "2 ^ 3 * 2",
    "x   +   y",
]


@pytest.mark.parametrize("text", OPERATORS)
def test_operators(text: str) -> None:
    """Each operator, the right associativity of ``^`` and the binding of a prefix minus match OpenMM."""
    assert_matches_openmm(text, _draw(XY))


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


@pytest.mark.parametrize("name", sorted(UNARY_DOMAINS))
def test_unary_functions(name: str) -> None:
    """Every one-argument built-in equals OpenMM's over its domain."""
    assert_matches_openmm(f"{name}(x)", _draw({"x": UNARY_DOMAINS[name]}))
    assert_matches_openmm(
        f"2*{name}(x/2)+y", _draw({"x": UNARY_DOMAINS[name], "y": (0.0, 1.0)}, seed=1)
    )


@pytest.mark.parametrize("name", ["atan2", "min", "max"])
def test_binary_functions(name: str) -> None:
    """``atan2``, ``min`` and ``max`` equal OpenMM's, including a tie."""
    assert_matches_openmm(f"{name}(x, y)", _draw(XY))
    assert_matches_openmm(f"{name}(x, y)", {"x": [1.5, -1.0, 0.0], "y": [1.5, -1.0, 0.0]})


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


def test_select() -> None:
    """``select(c, a, b)`` is ``a`` for every non-zero ``c`` (tiny and negative included), ``b`` for 0."""
    c = [0.0, 1e-300, -1.0, 1.0, 5.0, -1e-300, 0.0, 2.0]
    points = {"c": c, "x": list(range(1, 9)), "y": [10.0 * i for i in range(1, 9)]}
    assert_matches_openmm("select(c, x, y)", points)
    assert_matches_openmm("select(c, x, y)*2+select(step(x-4), y, c)", points)
    assert_matches_openmm("select(1, x, y)+select(0, x, y)", points)


def test_select_vector_condition_is_sync_free() -> None:
    """A vector ``select`` (the OBC2 ``I`` expression, ``select(x, 1/x, 0)``) reads no tensor value on the host."""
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


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_select_runs_under_cuda_sync_debug_mode() -> None:
    """On the GPU a vector ``select`` raises no synchronising-operation error."""
    x = torch.tensor([0.0, 0.5, 0.0, 2.0, -1.0], device="cuda", requires_grad=True)
    f = compile_expression("select(x, 1/x, 0)")
    torch.cuda.set_sync_debug_mode("error")
    try:
        y = f({"x": x})
        (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.isfinite(g).all()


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


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_constants_are_filled_in_not_copied(dtype: torch.dtype) -> None:
    """Numeric literals of a compiled expression, and a float table argument, never go through ``torch.tensor``."""
    x = torch.tensor([0.5, 1.5, -2.0, 3.0], dtype=dtype, requires_grad=True)
    texts = ["select(x, 1/x, 0)", "2*x + 1", "x^2 + 3^x", "max(x, 0.25) - min(x, 1)", "atan2(x, 2)"]
    functions = {
        "tab": table_function(
            {"kind": "Discrete1DFunction", "sizes": [3], "values": [10.0, 20.0, 30.0]}
        )
    }
    compiled = [compile_expression(t, functions) for t in (*texts, "tab(1)*x + tab(x)")]
    expected = [f({"x": x}) for f in compiled]  # a first call, outside the patch
    with no_host_constants():
        got = [f({"x": x}) for f in compiled]
        grads = torch.autograd.grad(sum(g.sum() for g in got), x, create_graph=True)
        lookup = functions["tab"](1.0)
    for g, e in zip(got, expected, strict=True):
        # A constant takes the variable's dtype; it does not promote the result.
        assert g.dtype == dtype
        torch.testing.assert_close(g, e)
    assert torch.isfinite(grads[0]).all()
    assert lookup.item() == 20.0


def test_step_and_delta_at_the_boundary() -> None:
    """``step(0)`` is 1, ``step`` of the smallest negative double 0, and ``delta`` is 1 only at exactly 0.

    OpenMM's Reference platform answers 0 for both at ``-0.0`` (measured); the compiler follows IEEE, where
    ``-0.0 == 0``, and is not compared there."""
    x = [0.0, 1e-300, -1e-300, 1e-16, -1e-16, 1.0, -1.0, float(np.finfo(float).tiny), -5e-324]
    assert_matches_openmm("step(x)", {"x": x})
    assert_matches_openmm("delta(x)", {"x": x})
    assert_matches_openmm("step(x)+3*delta(x)+step(x-1)", {"x": x})
    got = compile_expression("step(x)")({"x": torch.tensor([0.0, -0.0, -1e-300])})
    assert got.tolist() == [1.0, 1.0, 0.0]
    got = compile_expression("delta(x)")({"x": torch.tensor([0.0, -0.0, 1e-300])})
    assert got.tolist() == [1.0, 1.0, 0.0]


@pytest.mark.parametrize(
    "text",
    [
        "a;a=1+b;b=2",
        "a*b+x;b=a+1;a=x^2",
        "a+b+c;a=x*b;b=y/c;c=2+x^2",
        "x*(a+a);a=y+1",
        "5;",
        "x+1 ; ",
        "a/b; a = x+1 ;  b = y*y+1;",
        "step(a)*b;a=x-1;b=y",
    ],
)
def test_definitions(text: str) -> None:
    """``;`` definitions (each may use those written after it) are substituted; a trailing ``;`` is allowed."""
    assert_matches_openmm(text, _draw(XY))


def test_definition_order_is_free() -> None:
    """A definition may use one written before it, which Lepton itself rejects, and the value is the same."""
    f = compile_expression("a*b;a=3;b=a+1")
    assert f({}).item() == 12.0
    assert compile_expression("a*b;b=a+1;a=3")({}).item() == 12.0


def test_definition_cycles() -> None:
    """A definition that depends on itself, directly or through another, is an error naming the cycle."""
    with pytest.raises(ExpressionError, match="recursive definition a -> a"):
        parse("a+1;a=a*2")
    with pytest.raises(ExpressionError, match=r"a -> b -> a|b -> a -> b"):
        parse("a;a=b+1;b=a+1")
    with pytest.raises(ExpressionError, match="recursive"):
        parse("1;a=b;b=c;c=a")


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("  ;a=1", "empty"),
        ("+x", "unexpected"),
        ("1 +", "more input"),
        ("(1+2", "expected"),
        ("2^3!", "unexpected text"),
        ("1 2", "unexpected"),
        ("x;a=", "bad definition"),
        ("x;a=1;a=2", "defined twice"),
        ("x;1=2", "bad definition"),
        ("f(1,)", "unexpected"),
        ("f()", "unexpected"),
    ],
)
def test_parse_errors(text: str, message: str) -> None:
    """Malformed input raises ``ExpressionError`` rather than guessing."""
    with pytest.raises(ExpressionError, match=message):
        parse(text)


def test_compile_errors() -> None:
    """An unknown function or a wrong argument count fails at compile time, a missing variable at call time."""
    with pytest.raises(ExpressionError, match="unknown function 'foo'"):
        compile_expression("foo(x)")
    with pytest.raises(ExpressionError, match="sqrt takes 1 argument"):
        compile_expression("sqrt(x, y)")
    with pytest.raises(ExpressionError, match="select takes 3"):
        compile_expression("select(x, y)")
    assert (
        compile_expression("foo(x)", {"foo": lambda a: 2 * a})({"x": torch.tensor(3.0)}).item()
        == 6.0
    )
    with pytest.raises(ExpressionError, match="no value for variable 'y'"):
        compile_expression("x+y")({"x": torch.tensor(1.0)})


def test_names_and_functions() -> None:
    """``variables`` lists the free names (definitions and functions excluded); a supplied function wins over a built-in."""
    f = compile_expression("a*getm0(i, j)+x;a=y^2", FUNCTIONS)
    assert f.variables == ("i", "j", "x", "y")
    assert free_names(parse("f(a)+b;b=c")) == {"a", "c"}
    assert (
        compile_expression("abs(x)", {"abs": lambda a: a + 100})({"x": torch.tensor(1.0)}).item()
        == 101.0
    )


def test_constants_only_and_dtypes() -> None:
    """A constant expression gives a 0-d tensor; the variables' dtype and shape carry through."""
    assert compile_expression("2^3^2")({}).item() == 512.0
    assert compile_expression("1/4")({}).dtype == torch.float64
    x = torch.linspace(1, 2, 5, dtype=torch.float32)
    out = compile_expression("sqrt(x)+2*x^2-1/x")({"x": x})
    assert out.dtype == torch.float32 and out.shape == (5,)
    grid = compile_expression("a*b")({"a": torch.ones(3, 1), "b": torch.ones(1, 4)})
    assert grid.shape == (3, 4)
    assert compile_expression("x+3")({"x": 2.0}).item() == 5.0


def test_shared_subtrees_evaluate_once() -> None:
    """A definition used many times is one node, so a function it calls runs once per evaluation."""
    calls = []

    def counting(a: torch.Tensor) -> torch.Tensor:
        calls.append(1)
        return a

    f = compile_expression("g+g*g+g^2;g=probe(x)", {"probe": counting})
    f({"x": torch.tensor(2.0)})
    assert len(calls) == 1


def test_obc2_strings() -> None:
    """The OBC2 computed values ``I`` and ``B`` and its three energy terms equal OpenMM's, inside and outside the descreening cutoff."""
    r = (0.05, 1.2)
    assert_matches_openmm(OBC2_I, _draw({"r": r, "sr2": (0.05, 0.18), "or1": (0.08, 0.2)}, 40))
    assert_matches_openmm(OBC2_B, _draw({"I": (0.5, 6.0), "or": (0.08, 0.2)}, 20))
    assert_matches_openmm(GB_SELF, _draw({"B": (0.1, 0.9), "charge": (-1.0, 1.0)}))
    assert_matches_openmm(GB_SURFACE, _draw({"B": (0.1, 0.9), "or": (0.08, 0.2)}))
    assert_matches_openmm(
        GB_PAIR,
        _draw(
            {
                "r": (0.1, 1.5),
                "B1": (0.1, 0.9),
                "B2": (0.1, 0.9),
                "charge1": (-1, 1),
                "charge2": (-1, 1),
            }
        ),
    )


def test_gbn2_strings() -> None:
    """The GBn2 computed values (two discrete tables, the neck term) and pair term equal OpenMM's."""
    indices = {
        "radindex1": [float(i % TABLE_SIZE) for i in range(30)],
        "radindex2": [float((i // 3) % TABLE_SIZE) for i in range(30)],
    }
    points = _draw(
        {"r": (0.05, 1.0), "sr2": (0.05, 0.18), "or1": (0.08, 0.2), "or2": (0.08, 0.2)}, 30
    )
    assert_matches_openmm(GBN2_I, {**points, **indices})
    assert_matches_openmm(
        GBN2_B,
        _draw(
            {
                "I": (0.5, 6.0),
                "or": (0.08, 0.2),
                "alpha": (0.7, 1.1),
                "beta": (0.0, 0.5),
                "gamma": (1.0, 2.5),
            },
            20,
        ),
    )
    assert_matches_openmm(
        GBN2_PAIR,
        _draw(
            {
                "r": (0.1, 1.5),
                "B1": (0.1, 0.9),
                "B2": (0.1, 0.9),
                "charge1": (-1, 1),
                "charge2": (-1, 1),
            }
        ),
    )


def test_charmm_strings() -> None:
    """The CHARMM36 custom bond, torsion and nonbonded expressions (``Discrete2DFunction`` tables) equal OpenMM's."""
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


def test_select_gradient_finite() -> None:
    """The branch ``select`` does not choose never feeds a NaN or infinite gradient back, at any order."""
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
        torch.testing.assert_close(
            g, torch.tensor(expected), msg=lambda m, text=text: f"{text}\n{m}"
        )


@pytest.mark.parametrize("shape", [(), (1,)], ids=["0-d", "one element"])
def test_select_gradient_finite_for_a_single_entry(shape: tuple[int, ...]) -> None:
    """A one-entry ``select`` (a single pair or term) guards its unchosen branch too: zero, finite gradients."""
    for text, point in (("select(x, 1/x, 0)", 0.0), ("select(step(x-2), 1/(x-1), 0)", 1.0)):
        x = torch.full(shape, point, dtype=torch.float64, requires_grad=True)
        y = compile_expression(text)({"x": x})
        (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        (h,) = torch.autograd.grad(g.sum(), x)
        assert y.item() == 0.0 and g.item() == 0.0 and h.item() == 0.0, text


def test_select_gradient_finite_nested_and_in_definitions() -> None:
    """A ``select`` nested in a branch, inside a definition or with a condition read through one
    keeps finite first and second derivatives where an unchosen branch is singular."""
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


def test_select_gradient_all_or_none_selected() -> None:
    """A condition true everywhere or nowhere takes that branch's value and gradient (the other, ``1/0``, is discarded)."""
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    (g,) = torch.autograd.grad(compile_expression("select(x, x^2, 1/0)")({"x": x}).sum(), x)
    torch.testing.assert_close(g, 2 * x.detach())
    (g,) = torch.autograd.grad(compile_expression("select(x-x, 1/0, x^3)")({"x": x}).sum(), x)
    torch.testing.assert_close(g, 3 * x.detach() ** 2)


def test_obc2_descreening_gradient_finite() -> None:
    """The OBC2 ``I`` gradient is finite on both sides of its ``step`` and where ``r`` equals ``sr2``."""
    f = compile_expression(OBC2_I)
    r = torch.tensor([0.02, 0.1, 0.1, 0.3, 0.8], dtype=torch.float64, requires_grad=True)
    other = {
        "sr2": torch.tensor([0.1, 0.1, 0.05, 0.1, 0.1]),
        "or1": torch.tensor([0.15, 0.12, 0.2, 0.1, 0.1]),
    }
    y = f({"r": r, **other})
    (g,) = torch.autograd.grad(y.sum(), r, create_graph=True)
    (h,) = torch.autograd.grad(g.sum(), r)
    assert torch.isfinite(y).all() and torch.isfinite(g).all() and torch.isfinite(h).all()


def test_select_gradient_finite_for_the_gb_descreening_expression() -> None:
    """``I`` of OBC2 and GBn2 has finite first and second derivatives on both sides of ``r + sr2 = or1`` and at ``r = sr2``."""
    # (r + sr2 = or1 at r = 0.05: on it, just below and just above; r = sr2 = 0.1 twice, and one far point.)
    r = [0.05, 0.049, 0.051, 0.1, 0.1, 0.4]
    other = {
        "sr2": torch.full((6,), 0.1, dtype=torch.float64),
        "or1": torch.tensor([0.15, 0.15, 0.15, 0.2, 0.1, 0.1], dtype=torch.float64),
        "or2": torch.full((6,), 0.12, dtype=torch.float64),
        "radindex1": torch.arange(6, dtype=torch.float64),
        "radindex2": torch.arange(6, dtype=torch.float64).flip(0),
    }
    # Smooth stand-ins for GBn2's two ``Discrete2DFunction`` tables.
    tables = {
        "getm0": lambda i, j: 0.02 * (i + 1) * (j + 2),
        "getd0": lambda i, j: 0.3 + 0.01 * i + 0.02 * j,
    }
    for text, functions in ((OBC2_I, {}), (GBN2_I, tables)):
        x = torch.tensor(r, dtype=torch.float64, requires_grad=True)
        y = compile_expression(text, functions)({"r": x, **other})
        (g,) = torch.autograd.grad(y.sum(), x, create_graph=True)
        (h,) = torch.autograd.grad(g.sum(), x)
        assert torch.isfinite(y).all() and torch.isfinite(g).all() and torch.isfinite(h).all(), text


def test_gradients_match_finite_differences() -> None:
    """First and second derivatives of a smooth expression pass torch's ``gradcheck`` and ``gradgradcheck``."""
    f = compile_expression(
        "x^3*exp(-y)/(1+x^2) + atan2(x, y) + erf(x*y) - sqrt(y)*sinh(x)^2 + 2^x - cot(y)"
    )
    x = torch.tensor([0.3, 0.9, -0.5], dtype=torch.float64, requires_grad=True)
    y = torch.tensor([1.1, 0.7, 1.9], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda a, b: f({"x": a, "y": b}), (x, y))
    assert torch.autograd.gradgradcheck(lambda a, b: f({"x": a, "y": b}), (x, y))


def test_step_and_delta_have_zero_gradient() -> None:
    """``step``, ``delta``, ``floor`` and ``ceil`` pass no gradient, as in OpenMM's force."""
    x = torch.tensor([-1.0, 0.0, 0.5, 2.0], dtype=torch.float64, requires_grad=True)
    y = compile_expression("step(x)*x + 5*delta(x) + floor(x) + ceil(x)")({"x": x})
    (g,) = torch.autograd.grad(y.sum(), x)
    assert g.tolist() == [0.0, 1.0, 1.0, 1.0]


def test_select_ignores_unread_variables() -> None:
    """Variables a ``select`` branch does not read may have any shape (a kernel passes a superset)."""
    x = torch.tensor([0.0, 2.0, 4.0], dtype=torch.float64)
    got = compile_expression("select(x, 1/x, 0)")({"x": x, "unused": torch.zeros(5)})
    assert got.tolist() == [0.0, 0.5, 0.25]
    with pytest.raises(ExpressionError, match="no value for variable 'y'"):
        compile_expression("select(x, 1/y, 0)")({"x": x})


# --- Discrete1D/2D/3DFunction against OpenMM --------------------------------------------------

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


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_discrete_tables_match_openmm(dim: int) -> None:
    """Lookups equal OpenMM's at integer, near-integer and half indices, in every argument position."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    function, _ = _discrete_function(openmm, dim)
    sizes = DISCRETE_SIZES[dim]
    # Every in-range rounded index per axis, so each point of the table is read at least once.
    valid = [
        [v for v in DISCRETE_INDEX_POINTS if 0 <= int(np.sign(v) * np.floor(abs(v) + 0.5)) < size]
        for size in sizes
    ]
    rng = np.random.default_rng(10 + dim)
    points = [tuple(float(rng.choice(axis)) for axis in valid) for _ in range(120)]
    for corner in np.ndindex(*sizes):
        points.append(tuple(float(c) for c in corner))
    lookup = table_function(function)  # read before OpenMM's force takes ownership
    expected = _openmm_table(function, dim, points)
    args = [torch.tensor([p[axis] for p in points]) for axis in range(dim)]
    got = lookup(*args)
    torch.testing.assert_close(got, torch.tensor(expected), rtol=0, atol=0)


@pytest.mark.parametrize("dim", [1, 2, 3])
def test_discrete_table_index_order(dim: int) -> None:
    """The flat position of index ``(x, y, z)`` is ``x + xsize*(y + ysize*z)``, first index fastest."""
    sizes = DISCRETE_SIZES[dim]
    values = [float(i) for i in range(int(np.prod(sizes)))]
    kind = f"Discrete{dim}DFunction"
    lookup = table_function({"kind": kind, "sizes": list(sizes), "values": values})
    for corner in np.ndindex(*sizes):
        flat = corner[0] + sum(c * int(np.prod(sizes[:a])) for a, c in enumerate(corner) if a)
        assert lookup(*[float(c) for c in corner]).item() == float(flat)


def test_discrete_table_in_expression_and_gradient() -> None:
    """A table inside an expression: the lookup has a zero derivative, the rest of the expression keeps its own."""
    lookup = table_function(
        {"kind": "Discrete1DFunction", "sizes": [3], "values": [10.0, 20.0, 30.0]}
    )
    f = compile_expression("tab(i)*r^2 + tab(i+1)", {"tab": lookup})
    i = torch.tensor([0.0, 1.0], dtype=torch.float64, requires_grad=True)
    r = torch.tensor([2.0, 3.0], dtype=torch.float64, requires_grad=True)
    y = f({"i": i, "r": r})
    assert y.tolist() == [10.0 * 4 + 20.0, 20.0 * 9 + 30.0]
    (gr,) = torch.autograd.grad(y.sum(), r, create_graph=True)
    assert gr.tolist() == [40.0, 120.0]
    (hr,) = torch.autograd.grad(gr.sum(), r)
    assert hr.tolist() == [20.0, 40.0]


def test_discrete_table_dtype_and_scalars() -> None:
    """Float arguments are accepted, and the result takes the dtype of tensor arguments."""
    lookup = table_function(
        {"kind": "Discrete2DFunction", "sizes": [2, 2], "values": [1.0, 2.0, 3.0, 4.0]}
    )
    assert lookup(1.0, 1.0).item() == 4.0
    assert lookup(torch.tensor([0.0, 1.0], dtype=torch.float32), 1.0).dtype == torch.float32


def test_discrete_table_float_beside_an_integer_tensor_is_rounded_not_truncated() -> None:
    """A float argument next to an integer tensor is rounded (1.5 -> 2), not cast to the integer dtype first."""
    lookup = table_function(
        {
            "kind": "Discrete2DFunction",
            "sizes": [2, 3],
            "values": [0.0, 1.0, 10.0, 11.0, 20.0, 21.0],
        }
    )
    assert lookup(torch.tensor([0]), 1.5).item() == 20


@pytest.mark.parametrize("dim", [1, 2])
def test_discrete_table_clamps_like_openmm(dim: int) -> None:
    """An index outside the table reads the nearest end, as OpenMM's Reference platform does.

    ``1e30`` is not among the points: OpenMM converts the index to a C++ ``int``, which is undefined
    behaviour there (arm64 saturates to the top end, x86_64 gives the bottom end), while the native lookup
    clamps to the top end everywhere."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    function, _ = _discrete_function(openmm, dim)
    lookup = table_function(function)
    out_of_range = [-1e9, -2.0, -0.5000001, 2.4, 2.5, 7.0]
    points = [(v,) * dim for v in out_of_range] + [(-3.0,) + (1.0,) * (dim - 1)]
    expected = _openmm_table(function, dim, points)
    args = [torch.tensor([p[axis] for p in points]) for axis in range(dim)]
    torch.testing.assert_close(lookup(*args), torch.tensor(expected), rtol=0, atol=0)


def test_discrete_table_argument_count() -> None:
    """A wrong argument count raises ``ExpressionError`` at call time."""
    lookup = table_function({"kind": "Discrete2DFunction", "sizes": [2, 2], "values": [0.0] * 4})
    with pytest.raises(ExpressionError, match="2 argument"):
        lookup(1.0)


def test_continuous_tables_raise_unsupported() -> None:
    """``Continuous1D/2D/3DFunction`` raise ``UnsupportedForceError`` naming the class."""
    openmm = pytest.importorskip("openmm", reason="requires the 'simulate' extra")
    functions = (
        openmm.Continuous1DFunction([0.0, 1.0, 2.0], 0.0, 1.0),
        openmm.Continuous2DFunction(2, 2, [0.0] * 4, 0.0, 1.0, 0.0, 1.0),
        openmm.Continuous3DFunction(2, 2, 2, [0.0] * 8, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0),
    )
    for function in functions:
        for convert in (table_meta, table_function):
            with pytest.raises(UnsupportedForceError, match=type(function).__name__):
                convert(function)
