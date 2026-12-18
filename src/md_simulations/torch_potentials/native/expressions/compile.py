"""Compile a Lepton expression into a torch function of named tensors.

``compile_expression(text, functions)`` returns ``f(variables) -> Tensor`` where ``variables``
maps each free name to a tensor (or float); all of them broadcast against each other and the
result has the broadcast shape. Everything is differentiable to any order, and the semantics
match OpenMM's Lepton: ``step(x)`` is 1 for ``x >= 0``, ``delta(x)`` is 1 only at exactly 0 and
``select(c, a, b)`` is ``a`` when ``c != 0`` (the gradients of ``step`` and ``delta`` are zero).
``select`` never reads its condition on the host: both branches are evaluated, each with the entries it
does not choose at 1.0, and ``torch.where`` picks, so the compiled function has no sync and no graph break."""

from collections.abc import Callable, Mapping, Sequence
from typing import Any

import torch
from torch import Tensor

from md_simulations.torch_potentials.native.expressions.parser import (
    BinOp,
    Call,
    ExpressionError,
    Neg,
    Node,
    Num,
    Var,
    free_names,
    parse,
)
from md_simulations.torch_potentials.native.geometry import angle, dihedral_points, norm

Value = Tensor | float
Variables = Mapping[str, Value]
Expression = Callable[[Variables], Tensor]


def _tensor(x: Value, like: Tensor | None) -> Tensor:
    """``x`` as a tensor of ``like``'s dtype and device (float64 on the CPU without ``like``).

    A number is filled in on ``like``'s device (``new_full``), never copied from the host, so a constant of
    an expression costs no host-to-device transfer (a synchronising one on CUDA) per call."""
    if isinstance(x, Tensor):
        return x
    if like is None:
        return torch.tensor(x, dtype=torch.float64)
    return like.new_full((), x)


def _unary(fn: Callable[[Tensor], Tensor]) -> Callable[..., Tensor]:
    """Lift a one-tensor torch function to accept a float argument."""
    return lambda x, like: fn(_tensor(x, like))


def _binary(fn: Callable[[Tensor, Tensor], Tensor]) -> Callable[..., Tensor]:
    """Lift a two-tensor torch function to accept float arguments."""
    return lambda x, y, like: fn(_tensor(x, like), _tensor(y, like))


def _step(x: Tensor) -> Tensor:
    """1 where ``x >= 0`` else 0, with a zero gradient."""
    return (x >= 0).to(x.dtype)


def _delta(x: Tensor) -> Tensor:
    """1 where ``x == 0`` else 0, with a zero gradient."""
    return (x == 0).to(x.dtype)


def _sec(x: Tensor) -> Tensor:
    """Secant."""
    return 1.0 / torch.cos(x)


def _csc(x: Tensor) -> Tensor:
    """Cosecant."""
    return 1.0 / torch.sin(x)


def _cot(x: Tensor) -> Tensor:
    """Cotangent."""
    return 1.0 / torch.tan(x)


def _min(x: Tensor, y: Tensor) -> Tensor:
    """Elementwise minimum; the gradient goes to the smaller argument (to ``x`` on a tie)."""
    return torch.where(x <= y, x, y)


def _max(x: Tensor, y: Tensor) -> Tensor:
    """Elementwise maximum; the gradient goes to the larger argument (to ``x`` on a tie)."""
    return torch.where(x >= y, x, y)


_UNARY: dict[str, Callable[[Tensor], Tensor]] = {
    "sqrt": torch.sqrt,
    "exp": torch.exp,
    "log": torch.log,
    "sin": torch.sin,
    "cos": torch.cos,
    "sec": _sec,
    "csc": _csc,
    "tan": torch.tan,
    "cot": _cot,
    "asin": torch.asin,
    "acos": torch.acos,
    "atan": torch.atan,
    "sinh": torch.sinh,
    "cosh": torch.cosh,
    "tanh": torch.tanh,
    "erf": torch.erf,
    "erfc": torch.erfc,
    "step": _step,
    "delta": _delta,
    "square": torch.square,
    "cube": lambda x: x * x * x,
    "recip": torch.reciprocal,
    "abs": torch.abs,
    "floor": torch.floor,
    "ceil": torch.ceil,
}
_BINARY: dict[str, Callable[[Tensor, Tensor], Tensor]] = {
    "atan2": torch.atan2,
    "min": _min,
    "max": _max,
}


def _points(coordinates: tuple[Tensor, ...]) -> list[Tensor]:
    """Group ``x1, y1, z1, x2, ...`` (broadcast against each other) into points, rows of ``(..., 3)``."""
    parts = torch.broadcast_tensors(*coordinates)
    return [torch.stack(parts[i : i + 3], dim=-1) for i in range(0, len(parts), 3)]


def _point_distance(*coordinates: Tensor) -> Tensor:
    """``pointdistance(x1, y1, z1, x2, y2, z2)``: the distance of two points."""
    a, b = _points(coordinates)
    return norm(a - b)


def _point_angle(*coordinates: Tensor) -> Tensor:
    """``pointangle(x1, ..., z3)``: the angle in ``[0, π]`` at the second of three points."""
    a, b, c = _points(coordinates)
    return angle(a - b, c - b)


def _point_dihedral(*coordinates: Tensor) -> Tensor:
    """``pointdihedral(x1, ..., z4)``: the signed dihedral in ``(-π, π]`` of four points (as the torsion kernels)."""
    return dihedral_points(*_points(coordinates))


# name -> (number of arguments, function): the geometry functions of a ``CustomCompoundBondForce``
_GEOMETRY: dict[str, tuple[int, Callable[..., Tensor]]] = {
    "pointdistance": (6, _point_distance),
    "pointangle": (9, _point_angle),
    "pointdihedral": (12, _point_dihedral),
}
# ``distance(p1, p2)`` etc. name particles; they lower to the point function of their coordinates
_PARTICLE_FORMS: dict[str, tuple[str, int]] = {
    "distance": ("pointdistance", 2),
    "angle": ("pointangle", 3),
    "dihedral": ("pointdihedral", 4),
}
BUILTINS: frozenset[str] = frozenset((*_UNARY, *_BINARY, *_GEOMETRY, "select"))


def _lower_particles(node: Node, names: Mapping[str, str], memo: dict[int, Node]) -> Node:
    """Rewrite ``distance/angle/dihedral(name, ...)`` into the point function of ``x<tag>, y<tag>, z<tag>, ...``.

    ``names`` maps each allowed particle name to its coordinate tag. Shared subtrees stay shared
    (one result per node)."""
    key = id(node)
    if key in memo:
        return memo[key]
    if isinstance(node, Neg):
        result: Node = Neg(_lower_particles(node.operand, names, memo))
    elif isinstance(node, BinOp):
        result = BinOp(
            node.op,
            _lower_particles(node.left, names, memo),
            _lower_particles(node.right, names, memo),
        )
    elif isinstance(node, Call) and node.name in _PARTICLE_FORMS:
        point_function, count = _PARTICLE_FORMS[node.name]
        given = [a.name if isinstance(a, Var) else None for a in node.args]
        if len(given) != count or any(name not in names for name in given):
            raise ExpressionError(
                f"{node.name} takes {count} particle names among {', '.join(names)}, got {given}"
            )
        result = Call(
            point_function,
            tuple(Var(f"{axis}{names[name]}") for name in given for axis in "xyz"),
        )
    elif isinstance(node, Call):
        result = Call(node.name, tuple(_lower_particles(a, names, memo) for a in node.args))
    else:
        result = node
    memo[key] = result
    return result


def _particle_tags(particles: int | Sequence[str]) -> dict[str, str]:
    """The particle names an expression may use, each with its coordinate tag.

    An ``int`` ``k`` means ``p1..pk`` with tags ``1..k`` (coordinates ``x1``); a sequence names the
    particles and tags each by its own name (``d1`` reads ``xd1, yd1, zd1``)."""
    if isinstance(particles, int):
        return {f"p{i}": str(i) for i in range(1, particles + 1)}
    return {name: name for name in particles}


class _Context:
    """One evaluation: the variables, the functions and the per-node result cache."""

    def __init__(
        self, env: Variables, functions: Mapping[str, Callable[..., Tensor]], like: Tensor | None
    ):
        self.env = env
        self.functions = functions
        self.like = like
        self.cache: dict[int, Value] = {}

    def derived(self, env: Variables) -> "_Context":
        """A context over ``env`` with an empty cache (cached values depend on the variables)."""
        return _Context(env, self.functions, self.like)


def _evaluate(node: Node, ctx: _Context) -> Value:
    """Evaluate ``node`` in ``ctx``, once per shared subtree."""
    key = id(node)
    if key in ctx.cache:
        return ctx.cache[key]
    value = _dispatch(node, ctx)
    ctx.cache[key] = value
    return value


def _dispatch(node: Node, ctx: _Context) -> Value:
    """Evaluate one node, its operands first."""
    if isinstance(node, Num):
        return node.value
    if isinstance(node, Var):
        try:
            return ctx.env[node.name]
        except KeyError:
            raise ExpressionError(f"no value for variable {node.name!r}") from None
    if isinstance(node, Neg):
        return -_evaluate(node.operand, ctx)
    if isinstance(node, BinOp):
        left = _evaluate(node.left, ctx)
        right = _evaluate(node.right, ctx)
        if node.op == "+":
            return left + right
        if node.op == "-":
            return left - right
        if node.op == "*":
            return left * right
        if node.op == "/":
            if not isinstance(left, Tensor) and not isinstance(right, Tensor):
                right = _tensor(right, ctx.like)
            return left / right
        if not isinstance(left, Tensor):
            left = _tensor(left, ctx.like)
        return torch.pow(left, right)
    assert isinstance(node, Call)
    if node.name == "select":
        return _select(node, ctx)
    args = [_evaluate(arg, ctx) for arg in node.args]
    if node.name in ctx.functions:
        return ctx.functions[node.name](*[_tensor(a, ctx.like) for a in args])
    if node.name in _GEOMETRY:
        return _GEOMETRY[node.name][1](*[_tensor(a, ctx.like) for a in args])
    if node.name in _UNARY:
        return _UNARY[node.name](_tensor(args[0], ctx.like))
    return _BINARY[node.name](_tensor(args[0], ctx.like), _tensor(args[1], ctx.like))


def _guarded(node: Node, mask: Tensor, ctx: _Context) -> Tensor:
    """Evaluate a ``select`` branch with the deselected entries moved to the fallback value 1.0.

    Every tensor variable the branch reads (one element included, so a single pair or term is
    guarded too) is replaced, where ``mask`` is false, by 1.0, so no value of ``mask`` is read on
    the host. The input-side ``where`` passes a zero cotangent to a replaced entry at every order,
    so the fallback need not be a regular point of the branch (``1/(x-1)`` at 1.0): the gradient
    stays finite, and only the discarded forward value may be non-finite. There the backward
    multiplies a zero by an infinite derivative before the ``where`` drops it, which
    ``torch.autograd.detect_anomaly`` reports as an error. Variables the branch does not read are
    left alone, so a mapping may carry extra entries of any shape."""
    env: dict[str, Value] = dict(ctx.env)
    for name in free_names(node):
        value = ctx.env.get(name)
        if isinstance(value, Tensor):
            shape = torch.broadcast_shapes(value.shape, mask.shape)
            env[name] = torch.where(mask.expand(shape), value.expand(shape), value.new_ones(()))
    return _tensor(_evaluate(node, ctx.derived(env)), ctx.like)


def _select(node: Call, ctx: _Context) -> Value:
    """``select(c, a, b)``: ``a`` where ``c != 0``, else ``b``; no host sync, only the chosen entries differentiate.

    Both branches are always evaluated on their own entries (the others at the fallback of
    ``_guarded``) and joined by ``torch.where``. A condition that is a Python number picks a branch in Python."""
    cond = _evaluate(node.args[0], ctx)
    if not isinstance(cond, Tensor):
        return _evaluate(node.args[1] if cond != 0 else node.args[2], ctx)
    mask = cond != 0
    return torch.where(mask, _guarded(node.args[1], mask, ctx), _guarded(node.args[2], ~mask, ctx))


class CompiledExpression:
    """A compiled Lepton expression: call it with ``{name: tensor | float}``; ``variables`` lists the names it reads."""

    def __init__(
        self,
        text: str,
        functions: Mapping[str, Callable[..., Tensor]],
        particles: int | Sequence[str] = 0,
    ) -> None:
        self.text = text
        self.functions = dict(functions)
        self.tree = parse(text)
        if particles:
            self.tree = _lower_particles(self.tree, _particle_tags(particles), {})
        _check_calls(self.tree, self.functions, set())
        self.variables: tuple[str, ...] = tuple(sorted(free_names(self.tree)))

    def __call__(self, variables: Variables) -> Tensor:
        """Evaluate with ``variables`` broadcast against each other."""
        like = next((v for v in variables.values() if isinstance(v, Tensor)), None)
        return _tensor(_evaluate(self.tree, _Context(variables, self.functions, like)), like)


def compile_expression(
    text: str,
    functions: Mapping[str, Callable[..., Tensor]] | None = None,
    *,
    particles: int | Sequence[str] = 0,
) -> CompiledExpression:
    """Compile a Lepton expression into a callable of ``{name: tensor | float}``.

    :param functions: Extra functions by name (tabulated and geometry functions), called with
        the evaluated arguments as tensors; one that shares a built-in's name replaces it.
    :param particles: The particles ``distance``, ``angle`` and ``dihedral`` may name. A number ``k``
        (``CustomCompoundBondForce``) allows ``p1..pk``, read as the variables ``x1, y1, z1, ...``;
        a sequence of names (``CustomHbondForce``: ``d1..d3, a1..a3``) allows exactly those, each read
        as ``x<name>, y<name>, z<name>`` (``xd1, yd1, zd1``). ``.variables`` lists the coordinates,
        not the particle names. ``pointdistance``, ``pointangle`` and ``pointdihedral`` of
        coordinates are always available.
    :raises ExpressionError: At compile time on a syntax error, an unknown function or a wrong
        argument count; at call time on a variable the mapping lacks."""
    return CompiledExpression(text, functions or {}, particles)


def _check_calls(node: Node, functions: Mapping[str, Any], seen: set[int]) -> None:
    """Reject unknown function names and wrong argument counts anywhere in the tree."""
    if id(node) in seen:
        return
    seen.add(id(node))
    if isinstance(node, Neg):
        _check_calls(node.operand, functions, seen)
    elif isinstance(node, BinOp):
        _check_calls(node.left, functions, seen)
        _check_calls(node.right, functions, seen)
    elif isinstance(node, Call):
        arity = {
            "select": 3,
            **dict.fromkeys(_UNARY, 1),
            **dict.fromkeys(_BINARY, 2),
            **{name: count for name, (count, _) in _GEOMETRY.items()},
        }
        if node.name not in functions:
            if node.name not in arity:
                raise ExpressionError(f"unknown function {node.name!r}")
            if len(node.args) != arity[node.name]:
                raise ExpressionError(
                    f"{node.name} takes {arity[node.name]} argument(s), got {len(node.args)}"
                )
        for arg in node.args:
            _check_calls(arg, functions, seen)
