"""Recursive-descent parser of OpenMM's Lepton expression language (no torch, no openmm).

The grammar follows Lepton's behaviour, measured against OpenMM: ``+ - * /`` are left
associative, ``^`` is right associative and binds tighter than ``*``, a prefix ``-`` applies to
the whole power that follows it (``-x^2 = -(x^2)``, ``2^-x^2 = 2^(-(x^2))``) and there is no
prefix ``+``. ``expr; a = ...; b = ...`` defines names that are substituted into the
expression; a definition may refer to any other definition, and a cycle is an error."""

import re
from dataclasses import dataclass


class ExpressionError(ValueError):
    """A Lepton expression that does not parse, or that cannot be compiled."""


@dataclass(frozen=True, eq=False)
class Node:
    """Base of the expression tree; nodes compare by identity so shared subtrees are evaluated once."""


@dataclass(frozen=True, eq=False)
class Num(Node):
    """A numeric literal."""

    value: float


@dataclass(frozen=True, eq=False)
class Var(Node):
    """A free variable (a name no definition binds)."""

    name: str


@dataclass(frozen=True, eq=False)
class Neg(Node):
    """Prefix minus."""

    operand: Node


@dataclass(frozen=True, eq=False)
class BinOp(Node):
    """A binary operation ``op`` in ``+ - * / ^``."""

    op: str
    left: Node
    right: Node


@dataclass(frozen=True, eq=False)
class Call(Node):
    """A call of a built-in or a supplied function."""

    name: str
    args: tuple[Node, ...]


_TOKEN = re.compile(
    r"\s*(?:(?P<num>(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)|(?P<name>[A-Za-z_]\w*)|(?P<op>[-+*/^(),=;]))"
)


def _tokenize(text: str) -> list[tuple[str, str]]:
    """Split ``text`` into ``(kind, value)`` tokens with kind ``num``, ``name`` or ``op``."""
    tokens: list[tuple[str, str]] = []
    pos = 0
    while pos < len(text):
        if not text[pos:].strip():
            break
        match = _TOKEN.match(text, pos)
        if match is None:
            raise ExpressionError(
                f"unexpected text {text[pos:].strip()[:10]!r} in expression {text!r}"
            )
        kind = match.lastgroup
        tokens.append((kind, match.group(kind)))
        pos = match.end()
    return tokens


class _Parser:
    """Parses one token list (an expression or a definition's right-hand side)."""

    def __init__(self, tokens: list[tuple[str, str]], text: str) -> None:
        self.tokens = tokens
        self.text = text
        self.pos = 0

    def peek(self) -> tuple[str, str] | None:
        """The next token, or ``None`` at the end."""
        return self.tokens[self.pos] if self.pos < len(self.tokens) else None

    def take(self, value: str | None = None) -> tuple[str, str]:
        """Consume the next token, which must equal ``value`` when given."""
        token = self.peek()
        if token is None or (value is not None and token[1] != value):
            found = "end of expression" if token is None else repr(token[1])
            raise ExpressionError(
                f"expected {value or 'more input'!r} but found {found} in {self.text!r}"
            )
        self.pos += 1
        return token

    def parse_all(self) -> Node:
        """Parse a complete expression; trailing tokens are an error."""
        node = self.sum()
        if self.peek() is not None:
            raise ExpressionError(f"unexpected {self.peek()[1]!r} in expression {self.text!r}")
        return node

    def sum(self) -> Node:
        """``term (('+' | '-') term)*``."""
        node = self.term()
        while (token := self.peek()) is not None and token in (("op", "+"), ("op", "-")):
            self.pos += 1
            node = BinOp(token[1], node, self.term())
        return node

    def term(self) -> Node:
        """``unary (('*' | '/') unary)*``."""
        node = self.unary()
        while (token := self.peek()) is not None and token in (("op", "*"), ("op", "/")):
            self.pos += 1
            node = BinOp(token[1], node, self.unary())
        return node

    def unary(self) -> Node:
        """``'-' unary | power``."""
        token = self.peek()
        if token is not None and token == ("op", "-"):
            self.pos += 1
            return Neg(self.unary())
        return self.power()

    def power(self) -> Node:
        """``atom ('^' unary)?``, right associative because the exponent is a ``unary``."""
        node = self.atom()
        if self.peek() == ("op", "^"):
            self.pos += 1
            return BinOp("^", node, self.unary())
        return node

    def atom(self) -> Node:
        """A number, a name, a call or a parenthesised sum."""
        kind, value = self.take()
        if kind == "num":
            return Num(float(value))
        if kind == "name":
            if self.peek() != ("op", "("):
                return Var(value)
            self.take("(")
            args = [self.sum()]
            while self.peek() == ("op", ","):
                self.pos += 1
                args.append(self.sum())
            self.take(")")
            return Call(value, tuple(args))
        if value == "(":
            node = self.sum()
            self.take(")")
            return node
        raise ExpressionError(f"unexpected {value!r} in expression {self.text!r}")


def _split_definitions(text: str) -> tuple[str, dict[str, str]]:
    """Split ``expr; a = ...; b = ...`` into the expression and the definition texts."""
    head, *rest = text.split(";")
    definitions: dict[str, str] = {}
    for part in rest:
        if not part.strip():
            continue
        name, sep, body = part.partition("=")
        name = name.strip()
        if not sep or not re.fullmatch(r"[A-Za-z_]\w*", name) or not body.strip():
            raise ExpressionError(f"bad definition {part.strip()!r} in expression {text!r}")
        if name in definitions:
            raise ExpressionError(f"{name!r} is defined twice in expression {text!r}")
        definitions[name] = body
    return head, definitions


def parse(text: str) -> Node:
    """Parse a Lepton expression, substituting its ``;`` definitions, into a tree.

    A name bound by a definition is replaced by that definition's one shared subtree, so a
    definition used several times is evaluated once; any other name is a ``Var``.

    :raises ExpressionError: On a syntax error, a duplicate or recursive definition, or an empty expression."""
    head, texts = _split_definitions(text)
    if not head.strip():
        raise ExpressionError(f"empty expression in {text!r}")
    parsed = {name: _Parser(_tokenize(body), body).parse_all() for name, body in texts.items()}
    resolved: dict[str, Node] = {}

    def substitute(node: Node, stack: tuple[str, ...]) -> Node:
        """Rebuild ``node`` with every defined name replaced by its resolved definition."""
        if isinstance(node, Var) and node.name in parsed:
            if node.name in stack:
                chain = " -> ".join((*stack, node.name))
                raise ExpressionError(f"recursive definition {chain} in expression {text!r}")
            if node.name not in resolved:
                resolved[node.name] = substitute(parsed[node.name], (*stack, node.name))
            return resolved[node.name]
        if isinstance(node, Neg):
            return Neg(substitute(node.operand, stack))
        if isinstance(node, BinOp):
            return BinOp(node.op, substitute(node.left, stack), substitute(node.right, stack))
        if isinstance(node, Call):
            return Call(node.name, tuple(substitute(arg, stack) for arg in node.args))
        return node

    for name in parsed:
        substitute(Var(name), ())
    return substitute(_Parser(_tokenize(head), head).parse_all(), ())


def free_names(node: Node) -> set[str]:
    """The variable names a tree reads (function names excluded)."""
    seen: set[int] = set()
    names: set[str] = set()

    def walk(current: Node) -> None:
        if id(current) in seen:
            return
        seen.add(id(current))
        if isinstance(current, Var):
            names.add(current.name)
        elif isinstance(current, Neg):
            walk(current.operand)
        elif isinstance(current, BinOp):
            walk(current.left)
            walk(current.right)
        elif isinstance(current, Call):
            for arg in current.args:
                walk(arg)

    walk(node)
    return names
