"""Lepton parser: the grammar's trees, definitions and syntax errors."""

import pytest

from md_simulations.torch_potentials.native.expressions import ExpressionError, free_names, parse
from md_simulations.torch_potentials.native.expressions.parser import (
    BinOp,
    Call,
    Neg,
    Node,
    Num,
    Var,
)


def show(node: Node) -> str:
    """The tree as a fully parenthesised string, so a test states the grouping it expects."""
    match node:
        case Num(value=value):
            return f"{value:g}"
        case Var(name=name):
            return name
        case Neg(operand=operand):
            return f"(-{show(operand)})"
        case BinOp(op=op, left=left, right=right):
            return f"({show(left)}{op}{show(right)})"
        case Call(name=name, args=args):
            return f"{name}({','.join(show(a) for a in args)})"
        case _:
            raise TypeError(type(node))


def test_literals_variables_and_calls_build_their_nodes() -> None:
    """Numbers (exponent, leading and trailing dot), names, calls and blanks parse to the expected tree."""
    cases = {
        "1e2+.5+5.": "((100+0.5)+5)",
        "1e-3*x": "(0.001*x)",
        "x   +   y": "(x+y)",
        "f": "f",
        "f(1)": "f(1)",
        "atan2(x, y+1)": "atan2(x,(y+1))",
        "f(g(x), -2)": "f(g(x),(-2))",
        "sqrt(x)^2": "(sqrt(x)^2)",
    }
    for text, tree in cases.items():
        assert show(parse(text)) == tree, text


def test_precedence_and_associativity_follow_lepton() -> None:
    """``^`` is right associative and binds above ``*``, a prefix minus takes the whole power after it."""
    cases = {
        "x+y*x": "(x+(y*x))",
        "(x+y)*x": "((x+y)*x)",
        "x-y-x": "((x-y)-x)",
        "x/y/y": "((x/y)/y)",
        "x*y/y": "((x*y)/y)",
        "2*3^2": "(2*(3^2))",
        "2^3^2": "(2^(3^2))",
        "-x^2": "(-(x^2))",
        "-2^2": "(-(2^2))",
        "-(x)^2": "(-(x^2))",
        "(-x)^2": "((-x)^2)",
        "-x*y": "((-x)*y)",
        "2^-y^2": "(2^(-(y^2)))",
        "x^-1^2": "(x^(-(1^2)))",
        "2*-x": "(2*(-x))",
        "1/-x": "(1/(-x))",
        "x- -y": "(x-(-y))",
        "--x": "(-(-x))",
    }
    for text, tree in cases.items():
        assert show(parse(text)) == tree, text


def test_a_definition_is_one_shared_subtree_whatever_its_order() -> None:
    """A defined name is replaced by one node shared by its uses, and a trailing ``;`` is allowed."""
    tree = parse("a*b;a=3;b=a+1")
    assert show(tree) == "(3*(3+1))"
    assert tree.left is tree.right.left
    assert show(parse("a*b;b=a+1;a=3")) == "(3*(3+1))"
    assert show(parse("x+1 ; ")) == "(x+1)"
    assert show(parse("a/b; a = x+1 ;  b = y*y+1;")) == "((x+1)/((y*y)+1))"


def test_free_names_are_the_variables_not_definitions_or_functions() -> None:
    """``free_names`` lists what an expression reads from outside: no definition, no function name."""
    assert free_names(parse("f(a)+b;b=c")) == {"a", "c"}
    assert free_names(parse("1+2")) == set()


def test_a_syntax_error_raises_expression_error_naming_the_text() -> None:
    """Malformed input raises ``ExpressionError`` that quotes the offending fragment."""
    cases = {
        "": "empty",
        "  ;a=1": "empty",
        "+x": "unexpected '\\+'",
        "1 +": "more input",
        "(1+2": "expected '\\)'",
        "2^3!": "unexpected text '!'",
        "1 2": "unexpected '2'",
        "f(1,)": "unexpected '\\)'",
        "f()": "unexpected '\\)'",
        "x;a=": "bad definition 'a='",
        "x;1=2": "bad definition '1=2'",
        "x;a=1;a=2": "'a' is defined twice",
    }
    for text, message in cases.items():
        with pytest.raises(ExpressionError, match=message):
            parse(text)


def test_a_recursive_definition_raises_naming_the_cycle() -> None:
    """A definition that reaches itself, directly or through others, raises with the chain."""
    with pytest.raises(ExpressionError, match="recursive definition a -> a"):
        parse("a+1;a=a*2")
    with pytest.raises(ExpressionError, match=r"a -> b -> a|b -> a -> b"):
        parse("a;a=b+1;b=a+1")
    with pytest.raises(ExpressionError, match="recursive"):
        parse("1;a=b;b=c;c=a")
