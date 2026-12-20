
"""Safe AST-based calculator for the agentic AI workflow."""

import ast
import math
import operator
from typing import Any

from langchain_core.tools import tool


Number = int | float

MAX_EXPRESSION_LENGTH = 500
MAX_AST_NODES = 128
MAX_AST_DEPTH = 20
MAX_EXPONENT = 100
MAX_ABS_VALUE = 10 ** 100
MAX_ROUND_DIGITS = 15


class CalculatorError(ValueError):
    """Raised when a mathematical expression is invalid."""


BINARY_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}


UNARY_OPERATORS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


ALLOWED_FUNCTIONS = {
    "sqrt": math.sqrt,
    "abs": abs,
    "round": round,
    "log": math.log,
    "log10": math.log10,
    "floor": math.floor,
    "ceil": math.ceil,
}


ALLOWED_CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}


def _validate_number(value: Any) -> Number:
    """Reject unsupported or excessively large numbers."""

    if type(value) not in (int, float):
        raise CalculatorError(
            "Only real numeric values are supported."
        )

    if isinstance(value, float):
        if not math.isfinite(value):
            raise CalculatorError(
                "Non-finite numbers are not supported."
            )

    if abs(value) > MAX_ABS_VALUE:
        raise CalculatorError(
            "Numerical result exceeds the allowed limit."
        )

    return value


def _evaluate_function(
    node: ast.Call,
    depth: int,
) -> Number:
    """Evaluate explicitly permitted mathematical functions."""

    if not isinstance(node.func, ast.Name):
        raise CalculatorError(
            "Only approved mathematical functions are allowed."
        )

    name = node.func.id

    if name not in ALLOWED_FUNCTIONS:
        raise CalculatorError(
            f"Unsupported function: {name}"
        )

    if node.keywords:
        raise CalculatorError(
            "Keyword arguments are not supported."
        )

    allowed_counts = (1, 2) if name in {
        "round", "log"
    } else (1,)

    if len(node.args) not in allowed_counts:
        raise CalculatorError(
            f"Invalid number of arguments for {name}."
        )

    args = [
        _evaluate(arg, depth + 1)
        for arg in node.args
    ]

    if name == "round" and len(args) == 2:
        digits = args[1]

        if (
            type(digits) is not int
            or abs(digits) > MAX_ROUND_DIGITS
        ):
            raise CalculatorError(
                "Invalid rounding precision."
            )

    result = ALLOWED_FUNCTIONS[name](*args)

    return _validate_number(result)


def _evaluate(
    node: ast.AST,
    depth: int = 0,
) -> Number:
    """Recursively evaluate an approved AST expression."""

    if depth > MAX_AST_DEPTH:
        raise CalculatorError(
            "Expression nesting is too deep."
        )

    if isinstance(node, ast.Constant):
        return _validate_number(node.value)

    if isinstance(node, ast.Name):
        if node.id not in ALLOWED_CONSTANTS:
            raise CalculatorError(
                f"Unsupported name: {node.id}"
            )

        return ALLOWED_CONSTANTS[node.id]

    if isinstance(node, ast.BinOp):
        operation = type(node.op)

        if operation not in BINARY_OPERATORS:
            raise CalculatorError(
                "Unsupported mathematical operator."
            )

        left = _evaluate(node.left, depth + 1)
        right = _evaluate(node.right, depth + 1)

        if operation is ast.Pow:
            if abs(right) > MAX_EXPONENT:
                raise CalculatorError(
                    "Exponent exceeds the allowed limit."
                )

        result = BINARY_OPERATORS[operation](
            left, right
        )

        return _validate_number(result)

    if isinstance(node, ast.UnaryOp):
        operation = type(node.op)

        if operation not in UNARY_OPERATORS:
            raise CalculatorError(
                "Unsupported unary operator."
            )

        operand = _evaluate(
            node.operand, depth + 1
        )

        result = UNARY_OPERATORS[operation](
            operand
        )

        return _validate_number(result)

    if isinstance(node, ast.Call):
        return _evaluate_function(node, depth)

    raise CalculatorError(
        f"Unsupported expression type: "
        f"{type(node).__name__}"
    )


def calculate(expression: str) -> Number:
    """Evaluate a bounded mathematical expression safely."""

    if not isinstance(expression, str):
        raise CalculatorError(
            "Expression must be a string."
        )

    expression = expression.strip()

    if not expression:
        raise CalculatorError(
            "Expression cannot be empty."
        )

    if len(expression) > MAX_EXPRESSION_LENGTH:
        raise CalculatorError(
            "Expression exceeds the length limit."
        )

    try:
        tree = ast.parse(
            expression,
            mode="eval",
        )

    except (SyntaxError, ValueError, RecursionError) as exc:
        raise CalculatorError(
            "Invalid mathematical expression."
        ) from exc

    if sum(
        1 for _ in ast.walk(tree)
    ) > MAX_AST_NODES:
        raise CalculatorError(
            "Expression is too complex."
        )

    try:
        return _evaluate(tree.body)

    except CalculatorError:
        raise

    except ZeroDivisionError as exc:
        raise CalculatorError(
            "Division by zero is not allowed."
        ) from exc

    except OverflowError as exc:
        raise CalculatorError(
            "Numerical overflow occurred."
        ) from exc

    except (ValueError, TypeError) as exc:
        raise CalculatorError(
            "Invalid mathematical operation."
        ) from exc


@tool
def calculator(expression: str) -> dict[str, Any]:
    """Evaluate a safe mathematical expression.

    Supports arithmetic, powers, percentages, modulo,
    parentheses, sqrt, abs, round, log, log10, floor,
    ceil, pi and e.

    Use ** for powers. Calculate percentages using
    arithmetic, for example: 2500 * 18 / 100.

    Returns a structured success or error response.
    """

    try:
        result = calculate(expression)

        return {
            "status": "success",
            "expression": expression,
            "result": result,
        }

    except CalculatorError as exc:
        return {
            "status": "error",
            "error": str(exc),
        }
