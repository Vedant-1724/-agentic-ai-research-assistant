
"""Unit and integration tests for the safe calculator."""

import math

import pytest

from src.tools.calculator import (
    CalculatorError,
    calculate,
    calculator,
    MAX_EXPRESSION_LENGTH,
)


@pytest.mark.unit
@pytest.mark.parametrize(
    "expression, expected",
    [
        ("2 + 3", 5),
        ("10 - 4", 6),
        ("6 * 7", 42),
        ("20 / 4", 5),
        ("7 // 2", 3),
        ("7 % 3", 1),
        ("2 ** 10", 1024),
        ("-5", -5),
        ("+5", 5),
        ("2 + 3 * 4", 14),
        ("(2 + 3) * 4", 20),
        ("0.1 + 0.2", 0.3),
        ("1e3 * 2", 2000),
        ("2500 * 18 / 100", 450),
        ("sqrt(81)", 9),
        ("abs(-12)", 12),
        ("round(3.14159, 2)", 3.14),
        ("log(e)", 1),
        ("log10(1000)", 3),
        ("floor(3.9)", 3),
        ("ceil(3.1)", 4),
        ("pi", math.pi),
        ("round(2.7)", 3),
    ],
)
def test_valid_expressions(expression, expected):
    """Verify supported mathematical operations."""

    result = calculate(expression)

    assert result == pytest.approx(expected)


@pytest.mark.unit
@pytest.mark.parametrize(
    "expression",
    [
        "",
        "   ",
        "2 +",
        "10 / 0",
        "10 // 0",
        "10 % 0",
        "sqrt(-1)",
        "log(0)",
        "unknown_variable",
        "__import__('os')",
        "(1).__class__",
        "[1, 2, 3]",
        "True",
        "1j",
        "2 ** 10000",
        "10 ** 100 * 10",
        "1e999",
        "round(1.2, 100)",
        "sqrt(1, 2)",
        "sqrt(x=4)",
        "(-1) ** 0.5",
        "2 ^ 3",
    ],
)
def test_invalid_expressions(expression):
    """Verify invalid or unsupported inputs are rejected."""

    with pytest.raises(CalculatorError):
        calculate(expression)


@pytest.mark.unit
def test_expression_length_limit():
    """Reject excessively long expressions."""

    expression = "1" * (
        MAX_EXPRESSION_LENGTH + 1
    )

    with pytest.raises(
        CalculatorError,
        match="length limit",
    ):
        calculate(expression)


@pytest.mark.unit
def test_expression_complexity_limit():
    """Reject expressions containing too many AST nodes."""

    expression = "+".join(
        ["1"] * 50
    )

    with pytest.raises(
        CalculatorError,
        match="too complex",
    ):
        calculate(expression)


@pytest.mark.unit
def test_expression_depth_limit():
    """Reject deeply nested expressions."""

    expression = "-" * 25 + "1"

    with pytest.raises(
        CalculatorError,
        match="too deep",
    ):
        calculate(expression)


@pytest.mark.integration
def test_calculator_tool_success():
    """Verify successful LangChain tool invocation."""

    response = calculator.invoke({
        "expression": "17 * 23"
    })

    assert calculator.name == "calculator"

    assert response == {
        "status": "success",
        "expression": "17 * 23",
        "result": 391,
    }


@pytest.mark.integration
def test_calculator_tool_error():
    """Verify structured error handling."""

    response = calculator.invoke({
        "expression": "10 / 0"
    })

    assert response["status"] == "error"

    assert "Division by zero" in response["error"]

    assert "result" not in response
