# tests/test_tools.py
import pytest
from src.agent.tools import execute_python_math


def test_ast_math_basic_arithmetic():
    result = execute_python_math.invoke({"expression": "2 + 2 * 10"})
    assert result == "22"


def test_ast_math_power_dissipation_formula():
    # Power = 4 motors * 1.2A stall current * 12V nominal
    result = execute_python_math.invoke({"expression": "4 * 1.2 * 12"})
    # Use pytest.approx to handle standard IEEE 754 float precision (57.599999999999994)
    assert float(result) == pytest.approx(57.6, rel=1e-3)


def test_ast_math_blocks_code_injection():
    malicious_expr = "__import__('os').system('whoami')"
    result = execute_python_math.invoke({"expression": malicious_expr})
    assert "error" in result.lower() or "unsupported" in result.lower()
    assert "root" not in result.lower()