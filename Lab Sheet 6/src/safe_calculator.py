"""Safe arithmetic evaluator used by calculator tools."""

import ast
import math
import operator

_ALLOWED_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINARY:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("Exponent is too large.")
        result = _ALLOWED_BINARY[type(node.op)](left, right)
        if isinstance(result, (int, float)) and (not math.isfinite(float(result)) or abs(result) > 1e100):
            raise ValueError("The result is outside the supported range.")
        return result
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARY:
        return _ALLOWED_UNARY[type(node.op)](_evaluate(node.operand))
    raise ValueError("Only basic arithmetic is allowed: +, -, *, /, //, %, and **.")


def calculate(expression: str) -> str:
    """Calculate a basic arithmetic expression without using eval()."""
    try:
        expression = expression.replace("×", "*").replace("÷", "/").replace("−", "-")
        parsed = ast.parse(expression.strip(), mode="eval")
        result = _evaluate(parsed)
        return str(result)
    except ZeroDivisionError:
        return "Error: division by zero."
    except (SyntaxError, ValueError, TypeError, OverflowError) as exc:
        return f"Error: {exc}"
