"""Safe local tools for ParamGPT (calculator and thread-scoped memory)."""

import ast
import math
import operator
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

from paramgpt.core.database import save_memory, search_memory

# ======================== Safe Math Config ========================

_MAX_EXPONENT = 1000
_MAX_FACTORIAL = 170

_BINARY_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "pow": pow,
}

_SAFE_MATH_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "log": math.log,
    "log10": math.log10,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "factorial": math.factorial,
    "pow": math.pow,
}

_SAFE_MATH_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
}


# ======================== Safe AST Evaluator ========================


def _eval_node(node: ast.AST) -> Any:
    """Recursively evaluate only safe math AST nodes (never uses eval())."""
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise TypeError("Only numbers are allowed.")
        return node.value

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_node(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY_OPS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError("Exponent is too large.")
        return _BINARY_OPS[type(node.op)](left, right)

    if isinstance(node, ast.Attribute):
        if (
            isinstance(node.value, ast.Name)
            and node.value.id == "math"
            and node.attr in _SAFE_MATH_CONSTANTS
        ):
            return _SAFE_MATH_CONSTANTS[node.attr]
        raise ValueError("Unsupported attribute access.")

    if isinstance(node, (ast.List, ast.Tuple)):
        return [_eval_node(element) for element in node.elts]

    if isinstance(node, ast.Call):
        if node.keywords:
            raise ValueError("Keyword arguments are not supported.")

        args = [_eval_node(arg) for arg in node.args]

        if isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCTIONS:
            return _SAFE_FUNCTIONS[node.func.id](*args)

        if (
            isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "math"
            and node.func.attr in _SAFE_MATH_FUNCTIONS
        ):
            if (
                node.func.attr == "factorial"
                and args
                and isinstance(args[0], int)
                and args[0] > _MAX_FACTORIAL
            ):
                raise ValueError("Factorial input is too large.")
            return _SAFE_MATH_FUNCTIONS[node.func.attr](*args)

        raise ValueError("Unsupported function call.")

    raise ValueError(f"Unsupported expression syntax: {type(node).__name__}")


def safe_calculate(expression: str) -> Any:
    """Safely parse and evaluate a mathematical expression using ast."""
    clean_expr = expression.strip()
    if not clean_expr:
        raise ValueError("Expression cannot be empty.")

    tree = ast.parse(clean_expr, mode="eval")
    return _eval_node(tree.body)


# ======================== RunnableConfig Helper ========================


def get_thread_id_from_config(config: RunnableConfig | None) -> str:
    """Extract thread_id safely from LangGraph's injected RunnableConfig."""
    if not config:
        return "default"

    configurable = config.get("configurable", {})
    thread_id = configurable.get("thread_id", "default")
    clean_id = str(thread_id).strip()
    return clean_id or "default"


# ======================== LangGraph Tools ========================


@tool
def calculator(expression: str) -> str:
    """Evaluate a safe mathematical expression.

    Examples: "125 * 48 / 6", "math.sqrt(16)", "round(math.pi, 2)", "sum([1, 2, 3])".
    """
    try:
        result = safe_calculate(expression)
        return str(result)
    except (
        SyntaxError,
        ValueError,
        TypeError,
        ArithmeticError,
        RecursionError,
    ) as error:
        return f"Calculation error: {error}"


@tool
def remember_this(memory: str, config: RunnableConfig) -> str:
    """Save an important user preference or fact into long-term memory.

    Use this when the user asks you to remember something.
    """
    thread_id = get_thread_id_from_config(config)
    return save_memory(thread_id=thread_id, memory=memory)


@tool
def recall_memory(query: str, config: RunnableConfig) -> str:
    """Recall saved long-term memories about the user or this conversation."""
    thread_id = get_thread_id_from_config(config)
    return search_memory(thread_id=thread_id, query=query)


tools = [
    calculator,
    remember_this,
    recall_memory,
]
