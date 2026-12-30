"""Safe local tools for ParamGPT (calculator and thread-scoped memory)."""

import ast
import math
import operator
import os
from collections.abc import Callable
from typing import Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langchain_tavily import TavilySearch

from paramgpt.config import configure_ssl
from paramgpt.core.database import save_memory, search_memory
from paramgpt.core.rag import retrieve_from_rag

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


@tool
def web_search(query: str) -> str:
    """Search the live web for recent events, news, prices, or current facts.

    Use this ONLY when up-to-date internet information is needed.
    Do NOT use for timeless/general knowledge questions.
    """
    clean_query = query.strip()
    if not clean_query:
        return "Search query cannot be empty."

    client = get_web_search_client()
    if client is None:
        return (
            "Web search is unavailable because TAVILY_API_KEY is missing. "
            "Please add it to your .env file."
        )

    try:
        raw_result = client.invoke({"query": clean_query})
        return format_search_results(raw_result)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        return f"Web search failed: {error}"


@tool
def search_uploaded_documents(query: str, config: RunnableConfig) -> str:
    """Search documents uploaded in the current chat thread.

    Use this when the user asks about uploaded PDFs, DOCX, TXT, MD, PY, or CSV files.
    """
    thread_id = get_thread_id_from_config(config)

    try:
        return retrieve_from_rag(query=query, thread_id=thread_id)
    except (OSError, ValueError, TypeError, KeyError, RuntimeError) as error:
        return f"Document search failed: {error}"


tools = [
    calculator,
    remember_this,
    recall_memory,
    web_search,
    search_uploaded_documents,
]
# ======================== Tavily Web Search (Lazy Init) ========================

_web_search_client: TavilySearch | None = None


def get_web_search_client() -> TavilySearch | None:
    """Create and cache TavilySearch lazily only when TAVILY_API_KEY is set."""
    global _web_search_client

    api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not api_key:
        return None

    if _web_search_client is None:
        configure_ssl()
        _web_search_client = TavilySearch(
            max_results=5,
            topic="general",
            search_depth="advanced",
        )

    return _web_search_client


def format_search_results(raw_result: Any) -> str:
    """Format Tavily response into readable text with titles and URLs."""
    if isinstance(raw_result, str):
        clean_text = raw_result.strip()
        return clean_text or "No web search results found."

    items: list[Any] = []
    if isinstance(raw_result, dict):
        items = raw_result.get("results", []) or []
    elif isinstance(raw_result, list):
        items = raw_result

    if not items:
        return "No web search results found."

    formatted_lines: list[str] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, dict):
            title = str(item.get("title") or "Untitled result").strip()
            url = str(item.get("url") or "").strip()
            content = str(item.get("content") or "").strip()
            block = f"{index}. {title}"
            if url:
                block += f"\n   URL: {url}"
            if content:
                block += f"\n   Summary: {content}"
            formatted_lines.append(block)
        else:
            formatted_lines.append(f"{index}. {item}")

    return "\n\n".join(formatted_lines)
