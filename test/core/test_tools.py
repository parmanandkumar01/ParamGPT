"""Unit tests for paramgpt.core.tools."""

import pytest

import paramgpt.core.tools as tools_module
from paramgpt.core.tools import (
    calculator,
    format_search_results,
    get_thread_id_from_config,
    recall_memory,
    remember_this,
    web_search,
)

# ======================== Calculator Tests ========================


def test_calculator_handles_valid_expressions() -> None:
    """Safe AST calculator should evaluate common arithmetic and math calls."""
    assert calculator.invoke({"expression": "125 * 48 / 6"}) == "1000.0"
    assert calculator.invoke({"expression": "math.sqrt(16)"}) == "4.0"
    assert calculator.invoke({"expression": "round(math.pi, 2)"}) == "3.14"
    assert calculator.invoke({"expression": "sum([1, 2, 3])"}) == "6"
    assert calculator.invoke({"expression": "-5 + 2"}) == "-3"
    assert calculator.invoke({"expression": "pow(2, 5)"}) == "32"


def test_calculator_rejects_unsafe_and_invalid_inputs() -> None:
    """Malicious or invalid expressions should return safe error strings."""
    bad_inputs = (
        "__import__('os').system('ls')",
        "open('/etc/passwd')",
        "9 ** 999999",
        "True + 1",
        "math.system('ls')",
        "   ",
    )

    for expression in bad_inputs:
        result = calculator.invoke({"expression": expression})
        assert result.startswith("Calculation error:")


# ======================== RunnableConfig & Memory Tests ========================


def test_get_thread_id_from_config_defaults_safely() -> None:
    """Missing or blank config values should fall back to 'default'."""
    assert get_thread_id_from_config(None) == "default"
    assert get_thread_id_from_config({}) == "default"
    assert get_thread_id_from_config({"configurable": {"thread_id": "   "}}) == (
        "default"
    )
    assert get_thread_id_from_config({"configurable": {"thread_id": "t-99"}}) == "t-99"


def test_memory_tools_isolate_threads_with_runnable_config(
    temp_db_url: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """remember_this and recall_memory should scope data strictly to thread_id."""
    monkeypatch.setattr("paramgpt.core.database.DATABASE_URL", temp_db_url)

    save_msg = remember_this.invoke(
        {"memory": "Favorite language is Python"},
        config={"configurable": {"thread_id": "t1"}},
    )
    assert save_msg == "Memory saved successfully."

    recalled_t1 = recall_memory.invoke(
        {"query": "Python"},
        config={"configurable": {"thread_id": "t1"}},
    )
    recalled_t2 = recall_memory.invoke(
        {"query": "Python"},
        config={"configurable": {"thread_id": "t2"}},
    )

    assert "Favorite language is Python" in recalled_t1
    assert recalled_t2 == "No saved memory found."


# ======================== Web Search Tests ========================


def test_web_search_handles_blank_and_missing_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """web_search should fail gracefully when query or API key is missing."""
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    monkeypatch.setattr(tools_module, "_web_search_client", None)

    assert web_search.invoke({"query": "   "}) == "Search query cannot be empty."

    missing_key_result = web_search.invoke({"query": "latest Python release"})
    assert "TAVILY_API_KEY is missing" in missing_key_result


def test_web_search_formats_results_and_handles_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """web_search should format results cleanly and catch network errors."""

    class FakeTavilyClient:
        def invoke(self, payload: dict[str, str]) -> dict[str, object]:
            return {
                "results": [
                    {
                        "title": "Python 3.12 Docs",
                        "url": "https://docs.python.org/3.12/",
                        "content": "Official Python documentation.",
                    }
                ]
            }

    class FailingTavilyClient:
        def invoke(self, payload: dict[str, str]) -> dict[str, object]:
            raise OSError("network timeout")

    monkeypatch.setenv("TAVILY_API_KEY", "test-key")
    monkeypatch.setattr(tools_module, "_web_search_client", FakeTavilyClient())

    ok_result = web_search.invoke({"query": "Python 3.12"})
    assert "Python 3.12 Docs" in ok_result
    assert "https://docs.python.org/3.12/" in ok_result
    assert "Official Python documentation." in ok_result

    monkeypatch.setattr(tools_module, "_web_search_client", FailingTavilyClient())
    error_result = web_search.invoke({"query": "Python 3.12"})
    assert error_result == "Web search failed: network timeout"


def test_format_search_results_empty_and_string() -> None:
    """format_search_results should handle empty dicts and plain strings."""
    assert format_search_results({"results": []}) == "No web search results found."
    assert format_search_results("Direct text answer") == "Direct text answer"
