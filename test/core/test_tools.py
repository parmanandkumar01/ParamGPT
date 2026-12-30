"""Unit tests for paramgpt.core.tools."""

import pytest

from paramgpt.core.tools import (
    calculator,
    get_thread_id_from_config,
    recall_memory,
    remember_this,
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
