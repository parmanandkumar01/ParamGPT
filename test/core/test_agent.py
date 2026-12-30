"""Unit tests for paramgpt.core.agent (no live API calls)."""

import sqlite3
from pathlib import Path
from typing import Any

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage

from paramgpt.config import ALLOWED_MODELS, DEFAULT_MODEL
from paramgpt.core.agent import (
    build_agent,
    build_run_config,
    extract_text_from_chunk,
    normalize_model_name,
    should_stream_chunk,
    stream_agent_events,
)

# ======================== Helpers ========================


class FakeLLM:
    """Minimal fake chat model that records messages passed to invoke()."""

    def __init__(self, reply_text: str = "Fake reply") -> None:
        self.reply_text = reply_text
        self.calls: list[list[Any]] = []

    def invoke(self, messages: list[Any]) -> AIMessage:
        self.calls.append(messages)
        return AIMessage(content=self.reply_text)

    def bind_tools(self, tools: Any) -> "FakeLLM":
        return self


# ======================== Model & Config Tests ========================


def test_normalize_model_name_validates_allowlist() -> None:
    """Valid allowed models pass; missing or invalid values fall back."""
    sample_model = ALLOWED_MODELS[0]
    assert normalize_model_name(f"  {sample_model}  ") == sample_model
    assert normalize_model_name("unknown-model") == DEFAULT_MODEL
    assert normalize_model_name("") == DEFAULT_MODEL
    assert normalize_model_name(None) == DEFAULT_MODEL


def test_build_run_config_includes_thread_id() -> None:
    """Run config should set thread_id for LangGraph and future LangSmith."""
    config = build_run_config("thread-123")
    assert config["configurable"]["thread_id"] == "thread-123"
    assert config["metadata"]["thread_id"] == "thread-123"
    assert "run_name" in config


# ======================== Streaming Helper Tests ========================


def test_should_stream_chunk_filters_tool_outputs() -> None:
    """Only plain AI text chunks should pass through to the UI stream."""
    normal_chunk = AIMessageChunk(content="Hello")
    tool_msg = ToolMessage(content='{"result": 4}', tool_call_id="call_1")
    tool_call_chunk = AIMessageChunk(
        content="",
        tool_calls=[{"name": "calculator", "args": {"expression": "2+2"}, "id": "1"}],
    )
    kwargs_tool_chunk = AIMessageChunk(
        content="ignored",
        additional_kwargs={"tool_calls": [{"id": "1"}]},
    )

    assert should_stream_chunk(normal_chunk, {"langgraph_node": "chatbot"}) is True
    assert should_stream_chunk(normal_chunk, {"langgraph_node": "tools"}) is False
    assert should_stream_chunk(tool_msg, {"langgraph_node": "tools"}) is False
    assert should_stream_chunk(tool_call_chunk, {"langgraph_node": "chatbot"}) is False
    assert (
        should_stream_chunk(kwargs_tool_chunk, {"langgraph_node": "chatbot"}) is False
    )


def test_extract_text_from_chunk_handles_str_and_list() -> None:
    """extract_text_from_chunk should handle string and Gemini block lists."""
    str_chunk = AIMessageChunk(content="Hello world")
    list_chunk = AIMessageChunk(
        content=[
            {"type": "text", "text": "Part 1 "},
            {"type": "thinking", "thinking": "hidden"},
            "Part 2",
        ]
    )
    empty_chunk = AIMessageChunk(content="")

    assert extract_text_from_chunk(str_chunk) == "Hello world"
    assert extract_text_from_chunk(list_chunk) == "Part 1 Part 2"
    assert extract_text_from_chunk(empty_chunk) == ""


# ======================== Agent & Checkpointer Tests ========================


def test_build_agent_requires_api_key_without_mock_llm(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """build_agent should raise ValueError if GOOGLE_API_KEY is missing."""
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setattr("paramgpt.core.agent.GOOGLE_API_KEY", "")

    conn = sqlite3.connect(
        (tmp_path / "missing_key.sqlite").as_posix(),
        check_same_thread=False,
    )
    try:
        with pytest.raises(ValueError, match="GOOGLE_API_KEY is missing"):
            build_agent(checkpoint_conn=conn)
    finally:
        conn.close()


def test_agent_remembers_history_and_isolates_threads(tmp_path: Path) -> None:
    """SqliteSaver should preserve context per thread and isolate other threads."""
    conn = sqlite3.connect(
        (tmp_path / "checkpoints.sqlite").as_posix(),
        check_same_thread=False,
    )
    fake_llm = FakeLLM(reply_text="Noted!")

    try:
        agent = build_agent(checkpoint_conn=conn, llm=fake_llm)

        agent.invoke(
            {"messages": [HumanMessage(content="My name is Parmanand")]},
            config=build_run_config("t1"),
        )
        agent.invoke(
            {"messages": [HumanMessage(content="What is my name?")]},
            config=build_run_config("t1"),
        )
        agent.invoke(
            {"messages": [HumanMessage(content="Hello from t2")]},
            config=build_run_config("t2"),
        )

        # Turn 2 of t1 should contain SystemMessage + turn 1 user + turn 1 AI + turn 2
        t1_turn2_contents = [msg.content for msg in fake_llm.calls[1]]
        assert "My name is Parmanand" in t1_turn2_contents
        assert "Noted!" in t1_turn2_contents
        assert "What is my name?" in t1_turn2_contents

        # t2 must NOT contain messages from t1
        t2_contents = [msg.content for msg in fake_llm.calls[2]]
        assert "My name is Parmanand" not in t2_contents
        assert "Hello from t2" in t2_contents
    finally:
        conn.close()


# ======================== Tool Streaming Tests ========================
def test_stream_agent_events_emits_tool_lifecycle_and_tokens(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """stream_agent_events should emit tool_start, tool_end, and clean tokens."""

    class FakeStreamAgent:
        def stream(self, inputs: Any, config: Any, stream_mode: str) -> Any:
            yield (
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {"name": "calculator", "args": '{"expression":', "id": "c1"}
                    ],
                ),
                {"langgraph_node": "chatbot"},
            )
            yield (
                AIMessageChunk(
                    content="",
                    tool_call_chunks=[{"name": None, "args": '"2+2"}', "id": None}],
                ),
                {"langgraph_node": "chatbot"},
            )
            yield (
                ToolMessage(content="4", name="calculator", tool_call_id="c1"),
                {"langgraph_node": "tools"},
            )
            yield (
                AIMessageChunk(content="The answer is 4."),
                {"langgraph_node": "chatbot"},
            )

    monkeypatch.setattr(
        "paramgpt.core.agent.get_agent",
        lambda model_name=None: FakeStreamAgent(),
    )

    events = list(stream_agent_events("What is 2+2?", thread_id="t1"))
    assert events == [
        {"type": "tool_start", "name": "calculator"},
        {"type": "tool_end", "name": "calculator"},
        {"type": "token", "content": "The answer is 4."},
    ]
