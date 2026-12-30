"""LangGraph + Gemini agent with streaming and SQLite checkpointing."""

import os
import sqlite3
from collections.abc import Iterator
from typing import Any

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, MessagesState, StateGraph

from paramgpt.config import (
    ALLOWED_MODELS,
    CHECKPOINT_DB_PATH,
    DEFAULT_MODEL,
    GOOGLE_API_KEY,
    configure_ssl,
    ensure_directories,
)

# ======================== System Prompt ========================

SYSTEM_PROMPT: str = """
You are ParamGPT, a helpful Agentic AI assistant.
Answer questions clearly, accurately, and concisely.
When you are unsure about something, say so honestly instead of guessing.
"""


# ======================== Model & Config Helpers ========================


def normalize_model_name(model_name: str | None) -> str:
    """Validate selected model against ALLOWED_MODELS, else use DEFAULT_MODEL."""
    if not model_name:
        return DEFAULT_MODEL

    clean_name = model_name.strip()
    if clean_name not in ALLOWED_MODELS:
        return DEFAULT_MODEL

    return clean_name


def build_run_config(thread_id: str) -> dict[str, Any]:
    """Build LangGraph runtime config (ready for LangSmith tracing later)."""
    return {
        "configurable": {
            "thread_id": thread_id,
        },
        "metadata": {
            "thread_id": thread_id,
        },
        "run_name": "paramgpt_chat",
    }


# ======================== Streaming Helpers ========================


def should_stream_chunk(chunk: Any, metadata: dict[str, Any] | None = None) -> bool:
    """Allow only plain AI text chunks (prevents tool JSON leaks in Phase 5+)."""
    meta = metadata or {}
    node_name = str(meta.get("langgraph_node", "")).lower()

    if "tool" in node_name:
        return False

    if isinstance(chunk, ToolMessage):
        return False

    if not isinstance(chunk, (AIMessage, AIMessageChunk)):
        return False

    if getattr(chunk, "tool_calls", None):
        return False

    if getattr(chunk, "invalid_tool_calls", None):
        return False

    additional_kwargs = getattr(chunk, "additional_kwargs", {}) or {}
    return not additional_kwargs.get("tool_calls")


def extract_text_from_chunk(chunk: Any) -> str:
    """Extract plain text safely from str or list[dict] Gemini chunks."""
    content = getattr(chunk, "content", "")

    if not content:
        return ""

    if isinstance(content, str):
        return content

    if isinstance(content, list):
        text_parts: list[str] = []

        for item in content:
            if isinstance(item, str):
                text_parts.append(item)
            elif (
                isinstance(item, dict)
                and item.get("type") == "text"
                and isinstance(item.get("text"), str)
            ):
                text_parts.append(item["text"])

        return "".join(text_parts)

    return ""


# ======================== Checkpointer & Agent Cache ========================

_CHECKPOINT_CONN: sqlite3.Connection | None = None
_AGENT_CACHE: dict[str, Any] = {}


def get_checkpoint_connection() -> sqlite3.Connection:
    """Create or reuse one SQLite connection for LangGraph checkpoints."""
    global _CHECKPOINT_CONN

    if _CHECKPOINT_CONN is None:
        ensure_directories()
        _CHECKPOINT_CONN = sqlite3.connect(
            database=CHECKPOINT_DB_PATH.as_posix(),
            check_same_thread=False,
        )

    return _CHECKPOINT_CONN


def build_agent(
    model_name: str | None = None,
    checkpoint_conn: sqlite3.Connection | None = None,
    llm: Any | None = None,
) -> Any:
    """Build one compiled LangGraph agent for the selected Gemini model."""
    selected_model = normalize_model_name(model_name)

    if llm is None:
        api_key = os.getenv("GOOGLE_API_KEY", "").strip() or GOOGLE_API_KEY
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Please add it to your .env file."
            )

        configure_ssl()
        active_llm: Any = ChatGoogleGenerativeAI(
            model=selected_model,
            api_key=api_key,
            temperature=0.3,
            streaming=True,
        )
    else:
        active_llm = llm

    def chatbot_node(state: MessagesState) -> dict[str, list[Any]]:
        # SystemMessage is prepended dynamically (not saved in checkpoint DB)
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = active_llm.invoke(messages)
        return {"messages": [response]}

    workflow = StateGraph(MessagesState)
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_edge(START, "chatbot")

    conn = checkpoint_conn or get_checkpoint_connection()
    checkpointer = SqliteSaver(conn)

    return workflow.compile(checkpointer=checkpointer)


def get_agent(model_name: str | None = None) -> Any:
    """Return a cached LangGraph agent for the validated model name."""
    selected_model = normalize_model_name(model_name)

    if selected_model not in _AGENT_CACHE:
        _AGENT_CACHE[selected_model] = build_agent(model_name=selected_model)

    return _AGENT_CACHE[selected_model]


# ======================== Public Streaming API ========================


def stream_agent_reply(
    user_message: str,
    thread_id: str,
    model_name: str | None = None,
) -> Iterator[str]:
    """Stream text tokens from the LangGraph Gemini agent for one user turn."""
    agent = get_agent(model_name)
    config = build_run_config(thread_id)
    inputs = {
        "messages": [HumanMessage(content=user_message)],
    }

    for chunk, metadata in agent.stream(
        inputs,
        config=config,
        stream_mode="messages",
    ):
        if not should_stream_chunk(chunk, metadata):
            continue

        token = extract_text_from_chunk(chunk)
        if token:
            yield token