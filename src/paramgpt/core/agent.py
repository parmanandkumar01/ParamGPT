"""LangGraph + Gemini ReAct agent with tools, streaming, and SQLite memory."""

import os
import sqlite3
from collections.abc import Iterator, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.messages import (
    AIMessage,
    AIMessageChunk,
    BaseMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from paramgpt.config import (
    ALLOWED_MODELS,
    CHECKPOINT_DB_PATH,
    DEFAULT_MODEL,
    GOOGLE_API_KEY,
    configure_ssl,
    ensure_directories,
)
from paramgpt.core.tools import tools as default_tools

# ======================== Graph State ========================


class ChatState(TypedDict):
    """LangGraph conversation state (TypedDict satisfies ty cleanly)."""

    messages: Annotated[list[BaseMessage], add_messages]


# ======================== System Prompt ========================
SYSTEM_PROMPT: str = """
You are ParamGPT, a helpful Agentic AI assistant with access to tools.

Available tools:
- `calculator`: Use for mathematical calculations instead of guessing.
- `remember_this`: Use when the user asks you to remember a preference or fact.
- `recall_memory`: Use when the user asks about previously saved facts/preferences.
- `web_search`: Use for latest news, current events, recent releases, live prices,
  today's date-sensitive facts, or anything needing up-to-date internet info.
- `search_uploaded_documents`: Use when the user asks about an uploaded file or
  document (PDF, DOCX, TXT, MD, PY, CSV).

Rules:
- Answer normal/timeless questions directly without calling unnecessary tools.
- When answering from `search_uploaded_documents`, cite the source filename clearly
  and never invent facts that are not in the retrieved chunks.
- When answering from `web_search`, summarize clearly, include useful source links,
  and mention that the answer is based on web search results.
- If a tool reports a missing API key or failure, explain it honestly to the user.
- After a tool returns its result, write a clear, helpful, concise final answer.
- When unsure about something, say so honestly instead of guessing.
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
    """Allow only plain AI text chunks (prevents raw tool JSON leaks)."""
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
    agent_tools: Sequence[Any] | None = None,
) -> Any:
    """Build one compiled ReAct LangGraph agent with tools and checkpointing."""
    selected_model = normalize_model_name(model_name)
    active_tools = list(agent_tools) if agent_tools is not None else list(default_tools)

    if llm is None:
        api_key = os.getenv("GOOGLE_API_KEY", "").strip() or GOOGLE_API_KEY
        if not api_key:
            raise ValueError(
                "GOOGLE_API_KEY is missing. Please add it to your .env file."
            )

        configure_ssl()
        base_llm: Any = ChatGoogleGenerativeAI(
            model=selected_model,
            api_key=api_key,
            temperature=0.3,
            streaming=True,
        )
    else:
        base_llm = llm

    llm_with_tools = base_llm.bind_tools(active_tools)

    def chatbot_node(state: ChatState) -> dict[str, list[Any]]:
        # SystemMessage is prepended dynamically (not saved in checkpoint DB)
        messages = [SystemMessage(content=SYSTEM_PROMPT), *state["messages"]]
        response = llm_with_tools.invoke(messages)
        return {"messages": [response]}

    tool_node = ToolNode(active_tools)

    # ty does not yet synthesize TypedDict protocol attributes for LangGraph's StateLike
    workflow = StateGraph(ChatState)  # ty: ignore[invalid-argument-type]
    workflow.add_node("chatbot", chatbot_node)
    workflow.add_node("tools", tool_node)

    workflow.add_edge(START, "chatbot")
    workflow.add_conditional_edges("chatbot", tools_condition)
    workflow.add_edge("tools", "chatbot")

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


def stream_agent_events(
    user_message: str,
    thread_id: str,
    model_name: str | None = None,
) -> Iterator[dict[str, str]]:
    """Stream structured events: tool_start, tool_end, and plain text tokens."""
    agent = get_agent(model_name)
    config = build_run_config(thread_id)
    inputs = {
        "messages": [HumanMessage(content=user_message)],
    }
    announced_tools: set[str] = set()

    for chunk, metadata in agent.stream(
        inputs,
        config=config,
        stream_mode="messages",
    ):
        # 1. Detect tool calls starting inside AIMessageChunk
        if isinstance(chunk, AIMessageChunk):
            raw_tool_calls = getattr(chunk, "tool_call_chunks", None) or getattr(
                chunk, "tool_calls", []
            )
            for tool_call in raw_tool_calls:
                tool_name = tool_call.get("name")
                if not tool_name:
                    continue

                call_id = str(tool_call.get("id") or tool_name)
                if call_id not in announced_tools:
                    announced_tools.add(call_id)
                    yield {"type": "tool_start", "name": str(tool_name)}

        # 2. Detect tool completion from ToolMessage
        if isinstance(chunk, ToolMessage):
            tool_name = str(getattr(chunk, "name", None) or "tool")
            yield {"type": "tool_end", "name": tool_name}
            continue

        # 3. Yield only clean AI text tokens
        if not should_stream_chunk(chunk, metadata):
            continue

        token = extract_text_from_chunk(chunk)
        if token:
            yield {"type": "token", "content": token}


def stream_agent_reply(
    user_message: str,
    thread_id: str,
    model_name: str | None = None,
) -> Iterator[str]:
    """Stream only text tokens (convenient wrapper for CLI or simple callers)."""
    for event in stream_agent_events(
        user_message=user_message,
        thread_id=thread_id,
        model_name=model_name,
    ):
        if event["type"] == "token":
            yield event["content"]
