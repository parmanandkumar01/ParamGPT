"""Chat UI component: welcome cards, history rendering, and live streaming."""

import logging
from collections.abc import Iterator
from typing import Any

import streamlit as st

from paramgpt.config import APP_ICON, APP_NAME
from paramgpt.core.agent import stream_agent_events
from paramgpt.core.database import (
    create_or_update_conversation,
    get_chat_history,
    save_chat_message,
)

logger = logging.getLogger(__name__)


# ======================== Starter Prompt Cards ========================

STARTER_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "key": "starter_web",
        "title": "Search latest web info",
        "subtitle": "Live answers with Tavily sources",
        "prompt": "Search the web for the latest AI agent news.",
    },
    {
        "key": "starter_rag",
        "title": "Summarize uploaded document",
        "subtitle": "Ask grounded questions from your file",
        "prompt": "Summarize the document I uploaded in this chat.",
    },
    {
        "key": "starter_memory",
        "title": "Save something to memory",
        "subtitle": "Keep preferences across turns",
        "prompt": "Remember that I prefer clear, concise Hinglish explanations.",
    },
    {
        "key": "starter_calc",
        "title": "Run a safe calculation",
        "subtitle": "Use the AST calculator tool",
        "prompt": "Use the calculator to compute (125 * 48) / 6 + math.sqrt(16).",
    },
)


# ======================== Error Formatting Helper ========================


def format_user_error(error: Exception) -> str:
    """Turn raw LLM/API exceptions into friendly, actionable UI messages."""
    message = str(error).lower()

    if "api_key" in message or "api key" in message or "401" in message:
        return "Google API key is missing or invalid. Check GOOGLE_API_KEY in .env."

    if "429" in message or "quota" in message or "rate" in message:
        return "Rate limit or quota reached. Please wait a moment and try again."

    if "not found" in message or "model" in message:
        return "Selected Gemini model is unavailable. Try another model in the sidebar."

    return "Could not generate a response right now. Check terminal logs for details."


# ======================== Welcome Screen & History ========================


def render_welcome_screen() -> str | None:
    """Display BuppyGPT-inspired welcome header and 4 clickable starter cards."""
    st.markdown(f"## {APP_ICON} How can I help you today?")
    st.caption(
        f"{APP_NAME} can answer questions, search the web, read uploaded "
        "documents, remember preferences, and run safe math."
    )
    st.write("")

    selected_prompt: str | None = None
    col_left, col_right = st.columns(2)

    for index, card in enumerate(STARTER_PROMPTS):
        target_col = col_left if index % 2 == 0 else col_right
        with target_col, st.container(border=True):
            st.markdown(f"**{card['title']}**")
            st.caption(card["subtitle"])
            if st.button(
                label="Try this",
                key=card["key"],
                type="secondary",
                width="stretch",
            ):
                selected_prompt = card["prompt"]

    return selected_prompt


def render_chat_area(thread_id: str) -> str | None:
    """Render saved messages from SQLite, or the welcome screen if empty.

    Returns a starter prompt string if the user clicked a welcome card.
    """
    messages = get_chat_history(thread_id)

    if not messages:
        return render_welcome_screen()

    for message in messages:
        with st.chat_message(message.role):
            st.markdown(message.content)

    return None


# ======================== Streaming Response Handler ========================


def render_agent_stream(
    user_message: str,
    thread_id: str,
    model_name: str,
    status_holder: dict[str, Any],
) -> Iterator[str]:
    """Consume agent events, update live st.status, and yield text tokens."""
    for event in stream_agent_events(
        user_message=user_message,
        thread_id=thread_id,
        model_name=model_name,
    ):
        event_type = event["type"]

        if event_type == "tool_start":
            tool_name = event["name"]
            status_holder["active_tools"].add(tool_name)

            if status_holder["box"] is None:
                status_holder["box"] = st.status(
                    f"Using {tool_name}...",
                    expanded=True,
                )
            else:
                running = ", ".join(sorted(status_holder["active_tools"]))
                status_holder["box"].update(
                    label=f"Running: {running}...",
                    state="running",
                    expanded=True,
                )

        elif event_type == "tool_end":
            tool_name = event["name"]
            status_holder["active_tools"].discard(tool_name)

            if status_holder["box"] is not None:
                if status_holder["active_tools"]:
                    running = ", ".join(sorted(status_holder["active_tools"]))
                    status_holder["box"].update(
                        label=f"Running: {running}...",
                        state="running",
                        expanded=True,
                    )
                else:
                    status_holder["box"].update(
                        label=f"Finished {tool_name}",
                        state="complete",
                        expanded=False,
                    )

        elif event_type == "token":
            yield event["content"]


def handle_user_prompt(
    user_prompt: str,
    thread_id: str,
    model_name: str,
) -> None:
    """Persist user message, stream assistant reply with live tool status, and rerun."""
    clean_input = user_prompt.strip()
    if not clean_input:
        return

    create_or_update_conversation(thread_id, clean_input)
    save_chat_message(thread_id, "user", clean_input)

    with st.chat_message("user"):
        st.markdown(clean_input)

    assistant_reply = ""
    had_error = False

    with st.chat_message("assistant"):
        status_holder: dict[str, Any] = {
            "box": None,
            "active_tools": set(),
        }

        try:
            with st.spinner("Thinking..."):
                stream_result = st.write_stream(
                    render_agent_stream(
                        user_message=clean_input,
                        thread_id=thread_id,
                        model_name=model_name,
                        status_holder=status_holder,
                    )
                )
            assistant_reply = str(stream_result or "")
        except Exception as error:
            had_error = True
            if status_holder["box"] is not None:
                status_holder["box"].update(
                    label="Tool execution failed",
                    state="error",
                    expanded=True,
                )
            logger.exception("Agent streaming failed")
            st.error(format_user_error(error))

    if not had_error and assistant_reply.strip():
        save_chat_message(thread_id, "assistant", assistant_reply)
        # Rerun so sidebar title and chat history reload cleanly from SQLite
        st.rerun()
