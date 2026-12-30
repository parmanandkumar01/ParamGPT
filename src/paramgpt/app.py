"""Streamlit UI orchestrator for ParamGPT (Phase 5)."""

import logging
import uuid
from collections.abc import Iterator
from typing import Any

import streamlit as st

from paramgpt.components.sidebar import NEW_CHAT_ACTION, render_sidebar
from paramgpt.config import (
    APP_ICON,
    APP_NAME,
    DEFAULT_MODEL,
    ensure_directories,
    setup_logging,
)
from paramgpt.core.agent import normalize_model_name, stream_agent_events
from paramgpt.core.database import (
    create_or_update_conversation,
    get_chat_history,
    init_db,
    save_chat_message,
)

logger = logging.getLogger(__name__)


# ======================== Startup & State Helpers ========================


@st.cache_resource
def bootstrap_app() -> bool:
    """Run one-time startup setup (logging, folders, and SQLite tables)."""
    setup_logging()
    ensure_directories()
    init_db()
    return True


def generate_thread_id() -> str:
    """Generate a unique ID for a new conversation thread."""
    return str(uuid.uuid4())


def set_active_thread_id(thread_id: str) -> None:
    """Store active thread_id in both session state and URL query params."""
    st.session_state["thread_id"] = thread_id
    st.query_params["thread_id"] = thread_id


def get_active_thread_id() -> str:
    """Read active thread_id from URL params, or create a new one."""
    query_thread_id = st.query_params.get("thread_id")

    if query_thread_id:
        clean_id = str(query_thread_id).strip()
        if clean_id:
            st.session_state["thread_id"] = clean_id
            return clean_id

    if "thread_id" not in st.session_state:
        st.session_state["thread_id"] = generate_thread_id()

    active_thread_id = str(st.session_state["thread_id"])
    st.query_params["thread_id"] = active_thread_id
    return active_thread_id


def get_selected_model() -> str:
    """Return the validated model stored in Streamlit session state."""
    current_model = st.session_state.get("selected_model", DEFAULT_MODEL)
    validated_model = normalize_model_name(current_model)
    st.session_state["selected_model"] = validated_model
    return validated_model


def format_user_error(error: Exception) -> str:
    """Turn raw LLM/API exceptions into friendly messages for the chat UI."""
    message = str(error).lower()

    if "api_key" in message or "api key" in message or "401" in message:
        return "Google API key is missing or invalid. Check GOOGLE_API_KEY in .env."

    if "429" in message or "quota" in message or "rate" in message:
        return "Rate limit or quota reached. Please wait a moment and try again."

    if "not found" in message or "model" in message:
        return "Selected Gemini model is unavailable. Try another model in the sidebar."

    return "Could not generate a response right now. Check terminal logs for details."


# ======================== Chat Rendering Helpers ========================


def render_chat_history(thread_id: str) -> None:
    """Load and display all saved messages for the active thread."""
    messages = get_chat_history(thread_id)

    if not messages:
        st.info("Ask anything below to start chatting with Gemini.")
        return

    for message in messages:
        with st.chat_message(message.role):
            st.markdown(message.content)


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


# ======================== Main App Flow ========================


def run_app() -> None:
    """Configure the page, sync sidebar state, and stream Gemini replies."""
    # st.set_page_config must be the first Streamlit command
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=APP_ICON,
        layout="centered",
    )

    bootstrap_app()
    active_thread_id = get_active_thread_id()
    selected_model = get_selected_model()

    # Sidebar actions: start new chat, switch chat, or pick a Gemini model
    selected_action, chosen_model = render_sidebar(
        active_thread_id=active_thread_id,
        selected_model=selected_model,
    )
    st.session_state["selected_model"] = normalize_model_name(chosen_model)
    active_model = st.session_state["selected_model"]

    if selected_action == NEW_CHAT_ACTION:
        set_active_thread_id(generate_thread_id())
        st.rerun()

    if selected_action is not None:
        set_active_thread_id(selected_action)
        st.rerun()

    st.title(f"{APP_ICON} {APP_NAME}")
    st.caption(f"Model: `{active_model}`")

    # Database is the single source of truth for displayed history
    render_chat_history(active_thread_id)

    # Keep st.chat_input at top level so it stays pinned to the bottom
    user_input = st.chat_input("Ask ParamGPT anything...")

    if user_input and user_input.strip():
        clean_input = user_input.strip()

        create_or_update_conversation(active_thread_id, clean_input)
        save_chat_message(active_thread_id, "user", clean_input)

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
                            thread_id=active_thread_id,
                            model_name=active_model,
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
            save_chat_message(active_thread_id, "assistant", assistant_reply)
            # Rerun so sidebar title and chat history reload cleanly from SQLite
            st.rerun()
