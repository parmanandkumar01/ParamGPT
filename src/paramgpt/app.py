"""Streamlit UI orchestrator for ParamGPT (Phase 3)."""

import uuid

import streamlit as st

from paramgpt.components.sidebar import NEW_CHAT_ACTION, render_sidebar
from paramgpt.config import APP_ICON, APP_NAME, ensure_directories
from paramgpt.core.database import (
    create_or_update_conversation,
    get_chat_history,
    init_db,
    save_chat_message,
)

# ======================== Startup & Thread Helpers ========================


@st.cache_resource
def bootstrap_app() -> bool:
    """Run one-time startup setup (folders and SQLite tables)."""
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


# ======================== Chat Rendering Helpers ========================


def render_chat_history(thread_id: str) -> None:
    """Load and display all saved messages for the active thread."""
    messages = get_chat_history(thread_id)

    if not messages:
        st.info("Start a conversation below. Your chats are saved in SQLite.")
        return

    for message in messages:
        with st.chat_message(message.role):
            st.markdown(message.content)


def generate_echo_reply(user_input: str) -> str:
    """Return a temporary echo reply until the Gemini agent lands in Phase 4."""
    return f"Echo: {user_input}"


# ======================== Main App Flow ========================


def run_app() -> None:
    """Configure the page, sync sidebar state, and handle persistent chat."""
    # st.set_page_config must be the first Streamlit command
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=APP_ICON,
        layout="centered",
    )

    bootstrap_app()
    active_thread_id = get_active_thread_id()

    # Sidebar actions: start a new chat or switch to an existing thread
    selected_action = render_sidebar(active_thread_id)

    if selected_action == NEW_CHAT_ACTION:
        set_active_thread_id(generate_thread_id())
        st.rerun()

    if selected_action is not None:
        set_active_thread_id(selected_action)
        st.rerun()

    st.title(f"{APP_ICON} {APP_NAME}")
    st.caption("Phase 3: Persistent SQLite chat history & sidebar.")

    # Database is the single source of truth for message history
    render_chat_history(active_thread_id)

    # Keep st.chat_input at top level so it stays pinned to the bottom
    user_input = st.chat_input("Type a message...")

    if user_input and user_input.strip():
        clean_input = user_input.strip()
        assistant_reply = generate_echo_reply(clean_input)

        create_or_update_conversation(active_thread_id, clean_input)
        save_chat_message(active_thread_id, "user", clean_input)
        save_chat_message(active_thread_id, "assistant", assistant_reply)

        # Rerun so sidebar title and chat history reload cleanly from SQLite
        st.rerun()
