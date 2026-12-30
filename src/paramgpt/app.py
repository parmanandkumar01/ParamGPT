"""Minimal runnable Streamlit shell for ParamGPT (Phase 1)."""

import streamlit as st

from paramgpt.config import APP_ICON, APP_NAME

# ======================== Helper Functions ========================


def init_session_state() -> None:
    """Initialize temporary in-memory chat history for the current session."""
    if "messages" not in st.session_state:
        st.session_state["messages"] = []


def render_chat_history() -> None:
    """Display all messages stored in the current session."""
    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])


def generate_echo_reply(user_input: str) -> str:
    """Return a simple echo reply until the real agent is added in Phase 4."""
    return f"Echo: {user_input}"


# ======================== Main App Flow ========================


def run_app() -> None:
    """Configure the page and render the Phase 1 chat interface."""
    # st.set_page_config must be the first Streamlit command
    st.set_page_config(
        page_title=APP_NAME,
        page_icon=APP_ICON,
        layout="centered",
    )

    init_session_state()

    st.title(f"{APP_ICON} {APP_NAME}")
    st.caption("Phase 1: Minimal dark-themed chat shell (in-memory echo).")

    render_chat_history()

    # Keep st.chat_input at top level so it stays pinned to the bottom
    user_input = st.chat_input("Type a message...")

    if user_input and user_input.strip():
        clean_input = user_input.strip()

        # Save and display user message
        st.session_state["messages"].append(
            {
                "role": "user",
                "content": clean_input,
            }
        )

        with st.chat_message("user"):
            st.markdown(clean_input)

        # Generate, display, and save echo assistant reply
        assistant_reply = generate_echo_reply(clean_input)

        with st.chat_message("assistant"):
            st.markdown(assistant_reply)

        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": assistant_reply,
            }
        )
